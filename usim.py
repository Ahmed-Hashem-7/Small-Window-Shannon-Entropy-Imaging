"""usim.py - 2-D linear-array ultrasound simulator with real transmit/receive beamforming.

Why this module exists
----------------------
`psf_rf.py` reproduces the paper's *simulation* model: one fixed point-spread function
convolved with the phantom (no transducer, no focusing, no attenuation).  The paper's
*phantom experiments* were instead acquired with a real scanner (Terason 3000, 128-element
linear array 10L5, 5-8 MHz, transmit focus 1-3 cm).  This module simulates that acquisition
physically so those experiments can be reproduced in silico:

  * a linear array of `n_elem` elements (pitch, element width, centre frequency, bandwidth),
  * element directivity (soft baffle: cos(theta) * sinc(w sin(theta)/lambda)),
  * 2-D cylindrical spreading (1/sqrt(r) on transmit and on receive),
  * frequency-dependent attenuation alpha [dB/cm/MHz] (causes depth-dependent amplitude loss
    AND the downshift of the centre frequency with depth),
  * TRANSMIT FOCUSING (fixed focal depth, Hann transmit apodization, transmit f-number),
  * BEAM STEERING (steered plane-wave transmits) and coherent compounding of several angles,
  * RECEIVE BEAMFORMING: delay-and-sum with dynamic receive focusing, receive f-number and
    Hann apodization -> beamformed RF lines, exactly the "beamformed RF data" the paper used.

How it works (and why it is fast)
---------------------------------
1. Full synthetic-aperture (STA) data are simulated once per phantom: element i fires alone,
   all elements j listen.  Each scatterer s adds a pulse arriving at (r_is + r_sj)/c with
   amplitude  rc_s * D(theta_is) D(theta_sj) / sqrt(r_is r_sj) * exp(-alpha(f) (r_is + r_sj)).
   Echoes are placed as impulses on a 4x oversampled time grid (np.bincount), attenuated with a
   time-varying filter (arrival time = path length / c, so the attenuation of every echo is
   known from its arrival time), then multiplied by the pulse-echo spectrum.
2. Wave propagation is linear, so ANY transmit (focused at any depth, steered at any angle) is
   a delayed sum of the single-element transmits.  This is done exactly in the frequency domain:
       RF_tx(f) = sum_i  a_i exp(-j 2 pi f delay_i) STA_i(f)
   (Jensen et al., "Synthetic aperture ultrasound imaging", Ultrasonics 2006).
3. The received channel data are beamformed by delay-and-sum.

Units: SI (m, s, Hz) inside this module.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.fft import irfft, next_fast_len, rfft
from scipy.signal import hilbert

C = 1540.0  # speed of sound (m/s)


@dataclass
class Probe:
    """Linear-array transducer (defaults approximate the Terason 10L5 used in the paper)."""

    n_elem: int = 128
    pitch: float = 0.30e-3
    width: float = 0.27e-3
    fc: float = 6.0e6
    bw: float = 0.75          # pulse-echo -6 dB fractional bandwidth
    fs: float = 40.0e6        # RF sampling frequency
    oversample: int = 4       # simulation grid = oversample * fs

    @property
    def x(self) -> np.ndarray:
        return (np.arange(self.n_elem) - (self.n_elem - 1) / 2) * self.pitch

    @property
    def wavelength(self) -> float:
        return C / self.fc

    @property
    def pulse_length(self) -> float:
        """Transducer pulse length used as the entropy-window unit: ~3 wavelengths (paper)."""
        return 3.0 * self.wavelength


def pulse_echo_spectrum(f: np.ndarray, probe: Probe) -> np.ndarray:
    """Zero-phase Gaussian pulse-echo spectrum with the probe's -6 dB fractional bandwidth.

    A piezoelectric probe cannot transmit or receive DC, so the Gaussian is multiplied by a smooth
    high-pass (zero at 0 Hz, ~1 above 0.5 fc).  Without it the tiny low-frequency tail of the Gaussian
    is almost unattenuated and dominates deep, strongly attenuated echoes.
    """
    sigma = probe.bw * probe.fc / 2 / np.sqrt(2 * np.log(2))
    highpass = 1 - np.exp(-((f / (0.3 * probe.fc)) ** 4))
    return np.exp(-((f - probe.fc) ** 2) / (2 * sigma**2)) * highpass


def directivity(sin_t: np.ndarray, cos_t: np.ndarray, probe: Probe) -> np.ndarray:
    """Soft-baffle element directivity at the centre frequency."""
    return np.sinc(probe.width * sin_t / probe.wavelength) * cos_t


def alpha_np(alpha_db: float) -> float:
    """dB/cm/MHz  ->  Np/(m*Hz)."""
    return alpha_db / 8.686 * 100.0 / 1e6


@dataclass
class STAData:
    """Full synthetic-aperture data in the frequency domain: spec[f, tx, rx]."""

    spec: np.ndarray       # complex64, (nf, n_elem, n_elem)
    f: np.ndarray          # (nf,)
    nt: int                # number of RF samples at probe.fs
    probe: Probe


def simulate_sta(xs, zs, rc, probe: Probe, alpha_db: float = 0.0, n_att_blocks: int = 12) -> STAData:
    """Simulate full synthetic-aperture RF data for scatterers at (xs, zs) [m] with amplitudes rc."""
    xs = np.asarray(xs, np.float64); zs = np.asarray(zs, np.float64); rc = np.asarray(rc, np.float64)
    ex = probe.x
    n = probe.n_elem
    fs_hi = probe.fs * probe.oversample

    dx = xs[None, :] - ex[:, None]                     # (n, Ns)
    r = np.sqrt(dx**2 + zs[None, :] ** 2)
    amp1 = directivity(dx / r, zs[None, :] / r, probe) / np.sqrt(r)   # one-way amplitude

    pulse_margin = 4.0 / (probe.bw * probe.fc)
    nt = next_fast_len(int(np.ceil((2 * r.max() / C + pulse_margin) * probe.fs)))
    nt_hi = nt * probe.oversample
    nf = nt // 2 + 1
    f = np.fft.rfftfreq(nt_hi, 1 / fs_hi)[:nf]
    P = pulse_echo_spectrum(f, probe).astype(np.complex64)

    # time-varying attenuation: hat windows on the time axis (arrival time = path / c)
    t_hi = np.arange(nt_hi) / fs_hi
    if alpha_db > 0:
        centres = np.linspace(0, t_hi[-1], n_att_blocks)
        step = centres[1] - centres[0]
        wins = np.clip(1 - np.abs(t_hi[None, :] - centres[:, None]) / step, 0, None).astype(np.float32)
        att = np.exp(-alpha_np(alpha_db) * f[None, :] * (centres[:, None] * C)).astype(np.complex64)

    spec = np.empty((nf, n, n), np.complex64)
    rows = (np.arange(n) * nt_hi)[:, None]
    for i in range(n):
        pos = (r[i][None, :] + r) / C * fs_hi                      # (n_rx, Ns) arrival sample
        w = rc[None, :] * amp1[i][None, :] * amp1                  # (n_rx, Ns)
        i0 = np.floor(pos).astype(np.int64)
        fr = pos - i0
        ok = i0 < nt_hi - 1
        idx = (rows + i0)[ok]
        wv, frv = w[ok], fr[ok]
        imp = np.bincount(idx, wv * (1 - frv), minlength=n * nt_hi)
        imp += np.bincount(idx + 1, wv * frv, minlength=n * nt_hi)
        imp = imp.reshape(n, nt_hi).astype(np.float32)
        if alpha_db > 0:
            s = np.zeros((n, nf), np.complex64)
            for b in range(n_att_blocks):
                s += rfft(imp * wins[b], axis=1)[:, :nf] * att[b]
        else:
            s = rfft(imp, axis=1)[:, :nf]
        spec[:, i, :] = (s * P).T
    return STAData(spec=spec, f=f, nt=nt, probe=probe)


# ---------------------------------------------------------------- transmit synthesis
def _hann(u: np.ndarray) -> np.ndarray:
    """Hann window over u in [-0.5, 0.5]; zero outside."""
    return np.where(np.abs(u) <= 0.5, 0.5 + 0.5 * np.cos(2 * np.pi * u), 0.0)


def _rx_channels(sta: STAData, tx_weights: np.ndarray, i0: int, i1: int, up: int) -> np.ndarray:
    """Channel RF for a batch of transmits. tx_weights: (nf, L, i1-i0) complex. Returns (L, n_rx, nt*up)."""
    R = np.matmul(tx_weights, sta.spec[:, i0:i1, :])                 # (nf, L, n_rx)
    R = np.transpose(R, (1, 2, 0))
    return irfft(R, n=sta.nt * up, axis=-1).astype(np.float32) * up


def _das(ch: np.ndarray, t_tx: np.ndarray, x_pix: np.ndarray, z: np.ndarray, probe: Probe,
         rx_fnum: float, fs_ch: float) -> np.ndarray:
    """Delay-and-sum with dynamic receive focusing.

    ch: channel data, either (n_rx, nt) shared by all image columns (plane wave) or
        (Nx, n_rx, nt) with one transmit per image column (focused line-by-line scan).
    t_tx: (Nz, Nx) time at which the transmit wave reaches each pixel.
    Returns the beamformed RF image (Nz, Nx).
    """
    ex = probe.x
    per_col = ch.ndim == 3
    nt = ch.shape[-1]
    n_rx = probe.n_elem
    flat = ch.ravel()
    col_off = (np.arange(x_pix.size) * n_rx * nt)[None, :] if per_col else 0
    half_ap = np.maximum(z[:, None] / (2 * rx_fnum), probe.pitch)
    out = np.zeros((z.size, x_pix.size), np.float32)
    for j in range(n_rx):
        dxj = ex[j] - x_pix[None, :]
        wgt = _hann(dxj / (2 * half_ap))                             # dynamic receive aperture
        if not np.any(wgt > 0):
            continue
        s = (t_tx + np.sqrt(dxj**2 + z[:, None] ** 2) / C) * fs_ch   # receive delay (samples)
        k = np.floor(s).astype(np.int64)
        fr = (s - k).astype(np.float32)
        valid = (k >= 0) & (k < nt - 1) & (wgt > 0)
        k = np.clip(k, 0, nt - 2) + j * nt + col_off
        v = flat[k] * (1 - fr) + flat[k + 1] * fr
        out += np.where(valid, v * wgt, 0).astype(np.float32)
    return out


def focused_scan(sta: STAData, focus_z: float, x_lines: np.ndarray, z: np.ndarray,
                 tx_fnum: float = 2.0, rx_fnum: float = 1.5, up: int = 4, batch: int = 16) -> np.ndarray:
    """Conventional line-by-line imaging: one focused transmit per line (fixed focus), DAS receive.

    Returns beamformed RF (Nz, Nlines) sampled on z (depth) for each line position x_lines.
    """
    probe = sta.probe
    ex = probe.x
    w2pi = (-2j * np.pi * sta.f).astype(np.complex64)
    out = np.zeros((z.size, x_lines.size), np.float32)
    half_tx = focus_z / (2 * tx_fnum)
    for b0 in range(0, x_lines.size, batch):
        xl = x_lines[b0:b0 + batch]
        act = np.abs(ex[None, :] - xl[:, None]) <= half_tx + 1e-9
        cols = np.nonzero(act.any(0))[0]
        i0, i1 = cols[0], cols[-1] + 1
        exs = ex[i0:i1]
        d = np.sqrt((exs[None, :] - xl[:, None]) ** 2 + focus_z**2)          # (L, I)
        apod = _hann((exs[None, :] - xl[:, None]) / (2 * half_tx + probe.pitch))
        dmax = np.where(apod > 0, d, 0).max(1, keepdims=True)
        delay = np.where(apod > 0, (dmax - d) / C, 0.0)                       # fire outer elements first
        W = apod[None] * np.exp(w2pi[:, None, None] * delay[None])           # (nf, L, I)
        ch = _rx_channels(sta, W.astype(np.complex64), i0, i1, up)     # (L, n_rx, nt*up)
        # virtual-source model: the wave reaches the focus at dmax/c, then travels on along the line
        t_tx = (dmax[:, 0][None, :] + (z[:, None] - focus_z)) / C       # (Nz, L)
        out[:, b0:b0 + xl.size] = _das(ch, t_tx, xl, z, probe, rx_fnum, probe.fs * up)
    return out


def plane_wave_compound(sta: STAData, angles_deg, x_pix: np.ndarray, z: np.ndarray,
                        rx_fnum: float = 1.5, up: int = 4) -> np.ndarray:
    """Steered plane-wave transmits (one per angle), DAS receive, coherent compounding."""
    probe = sta.probe
    ex = probe.x
    w2pi = (-2j * np.pi * sta.f).astype(np.complex64)
    tx_apod = _hann(ex / (ex.max() - ex.min() + probe.pitch) * 0.6)      # mild Tukey-like taper
    out = np.zeros((z.size, x_pix.size), np.float32)
    for ang in np.atleast_1d(angles_deg):
        th = np.deg2rad(ang)
        delay = (ex - ex.min()) * np.sin(th) / C if th >= 0 else (ex - ex.max()) * np.sin(th) / C
        W = (tx_apod * np.exp(w2pi[:, None] * delay[None, :]))[:, None, :]   # (nf, 1, n)
        ch = _rx_channels(sta, W.astype(np.complex64), 0, probe.n_elem, up)[0]
        x_ref = ex.min() if th >= 0 else ex.max()
        t_tx = ((x_pix[None, :] - x_ref) * np.sin(th) + z[:, None] * np.cos(th)) / C
        out += _das(ch, t_tx, x_pix, z, probe, rx_fnum, probe.fs * up)
    return out


def tx_field(probe: Probe, delays: np.ndarray, apod: np.ndarray, xg: np.ndarray, zg: np.ndarray,
             n_freq: int = 15) -> np.ndarray:
    """RMS one-way transmit pressure field on a grid (for beam-pattern figures). Shape (Nz, Nx)."""
    ex = probe.x
    sigma = probe.bw * probe.fc / 2 / np.sqrt(2 * np.log(2)) / np.sqrt(2)   # one-way spectrum
    fr = np.linspace(probe.fc - 2 * sigma, probe.fc + 2 * sigma, n_freq)
    wf = np.exp(-((fr - probe.fc) ** 2) / (2 * sigma**2))
    X, Z = np.meshgrid(xg, zg)
    acc = np.zeros(X.shape)
    for f, a in zip(fr, wf):
        p = np.zeros(X.shape, complex)
        for i in np.nonzero(apod)[0]:
            dx = X - ex[i]
            r = np.sqrt(dx**2 + Z**2)
            p += apod[i] * directivity(dx / r, Z / r, probe) / np.sqrt(r) * np.exp(-2j * np.pi * f * (delays[i] + r / C))
        acc += (a * np.abs(p)) ** 2
    return np.sqrt(acc)


def focus_delays(probe: Probe, focus_z: float, x0: float = 0.0, tx_fnum: float = 2.0):
    """Transmit delays and Hann apodization for a focused transmit centred at x0."""
    ex = probe.x
    half = focus_z / (2 * tx_fnum)
    apod = _hann((ex - x0) / (2 * half + probe.pitch))
    d = np.sqrt((ex - x0) ** 2 + focus_z**2)
    dmax = d[apod > 0].max()
    return np.where(apod > 0, (dmax - d) / C, 0.0), apod


def envelope(rf: np.ndarray) -> np.ndarray:
    return np.abs(hilbert(rf, axis=0))


def bmode(rf: np.ndarray, dr: float = 40.0, tgc_db_per_m: float = 0.0, z: np.ndarray | None = None) -> np.ndarray:
    env = envelope(rf)
    if tgc_db_per_m and z is not None:
        env = env * 10 ** (tgc_db_per_m * z[:, None] / 20)
    b = 20 * np.log10(env / env.max() + 1e-12)
    return np.clip(b, -dr, 0)
