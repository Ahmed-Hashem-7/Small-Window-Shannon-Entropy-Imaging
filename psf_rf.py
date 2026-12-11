import os
import numpy as np
from scipy.signal import fftconvolve, hilbert
from config import *

K = 2 * np.sqrt(2 * np.log(2))


def make_psf(env_fwhm=ENV_FWHM, beam_fwhm=BEAM_W, n_sigma=3.5):
    """2D Gaussian-modulated pulse.

    Axial: Gaussian envelope (FWHM = env_fwhm) times a 5 MHz carrier.
    Lateral: Gaussian (FWHM = beam_fwhm). Peak value is 1 at the kernel centre.
    """
    sz, sx = env_fwhm / K, beam_fwhm / K
    nz = int(np.ceil(n_sigma * sz / DZ))
    nx = int(np.ceil(n_sigma * sx / DX))
    z = np.arange(-nz, nz + 1) * DZ
    x = np.arange(-nx, nx + 1) * DX
    Xg, Zg = np.meshgrid(x, z)
    return (np.exp(-Xg**2 / (2 * sx**2)) * np.exp(-Zg**2 / (2 * sz**2))
            * np.cos(2 * np.pi * Zg / LAM_Z))


def simulate_rf(Z, h):
    return fftconvolve(Z, h, mode="same").astype(np.float32)


def envelope(rf):
    return np.abs(hilbert(rf, axis=0))


def bmode(rf, dr=DYN_RANGE_DB):
    env = envelope(rf)
    b = 20 * np.log10(env / env.max() + 1e-12)
    return np.clip(b, -dr, 0)


def _fwhm(y, step):
    above = np.where(y >= 0.5 * y.max())[0]
    return (above[-1] - above[0] + 1) * step


def verify_psf(h, out="figures/psf_check.png"):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    cz, cx = h.shape[0] // 2, h.shape[1] // 2
    ax_prof, lat_prof = h[:, cx], h[cz, :]
    env = np.abs(hilbert(ax_prof))
    env_fwhm = _fwhm(env, DZ)
    beam = _fwhm(np.abs(lat_prof), DX)
    n = 8192
    spec = np.abs(np.fft.rfft(ax_prof, n))
    f = np.fft.rfftfreq(n, d=DZ) * 1e3 * C / 2
    f0 = f[spec.argmax()]
    band = f[spec >= 0.5 * spec.max()]
    bw = (band[-1] - band[0]) / f0
    print(f"axial envelope FWHM = {env_fwhm:.3f} mm (target {ENV_FWHM})")
    print(f"lateral FWHM        = {beam:.3f} mm (target {BEAM_W})")
    print(f"peak frequency      = {f0/1e6:.2f} MHz (target 5)")
    print(f"-6 dB fractional BW = {bw*100:.1f} % (paper: 80 % for its own pulse definition)")
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    fig, a = plt.subplots(1, 3, figsize=(13, 3.6))
    z = (np.arange(len(ax_prof)) - cz) * DZ
    a[0].plot(z, ax_prof); a[0].plot(z, env, "r--")
    a[0].set_title(f"Axial, env FWHM={env_fwhm:.2f} mm"); a[0].set_xlabel("mm")
    x = (np.arange(len(lat_prof)) - cx) * DX
    a[1].plot(x, lat_prof); a[1].set_title(f"Lateral, FWHM={beam:.2f} mm"); a[1].set_xlabel("mm")
    a[2].plot(f / 1e6, spec / spec.max()); a[2].set_xlim(0, 12)
    a[2].set_title(f"Spectrum, f0={f0/1e6:.2f} MHz"); a[2].set_xlabel("MHz")
    plt.tight_layout(); plt.savefig(out, dpi=150); plt.close()
    return env_fwhm, beam, f0, bw


if __name__ == "__main__":
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from phantoms import make_type1_phantom

    os.makedirs("figures", exist_ok=True)
    h = make_psf()
    verify_psf(h)

    Z0 = np.zeros((NZ, NX), np.float32); Z0[NZ // 2, NX // 2] = 1
    r0 = simulate_rf(Z0, h)
    cz, cx = NZ // 2, NX // 2
    hz, hx = h.shape[0] // 2, h.shape[1] // 2
    patch = r0[cz - hz:cz + hz + 1, cx - hx:cx + hx + 1]
    print("single-scatterer error:", float(np.abs(patch - h).max()))

    Z = make_type1_phantom(density=16, seed=0).scatterers
    rf = simulate_rf(Z, h)
    env = envelope(rf)[200:-200, 20:-20]
    print(f"rf shape {rf.shape}; envelope mean/std = {env.mean()/env.std():.2f} (Rayleigh = 1.91)")
    np.save("rf_typeI_d16_s0.npy", rf)

    b = bmode(rf)
    fig, a = plt.subplots(1, 2, figsize=(9, 4))
    ext = [0, SIZE, SIZE, 0]
    a[0].imshow(rf, cmap="gray", aspect="auto", extent=ext); a[0].set_title("RF (Type I, 16/mm²)")
    a[1].imshow(b + DYN_RANGE_DB, cmap="gray", vmin=0, vmax=DYN_RANGE_DB, aspect="auto", extent=ext)
    a[1].set_title(f"B-mode, {int(DYN_RANGE_DB)} dB")
    for x in a: x.set_xlabel("Lateral (mm)"); x.set_ylabel("Depth (mm)")
    plt.tight_layout(); plt.savefig("figures/rf_bmode_demo.png", dpi=150)
    print("saved figures/psf_check.png, figures/rf_bmode_demo.png, rf_typeI_d16_s0.npy")
