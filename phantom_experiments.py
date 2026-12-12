"""Reproduce the PHANTOM experiments of Tsui et al. 2017 in silico with a physical array simulator.

The paper scanned agar phantoms with a Terason 3000 (128-element linear array, 5-8 MHz,
transmit focus 1-3 cm) and computed SL = 1 entropy images from the beamformed RF data.
Here the same acquisitions are simulated with usim.py (transmit focusing, steering,
attenuation, delay-and-sum receive beamforming):

  A  number density of strong scatterers (glass beads)   2, 4, 8, 16 /mm^2    6 MHz, focus 10 mm
  B  inhomogeneity: glass beads added to a dense graphite background
     (0, 0.05, 0.1, 0.3 g  ->  0, 0.25, 0.5, 1.5 beads/mm^2, bead RSC 8)      6 MHz, focus 10 mm
  C  attenuation (lipid 0, 5, 10, 20 %  ->  0.3, 0.6, 0.9, 1.2 dB/cm/MHz)      6 MHz, focus 10 mm
  D  mass in a breast-like background: frequency 5, 5.5, 6, 7.5, 8 MHz with focus 20 mm on the
     mass, and 6 MHz with focus 30 mm (mass outside the focal zone)
  E  (beyond the paper) beam steering: 1 cm low-RSC mass imaged by a focused linear scan and by
     steered plane-wave compounding (7 angles, -10..10 deg); boundary artifact for SL = 1..4.

Every condition uses 5 independent phantoms (seeds), like the paper's 5 scans.
Run:  python phantom_experiments.py [--workers 6] [--seeds 5]
"""

from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")
os.environ.setdefault("MKL_NUM_THREADS", "2")

import argparse
import json
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from config import N_BINS
from entropy import entropy_map
from usim import C, Probe, bmode, envelope, focus_delays, focused_scan, plane_wave_compound, simulate_sta, tx_field

ROOT = Path(__file__).resolve().parent
FIG = ROOT / "figures" / "phantom"
CACHE = ROOT / "outputs" / "phantom_cache"
RESULTS = ROOT / "results_phantom.json"

X_HALF, Z_MIN, Z_MAX = 19.2e-3, 1e-3, 32e-3          # scatterers fill the whole array width
X_LINES = np.arange(-15e-3, 15e-3 + 1e-9, 0.1e-3)       # 301 image lines, 0.1 mm apart
BG_DENSITY = 50.0                                       # graphite-like dense background (/mm^2)
ALPHA_BASE = 0.3                                        # dB/cm/MHz (agar phantom)

TYPE_A = (2.0, 4.0, 8.0, 16.0)
TYPE_B = {0.0: 0.0, 0.05: 0.25, 0.1: 0.5, 0.3: 1.5}    # glass-bead weight (g) -> beads/mm^2
TYPE_C = {0: 0.3, 5: 0.6, 10: 0.9, 20: 1.2}            # lipid % -> attenuation dB/cm/MHz
TYPE_D_FREQ = (5.0, 5.5, 6.0, 7.5, 8.0)                 # MHz (VL, L, M, H, VH)
MASS_D = dict(xc=0.0, zc=16e-3, ax=6e-3, az=4.5e-3, density=6.0)
MASS_E = dict(xc=0.0, zc=16e-3, r=5e-3, rsc_in=0.1)

# Paper values (Figs. 7-10), read from the bar charts; text-confirmed ones marked in the report
PAPER = {
    "A": [4.41, 4.68, 4.88, 5.00],
    "B": [5.12, 5.01, 4.97, 4.92],
    "C_slopes": {"envelope": -2.56, "entropy": -0.0008},
    "D": {"VL": 4.72, "L": 4.78, "M": 4.69, "H": 4.78, "VH": 4.79, "M_nonfocused": 4.91},
}


def z_axis(probe: Probe) -> np.ndarray:
    return np.arange(3e-3, 30e-3, C / (2 * probe.fs))


def _uniform(rng, density, amp):
    area_mm2 = (2 * X_HALF * 1e3) * ((Z_MAX - Z_MIN) * 1e3)
    n = rng.poisson(density * area_mm2)
    return rng.uniform(-X_HALF, X_HALF, n), rng.uniform(Z_MIN, Z_MAX, n), np.full(n, float(amp))


def make_phantom(kind: str, level, seed: int):
    """Return xs, zs, rc (m, m, -) for one phantom realisation."""
    rng = np.random.default_rng(1000 * ord(kind) + 37 * seed + int(10 * float(level)))
    if kind == "A":
        return _uniform(rng, level, 1.0)
    xs, zs, rc = _uniform(rng, BG_DENSITY, 1.0)
    if kind == "B" and TYPE_B[level] > 0:
        bx, bz, br = _uniform(rng, TYPE_B[level], 8.0)
        xs, zs, rc = np.r_[xs, bx], np.r_[zs, bz], np.r_[rc, br]
    if kind == "D":   # elliptical mass with fewer scatterers (hypoechoic, pre-Rayleigh)
        m = MASS_D
        inside = ((xs - m["xc"]) / m["ax"]) ** 2 + ((zs - m["zc"]) / m["az"]) ** 2 <= 1
        xs, zs, rc = xs[~inside], zs[~inside], rc[~inside]
        mx, mz, mr = _uniform(rng, m["density"], 1.0)
        keep = ((mx - m["xc"]) / m["ax"]) ** 2 + ((mz - m["zc"]) / m["az"]) ** 2 <= 1
        xs, zs, rc = np.r_[xs, mx[keep]], np.r_[zs, mz[keep]], np.r_[rc, mr[keep]]
    if kind == "E":   # 1 cm circle, same density, RSC 0.1 inside (paper's Type III mass)
        m = MASS_E
        inside = np.hypot(xs - m["xc"], zs - m["zc"]) <= m["r"]
        rc = np.where(inside, m["rsc_in"], 1.0)
    return xs, zs, rc


def _emap(rf, probe, sl=1):
    return entropy_map(rf, sl=sl, bins=N_BINS, pulse_len=probe.pulse_length * 1e3,
                       dz=C / (2 * probe.fs) * 1e3, dx=0.1)


def _roi(h, zc, xc, x0, z0, half=2.5):
    mz = np.abs(zc - z0) <= half
    mx = np.abs(xc - x0) <= half
    return float(h[np.ix_(mz, mx)].mean())


def _radial_ring(h, zc, xc, z0_mm, r_mm=5.0):
    """Entropy dip at the mass edge: mean(inside core, outside) baseline minus edge minimum."""
    r = np.hypot(zc[:, None] - z0_mm, xc[None, :])
    edges = np.arange(0, 11, 0.5)
    prof = np.array([h[(r >= a) & (r < b)].mean() if np.any((r >= a) & (r < b)) else np.nan
                     for a, b in zip(edges[:-1], edges[1:])])
    cen = 0.5 * (edges[:-1] + edges[1:])
    base = 0.5 * (np.nanmean(prof[cen < r_mm - 2.5]) + np.nanmean(prof[cen > r_mm + 2.5]))
    band = (cen >= 2.5) & (cen <= 8.0)
    return float(base - np.nanmin(prof[band])), cen.tolist(), prof.tolist()


def run_job(job):
    kind, level, seed = job
    t0 = time.time()
    fc = level * 1e6 if kind == "D" else 6e6
    probe = Probe(fc=fc)
    alpha = TYPE_C[level] if kind == "C" else ALPHA_BASE
    xs, zs, rc = make_phantom(kind, level, seed)
    sta = simulate_sta(xs, zs, rc, probe, alpha_db=alpha)
    z = z_axis(probe)
    zmm, out = z * 1e3, {"kind": kind, "level": level, "seed": seed, "n_scat": int(xs.size)}
    save = {}

    if kind in ("A", "B", "C"):
        rf = focused_scan(sta, 10e-3, X_LINES, z)
        h, zc, xc = _emap(rf, probe)
        out["roi_entropy"] = _roi(h, zc + zmm[0], xc - 15.0, 0.0, 10.0)
        if kind == "C":
            env = envelope(rf)
            sel = (zmm >= 5) & (zmm <= 28)
            env_prof = env[:, 50:-50].mean(1)
            hsel = (zc + zmm[0] >= 5) & (zc + zmm[0] <= 28)
            h_prof = h[:, (xc - 15.0 >= -10) & (xc - 15.0 <= 10)].mean(1)
            out["env_slope_per_mm"] = float(np.polyfit(zmm[sel], env_prof[sel], 1)[0])
            out["env_slope_db_per_mm"] = float(np.polyfit(zmm[sel], 20 * np.log10(env_prof[sel]), 1)[0])
            out["entropy_slope_per_mm"] = float(np.polyfit(zc[hsel] + zmm[0], h_prof[hsel], 1)[0])
            out["env_profile"] = env_prof[::10].tolist(); out["env_z"] = zmm[::10].tolist()
            out["h_profile"] = h_prof.tolist(); out["h_z"] = (zc + zmm[0]).tolist()
        save = dict(rf=rf, h=h, zc=zc + zmm[0], xc=xc - 15.0)
    elif kind == "D":
        foci = (20e-3, 30e-3) if level == 6.0 else (20e-3,)
        for F in foci:
            rf = focused_scan(sta, F, X_LINES, z)
            h, zc, xc = _emap(rf, probe)
            out[f"roi_entropy_F{int(F*1e3)}"] = _roi(h, zc + zmm[0], xc - 15.0, 0.0, 16.0, half=2.0)
            out[f"bg_entropy_F{int(F*1e3)}"] = _roi(h, zc + zmm[0], xc - 15.0, -11.0, 16.0, half=2.0)
            # same physical window at every frequency (3 wavelengths at 6 MHz = 0.77 mm)
            hf, zf, xf = entropy_map(rf, sl=1, bins=N_BINS, pulse_len=3 * C / 6e6 * 1e3, dz=C / (2 * probe.fs) * 1e3, dx=0.1)
            out[f"roi_entropy_fixedwin_F{int(F*1e3)}"] = _roi(hf, zf + zmm[0], xf - 15.0, 0.0, 16.0, half=2.0)
            if F == 20e-3:
                save = dict(rf=rf, h=h, zc=zc + zmm[0], xc=xc - 15.0)
            else:
                save.update(rf30=rf, h30=h)
    elif kind == "E":
        modes = {"focused": focused_scan(sta, 16e-3, X_LINES, z),
                 "planewave": plane_wave_compound(sta, np.linspace(-10, 10, 7), X_LINES, z)}
        for name, rf in modes.items():
            for sl in (1, 2, 3, 4):
                h, zc, xc = _emap(rf, probe, sl)
                ring, cen, prof = _radial_ring(h, zc + zmm[0], xc - 15.0, 16.0)
                out[f"{name}_ring_SL{sl}"] = ring
                if seed == 0:
                    save[f"{name}_h{sl}"] = h; save[f"{name}_zc{sl}"] = zc + zmm[0]; save[f"{name}_xc{sl}"] = xc - 15.0
            save[f"{name}_rf"] = rf
    if seed == 0:
        CACHE.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(CACHE / f"{kind}_{level}.npz", z=zmm, **{k: v.astype(np.float32) for k, v in save.items()})
    out["seconds"] = round(time.time() - t0, 1)
    return out


def jobs(n_seeds):
    js = [("A", d, s) for d in TYPE_A for s in range(n_seeds)]
    js += [("B", w, s) for w in TYPE_B for s in range(n_seeds)]
    js += [("C", p, s) for p in TYPE_C for s in range(n_seeds)]
    js += [("D", f, s) for f in TYPE_D_FREQ for s in range(n_seeds)]
    js += [("E", 0, s) for s in range(n_seeds)]
    return js


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--only", default="ABCDE")
    a = ap.parse_args()
    js = [j for j in jobs(a.seeds) if j[0] in a.only]
    js.sort(key=lambda j: j[0] == "A")            # heavy dense-background jobs first
    print(f"{len(js)} simulations on {a.workers} workers", flush=True)
    t0 = time.time()
    results = []
    with ProcessPoolExecutor(a.workers) as ex:
        for r in ex.map(run_job, js):
            results.append(r)
            print(f"[{len(results)}/{len(js)}] {r['kind']} {r['level']} seed {r['seed']}: {r['seconds']} s", flush=True)
    prev = json.loads(RESULTS.read_text()) if RESULTS.exists() else []
    keep = [p for p in prev if p["kind"] not in a.only]
    RESULTS.write_text(json.dumps(keep + results, indent=1))
    print(f"done in {(time.time() - t0) / 60:.1f} min -> {RESULTS}")


if __name__ == "__main__":
    main()
