"""Statistics and figures for phantom_experiments.py (compares with the paper's Figs. 7-10).

Run after phantom_experiments.py:  python phantom_analysis.py
Writes results_phantom_summary.json and figures/phantom/*.png
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy import stats

from phantom_experiments import (CACHE, FIG, MASS_D, MASS_E, PAPER, RESULTS, TYPE_A, TYPE_B, TYPE_C,
                                 TYPE_D_FREQ, X_LINES)
from usim import C, Probe, bmode, focus_delays, tx_field

ROOT = Path(__file__).resolve().parent
SUMMARY = ROOT / "results_phantom_summary.json"
GREY, ORANGE, TEAL = "#8a97a8", "#e8590c", "#1b9aaa"
EXT = [X_LINES[0] * 1e3, X_LINES[-1] * 1e3]


def _p(p):
    return "p < 0.001" if p < 1e-3 else f"p = {p:.3f}"


def load():
    return json.loads(RESULTS.read_text())


def by(res, kind, key):
    """Return {level: array over seeds} for metric `key`."""
    d = {}
    for r in res:
        if r["kind"] == kind and key in r:
            d.setdefault(r["level"], []).append(r[key])
    return {k: np.array(v) for k, v in sorted(d.items())}


def _cache(kind, level):
    return np.load(CACHE / f"{kind}_{level}.npz")


def _show_b(ax, rf, z, tgc_db_cm=0.0, title=""):
    b = bmode(rf, tgc_db_per_m=tgc_db_cm * 100, z=z / 1e3)
    ax.imshow(b + 40, cmap="gray", vmin=0, vmax=40, extent=EXT + [z[-1], z[0]], aspect="equal")
    ax.set_title(title, fontsize=9)


def _show_h(ax, h, zc, xc, title="", vmin=4.0, vmax=6.0):
    im = ax.imshow(h, cmap="jet", vmin=vmin, vmax=vmax, interpolation="bicubic", aspect="equal",
                   extent=[xc[0], xc[-1], zc[-1], zc[0]])
    ax.set_xlim(EXT); ax.set_ylim(30, 3)
    ax.set_title(title, fontsize=9)
    return im


def fig_beams():
    """Transmit focusing at three depths and a steered plane wave (our simulator)."""
    pr = Probe(fc=6e6)
    xg = np.linspace(-15e-3, 15e-3, 151); zg = np.linspace(1e-3, 35e-3, 171)
    panels = []
    for F in (10e-3, 20e-3, 30e-3):
        d, a = focus_delays(pr, F)
        panels.append((f"Focused transmit, F = {int(F*1e3)} mm", tx_field(pr, d, a, xg, zg)))
    th = np.deg2rad(10)
    d = (pr.x - pr.x.min()) * np.sin(th) / C
    panels.append(("Plane wave steered 10°", tx_field(pr, d, np.ones(pr.n_elem), xg, zg)))
    fig, axs = plt.subplots(1, 4, figsize=(16, 4.6))
    for ax, (t, P) in zip(axs, panels):
        im = ax.imshow(20 * np.log10(P / P.max()), cmap="inferno", vmin=-30, vmax=0, aspect="equal",
                       extent=[xg[0] * 1e3, xg[-1] * 1e3, zg[-1] * 1e3, zg[0] * 1e3])
        ax.set_title(t, fontsize=10); ax.set_xlabel("Lateral (mm)")
    axs[0].set_ylabel("Depth (mm)")
    fig.colorbar(im, ax=axs, shrink=0.8, label="Transmit pressure (dB)")
    fig.suptitle("Our linear array (128 elements, 6 MHz): transmit focusing and beam steering", fontweight="bold")
    fig.savefig(FIG / "beam_focus_steering.png", dpi=150, bbox_inches="tight"); plt.close(fig)


def fig_validation():
    """Compare our transmit field with PyMUST (MUST toolbox) pfield for the same probe and focus."""
    try:
        import pymust
    except ImportError:
        return None
    pr = Probe(fc=6e6)
    p = pymust.getparam("L11-5v")
    p.fc, p.Nelements, p.pitch, p.width, p.kerf, p.bandwidth, p.attenuation = 6e6, 128, 0.3e-3, 0.27e-3, 0.03e-3, 75, 0
    d, a = focus_delays(pr, 15e-3)
    p.TXapodization = a
    xg = np.linspace(-6e-3, 6e-3, 121); zg = np.linspace(3e-3, 30e-3, 136)
    X, Z = np.meshgrid(xg, zg)
    must = pymust.pfield(X, None, Z, d.reshape(1, -1), p)
    must = must[0] if isinstance(must, tuple) else must
    ours = tx_field(pr, d, a, xg, zg)
    ours, must = ours / ours.max(), must / must.max()
    iz = np.argmin(np.abs(zg - 15e-3))

    def fwhm(y, x):
        k = np.where(y >= y.max() / 2)[0]
        return float((x[k[-1]] - x[k[0]]) * 1e3)

    val = {"field_correlation": float(np.corrcoef(ours.ravel(), must.ravel())[0, 1]),
           "lateral_fwhm_ours_mm": fwhm(ours[iz], xg), "lateral_fwhm_must_mm": fwhm(must[iz], xg),
           "peak_depth_ours_mm": float(zg[ours[:, 60].argmax()] * 1e3), "peak_depth_must_mm": float(zg[must[:, 60].argmax()] * 1e3)}
    fig, axs = plt.subplots(1, 4, figsize=(16, 4.2))
    for ax, P, t in ((axs[0], ours, "Our simulator"), (axs[1], must, "PyMUST pfield (MUST toolbox)")):
        ax.imshow(20 * np.log10(P), cmap="inferno", vmin=-30, vmax=0, aspect="auto",
                  extent=[xg[0] * 1e3, xg[-1] * 1e3, zg[-1] * 1e3, zg[0] * 1e3])
        ax.set_title(t); ax.set_xlabel("Lateral (mm)"); ax.set_ylabel("Depth (mm)")
    axs[2].plot(xg * 1e3, ours[iz], color=ORANGE, lw=2, label="Ours")
    axs[2].plot(xg * 1e3, must[iz], "k--", label="MUST")
    axs[2].set_title(f"Lateral profile at focus: FWHM {val['lateral_fwhm_ours_mm']:.2f} vs {val['lateral_fwhm_must_mm']:.2f} mm", fontsize=9)
    axs[3].plot(zg * 1e3, ours[:, 60], color=ORANGE, lw=2, label="Ours")
    axs[3].plot(zg * 1e3, must[:, 60], "k--", label="MUST")
    axs[3].set_title("Axial profile on the beam axis", fontsize=9)
    for ax in axs[2:]:
        ax.legend(); ax.grid(alpha=0.3); ax.set_xlabel("mm")
    fig.suptitle(f"Validation: focused transmit (F = 15 mm, 6 MHz), field correlation r = {val['field_correlation']:.3f}", fontweight="bold")
    fig.tight_layout(); fig.savefig(FIG / "beam_validation_must.png", dpi=150); plt.close(fig)
    return val


def sweep_summary(res, kind, levels, paper):
    d = by(res, kind, "roi_entropy")
    x = np.repeat(np.arange(len(levels)), [len(d[l]) for l in levels])
    y = np.concatenate([d[l] for l in levels])
    rho, p = stats.spearmanr(x, y)
    means = [float(d[l].mean()) for l in levels]
    return {"levels": list(levels), "ours_mean": means, "ours_sd": [float(d[l].std(ddof=1)) if len(d[l]) > 1 else 0.0 for l in levels],
            "paper": paper, "ours_change": means[-1] - means[0], "paper_change": paper[-1] - paper[0],
            "spearman_rho": float(rho), "spearman_p": float(p)}


def fig_sweep(kind, levels, labels, s, title, fname, xlabel):
    fig = plt.figure(figsize=(16, 7.2))
    gs = fig.add_gridspec(2, 5, width_ratios=[1, 1, 1, 1, 1.5], wspace=0.45)
    hax = []
    for j, lv in enumerate(levels):
        c = _cache(kind, lv)
        _show_b(fig.add_subplot(gs[0, j]), c["rf"], c["z"], tgc_db_cm=2 * 0.3 * 6, title=labels[j])
        hax.append(fig.add_subplot(gs[1, j]))
        im = _show_h(hax[-1], c["h"], c["zc"], c["xc"], "Entropy, SL = 1")
    ax = fig.add_subplot(gs[:, 4])
    xi = np.arange(len(levels)); w = 0.38
    ax.bar(xi - w / 2, s["paper"], w, color=GREY, label="Paper (agar phantom)")
    ax.bar(xi + w / 2, s["ours_mean"], w, yerr=s["ours_sd"], capsize=4, color=ORANGE, label="Ours (array simulation)")
    ax.set_xticks(xi, labels, fontsize=9); ax.set_xlabel(xlabel); ax.set_ylabel("ROI entropy at focus (bits)")
    lo = min(min(s["paper"]), min(s["ours_mean"])) - 0.25
    ax.set_ylim(lo, max(max(s["paper"]), max(s["ours_mean"])) + 0.15)
    ax.set_title(f"Spearman ρ = {s['spearman_rho']:+.2f} ({_p(s['spearman_p'])})", fontsize=10)
    ax.legend(fontsize=9); ax.grid(axis="y", alpha=0.3)
    fig.colorbar(im, ax=hax, shrink=0.8, label="bits")
    fig.suptitle(title, fontweight="bold")
    fig.savefig(FIG / fname, dpi=130, bbox_inches="tight"); plt.close(fig)


def summary_C(res):
    out = {}
    for lv in TYPE_C:
        rr = [r for r in res if r["kind"] == "C" and r["level"] == lv]
        out[lv] = {k: (float(np.mean([r[k] for r in rr])), float(np.std([r[k] for r in rr], ddof=1)) if len(rr) > 1 else 0.0)
                   for k in ("env_slope_per_mm", "env_slope_db_per_mm", "entropy_slope_per_mm", "roi_entropy")}
    return out


def fig_C(res, sC):
    fig, axs = plt.subplots(1, 4, figsize=(17, 4.4))
    cols = ["#1b9aaa", "#2a6f97", "#f2b134", "#e8590c"]
    for (lv, al), col in zip(TYPE_C.items(), cols):
        r0 = [r for r in res if r["kind"] == "C" and r["level"] == lv][0]
        axs[0].plot(r0["env_z"], np.array(r0["env_profile"]), color=col, label=f"{lv} % lipid ({al} dB/cm/MHz)")
        axs[1].plot(r0["h_z"], r0["h_profile"], color=col, label=f"{lv} %")
    axs[0].set_title("Envelope amplitude vs depth (no TGC)"); axs[0].set_xlabel("Depth (mm)"); axs[0].set_ylabel("Envelope (a.u.)"); axs[0].legend(fontsize=7)
    axs[1].set_title("SL = 1 entropy vs depth"); axs[1].set_xlabel("Depth (mm)"); axs[1].set_ylabel("bits")
    axs[1].set_ylim(np.min(axs[1].get_ylim()) - 0.2, np.max(axs[1].get_ylim()) + 0.2)
    c = _cache("C", 20)
    _show_b(axs[2], c["rf"], c["z"], title="B-mode, 20 % lipid (no TGC)")
    im = _show_h(axs[3], c["h"], c["zc"], c["xc"], "Entropy, 20 % lipid")
    fig.colorbar(im, ax=axs[3], shrink=0.8)
    e, h = sC[20]["env_slope_db_per_mm"][0], sC[20]["entropy_slope_per_mm"][0]
    fig.suptitle(f"Type C (attenuation): at 20 % lipid the echo falls {e:.2f} dB/mm but entropy changes only {h:+.4f} bits/mm", fontweight="bold")
    for a in axs[:2]:
        a.grid(alpha=0.3)
    fig.savefig(FIG / "phantom_C_attenuation.png", dpi=130, bbox_inches="tight"); plt.close(fig)


def summary_D(res):
    f20 = by(res, "D", "roi_entropy_F20")
    f30 = by(res, "D", "roi_entropy_F30")[6.0]
    bg = by(res, "D", "bg_entropy_F20")
    names = dict(zip(TYPE_D_FREQ, ["VL", "L", "M", "H", "VH"]))
    anova = stats.f_oneway(*[f20[f] for f in TYPE_D_FREQ]) if all(len(f20[f]) > 1 for f in TYPE_D_FREQ) else None
    tt = stats.ttest_ind(f20[6.0], f30) if len(f30) > 1 else None
    return {"freq_MHz": list(TYPE_D_FREQ), "names": [names[f] for f in TYPE_D_FREQ],
            "ours_mean": [float(f20[f].mean()) for f in TYPE_D_FREQ],
            "ours_sd": [float(f20[f].std(ddof=1)) if len(f20[f]) > 1 else 0.0 for f in TYPE_D_FREQ],
            "ours_nonfocused": (float(f30.mean()), float(f30.std(ddof=1)) if len(f30) > 1 else 0.0),
            "ours_background": [float(bg[f].mean()) for f in TYPE_D_FREQ],
            "paper": [PAPER["D"][names[f]] for f in TYPE_D_FREQ], "paper_nonfocused": PAPER["D"]["M_nonfocused"],
            "anova_p_freq": float(anova.pvalue) if anova else None, "ttest_p_focus": float(tt.pvalue) if tt else None}


def fig_D(sD):
    c5 = _cache("D", 6.0)
    fig = plt.figure(figsize=(16, 7))
    gs = fig.add_gridspec(2, 3, width_ratios=[1, 1, 1.6])
    ell = dict(width=2 * MASS_D["ax"] * 1e3, height=2 * MASS_D["az"] * 1e3, fill=False, ec="w", ls="--", lw=0.8)
    from matplotlib.patches import Ellipse
    for row, (rf, h, t) in enumerate(((c5["rf"], c5["h"], "focus 20 mm (on the mass)"), (c5["rf30"], c5["h30"], "focus 30 mm (mass out of focus)"))):
        a = fig.add_subplot(gs[row, 0]); _show_b(a, rf, c5["z"], tgc_db_cm=2 * 0.3 * 6, title="B-mode, 6 MHz, " + t)
        b = fig.add_subplot(gs[row, 1]); im = _show_h(b, h, c5["zc"], c5["xc"], "Entropy SL = 1, " + t)
        b.add_patch(Ellipse((0, 16), **ell))
    ax = fig.add_subplot(gs[:, 2])
    lab = sD["names"] + ["M\n(non-focused)"]
    xi = np.arange(len(lab)); w = 0.38
    ax.bar(xi - w / 2, sD["paper"] + [sD["paper_nonfocused"]], w, color=GREY, label="Paper (breast phantom)")
    ax.bar(xi + w / 2, sD["ours_mean"] + [sD["ours_nonfocused"][0]], w, yerr=sD["ours_sd"] + [sD["ours_nonfocused"][1]],
           capsize=4, color=ORANGE, label="Ours (array simulation)")
    ax.set_xticks(xi, lab); ax.set_ylabel("Entropy inside the mass (bits)")
    vals = sD["paper"] + sD["ours_mean"] + [sD["ours_nonfocused"][0], sD["paper_nonfocused"]]
    ax.set_ylim(min(vals) - 0.3, max(vals) + 0.2)
    ttl = "Frequency: VL 5, L 5.5, M 6, H 7.5, VH 8 MHz"
    if sD["anova_p_freq"] is not None:
        ttl += f"\nANOVA across frequency: {_p(sD['anova_p_freq'])} · focus effect t-test: {_p(sD['ttest_p_focus'])}"
    ax.set_title(ttl, fontsize=10); ax.legend(fontsize=9); ax.grid(axis="y", alpha=0.3)
    fig.suptitle("Type D: mass imaged at 5-8 MHz with focus on the mass, and out of focus", fontweight="bold")
    fig.savefig(FIG / "phantom_D_frequency_focus.png", dpi=130, bbox_inches="tight"); plt.close(fig)


def summary_E(res):
    out = {}
    for mode in ("focused", "planewave"):
        out[mode] = {sl: (float(np.mean([r[f"{mode}_ring_SL{sl}"] for r in res if r["kind"] == "E"])),
                          float(np.std([r[f"{mode}_ring_SL{sl}"] for r in res if r["kind"] == "E"], ddof=1)) if sum(r["kind"] == "E" for r in res) > 1 else 0.0)
                     for sl in (1, 2, 3, 4)}
    return out


def fig_E(sE):
    c = _cache("E", 0)
    fig = plt.figure(figsize=(17, 7.4))
    gs = fig.add_gridspec(2, 5, width_ratios=[1, 1, 1, 1, 1.5], wspace=0.45)
    for row, (mode, t) in enumerate((("focused", "Focused linear scan (F = 16 mm)"), ("planewave", "Steered plane waves, 7 angles −10°…10°"))):
        _show_b(fig.add_subplot(gs[row, 0]), c[f"{mode}_rf"], c["z"], tgc_db_cm=2 * 0.3 * 6, title=t)
        for k, sl in enumerate((1, 2, 4)):
            a = fig.add_subplot(gs[row, k + 1])
            im = _show_h(a, c[f"{mode}_h{sl}"], c[f"{mode}_zc{sl}"], c[f"{mode}_xc{sl}"], f"Entropy SL = {sl}")
            a.add_patch(plt.Circle((0, 16), 5, fill=False, ec="w", ls="--", lw=0.8))
    ax = fig.add_subplot(gs[:, 4])
    xi = np.arange(4); w = 0.38
    for off, mode, col, lab in ((-w / 2, "focused", TEAL, "Focused scan"), (w / 2, "planewave", ORANGE, "Plane-wave compounding")):
        ax.bar(xi + off, [sE[mode][sl][0] for sl in (1, 2, 3, 4)], w, yerr=[sE[mode][sl][1] for sl in (1, 2, 3, 4)],
               capsize=4, color=col, label=lab)
    ax.set_xticks(xi, [f"SL = {s}" for s in (1, 2, 3, 4)]); ax.set_ylabel("Boundary ring depth (bits)")
    ax.set_title("Edge artifact vs window size, both transmit modes", fontsize=10); ax.legend(loc="upper left"); ax.grid(axis="y", alpha=0.3)
    ax.set_ylim(0, 2.0)
    fig.suptitle("Beyond the paper: boundary artifact with focused vs steered plane-wave imaging", fontweight="bold")
    fig.savefig(FIG / "phantom_E_steering_boundary.png", dpi=130, bbox_inches="tight"); plt.close(fig)


def fig_deck():
    """Compact image strips for the slides (the bar charts are drawn natively in PowerPoint)."""
    out = FIG / "deck"
    out.mkdir(exist_ok=True)

    def strip(kind, levels, labels, fname):
        fig, axs = plt.subplots(2, len(levels), figsize=(3.1 * len(levels), 6.2))
        for j, lv in enumerate(levels):
            c = _cache(kind, lv)
            _show_b(axs[0, j], c["rf"], c["z"], tgc_db_cm=2 * 0.3 * 6, title=labels[j])
            _show_h(axs[1, j], c["h"], c["zc"], c["xc"], "Entropy, SL = 1")
        for a in axs.ravel():
            a.tick_params(labelsize=8)
        fig.tight_layout(); fig.savefig(out / fname, dpi=130); plt.close(fig)

    strip("A", TYPE_A, [f"{int(d)} beads/mm²" for d in TYPE_A], "deck_A_maps.png")
    strip("B", list(TYPE_B), [f"{w} g beads" for w in TYPE_B], "deck_B_maps.png")
    c = _cache("D", 6.0)
    from matplotlib.patches import Ellipse
    fig, axs = plt.subplots(2, 2, figsize=(6.4, 6.4))
    for row, (rf, h, t) in enumerate(((c["rf"], c["h"], "focus 20 mm"), (c["rf30"], c["h30"], "focus 30 mm"))):
        _show_b(axs[row, 0], rf, c["z"], tgc_db_cm=2 * 0.3 * 6, title="B-mode, " + t)
        _show_h(axs[row, 1], h, c["zc"], c["xc"], "Entropy SL = 1, " + t)
        axs[row, 1].add_patch(Ellipse((0, 16), width=2 * MASS_D["ax"] * 1e3, height=2 * MASS_D["az"] * 1e3, fill=False, ec="w", ls="--", lw=0.8))
    for a in axs.ravel():
        a.tick_params(labelsize=8)
    fig.tight_layout(); fig.savefig(out / "deck_D_maps.png", dpi=130); plt.close(fig)
    c = _cache("E", 0)
    fig, axs = plt.subplots(2, 3, figsize=(9.3, 6.2))
    for row, (mode, t) in enumerate((("focused", "Focused scan"), ("planewave", "Plane waves ±10°"))):
        _show_b(axs[row, 0], c[f"{mode}_rf"], c["z"], tgc_db_cm=2 * 0.3 * 6, title="B-mode, " + t)
        for k, sl in enumerate((1, 4)):
            _show_h(axs[row, k + 1], c[f"{mode}_h{sl}"], c[f"{mode}_zc{sl}"], c[f"{mode}_xc{sl}"], f"{t}, SL = {sl}")
            axs[row, k + 1].add_patch(plt.Circle((0, 16), 5, fill=False, ec="w", ls="--", lw=0.8))
    for a in axs.ravel():
        a.tick_params(labelsize=8)
    fig.tight_layout(); fig.savefig(out / "deck_E_maps.png", dpi=130); plt.close(fig)


def main():
    FIG.mkdir(parents=True, exist_ok=True)
    res = load()
    summ = {}
    fig_beams()
    summ["validation_vs_MUST"] = fig_validation()
    summ["A"] = sweep_summary(res, "A", TYPE_A, PAPER["A"])
    fig_sweep("A", TYPE_A, [f"{int(d)} /mm²" for d in TYPE_A], summ["A"],
              "Type A: number density of strong scatterers (6 MHz, focus 10 mm)", "phantom_A_density.png", "Glass-bead density")
    summ["B"] = sweep_summary(res, "B", list(TYPE_B), PAPER["B"])
    fig_sweep("B", list(TYPE_B), [f"{w} g" for w in TYPE_B], summ["B"],
              "Type B: glass beads added to a dense background (inhomogeneity, 6 MHz, focus 10 mm)", "phantom_B_inhomogeneity.png", "Glass beads added")
    summ["C"] = summary_C(res)
    summ["C_paper"] = PAPER["C_slopes"]
    fig_C(res, summ["C"])
    summ["D"] = summary_D(res)
    fig_D(summ["D"])
    summ["E"] = summary_E(res)
    fig_E(summ["E"])
    fig_deck()
    SUMMARY.write_text(json.dumps(summ, indent=1, default=float))
    print(json.dumps(summ, indent=1, default=float))


if __name__ == "__main__":
    main()
