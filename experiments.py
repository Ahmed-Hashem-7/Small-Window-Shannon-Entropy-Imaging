"""Reproduce the four simulation experiments (E1-E4) from Tsui et al. (2017, srep41004).

Experiments
-----------
E1: Type-I phantoms (scatterer density 2, 4, 8, 16 / mm^2), 5x5 mm ROI entropy
    mean +/- SD over 5 seeds for SL = 1..4, linear slope, and Spearman correlation.
E2: Type-II phantoms (16/mm^2 background + 1/mm^2 strong scatterers with RSC
    2, 4, 6, 8), 5x5 mm ROI entropy mean +/- SD over 5 seeds for SL = 1..4,
    linear slope, and Spearman correlation.
E3: Type-III inclusion phantom (1 cm circle, RSC 0.1 inside vs 1.0 outside,
    16/mm^2 everywhere), radial entropy profile across the edge, dip depth,
    width at half depth, and boundary-excluded contrast & CNR for SL = 1..4.
E4: Histogram bin sensitivity (32, 64, 128 bins; window-specific and fixed
    bin edges) across E1, E2, and E3.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import curve_fit
from scipy.stats import linregress, spearmanr

from config import DYN_RANGE_DB, PULSE_LEN, SIZE
from entropy import BIN_OPTIONS, DEFAULT_BINS, entropy_map, make_bin_edges
from phantoms import (
    TYPE1_DENSITIES,
    TYPE2_RSC_WEIGHTS,
    TYPE3_CENTER_MM,
    TYPE3_RADIUS_MM,
    Phantom,
    make_type1_phantom,
    make_type2_phantom,
    make_type3_phantom,
)
from psf_rf import bmode, make_psf, simulate_rf, verify_psf

FIGURES_DIR = Path(__file__).resolve().parent / "figures"
FIG_DPI = 150
SL_VALUES = (1, 2, 3, 4)
SEEDS = (0, 1, 2, 3, 4)
ROI_BOUNDS_MM = (12.5, 17.5)  # 5 x 5 mm centred at (15, 15) mm
BOUNDARY_BAND_HALF_MM = 2.5   # Excludes r in [2.5, 7.5] mm around r = 5.0 mm edge
RADIAL_EDGES_MM = np.arange(0.0, 12.5, 0.5)
RADIAL_CENTERS_MM = 0.5 * (RADIAL_EDGES_MM[:-1] + RADIAL_EDGES_MM[1:])
ENTROPY_DISPLAY_RANGE = (4.0, 6.0)  # Shared paper colorbar [4.0, 6.0] bits (srep41004 Figs. 1, 4, 6)


@dataclass
class SweepStats:
    """Summary statistics for a parametric sweep (E1 or E2) across SL = 1..4."""

    param_name: str
    param_values: tuple[float, ...]
    bins: int
    bin_mode: str
    means: dict[int, np.ndarray]
    stds: dict[int, np.ndarray]
    slopes: dict[int, float]
    spearman_rho: dict[int, float]
    spearman_p: dict[int, float]
    raw_roi_values: dict[int, np.ndarray]  # shape (len(param_values), len(SEEDS))


@dataclass
class InclusionStats:
    """Summary statistics for the Type-III inclusion boundary study (E3)."""

    bins: int
    bin_mode: str
    radial_r_mm: np.ndarray
    radial_profiles_mean: dict[int, np.ndarray]
    radial_profiles_std: dict[int, np.ndarray]
    dip_depth: dict[int, float]
    dip_r_mm: dict[int, float]
    dip_width_half_mm: dict[int, float]
    contrast_mean: dict[int, float]
    contrast_std: dict[int, float]
    cnr_mean: dict[int, float]
    cnr_std: dict[int, float]


def _resolve_edges(rf: np.ndarray, bins: int, bin_mode: str) -> np.ndarray | None:
    """Return bin edges for 'window_specific' (None) or 'fixed' histogram modes."""
    if bin_mode == "window_specific":
        return None
    if bin_mode == "fixed_max":
        peak = float(np.max(np.abs(rf)))
        if peak <= 0.0:
            raise ValueError("RF amplitude is identically zero")
        return np.linspace(-peak, peak, bins + 1)
    if bin_mode == "fixed_4sigma":
        return make_bin_edges(rf, bins=bins, n_sigma=4.0)
    raise ValueError(f"Unknown bin_mode: {bin_mode!r}")


def _extract_roi_mean(
    h_map: np.ndarray,
    zc: np.ndarray,
    xc: np.ndarray,
    bounds_mm: tuple[float, float] = ROI_BOUNDS_MM,
) -> float:
    """Compute mean entropy inside the square [low, high]^2 mm ROI."""
    low, high = bounds_mm
    mz = (zc >= low) & (zc <= high)
    mx = (xc >= low) & (xc <= high)
    if not np.any(mz) or not np.any(mx):
        raise ValueError(f"ROI {bounds_mm} contains no window centres")
    return float(np.mean(h_map[np.ix_(mz, mx)]))


def _simulate_condition_bank(
    param_values: tuple[float, ...],
    phantom_fn: Callable[[float, int], Phantom],
    psf: np.ndarray,
    seed_offset: int,
) -> dict[float, list[np.ndarray]]:
    """Simulate RF matrices for every (parameter, seed) pair."""
    rf_bank: dict[float, list[np.ndarray]] = {}
    for val in param_values:
        rf_bank[val] = [
            simulate_rf(phantom_fn(val, seed_offset + s).scatterers, psf)
            for s in SEEDS
        ]
    return rf_bank


def _evaluate_sweep(
    rf_bank: dict[float, list[np.ndarray]],
    param_name: str,
    param_values: tuple[float, ...],
    bins: int,
    bin_mode: str,
    capture_seed0_maps: bool = False,
) -> tuple[SweepStats, dict[tuple[int, float], tuple[np.ndarray, np.ndarray, np.ndarray]]]:
    """Compute E1/E2 ROI mean +/- SD, OLS slope, and Spearman correlation."""
    n_p = len(param_values)
    n_s = len(SEEDS)
    means: dict[int, np.ndarray] = {}
    stds: dict[int, np.ndarray] = {}
    slopes: dict[int, float] = {}
    rhos: dict[int, float] = {}
    pvals: dict[int, float] = {}
    raw_roi: dict[int, np.ndarray] = {}
    seed0_maps: dict[tuple[int, float], tuple[np.ndarray, np.ndarray, np.ndarray]] = {}

    for sl in SL_VALUES:
        roi_mat = np.empty((n_p, n_s), dtype=np.float64)
        for i_p, val in enumerate(param_values):
            for i_s, rf in enumerate(rf_bank[val]):
                edges = _resolve_edges(rf, bins=bins, bin_mode=bin_mode)
                h_map, zc, xc = entropy_map(rf, sl=sl, bins=bins, edges=edges)
                roi_mat[i_p, i_s] = _extract_roi_mean(h_map, zc, xc)
                if capture_seed0_maps and i_s == 0:
                    seed0_maps[(sl, val)] = (h_map, zc, xc)

        raw_roi[sl] = roi_mat
        means[sl] = roi_mat.mean(axis=1)
        stds[sl] = roi_mat.std(axis=1, ddof=1)

        x_all = np.repeat(np.asarray(param_values, dtype=np.float64), n_s)
        y_all = roi_mat.ravel()
        slopes[sl] = float(linregress(x_all, y_all).slope)
        rho, pval = spearmanr(x_all, y_all)
        rhos[sl] = float(rho)
        pvals[sl] = float(pval)

    stats = SweepStats(
        param_name=param_name,
        param_values=param_values,
        bins=bins,
        bin_mode=bin_mode,
        means=means,
        stds=stds,
        slopes=slopes,
        spearman_rho=rhos,
        spearman_p=pvals,
        raw_roi_values=raw_roi,
    )
    return stats, seed0_maps


def _radial_profile_single(
    h_map: np.ndarray,
    zc: np.ndarray,
    xc: np.ndarray,
    center_mm: tuple[float, float] = TYPE3_CENTER_MM,
) -> np.ndarray:
    """Average entropy map values within radial annuli around the inclusion centre."""
    r = np.hypot(zc[:, None] - center_mm[0], xc[None, :] - center_mm[1])
    prof = np.full(RADIAL_CENTERS_MM.size, np.nan, dtype=np.float64)
    for idx in range(RADIAL_CENTERS_MM.size):
        in_bin = (r >= RADIAL_EDGES_MM[idx]) & (r < RADIAL_EDGES_MM[idx + 1])
        if np.any(in_bin):
            prof[idx] = float(np.mean(h_map[in_bin]))
    return prof


def _measure_dip(r_centers: np.ndarray, mean_profile: np.ndarray) -> tuple[float, float, float]:
    """Compute (dip_depth, r_dip_mm, width_at_half_depth_mm) across the inclusion edge."""
    valid = ~np.isnan(mean_profile)
    rv = r_centers[valid]
    pv = mean_profile[valid]

    in_mask = rv < (TYPE3_RADIUS_MM - BOUNDARY_BAND_HALF_MM)
    bg_mask = rv > (TYPE3_RADIUS_MM + BOUNDARY_BAND_HALF_MM)
    baseline = 0.5 * (float(np.mean(pv[in_mask])) + float(np.mean(pv[bg_mask])))

    r_fine = np.linspace(float(rv[0]), float(rv[-1]), 1000)
    p_fine = np.interp(r_fine, rv, pv)

    edge_band = (r_fine >= 2.0) & (r_fine <= 8.0)
    idx_min = int(np.argmin(np.where(edge_band, p_fine, np.inf)))
    r_dip = float(r_fine[idx_min])
    dip_depth = max(0.0, baseline - float(p_fine[idx_min]))
    if dip_depth <= 0.0:
        return 0.0, r_dip, 0.0

    half_level = baseline - 0.5 * dip_depth
    left_cross = np.where((r_fine < r_dip) & (p_fine >= half_level))[0]
    right_cross = np.where((r_fine > r_dip) & (p_fine >= half_level))[0]
    if left_cross.size == 0 or right_cross.size == 0:
        return dip_depth, r_dip, float("nan")

    width_half = float(r_fine[right_cross[0]] - r_fine[left_cross[-1]])
    return dip_depth, r_dip, width_half


def _evaluate_inclusion(
    rf_list: list[np.ndarray],
    bins: int,
    bin_mode: str,
    capture_seed0_maps: bool = False,
) -> tuple[InclusionStats, dict[int, tuple[np.ndarray, np.ndarray, np.ndarray]]]:
    """Evaluate radial profile, dip metrics, and boundary-excluded contrast & CNR (E3)."""
    zc_c, xc_c = TYPE3_CENTER_MM
    r_in_max = TYPE3_RADIUS_MM - BOUNDARY_BAND_HALF_MM
    r_bg_min = TYPE3_RADIUS_MM + BOUNDARY_BAND_HALF_MM

    prof_mean: dict[int, np.ndarray] = {}
    prof_std: dict[int, np.ndarray] = {}
    dip_depth: dict[int, float] = {}
    dip_r: dict[int, float] = {}
    dip_width: dict[int, float] = {}
    contrast_mean: dict[int, float] = {}
    contrast_std: dict[int, float] = {}
    cnr_mean: dict[int, float] = {}
    cnr_std: dict[int, float] = {}
    seed0_maps: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}

    for sl in SL_VALUES:
        seed_profs = []
        contrasts = []
        cnrs = []
        for i_s, rf in enumerate(rf_list):
            edges = _resolve_edges(rf, bins=bins, bin_mode=bin_mode)
            h_map, zc, xc = entropy_map(rf, sl=sl, bins=bins, edges=edges)
            if capture_seed0_maps and i_s == 0:
                seed0_maps[sl] = (h_map, zc, xc)

            seed_profs.append(_radial_profile_single(h_map, zc, xc))

            r = np.hypot(zc[:, None] - zc_c, xc[None, :] - xc_c)
            in_vals = h_map[r < r_in_max]
            bg_vals = h_map[r > r_bg_min]
            mu_in = float(np.mean(in_vals))
            mu_bg = float(np.mean(bg_vals))
            sd_in = float(np.std(in_vals, ddof=1))
            sd_bg = float(np.std(bg_vals, ddof=1))

            contrasts.append(mu_in - mu_bg)
            denom = float(np.sqrt(sd_in**2 + sd_bg**2))
            cnrs.append(abs(mu_in - mu_bg) / denom if denom > 0.0 else 0.0)

        prof_stack = np.vstack(seed_profs)
        valid_cols = np.any(~np.isnan(prof_stack), axis=0)
        mean_p = np.full(RADIAL_CENTERS_MM.size, np.nan, dtype=np.float64)
        std_p = np.full(RADIAL_CENTERS_MM.size, np.nan, dtype=np.float64)
        mean_p[valid_cols] = np.nanmean(prof_stack[:, valid_cols], axis=0)
        std_p[valid_cols] = np.nanstd(prof_stack[:, valid_cols], axis=0, ddof=1)

        prof_mean[sl] = mean_p
        prof_std[sl] = std_p
        depth, r_min, width = _measure_dip(RADIAL_CENTERS_MM, mean_p)
        dip_depth[sl] = depth
        dip_r[sl] = r_min
        dip_width[sl] = width

        contrast_mean[sl] = float(np.mean(contrasts))
        contrast_std[sl] = float(np.std(contrasts, ddof=1))
        cnr_mean[sl] = float(np.mean(cnrs))
        cnr_std[sl] = float(np.std(cnrs, ddof=1))

    stats = InclusionStats(
        bins=bins,
        bin_mode=bin_mode,
        radial_r_mm=RADIAL_CENTERS_MM,
        radial_profiles_mean=prof_mean,
        radial_profiles_std=prof_std,
        dip_depth=dip_depth,
        dip_r_mm=dip_r,
        dip_width_half_mm=dip_width,
        contrast_mean=contrast_mean,
        contrast_std=contrast_std,
        cnr_mean=cnr_mean,
        cnr_std=cnr_std,
    )
    return stats, seed0_maps


def _fit_exponential(
    x: np.ndarray,
    y: np.ndarray,
    increasing: bool = False,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Fit exponential curve matching srep41004 Figs. 2, 3, and 5; return (x_dense, y_dense, r)."""
    x_arr = np.asarray(x, dtype=np.float64)
    y_arr = np.asarray(y, dtype=np.float64)
    x_dense = np.linspace(float(x_arr[0]), float(x_arr[-1]), 200)

    def _decay(xv: np.ndarray, y0: float, a: float, b: float) -> np.ndarray:
        return y0 + a * np.exp(-b * xv)

    def _saturate(xv: np.ndarray, y0: float, a: float, b: float) -> np.ndarray:
        return y0 + a * (1.0 - np.exp(-b * xv))

    fn = _saturate if increasing else _decay
    p0 = (
        [float(y_arr[0]) - 0.5, max(float(y_arr[-1] - y_arr[0]), 0.1), 0.5]
        if increasing
        else [float(y_arr[-1]) - 0.2, max(float(y_arr[0] - y_arr[-1]), 0.1), 0.25]
    )
    try:
        popt, _ = curve_fit(
            fn,
            x_arr,
            y_arr,
            p0=p0,
            bounds=([-np.inf, 0.0, 1e-4], [np.inf, 5.0, 5.0]),
            maxfev=5000,
        )
        y_hat = fn(x_arr, *popt)
        y_dense = fn(x_dense, *popt)
        r = float(np.corrcoef(y_arr, y_hat)[0, 1]) if np.std(y_hat) > 0 else 0.0
    except Exception:
        coeffs = np.polyfit(x_arr, y_arr, 1)
        y_hat = np.polyval(coeffs, x_arr)
        y_dense = np.polyval(coeffs, x_dense)
        r = float(np.corrcoef(y_arr, y_hat)[0, 1])
    return x_dense, y_dense, r


def _map_extent(zc: np.ndarray, xc: np.ndarray) -> list[float]:
    """imshow extent [left, right, bottom, top] (mm) that places each entropy pixel at its window centre."""
    step_x = float(xc[1] - xc[0]) if xc.size > 1 else 0.0
    step_z = float(zc[1] - zc[0]) if zc.size > 1 else 0.0
    return [
        float(xc[0]) - 0.5 * step_x,
        float(xc[-1]) + 0.5 * step_x,
        float(zc[-1]) + 0.5 * step_z,
        float(zc[0]) - 0.5 * step_z,
    ]


def _plot_sweep_maps(
    bmodes: dict[float, np.ndarray],
    maps: dict[tuple[int, float], tuple[np.ndarray, np.ndarray, np.ndarray]],
    param_values: tuple[float, ...],
    col_labels: list[str],
    title: str,
    out_name: str,
) -> Path:
    """Plot B-mode row + SL=1..4 entropy rows with the paper's shared [4, 6] colour scale."""
    vmin, vmax = ENTROPY_DISPLAY_RANGE

    n_cols = len(param_values)
    fig, axes = plt.subplots(5, n_cols, figsize=(3.1 * n_cols + 1.1, 13.5), dpi=FIG_DPI, sharex=True, sharey=True)

    b_im = None
    h_im = None
    for j, (val, label) in enumerate(zip(param_values, col_labels)):
        ax_b = axes[0, j]
        b_im = ax_b.imshow(
            bmodes[val] + DYN_RANGE_DB,
            extent=[0.0, SIZE, SIZE, 0.0],
            cmap="gray",
            vmin=0.0,
            vmax=DYN_RANGE_DB,
            aspect="equal",
        )
        ax_b.set_title(label, fontsize=10, fontweight="bold")
        if j == 0:
            ax_b.set_ylabel("B-mode\nDepth (mm)")

        for i, sl in enumerate(SL_VALUES, start=1):
            ax = axes[i, j]
            h_map, zc, xc = maps[(sl, val)]
            h_im = ax.imshow(
                h_map,
                extent=_map_extent(zc, xc),
                cmap="jet",
                vmin=vmin,
                vmax=vmax,
                interpolation="bicubic",
                aspect="equal",
            )
            ax.set_xlim(0.0, SIZE)
            ax.set_ylim(SIZE, 0.0)
            if j == 0:
                ax.set_ylabel(f"SL = {sl}\nDepth (mm)")
            if i == len(SL_VALUES):
                ax.set_xlabel("Lateral (mm)")

    fig.suptitle(f"{title} (bicubic display interpolation)", fontsize=11.5, fontweight="bold", y=0.992)
    fig.subplots_adjust(left=0.08, right=0.88, top=0.94, bottom=0.04, wspace=0.08, hspace=0.12)

    cbar_b_ax = fig.add_axes([0.90, 0.785, 0.02, 0.14])
    fig.colorbar(b_im, cax=cbar_b_ax, label="dB")
    cbar_h_ax = fig.add_axes([0.90, 0.08, 0.02, 0.64])
    fig.colorbar(h_im, cax=cbar_h_ax, label="Shannon entropy (bits)")

    out_path = FIGURES_DIR / out_name
    fig.savefig(out_path, dpi=FIG_DPI)
    plt.close(fig)
    return out_path


def _plot_sweep_trends(
    stats: SweepStats,
    x_label: str,
    val_unit_fmt: str,
    title: str,
    out_name: str,
) -> Path:
    """Plot ROI entropy vs SL and ROI entropy vs sweep parameter with slope & Spearman rho."""
    fig, (ax_sl, ax_p) = plt.subplots(1, 2, figsize=(12.0, 4.8), dpi=FIG_DPI)
    sl_arr = np.asarray(SL_VALUES, dtype=np.float64)
    p_arr = np.asarray(stats.param_values, dtype=np.float64)

    for i_p, val in enumerate(stats.param_values):
        y_m = np.array([stats.means[sl][i_p] for sl in SL_VALUES], dtype=np.float64)
        y_s = np.array([stats.stds[sl][i_p] for sl in SL_VALUES], dtype=np.float64)
        xd, yd, r_exp = _fit_exponential(sl_arr, y_m, increasing=False)
        eb = ax_sl.errorbar(
            sl_arr,
            y_m,
            yerr=y_s,
            marker="o",
            ls="none",
            capsize=4,
            lw=1.6,
            label=f"{val_unit_fmt.format(val)} (exp r={r_exp:.2f})",
        )
        ax_sl.plot(xd, yd, "--", lw=1.4, color=eb[0].get_color(), alpha=0.85)
    ax_sl.set_xticks(SL_VALUES)
    ax_sl.set_xlabel("Window side length SL (× pulse length)")
    ax_sl.set_ylabel("5×5 mm ROI entropy (bits)")
    ax_sl.set_title("Entropy vs Window Size (SL) & Exp Fit")
    ax_sl.legend(fontsize=7.6)
    ax_sl.grid(alpha=0.3)

    is_increasing = stats.param_name == "rho"
    for sl in SL_VALUES:
        xd, yd, r_exp = _fit_exponential(p_arr, stats.means[sl], increasing=is_increasing)
        lbl = (
            f"SL={sl}: slope={stats.slopes[sl]:+.4f}, "
            f"$\\rho$={stats.spearman_rho[sl]:+.3f} (p={stats.spearman_p[sl]:.2g}), r={r_exp:.2f}"
        )
        eb = ax_p.errorbar(
            p_arr,
            stats.means[sl],
            yerr=stats.stds[sl],
            marker="s",
            ls="none",
            capsize=4,
            lw=1.6,
            label=lbl,
        )
        ax_p.plot(xd, yd, "--", lw=1.4, color=eb[0].get_color(), alpha=0.85)
    ax_p.set_xticks(stats.param_values)
    ax_p.set_xlabel(x_label)
    ax_p.set_ylabel("5×5 mm ROI entropy (bits)")
    ax_p.set_title(f"Entropy vs {x_label} & Exp Fit")
    ax_p.legend(fontsize=7.2)
    ax_p.grid(alpha=0.3)

    fig.suptitle(title, fontsize=11.5, fontweight="bold")
    fig.tight_layout()
    out_path = FIGURES_DIR / out_name
    fig.savefig(out_path, dpi=FIG_DPI)
    plt.close(fig)
    return out_path


def _plot_e3_maps(
    bmode_img: np.ndarray,
    maps: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray]],
) -> Path:
    """Plot Type-III B-mode and SL=1..4 entropy maps on the shared [4, 6] colour scale."""
    vmin, vmax = ENTROPY_DISPLAY_RANGE

    fig, axes = plt.subplots(1, 5, figsize=(15.5, 3.6), dpi=FIG_DPI, sharex=True, sharey=True)
    circle_kw = dict(fill=False, edgecolor="white", ls="--", lw=1.0)

    b_im = axes[0].imshow(bmode_img + DYN_RANGE_DB, extent=[0.0, SIZE, SIZE, 0.0], cmap="gray", vmin=0.0, vmax=DYN_RANGE_DB, aspect="equal")
    axes[0].add_patch(plt.Circle((TYPE3_CENTER_MM[1], TYPE3_CENTER_MM[0]), TYPE3_RADIUS_MM, **circle_kw))
    axes[0].set_title(f"B-mode ({int(DYN_RANGE_DB)} dB)")
    axes[0].set_xlabel("Lateral (mm)")
    axes[0].set_ylabel("Depth (mm)")

    h_im = None
    for idx, sl in enumerate(SL_VALUES, start=1):
        h_map, zc, xc = maps[sl]
        ax = axes[idx]
        h_im = ax.imshow(
            h_map,
            extent=_map_extent(zc, xc),
            cmap="jet",
            vmin=vmin,
            vmax=vmax,
            interpolation="bicubic",
            aspect="equal",
        )
        ax.add_patch(
            plt.Circle(
                (TYPE3_CENTER_MM[1], TYPE3_CENTER_MM[0]),
                TYPE3_RADIUS_MM,
                fill=False,
                edgecolor="white",
                ls="--",
                lw=0.8,
                alpha=0.6,
            )
        )
        ax.set_xlim(0.0, SIZE)
        ax.set_ylim(SIZE, 0.0)
        ax.set_title(f"SL = {sl}")
        ax.set_xlabel("Lateral (mm)")

    fig.suptitle(
        "E3: Type-III Circular Inclusion (1 cm, RSC 0.1 vs 1.0; bicubic display interpolation)",
        fontweight="bold",
    )
    fig.subplots_adjust(left=0.05, right=0.865, top=0.84, bottom=0.14, wspace=0.08)
    fig.colorbar(b_im, cax=fig.add_axes([0.878, 0.16, 0.012, 0.66]), label="dB")
    fig.colorbar(h_im, cax=fig.add_axes([0.945, 0.16, 0.012, 0.66]), label="Entropy (bits)")

    out_path = FIGURES_DIR / "e3_type3_maps.png"
    fig.savefig(out_path, dpi=FIG_DPI)
    plt.close(fig)
    return out_path


def _plot_e3_profile(stats: InclusionStats) -> Path:
    """Plot radial entropy profile across the inclusion edge and SL dip/CNR summary."""
    fig, (ax_prof, ax_bar) = plt.subplots(1, 2, figsize=(12.2, 4.8), dpi=FIG_DPI)

    r_in_max = TYPE3_RADIUS_MM - BOUNDARY_BAND_HALF_MM
    r_bg_min = TYPE3_RADIUS_MM + BOUNDARY_BAND_HALF_MM
    ax_prof.axvspan(r_in_max, r_bg_min, color="gold", alpha=0.15, label="Excluded boundary band")
    ax_prof.axvline(TYPE3_RADIUS_MM, color="black", ls="--", lw=1.2, label="Circle edge (r = 5.0 mm)")

    for sl in SL_VALUES:
        m = stats.radial_profiles_mean[sl]
        s = stats.radial_profiles_std[sl]
        valid = ~np.isnan(m)
        rv = stats.radial_r_mm[valid]
        mv = m[valid]
        sv = s[valid]
        lbl = f"SL={sl} (depth={stats.dip_depth[sl]:.2f} b, width={stats.dip_width_half_mm[sl]:.2f} mm)"
        ax_prof.plot(rv, mv, marker="o", ms=3.5, lw=1.6, label=lbl)
        ax_prof.fill_between(rv, mv - sv, mv + sv, alpha=0.15)

    ax_prof.set_xlabel("Radial distance from centre r (mm)")
    ax_prof.set_ylabel("Entropy (bits)")
    ax_prof.set_title("Radial Entropy Profile Across Inclusion Edge (5 seeds)")
    ax_prof.legend(fontsize=7.8, loc="lower right")
    ax_prof.grid(alpha=0.3)

    x_pos = np.arange(len(SL_VALUES))
    w = 0.28
    depths = [stats.dip_depth[sl] for sl in SL_VALUES]
    widths = [stats.dip_width_half_mm[sl] for sl in SL_VALUES]
    cnrs = [stats.cnr_mean[sl] for sl in SL_VALUES]

    ax_bar.bar(x_pos - w, depths, width=w, label="Dip depth (bits)")
    ax_bar.bar(x_pos, widths, width=w, label="Width at half depth (mm)")
    ax_bar.bar(x_pos + w, cnrs, width=w, label="Boundary-excluded CNR")
    ax_bar.set_xticks(x_pos)
    ax_bar.set_xticklabels([f"SL={sl}" for sl in SL_VALUES])
    ax_bar.set_ylabel("Metric value")
    ax_bar.set_title("Boundary Dip & Region-Contrast Summary")
    ax_bar.legend(fontsize=8)
    ax_bar.grid(axis="y", alpha=0.3)

    fig.suptitle("E3: Inclusion Boundary Localization vs Window Size", fontweight="bold")
    fig.tight_layout()
    out_path = FIGURES_DIR / "e3_type3_profile.png"
    fig.savefig(out_path, dpi=FIG_DPI)
    plt.close(fig)
    return out_path


def _plot_e4_maps(
    rf_type3_seed0: np.ndarray,
) -> Path:
    """Plot Type-III SL=1 vs SL=4 across 32, 64, 128 bins with shared scale per bin count."""
    fig, axes = plt.subplots(len(BIN_OPTIONS), 2, figsize=(7.6, 9.6), dpi=FIG_DPI, sharex=True, sharey=True)

    for row, bins in enumerate(BIN_OPTIONS):
        pair = {}
        for sl in (1, 4):
            pair[sl] = entropy_map(rf_type3_seed0, sl=sl, bins=bins, edges=None)
        vmax = float(np.log2(bins))
        vmin = vmax - 2.0

        im = None
        for col, sl in enumerate((1, 4)):
            h_map, zc, xc = pair[sl]
            ax = axes[row, col]
            im = ax.imshow(
                h_map,
                extent=_map_extent(zc, xc),
                cmap="jet",
                vmin=vmin,
                vmax=vmax,
                interpolation="bicubic",
                aspect="equal",
            )
            ax.add_patch(
                plt.Circle(
                    (TYPE3_CENTER_MM[1], TYPE3_CENTER_MM[0]),
                    TYPE3_RADIUS_MM,
                    fill=False,
                    edgecolor="white",
                    ls="--",
                    lw=1.0,
                )
            )
            ax.set_xlim(0.0, SIZE)
            ax.set_ylim(SIZE, 0.0)
            if row == 0:
                ax.set_title(f"SL = {sl}", fontweight="bold")
            if col == 0:
                ax.set_ylabel(f"{bins} bins\nDepth (mm)")
            if row == len(BIN_OPTIONS) - 1:
                ax.set_xlabel("Lateral (mm)")

        fig.colorbar(im, ax=axes[row, :].tolist(), fraction=0.035, pad=0.03, label="Entropy (bits)")

    fig.suptitle(
        "E4: Type-III Inclusion Maps Across Bin Counts\n(Shared Scale per B; bicubic display interpolation)",
        fontsize=10.5,
        fontweight="bold",
        y=0.985,
    )
    fig.subplots_adjust(left=0.10, right=0.84, top=0.90, bottom=0.06, wspace=0.08, hspace=0.14)
    out_path = FIGURES_DIR / "e4_bin_sensitivity_maps.png"
    fig.savefig(out_path, dpi=FIG_DPI)
    plt.close(fig)
    return out_path


def _plot_e4_trends(
    e4_results: dict[tuple[str, int], dict[str, SweepStats | InclusionStats]],
) -> Path:
    """Plot E1, E2, and E3 sensitivity across 32, 64, 128 bins for window-specific & fixed modes."""
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.8), dpi=FIG_DPI)
    styles = {"window_specific": "-", "fixed_max": "--"}
    colors = {b: f"C{i}" for i, b in enumerate(BIN_OPTIONS)}

    for mode in ("window_specific", "fixed_max"):
        ls = styles[mode]
        tag = "win" if mode == "window_specific" else "fixed"
        for bins in BIN_OPTIONS:
            s1: SweepStats = e4_results[(mode, bins)]["e1"]  # type: ignore[assignment]
            s2: SweepStats = e4_results[(mode, bins)]["e2"]  # type: ignore[assignment]
            axes[0].errorbar(
                s1.param_values,
                s1.means[1],
                yerr=s1.stds[1],
                color=colors[bins],
                ls=ls,
                marker="o",
                capsize=3,
                lw=1.4,
                label=f"{bins}b ({tag}), $\\rho$={s1.spearman_rho[1]:+.2f}",
            )
            axes[1].errorbar(
                s2.param_values,
                s2.means[1],
                yerr=s2.stds[1],
                color=colors[bins],
                ls=ls,
                marker="s",
                capsize=3,
                lw=1.4,
                label=f"{bins}b ({tag}), $\\rho$={s2.spearman_rho[1]:+.2f}",
            )

    axes[0].set_title("E4-E1 (SL=1): Density Sensitivity")
    axes[0].set_xlabel("Scatterer density (mm$^{-2}$)")
    axes[0].set_ylabel("5×5 mm ROI entropy (bits)")
    axes[0].set_xticks(TYPE1_DENSITIES)
    axes[0].set_ylim(1.5, 7.0)
    axes[0].legend(fontsize=7.0, ncol=2, loc="lower center")
    axes[0].grid(alpha=0.3)

    axes[1].set_title("E4-E2 (SL=1): Strong-Scatterer RSC Sensitivity")
    axes[1].set_xlabel("Strong-scatterer RSC")
    axes[1].set_ylabel("5×5 mm ROI entropy (bits)")
    axes[1].set_xticks(TYPE2_RSC_WEIGHTS)
    axes[1].set_ylim(1.5, 7.0)
    axes[1].legend(fontsize=7.0, ncol=2, loc="lower center")
    axes[1].grid(alpha=0.3)

    for bins in BIN_OPTIONS:
        s3: InclusionStats = e4_results[("window_specific", bins)]["e3"]  # type: ignore[assignment]
        depths = [s3.dip_depth[sl] for sl in SL_VALUES]
        axes[2].plot(
            SL_VALUES,
            depths,
            color=colors[bins],
            marker="^",
            lw=1.6,
            label=f"{bins} bins (SL=4 width={s3.dip_width_half_mm[4]:.2f} mm)",
        )
    axes[2].set_title("E4-E3: Boundary Dip Depth vs SL")
    axes[2].set_xlabel("Window side length SL")
    axes[2].set_ylabel("Dip depth (bits)")
    axes[2].set_xticks(SL_VALUES)
    axes[2].legend(fontsize=7.8)
    axes[2].grid(alpha=0.3)

    fig.suptitle(f"E4: Histogram Bin Count {tuple(BIN_OPTIONS)} and Binning Mode Sensitivity", fontweight="bold")
    fig.tight_layout()
    out_path = FIGURES_DIR / "e4_bin_sensitivity_trends.png"
    fig.savefig(out_path, dpi=FIG_DPI)
    plt.close(fig)
    return out_path


def print_sweep_summary(title: str, stats: SweepStats, unit: str) -> None:
    """Print formatted mean +/- SD, OLS slope, and Spearman rho for E1/E2."""
    print(f"\n=== {title} (bins={stats.bins}, mode={stats.bin_mode}) ===")
    header = "  SL | " + " | ".join(f"{stats.param_name}={v:g}{unit:>5s}" for v in stats.param_values)
    header += " |     Slope | Spearman rho (p)"
    print(header)
    for sl in SL_VALUES:
        cells = " | ".join(
            f"{stats.means[sl][i]:.3f}±{stats.stds[sl][i]:.3f}"
            for i in range(len(stats.param_values))
        )
        print(
            f"  {sl:2d} | {cells} | {stats.slopes[sl]:+9.5f} | "
            f"{stats.spearman_rho[sl]:+6.3f} (p={stats.spearman_p[sl]:.3g})"
        )


def print_inclusion_summary(title: str, stats: InclusionStats) -> None:
    """Print formatted E3 dip depth, half-depth width, contrast, and CNR."""
    print(f"\n=== {title} (bins={stats.bins}, mode={stats.bin_mode}) ===")
    print("  SL | r_dip (mm) | Dip depth (bits) | Width@half (mm) |   Contrast (in-bg) |     CNR (excl. band)")
    for sl in SL_VALUES:
        print(
            f"  {sl:2d} | {stats.dip_r_mm[sl]:10.2f} | {stats.dip_depth[sl]:16.3f} | "
            f"{stats.dip_width_half_mm[sl]:15.2f} | "
            f"{stats.contrast_mean[sl]:+7.3f}±{stats.contrast_std[sl]:.3f}       | "
            f"{stats.cnr_mean[sl]:.3f}±{stats.cnr_std[sl]:.3f}"
        )


def print_e4_summary(e4_results: dict[tuple[str, int], dict[str, SweepStats | InclusionStats]]) -> None:
    """Print formatted E4 histogram bin-count and binning-mode sensitivity summary."""
    print("\n=== E4: Histogram Bin Sensitivity Summary (SL = 1 for E1/E2; SL = 1 & 4 for E3) ===")
    for mode in ("window_specific", "fixed_max"):
        for bins in BIN_OPTIONS:
            s1 = e4_results[(mode, bins)]["e1"]
            s2 = e4_results[(mode, bins)]["e2"]
            s3 = e4_results[(mode, bins)]["e3"]
            assert isinstance(s1, SweepStats) and isinstance(s2, SweepStats) and isinstance(s3, InclusionStats)
            print(
                f"  mode={mode:15s} B={bins:3d} | "
                f"E1(SL=1) rho={s1.spearman_rho[1]:+.3f}, slope={s1.slopes[1]:+.4f} | "
                f"E2(SL=1) rho={s2.spearman_rho[1]:+.3f}, slope={s2.slopes[1]:+.4f} | "
                f"E3 dip(SL1/SL4)={s3.dip_depth[1]:.3f}/{s3.dip_depth[4]:.3f} b, "
                f"CNR(SL1)={s3.cnr_mean[1]:.3f}"
            )


def simulate_rf_banks(psf: np.ndarray) -> tuple[dict[float, list[np.ndarray]], dict[float, list[np.ndarray]], list[np.ndarray]]:
    """Simulate RF matrices once for Type-I (E1), Type-II (E2), and Type-III (E3)."""
    rf_e1 = _simulate_condition_bank(TYPE1_DENSITIES, make_type1_phantom, psf, seed_offset=100)
    rf_e2 = _simulate_condition_bank(TYPE2_RSC_WEIGHTS, make_type2_phantom, psf, seed_offset=200)
    rf_e3 = [simulate_rf(make_type3_phantom(seed=300 + s).scatterers, psf) for s in SEEDS]
    return rf_e1, rf_e2, rf_e3


def run_e1(
    psf: np.ndarray,
    rf_e1: dict[float, list[np.ndarray]] | None = None,
    bins: int = DEFAULT_BINS,
    bin_mode: str = "window_specific",
    capture_seed0_maps: bool = True,
) -> tuple[SweepStats, dict[tuple[int, float], tuple[np.ndarray, np.ndarray, np.ndarray]]]:
    """Run Experiment E1 (Type-I scatterer density sweep)."""
    if rf_e1 is None:
        rf_e1 = _simulate_condition_bank(TYPE1_DENSITIES, make_type1_phantom, psf, seed_offset=100)
    return _evaluate_sweep(
        rf_e1, "rho", TYPE1_DENSITIES, bins=bins, bin_mode=bin_mode, capture_seed0_maps=capture_seed0_maps
    )


def run_e2(
    psf: np.ndarray,
    rf_e2: dict[float, list[np.ndarray]] | None = None,
    bins: int = DEFAULT_BINS,
    bin_mode: str = "window_specific",
    capture_seed0_maps: bool = True,
) -> tuple[SweepStats, dict[tuple[int, float], tuple[np.ndarray, np.ndarray, np.ndarray]]]:
    """Run Experiment E2 (Type-II strong-scatterer RSC sweep)."""
    if rf_e2 is None:
        rf_e2 = _simulate_condition_bank(TYPE2_RSC_WEIGHTS, make_type2_phantom, psf, seed_offset=200)
    return _evaluate_sweep(
        rf_e2, "RSC", TYPE2_RSC_WEIGHTS, bins=bins, bin_mode=bin_mode, capture_seed0_maps=capture_seed0_maps
    )


def run_e3(
    psf: np.ndarray,
    rf_e3: list[np.ndarray] | None = None,
    bins: int = DEFAULT_BINS,
    bin_mode: str = "window_specific",
    capture_seed0_maps: bool = True,
) -> tuple[InclusionStats, dict[int, tuple[np.ndarray, np.ndarray, np.ndarray]]]:
    """Run Experiment E3 (Type-III circular inclusion boundary analysis)."""
    if rf_e3 is None:
        rf_e3 = [simulate_rf(make_type3_phantom(seed=300 + s).scatterers, psf) for s in SEEDS]
    return _evaluate_inclusion(
        rf_e3, bins=bins, bin_mode=bin_mode, capture_seed0_maps=capture_seed0_maps
    )


def run_e4(
    psf: np.ndarray,
    rf_e1: dict[float, list[np.ndarray]],
    rf_e2: dict[float, list[np.ndarray]],
    rf_e3: list[np.ndarray],
    baseline: tuple[SweepStats, SweepStats, InclusionStats] | None = None,
) -> dict[tuple[str, int], dict[str, SweepStats | InclusionStats]]:
    """Run Experiment E4 (32, 64, 128 bins; window-specific and fixed bin edges)."""
    e4_results: dict[tuple[str, int], dict[str, SweepStats | InclusionStats]] = {}
    for mode in ("window_specific", "fixed_max"):
        for bins in BIN_OPTIONS:
            if baseline is not None and mode == "window_specific" and bins == DEFAULT_BINS:
                e4_results[(mode, bins)] = {
                    "e1": baseline[0],
                    "e2": baseline[1],
                    "e3": baseline[2],
                }
                continue
            s1, _ = run_e1(psf, rf_e1=rf_e1, bins=bins, bin_mode=mode, capture_seed0_maps=False)
            s2, _ = run_e2(psf, rf_e2=rf_e2, bins=bins, bin_mode=mode, capture_seed0_maps=False)
            s3, _ = run_e3(psf, rf_e3=rf_e3, bins=bins, bin_mode=mode, capture_seed0_maps=False)
            e4_results[(mode, bins)] = {"e1": s1, "e2": s2, "e3": s3}
    return e4_results


def save_all_figures(
    rf_e1: dict[float, list[np.ndarray]],
    rf_e2: dict[float, list[np.ndarray]],
    rf_e3: list[np.ndarray],
    e1_stats: SweepStats,
    e1_maps: dict[tuple[int, float], tuple[np.ndarray, np.ndarray, np.ndarray]],
    e2_stats: SweepStats,
    e2_maps: dict[tuple[int, float], tuple[np.ndarray, np.ndarray, np.ndarray]],
    e3_stats: InclusionStats,
    e3_maps: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray]],
    e4_results: dict[tuple[str, int], dict[str, SweepStats | InclusionStats]],
) -> list[Path]:
    """Generate and save all E1-E4 PNG figures at 150 dpi."""
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    bmodes_e1 = {d: bmode(rf_e1[d][0], dr=DYN_RANGE_DB) for d in TYPE1_DENSITIES}
    bmodes_e2 = {c: bmode(rf_e2[c][0], dr=DYN_RANGE_DB) for c in TYPE2_RSC_WEIGHTS}
    bmode_e3 = bmode(rf_e3[0], dr=DYN_RANGE_DB)

    return [
        _plot_sweep_maps(
            bmodes_e1,
            e1_maps,
            TYPE1_DENSITIES,
            [f"{int(d)} scatterers/mm$^2$" for d in TYPE1_DENSITIES],
            "E1: Type-I Phantoms (B-mode & Entropy Maps, Shared Colour Scale)",
            "e1_type1_maps.png",
        ),
        _plot_sweep_trends(
            e1_stats,
            "Scatterer density (mm$^{-2}$)",
            "{:g} /mm$^2$",
            "E1: Type-I ROI Entropy vs SL and Scatterer Density (5 seeds)",
            "e1_type1_trends.png",
        ),
        _plot_sweep_maps(
            bmodes_e2,
            e2_maps,
            TYPE2_RSC_WEIGHTS,
            [f"Strong RSC = {int(c)}" for c in TYPE2_RSC_WEIGHTS],
            "E2: Type-II Phantoms (B-mode & Entropy Maps, Shared Colour Scale)",
            "e2_type2_maps.png",
        ),
        _plot_sweep_trends(
            e2_stats,
            "Strong-scatterer RSC weight",
            "RSC = {:g}",
            "E2: Type-II ROI Entropy vs SL and Strong-Scatterer RSC (5 seeds)",
            "e2_type2_trends.png",
        ),
        _plot_e3_maps(bmode_e3, e3_maps),
        _plot_e3_profile(e3_stats),
        _plot_e4_maps(rf_e3[0]),
        _plot_e4_trends(e4_results),
    ]


def main() -> None:
    """Run E1-E4 end to end: print the summaries and save every figure to ./figures."""
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    psf = make_psf()
    verify_psf(psf, out=str(FIGURES_DIR / "psf_check.png"))

    print("\nSimulating RF banks (Type-I, Type-II, Type-III) ...")
    rf_e1, rf_e2, rf_e3 = simulate_rf_banks(psf)

    print("Running E1, E2, E3 ...")
    e1_stats, e1_maps = run_e1(psf, rf_e1=rf_e1)
    e2_stats, e2_maps = run_e2(psf, rf_e2=rf_e2)
    e3_stats, e3_maps = run_e3(psf, rf_e3=rf_e3)
    print_sweep_summary("E1: Type-I ROI entropy (mean +/- SD, 5 seeds)", e1_stats, "/mm2")
    print_sweep_summary("E2: Type-II ROI entropy (mean +/- SD, 5 seeds)", e2_stats, "")
    print_inclusion_summary("E3: Type-III inclusion boundary", e3_stats)

    print("\nRunning E4 (bin-count and binning-mode sensitivity) ...")
    e4_results = run_e4(psf, rf_e1, rf_e2, rf_e3, baseline=(e1_stats, e2_stats, e3_stats))
    print_e4_summary(e4_results)

    print("\nSaving figures ...")
    paths = save_all_figures(
        rf_e1, rf_e2, rf_e3,
        e1_stats, e1_maps, e2_stats, e2_maps, e3_stats, e3_maps, e4_results,
    )
    for p in paths:
        print("  saved", p)


if __name__ == "__main__":
    main()
