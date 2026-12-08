"""Top-level runner executing PSF verification and experiments E1-E4."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from config import LAM_Z
from experiments import (
    FIGURES_DIR,
    print_e4_summary,
    print_inclusion_summary,
    print_sweep_summary,
    run_e1,
    run_e2,
    run_e3,
    run_e4,
    save_all_figures,
    simulate_rf_banks,
)
from psf_rf import make_psf, verify_psf

TARGET_FRACTIONAL_BW = 0.80
AXIAL_FWHM_80BW_MM = float(4.0 * np.log(2.0) * LAM_Z / (np.pi * TARGET_FRACTIONAL_BW))


def run_all_experiments(save_figures: bool = True, verbose: bool = True) -> dict[str, object]:
    """Execute PSF verification plus E1-E4, optionally saving 150-dpi PNG figures."""
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    psf = make_psf(pulse_len=AXIAL_FWHM_80BW_MM)
    psf_check_path = FIGURES_DIR / "psf_check.png"
    if verbose:
        print("=== PSF Verification ===")
    pulse_len_mm, beam_fwhm_mm, f0_hz, bw_frac = verify_psf(psf, out=str(psf_check_path))
    psf_metrics = {
        "axial_fwhm_mm": float(pulse_len_mm),
        "lateral_fwhm_mm": float(beam_fwhm_mm),
        "center_freq_mhz": float(f0_hz / 1e6),
        "bandwidth_6db_pct": float(bw_frac * 100.0),
    }

    rf_e1, rf_e2, rf_e3 = simulate_rf_banks(psf)

    e1_stats, e1_maps = run_e1(psf, rf_e1=rf_e1)
    e2_stats, e2_maps = run_e2(psf, rf_e2=rf_e2)
    e3_stats, e3_maps = run_e3(psf, rf_e3=rf_e3)

    if verbose:
        print_sweep_summary("E1: Type-I Scatterer Density", e1_stats, "/mm2")
        print_sweep_summary("E2: Type-II Strong-Scatterer RSC", e2_stats, "")
        print_inclusion_summary("E3: Type-III Circular Inclusion", e3_stats)

    e4_results = run_e4(
        psf,
        rf_e1=rf_e1,
        rf_e2=rf_e2,
        rf_e3=rf_e3,
        baseline=(e1_stats, e2_stats, e3_stats),
    )
    if verbose:
        print_e4_summary(e4_results)

    saved_figures: list[Path] = [psf_check_path]
    if save_figures:
        saved_figures.extend(
            save_all_figures(
                rf_e1=rf_e1,
                rf_e2=rf_e2,
                rf_e3=rf_e3,
                e1_stats=e1_stats,
                e1_maps=e1_maps,
                e2_stats=e2_stats,
                e2_maps=e2_maps,
                e3_stats=e3_stats,
                e3_maps=e3_maps,
                e4_results=e4_results,
            )
        )
        if verbose:
            print("\n=== Saved Figures (150 dpi PNG) ===")
            for fig_path in saved_figures:
                print(f"  {fig_path}")

    return {
        "psf_metrics": psf_metrics,
        "e1": e1_stats,
        "e2": e2_stats,
        "e3": e3_stats,
        "e4": e4_results,
        "figures": saved_figures,
    }


def main() -> None:
    """Run the full simulation and figure generation pipeline."""
    run_all_experiments(save_figures=True, verbose=True)


if __name__ == "__main__":
    main()
