"""Synthetic 2D point-scatterer phantom generators for Type-I, Type-II, and Type-III scenarios."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from config import DX, DZ, NX, NZ, SIZE

TYPE1_DENSITIES = (2.0, 4.0, 8.0, 16.0)
TYPE2_BG_DENSITY = 16.0
TYPE2_STRONG_DENSITY = 1.0
TYPE2_RSC_WEIGHTS = (2.0, 4.0, 6.0, 8.0)
TYPE3_DENSITY = 16.0
TYPE3_RADIUS_MM = 5.0
TYPE3_CENTER_MM = (SIZE / 2.0, SIZE / 2.0)
TYPE3_RSC_INSIDE = 0.1
TYPE3_RSC_OUTSIDE = 1.0


@dataclass(frozen=True)
class Phantom:
    """Container for a 2D point-scatterer map and optional region-label mask."""

    scatterers: np.ndarray
    inclusion_mask: np.ndarray | None
    kind: str
    seed: int
    params: dict[str, float | tuple[float, float]]


def grid_coordinates_mm() -> tuple[np.ndarray, np.ndarray]:
    """Return 1D axial and lateral coordinate vectors in mm for the (NZ, NX) grid."""
    z_mm = np.arange(NZ, dtype=np.float64) * DZ
    x_mm = np.arange(NX, dtype=np.float64) * DX
    return z_mm, x_mm


def _sample_scatterer_positions(rng: np.random.Generator, density: float) -> tuple[np.ndarray, np.ndarray]:
    """Sample continuous (z_mm, x_mm) scatterer coordinates over the SIZE x SIZE phantom."""
    if density <= 0:
        raise ValueError(f"density must be positive, got {density!r}")
    count = int(round(density * SIZE * SIZE))
    z_mm = rng.uniform(0.0, SIZE, size=count)
    x_mm = rng.uniform(0.0, SIZE, size=count)
    return z_mm, x_mm


def _accumulate_scatterers(
    grid: np.ndarray,
    z_mm: np.ndarray,
    x_mm: np.ndarray,
    amplitudes: float | np.ndarray,
) -> None:
    """Deposit scatterer amplitudes onto the nearest grid cells of ``grid`` in place."""
    iz = np.clip((z_mm / DZ).astype(np.intp), 0, NZ - 1)
    ix = np.clip((x_mm / DX).astype(np.intp), 0, NX - 1)
    np.add.at(grid, (iz, ix), amplitudes)


def make_type1_phantom(density: float, seed: int = 0) -> Phantom:
    """Generate a Type-I uniform scatterer phantom with RSC = 1.0."""
    rng = np.random.default_rng(seed)
    grid = np.zeros((NZ, NX), dtype=np.float64)
    z_mm, x_mm = _sample_scatterer_positions(rng, density)
    _accumulate_scatterers(grid, z_mm, x_mm, 1.0)
    return Phantom(
        scatterers=grid,
        inclusion_mask=None,
        kind="type1",
        seed=seed,
        params={"density": float(density), "rsc": 1.0},
    )


def make_type2_phantom(
    rsc_strong: float,
    seed: int = 0,
    bg_density: float = TYPE2_BG_DENSITY,
    strong_density: float = TYPE2_STRONG_DENSITY,
) -> Phantom:
    """Generate a Type-II phantom with 16/mm^2 background plus 1/mm^2 strong scatterers."""
    if rsc_strong <= 0:
        raise ValueError(f"rsc_strong must be positive, got {rsc_strong!r}")
    rng = np.random.default_rng(seed)
    grid = np.zeros((NZ, NX), dtype=np.float64)

    z_bg, x_bg = _sample_scatterer_positions(rng, bg_density)
    _accumulate_scatterers(grid, z_bg, x_bg, 1.0)

    z_st, x_st = _sample_scatterer_positions(rng, strong_density)
    _accumulate_scatterers(grid, z_st, x_st, float(rsc_strong))

    return Phantom(
        scatterers=grid,
        inclusion_mask=None,
        kind="type2",
        seed=seed,
        params={
            "bg_density": float(bg_density),
            "strong_density": float(strong_density),
            "rsc_strong": float(rsc_strong),
        },
    )


def make_type3_phantom(
    seed: int = 0,
    density: float = TYPE3_DENSITY,
    radius_mm: float = TYPE3_RADIUS_MM,
    center_mm: tuple[float, float] = TYPE3_CENTER_MM,
    rsc_inside: float = TYPE3_RSC_INSIDE,
    rsc_outside: float = TYPE3_RSC_OUTSIDE,
) -> Phantom:
    """Generate a Type-III phantom with a circular low-RSC inclusion and region mask."""
    if radius_mm <= 0:
        raise ValueError(f"radius_mm must be positive, got {radius_mm!r}")
    rng = np.random.default_rng(seed)
    grid = np.zeros((NZ, NX), dtype=np.float64)

    zc_mm, xc_mm = center_mm
    z_mm, x_mm = _sample_scatterer_positions(rng, density)
    dist = np.hypot(z_mm - zc_mm, x_mm - xc_mm)
    amplitudes = np.where(dist <= radius_mm, float(rsc_inside), float(rsc_outside))
    _accumulate_scatterers(grid, z_mm, x_mm, amplitudes)

    z_grid, x_grid = grid_coordinates_mm()
    inclusion_mask = np.hypot(z_grid[:, None] - zc_mm, x_grid[None, :] - xc_mm) <= radius_mm

    return Phantom(
        scatterers=grid,
        inclusion_mask=inclusion_mask,
        kind="type3",
        seed=seed,
        params={
            "density": float(density),
            "radius_mm": float(radius_mm),
            "center_mm": (float(zc_mm), float(xc_mm)),
            "rsc_inside": float(rsc_inside),
            "rsc_outside": float(rsc_outside),
        },
    )
