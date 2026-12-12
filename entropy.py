"""Histogram-based Shannon entropy engine for small-window RF ultrasound imaging."""

from __future__ import annotations

import numpy as np

from config import DX, DZ, N_BINS, PULSE_LEN

DEFAULT_BINS = N_BINS  # histogram bins; the paper does not state it (set in config.py)
BIN_OPTIONS = (32, N_BINS, 128)  # bin counts compared in E4


def _validate_bins(bins: int) -> int:
    if isinstance(bins, bool) or not isinstance(bins, (int, np.integer)) or bins < 1:
        raise ValueError(f"bins must be a positive integer, got {bins!r}")
    return int(bins)


def _validate_edges(edges: np.ndarray) -> np.ndarray:
    edges_arr = np.asarray(edges, dtype=np.float64)
    if edges_arr.ndim != 1 or edges_arr.size < 2:
        raise ValueError("edges must be a 1D array with at least two bin edges")
    if not np.all(np.isfinite(edges_arr)) or np.any(np.diff(edges_arr) <= 0):
        raise ValueError("edges must be finite and strictly increasing")
    return edges_arr


def make_bin_edges(
    rf_ref: np.ndarray,
    bins: int = DEFAULT_BINS,
    n_sigma: float = 4.0,
) -> np.ndarray:
    """Build fixed bin edges [-n_sigma * sigma_ref, +n_sigma * sigma_ref] from reference RF."""
    n_bins = _validate_bins(bins)
    if n_sigma <= 0:
        raise ValueError(f"n_sigma must be positive, got {n_sigma!r}")
    ref = np.asarray(rf_ref, dtype=np.float64)
    sigma_ref = float(np.std(ref))
    if sigma_ref <= 0 or not np.isfinite(sigma_ref):
        raise ValueError("Reference RF must have finite, positive standard deviation")
    bound = n_sigma * sigma_ref
    return np.linspace(-bound, bound, n_bins + 1)


def _entropy_from_counts(counts: np.ndarray) -> np.ndarray:
    """Compute H = -sum(p * log2(p)) over non-empty bins along the last axis."""
    totals = counts.sum(axis=-1, keepdims=True)
    probs = np.divide(counts, totals, out=np.zeros_like(counts, dtype=np.float64), where=totals > 0)
    terms = np.zeros_like(probs, dtype=np.float64)
    nonzero = probs > 0
    terms[nonzero] = probs[nonzero] * np.log2(probs[nonzero])
    entropy = -terms.sum(axis=-1)
    # Avoid -0.0 from floating-point negation when entropy is zero.
    return np.where(entropy == 0.0, 0.0, entropy)


def shannon_entropy(
    samples: np.ndarray,
    bins: int = DEFAULT_BINS,
    edges: np.ndarray | None = None,
) -> float:
    """Compute discrete Shannon entropy (bits) of RF amplitude samples."""
    arr = np.asarray(samples, dtype=np.float64).ravel()
    if arr.size == 0:
        raise ValueError("samples must not be empty")

    if edges is not None:
        edges_arr = _validate_edges(edges)
        clipped = np.clip(arr, edges_arr[0], edges_arr[-1])
        counts, _ = np.histogram(clipped, bins=edges_arr)
    else:
        n_bins = _validate_bins(bins)
        if np.ptp(arr) == 0.0:
            return 0.0
        counts, _ = np.histogram(arr, bins=n_bins)

    return float(_entropy_from_counts(counts))


def _window_geometry(sl: float, nz: int, nx: int, pulse_len: float = PULSE_LEN, dz: float = DZ,
                     dx: float = DX) -> tuple[int, int, int, int]:
    """Return (win_z, win_x, hop_z, hop_x) in samples for side length SL * pulse_len (all in mm)."""
    if sl <= 0:
        raise ValueError(f"sl must be positive, got {sl!r}")
    side_mm = float(sl) * pulse_len
    win_z = max(1, int(round(side_mm / dz)))
    win_x = max(1, int(round(side_mm / dx)))
    if win_z > nz or win_x > nx:
        raise ValueError(
            f"Window ({win_z}, {win_x}) exceeds RF dimensions ({nz}, {nx})"
        )
    hop_z = max(1, win_z // 2)
    hop_x = max(1, win_x // 2)
    return win_z, win_x, hop_z, hop_x


def _fixed_edges_entropy_grid(
    rf: np.ndarray,
    edges_arr: np.ndarray,
    z0: np.ndarray,
    x0: np.ndarray,
    win_z: int,
    win_x: int,
) -> np.ndarray:
    """Vectorized sliding-window entropy using fixed bin edges with end-bin clipping."""
    n_bins = edges_arr.size - 1
    clipped = np.clip(rf, edges_arr[0], edges_arr[-1])
    bin_idx = np.searchsorted(edges_arr, clipped, side="right") - 1
    bin_idx = np.clip(bin_idx, 0, n_bins - 1)

    hz = z0.size
    hx = x0.size
    win_area = win_z * win_x
    entropy_map_out = np.empty((hz, hx), dtype=np.float64)

    # Process one axial strip of windows at a time to bound memory usage.
    x_offsets = np.arange(win_x)
    win_cols = x0[:, None] + x_offsets[None, :]  # (hx, win_x)
    row_win_ids = np.repeat(np.arange(hx), win_z * win_x)

    for iz_idx, z_start in enumerate(z0):
        strip = bin_idx[z_start : z_start + win_z, :]  # (win_z, Nx)
        # Gather (hx, win_z, win_x) then flatten each window to (hx * win_area,).
        windows = strip[:, win_cols].transpose(1, 0, 2).reshape(hx * win_area)
        flat_bins = row_win_ids * n_bins + windows
        counts = np.bincount(flat_bins, minlength=hx * n_bins).reshape(hx, n_bins)
        entropy_map_out[iz_idx] = _entropy_from_counts(counts)

    return entropy_map_out


def entropy_map(
    rf: np.ndarray,
    sl: float,
    bins: int = DEFAULT_BINS,
    edges: np.ndarray | None = None,
    pulse_len: float = PULSE_LEN,
    dz: float = DZ,
    dx: float = DX,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute sliding-window Shannon entropy map (H, zc, xc) from 2D RF data.

    pulse_len, dz, dx (mm) default to the convolution-model grid in config.py; the array
    simulator (usim.py) passes its own pulse length (3 wavelengths) and sample spacings.

    Parameters
    ----------
    rf : np.ndarray
        2D RF image shaped (Nz, Nx).
    sl : float
        Square window side length in units of transducer pulse length (SL = 1..4).
    bins : int, optional
        Number of histogram bins used when ``edges`` is None (default config.N_BINS; 32/128 for E4).
    edges : np.ndarray or None, optional
        Fixed monotonic bin edges (length ``B + 1``). Out-of-range RF values are
        clipped into the end bins. If None, window-specific bin ranges are used.

    Returns
    -------
    H : np.ndarray
        2D entropy map in bits, shaped (len(zc), len(xc)).
    zc : np.ndarray
        Axial window-centre coordinates in mm.
    xc : np.ndarray
        Lateral window-centre coordinates in mm.
    """
    rf_arr = np.asarray(rf, dtype=np.float64)
    if rf_arr.ndim != 2:
        raise ValueError(f"rf must be a 2D array, got shape {rf_arr.shape}")

    nz, nx = rf_arr.shape
    win_z, win_x, hop_z, hop_x = _window_geometry(sl, nz, nx, pulse_len, dz, dx)

    z0 = np.arange(0, nz - win_z + 1, hop_z)
    x0 = np.arange(0, nx - win_x + 1, hop_x)
    zc = (z0 + 0.5 * (win_z - 1)) * dz
    xc = (x0 + 0.5 * (win_x - 1)) * dx

    if edges is not None:
        edges_arr = _validate_edges(edges)
        h_map = _fixed_edges_entropy_grid(rf_arr, edges_arr, z0, x0, win_z, win_x)
        return h_map, zc, xc

    n_bins = _validate_bins(bins)
    h_map = np.empty((z0.size, x0.size), dtype=np.float64)
    for iz_idx, z_start in enumerate(z0):
        z_end = z_start + win_z
        for ix_idx, x_start in enumerate(x0):
            window = rf_arr[z_start:z_end, x_start : x_start + win_x]
            h_map[iz_idx, ix_idx] = shannon_entropy(window, bins=n_bins, edges=None)

    return h_map, zc, xc
