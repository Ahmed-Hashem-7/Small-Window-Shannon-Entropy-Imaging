"""Unit tests for the Shannon entropy engine in entropy.py."""

import unittest

import numpy as np

from config import BEAM_W, DX, DZ, ENV_FWHM, N_BINS, NX, NZ, PULSE_LEN, SIZE
from entropy import BIN_OPTIONS, DEFAULT_BINS, entropy_map, make_bin_edges, shannon_entropy


class TestEntropyEngine(unittest.TestCase):
    def test_constant_array_gives_zero_entropy(self):
        for val in (0.0, -3.5, 42.0):
            arr = np.full((100, 100), val)
            self.assertEqual(shannon_entropy(arr, bins=64), 0.0)

            edges = np.linspace(-10.0, 10.0, 65)
            self.assertEqual(shannon_entropy(arr, edges=edges), 0.0)

            h_map, _, _ = entropy_map(np.full((NZ, NX), val), sl=1, bins=64)
            np.testing.assert_allclose(h_map, 0.0, atol=1e-12)

            h_map_fixed, _, _ = entropy_map(np.full((NZ, NX), val), sl=1, edges=edges)
            np.testing.assert_allclose(h_map_fixed, 0.0, atol=1e-12)

    def test_uniform_array_gives_log2_bins(self):
        for bins in BIN_OPTIONS:
            # Exact equal occupancy across all bins gives log2(bins) exactly.
            exact_uniform = np.repeat(np.arange(bins, dtype=np.float64) + 0.5, 100)
            edges = np.arange(bins + 1, dtype=np.float64)
            h_exact = shannon_entropy(exact_uniform, bins=bins, edges=edges)
            self.assertAlmostEqual(h_exact, np.log2(bins), places=12)

            # Random uniform samples should be close to log2(bins).
            rng = np.random.default_rng(42)
            rand_uniform = rng.uniform(-1.0, 1.0, size=200_000)
            h_rand = shannon_entropy(rand_uniform, bins=bins)
            self.assertAlmostEqual(h_rand, np.log2(bins), delta=0.02)

    def test_uniform_rf_map_near_six_bits(self):
        rng = np.random.default_rng(123)
        rf_uniform = rng.uniform(-1.0, 1.0, size=(NZ, NX))
        edges = np.linspace(-1.0, 1.0, 65)

        h_sl1, _, _ = entropy_map(rf_uniform, sl=1, bins=64, edges=edges)
        h_sl4, _, _ = entropy_map(rf_uniform, sl=4, bins=64, edges=edges)

        # Finite window sample count (522 samples at SL=1) gives slight negative bias (~5.91 vs 6.0).
        self.assertGreater(h_sl1.mean(), 5.85)
        self.assertLessEqual(h_sl1.mean(), 6.0)
        self.assertAlmostEqual(h_sl4.mean(), 6.0, delta=0.02)

    def test_default_bins_follow_config(self):
        self.assertEqual(DEFAULT_BINS, N_BINS)
        self.assertIn(N_BINS, BIN_OPTIONS)

    def test_binary_distribution_known_entropy(self):
        arr = np.array([0.0, 1.0] * 500)
        self.assertAlmostEqual(shannon_entropy(arr, bins=64), 1.0, places=12)

    def test_window_geometry_overlap_and_centres(self):
        rng = np.random.default_rng(7)
        rf = rng.normal(size=(NZ, NX))

        expected_win_z_sl1 = round(PULSE_LEN / DZ)  # 58
        expected_win_x_sl1 = round(PULSE_LEN / DX)  # 9
        self.assertEqual(expected_win_z_sl1, 58)
        self.assertEqual(expected_win_x_sl1, 9)

        for sl in (1, 2, 3, 4):
            h_map, zc, xc = entropy_map(rf, sl=sl, bins=64)
            self.assertEqual(h_map.shape, (zc.size, xc.size))
            self.assertTrue(np.all(np.diff(zc) > 0))
            self.assertTrue(np.all(np.diff(xc) > 0))
            self.assertGreater(zc[0], 0.0)
            self.assertLess(zc[-1], SIZE)
            self.assertGreater(xc[0], 0.0)
            self.assertLess(xc[-1], SIZE)

        # Check SL=1 first centre and 50% hop spacing explicitly.
        _, zc1, xc1 = entropy_map(rf, sl=1)
        self.assertAlmostEqual(zc1[0], 0.5 * (58 - 1) * DZ, places=10)
        self.assertAlmostEqual(xc1[0], 0.5 * (9 - 1) * DX, places=10)
        np.testing.assert_allclose(np.diff(zc1), 29 * DZ, rtol=0, atol=1e-12)
        np.testing.assert_allclose(np.diff(xc1), 4 * DX, rtol=0, atol=1e-12)

    def test_fixed_edges_and_end_bin_clipping(self):
        rng = np.random.default_rng(99)
        rf_ref = rng.normal(0.0, 2.0, size=(NZ, NX))
        edges = make_bin_edges(rf_ref, bins=64)

        self.assertEqual(edges.size, 65)
        sigma = float(np.std(rf_ref))
        self.assertAlmostEqual(edges[0], -4.0 * sigma, places=10)
        self.assertAlmostEqual(edges[-1], 4.0 * sigma, places=10)

        # Extreme positive values beyond +4*sigma must clip into the last bin (not be dropped).
        samples = np.array([100.0 * sigma] * 50 + [-100.0 * sigma] * 50)
        self.assertAlmostEqual(shannon_entropy(samples, edges=edges), 1.0, places=12)

    def test_vectorized_fixed_edges_matches_reference_histogram(self):
        rng = np.random.default_rng(2025)
        rf = rng.normal(0.0, 1.5, size=(300, 80))
        # Include extreme outliers to exercise end-bin clipping.
        rf[0, 0] = 50.0
        rf[10, 10] = -50.0

        for bins in BIN_OPTIONS:
            edges = make_bin_edges(rf, bins=bins)
            h_fast, zc, xc = entropy_map(rf, sl=1, bins=bins, edges=edges)

            win_z = round(PULSE_LEN / DZ)
            win_x = round(PULSE_LEN / DX)
            hop_z = win_z // 2
            hop_x = win_x // 2

            h_ref = np.empty_like(h_fast)
            for iz_i, z0 in enumerate(range(0, rf.shape[0] - win_z + 1, hop_z)):
                for ix_i, x0 in enumerate(range(0, rf.shape[1] - win_x + 1, hop_x)):
                    win = rf[z0 : z0 + win_z, x0 : x0 + win_x]
                    h_ref[iz_i, ix_i] = shannon_entropy(win, edges=edges)

            np.testing.assert_allclose(h_fast, h_ref, rtol=0, atol=1e-12)
            self.assertEqual(h_fast.shape, (zc.size, xc.size))

    def test_spatial_localization_of_low_entropy_region(self):
        rng = np.random.default_rng(11)
        rf = rng.normal(0.0, 1.0, size=(NZ, NX))
        edges = make_bin_edges(rf, bins=64)

        # Zero out a 1 cm circular region centred at (15, 15) mm -> entropy inside should be 0.
        z_mm = np.arange(NZ)[:, None] * DZ
        x_mm = np.arange(NX)[None, :] * DX
        inside = (z_mm - 15.0) ** 2 + (x_mm - 15.0) ** 2 <= 5.0**2
        rf[inside] = 0.0

        h_map, zc, xc = entropy_map(rf, sl=1, edges=edges)
        dist_centre = np.hypot(zc[:, None] - 15.0, xc[None, :] - 15.0)
        deep_inside = dist_centre < 3.0
        far_outside = dist_centre > 8.0

        np.testing.assert_allclose(h_map[deep_inside], 0.0, atol=1e-12)
        self.assertGreater(h_map[far_outside].mean(), 4.5)

    def test_invalid_inputs_raise(self):
        rf = np.zeros((NZ, NX))
        with self.assertRaises(ValueError):
            entropy_map(np.zeros(100), sl=1)
        with self.assertRaises(ValueError):
            entropy_map(rf, sl=0)
        with self.assertRaises(ValueError):
            entropy_map(rf, sl=1, bins=0)
        with self.assertRaises(ValueError):
            entropy_map(np.zeros((10, 10)), sl=1)
        with self.assertRaises(ValueError):
            make_bin_edges(rf)


class TestPSF(unittest.TestCase):
    def test_psf_matches_config(self):
        from scipy.signal import hilbert

        from psf_rf import _fwhm, make_psf

        h = make_psf()
        cz, cx = h.shape[0] // 2, h.shape[1] // 2
        self.assertAlmostEqual(float(h[cz, cx]), 1.0, places=12)
        env_fwhm = _fwhm(np.abs(hilbert(h[:, cx])), DZ)
        self.assertAlmostEqual(env_fwhm, ENV_FWHM, delta=0.1 * ENV_FWHM)
        lat_fwhm = _fwhm(np.abs(h[cz, :]), DX)
        self.assertAlmostEqual(lat_fwhm, BEAM_W, delta=0.1 * BEAM_W)


if __name__ == "__main__":
    unittest.main(verbosity=2)
