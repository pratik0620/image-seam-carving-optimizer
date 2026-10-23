"""Automated unit tests for algorithm/seam_finder.py.

Verifies:
1. Simple hand-calculated energy map with known optimal seam.
2. Optimal seam that changes columns across rows.
3. Left-boundary predecessor handling.
4. Right-boundary predecessor handling.
5. One-row energy map.
6. One-column energy map.
7. Uniform energy map with tied costs (deterministic tie-breaking).
8. Non-square energy maps (tall and wide).
9. Rejection of invalid dimensions, non-arrays, and empty arrays.
10. Rejection of NaN and infinite values.
11. Rejection of negative values and invalid data types.
12. Input immutability (energy map is not mutated).
13. General seam properties: length, integer dtype, valid bounds, and connectivity.
14. Independent brute-force optimality verification on small test maps.
15. End-to-end integration with energy map from compute_energy.
"""

from __future__ import annotations

import itertools
import unittest

import numpy as np

from algorithm.energy import compute_energy
from algorithm.seam_finder import (
    find_horizontal_seam,
    find_vertical_seam,
    get_seam_energy,
)


def _brute_force_optimal_cost(energy_map: np.ndarray) -> float:
    """Test-only helper: finds the minimum seam cost by exhaustive enumeration.

    Only suitable for small test grids. Generates all valid paths where
    abs(path[y] - path[y-1]) <= 1 and returns the minimal cumulative energy.
    """
    height, width = energy_map.shape

    # Helper recursive path generator
    def _generate_paths(row: int, current_col: int) -> list[list[int]]:
        if row == height - 1:
            return [[current_col]]
        paths = []
        for next_col in (current_col - 1, current_col, current_col + 1):
            if 0 <= next_col < width:
                for subpath in _generate_paths(row + 1, next_col):
                    paths.append([current_col] + subpath)
        return paths

    all_paths: list[list[int]] = []
    for start_col in range(width):
        all_paths.extend(_generate_paths(0, start_col))

    min_cost = float("inf")
    for path in all_paths:
        cost = sum(energy_map[y, col] for y, col in enumerate(path))
        if cost < min_cost:
            min_cost = cost

    return min_cost


class TestSeamFinder(unittest.TestCase):
    """Test suite for dynamic programming vertical seam finding."""

    # --- 1. Hand-Calculated Known Seam ---

    def test_hand_calculated_optimal_seam(self) -> None:
        """A simple hand-calculated 3x3 energy map yields the exact optimal seam."""
        # Cost matrix:
        # [9, 1, 9]
        # [9, 9, 2]
        # [9, 1, 9]
        # Valid path [1, 2, 1] has cost 1 + 2 + 1 = 4.
        # Any other valid path has cost >= 11.
        energy = np.array([
            [9.0, 1.0, 9.0],
            [9.0, 9.0, 2.0],
            [9.0, 1.0, 9.0],
        ], dtype=np.float64)

        seam = find_vertical_seam(energy)

        expected_seam = np.array([1, 2, 1], dtype=np.int64)
        np.testing.assert_array_equal(seam, expected_seam)
        self.assertEqual(get_seam_energy(energy, seam), 4.0)

    # --- 2. Seam Changes Columns Between Rows ---

    def test_seam_changes_columns_between_rows(self) -> None:
        """Optimal seam cleanly navigates a diagonal zigzag path."""
        # Minimum cost path traverses 0 -> 1 -> 2 -> 1 -> 0
        energy = np.array([
            [1.0, 20.0, 20.0],
            [20.0, 1.0, 20.0],
            [20.0, 20.0, 1.0],
            [20.0, 1.0, 20.0],
            [1.0, 20.0, 20.0],
        ], dtype=np.float64)

        seam = find_vertical_seam(energy)

        expected_seam = np.array([0, 1, 2, 1, 0], dtype=np.int64)
        np.testing.assert_array_equal(seam, expected_seam)
        self.assertEqual(get_seam_energy(energy, seam), 5.0)

    # --- 3. Left-Boundary Predecessor Handling ---

    def test_left_boundary_predecessor_handling(self) -> None:
        """Optimal path stays along the left boundary without out-of-bounds errors."""
        energy = np.array([
            [1.0, 50.0, 50.0],
            [2.0, 50.0, 50.0],
            [3.0, 50.0, 50.0],
        ], dtype=np.float64)

        seam = find_vertical_seam(energy)

        expected_seam = np.array([0, 0, 0], dtype=np.int64)
        np.testing.assert_array_equal(seam, expected_seam)
        self.assertEqual(get_seam_energy(energy, seam), 6.0)

    # --- 4. Right-Boundary Predecessor Handling ---

    def test_right_boundary_predecessor_handling(self) -> None:
        """Optimal path stays along the right boundary without out-of-bounds errors."""
        energy = np.array([
            [50.0, 50.0, 1.0],
            [50.0, 50.0, 2.0],
            [50.0, 50.0, 3.0],
        ], dtype=np.float64)

        seam = find_vertical_seam(energy)

        expected_seam = np.array([2, 2, 2], dtype=np.int64)
        np.testing.assert_array_equal(seam, expected_seam)
        self.assertEqual(get_seam_energy(energy, seam), 6.0)

    # --- 5. One-Row Energy Map ---

    def test_one_row_energy_map(self) -> None:
        """A 1xW energy map returns the index of the minimal element."""
        energy = np.array([[10.0, 5.0, 2.0, 8.0]], dtype=np.float64)

        seam = find_vertical_seam(energy)

        self.assertEqual(seam.shape, (1,))
        self.assertTrue(np.issubdtype(seam.dtype, np.integer))
        self.assertEqual(seam[0], 2)
        self.assertEqual(get_seam_energy(energy, seam), 2.0)

    # --- 6. One-Column Energy Map ---

    def test_one_column_energy_map(self) -> None:
        """An Hx1 energy map returns an all-zeros seam array."""
        energy = np.array([[4.0], [2.0], [9.0], [1.0]], dtype=np.float64)

        seam = find_vertical_seam(energy)

        expected_seam = np.zeros(4, dtype=np.int64)
        self.assertEqual(seam.shape, (4,))
        np.testing.assert_array_equal(seam, expected_seam)
        self.assertEqual(get_seam_energy(energy, seam), 16.0)

    # --- 7. Uniform Map and Deterministic Tie-Breaking ---

    def test_uniform_map_deterministic_tie_breaking(self) -> None:
        """A uniform energy map deterministically selects the leftmost seam (column 0)."""
        height, width = 6, 6
        energy = np.full((height, width), 10.0, dtype=np.float64)

        seam1 = find_vertical_seam(energy)
        seam2 = find_vertical_seam(energy)

        expected_seam = np.zeros(height, dtype=np.int64)
        np.testing.assert_array_equal(seam1, expected_seam)
        np.testing.assert_array_equal(seam1, seam2)

    # --- 8. Non-Square Energy Maps ---

    def test_non_square_tall_energy_map(self) -> None:
        """A tall energy map (H > W) produces a valid connected seam."""
        height, width = 12, 5
        rng = np.random.default_rng(seed=42)
        energy = rng.uniform(1.0, 100.0, (height, width))

        seam = find_vertical_seam(energy)

        self.assertEqual(seam.shape, (height,))
        self.assertTrue(np.all(seam >= 0))
        self.assertTrue(np.all(seam < width))
        # Connectivity
        diffs = np.abs(np.diff(seam))
        self.assertTrue(np.all(diffs <= 1))

    def test_non_square_wide_energy_map(self) -> None:
        """A wide energy map (W > H) produces a valid connected seam."""
        height, width = 4, 15
        rng = np.random.default_rng(seed=123)
        energy = rng.uniform(1.0, 100.0, (height, width))

        seam = find_vertical_seam(energy)

        self.assertEqual(seam.shape, (height,))
        self.assertTrue(np.all(seam >= 0))
        self.assertTrue(np.all(seam < width))
        diffs = np.abs(np.diff(seam))
        self.assertTrue(np.all(diffs <= 1))

    # --- 9. Invalid Dimensions and Empty Arrays ---

    def test_invalid_dimensions_and_empty_arrays_raise_errors(self) -> None:
        """Rejects non-array inputs, 1D/3D arrays, and empty arrays."""
        # Non-array input
        with self.assertRaises(TypeError):
            find_vertical_seam([[1.0, 2.0], [3.0, 4.0]])  # type: ignore

        # 1D array
        with self.assertRaises(ValueError):
            find_vertical_seam(np.array([1.0, 2.0, 3.0]))

        # 3D array
        with self.assertRaises(ValueError):
            find_vertical_seam(np.zeros((5, 5, 3)))

        # Empty shapes
        with self.assertRaises(ValueError):
            find_vertical_seam(np.zeros((0, 5)))

        with self.assertRaises(ValueError):
            find_vertical_seam(np.zeros((5, 0)))

        with self.assertRaises(ValueError):
            find_vertical_seam(np.zeros((0, 0)))

    # --- 10. NaN and Infinite Values ---

    def test_nan_and_infinite_values_raise_errors(self) -> None:
        """Rejects energy maps containing NaN or infinite values."""
        energy = np.ones((5, 5), dtype=np.float64)

        # NaN
        energy_nan = energy.copy()
        energy_nan[2, 2] = np.nan
        with self.assertRaises(ValueError):
            find_vertical_seam(energy_nan)

        # +Inf
        energy_inf = energy.copy()
        energy_inf[1, 3] = np.inf
        with self.assertRaises(ValueError):
            find_vertical_seam(energy_inf)

        # -Inf
        energy_neginf = energy.copy()
        energy_neginf[0, 1] = -np.inf
        with self.assertRaises(ValueError):
            find_vertical_seam(energy_neginf)

    # --- 11. Negative Values and Invalid Dtypes ---

    def test_negative_values_and_invalid_dtypes_raise_errors(self) -> None:
        """Rejects negative energy values and non-numeric dtypes."""
        energy = np.ones((4, 4), dtype=np.float64)
        energy[2, 1] = -0.5
        with self.assertRaises(ValueError):
            find_vertical_seam(energy)

        # Non-numeric string array
        str_arr = np.array([["a", "b"], ["c", "d"]])
        with self.assertRaises(ValueError):
            find_vertical_seam(str_arr)

    # --- 12. Input Immutability ---

    def test_input_immutability(self) -> None:
        """Input energy map is not modified during seam computation."""
        rng = np.random.default_rng(seed=999)
        energy = rng.uniform(5.0, 50.0, (8, 10))
        energy_copy = energy.copy()

        _ = find_vertical_seam(energy)

        np.testing.assert_array_equal(energy, energy_copy)

    # --- 13. Seam Length, Dtype, Bounds, and Connectivity ---

    def test_seam_properties_and_connectivity(self) -> None:
        """Seam satisfies length == H, integer dtype, 0 <= x < W, and abs(diff) <= 1."""
        height, width = 35, 50
        rng = np.random.default_rng(seed=777)
        energy = rng.uniform(0.0, 255.0, (height, width))

        seam = find_vertical_seam(energy)

        self.assertEqual(seam.shape, (height,))
        self.assertTrue(np.issubdtype(seam.dtype, np.integer))
        self.assertTrue(np.all(seam >= 0))
        self.assertTrue(np.all(seam < width))

        # Check vertical connectivity constraint: |seam[y] - seam[y - 1]| <= 1
        step_diffs = np.abs(seam[1:] - seam[:-1])
        self.assertTrue(
            np.all(step_diffs <= 1),
            f"Seam violates connectivity constraint: max step was {np.max(step_diffs)}",
        )

    # --- 14. Brute-Force Optimality Verification ---

    def test_brute_force_optimality_on_small_grid(self) -> None:
        """Verify that DP seam matches the true minimum cost found by exhaustive search."""
        # 4x4 grid with diverse values
        energy = np.array([
            [12.0,  5.0, 18.0, 22.0],
            [ 7.0, 15.0,  3.0,  9.0],
            [11.0,  2.0, 14.0,  8.0],
            [ 6.0, 10.0,  4.0, 13.0],
        ], dtype=np.float64)

        dp_seam = find_vertical_seam(energy)
        dp_cost = get_seam_energy(energy, dp_seam)

        brute_force_cost = _brute_force_optimal_cost(energy)

        self.assertAlmostEqual(
            dp_cost,
            brute_force_cost,
            places=6,
            msg=f"DP cost ({dp_cost}) does not match brute-force optimal cost ({brute_force_cost})",
        )

    def test_brute_force_optimality_on_random_small_grid(self) -> None:
        """Verify DP cost against brute-force on multiple small random grids."""
        rng = np.random.default_rng(seed=2024)
        for _ in range(5):
            small_energy = rng.uniform(1.0, 50.0, (5, 4))
            dp_seam = find_vertical_seam(small_energy)
            dp_cost = get_seam_energy(small_energy, dp_seam)
            brute_cost = _brute_force_optimal_cost(small_energy)
            self.assertAlmostEqual(dp_cost, brute_cost, places=6)

    # --- 15. End-to-End Integration with compute_energy ---

    def test_integration_with_energy_module(self) -> None:
        """Verifies find_vertical_seam works seamlessly on compute_energy output."""
        # Create a synthetic 20x30 image with a vertical bright stripe
        img = np.zeros((20, 30, 3), dtype=np.uint8)
        img[:, 15] = 255  # bright stripe at column 15

        energy = compute_energy(img)
        seam = find_vertical_seam(energy)

        self.assertEqual(seam.shape, (20,))
        self.assertTrue(np.all(np.abs(np.diff(seam)) <= 1))
        # The optimal seam should route through low-energy (dark) areas, avoiding column 15
        self.assertTrue(15 not in seam)

    # --- 16. Horizontal Seam Finding Tests ---

    def test_find_horizontal_seam_known_result(self) -> None:
        """Finds the optimal horizontal seam on a 3x3 energy grid."""
        # Row 0: [9, 9, 9]
        # Row 1: [1, 2, 1]  <- minimal horizontal path
        # Row 2: [9, 9, 9]
        energy = np.array([
            [9.0, 9.0, 9.0],
            [1.0, 2.0, 1.0],
            [9.0, 9.0, 9.0],
        ], dtype=np.float64)

        seam = find_horizontal_seam(energy)

        expected = np.array([1, 1, 1], dtype=np.int64)
        np.testing.assert_array_equal(seam, expected)
        self.assertEqual(seam.shape, (3,))

    def test_find_horizontal_seam_properties_and_bounds(self) -> None:
        """Horizontal seam has shape (W,), dtype int64, row indices in [0, H-1], and |diff| <= 1."""
        height, width = 15, 25
        rng = np.random.default_rng(seed=888)
        energy = rng.uniform(0.0, 100.0, (height, width))

        seam = find_horizontal_seam(energy)

        self.assertEqual(seam.shape, (width,))
        self.assertTrue(np.issubdtype(seam.dtype, np.integer))
        self.assertTrue(np.all(seam >= 0))
        self.assertTrue(np.all(seam < height))
        self.assertTrue(np.all(np.abs(np.diff(seam)) <= 1))

    def test_find_horizontal_seam_rejects_invalid_inputs(self) -> None:
        """find_horizontal_seam rejects non-arrays, 1D/3D arrays, empty arrays, and NaNs."""
        with self.assertRaises(TypeError):
            find_horizontal_seam([[1.0, 2.0]])  # type: ignore

        with self.assertRaises(ValueError):
            find_horizontal_seam(np.zeros((5, 5, 3)))

        with self.assertRaises(ValueError):
            find_horizontal_seam(np.zeros((0, 5)))

        with self.assertRaises(ValueError):
            find_horizontal_seam(np.zeros((5, 0)))

        nan_map = np.ones((4, 4))
        nan_map[1, 1] = np.nan
        with self.assertRaises(ValueError):
            find_horizontal_seam(nan_map)



if __name__ == "__main__":
    unittest.main()
