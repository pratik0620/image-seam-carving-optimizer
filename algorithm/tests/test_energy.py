"""Automated tests for algorithm/energy.py and algorithm/heatmap.py.

Verifies:
1. A valid image produces an energy map with correct dimensions.
2. Energy values are finite and nonnegative.
3. A constant-color image behaves sensibly and does not produce NaN or infinity.
4. A simple synthetic image with a visible intensity transition produces a meaningful gradient response.
5. The heatmap has expected dimensions and can be saved as an image.
6. A constant energy map does not cause division-by-zero or normalization errors.
7. Invalid input shapes and empty arrays are rejected clearly.
8. Generating a heatmap does not modify the original image or the numeric energy map.
9. Thermal colormap support and consistency.
"""

from __future__ import annotations

import math
import shutil
import tempfile
import unittest
from pathlib import Path

import numpy as np

from algorithm.energy import compute_energy
from algorithm.heatmap import create_heatmap, normalize_energy_map, save_heatmap
from algorithm.image_io import load_image, save_image


class TestEnergyAndHeatmap(unittest.TestCase):
    """Test suite covering energy map computation and heatmap generation."""

    def setUp(self) -> None:
        """Create a temporary directory for test files."""
        self.test_dir = tempfile.mkdtemp()
        self.test_path = Path(self.test_dir)

    def tearDown(self) -> None:
        """Clean up the temporary directory."""
        shutil.rmtree(self.test_dir, ignore_errors=True)

    # --- 1. Dimension and Output Format ---

    def test_energy_map_dimensions(self) -> None:
        """A valid (H, W, 3) image produces an energy map of shape (H, W) and float64 dtype."""
        height, width = 30, 45
        img = np.random.randint(0, 256, (height, width, 3), dtype=np.uint8)

        energy = compute_energy(img)

        self.assertIsInstance(energy, np.ndarray)
        self.assertEqual(energy.shape, (height, width))
        self.assertEqual(energy.dtype, np.float64)

    # --- 2. Finite and Non-negative Values ---

    def test_energy_values_finite_and_nonnegative(self) -> None:
        """All computed energy values must be finite and >= 0."""
        img = np.random.randint(0, 256, (25, 35, 3), dtype=np.uint8)
        energy = compute_energy(img)

        self.assertTrue(np.all(np.isfinite(energy)), "Energy map contains NaN or Inf")
        self.assertTrue(np.all(energy >= 0.0), "Energy map contains negative values")

    # --- 3. Constant Color Image ---

    def test_constant_color_image(self) -> None:
        """A uniform color image must produce an all-zero energy map without NaNs or Infs."""
        height, width = 20, 20
        # Uniform solid red image
        img = np.zeros((height, width, 3), dtype=np.uint8)
        img[:, :] = (200, 50, 100)

        energy = compute_energy(img)

        self.assertEqual(energy.shape, (height, width))
        self.assertTrue(np.all(np.isfinite(energy)))
        np.testing.assert_array_equal(energy, np.zeros((height, width), dtype=np.float64))

    # --- 4. Gradient Response on Synthetic Step Edge ---

    def test_step_edge_gradient_response(self) -> None:
        """A step edge produces high energy at transition columns and zero in flat regions."""
        height, width = 10, 10
        # Left half black (0, 0, 0), right half white (255, 255, 255)
        img = np.zeros((height, width, 3), dtype=np.uint8)
        img[:, 5:] = 255

        energy = compute_energy(img)

        # In the flat black region (x < 4), energy should be exactly 0
        self.assertTrue(np.all(energy[:, :4] == 0.0))

        # In the flat white region (x > 5), energy should be exactly 0
        self.assertTrue(np.all(energy[:, 6:] == 0.0))

        # At the transition boundary (x = 4 and x = 5), neighbors cross the step
        # For x=4: left neighbor is x=3 (0), right neighbor is x=5 (255)
        # dx = 255 for each channel R, G, B => sqrt(3 * 255^2) ≈ 441.673
        expected_edge_energy = math.sqrt(3 * (255.0 ** 2))
        np.testing.assert_allclose(energy[:, 4], expected_edge_energy, rtol=1e-5)
        np.testing.assert_allclose(energy[:, 5], expected_edge_energy, rtol=1e-5)

        # Edge energy must be strictly greater than interior flat regions
        self.assertTrue(np.all(energy[:, 4] > energy[:, 0]))

    # --- 4b. Synthetic Boundary Consistency Tests (BUG-03 Regression) ---

    def test_horizontal_linear_gradient_boundary_consistency(self) -> None:
        """Horizontal linear gradient produces identical energy across interior and boundaries."""
        height, width = 8, 12
        slope = 7.5
        img = np.zeros((height, width, 3), dtype=np.float64)
        for x in range(width):
            img[:, x, :] = slope * x

        energy = compute_energy(img)

        # Expected gradient: dx = 2 * slope on each channel, dy = 0
        expected_energy = math.sqrt(3.0 * ((2.0 * slope) ** 2))

        # Boundary pixels: x = 0 (left) and x = width - 1 (right)
        np.testing.assert_allclose(energy[:, 0], expected_energy, rtol=1e-10)
        np.testing.assert_allclose(energy[:, -1], expected_energy, rtol=1e-10)

        # Interior pixels
        np.testing.assert_allclose(energy[:, 1:-1], expected_energy, rtol=1e-10)

        # Every pixel must match the expected energy
        np.testing.assert_allclose(energy, expected_energy, rtol=1e-10)

    def test_vertical_linear_gradient_boundary_consistency(self) -> None:
        """Vertical linear gradient produces identical energy across interior and boundaries."""
        height, width = 12, 8
        slope = 4.25
        img = np.zeros((height, width, 3), dtype=np.float64)
        for y in range(height):
            img[y, :, :] = slope * y

        energy = compute_energy(img)

        # Expected gradient: dy = 2 * slope on each channel, dx = 0
        expected_energy = math.sqrt(3.0 * ((2.0 * slope) ** 2))

        # Boundary pixels: y = 0 (top) and y = height - 1 (bottom)
        np.testing.assert_allclose(energy[0, :], expected_energy, rtol=1e-10)
        np.testing.assert_allclose(energy[-1, :], expected_energy, rtol=1e-10)

        # Interior pixels
        np.testing.assert_allclose(energy[1:-1, :], expected_energy, rtol=1e-10)

        # Every pixel must match the expected energy
        np.testing.assert_allclose(energy, expected_energy, rtol=1e-10)

    def test_uniform_image_boundary_and_interior_zero(self) -> None:
        """Uniform color image produces zero energy at both boundary and interior pixels."""
        height, width = 15, 20
        img = np.full((height, width, 3), 175, dtype=np.uint8)

        energy = compute_energy(img)

        # Boundary pixels
        self.assertTrue(np.all(energy[0, :] == 0.0))
        self.assertTrue(np.all(energy[-1, :] == 0.0))
        self.assertTrue(np.all(energy[:, 0] == 0.0))
        self.assertTrue(np.all(energy[:, -1] == 0.0))

        # Entire energy map
        np.testing.assert_array_equal(energy, np.zeros((height, width), dtype=np.float64))

    def test_sharp_boundaries_energy_response(self) -> None:
        """Image with sharp boundary transitions produces exact expected gradient response."""
        height, width = 8, 8
        # Black image with bright white left edge (column 0 = 255)
        img = np.zeros((height, width, 3), dtype=np.float64)
        img[:, 0, :] = 255.0

        energy = compute_energy(img)

        # At column 0: dx = 2 * (img[:, 1] - img[:, 0]) = 2 * (0 - 255) = -510
        # Expected energy = sqrt(3 * (-510)^2) = 510 * sqrt(3) ≈ 883.3459
        expected_col0_energy = math.sqrt(3.0 * ((2.0 * 255.0) ** 2))
        np.testing.assert_allclose(energy[:, 0], expected_col0_energy, rtol=1e-10)

        # At column 1: dx = img[:, 2] - img[:, 0] = 0 - 255 = -255
        # Expected energy = sqrt(3 * (-255)^2) = 255 * sqrt(3) ≈ 441.6729
        expected_col1_energy = math.sqrt(3.0 * (255.0 ** 2))
        np.testing.assert_allclose(energy[:, 1], expected_col1_energy, rtol=1e-10)

        # Flat interior beyond column 1 should be zero
        self.assertTrue(np.all(energy[:, 2:] == 0.0))

    # --- 5. Heatmap Dimensions and Saving ---

    def test_heatmap_dimensions_and_saving(self) -> None:
        """Heatmap has shape (H, W, 3), uint8 dtype, and can be saved and reloaded."""
        height, width = 20, 30
        energy_map = np.random.uniform(0.0, 500.0, (height, width))

        # Grayscale heatmap
        gray_heatmap = create_heatmap(energy_map, colormap="grayscale")
        self.assertEqual(gray_heatmap.shape, (height, width, 3))
        self.assertEqual(gray_heatmap.dtype, np.uint8)

        # In grayscale, all 3 RGB channels are identical
        np.testing.assert_array_equal(gray_heatmap[:, :, 0], gray_heatmap[:, :, 1])
        np.testing.assert_array_equal(gray_heatmap[:, :, 1], gray_heatmap[:, :, 2])

        # Save and verify
        out_path = self.test_path / "energy_heatmap.png"
        saved_path = save_heatmap(energy_map, out_path, colormap="grayscale")
        self.assertTrue(saved_path.exists())

        reloaded = load_image(saved_path)
        self.assertEqual(reloaded.shape, (height, width, 3))
        np.testing.assert_array_equal(reloaded, gray_heatmap)

    def test_thermal_heatmap(self) -> None:
        """Thermal colormap creates valid RGB heatmap with expected shapes and range."""
        height, width = 15, 25
        energy_map = np.linspace(0.0, 100.0, height * width).reshape((height, width))

        thermal_heatmap = create_heatmap(energy_map, colormap="thermal")
        self.assertEqual(thermal_heatmap.shape, (height, width, 3))
        self.assertEqual(thermal_heatmap.dtype, np.uint8)

        # Save thermal heatmap to disk
        out_path = self.test_path / "thermal_heatmap.png"
        saved_path = save_heatmap(energy_map, out_path, colormap="thermal")
        self.assertTrue(saved_path.exists())

    # --- 6. Constant Energy Map Normalization ---

    def test_constant_energy_map_normalization(self) -> None:
        """A constant energy map does not cause division by zero or errors."""
        height, width = 15, 15
        # All zeros
        zeros_map = np.zeros((height, width), dtype=np.float64)
        norm_zeros = normalize_energy_map(zeros_map)
        self.assertEqual(norm_zeros.shape, (height, width))
        self.assertTrue(np.all(norm_zeros == 0.0))

        # All positive constant (e.g., 42.5)
        const_map = np.full((height, width), 42.5, dtype=np.float64)
        norm_const = normalize_energy_map(const_map)
        self.assertEqual(norm_const.shape, (height, width))
        self.assertTrue(np.all(norm_const == 0.0))

        # Heatmap from constant map generates solid black without warning
        heatmap = create_heatmap(const_map)
        self.assertEqual(heatmap.shape, (height, width, 3))
        self.assertTrue(np.all(heatmap == 0))

    # --- 7. Rejection of Invalid Input Shapes & Empty Arrays ---

    def test_invalid_energy_inputs_raise_errors(self) -> None:
        """compute_energy rejects invalid dimensions, non-array inputs, and NaNs."""
        # Non-array input
        with self.assertRaises(TypeError):
            compute_energy([[1, 2, 3]])

        # 2D array instead of 3D
        with self.assertRaises(ValueError):
            compute_energy(np.zeros((10, 10), dtype=np.uint8))

        # 4 channels (e.g. RGBA) instead of 3 (RGB)
        with self.assertRaises(ValueError):
            compute_energy(np.zeros((10, 10, 4), dtype=np.uint8))

        # Empty array
        with self.assertRaises(ValueError):
            compute_energy(np.zeros((0, 10, 3), dtype=np.uint8))

        with self.assertRaises(ValueError):
            compute_energy(np.zeros((10, 0, 3), dtype=np.uint8))

        # Array with NaN
        nan_img = np.zeros((10, 10, 3), dtype=np.float64)
        nan_img[2, 2, 0] = np.nan
        with self.assertRaises(ValueError):
            compute_energy(nan_img)

        # Array with Inf
        inf_img = np.zeros((10, 10, 3), dtype=np.float64)
        inf_img[2, 2, 0] = np.inf
        with self.assertRaises(ValueError):
            compute_energy(inf_img)

    def test_invalid_heatmap_inputs_raise_errors(self) -> None:
        """create_heatmap rejects non-2D arrays, empty arrays, and invalid colormaps."""
        # Non-array input
        with self.assertRaises(TypeError):
            create_heatmap([[1.0, 2.0]])

        # 3D array instead of 2D
        with self.assertRaises(ValueError):
            create_heatmap(np.zeros((10, 10, 3)))

        # Empty 2D array
        with self.assertRaises(ValueError):
            create_heatmap(np.zeros((0, 10)))

        # Array with NaNs
        nan_map = np.zeros((10, 10))
        nan_map[1, 1] = np.nan
        with self.assertRaises(ValueError):
            create_heatmap(nan_map)

        # Unsupported colormap
        valid_map = np.ones((10, 10))
        with self.assertRaises(ValueError):
            create_heatmap(valid_map, colormap="unsupported_map")

    # --- 8. Non-Destructive Behavior ---

    def test_energy_and_heatmap_do_not_modify_inputs(self) -> None:
        """Computing energy and generating heatmaps does not mutate input arrays."""
        # Test compute_energy does not modify input image
        orig_img = np.random.randint(0, 256, (12, 16, 3), dtype=np.uint8)
        img_copy = orig_img.copy()

        energy = compute_energy(orig_img)
        np.testing.assert_array_equal(orig_img, img_copy)

        # Test create_heatmap does not modify input energy map
        energy_copy = energy.copy()
        _ = create_heatmap(energy, colormap="grayscale")
        np.testing.assert_array_equal(energy, energy_copy)

        _ = create_heatmap(energy, colormap="thermal")
        np.testing.assert_array_equal(energy, energy_copy)

        _ = normalize_energy_map(energy)
        np.testing.assert_array_equal(energy, energy_copy)


if __name__ == "__main__":
    unittest.main()
