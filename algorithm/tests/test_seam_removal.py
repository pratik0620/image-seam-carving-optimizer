"""Automated unit tests for algorithm/seam_removal.py.

Verifies:
1. Removal of a known seam from a small image with exact pixel checking.
2. Pixel correspondence (left of seam retains index, right shifts left by 1).
3. Output shape is (H, W - 1, 3).
4. Output dtype matches input dtype (uint8).
5. Seam changing columns between rows.
6. Left boundary seam removal (col 0).
7. Right boundary seam removal (col W - 1).
8. One-row image (H = 1, W >= 2).
9. Rejection of one-column images (W = 1).
10. Non-square images (tall and wide).
11. Rejection of non-NumPy image inputs.
12. Rejection of wrong dimensions and channels.
13. Rejection of empty images.
14. Rejection of non-1D seams.
15. Rejection of seam length mismatch.
16. Rejection of floating-point seam indices.
17. Rejection of out-of-range indices (negative and >= W).
18. Rejection of disconnected seams (|diff| > 1).
19. Rejection of invalid image dtypes (non-uint8).
20. Non-mutation of original image on success.
21. Non-mutation of original image on failure.
22. Full integration with compute_energy and find_vertical_seam.
"""

from __future__ import annotations

import unittest

import numpy as np

from algorithm.energy import compute_energy
from algorithm.seam_finder import find_vertical_seam
from algorithm.seam_removal import remove_horizontal_seam, remove_vertical_seam


class TestSeamRemoval(unittest.TestCase):
    """Test suite for vertical seam removal operation."""

    # --- 1. Known Seam from Small Image ---

    def test_remove_known_seam_small_image(self) -> None:
        """Remove a known seam from a 2x4 RGB image and verify exact pixel values."""
        # 2 rows, 4 columns, 3 channels
        # Row 0 pixels: [0, 1, 2], [3, 4, 5], [6, 7, 8], [9, 10, 11]
        # Row 1 pixels: [12, 13, 14], [15, 16, 17], [18, 19, 20], [21, 22, 23]
        img = np.arange(24, dtype=np.uint8).reshape((2, 4, 3))
        seam = np.array([1, 2], dtype=np.int64)

        result = remove_vertical_seam(img, seam)

        self.assertEqual(result.shape, (2, 3, 3))
        self.assertEqual(result.dtype, np.uint8)

        # Expected Row 0: removed col 1 [3, 4, 5] -> remaining: col 0, 2, 3
        expected_row0 = np.array([
            [0, 1, 2],
            [6, 7, 8],
            [9, 10, 11],
        ], dtype=np.uint8)
        np.testing.assert_array_equal(result[0], expected_row0)

        # Expected Row 1: removed col 2 [18, 19, 20] -> remaining: col 0, 1, 3
        expected_row1 = np.array([
            [12, 13, 14],
            [15, 16, 17],
            [21, 22, 23],
        ], dtype=np.uint8)
        np.testing.assert_array_equal(result[1], expected_row1)

    # --- 2. Pixel Correspondence ---

    def test_pixel_correspondence(self) -> None:
        """Verify each output pixel corresponds to original pixel before or after seam."""
        height, width = 6, 8
        rng = np.random.default_rng(seed=42)
        img = rng.integers(0, 256, (height, width, 3), dtype=np.uint8)
        seam = np.array([3, 4, 4, 3, 2, 2], dtype=np.int64)

        result = remove_vertical_seam(img, seam)

        for y in range(height):
            rem_col = seam[y]
            # Left of seam
            np.testing.assert_array_equal(result[y, :rem_col, :], img[y, :rem_col, :])
            # Right of seam
            np.testing.assert_array_equal(result[y, rem_col:, :], img[y, rem_col + 1:, :])

    # --- 3. Output Shape ---

    def test_output_shape(self) -> None:
        """Output shape is strictly (H, W - 1, 3)."""
        height, width = 15, 20
        img = np.zeros((height, width, 3), dtype=np.uint8)
        seam = np.full(height, 5, dtype=np.int64)

        result = remove_vertical_seam(img, seam)
        self.assertEqual(result.shape, (height, width - 1, 3))

    # --- 4. Output Dtype Matches Input ---

    def test_output_dtype_matches_input(self) -> None:
        """Output array retains uint8 dtype."""
        img = np.ones((5, 5, 3), dtype=np.uint8)
        seam = np.array([0, 1, 2, 1, 0], dtype=np.int64)

        result = remove_vertical_seam(img, seam)
        self.assertEqual(result.dtype, np.uint8)

    # --- 5. Seam Changing Columns Between Rows ---

    def test_seam_changes_columns_between_adjacent_rows(self) -> None:
        """Seams with diagonal steps (+1, -1) remove correct pixels on every row."""
        height, width = 4, 6
        img = np.arange(height * width * 3, dtype=np.uint8).reshape((height, width, 3))
        seam = np.array([1, 2, 3, 2], dtype=np.int64)

        result = remove_vertical_seam(img, seam)
        self.assertEqual(result.shape, (height, width - 1, 3))
        for y in range(height):
            c = seam[y]
            np.testing.assert_array_equal(result[y, :c], img[y, :c])
            np.testing.assert_array_equal(result[y, c:], img[y, c + 1:])

    # --- 6. Left Boundary Seam Removal ---

    def test_left_boundary_seam_removal(self) -> None:
        """Removing seam along column 0 shifts all columns 1..W-1 to 0..W-2."""
        height, width = 5, 5
        img = np.arange(height * width * 3, dtype=np.uint8).reshape((height, width, 3))
        seam = np.zeros(height, dtype=np.int64)

        result = remove_vertical_seam(img, seam)
        self.assertEqual(result.shape, (height, width - 1, 3))
        np.testing.assert_array_equal(result, img[:, 1:, :])

    # --- 7. Right Boundary Seam Removal ---

    def test_right_boundary_seam_removal(self) -> None:
        """Removing seam along column W-1 leaves columns 0..W-2 untouched."""
        height, width = 5, 5
        img = np.arange(height * width * 3, dtype=np.uint8).reshape((height, width, 3))
        seam = np.full(height, width - 1, dtype=np.int64)

        result = remove_vertical_seam(img, seam)
        self.assertEqual(result.shape, (height, width - 1, 3))
        np.testing.assert_array_equal(result, img[:, :-1, :])

    # --- 8. One-Row Image ---

    def test_one_row_image(self) -> None:
        """A 1xW image with W >= 2 removes the specified single pixel."""
        img = np.array([[[10, 10, 10], [20, 20, 20], [30, 30, 30]]], dtype=np.uint8)
        seam = np.array([1], dtype=np.int64)

        result = remove_vertical_seam(img, seam)
        self.assertEqual(result.shape, (1, 2, 3))
        expected = np.array([[[10, 10, 10], [30, 30, 30]]], dtype=np.uint8)
        np.testing.assert_array_equal(result, expected)

    # --- 9. One-Column Image Rejected ---

    def test_one_column_image_rejected(self) -> None:
        """Images with width < 2 are rejected because removal leaves 0 columns."""
        img = np.zeros((5, 1, 3), dtype=np.uint8)
        seam = np.zeros(5, dtype=np.int64)

        with self.assertRaises(ValueError):
            remove_vertical_seam(img, seam)

    # --- 10. Non-Square Images ---

    def test_non_square_tall_and_wide_images(self) -> None:
        """Properly removes seams from tall (H > W) and wide (W > H) images."""
        # Tall: (10, 4, 3)
        tall_img = np.zeros((10, 4, 3), dtype=np.uint8)
        tall_seam = np.array([1, 1, 2, 2, 2, 1, 0, 0, 1, 2], dtype=np.int64)
        tall_res = remove_vertical_seam(tall_img, tall_seam)
        self.assertEqual(tall_res.shape, (10, 3, 3))

        # Wide: (3, 12, 3)
        wide_img = np.zeros((3, 12, 3), dtype=np.uint8)
        wide_seam = np.array([5, 6, 5], dtype=np.int64)
        wide_res = remove_vertical_seam(wide_img, wide_seam)
        self.assertEqual(wide_res.shape, (3, 11, 3))

    # --- 11. Reject Non-NumPy Image ---

    def test_reject_non_numpy_image(self) -> None:
        """Non-numpy image inputs raise TypeError."""
        seam = np.array([0, 0], dtype=np.int64)
        with self.assertRaises(TypeError):
            remove_vertical_seam([[[1, 2, 3], [4, 5, 6]]], seam)  # type: ignore

    # --- 12. Reject Wrong Dimensions or Channels ---

    def test_reject_wrong_dimensions_or_channels(self) -> None:
        """2D images, 4D images, or 4-channel images are rejected."""
        seam = np.array([0, 0], dtype=np.int64)

        # 2D grayscale
        with self.assertRaises(ValueError):
            remove_vertical_seam(np.zeros((2, 4), dtype=np.uint8), seam)

        # 4-channel RGBA
        with self.assertRaises(ValueError):
            remove_vertical_seam(np.zeros((2, 4, 4), dtype=np.uint8), seam)

        # 4D tensor
        with self.assertRaises(ValueError):
            remove_vertical_seam(np.zeros((1, 2, 4, 3), dtype=np.uint8), seam)

    # --- 13. Reject Empty Images ---

    def test_reject_empty_images(self) -> None:
        """Empty dimensions raise ValueError."""
        with self.assertRaises(ValueError):
            remove_vertical_seam(np.zeros((0, 4, 3), dtype=np.uint8), np.array([], dtype=np.int64))

        with self.assertRaises(ValueError):
            remove_vertical_seam(np.zeros((4, 0, 3), dtype=np.uint8), np.zeros(4, dtype=np.int64))

    # --- 14. Reject Non-1D Seam ---

    def test_reject_non_1d_seam(self) -> None:
        """2D seams or scalar seams raise ValueError or TypeError."""
        img = np.zeros((4, 4, 3), dtype=np.uint8)

        # 2D column vector
        with self.assertRaises(ValueError):
            remove_vertical_seam(img, np.zeros((4, 1), dtype=np.int64))

        # Non-array seam
        with self.assertRaises(TypeError):
            remove_vertical_seam(img, [0, 0, 0, 0])  # type: ignore

    # --- 15. Reject Seam Length Mismatch ---

    def test_reject_seam_length_mismatch(self) -> None:
        """Seams whose length differs from image height raise ValueError."""
        img = np.zeros((5, 5, 3), dtype=np.uint8)

        # Length 4 != 5
        with self.assertRaises(ValueError):
            remove_vertical_seam(img, np.zeros(4, dtype=np.int64))

        # Length 6 != 5
        with self.assertRaises(ValueError):
            remove_vertical_seam(img, np.zeros(6, dtype=np.int64))

    # --- 16. Reject Floating-Point Seam Indices ---

    def test_reject_floating_point_seam_indices(self) -> None:
        """Float seam indices are rejected without silent truncation."""
        img = np.zeros((3, 4, 3), dtype=np.uint8)
        float_seam = np.array([1.0, 2.0, 1.0], dtype=np.float64)

        with self.assertRaises(ValueError):
            remove_vertical_seam(img, float_seam)

    # --- 17. Reject Out-of-Range Indices ---

    def test_reject_out_of_range_indices(self) -> None:
        """Negative indices or indices >= width raise ValueError."""
        img = np.zeros((3, 4, 3), dtype=np.uint8)

        # Negative index
        with self.assertRaises(ValueError):
            remove_vertical_seam(img, np.array([-1, 0, 0], dtype=np.int64))

        # Index == width
        with self.assertRaises(ValueError):
            remove_vertical_seam(img, np.array([0, 4, 0], dtype=np.int64))

        # Index > width
        with self.assertRaises(ValueError):
            remove_vertical_seam(img, np.array([0, 10, 0], dtype=np.int64))

    # --- 18. Reject Disconnected Seams ---

    def test_reject_disconnected_seams(self) -> None:
        """Adjacent row column difference > 1 raises ValueError."""
        img = np.zeros((4, 6, 3), dtype=np.uint8)
        disconnected = np.array([1, 3, 3, 3], dtype=np.int64)  # jump from 1 to 3

        with self.assertRaises(ValueError):
            remove_vertical_seam(img, disconnected)

    # --- 19. Reject Invalid Image Dtypes ---

    def test_reject_invalid_image_dtypes(self) -> None:
        """Non-uint8 images (e.g. float64, int32) raise ValueError."""
        seam = np.array([1, 1], dtype=np.int64)

        float_img = np.zeros((2, 4, 3), dtype=np.float64)
        with self.assertRaises(ValueError):
            remove_vertical_seam(float_img, seam)

        int_img = np.zeros((2, 4, 3), dtype=np.int32)
        with self.assertRaises(ValueError):
            remove_vertical_seam(int_img, seam)

    # --- 20. Non-Mutation on Success ---

    def test_image_immutability_on_success(self) -> None:
        """Original image array is completely unmodified after successful removal."""
        rng = np.random.default_rng(seed=101)
        img = rng.integers(0, 256, (5, 6, 3), dtype=np.uint8)
        img_copy = img.copy()
        seam = np.array([1, 2, 2, 3, 2], dtype=np.int64)

        _ = remove_vertical_seam(img, seam)

        np.testing.assert_array_equal(img, img_copy)

    # --- 21. Non-Mutation on Failure ---

    def test_image_immutability_on_failure(self) -> None:
        """Original image array is completely unmodified when an invalid seam is rejected."""
        img = np.zeros((3, 4, 3), dtype=np.uint8)
        img_copy = img.copy()
        invalid_seam = np.array([0, 3, 0], dtype=np.int64)  # disconnected

        with self.assertRaises(ValueError):
            remove_vertical_seam(img, invalid_seam)

        np.testing.assert_array_equal(img, img_copy)

    # --- 22. End-to-End Integration Test ---

    def test_end_to_end_pipeline_integration(self) -> None:
        """Tests compute_energy -> find_vertical_seam -> remove_vertical_seam pipeline."""
        height, width = 12, 16
        # Create an image with a distinct bright red vertical line at column 10
        img = np.zeros((height, width, 3), dtype=np.uint8)
        img[:, 10, :] = [255, 0, 0]

        # Step 2: Compute energy
        energy = compute_energy(img)
        self.assertEqual(energy.shape, (height, width))

        # Step 3: Find seam
        seam = find_vertical_seam(energy)
        self.assertEqual(seam.shape, (height,))
        # Since column 10 has high energy, the seam must avoid column 10
        self.assertTrue(10 not in seam)

        # Step 4: Remove seam
        carved = remove_vertical_seam(img, seam)
        self.assertEqual(carved.shape, (height, width - 1, 3))
        self.assertEqual(carved.dtype, np.uint8)

        # Verify that all pixels from img not on the seam are preserved in carved
        for y in range(height):
            rem_x = seam[y]
            np.testing.assert_array_equal(carved[y, :rem_x], img[y, :rem_x])
            np.testing.assert_array_equal(carved[y, rem_x:], img[y, rem_x + 1:])

    # =========================================================================
    # --- Horizontal Seam Removal Tests ---
    # =========================================================================

    def test_remove_horizontal_seam_known_result(self) -> None:
        """Remove a known horizontal seam from a 4x3 image and verify exact pixels."""
        # Shape: (4, 3, 3)
        # Column 0: remove row 1
        # Column 1: remove row 2
        # Column 2: remove row 1
        img = np.arange(36, dtype=np.uint8).reshape((4, 3, 3))
        seam = np.array([1, 2, 1], dtype=np.int64)

        result = remove_horizontal_seam(img, seam)

        self.assertEqual(result.shape, (3, 3, 3))
        self.assertEqual(result.dtype, np.uint8)

        # Expected Column 0: original rows 0, 2, 3
        np.testing.assert_array_equal(result[:, 0, :], img[[0, 2, 3], 0, :])
        # Expected Column 1: original rows 0, 1, 3
        np.testing.assert_array_equal(result[:, 1, :], img[[0, 1, 3], 1, :])
        # Expected Column 2: original rows 0, 2, 3
        np.testing.assert_array_equal(result[:, 2, :], img[[0, 2, 3], 2, :])

    def test_remove_horizontal_seam_output_shape_and_dtype(self) -> None:
        """Output shape is strictly (H - 1, W, 3) and dtype is uint8."""
        height, width = 7, 10
        img = np.zeros((height, width, 3), dtype=np.uint8)
        seam = np.full(width, 3, dtype=np.int64)

        result = remove_horizontal_seam(img, seam)

        self.assertEqual(result.shape, (height - 1, width, 3))
        self.assertEqual(result.dtype, np.uint8)

    def test_remove_horizontal_seam_pixel_correspondence(self) -> None:
        """Verify each output pixel matches original pixel before or after removed row."""
        height, width = 8, 6
        rng = np.random.default_rng(seed=123)
        img = rng.integers(0, 256, (height, width, 3), dtype=np.uint8)
        seam = np.array([2, 3, 3, 4, 3, 2], dtype=np.int64)

        result = remove_horizontal_seam(img, seam)

        self.assertEqual(result.shape, (height - 1, width, 3))
        for x in range(width):
            rem_y = seam[x]
            # Above seam: unchanged row indices
            np.testing.assert_array_equal(result[:rem_y, x, :], img[:rem_y, x, :])
            # Below seam: shifted up by one row
            np.testing.assert_array_equal(result[rem_y:, x, :], img[rem_y + 1:, x, :])

    def test_remove_horizontal_seam_varying_rows(self) -> None:
        """Removing a zigzag seam across columns carves the correct path."""
        height, width = 5, 5
        img = np.arange(height * width * 3, dtype=np.uint8).reshape((height, width, 3))
        seam = np.array([0, 1, 2, 1, 0], dtype=np.int64)

        result = remove_horizontal_seam(img, seam)

        self.assertEqual(result.shape, (height - 1, width, 3))
        for x in range(width):
            r = seam[x]
            np.testing.assert_array_equal(result[:r, x], img[:r, x])
            np.testing.assert_array_equal(result[r:, x], img[r + 1:, x])

    def test_remove_horizontal_seam_edge_rows(self) -> None:
        """Top edge (row 0) and bottom edge (row H - 1) seams carve correctly."""
        height, width = 6, 4
        img = np.arange(height * width * 3, dtype=np.uint8).reshape((height, width, 3))

        # Top boundary seam: row 0
        top_seam = np.zeros(width, dtype=np.int64)
        top_res = remove_horizontal_seam(img, top_seam)
        self.assertEqual(top_res.shape, (height - 1, width, 3))
        np.testing.assert_array_equal(top_res, img[1:, :, :])

        # Bottom boundary seam: row H - 1
        bottom_seam = np.full(width, height - 1, dtype=np.int64)
        bottom_res = remove_horizontal_seam(img, bottom_seam)
        self.assertEqual(bottom_res.shape, (height - 1, width, 3))
        np.testing.assert_array_equal(bottom_res, img[:-1, :, :])

    def test_remove_horizontal_seam_one_column_image(self) -> None:
        """A Hx1 image (width=1, height >= 2) can have a horizontal seam removed."""
        img = np.array([[[10, 20, 30]], [[40, 50, 60]], [[70, 80, 90]]], dtype=np.uint8)
        seam = np.array([1], dtype=np.int64)

        result = remove_horizontal_seam(img, seam)

        self.assertEqual(result.shape, (2, 1, 3))
        expected = np.array([[[10, 20, 30]], [[70, 80, 90]]], dtype=np.uint8)
        np.testing.assert_array_equal(result, expected)

    def test_remove_horizontal_seam_rejects_height_less_than_two(self) -> None:
        """Images with height < 2 are rejected because removal leaves 0 rows."""
        img = np.zeros((1, 5, 3), dtype=np.uint8)
        seam = np.zeros(5, dtype=np.int64)

        with self.assertRaises(ValueError):
            remove_horizontal_seam(img, seam)

    def test_remove_horizontal_seam_rejects_wrong_length(self) -> None:
        """Seams whose length differs from image width raise ValueError."""
        img = np.zeros((5, 6, 3), dtype=np.uint8)

        # Length 5 != 6
        with self.assertRaises(ValueError):
            remove_horizontal_seam(img, np.zeros(5, dtype=np.int64))

        # Length 7 != 6
        with self.assertRaises(ValueError):
            remove_horizontal_seam(img, np.zeros(7, dtype=np.int64))

    def test_remove_horizontal_seam_rejects_out_of_bounds(self) -> None:
        """Negative row indices or indices >= height raise ValueError."""
        img = np.zeros((4, 4, 3), dtype=np.uint8)

        # Negative index
        with self.assertRaises(ValueError):
            remove_horizontal_seam(img, np.array([0, -1, 0, 0], dtype=np.int64))

        # Index == height
        with self.assertRaises(ValueError):
            remove_horizontal_seam(img, np.array([0, 4, 0, 0], dtype=np.int64))

        # Index > height
        with self.assertRaises(ValueError):
            remove_horizontal_seam(img, np.array([0, 10, 0, 0], dtype=np.int64))

    def test_remove_horizontal_seam_rejects_disconnected(self) -> None:
        """Adjacent column difference > 1 in row coordinates raises ValueError."""
        img = np.zeros((5, 4, 3), dtype=np.uint8)
        disconnected = np.array([1, 3, 3, 2], dtype=np.int64)  # jump from 1 to 3

        with self.assertRaises(ValueError):
            remove_horizontal_seam(img, disconnected)

    def test_remove_horizontal_seam_rejects_non_integer_and_bool(self) -> None:
        """Float and boolean seam indices are rejected."""
        img = np.zeros((4, 3, 3), dtype=np.uint8)

        # Float indices
        float_seam = np.array([1.0, 2.0, 1.0], dtype=np.float64)
        with self.assertRaises(ValueError):
            remove_horizontal_seam(img, float_seam)

        # Boolean indices
        bool_seam = np.array([True, False, True])
        with self.assertRaises(ValueError):
            remove_horizontal_seam(img, bool_seam)

    def test_remove_horizontal_seam_rejects_invalid_images(self) -> None:
        """Rejects non-arrays, 2D images, 4 channels, empty images, and non-uint8."""
        valid_seam = np.array([0, 0, 0, 0], dtype=np.int64)

        # Non-array
        with self.assertRaises(TypeError):
            remove_horizontal_seam([[[1, 2, 3]]], valid_seam)  # type: ignore

        # 2D grayscale
        with self.assertRaises(ValueError):
            remove_horizontal_seam(np.zeros((4, 4), dtype=np.uint8), valid_seam)

        # 4-channel RGBA
        with self.assertRaises(ValueError):
            remove_horizontal_seam(np.zeros((4, 4, 4), dtype=np.uint8), valid_seam)

        # Empty image
        with self.assertRaises(ValueError):
            remove_horizontal_seam(np.zeros((0, 4, 3), dtype=np.uint8), valid_seam)

        with self.assertRaises(ValueError):
            remove_horizontal_seam(np.zeros((4, 0, 3), dtype=np.uint8), np.array([], dtype=np.int64))

        # Non-uint8 image
        with self.assertRaises(ValueError):
            remove_horizontal_seam(np.zeros((4, 4, 3), dtype=np.float64), valid_seam)

    def test_remove_horizontal_seam_immutability(self) -> None:
        """Original image array is completely unmodified on success or failure."""
        rng = np.random.default_rng(seed=321)
        img = rng.integers(0, 256, (6, 5, 3), dtype=np.uint8)
        img_copy = img.copy()
        seam = np.array([2, 3, 3, 2, 1], dtype=np.int64)

        # Success case
        _ = remove_horizontal_seam(img, seam)
        np.testing.assert_array_equal(img, img_copy)

        # Failure case (invalid seam)
        invalid_seam = np.array([0, 4, 0, 0, 0], dtype=np.int64)
        with self.assertRaises(ValueError):
            remove_horizontal_seam(img, invalid_seam)
        np.testing.assert_array_equal(img, img_copy)



if __name__ == "__main__":
    unittest.main()
