"""Automated unit tests for algorithm/pipeline.py (resize_width).

Verifies:
1. Shrinking width by exactly one pixel.
2. Shrinking width by several pixels.
3. Shrinking to minimal valid width (target_width = 1).
4. Same-width identity case (returns a separate copy with identical values).
5. Exact output dimensions (original_height, target_width, 3).
6. Exact output dtype (uint8).
7. Original input array remains unmodified (immutability).
8. Rejection of target_width == 0.
9. Rejection of negative target_width.
10. Rejection of target_width > current_width (no enlargement).
11. Rejection of non-integer target_width (floats and booleans).
12. Rejection of invalid image inputs (non-array, wrong shape, non-uint8).
13. Recalculation verification: compute_energy and find_vertical_seam are called
    repeatedly for each removed seam with updated image widths.
14. Edge cases for small valid images (e.g. 1x3 -> 1x1, 2x2 -> 2x1).
15. Content-awareness: low-energy regions are carved before high-energy features.
"""

from __future__ import annotations

import unittest
from unittest.mock import patch

import numpy as np

from algorithm.pipeline import resize_width


class TestResizeWidthPipeline(unittest.TestCase):
    """Test suite for the iterative vertical seam carving pipeline."""

    # --- 1. Shrink by Exactly One Pixel ---

    def test_shrink_by_one_pixel(self) -> None:
        """Width is reduced by exactly 1 pixel (W -> W - 1)."""
        height, width = 10, 8
        img = np.random.randint(0, 256, (height, width, 3), dtype=np.uint8)

        resized = resize_width(img, target_width=width - 1)

        self.assertEqual(resized.shape, (height, width - 1, 3))
        self.assertEqual(resized.dtype, np.uint8)

    # --- 2. Shrink by Several Pixels ---

    def test_shrink_by_several_pixels(self) -> None:
        """Width is reduced by multiple pixels (e.g. from 12 to 8)."""
        height, width = 15, 12
        target_width = 8
        img = np.random.randint(0, 256, (height, width, 3), dtype=np.uint8)

        resized = resize_width(img, target_width=target_width)

        self.assertEqual(resized.shape, (height, target_width, 3))
        self.assertEqual(resized.dtype, np.uint8)

    # --- 3. Shrink to Target Width 1 ---

    def test_shrink_to_width_one(self) -> None:
        """Images can be reduced all the way to target_width = 1."""
        height, width = 6, 5
        img = np.random.randint(0, 256, (height, width, 3), dtype=np.uint8)

        resized = resize_width(img, target_width=1)

        self.assertEqual(resized.shape, (height, 1, 3))
        self.assertEqual(resized.dtype, np.uint8)

    # --- 4. Same Width Returns Copy ---

    def test_same_width_returns_independent_copy(self) -> None:
        """target_width == current_width returns an identical separate copy."""
        height, width = 8, 10
        img = np.random.randint(0, 256, (height, width, 3), dtype=np.uint8)

        result = resize_width(img, target_width=width)

        self.assertEqual(result.shape, (height, width, 3))
        np.testing.assert_array_equal(result, img)
        # Verify it is an independent copy, not the exact same array in memory
        self.assertIsNot(result, img)

    # --- 5 & 6. Output Dimensions and Dtype ---

    def test_output_shape_and_dtype(self) -> None:
        """Output shape matches (original_height, target_width, 3) with uint8 dtype."""
        height, width = 14, 18
        target_width = 11
        img = np.zeros((height, width, 3), dtype=np.uint8)

        resized = resize_width(img, target_width=target_width)

        self.assertEqual(resized.shape, (height, target_width, 3))
        self.assertEqual(resized.dtype, np.uint8)

    # --- 7. Original Input Immutability ---

    def test_original_image_remains_unchanged(self) -> None:
        """Original input array is not mutated during seam carving."""
        height, width = 10, 12
        rng = np.random.default_rng(seed=123)
        img = rng.integers(0, 256, (height, width, 3), dtype=np.uint8)
        img_copy = img.copy()

        _ = resize_width(img, target_width=7)

        np.testing.assert_array_equal(img, img_copy)

    # --- 8 & 9. Reject Zero and Negative Target Width ---

    def test_reject_zero_target_width(self) -> None:
        """Target width of 0 raises ValueError."""
        img = np.zeros((5, 5, 3), dtype=np.uint8)
        with self.assertRaises(ValueError):
            resize_width(img, target_width=0)

    def test_reject_negative_target_width(self) -> None:
        """Negative target width raises ValueError."""
        img = np.zeros((5, 5, 3), dtype=np.uint8)
        with self.assertRaises(ValueError):
            resize_width(img, target_width=-3)

    # --- 10. Reject Target Width Larger than Original ---

    def test_reject_target_width_larger_than_original(self) -> None:
        """Target width exceeding original width raises ValueError (no enlargement)."""
        img = np.zeros((5, 5, 3), dtype=np.uint8)
        with self.assertRaises(ValueError):
            resize_width(img, target_width=6)

    # --- 11. Reject Non-Integer Target Width (Floats & Booleans) ---

    def test_reject_float_target_width(self) -> None:
        """Floating point target width raises TypeError."""
        img = np.zeros((5, 8, 3), dtype=np.uint8)
        with self.assertRaises(TypeError):
            resize_width(img, target_width=4.5)  # type: ignore

    def test_reject_boolean_target_width(self) -> None:
        """Boolean target width (True or False) raises TypeError."""
        img = np.zeros((5, 8, 3), dtype=np.uint8)
        with self.assertRaises(TypeError):
            resize_width(img, target_width=True)  # type: ignore

        with self.assertRaises(TypeError):
            resize_width(img, target_width=False)  # type: ignore

    # --- 12. Reject Invalid Image Inputs ---

    def test_reject_invalid_image_inputs(self) -> None:
        """Rejects non-arrays, 2D images, 4-channel images, empty arrays, and non-uint8."""
        valid_target = 3

        # Non-array
        with self.assertRaises(TypeError):
            resize_width([[1, 2, 3]], target_width=valid_target)  # type: ignore

        # 2D grayscale
        with self.assertRaises(ValueError):
            resize_width(np.zeros((6, 6), dtype=np.uint8), target_width=valid_target)

        # 4-channel RGBA
        with self.assertRaises(ValueError):
            resize_width(np.zeros((6, 6, 4), dtype=np.uint8), target_width=valid_target)

        # Empty image
        with self.assertRaises(ValueError):
            resize_width(np.zeros((0, 6, 3), dtype=np.uint8), target_width=valid_target)

        # Non-uint8 dtype
        with self.assertRaises(ValueError):
            resize_width(np.zeros((6, 6, 3), dtype=np.float64), target_width=valid_target)

    # --- 13. Energy and Seam Recalculation Verification ---

    def test_energy_and_seam_are_recalculated_each_iteration(self) -> None:
        """Confirm compute_energy and find_vertical_seam are invoked for every removed seam."""
        height, original_width = 8, 12
        target_width = 9
        seams_to_remove = original_width - target_width  # 3 seams

        img = np.random.randint(0, 256, (height, original_width, 3), dtype=np.uint8)

        with patch("algorithm.pipeline.compute_energy", wraps=lambda x: np.ones((x.shape[0], x.shape[1]))) as mock_energy, \
             patch("algorithm.pipeline.find_vertical_seam", wraps=lambda em: np.zeros(em.shape[0], dtype=np.int64)) as mock_seam:

            result = resize_width(img, target_width=target_width)

            self.assertEqual(result.shape, (height, target_width, 3))
            # Verify exact call count equals number of removed seams
            self.assertEqual(mock_energy.call_count, seams_to_remove)
            self.assertEqual(mock_seam.call_count, seams_to_remove)

            # Verify that each call received an image of progressively narrower width
            expected_widths = [12, 11, 10]
            for call_idx, expected_w in enumerate(expected_widths):
                called_img = mock_energy.call_args_list[call_idx][0][0]
                self.assertEqual(called_img.shape[1], expected_w)

    # --- 14. Edge Cases for Small Valid Images ---

    def test_small_image_edge_cases(self) -> None:
        """Supports 1-row images and small square images."""
        # 1-row image: (1, 4, 3) -> (1, 2, 3)
        one_row = np.array([[[10, 10, 10], [50, 50, 50], [90, 90, 90], [20, 20, 20]]], dtype=np.uint8)
        resized_row = resize_width(one_row, target_width=2)
        self.assertEqual(resized_row.shape, (1, 2, 3))

        # 2x2 image -> 2x1 image
        small_square = np.ones((2, 2, 3), dtype=np.uint8)
        resized_small = resize_width(small_square, target_width=1)
        self.assertEqual(resized_small.shape, (2, 1, 3))

    # --- 15. Content-Aware Preservation ---

    def test_content_aware_feature_preservation(self) -> None:
        """Low-energy background columns are carved away while high-energy features are kept."""
        # Construct an 8x10 image with a flat black background (columns 0..6, 8..9)
        # and a high-contrast bright vertical stripe at column 7.
        height, width = 8, 10
        img = np.zeros((height, width, 3), dtype=np.uint8)
        img[:, 7, :] = [255, 255, 255]

        # Shrink from 10 to 6 columns (removing 4 low-energy background seams)
        resized = resize_width(img, target_width=6)

        self.assertEqual(resized.shape, (height, 6, 3))
        # The high-energy stripe must NOT be deleted; it should still be present in the carved image
        has_stripe_pixels = np.any(np.all(resized == [255, 255, 255], axis=2))
        self.assertTrue(
            has_stripe_pixels,
            "Content-aware carving incorrectly removed the high-energy feature",
        )


if __name__ == "__main__":
    unittest.main()
