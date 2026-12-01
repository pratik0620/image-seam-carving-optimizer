"""Milestone 4D — Accurate Seam Visualization Regression Test Suite.

Verifies:
1. Vertical seam visualization displays all removed vertical seams (multiple seams).
2. Horizontal seam visualization displays all removed horizontal seams (multiple seams).
3. Both-direction resizing coordinates are accurately mapped back to original space
   and vertical/horizontal removed pixel sets are completely disjoint.
4. Conservation of pixels: removing mapped vertical + horizontal seam masks from the
   original image leaves the exact pixels of the resized output.
5. Width-only resizing produces accurate vertical overlay and zero phantom horizontal seams.
6. Height-only resizing produces accurate horizontal overlay and zero phantom vertical seams.
7. Identity resizing produces zero phantom seams in either visualization.
8. Correct visualization dimensions match original image dimensions across all modes.
9. Pre-existing/stale visualization files are cleanly replaced on new runs.
10. Resized output array is bit-for-bit identical to the core resize_width / resize_height
    algorithm without any changes to seam selection or removal.
"""

from __future__ import annotations

import shutil
import tempfile
import unittest
from pathlib import Path

import numpy as np

from algorithm.heatmap import (
    draw_seam_mask_overlay,
    map_horizontal_seams_to_original_mask,
    map_vertical_seams_to_original_mask,
)
from algorithm.image_io import load_image, save_image
from algorithm.pipeline import resize_height, resize_width
from algorithm.run import (
    DEFAULT_SEAM_HORIZONTAL_FILENAME,
    DEFAULT_SEAM_VERTICAL_FILENAME,
    run_seam_carving,
)


def _forward_track_removed_masks(
    image: np.ndarray,
    vertical_seams: list[np.ndarray],
    horizontal_seams: list[np.ndarray],
) -> tuple[np.ndarray, np.ndarray]:
    """Independent reference implementation tracking (y, x) coordinates forward."""
    h, w, _ = image.shape
    coord_y = np.broadcast_to(np.arange(h)[:, np.newaxis], (h, w)).copy()
    coord_x = np.broadcast_to(np.arange(w)[np.newaxis, :], (h, w)).copy()

    v_mask_ref = np.zeros((h, w), dtype=bool)
    for seam in vertical_seams:
        curr_h, curr_w = coord_x.shape
        rows = np.arange(curr_h)
        orig_y = coord_y[rows, seam]
        orig_x = coord_x[rows, seam]
        v_mask_ref[orig_y, orig_x] = True

        next_y = np.empty((curr_h, curr_w - 1), dtype=coord_y.dtype)
        next_x = np.empty((curr_h, curr_w - 1), dtype=coord_x.dtype)
        for r in range(curr_h):
            c = seam[r]
            next_y[r, :c] = coord_y[r, :c]
            next_y[r, c:] = coord_y[r, c + 1:]
            next_x[r, :c] = coord_x[r, :c]
            next_x[r, c:] = coord_x[r, c + 1:]
        coord_y, coord_x = next_y, next_x

    h_mask_ref = np.zeros((h, w), dtype=bool)
    for seam in horizontal_seams:
        curr_h, curr_w = coord_y.shape
        cols = np.arange(curr_w)
        orig_y = coord_y[seam, cols]
        orig_x = coord_x[seam, cols]
        h_mask_ref[orig_y, orig_x] = True

        next_y = np.empty((curr_h - 1, curr_w), dtype=coord_y.dtype)
        next_x = np.empty((curr_h - 1, curr_w), dtype=coord_x.dtype)
        for c in range(curr_w):
            r = seam[c]
            next_y[:r, c] = coord_y[:r, c]
            next_y[r:, c] = coord_y[r + 1:, c]
            next_x[:r, c] = coord_x[:r, c]
            next_x[r:, c] = coord_x[r + 1:, c]
        coord_y, coord_x = next_y, next_x

    return v_mask_ref, h_mask_ref


class TestMilestone4DSeamVisualization(unittest.TestCase):
    def setUp(self) -> None:
        self.temp_dir = tempfile.mkdtemp()
        self.temp_path = Path(self.temp_dir)
        self.output_dir = self.temp_path / "outputs"

        # Deterministic textured RGB image with clear features and low-energy areas
        rng = np.random.default_rng(seed=2026)
        self.orig_h, self.orig_w = 24, 32
        self.img = rng.integers(10, 180, (self.orig_h, self.orig_w, 3), dtype=np.uint8)
        # Add a high-energy block so seams weave around it
        self.img[8:16, 12:20, :] = [240, 240, 240]
        self.input_path = self.temp_path / "textured.png"
        save_image(self.img, self.input_path)

    def tearDown(self) -> None:
        shutil.rmtree(self.temp_dir, ignore_errors=True)

    # -------------------------------------------------------------------------
    # 1. Exact Coordinate Mapping & Conservation of Pixels
    # -------------------------------------------------------------------------

    def test_coordinate_mapping_matches_forward_reference(self) -> None:
        """Inverse seam coordinate mapping exactly matches forward coordinate tracking."""
        target_w, target_h = 22, 17
        mid_img, v_seams = resize_width(self.img, target_w, return_seams=True)
        final_img, h_seams = resize_height(mid_img, target_h, return_seams=True)

        v_mask = map_vertical_seams_to_original_mask(self.orig_h, self.orig_w, v_seams)
        h_mask = map_horizontal_seams_to_original_mask(self.orig_h, self.orig_w, v_mask, h_seams)
        v_ref, h_ref = _forward_track_removed_masks(self.img, v_seams, h_seams)

        np.testing.assert_array_equal(v_mask, v_ref)
        np.testing.assert_array_equal(h_mask, h_ref)

        # Disjointness and exact pixel counts
        self.assertFalse(np.any(v_mask & h_mask))
        self.assertEqual(int(np.sum(v_mask)), (self.orig_w - target_w) * self.orig_h)
        self.assertEqual(int(np.sum(h_mask)), (self.orig_h - target_h) * target_w)

        # Surviving pixel conservation check:
        # Remove v_mask along rows -> height x target_w; then remove h_mask surviving -> target_h x target_w
        mid_surviving = self.img[~v_mask].reshape(self.orig_h, target_w, 3)
        np.testing.assert_array_equal(mid_surviving, mid_img)

        both_removed = v_mask | h_mask
        surviving_pixels = self.img[~both_removed]
        self.assertEqual(len(surviving_pixels), target_w * target_h)
        np.testing.assert_array_equal(
            np.sort(surviving_pixels.view([("", self.img.dtype)] * 3).ravel()),
            np.sort(final_img.reshape(-1, 3).view([("", final_img.dtype)] * 3).ravel()),
        )

    # -------------------------------------------------------------------------
    # 2. Multiple Vertical Seams Visualization
    # -------------------------------------------------------------------------

    def test_vertical_seam_visualization_shows_all_removed_seams(self) -> None:
        """Width reduction highlights every single removed vertical seam pixel, not just one seam."""
        target_w, target_h = 25, self.orig_h  # 7 vertical seams removed
        result = run_seam_carving(
            target_width=target_w,
            target_height=target_h,
            input_path=self.input_path,
            output_dir=self.output_dir,
            verbose=False,
        )

        seam_vert = load_image(result["seam_vertical_path"])
        seam_horiz = load_image(result["seam_horizontal_path"])

        self.assertEqual(seam_vert.shape, (self.orig_h, self.orig_w, 3))
        self.assertEqual(seam_horiz.shape, (self.orig_h, self.orig_w, 3))

        # Exactly 7 * orig_h pixels modified in seam_vertical.png
        changed_v = np.any(seam_vert != self.img, axis=2)
        self.assertEqual(int(np.sum(changed_v)), 7 * self.orig_h)

        # Every row has exactly 7 vertical seam pixels highlighted
        self.assertTrue(np.all(np.sum(changed_v, axis=1) == 7))

        # Width-only resize -> zero phantom seams in horizontal visualization
        np.testing.assert_array_equal(seam_horiz, self.img)

    # -------------------------------------------------------------------------
    # 3. Multiple Horizontal Seams Visualization
    # -------------------------------------------------------------------------

    def test_horizontal_seam_visualization_shows_all_removed_seams(self) -> None:
        """Height reduction highlights every single removed horizontal seam pixel, not just one seam."""
        target_w, target_h = self.orig_w, 18  # 6 horizontal seams removed
        result = run_seam_carving(
            target_width=target_w,
            target_height=target_h,
            input_path=self.input_path,
            output_dir=self.output_dir,
            verbose=False,
        )

        seam_vert = load_image(result["seam_vertical_path"])
        seam_horiz = load_image(result["seam_horizontal_path"])

        self.assertEqual(seam_vert.shape, (self.orig_h, self.orig_w, 3))
        self.assertEqual(seam_horiz.shape, (self.orig_h, self.orig_w, 3))

        # Exactly 6 * orig_w pixels modified in seam_horizontal.png
        changed_h = np.any(seam_horiz != self.img, axis=2)
        self.assertEqual(int(np.sum(changed_h)), 6 * self.orig_w)

        # Every column has exactly 6 horizontal seam pixels highlighted
        self.assertTrue(np.all(np.sum(changed_h, axis=0) == 6))

        # Height-only resize -> zero phantom seams in vertical visualization
        np.testing.assert_array_equal(seam_vert, self.img)

    # -------------------------------------------------------------------------
    # 4. Both-Direction Resizing Visualization
    # -------------------------------------------------------------------------

    def test_both_direction_resizing_visualizations(self) -> None:
        """Both-direction resize visualizes all vertical and all horizontal seams accurately."""
        target_w, target_h = 26, 19  # 6 vertical, 5 horizontal
        result = run_seam_carving(
            target_width=target_w,
            target_height=target_h,
            input_path=self.input_path,
            output_dir=self.output_dir,
            verbose=False,
        )

        self.assertEqual(result["vertical_seams_removed"], 6)
        self.assertEqual(result["horizontal_seams_removed"], 5)
        self.assertTrue(result["has_vertical_seams"])
        self.assertTrue(result["has_horizontal_seams"])
        self.assertEqual(result["seam_visualization_mode"], "all_mapped_to_original")

        seam_vert = load_image(result["seam_vertical_path"])
        seam_horiz = load_image(result["seam_horizontal_path"])

        self.assertEqual(seam_vert.shape, (self.orig_h, self.orig_w, 3))
        self.assertEqual(seam_horiz.shape, (self.orig_h, self.orig_w, 3))

        changed_v = np.any(seam_vert != self.img, axis=2)
        changed_h = np.any(seam_horiz != self.img, axis=2)

        self.assertEqual(int(np.sum(changed_v)), 6 * self.orig_h)
        self.assertEqual(int(np.sum(changed_h)), 5 * target_w)
        # Disjoint vertical vs horizontal seam pixels
        self.assertFalse(np.any(changed_v & changed_h))

    # -------------------------------------------------------------------------
    # 5. Identity Resize (Zero Phantom Seams)
    # -------------------------------------------------------------------------

    def test_identity_resize_has_zero_phantom_seams(self) -> None:
        """Identity resize removes zero seams and draws no phantom overlay lines."""
        result = run_seam_carving(
            target_width=self.orig_w,
            target_height=self.orig_h,
            input_path=self.input_path,
            output_dir=self.output_dir,
            verbose=False,
        )

        self.assertEqual(result["vertical_seams_removed"], 0)
        self.assertEqual(result["horizontal_seams_removed"], 0)
        self.assertFalse(result["has_vertical_seams"])
        self.assertFalse(result["has_horizontal_seams"])

        seam_vert = load_image(result["seam_vertical_path"])
        seam_horiz = load_image(result["seam_horizontal_path"])
        np.testing.assert_array_equal(seam_vert, self.img)
        np.testing.assert_array_equal(seam_horiz, self.img)

    # -------------------------------------------------------------------------
    # 6. Stale Output Overwrite Check
    # -------------------------------------------------------------------------

    def test_stale_visualization_files_are_replaced(self) -> None:
        """Subsequent run cleanly overwrites stale seam visualizations (e.g. both -> width-only)."""
        # Run 1: both dimensions (leaves horizontal seams in seam_horizontal.png)
        run_seam_carving(
            target_width=28,
            target_height=20,
            input_path=self.input_path,
            output_dir=self.output_dir,
            verbose=False,
        )
        horiz_run1 = load_image(self.output_dir / DEFAULT_SEAM_HORIZONTAL_FILENAME)
        self.assertTrue(np.any(horiz_run1 != self.img))

        # Run 2: width-only into same output directory -> horizontal visualization must clear stale red seams
        run_seam_carving(
            target_width=28,
            target_height=self.orig_h,
            input_path=self.input_path,
            output_dir=self.output_dir,
            verbose=False,
        )
        horiz_run2 = load_image(self.output_dir / DEFAULT_SEAM_HORIZONTAL_FILENAME)
        np.testing.assert_array_equal(horiz_run2, self.img)

        vert_run2 = load_image(self.output_dir / DEFAULT_SEAM_VERTICAL_FILENAME)
        self.assertEqual(int(np.sum(np.any(vert_run2 != self.img, axis=2))), 4 * self.orig_h)

    # -------------------------------------------------------------------------
    # 7. Resized Output Unchanged (Algorithm Fidelity)
    # -------------------------------------------------------------------------

    def test_resized_output_identical_to_baseline_algorithm(self) -> None:
        """Recording seams and generating overlays never alters the resized output image."""
        target_w, target_h = 25, 19

        # Direct unmodified pipeline calls (return_seams=False)
        expected_mid = resize_width(self.img, target_w)
        expected_final = resize_height(expected_mid, target_h)

        # Pipeline runner with full seam recording + visualization
        result = run_seam_carving(
            target_width=target_w,
            target_height=target_h,
            input_path=self.input_path,
            output_dir=self.output_dir,
            verbose=False,
        )
        actual_final = load_image(result["resized_image_path"])

        np.testing.assert_array_equal(actual_final, expected_final)

    # -------------------------------------------------------------------------
    # 8. Alpha Blending Preserves Underlying Image Detail
    # -------------------------------------------------------------------------

    def test_alpha_overlay_preserves_underlying_detail(self) -> None:
        """Semi-transparent overlay distinguishes dark vs bright pixels beneath carved seams."""
        img = np.zeros((4, 4, 3), dtype=np.uint8)
        img[:, 0, :] = [0, 0, 0]        # black column
        img[:, 1, :] = [200, 200, 200]  # bright gray column
        mask = np.zeros((4, 4), dtype=bool)
        mask[:, :2] = True

        overlay = draw_seam_mask_overlay(img, mask, color=(255, 0, 0), alpha=0.75)

        # Red overlay applied to both columns, but underlying luminance difference remains visible
        self.assertGreater(overlay[0, 1, 0], overlay[0, 0, 0])
        self.assertGreater(overlay[0, 1, 1], overlay[0, 0, 1])
        self.assertEqual(int(overlay[0, 0, 0]), round(0.75 * 255))
        # Unmasked columns remain untouched
        np.testing.assert_array_equal(overlay[:, 2:, :], img[:, 2:, :])


if __name__ == "__main__":
    unittest.main()
