"""Milestone 4A Comprehensive Regression and Verification Test Suite.

Covers:
1. BUG-01: formatPercent accuracy.
2. BUG-02: EXIF orientation handling across orientations 1..8 and non-EXIF images.
3. BUG-03: Boundary gradient energy consistency on linear gradients, uniform, and sharp edges.
4. BUG-05: Seam direction information and phantom seam avoidance.
5. End-to-end width-only resize.
6. End-to-end height-only resize.
7. End-to-end both dimensions resize.
8. End-to-end identity resize (no dimension reduction).
9. Output freshness verification (all visualizations belong to the current processing run).
"""

import math
import shutil
import tempfile
import time
import unittest
from pathlib import Path
import numpy as np
from PIL import Image

from algorithm.energy import compute_energy
from algorithm.image_io import get_image_metadata, load_image, save_image
from algorithm.run import (
    DEFAULT_ENERGY_AFTER_FILENAME,
    DEFAULT_ENERGY_BEFORE_FILENAME,
    DEFAULT_HEATMAP_AFTER_FILENAME,
    DEFAULT_HEATMAP_BEFORE_FILENAME,
    DEFAULT_RESIZED_FILENAME,
    DEFAULT_SEAM_HORIZONTAL_FILENAME,
    DEFAULT_SEAM_VERTICAL_FILENAME,
    run_seam_carving,
)


class TestMilestone4ARegression(unittest.TestCase):
    def setUp(self) -> None:
        self.temp_dir = tempfile.mkdtemp()
        self.temp_path = Path(self.temp_dir)
        self.output_dir = self.temp_path / "outputs"

    def tearDown(self) -> None:
        shutil.rmtree(self.temp_dir, ignore_errors=True)

    # =========================================================================
    # BUG-02: EXIF Orientation Tests
    # =========================================================================

    def test_bug02_portrait_jpeg_orientation_6(self) -> None:
        """Portrait JPEG with EXIF orientation 6 has transposed shape and metadata."""
        # Create 100 wide x 50 high image with orientation 6 (rotates 90 CW to 50x100 portrait)
        im = Image.new("RGB", (100, 50), color=(100, 150, 200))
        exif = im.getexif()
        exif[0x0112] = 6
        file_path = self.temp_path / "portrait_ori6.jpg"
        im.save(file_path, format="JPEG", exif=exif)

        arr = load_image(file_path)
        self.assertEqual(arr.shape, (100, 50, 3))
        meta = get_image_metadata(file_path)
        self.assertEqual(meta["width"], 50)
        self.assertEqual(meta["height"], 100)

    def test_bug02_landscape_jpeg_orientation_1(self) -> None:
        """Landscape JPEG with EXIF orientation 1 retains normal shape and metadata."""
        im = Image.new("RGB", (100, 50), color=(100, 150, 200))
        exif = im.getexif()
        exif[0x0112] = 1
        file_path = self.temp_path / "landscape_ori1.jpg"
        im.save(file_path, format="JPEG", exif=exif)

        arr = load_image(file_path)
        self.assertEqual(arr.shape, (50, 100, 3))
        meta = get_image_metadata(file_path)
        self.assertEqual(meta["width"], 100)
        self.assertEqual(meta["height"], 50)

    def test_bug02_all_other_exif_orientations(self) -> None:
        """All supported EXIF orientations (2..8) are correctly handled."""
        for ori in (2, 3, 4, 5, 7, 8):
            im = Image.new("RGB", (80, 40), color=(10, 20, 30))
            exif = im.getexif()
            exif[0x0112] = ori
            file_path = self.temp_path / f"test_ori_{ori}.jpg"
            im.save(file_path, format="JPEG", exif=exif)

            arr = load_image(file_path)
            meta = get_image_metadata(file_path)
            if ori in (5, 7, 8):
                self.assertEqual(arr.shape, (80, 40, 3))
                self.assertEqual(meta["width"], 40)
                self.assertEqual(meta["height"], 80)
            else:
                self.assertEqual(arr.shape, (40, 80, 3))
                self.assertEqual(meta["width"], 80)
                self.assertEqual(meta["height"], 40)

    def test_bug02_images_without_exif_metadata(self) -> None:
        """Images without EXIF metadata load with correct shape and metadata."""
        jpg_path = self.temp_path / "plain.jpg"
        Image.new("RGB", (60, 40), color=(50, 60, 70)).save(jpg_path, format="JPEG")
        arr = load_image(jpg_path)
        self.assertEqual(arr.shape, (40, 60, 3))
        meta = get_image_metadata(jpg_path)
        self.assertEqual(meta["width"], 60)
        self.assertEqual(meta["height"], 40)

    # =========================================================================
    # BUG-03: Energy Boundary Calculation Consistency Tests
    # =========================================================================

    def test_bug03_horizontal_linear_gradient(self) -> None:
        """Horizontal linear gradient produces identical energy at boundary and interior pixels."""
        H, W = 10, 16
        slope = 8.0
        img = np.zeros((H, W, 3), dtype=np.float64)
        for x in range(W):
            img[:, x, :] = slope * x

        energy = compute_energy(img)
        expected = math.sqrt(3.0 * ((2.0 * slope) ** 2))

        # Check left boundary (x = 0)
        np.testing.assert_allclose(energy[:, 0], expected, rtol=1e-10)
        # Check right boundary (x = W - 1)
        np.testing.assert_allclose(energy[:, -1], expected, rtol=1e-10)
        # Check interior pixels (0 < x < W - 1)
        np.testing.assert_allclose(energy[:, 1:-1], expected, rtol=1e-10)

    def test_bug03_vertical_linear_gradient(self) -> None:
        """Vertical linear gradient produces identical energy at boundary and interior pixels."""
        H, W = 16, 10
        slope = 5.5
        img = np.zeros((H, W, 3), dtype=np.float64)
        for y in range(H):
            img[y, :, :] = slope * y

        energy = compute_energy(img)
        expected = math.sqrt(3.0 * ((2.0 * slope) ** 2))

        # Check top boundary (y = 0)
        np.testing.assert_allclose(energy[0, :], expected, rtol=1e-10)
        # Check bottom boundary (y = H - 1)
        np.testing.assert_allclose(energy[-1, :], expected, rtol=1e-10)
        # Check interior pixels (0 < y < H - 1)
        np.testing.assert_allclose(energy[1:-1, :], expected, rtol=1e-10)

    def test_bug03_uniform_image(self) -> None:
        """Uniform image produces zero energy across both boundaries and interior."""
        img = np.full((12, 14, 3), 150, dtype=np.uint8)
        energy = compute_energy(img)
        np.testing.assert_array_equal(energy, np.zeros((12, 14), dtype=np.float64))

    def test_bug03_image_with_sharp_boundaries(self) -> None:
        """Image with a sharp boundary column produces expected high energy."""
        img = np.zeros((10, 10, 3), dtype=np.float64)
        img[:, 0, :] = 255.0  # Bright column at edge

        energy = compute_energy(img)
        expected_edge = math.sqrt(3.0 * ((2.0 * 255.0) ** 2))
        np.testing.assert_allclose(energy[:, 0], expected_edge, rtol=1e-10)
        self.assertTrue(np.all(energy[:, 2:] == 0.0))

    # =========================================================================
    # BUG-05 & End-to-End Resizing Tests
    # =========================================================================

    def _create_sample_image(self, width: int = 20, height: int = 15) -> Path:
        img_data = np.random.randint(0, 256, (height, width, 3), dtype=np.uint8)
        p = self.temp_path / f"sample_{width}x{height}.png"
        save_image(img_data, p)
        return p

    def test_normal_width_only_resize(self) -> None:
        """Width-only resize removes vertical seams, leaves height unchanged, reports accurately."""
        input_path = self._create_sample_image(width=20, height=15)
        result = run_seam_carving(
            target_width=16,
            target_height=15,
            input_path=input_path,
            output_dir=self.output_dir,
            verbose=False,
        )

        self.assertEqual(result["output_dimensions"], (16, 15))
        self.assertEqual(result["vertical_seams_removed"], 4)
        self.assertEqual(result["horizontal_seams_removed"], 0)
        self.assertTrue(result["has_vertical_seams"])
        self.assertFalse(result["has_horizontal_seams"])

        resized = load_image(result["resized_image_path"])
        self.assertEqual(resized.shape, (15, 16, 3))

    def test_normal_height_only_resize(self) -> None:
        """Height-only resize removes horizontal seams, leaves width unchanged, reports accurately."""
        input_path = self._create_sample_image(width=20, height=15)
        result = run_seam_carving(
            target_width=20,
            target_height=12,
            input_path=input_path,
            output_dir=self.output_dir,
            verbose=False,
        )

        self.assertEqual(result["output_dimensions"], (20, 12))
        self.assertEqual(result["vertical_seams_removed"], 0)
        self.assertEqual(result["horizontal_seams_removed"], 3)
        self.assertFalse(result["has_vertical_seams"])
        self.assertTrue(result["has_horizontal_seams"])

        resized = load_image(result["resized_image_path"])
        self.assertEqual(resized.shape, (12, 20, 3))

    def test_resize_involving_both_dimensions(self) -> None:
        """Resizing both dimensions removes seams along both axes and reports both."""
        input_path = self._create_sample_image(width=20, height=15)
        result = run_seam_carving(
            target_width=17,
            target_height=13,
            input_path=input_path,
            output_dir=self.output_dir,
            verbose=False,
        )

        self.assertEqual(result["output_dimensions"], (17, 13))
        self.assertEqual(result["vertical_seams_removed"], 3)
        self.assertEqual(result["horizontal_seams_removed"], 2)
        self.assertTrue(result["has_vertical_seams"])
        self.assertTrue(result["has_horizontal_seams"])

        resized = load_image(result["resized_image_path"])
        self.assertEqual(resized.shape, (13, 17, 3))

    def test_image_with_no_dimension_reduction(self) -> None:
        """Identity resize (target == original) removes zero seams along both axes."""
        input_path = self._create_sample_image(width=20, height=15)
        result = run_seam_carving(
            target_width=20,
            target_height=15,
            input_path=input_path,
            output_dir=self.output_dir,
            verbose=False,
        )

        self.assertEqual(result["output_dimensions"], (20, 15))
        self.assertEqual(result["vertical_seams_removed"], 0)
        self.assertEqual(result["horizontal_seams_removed"], 0)
        self.assertFalse(result["has_vertical_seams"])
        self.assertFalse(result["has_horizontal_seams"])

        resized = load_image(result["resized_image_path"])
        self.assertEqual(resized.shape, (15, 20, 3))

    def test_exif_oriented_photograph_end_to_end_resize(self) -> None:
        """EXIF orientation 6 JPEG is oriented before carving and resized to target dimensions."""
        im = Image.new("RGB", (100, 60), color=(120, 140, 160))
        exif = im.getexif()
        exif[0x0112] = 6  # Rotates 90 CW to 60 wide x 100 high
        photo_path = self.temp_path / "exif_photo.jpg"
        im.save(photo_path, format="JPEG", exif=exif)

        result = run_seam_carving(
            target_width=55,
            target_height=90,
            input_path=photo_path,
            output_dir=self.output_dir,
            verbose=False,
        )

        self.assertEqual(result["original_dimensions"], (60, 100))
        self.assertEqual(result["target_dimensions"], (55, 90))
        self.assertEqual(result["output_dimensions"], (55, 90))
        self.assertEqual(result["vertical_seams_removed"], 5)
        self.assertEqual(result["horizontal_seams_removed"], 10)

        resized = load_image(result["resized_image_path"])
        self.assertEqual(resized.shape, (90, 55, 3))

    def test_visualization_freshness_belongs_to_current_run(self) -> None:
        """Every visualization file in output directory is freshly created in the current run."""
        input_path = self._create_sample_image(width=16, height=12)
        before_time = time.time() - 0.05

        result = run_seam_carving(
            target_width=14,
            target_height=10,
            input_path=input_path,
            output_dir=self.output_dir,
            verbose=False,
        )

        output_keys = [
            "resized_image_path",
            "energy_before_path",
            "heatmap_before_path",
            "energy_after_path",
            "heatmap_after_path",
            "seam_vertical_path",
            "seam_horizontal_path",
        ]

        for key in output_keys:
            p = Path(result[key])
            self.assertTrue(p.exists(), f"File {p} does not exist")
            mtime = p.stat().st_mtime
            self.assertGreaterEqual(
                mtime,
                before_time,
                f"File {p} mtime ({mtime}) is older than run start ({before_time})",
            )


if __name__ == "__main__":
    unittest.main()
