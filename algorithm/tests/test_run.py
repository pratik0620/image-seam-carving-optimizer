"""Automated unit tests for algorithm/run.py (Seam Carving Pipeline Runner).

Verifies:
1. Generation of all seven required output files:
   - outputs/energy_before.png (raw energy map of original image, grayscale)
   - outputs/heatmap_before.png (colorized heatmap of original image)
   - outputs/energy_after.png (raw energy map of final resized image, grayscale)
   - outputs/heatmap_after.png (colorized heatmap of final resized image)
   - outputs/seam_vertical.png (original image with lowest-energy vertical seam highlighted)
   - outputs/seam_horizontal.png (original image with lowest-energy horizontal seam highlighted)
   - outputs/resized.png (final resized RGB image)
2. Dimensions of before-images and seam overlays match original dimensions (H_orig, W_orig).
3. Dimensions of after-images match target dimensions (H_target, W_target).
4. Correct seam overlay coordinates and non-mutation of input images.
5. Before and after energy maps are computed from the correct image states.
6. Width-only, height-only, and both-dimension shrinking.
7. Unchanged dimensions (identity case, no seam carving performed).
8. Dimension validation: zero, negative, non-integer, and booleans rejected.
9. Enlargement rejection: target > original raises ValueError.
10. Missing input image raises ImageNotFoundError.
11. Auto-creation of output directory when it does not exist.
12. Overwriting existing output files in outputs/ on subsequent runs.
13. Extension discovery: resolve_input_path finds .jpg/.jpeg/.png without explicit extension.
14. CLI execution via main() with positional and named flag arguments.
15. CLI failure exit codes (code 1 for processing errors, code 2 for missing args).
"""

from __future__ import annotations

import io
import shutil
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from algorithm.energy import compute_energy
from algorithm.heatmap import create_heatmap, draw_seam_overlay
from algorithm.image_io import (
    ImageNotFoundError,
    load_image,
    save_image,
)
from algorithm.run import (
    DEFAULT_ENERGY_AFTER_FILENAME,
    DEFAULT_ENERGY_BEFORE_FILENAME,
    DEFAULT_HEATMAP_AFTER_FILENAME,
    DEFAULT_HEATMAP_BEFORE_FILENAME,
    DEFAULT_RESIZED_FILENAME,
    DEFAULT_SEAM_HORIZONTAL_FILENAME,
    DEFAULT_SEAM_VERTICAL_FILENAME,
    main,
    resolve_input_path,
    run_seam_carving,
    validate_dimensions,
)


class TestPipelineRunner(unittest.TestCase):
    """Test suite for the seam carving pipeline runner."""

    def setUp(self) -> None:
        """Create a temporary directory and sample test images."""
        self.temp_dir = tempfile.mkdtemp()
        self.temp_path = Path(self.temp_dir)

        # Standard test image: 12 rows (height), 16 columns (width), 3 channels (RGB)
        self.orig_height = 12
        self.orig_width = 16
        np.random.seed(42)
        self.test_img_data = np.random.randint(
            0, 256, (self.orig_height, self.orig_width, 3), dtype=np.uint8
        )

        self.input_file = self.temp_path / "input.png"
        save_image(self.test_img_data, self.input_file)

        self.output_dir = self.temp_path / "outputs"

    def tearDown(self) -> None:
        """Clean up temporary directory."""
        shutil.rmtree(self.temp_dir, ignore_errors=True)

    # --- 1. Seven Files Created & Dimensions Verification ---

    def test_all_seven_files_created_and_dimensions_correct(self) -> None:
        """Verify that exactly seven files are created with correct before/after dimensions."""
        target_w = 14
        target_h = 10

        result = run_seam_carving(
            target_width=target_w,
            target_height=target_h,
            input_path=self.input_file,
            output_dir=self.output_dir,
            verbose=False,
        )

        # 1. Check all 7 files exist on disk
        expected_files = [
            self.output_dir / DEFAULT_ENERGY_BEFORE_FILENAME,
            self.output_dir / DEFAULT_HEATMAP_BEFORE_FILENAME,
            self.output_dir / DEFAULT_SEAM_VERTICAL_FILENAME,
            self.output_dir / DEFAULT_SEAM_HORIZONTAL_FILENAME,
            self.output_dir / DEFAULT_ENERGY_AFTER_FILENAME,
            self.output_dir / DEFAULT_HEATMAP_AFTER_FILENAME,
            self.output_dir / DEFAULT_RESIZED_FILENAME,
        ]
        for f in expected_files:
            self.assertTrue(f.exists(), f"Expected output file not found: {f}")

        # 2. Before-images and seam overlays must match original dimensions (12, 16)
        energy_before = load_image(result["energy_before_path"])
        heatmap_before = load_image(result["heatmap_before_path"])
        seam_vert = load_image(result["seam_vertical_path"])
        seam_horiz = load_image(result["seam_horizontal_path"])

        self.assertEqual(energy_before.shape, (self.orig_height, self.orig_width, 3))
        self.assertEqual(heatmap_before.shape, (self.orig_height, self.orig_width, 3))
        self.assertEqual(seam_vert.shape, (self.orig_height, self.orig_width, 3))
        self.assertEqual(seam_horiz.shape, (self.orig_height, self.orig_width, 3))

        # 3. After-images must match target dimensions (10, 14)
        energy_after = load_image(result["energy_after_path"])
        heatmap_after = load_image(result["heatmap_after_path"])
        resized_img = load_image(result["resized_image_path"])
        self.assertEqual(energy_after.shape, (target_h, target_w, 3))
        self.assertEqual(heatmap_after.shape, (target_h, target_w, 3))
        self.assertEqual(resized_img.shape, (target_h, target_w, 3))

        # 4. Summary dict dimensions check
        self.assertEqual(result["original_dimensions"], (self.orig_width, self.orig_height))
        self.assertEqual(result["target_dimensions"], (target_w, target_h))
        self.assertEqual(result["output_dimensions"], (target_w, target_h))

    # --- 2. Seam Overlay Coordinates and Immutability ---

    def test_seam_overlay_vertical_coordinates(self) -> None:
        """Verify vertical seam overlay highlights exact (y, seam[y]) pixels."""
        img = np.zeros((6, 8, 3), dtype=np.uint8)
        seam = np.array([2, 3, 3, 4, 3, 2], dtype=np.int64)
        red = (255, 0, 0)

        overlay = draw_seam_overlay(img, seam, direction="vertical", color=red)

        self.assertEqual(overlay.shape, (6, 8, 3))
        # Highlighted pixels
        for y, x in enumerate(seam):
            np.testing.assert_array_equal(overlay[y, x, :], red)

        # Non-seam pixels must remain 0
        mask = np.ones((6, 8), dtype=bool)
        mask[np.arange(6), seam] = False
        self.assertTrue(np.all(overlay[mask] == 0))

    def test_seam_overlay_horizontal_coordinates(self) -> None:
        """Verify horizontal seam overlay highlights exact (seam[x], x) pixels."""
        img = np.zeros((6, 8, 3), dtype=np.uint8)
        seam = np.array([1, 2, 2, 3, 4, 3, 2, 2], dtype=np.int64)
        red = (255, 0, 0)

        overlay = draw_seam_overlay(img, seam, direction="horizontal", color=red)

        self.assertEqual(overlay.shape, (6, 8, 3))
        # Highlighted pixels
        for x, y in enumerate(seam):
            np.testing.assert_array_equal(overlay[y, x, :], red)

        # Non-seam pixels must remain 0
        mask = np.ones((6, 8), dtype=bool)
        mask[seam, np.arange(8)] = False
        self.assertTrue(np.all(overlay[mask] == 0))

    def test_seam_overlay_does_not_mutate_original(self) -> None:
        """Verify draw_seam_overlay does not mutate the original image array."""
        orig_copy = self.test_img_data.copy()
        seam = np.ones(self.orig_height, dtype=np.int64) * 3

        _ = draw_seam_overlay(self.test_img_data, seam, direction="vertical")
        np.testing.assert_array_equal(self.test_img_data, orig_copy)

    def test_seam_overlay_validation(self) -> None:
        """Verify draw_seam_overlay rejects invalid inputs."""
        img = np.zeros((6, 8, 3), dtype=np.uint8)
        wrong_len_seam = np.array([1, 2], dtype=np.int64)

        with self.assertRaises(ValueError):
            draw_seam_overlay(img, wrong_len_seam, direction="vertical")

        with self.assertRaises(ValueError):
            draw_seam_overlay(img, wrong_len_seam, direction="horizontal")

        with self.assertRaises(ValueError):
            draw_seam_overlay(img, np.array([1, 2, 3, 4, 5, 6]), direction="diagonal")

        out_of_bounds = np.array([10, 2, 2, 2, 2, 2], dtype=np.int64)
        with self.assertRaises(ValueError):
            draw_seam_overlay(img, out_of_bounds, direction="vertical")

    # --- 3. Width-Only Shrinking ---

    def test_width_only_shrinking(self) -> None:
        """Shrink width only (16 -> 12, height remains 12)."""
        target_w = 12
        target_h = self.orig_height

        result = run_seam_carving(
            target_width=target_w,
            target_height=target_h,
            input_path=self.input_file,
            output_dir=self.output_dir,
            verbose=False,
        )

        # Before images
        self.assertEqual(
            load_image(result["energy_before_path"]).shape,
            (self.orig_height, self.orig_width, 3),
        )
        self.assertEqual(
            load_image(result["heatmap_before_path"]).shape,
            (self.orig_height, self.orig_width, 3),
        )
        self.assertEqual(
            load_image(result["seam_vertical_path"]).shape,
            (self.orig_height, self.orig_width, 3),
        )

        # After images
        self.assertEqual(
            load_image(result["energy_after_path"]).shape,
            (target_h, target_w, 3),
        )
        self.assertEqual(
            load_image(result["heatmap_after_path"]).shape,
            (target_h, target_w, 3),
        )
        self.assertEqual(
            load_image(result["resized_image_path"]).shape,
            (target_h, target_w, 3),
        )

    # --- 4. Height-Only Shrinking ---

    def test_height_only_shrinking(self) -> None:
        """Shrink height only (12 -> 9, width remains 16)."""
        target_w = self.orig_width
        target_h = 9

        result = run_seam_carving(
            target_width=target_w,
            target_height=target_h,
            input_path=self.input_file,
            output_dir=self.output_dir,
            verbose=False,
        )

        # Before images
        self.assertEqual(
            load_image(result["energy_before_path"]).shape,
            (self.orig_height, self.orig_width, 3),
        )
        self.assertEqual(
            load_image(result["seam_horizontal_path"]).shape,
            (self.orig_height, self.orig_width, 3),
        )
        # After images
        self.assertEqual(
            load_image(result["energy_after_path"]).shape,
            (target_h, target_w, 3),
        )
        self.assertEqual(
            load_image(result["resized_image_path"]).shape,
            (target_h, target_w, 3),
        )

    # --- 5. Shrinking Both Dimensions ---

    def test_shrinking_both_dimensions(self) -> None:
        """Shrink both width and height (16x12 -> 14x10)."""
        target_w = 14
        target_h = 10

        result = run_seam_carving(
            target_width=target_w,
            target_height=target_h,
            input_path=self.input_file,
            output_dir=self.output_dir,
            verbose=False,
        )

        resized_img = load_image(result["resized_image_path"])
        self.assertEqual(resized_img.shape, (target_h, target_w, 3))
        self.assertGreater(result["elapsed_time_seconds"], 0)

    # --- 6. Unchanged Dimensions (Identity Case) ---

    def test_unchanged_dimensions(self) -> None:
        """Target dimensions match original; no seam carving should occur."""
        with patch("algorithm.run.resize_width") as mock_w, patch(
            "algorithm.run.resize_height"
        ) as mock_h:
            result = run_seam_carving(
                target_width=self.orig_width,
                target_height=self.orig_height,
                input_path=self.input_file,
                output_dir=self.output_dir,
                verbose=False,
            )

            # Neither resize function should be called
            mock_w.assert_not_called()
            mock_h.assert_not_called()

        resized_img = load_image(result["resized_image_path"])
        self.assertEqual(
            resized_img.shape, (self.orig_height, self.orig_width, 3)
        )
        np.testing.assert_array_equal(resized_img, self.test_img_data)

        # Before and after energy maps are identical because image is unchanged
        energy_before = load_image(result["energy_before_path"])
        energy_after = load_image(result["energy_after_path"])
        np.testing.assert_array_equal(energy_before, energy_after)

    # --- 7. Before/After Energy Computed from Correct States ---

    def test_before_and_after_energy_computed_from_correct_states(self) -> None:
        """Verify before-energy matches original image and after-energy matches resized image."""
        target_w = 14
        target_h = 10

        result = run_seam_carving(
            target_width=target_w,
            target_height=target_h,
            input_path=self.input_file,
            output_dir=self.output_dir,
            verbose=False,
        )

        # Compute expected before energy map and expected grayscale heatmap
        expected_orig_energy = compute_energy(self.test_img_data)
        expected_before_heatmap = create_heatmap(expected_orig_energy, colormap="grayscale")

        saved_before_energy = load_image(result["energy_before_path"])
        np.testing.assert_array_equal(saved_before_energy, expected_before_heatmap)

        # Compute expected after energy map from the saved resized image
        saved_resized = load_image(result["resized_image_path"])
        expected_final_energy = compute_energy(saved_resized)
        expected_after_heatmap = create_heatmap(expected_final_energy, colormap="grayscale")

        saved_after_energy = load_image(result["energy_after_path"])
        np.testing.assert_array_equal(saved_after_energy, expected_after_heatmap)

    # --- 8. Dimension Validation ---

    def test_dimension_validation_non_integer(self) -> None:
        """Non-integer types (floats, strings, booleans) raise TypeError."""
        with self.assertRaises(TypeError):
            validate_dimensions(10, 10, target_width="10", target_height=10)

        with self.assertRaises(TypeError):
            validate_dimensions(10, 10, target_width=10.5, target_height=10)

        with self.assertRaises(TypeError):
            validate_dimensions(10, 10, target_width=True, target_height=10)

        with self.assertRaises(TypeError):
            validate_dimensions(10, 10, target_width=10, target_height=False)

    def test_dimension_validation_zero_or_negative(self) -> None:
        """Target dimensions <= 0 raise ValueError."""
        with self.assertRaises(ValueError):
            validate_dimensions(10, 10, target_width=0, target_height=10)

        with self.assertRaises(ValueError):
            validate_dimensions(10, 10, target_width=10, target_height=-5)

    def test_dimension_validation_oversized_image(self) -> None:
        """Original dimensions exceeding safe memory limits raise ValueError."""
        with self.assertRaises(ValueError) as ctx:
            validate_dimensions(12000, 5000, target_width=11000, target_height=4900)
        self.assertIn("exceed maximum supported limits", str(ctx.exception))

    def test_enlargement_rejected(self) -> None:
        """Target dimension > original dimension raises ValueError."""
        with self.assertRaises(ValueError) as ctx:
            validate_dimensions(10, 10, target_width=15, target_height=10)
        self.assertIn("Enlargement is not supported", str(ctx.exception))

        with self.assertRaises(ValueError) as ctx:
            validate_dimensions(10, 10, target_width=10, target_height=12)
        self.assertIn("Enlargement is not supported", str(ctx.exception))

    # --- 9. Missing Input Image ---

    def test_missing_input_raises_error(self) -> None:
        """Nonexistent input image raises ImageNotFoundError."""
        nonexistent = self.temp_path / "does_not_exist.png"
        with self.assertRaises(ImageNotFoundError):
            run_seam_carving(
                target_width=10,
                target_height=10,
                input_path=nonexistent,
                output_dir=self.output_dir,
                verbose=False,
            )

    # --- 10. Output Directory Creation & Overwriting ---

    def test_output_directory_auto_created(self) -> None:
        """Output directory is automatically created if it does not exist."""
        fresh_out_dir = self.temp_path / "nested" / "output_dir"
        self.assertFalse(fresh_out_dir.exists())

        run_seam_carving(
            target_width=self.orig_width,
            target_height=self.orig_height,
            input_path=self.input_file,
            output_dir=fresh_out_dir,
            verbose=False,
        )

        self.assertTrue(fresh_out_dir.exists())
        self.assertTrue((fresh_out_dir / DEFAULT_RESIZED_FILENAME).exists())
        self.assertTrue((fresh_out_dir / DEFAULT_ENERGY_BEFORE_FILENAME).exists())
        self.assertTrue((fresh_out_dir / DEFAULT_HEATMAP_BEFORE_FILENAME).exists())
        self.assertTrue((fresh_out_dir / DEFAULT_ENERGY_AFTER_FILENAME).exists())
        self.assertTrue((fresh_out_dir / DEFAULT_HEATMAP_AFTER_FILENAME).exists())
        self.assertTrue((fresh_out_dir / DEFAULT_SEAM_VERTICAL_FILENAME).exists())
        self.assertTrue((fresh_out_dir / DEFAULT_SEAM_HORIZONTAL_FILENAME).exists())

    def test_existing_output_files_overwritten(self) -> None:
        """All seven preexisting files in outputs/ are cleanly overwritten."""
        self.output_dir.mkdir(parents=True, exist_ok=True)
        files_to_corrupt = [
            self.output_dir / DEFAULT_ENERGY_BEFORE_FILENAME,
            self.output_dir / DEFAULT_HEATMAP_BEFORE_FILENAME,
            self.output_dir / DEFAULT_ENERGY_AFTER_FILENAME,
            self.output_dir / DEFAULT_HEATMAP_AFTER_FILENAME,
            self.output_dir / DEFAULT_SEAM_VERTICAL_FILENAME,
            self.output_dir / DEFAULT_SEAM_HORIZONTAL_FILENAME,
            self.output_dir / DEFAULT_RESIZED_FILENAME,
        ]
        for f in files_to_corrupt:
            f.write_bytes(b"corrupted old content")

        result = run_seam_carving(
            target_width=14,
            target_height=10,
            input_path=self.input_file,
            output_dir=self.output_dir,
            verbose=False,
        )

        # Confirm all 7 are now valid decoded images
        for f in files_to_corrupt:
            img = load_image(f)
            self.assertIsInstance(img, np.ndarray)

        resized = load_image(result["resized_image_path"])
        self.assertEqual(resized.shape, (10, 14, 3))

    # --- 11. Input Path Resolution & Extension Discovery ---

    def test_resolve_input_path_finds_extension(self) -> None:
        """resolve_input_path finds 'input.png' when given 'input' without extension."""
        no_ext_target = self.input_file.parent / "input"
        resolved = resolve_input_path(no_ext_target)
        self.assertEqual(resolved, self.input_file)

    def test_resolve_input_path_finds_jpeg(self) -> None:
        """resolve_input_path finds .jpg files."""
        jpg_file = self.temp_path / "photo.jpg"
        save_image(self.test_img_data, jpg_file)

        no_ext = self.temp_path / "photo"
        resolved = resolve_input_path(no_ext)
        self.assertEqual(resolved, jpg_file)

    # --- 12. Colormap Options ---

    def test_colormap_option_thermal_and_grayscale(self) -> None:
        """Colormap can be set to 'thermal' or 'grayscale' without errors."""
        result_thermal = run_seam_carving(
            target_width=14,
            target_height=10,
            input_path=self.input_file,
            output_dir=self.output_dir,
            colormap="thermal",
            verbose=False,
        )
        self.assertTrue(result_thermal["heatmap_before_path"].exists())
        self.assertTrue(result_thermal["heatmap_after_path"].exists())

        result_gray = run_seam_carving(
            target_width=14,
            target_height=10,
            input_path=self.input_file,
            output_dir=self.output_dir,
            colormap="grayscale",
            verbose=False,
        )
        self.assertTrue(result_gray["heatmap_before_path"].exists())

    # --- 13. CLI Execution via main() ---

    def test_main_cli_success_positional(self) -> None:
        """main() succeeds with positional target dimensions and creates all 7 files."""
        argv = [
            "14",
            "10",
            "--input",
            str(self.input_file),
            "--output-dir",
            str(self.output_dir),
        ]
        exit_code = main(argv)
        self.assertEqual(exit_code, 0)
        self.assertTrue((self.output_dir / DEFAULT_RESIZED_FILENAME).exists())
        self.assertTrue((self.output_dir / DEFAULT_ENERGY_BEFORE_FILENAME).exists())
        self.assertTrue((self.output_dir / DEFAULT_HEATMAP_BEFORE_FILENAME).exists())
        self.assertTrue((self.output_dir / DEFAULT_ENERGY_AFTER_FILENAME).exists())
        self.assertTrue((self.output_dir / DEFAULT_HEATMAP_AFTER_FILENAME).exists())
        self.assertTrue((self.output_dir / DEFAULT_SEAM_VERTICAL_FILENAME).exists())
        self.assertTrue((self.output_dir / DEFAULT_SEAM_HORIZONTAL_FILENAME).exists())

    def test_main_cli_success_named_flags(self) -> None:
        """main() succeeds with --width and --height flags."""
        argv = [
            "--width",
            "14",
            "--height",
            "10",
            "--input",
            str(self.input_file),
            "--output-dir",
            str(self.output_dir),
        ]
        exit_code = main(argv)
        self.assertEqual(exit_code, 0)

    def test_main_cli_missing_dimensions(self) -> None:
        """main() returns exit code 2 when dimensions are omitted."""
        stderr_capture = io.StringIO()
        with patch("sys.stderr", stderr_capture):
            exit_code = main([])
        self.assertEqual(exit_code, 2)
        self.assertIn("Both target width and target height", stderr_capture.getvalue())

    def test_main_cli_enlargement_failure(self) -> None:
        """main() returns exit code 1 when target exceeds original dimensions."""
        stderr_capture = io.StringIO()
        argv = [
            "100",  # Width larger than 16
            "10",
            "--input",
            str(self.input_file),
            "--output-dir",
            str(self.output_dir),
        ]
        with patch("sys.stderr", stderr_capture):
            exit_code = main(argv)
        self.assertEqual(exit_code, 1)
        self.assertIn("Enlargement is not supported", stderr_capture.getvalue())

    def test_main_cli_missing_input_file(self) -> None:
        """main() returns exit code 1 when input file is not found."""
        stderr_capture = io.StringIO()
        argv = [
            "10",
            "10",
            "--input",
            str(self.temp_path / "nonexistent.png"),
            "--output-dir",
            str(self.output_dir),
        ]
        with patch("sys.stderr", stderr_capture):
            exit_code = main(argv)
        self.assertEqual(exit_code, 1)
        self.assertIn("not found", stderr_capture.getvalue().lower())

    # --- BUG-05 Regression: Seam Direction and Executed Seam Reporting ---

    def test_seam_direction_information_width_only(self) -> None:
        """Width-only resize accurately reports vertical seams removed and 0 horizontal seams."""
        target_w = self.orig_width - 3
        target_h = self.orig_height
        result = run_seam_carving(
            target_width=target_w,
            target_height=target_h,
            input_path=self.input_file,
            output_dir=self.output_dir,
            verbose=False,
        )
        self.assertEqual(result["vertical_seams_removed"], 3)
        self.assertEqual(result["horizontal_seams_removed"], 0)
        self.assertTrue(result["has_vertical_seams"])
        self.assertFalse(result["has_horizontal_seams"])

    def test_seam_direction_information_height_only(self) -> None:
        """Height-only resize accurately reports horizontal seams removed and 0 vertical seams."""
        target_w = self.orig_width
        target_h = self.orig_height - 2
        result = run_seam_carving(
            target_width=target_w,
            target_height=target_h,
            input_path=self.input_file,
            output_dir=self.output_dir,
            verbose=False,
        )
        self.assertEqual(result["vertical_seams_removed"], 0)
        self.assertEqual(result["horizontal_seams_removed"], 2)
        self.assertFalse(result["has_vertical_seams"])
        self.assertTrue(result["has_horizontal_seams"])

    def test_seam_direction_information_both_dimensions(self) -> None:
        """Resizing both dimensions accurately reports seams removed for both directions."""
        target_w = self.orig_width - 2
        target_h = self.orig_height - 3
        result = run_seam_carving(
            target_width=target_w,
            target_height=target_h,
            input_path=self.input_file,
            output_dir=self.output_dir,
            verbose=False,
        )
        self.assertEqual(result["vertical_seams_removed"], 2)
        self.assertEqual(result["horizontal_seams_removed"], 3)
        self.assertTrue(result["has_vertical_seams"])
        self.assertTrue(result["has_horizontal_seams"])

    def test_seam_direction_information_identity_no_reduction(self) -> None:
        """No dimension reduction reports 0 seams removed and False for both directions."""
        result = run_seam_carving(
            target_width=self.orig_width,
            target_height=self.orig_height,
            input_path=self.input_file,
            output_dir=self.output_dir,
            verbose=False,
        )
        self.assertEqual(result["vertical_seams_removed"], 0)
        self.assertEqual(result["horizontal_seams_removed"], 0)
        self.assertFalse(result["has_vertical_seams"])
        self.assertFalse(result["has_horizontal_seams"])


if __name__ == "__main__":
    unittest.main()
