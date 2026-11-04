"""Unit tests for algorithm/image_io.py.

Verifies:
- Loading valid PNG and JPEG images.
- Shape is (height, width, 3) and dtype is uint8 RGB.
- Saving and reopening images preserves dimensions and pixel data.
- Error handling for missing files, invalid extensions, corrupted files, and non-file paths.
- Conversion of different modes (RGBA, L) to consistent RGB.
- Metadata extraction for files and NumPy arrays.
"""

from __future__ import annotations

import os
import shutil
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

from algorithm.image_io import (
    CorruptedImageError,
    ImageDimensionError,
    ImageNotFoundError,
    InvalidImageFormatError,
    MAX_IMAGE_DIMENSION,
    MAX_IMAGE_PIXELS,
    get_image_metadata,
    load_image,
    save_image,
)


class TestImageIO(unittest.TestCase):
    """Test suite for image loading, saving, and metadata extraction."""

    def setUp(self) -> None:
        """Create a temporary directory for test fixtures."""
        self.test_dir = tempfile.mkdtemp()
        self.test_path = Path(self.test_dir)

    def tearDown(self) -> None:
        """Clean up the temporary directory."""
        shutil.rmtree(self.test_dir, ignore_errors=True)

    def _create_synthetic_image(
        self,
        width: int,
        height: int,
        color: tuple[int, int, int] = (100, 150, 200),
        mode: str = "RGB",
        format: str = "PNG",
    ) -> Path:
        """Helper to create and save a synthetic image file."""
        ext = ".png" if format.upper() == "PNG" else ".jpg"
        file_path = self.test_path / f"synthetic_{width}x{height}_{mode}{ext}"
        if mode == "RGBA":
            img = Image.new("RGBA", (width, height), (*color, 255))
        elif mode == "L":
            img = Image.new("L", (width, height), color[0])
        else:
            img = Image.new("RGB", (width, height), color)
        img.save(file_path, format=format)
        return file_path

    # --- Loading Tests ---

    def test_load_valid_png(self) -> None:
        """A valid PNG image loads correctly with shape (height, width, 3) and RGB uint8."""
        width, height = 30, 20
        color = (50, 100, 150)
        img_path = self._create_synthetic_image(width, height, color=color, format="PNG")

        arr = load_image(img_path)

        self.assertIsInstance(arr, np.ndarray)
        self.assertEqual(arr.shape, (height, width, 3))
        self.assertEqual(arr.dtype, np.uint8)
        # Verify color matches
        np.testing.assert_array_equal(arr[0, 0], np.array(color, dtype=np.uint8))

    def test_load_valid_jpeg(self) -> None:
        """A valid JPEG image loads correctly with shape (height, width, 3) and RGB uint8."""
        width, height = 40, 25
        img_path = self._create_synthetic_image(width, height, format="JPEG")

        arr = load_image(img_path)

        self.assertIsInstance(arr, np.ndarray)
        self.assertEqual(arr.shape, (height, width, 3))
        self.assertEqual(arr.dtype, np.uint8)

    def test_load_rgba_converts_to_rgb(self) -> None:
        """An RGBA PNG is consistently converted to RGB with shape (height, width, 3)."""
        width, height = 15, 10
        img_path = self._create_synthetic_image(width, height, mode="RGBA", format="PNG")

        arr = load_image(img_path)

        self.assertEqual(arr.shape, (height, width, 3))
        self.assertEqual(arr.dtype, np.uint8)

    def test_load_grayscale_converts_to_rgb(self) -> None:
        """A grayscale PNG is consistently converted to 3-channel RGB."""
        width, height = 12, 8
        img_path = self._create_synthetic_image(width, height, mode="L", format="PNG")

        arr = load_image(img_path)

        self.assertEqual(arr.shape, (height, width, 3))
        self.assertEqual(arr.dtype, np.uint8)
        # All 3 channels should have equal values for grayscale
        self.assertEqual(arr[0, 0, 0], arr[0, 0, 1])
        self.assertEqual(arr[0, 0, 1], arr[0, 0, 2])

    # --- Error Handling Tests ---

    def test_missing_file_raises_error(self) -> None:
        """Attempting to load a non-existent file raises ImageNotFoundError."""
        missing = self.test_path / "does_not_exist.png"
        with self.assertRaises(ImageNotFoundError):
            load_image(missing)

    def test_directory_path_raises_error(self) -> None:
        """Attempting to load a directory raises ImageNotFoundError."""
        with self.assertRaises(ImageNotFoundError):
            load_image(self.test_path)

    def test_unsupported_format_extension_raises_error(self) -> None:
        """Loading a file with an unsupported extension raises InvalidImageFormatError."""
        fake_file = self.test_path / "test.txt"
        fake_file.write_text("not an image")
        with self.assertRaises(InvalidImageFormatError):
            load_image(fake_file)

    def test_corrupted_file_raises_error(self) -> None:
        """Loading a file with valid extension but invalid/corrupted bytes raises error."""
        corrupted = self.test_path / "broken.png"
        corrupted.write_bytes(b"\x89PNG\r\n\x1a\ncorrupted_garbage_bytes")
        with self.assertRaises((InvalidImageFormatError, CorruptedImageError)):
            load_image(corrupted)

    # --- Saving and Reopening Tests ---

    def test_save_and_reopen_png_preserves_pixels(self) -> None:
        """Saving an RGB NumPy array as PNG and reloading it preserves exact pixels."""
        height, width = 16, 24
        # Create a synthetic gradient image
        orig = np.zeros((height, width, 3), dtype=np.uint8)
        orig[:, :, 0] = np.linspace(0, 255, width, dtype=np.uint8)
        orig[:, :, 1] = 128
        orig[:, :, 2] = 200

        out_path = self.test_path / "saved_gradient.png"
        saved = save_image(orig, out_path)

        self.assertTrue(saved.exists())
        reloaded = load_image(saved)

        self.assertEqual(reloaded.shape, (height, width, 3))
        np.testing.assert_array_equal(reloaded, orig)

    def test_save_and_reopen_jpeg_preserves_dimensions(self) -> None:
        """Saving an image as JPEG and reloading it preserves dimensions and shape."""
        height, width = 18, 22
        orig = np.full((height, width, 3), 150, dtype=np.uint8)

        out_path = self.test_path / "saved.jpg"
        saved = save_image(orig, out_path)

        reloaded = load_image(saved)
        self.assertEqual(reloaded.shape, (height, width, 3))
        self.assertEqual(reloaded.dtype, np.uint8)

    def test_save_unsupported_extension_raises_error(self) -> None:
        """Saving with an unsupported extension raises InvalidImageFormatError."""
        img = np.zeros((10, 10, 3), dtype=np.uint8)
        out_path = self.test_path / "test.bmp"
        with self.assertRaises(InvalidImageFormatError):
            save_image(img, out_path)

    def test_save_invalid_array_shape_raises_error(self) -> None:
        """Saving an array with invalid dimensions raises ValueError."""
        invalid_arr = np.zeros((10, 10, 5), dtype=np.uint8)
        out_path = self.test_path / "test.png"
        with self.assertRaises(ValueError):
            save_image(invalid_arr, out_path)

    # --- Metadata Tests ---

    def test_get_image_metadata_from_file(self) -> None:
        """get_image_metadata returns correct dimensions and format from file."""
        img_path = self._create_synthetic_image(35, 25, format="PNG")
        meta = get_image_metadata(img_path)

        self.assertEqual(meta["width"], 35)
        self.assertEqual(meta["height"], 25)
        self.assertEqual(meta["channels"], 3)
        self.assertEqual(meta["format"], "PNG")
        self.assertEqual(meta["total_pixels"], 35 * 25)

    def test_get_image_metadata_from_array(self) -> None:
        """get_image_metadata returns correct dimensions from NumPy array."""
        arr = np.zeros((20, 30, 3), dtype=np.uint8)
        meta = get_image_metadata(arr)

        self.assertEqual(meta["width"], 30)
        self.assertEqual(meta["height"], 20)
        self.assertEqual(meta["channels"], 3)
        self.assertEqual(meta["dtype"], "uint8")

    # --- Safety Limits on Oversized Images ---

    def test_oversized_image_raises_dimension_error(self) -> None:
        """Loading an image exceeding maximum dimension limits raises ImageDimensionError."""
        from unittest.mock import patch
        img_path = self._create_synthetic_image(10, 10, format="PNG")

        # Mock Pillow image size to simulate an oversized image without allocating gigabytes of RAM
        with patch("PIL.Image.open") as mock_open:
            mock_img = Image.new("RGB", (1, 1))
            mock_img.format = "PNG"
            # Simulate a 12,000 x 5,000 image (exceeds MAX_IMAGE_DIMENSION = 10,000)
            mock_img._size = (12000, 5000)
            mock_open.return_value.__enter__.return_value = mock_img

            with self.assertRaises(ImageDimensionError) as ctx:
                load_image(img_path)
            self.assertIn("exceed maximum supported limits", str(ctx.exception))


if __name__ == "__main__":
    unittest.main()
