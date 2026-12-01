"""Image I/O module for Seam Carving Algorithm.

Handles loading, validating, converting, and saving images using Pillow and NumPy.
Ensures images are represented as consistent RGB NumPy arrays of shape (height, width, 3).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Union

import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError

# Supported formats for this project
SUPPORTED_FORMATS = {"PNG", "JPEG"}
SUPPORTED_EXTENSIONS = {".png", ".jpg", ".jpeg"}

# Maximum supported dimensions to prevent memory exhaustion and crashes
MAX_IMAGE_PIXELS = 50_000_000      # 50 Megapixels
MAX_IMAGE_DIMENSION = 10_000       # 10,000 pixels on either axis


class ImageIOError(Exception):
    """Base exception for Image I/O operations."""
    pass


class ImageNotFoundError(ImageIOError, FileNotFoundError):
    """Raised when the specified image file does not exist."""
    pass


class InvalidImageFormatError(ImageIOError, ValueError):
    """Raised when the image format is unsupported or unrecognized."""
    pass


class CorruptedImageError(ImageIOError, ValueError):
    """Raised when the image file is corrupted or cannot be decoded."""
    pass


class ImageDimensionError(ImageIOError, ValueError):
    """Raised when an image exceeds maximum safe dimension or pixel limits."""
    pass


def load_image(file_path: Union[str, Path]) -> np.ndarray:
    """Load an image from disk and return it as an RGB NumPy array.

    Args:
        file_path: Path to the image file (str or Path).

    Returns:
        np.ndarray: An RGB image array of shape (height, width, 3) and dtype uint8.

    Raises:
        ImageNotFoundError: If the file does not exist or is a directory.
        InvalidImageFormatError: If the image format or extension is unsupported.
        CorruptedImageError: If the image is truncated or cannot be decoded.
    """
    path = Path(file_path)

    if not path.exists():
        raise ImageNotFoundError(f"Image file does not exist: {path}")

    if not path.is_file():
        raise ImageNotFoundError(f"Path is not a valid file: {path}")

    # Check extension
    ext = path.suffix.lower()
    if ext not in SUPPORTED_EXTENSIONS:
        raise InvalidImageFormatError(
            f"Unsupported file extension '{ext}'. Supported extensions: {', '.join(sorted(SUPPORTED_EXTENSIONS))}"
        )

    try:
        with Image.open(path) as img:
            # Check format reported by Pillow
            if img.format is None or img.format.upper() not in SUPPORTED_FORMATS:
                raise InvalidImageFormatError(
                    f"Unsupported image format '{img.format}'. Supported formats: {', '.join(sorted(SUPPORTED_FORMATS))}"
                )

            # Apply EXIF orientation before dimension validation and processing
            try:
                exif = img.getexif()
                if exif and 0x0112 in exif and exif[0x0112] != 1:
                    transposed = ImageOps.exif_transpose(img)
                    if transposed is not None:
                        img = transposed
            except Exception:
                pass

            # Validate dimensions and pixel count against memory safety limits
            w, h = img.size
            total_px = w * h
            if w > MAX_IMAGE_DIMENSION or h > MAX_IMAGE_DIMENSION or total_px > MAX_IMAGE_PIXELS:
                raise ImageDimensionError(
                    f"Image dimensions ({w}x{h} = {total_px:,} pixels) exceed maximum supported "
                    f"limits (max dimension: {MAX_IMAGE_DIMENSION:,}px, max pixels: {MAX_IMAGE_PIXELS:,}). "
                    "Processing images of this size requires excessive memory."
                )

            # Ensure image data can be fully decoded (detects truncated / corrupted files)
            img.load()

            # Convert consistently to RGB
            # If RGBA, paste onto white background to avoid dark artifacts for transparent areas
            if img.mode == "RGBA":
                background = Image.new("RGB", img.size, (255, 255, 255))
                # Use alpha channel as mask
                background.paste(img, mask=img.split()[3])
                arr = np.array(background, dtype=np.uint8)
            elif img.mode != "RGB":
                rgb_img = img.convert("RGB")
                arr = np.array(rgb_img, dtype=np.uint8)
            else:
                # np.array(..., dtype=np.uint8) allocates an independent contiguous array directly
                arr = np.array(img, dtype=np.uint8)

    except (UnidentifiedImageError, SyntaxError) as e:
        raise InvalidImageFormatError(f"Cannot identify image file '{path}': {e}") from e
    except OSError as e:
        raise CorruptedImageError(f"Corrupted or truncated image file '{path}': {e}") from e

    # Validate shape
    if arr.ndim != 3 or arr.shape[2] != 3:
        raise CorruptedImageError(
            f"Expected image array with shape (height, width, 3), got {arr.shape}"
        )

    if arr.shape[0] == 0 or arr.shape[1] == 0:
        raise CorruptedImageError(
            f"Image dimensions must be non-zero, got shape {arr.shape}"
        )

    return arr


def get_image_metadata(source: Union[str, Path, np.ndarray]) -> Dict[str, Any]:
    """Get basic metadata for an image file or NumPy array.

    Args:
        source: File path (str or Path) or NumPy array of shape (height, width, 3).

    Returns:
        dict: Metadata dictionary containing height, width, channels, and format/dtype info.
    """
    if isinstance(source, np.ndarray):
        if source.ndim == 3:
            h, w, c = source.shape
        elif source.ndim == 2:
            h, w = source.shape
            c = 1
        else:
            raise ValueError(f"Unsupported array dimensions: ndim={source.ndim}")

        return {
            "width": int(w),
            "height": int(h),
            "channels": int(c),
            "dtype": str(source.dtype),
            "aspect_ratio": f"{w}:{h}" if h > 0 else "N/A",
            "total_pixels": int(w * h),
        }

    path = Path(source)
    if not path.exists() or not path.is_file():
        raise ImageNotFoundError(f"Image file does not exist: {path}")

    ext = path.suffix.lower()
    if ext not in SUPPORTED_EXTENSIONS:
        raise InvalidImageFormatError(f"Unsupported file extension '{ext}'")

    try:
        with Image.open(path) as img:
            fmt = img.format
            mode = img.mode
            file_size = path.stat().st_size
            try:
                exif = img.getexif()
                if exif and 0x0112 in exif and exif[0x0112] != 1:
                    transposed = ImageOps.exif_transpose(img)
                    w, h = transposed.size if transposed is not None else img.size
                else:
                    w, h = img.size
            except Exception:
                w, h = img.size

            return {
                "width": int(w),
                "height": int(h),
                "channels": 3,
                "format": fmt,
                "original_mode": mode,
                "file_size_bytes": file_size,
                "aspect_ratio": f"{w}:{h}" if h > 0 else "N/A",
                "total_pixels": int(w * h),
            }
    except (UnidentifiedImageError, SyntaxError) as e:
        raise InvalidImageFormatError(f"Cannot identify image file '{path}': {e}") from e
    except OSError as e:
        raise CorruptedImageError(f"Corrupted or truncated image file '{path}': {e}") from e


def save_image(
    image_data: Union[np.ndarray, Image.Image],
    output_path: Union[str, Path],
    quality: int = 95,
) -> Path:
    """Save an RGB NumPy array or PIL Image to disk.

    Args:
        image_data: NumPy array of shape (H, W, 3) or (H, W), or a PIL Image.
        output_path: Target file path (str or Path).
        quality: Compression quality for JPEG (default 95).

    Returns:
        Path: The absolute path to the saved image file.

    Raises:
        InvalidImageFormatError: If the target extension is not supported.
        ValueError: If image_data dimensions or data types are invalid.
        OSError: If writing to disk fails.
    """
    path = Path(output_path).resolve()
    ext = path.suffix.lower()

    if ext not in SUPPORTED_EXTENSIONS:
        raise InvalidImageFormatError(
            f"Unsupported output extension '{ext}'. Supported extensions: {', '.join(sorted(SUPPORTED_EXTENSIONS))}"
        )

    # Convert ndarray to PIL Image if necessary
    if isinstance(image_data, np.ndarray):
        if image_data.ndim == 3 and image_data.shape[2] == 3:
            # Ensure uint8
            if image_data.dtype != np.uint8:
                clipped = np.clip(image_data, 0, 255).astype(np.uint8)
                img = Image.fromarray(clipped, mode="RGB")
            else:
                img = Image.fromarray(image_data, mode="RGB")
        elif image_data.ndim == 2:
            # Grayscale 2D array
            if image_data.dtype != np.uint8:
                clipped = np.clip(image_data, 0, 255).astype(np.uint8)
                img = Image.fromarray(clipped, mode="L")
            else:
                img = Image.fromarray(image_data, mode="L")
        else:
            raise ValueError(
                f"Unsupported array shape {image_data.shape}. Expected (H, W, 3) or (H, W)."
            )
    elif isinstance(image_data, Image.Image):
        transposed = ImageOps.exif_transpose(image_data)
        img = transposed if transposed is not None else image_data
    else:
        raise ValueError(f"Expected np.ndarray or PIL.Image, got {type(image_data)}")

    # Ensure parent directory exists
    path.parent.mkdir(parents=True, exist_ok=True)

    # Save based on format
    if ext in {".jpg", ".jpeg"}:
        if img.mode != "RGB":
            img = img.convert("RGB")
        img.save(path, format="JPEG", quality=quality)
    else:
        # compress_level=1 yields identical lossless PNG pixels at ~2.5x faster encoding speed
        img.save(path, format="PNG", compress_level=1)

    return path
