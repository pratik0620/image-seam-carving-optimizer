"""Vertical seam removal module for Seam Carving.

Removes a single connected vertical seam from an RGB image array, shifting
remaining pixels to the left and reducing image width by exactly one pixel.

Operation:
----------
Given an RGB image array of shape (H, W, 3) and a vertical seam of shape (H,),
for each row y in 0 .. H - 1, the pixel at image[y, seam[y], :] is discarded.
- Pixels to the left (columns x < seam[y]) remain in their original positions.
- Pixels to the right (columns x > seam[y]) shift left by one column.
- The output image has shape (H, W - 1, 3) with identical dtype (uint8).
- The original input image is not modified.

Complexity:
-----------
- Time Complexity: O(H * W)
  Copies (W - 1) * 3 channel values per row.
- Auxiliary Space Complexity: O(H * W)
  Allocates a boolean mask of shape (H, W) and the output image array of shape (H, W - 1, 3).
"""

from __future__ import annotations

import numpy as np


def remove_vertical_seam(image: np.ndarray, seam: np.ndarray) -> np.ndarray:
    """Remove a single vertical seam from an RGB image.

    Args:
        image: RGB NumPy array of shape (height, width, 3) with dtype uint8.
        seam: 1D integer NumPy array of shape (height,) containing column
              indices to remove from each row.

    Returns:
        np.ndarray: A new RGB image array of shape (height, width - 1, 3)
                    and dtype uint8 with the seam removed.

    Raises:
        TypeError: If image or seam is not a numpy.ndarray.
        ValueError: If image dimensions, channel count, width, or dtype are invalid,
                    or if the seam length, dtype, bounds, or connectivity are invalid.
    """
    # --- Image Validation ---
    if not isinstance(image, np.ndarray):
        raise TypeError(f"Expected image to be a numpy.ndarray, got {type(image).__name__}")

    if image.ndim != 3:
        raise ValueError(
            f"Expected 3-dimensional image array with shape (height, width, 3), got ndim={image.ndim}"
        )

    if image.shape[2] != 3:
        raise ValueError(
            f"Expected exactly 3 channels (RGB) along axis 2, got {image.shape[2]} channels"
        )

    height, width, _ = image.shape
    if height == 0 or width == 0:
        raise ValueError(f"Image dimensions must be non-zero, got shape {image.shape}")

    if width < 2:
        raise ValueError(
            f"Image width must be at least 2 to remove a seam, got width={width}"
        )

    if image.dtype != np.uint8:
        raise ValueError(f"Expected image array with dtype uint8, got {image.dtype}")

    # --- Seam Validation ---
    if not isinstance(seam, np.ndarray):
        raise TypeError(f"Expected seam to be a numpy.ndarray, got {type(seam).__name__}")

    if seam.ndim != 1:
        raise ValueError(
            f"Expected 1-dimensional seam array of shape (height,), got ndim={seam.ndim}"
        )

    if len(seam) != height:
        raise ValueError(
            f"Seam length ({len(seam)}) does not match image height ({height})"
        )

    if seam.dtype == bool or not np.issubdtype(seam.dtype, np.integer):
        raise ValueError(
            f"Seam must contain integer column indices, got dtype {seam.dtype}"
        )

    if np.any(seam < 0) or np.any(seam >= width):
        raise ValueError(
            f"Seam column indices must be within [0, {width - 1}]"
        )

    if height > 1 and np.any(np.abs(np.diff(seam)) > 1):
        raise ValueError(
            "Seam is disconnected: adjacent row indices must differ by at most 1"
        )

    # --- Seam Removal via Boolean Masking ---
    # Construct an (H, W) boolean mask where True indicates pixels to keep
    # and False indicates pixels to remove.
    mask = np.ones((height, width), dtype=bool)
    mask[np.arange(height), seam] = False

    # Advanced boolean indexing selects remaining pixels in row-major order;
    # reshape produces a contiguous array of shape (height, width - 1, 3).
    removed = image[mask].reshape((height, width - 1, 3))

    return removed


def remove_horizontal_seam(image: np.ndarray, seam: np.ndarray) -> np.ndarray:
    """Remove a single horizontal seam from an RGB image.

    A horizontal seam contains one row coordinate for every column:
        seam[x] = row index to remove from column x (0 <= x < width).

    Pixels above the seam retain their positions, while pixels below the seam
    shift upward by one row, reducing the image height by exactly 1 pixel.

    Example:
    --------
    Given a (3, 4, 3) image and seam = np.array([1, 2, 1, 0]):
    - Column 0: removes row 1, keeping rows 0 and 2.
    - Column 1: removes row 2, keeping rows 0 and 1.
    - Column 2: removes row 1, keeping rows 0 and 2.
    - Column 3: removes row 0, keeping rows 1 and 2.
    Output image has shape (2, 4, 3).

    Args:
        image: RGB NumPy array of shape (height, width, 3) with dtype uint8.
        seam: 1D integer NumPy array of shape (width,) containing row
              indices to remove from each column.

    Returns:
        np.ndarray: A new RGB image array of shape (height - 1, width, 3)
                    and dtype uint8 with the seam removed.

    Raises:
        TypeError: If image or seam is not a numpy.ndarray.
        ValueError: If image dimensions, channel count, height, or dtype are invalid,
                    or if the seam length, dtype, bounds, or connectivity are invalid.
    """
    # --- Image Validation ---
    if not isinstance(image, np.ndarray):
        raise TypeError(f"Expected image to be a numpy.ndarray, got {type(image).__name__}")

    if image.ndim != 3:
        raise ValueError(
            f"Expected 3-dimensional image array with shape (height, width, 3), got ndim={image.ndim}"
        )

    if image.shape[2] != 3:
        raise ValueError(
            f"Expected exactly 3 channels (RGB) along axis 2, got {image.shape[2]} channels"
        )

    height, width, _ = image.shape
    if height == 0 or width == 0:
        raise ValueError(f"Image dimensions must be non-zero, got shape {image.shape}")

    if height < 2:
        raise ValueError(
            f"Image height must be at least 2 to remove a horizontal seam, got height={height}"
        )

    if image.dtype != np.uint8:
        raise ValueError(f"Expected image array with dtype uint8, got {image.dtype}")

    # --- Seam Validation ---
    if not isinstance(seam, np.ndarray):
        raise TypeError(f"Expected seam to be a numpy.ndarray, got {type(seam).__name__}")

    if seam.ndim != 1:
        raise ValueError(
            f"Expected 1-dimensional seam array of shape (width,), got ndim={seam.ndim}"
        )

    if len(seam) != width:
        raise ValueError(
            f"Seam length ({len(seam)}) does not match image width ({width})"
        )

    if seam.dtype == bool or not np.issubdtype(seam.dtype, np.integer):
        raise ValueError(
            f"Seam must contain integer row indices, got dtype {seam.dtype}"
        )

    if np.any(seam < 0) or np.any(seam >= height):
        raise ValueError(
            f"Seam row indices must be within [0, {height - 1}]"
        )

    if width > 1 and np.any(np.abs(np.diff(seam)) > 1):
        raise ValueError(
            "Seam is disconnected: adjacent column indices must differ by at most 1"
        )

    # --- Horizontal Seam Removal via Spatial Transpose ---
    # Transpose spatial axes: (H, W, 3) -> (W, H, 3).
    # In this transposed view, column x of the original image corresponds to row x,
    # and the horizontal seam (one row coordinate per column) corresponds exactly
    # to a vertical seam (one column coordinate per row).
    transposed = image.transpose(1, 0, 2)
    mask = np.ones((width, height), dtype=bool)
    mask[np.arange(width), seam] = False

    # Extract remaining pixels in row-major order of transposed (column-major of original)
    # and reshape to (W, H - 1, 3).
    removed_transposed = transposed[mask].reshape((width, height - 1, 3))

    # Transpose back: (W, H - 1, 3) -> (H - 1, W, 3) and ensure C-contiguous layout.
    return np.ascontiguousarray(removed_transposed.transpose(1, 0, 2))

