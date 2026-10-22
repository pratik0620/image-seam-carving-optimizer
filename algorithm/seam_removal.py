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

    if not np.issubdtype(seam.dtype, np.integer):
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
