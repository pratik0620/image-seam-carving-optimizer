"""Vertical seam carving pipeline module.

Provides content-aware image width reduction by iteratively computing energy maps,
identifying minimum-energy vertical seams via dynamic programming, and removing them.

Algorithm Overview:
-------------------
Given an RGB image array of shape (H, W, 3) and a target width W_target <= W:
1. If W_target == W, return an independent copy of the original image.
2. Otherwise, for each of the k = W - W_target iterations:
   a. Compute the dual-gradient energy map E of the current image via compute_energy().
   b. Identify the minimum-cost connected vertical seam via find_vertical_seam().
   c. Remove the seam via remove_vertical_seam(), shifting remaining pixels left.
3. Return the final content-aware resized image of shape (H, W_target, 3).

Why Recompute Energy in Each Iteration:
---------------------------------------
Removing a vertical seam discards one pixel per row, causing formerly non-adjacent
pixels to become immediate neighbors. This alters local gradients and changes pixel
energies across the neighborhood of the carved seam. Recomputing the energy map
ensures that subsequent seam decisions accurately reflect the updated image geometry.

Complexity:
-----------
- Time Complexity: O(H * k * W), where H is height, W is original width, and
  k = W - W_target is the number of removed seams. Specifically:
    Time = sum_{i=0}^{k-1} O(H * (W - i)) = O(H * k * W)
- Auxiliary Space Complexity: O(H * W)
  Each iteration allocates the current energy map, dynamic programming tables,
  boolean mask, and the resized image buffer of shape (H, W - i, 3).
"""

from __future__ import annotations

import numpy as np

from algorithm.energy import compute_energy
from algorithm.seam_finder import find_horizontal_seam, find_vertical_seam
from algorithm.seam_removal import remove_horizontal_seam, remove_vertical_seam


def resize_width(image: np.ndarray, target_width: int) -> np.ndarray:
    """Resize an RGB image to a target width using content-aware seam carving.

    Iteratively removes the lowest-energy vertical seam until the image width
    matches target_width. Does not modify the input image in-place.

    Args:
        image: RGB NumPy array of shape (height, width, 3) with dtype uint8.
        target_width: Integer desired width (1 <= target_width <= current_width).

    Returns:
        np.ndarray: A new RGB NumPy array of shape (height, target_width, 3)
                    with dtype uint8.

    Raises:
        TypeError: If image is not a numpy.ndarray, or if target_width is not an integer
                   (including explicit rejection of booleans).
        ValueError: If image dimensions or dtype are invalid, target_width <= 0,
                    or target_width > current_width (enlargement is unsupported).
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

    height, current_width, _ = image.shape
    if height == 0 or current_width == 0:
        raise ValueError(f"Image dimensions must be non-zero, got shape {image.shape}")

    if image.dtype != np.uint8:
        raise ValueError(f"Expected image array with dtype uint8, got {image.dtype}")

    # --- Target Width Validation ---
    # In Python, bool is a subclass of int (isinstance(True, int) is True).
    # Explicitly reject bool to prevent bugs from passing boolean flags.
    if isinstance(target_width, bool):
        raise TypeError(f"target_width must be an integer, got bool ({target_width})")

    if not isinstance(target_width, (int, np.integer)):
        raise TypeError(
            f"target_width must be an integer, got {type(target_width).__name__}"
        )

    target_width = int(target_width)

    if target_width <= 0:
        raise ValueError(f"target_width must be positive, got {target_width}")

    if target_width > current_width:
        raise ValueError(
            f"target_width ({target_width}) cannot be greater than original width ({current_width}). "
            "Enlargement is not supported."
        )

    # --- Identity Base Case ---
    if target_width == current_width:
        return image.copy()

    # --- Iterative Seam Carving Pipeline ---
    current_image = image.copy()
    num_seams_to_remove = current_width - target_width

    for _ in range(num_seams_to_remove):
        # 1. Compute dual-gradient energy map for current image state
        energy_map = compute_energy(current_image)

        # 2. Find minimum-energy connected vertical seam via DP
        seam = find_vertical_seam(energy_map)

        # 3. Carve seam and shrink width by 1 pixel
        current_image = remove_vertical_seam(current_image, seam)

    return current_image


def resize_height(image: np.ndarray, target_height: int) -> np.ndarray:
    """Resize an RGB image to a target height using content-aware seam carving.

    Iteratively removes the lowest-energy horizontal seam until the image height
    matches target_height. Does not modify the input image in-place.

    Args:
        image: RGB NumPy array of shape (height, width, 3) with dtype uint8.
        target_height: Integer desired height (1 <= target_height <= current_height).

    Returns:
        np.ndarray: A new RGB NumPy array of shape (target_height, width, 3)
                    with dtype uint8.

    Raises:
        TypeError: If image is not a numpy.ndarray, or if target_height is not an integer
                   (including explicit rejection of booleans and floats).
        ValueError: If image dimensions or dtype are invalid, target_height <= 0,
                    or target_height > current_height (enlargement is unsupported).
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

    current_height, width, _ = image.shape
    if current_height == 0 or width == 0:
        raise ValueError(f"Image dimensions must be non-zero, got shape {image.shape}")

    if image.dtype != np.uint8:
        raise ValueError(f"Expected image array with dtype uint8, got {image.dtype}")

    # --- Target Height Validation ---
    # In Python, bool is a subclass of int (isinstance(True, int) is True).
    # Explicitly reject bool to prevent bugs from passing boolean flags.
    if isinstance(target_height, bool):
        raise TypeError(f"target_height must be an integer, got bool ({target_height})")

    if not isinstance(target_height, (int, np.integer)):
        raise TypeError(
            f"target_height must be an integer, got {type(target_height).__name__}"
        )

    target_height = int(target_height)

    if target_height <= 0:
        raise ValueError(f"target_height must be positive, got {target_height}")

    if target_height > current_height:
        raise ValueError(
            f"target_height ({target_height}) cannot be greater than original height ({current_height}). "
            "Enlargement is not supported."
        )

    # --- Identity Base Case ---
    if target_height == current_height:
        return image.copy()

    # --- Iterative Horizontal Seam Carving Pipeline ---
    current_image = image.copy()
    num_seams_to_remove = current_height - target_height

    for _ in range(num_seams_to_remove):
        # 1. Compute dual-gradient energy map for current image state
        energy_map = compute_energy(current_image)

        # 2. Find minimum-energy connected horizontal seam via DP
        seam = find_horizontal_seam(energy_map)

        # 3. Carve horizontal seam and shrink height by 1 pixel
        current_image = remove_horizontal_seam(current_image, seam)

    return current_image

