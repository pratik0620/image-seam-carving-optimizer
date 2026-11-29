"""Energy calculation module for Seam Carving.

Calculates the numeric energy map of an RGB image using the dual-gradient
energy function (L2 Euclidean norm of central color differences).

Mathematical Formulation:
-------------------------
For an RGB image I with height H and width W, the energy at pixel (y, x) is:
    e(y, x) = sqrt(Delta_x^2(y, x) + Delta_y^2(y, x))

where Delta_x^2 and Delta_y^2 are the sum of squared differences across all
three RGB color channels:
    Delta_x^2(y, x) = sum_{c in {R,G,B}} (I_c(y, x+1) - I_c(y, x-1))^2
    Delta_y^2(y, x) = sum_{c in {R,G,B}} (I_c(y+1, x) - I_c(y-1, x))^2

Boundary Handling:
------------------
Boundary conditions are handled with a consistent gradient convention matching interior
central differences (which span 2 pixels). At boundaries, differences are linearly
extrapolated (equivalent to doubling one-sided forward/backward differences):
- At x = 0 (left edge): Delta_x = 2 * (I(y, 1) - I(y, 0))
- At x = W - 1 (right edge): Delta_x = 2 * (I(y, W - 1) - I(y, W - 2))
- At y = 0 (top edge): Delta_y = 2 * (I(1, x) - I(0, x))
- At y = H - 1 (bottom edge): Delta_y = 2 * (I(H - 1, x) - I(H - 2, x))

This ensures linear gradients produce consistent energy across interior and boundary
pixels, preventing artificial energy drop-offs at image boundaries.

Rationale & Trade-offs:
-----------------------
- Dual-gradient (central difference): Established gold standard for seam carving
  (Avidan & Shamir 2007, Princeton COS 226).
- Color sensitivity: Evaluates all three color channels independently, preserving
  edges between colors of equal luminance (which grayscale conversion loses).
- Isotropic L2 norm: Direction-invariant, giving smooth gradient magnitudes.
- Efficiency: Implemented with vectorized NumPy array operations in O(H * W)
  time and space, avoiding nested Python loops and external dependencies.
"""

from __future__ import annotations

import numpy as np


def compute_energy(image: np.ndarray) -> np.ndarray:
    """Calculate the 2D numeric energy map of an RGB image.

    Args:
        image: NumPy array of shape (height, width, 3) representing an RGB image.
               Supported dtypes: uint8, int32, int64, float32, float64.

    Returns:
        np.ndarray: 2D array of shape (height, width) with dtype float64,
                    where each value is the non-negative numeric gradient energy.

    Raises:
        TypeError: If image is not a NumPy ndarray.
        ValueError: If image dimensions are invalid, channels != 3, or contains NaN/inf.
    """
    if not isinstance(image, np.ndarray):
        raise TypeError(f"Expected image to be a numpy.ndarray, got {type(image).__name__}")

    if image.ndim != 3:
        raise ValueError(
            f"Expected 3-dimensional array with shape (height, width, 3), got ndim={image.ndim}"
        )

    if image.shape[2] != 3:
        raise ValueError(
            f"Expected exactly 3 channels (RGB) along axis 2, got {image.shape[2]} channels"
        )

    height, width, _ = image.shape
    if height == 0 or width == 0:
        raise ValueError(f"Image dimensions must be non-zero, got shape {image.shape}")

    if not np.issubdtype(image.dtype, np.number):
        raise ValueError(f"Image array must contain numeric data, got dtype {image.dtype}")

    if not np.all(np.isfinite(image)):
        raise ValueError("Image array contains NaN or infinite values")

    # Edge cases: 1x1, 1xW, or Hx1
    if height == 1 and width == 1:
        return np.zeros((1, 1), dtype=np.float64)

    # Border padding: pads 1 pixel on top, bottom, left, right.
    # Uses linear extrapolation to ensure boundaries have the same gradient response
    # as interior central differences for constant linear gradients.
    padded = np.empty((height + 2, width + 2, 3), dtype=np.float64)
    padded[1:-1, 1:-1, :] = image

    if height > 1:
        padded[0, 1:-1, :] = 2.0 * image[0, :, :] - image[1, :, :]
        padded[-1, 1:-1, :] = 2.0 * image[-1, :, :] - image[-2, :, :]
    else:
        padded[0, 1:-1, :] = image[0, :, :]
        padded[-1, 1:-1, :] = image[-1, :, :]

    if width > 1:
        padded[1:-1, 0, :] = 2.0 * image[:, 0, :] - image[:, 1, :]
        padded[1:-1, -1, :] = 2.0 * image[:, -1, :] - image[:, -2, :]
    else:
        padded[1:-1, 0, :] = image[:, 0, :]
        padded[1:-1, -1, :] = image[:, -1, :]

    # Central differences along x (horizontal) and y (vertical)
    # dx is diff between right neighbor and left neighbor
    # dy is diff between bottom neighbor and top neighbor
    dx = padded[1:-1, 2:, :] - padded[1:-1, :-2, :]
    # Sum of squared channel differences via einsum avoids allocating
    # anonymous 3D float64 intermediate arrays for dx ** 2
    energy = np.einsum("ijk,ijk->ij", dx, dx)
    del dx

    dy = padded[2:, 1:-1, :] - padded[:-2, 1:-1, :]
    energy += np.einsum("ijk,ijk->ij", dy, dy)
    del dy, padded

    # In-place square root directly into the energy map buffer
    np.sqrt(energy, out=energy)

    return energy
