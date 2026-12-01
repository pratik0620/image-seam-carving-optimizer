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

    # Integer arrays cannot contain NaN or infinite values
    if not np.issubdtype(image.dtype, np.integer) and not np.all(np.isfinite(image)):
        raise ValueError("Image array contains NaN or infinite values")

    # Edge cases: 1x1, 1xW, or Hx1
    if height == 1 and width == 1:
        return np.zeros((1, 1), dtype=np.float64)

    # For uint8 images, pixel differences are within [-255, 255] ([-510, 510] at extrapolated
    # borders), so total squared differences never exceed 6 * 510^2 = 1,560,600 < 2^24.
    # Computing squared gradients in float32 avoids precision loss while doubling throughput
    # and eliminating the (H+2, W+2, 3) float64 padded copy and einsum overhead.
    work_dtype = np.float32 if image.dtype == np.uint8 else np.float64
    arr = image.astype(work_dtype, copy=False) if image.dtype != np.uint8 else image.astype(np.float32)
    energy_sq = np.zeros((height, width), dtype=work_dtype)

    if width > 1:
        if width > 2:
            dx_in = arr[:, 2:, :] - arr[:, :-2, :]
            np.square(dx_in, out=dx_in)
            np.add(dx_in[:, :, 0], dx_in[:, :, 1], out=energy_sq[:, 1:-1])
            energy_sq[:, 1:-1] += dx_in[:, :, 2]
            del dx_in

        # Extrapolated borders: Delta_x = 2 * (col_adj - col_edge) -> square = 4 * diff^2
        dx_l = arr[:, 1, :] - arr[:, 0, :]
        np.square(dx_l, out=dx_l)
        energy_sq[:, 0] = 4.0 * (dx_l[:, 0] + dx_l[:, 1] + dx_l[:, 2])

        dx_r = arr[:, -1, :] - arr[:, -2, :]
        np.square(dx_r, out=dx_r)
        energy_sq[:, -1] = 4.0 * (dx_r[:, 0] + dx_r[:, 1] + dx_r[:, 2])

    if height > 1:
        if height > 2:
            dy_in = arr[2:, :, :] - arr[:-2, :, :]
            np.square(dy_in, out=dy_in)
            energy_sq[1:-1, :] += dy_in[:, :, 0]
            energy_sq[1:-1, :] += dy_in[:, :, 1]
            energy_sq[1:-1, :] += dy_in[:, :, 2]
            del dy_in

        dy_t = arr[1, :, :] - arr[0, :, :]
        np.square(dy_t, out=dy_t)
        energy_sq[0, :] += 4.0 * (dy_t[:, 0] + dy_t[:, 1] + dy_t[:, 2])

        dy_b = arr[-1, :, :] - arr[-2, :, :]
        np.square(dy_b, out=dy_b)
        energy_sq[-1, :] += 4.0 * (dy_b[:, 0] + dy_b[:, 1] + dy_b[:, 2])

    return np.sqrt(energy_sq, dtype=np.float64)
