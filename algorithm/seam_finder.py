"""Dynamic programming vertical seam finder for Seam Carving.

Finds the connected vertical path of pixels from top to bottom that has the
minimum cumulative energy cost.

Dynamic Programming Formulation:
---------------------------------
Let E[y, x] be the energy of pixel (y, x), where 0 <= y < H and 0 <= x < W.

1. State Definition:
   M[y, x] represents the minimum cumulative energy of a valid connected
   vertical seam starting at row 0 and ending at pixel (y, x).

2. Base Case (Row 0):
   M[0, x] = E[0, x]   for all 0 <= x < W

3. Recurrence Relation (Rows y = 1 to H - 1):
   For each pixel (y, x), a valid vertical seam can only arrive from one of
   at most three adjacent predecessor pixels in row y - 1:
     - (y - 1, x - 1)  [left-up diagonal, if x > 0]
     - (y - 1, x)      [directly above]
     - (y - 1, x + 1)  [right-up diagonal, if x < W - 1]

   Therefore:
     M[y, x] = E[y, x] + min_{k in {-1, 0, 1}, 0 <= x+k < W} M[y - 1, x + k]

4. Predecessor Backtracking Table:
   P[y, x] stores the column index in row y - 1 that yielded the minimal
   cumulative cost for (y, x):
     P[y, x] = argmin_{k in {-1, 0, 1}, 0 <= x+k < W} M[y - 1, x + k]

5. Deterministic Tie-Breaking:
   If two or three candidate predecessors share the identical minimal cumulative
   cost, preference is given from left to right (smallest column index):
     left (x - 1) > center (x) > right (x + 1)
   Similarly, if multiple columns in the final row H - 1 have the identical minimal
   cost, the leftmost column is selected.

6. Seam Reconstruction (Backtracking):
   Starting from the column with minimal cost in the bottom row:
     seam[H - 1] = argmin_{0 <= x < W} M[H - 1, x]
   and stepping upward for y = H - 1 down to 1:
     seam[y - 1] = P[y, seam[y]]

Complexity:
-----------
- Time Complexity: O(H * W)
  Each of the H * W pixels is evaluated once using at most 3 predecessor checks.
  The row-wise transitions are vectorized via NumPy for optimal execution speed.
- Auxiliary Space Complexity: O(H * W)
  M (cumulative costs, float64) and P (predecessors, int64) each require H * W elements.
"""

from __future__ import annotations

import numpy as np


def find_vertical_seam(energy_map: np.ndarray) -> np.ndarray:
    """Find the minimum-energy connected vertical seam in a 2D energy map.

    A vertical seam is an array of column indices of length H such that:
      - 0 <= seam[y] < W for all 0 <= y < H
      - abs(seam[y] - seam[y - 1]) <= 1 for all 1 <= y < H
      - The cumulative energy sum_{y=0}^{H-1} energy_map[y, seam[y]] is minimized.

    Args:
        energy_map: 2D NumPy array of shape (height, width) with non-negative numeric energy.

    Returns:
        np.ndarray: 1D NumPy array of shape (height,) and dtype int64 containing
                    the column indices of the optimal vertical seam.

    Raises:
        TypeError: If energy_map is not a NumPy ndarray.
        ValueError: If energy_map is not 2-dimensional, has empty dimensions,
                    contains non-numeric data, contains NaN/inf, or has negative values.
    """
    if not isinstance(energy_map, np.ndarray):
        raise TypeError(
            f"Expected energy_map to be a numpy.ndarray, got {type(energy_map).__name__}"
        )

    if energy_map.ndim != 2:
        raise ValueError(
            f"Expected 2-dimensional energy map of shape (height, width), got ndim={energy_map.ndim}"
        )

    height, width = energy_map.shape
    if height == 0 or width == 0:
        raise ValueError(f"Energy map dimensions must be non-zero, got shape {energy_map.shape}")

    if not np.issubdtype(energy_map.dtype, np.number):
        raise ValueError(f"Energy map must contain numeric data, got dtype {energy_map.dtype}")

    if not np.all(np.isfinite(energy_map)):
        raise ValueError("Energy map contains NaN or infinite values")

    # Policy decision: Seam carving gradient energies are non-negative.
    # Reject negative values to preserve mathematically sound non-negative cost assumptions.
    if np.any(energy_map < 0.0):
        raise ValueError("Energy map contains negative values. Energy values must be non-negative.")

    # Fast-path edge cases
    if height == 1:
        # Single row: pick column with minimum energy (leftmost on tie)
        min_col = int(np.argmin(energy_map[0, :]))
        return np.array([min_col], dtype=np.int64)

    if width == 1:
        # Single column: only column 0 is available for all rows
        return np.zeros(height, dtype=np.int64)

    # Cast to float64 to prevent overflow during cumulative additions
    energy_float = energy_map.astype(np.float64, copy=False)

    # P[y, x] stores predecessor choice relative to column x:
    # 0 for left (x - 1), 1 for center (x), 2 for right (x + 1).
    predecessors = np.empty((height, width), dtype=np.int8)

    # Use rolling 1D row buffers with inf sentinels so the active DP row
    # stays in L1 CPU cache instead of allocating a full (height, width) float64 table.
    prev_padded = np.empty(width + 2, dtype=np.float64)
    prev_padded[0] = np.inf
    prev_padded[-1] = np.inf
    prev_padded[1:-1] = energy_float[0, :]

    min_lc = np.empty(width, dtype=np.float64)
    min_all = np.empty(width, dtype=np.float64)
    curr_row = np.empty(width, dtype=np.float64)

    left = prev_padded[:-2]
    center = prev_padded[1:-1]
    right = prev_padded[2:]

    # Dynamic Programming: forward pass updating rolling cumulative cost and P.
    # Deterministic tie-breaking preference: left (0) > center (1) > right (2).
    for y in range(1, height):
        np.minimum(left, center, out=min_lc)
        np.minimum(min_lc, right, out=min_all)

        ch = (center < left).view(np.int8)
        ch[right < min_lc] = 2
        predecessors[y] = ch

        np.add(energy_float[y, :], min_all, out=curr_row)
        prev_padded[1:-1] = curr_row

    # Backtracking: reconstruct seam from bottom to top
    seam = np.empty(height, dtype=np.int64)

    # Step 1: find minimal cost in the bottom row (leftmost index on tie)
    seam[height - 1] = int(np.argmin(prev_padded[1:-1]))

    # Step 2: trace optimal path upward using predecessor choices
    # Since choice is in {0, 1, 2}, the step offset is choice - 1 in {-1, 0, 1}
    for y in range(height - 1, 0, -1):
        seam[y - 1] = seam[y] + int(predecessors[y, seam[y]]) - 1

    return seam


def get_seam_energy(energy_map: np.ndarray, seam: np.ndarray) -> float:
    """Calculate the cumulative energy of a vertical seam.

    Args:
        energy_map: 2D NumPy array of shape (height, width).
        seam: 1D NumPy array of length height with column indices.

    Returns:
        float: Total sum of energy values along the seam path.

    Raises:
        ValueError: If seam length does not match height, or contains invalid indices.
    """
    if energy_map.ndim != 2:
        raise ValueError(f"Expected 2D energy map, got ndim={energy_map.ndim}")

    height, width = energy_map.shape
    if len(seam) != height:
        raise ValueError(f"Seam length ({len(seam)}) does not match image height ({height})")

    row_indices = np.arange(height)
    if np.any(seam < 0) or np.any(seam >= width):
        raise ValueError(f"Seam contains column indices out of bounds [0, {width - 1}]")

    return float(np.sum(energy_map[row_indices, seam]))


def find_horizontal_seam(energy_map: np.ndarray) -> np.ndarray:
    """Find the minimum-energy connected horizontal seam in a 2D energy map.

    A horizontal seam is an array of row indices of length W such that:
      - 0 <= seam[x] < H for all 0 <= x < W
      - abs(seam[x] - seam[x - 1]) <= 1 for all 1 <= x < W
      - The cumulative energy sum_{x=0}^{W-1} energy_map[seam[x], x] is minimized.

    Reuses find_vertical_seam by transposing the 2D energy map from shape (H, W) to (W, H).

    Args:
        energy_map: 2D NumPy array of shape (height, width) with non-negative numeric energy.

    Returns:
        np.ndarray: 1D NumPy array of shape (width,) and dtype int64 containing
                    the row indices of the optimal horizontal seam.

    Raises:
        TypeError: If energy_map is not a NumPy ndarray.
        ValueError: If energy_map is not 2-dimensional, has empty dimensions,
                    contains non-numeric data, contains NaN/inf, or has negative values.
    """
    if not isinstance(energy_map, np.ndarray):
        raise TypeError(
            f"Expected energy_map to be a numpy.ndarray, got {type(energy_map).__name__}"
        )

    if energy_map.ndim != 2:
        raise ValueError(
            f"Expected 2-dimensional energy map of shape (height, width), got ndim={energy_map.ndim}"
        )

    # find_vertical_seam validates non-zero dimensions, non-negativity, finiteness, dtype, etc.
    # on the transposed energy map of shape (W, H). Passing a C-contiguous array
    # optimizes cache locality for row-wise DP access.
    return find_vertical_seam(np.ascontiguousarray(energy_map.T))

