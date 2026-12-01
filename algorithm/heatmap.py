"""Heatmap visualization module for Seam Carving energy maps.

Converts 2D numeric energy maps into visual heatmaps suitable for inspection
and saving. Supports grayscale visualization by default and an optional pure-NumPy
thermal color palette without requiring matplotlib or other external packages.
"""

from __future__ import annotations

from pathlib import Path
from typing import Sequence, Tuple, Union

import numpy as np

from algorithm.image_io import save_image

# Supported colormaps
SUPPORTED_COLORMAPS = {"grayscale", "thermal"}

# 5 anchor points for the thermal colormap: [R, G, B] normalized to [0, 1]
# Maps low -> high energy: Black/Dark Navy -> Purple -> Orange/Red -> Yellow -> White
_THERMAL_ANCHORS = np.array([
    [0.0, 0.0, 0.1],   # 0.00: Deep dark navy/black
    [0.4, 0.0, 0.5],   # 0.25: Violet / purple
    [0.9, 0.2, 0.1],   # 0.50: Vibrant reddish-orange
    [1.0, 0.8, 0.0],   # 0.75: Bright golden yellow
    [1.0, 1.0, 1.0],   # 1.00: Pure white (maximum energy)
], dtype=np.float64)

_ANCHOR_POSITIONS = np.array([0.0, 0.25, 0.5, 0.75, 1.0], dtype=np.float64)


def normalize_energy_map(energy_map: np.ndarray) -> np.ndarray:
    """Normalize a 2D energy map to the range [0.0, 1.0] safely.

    Handles uniform/constant maps without division-by-zero errors.

    Args:
        energy_map: 2D numeric NumPy array.

    Returns:
        np.ndarray: 2D array of shape (height, width) with float64 values in [0.0, 1.0].
    """
    min_val = float(np.min(energy_map))
    max_val = float(np.max(energy_map))

    # Handle constant energy map (all values equal or extremely close)
    if np.isclose(max_val, min_val):
        return np.zeros_like(energy_map, dtype=np.float64)

    return (energy_map.astype(np.float64) - min_val) / (max_val - min_val)


def _apply_colormap(normalized: np.ndarray, colormap: str) -> np.ndarray:
    """Apply a colormap to a [0.0, 1.0] normalized 2D array, returning an RGB uint8 array."""
    if colormap == "grayscale":
        # Grayscale: repeat normalized brightness across 3 RGB channels directly
        gray_2d = np.clip(normalized * 255.0, 0, 255).astype(np.uint8)
        out = np.empty((*gray_2d.shape, 3), dtype=np.uint8)
        out[:] = gray_2d[..., np.newaxis]
        return out

    elif colormap == "thermal":
        # Pure NumPy linear interpolation for each RGB channel across thermal anchors
        r = np.interp(normalized, _ANCHOR_POSITIONS, _THERMAL_ANCHORS[:, 0])
        g = np.interp(normalized, _ANCHOR_POSITIONS, _THERMAL_ANCHORS[:, 1])
        b = np.interp(normalized, _ANCHOR_POSITIONS, _THERMAL_ANCHORS[:, 2])
        out = np.empty((*normalized.shape, 3), dtype=np.uint8)
        out[:, :, 0] = np.clip(r * 255.0, 0, 255).astype(np.uint8)
        out[:, :, 1] = np.clip(g * 255.0, 0, 255).astype(np.uint8)
        out[:, :, 2] = np.clip(b * 255.0, 0, 255).astype(np.uint8)
        return out

    else:
        raise ValueError(
            f"Unsupported colormap '{colormap}'. Supported: {', '.join(sorted(SUPPORTED_COLORMAPS))}"
        )


def create_heatmap(
    energy_map: np.ndarray,
    colormap: str = "grayscale",
    normalized: np.ndarray | None = None,
) -> np.ndarray:
    """Convert a 2D numeric energy map into a visual RGB heatmap array.

    Args:
        energy_map: 2D NumPy array of shape (height, width) containing numeric energy values.
        colormap: Color mapping to apply. Options: 'grayscale' (default) or 'thermal'.
        normalized: Optional pre-normalized [0.0, 1.0] map to avoid duplicate normalization.

    Returns:
        np.ndarray: 3D NumPy array of shape (height, width, 3) and dtype uint8 representing
                    the visual heatmap.

    Raises:
        TypeError: If energy_map is not a NumPy array.
        ValueError: If energy_map is not 2D, is empty, contains non-finite numbers,
                    or if an unsupported colormap is requested.
    """
    if not isinstance(energy_map, np.ndarray):
        raise TypeError(f"Expected energy_map to be a numpy.ndarray, got {type(energy_map).__name__}")

    if energy_map.ndim != 2:
        raise ValueError(f"Expected 2-dimensional energy map, got ndim={energy_map.ndim}")

    height, width = energy_map.shape
    if height == 0 or width == 0:
        raise ValueError(f"Energy map dimensions must be non-zero, got shape {energy_map.shape}")

    if not np.issubdtype(energy_map.dtype, np.number):
        raise ValueError(f"Energy map must contain numeric data, got dtype {energy_map.dtype}")

    if not np.all(np.isfinite(energy_map)):
        raise ValueError("Energy map contains NaN or infinite values")

    colormap_lower = colormap.lower()
    if colormap_lower not in SUPPORTED_COLORMAPS:
        raise ValueError(
            f"Unsupported colormap '{colormap}'. Supported colormaps: {', '.join(sorted(SUPPORTED_COLORMAPS))}"
        )

    # Normalize safely without modifying the original input array unless already provided
    norm_map = normalized if normalized is not None else normalize_energy_map(energy_map)

    # Apply visualization colormap
    return _apply_colormap(norm_map, colormap_lower)


def save_heatmap(
    energy_map: np.ndarray,
    output_path: Union[str, Path],
    colormap: str = "grayscale",
    normalized: np.ndarray | None = None,
) -> Path:
    """Generate and save a heatmap directly to disk.

    Args:
        energy_map: 2D numeric NumPy array.
        output_path: File path to save heatmap image (.png, .jpg, .jpeg).
        colormap: Visual mapping ('grayscale' or 'thermal').
        normalized: Optional pre-normalized [0.0, 1.0] map to avoid duplicate normalization.

    Returns:
        Path: Absolute path to the saved heatmap image file.
    """
    heatmap_array = create_heatmap(energy_map, colormap=colormap, normalized=normalized)
    return save_image(heatmap_array, output_path)


def draw_seam_overlay(
    image: np.ndarray,
    seam: np.ndarray,
    direction: str = "vertical",
    color: Union[Tuple[int, int, int], Sequence[int]] = (255, 0, 0),
) -> np.ndarray:
    """Draw a highlighted seam path onto an RGB image.

    Args:
        image: RGB NumPy array of shape (height, width, 3) and dtype uint8.
        seam: 1D NumPy array with integer indices:
              - If direction is 'vertical': array of length height with column indices.
              - If direction is 'horizontal': array of length width with row indices.
        direction: 'vertical' or 'horizontal' (case-insensitive).
        color: RGB tuple/sequence of 3 integers in [0, 255] (default bright red: (255, 0, 0)).

    Returns:
        np.ndarray: A new RGB NumPy array of shape (height, width, 3) and dtype uint8
                    with the seam highlighted. The input image is not modified.

    Raises:
        TypeError: If image or seam is not a numpy.ndarray.
        ValueError: If image dimensions/channels, seam dimensions/bounds, or direction are invalid.
    """
    if not isinstance(image, np.ndarray):
        raise TypeError(f"Expected image to be a numpy.ndarray, got {type(image).__name__}")

    if image.ndim != 3 or image.shape[2] != 3:
        raise ValueError(
            f"Expected RGB image array of shape (height, width, 3), got shape {image.shape}"
        )

    height, width, _ = image.shape
    if height == 0 or width == 0:
        raise ValueError(f"Image dimensions must be non-zero, got shape {image.shape}")

    if not isinstance(seam, np.ndarray):
        raise TypeError(f"Expected seam to be a numpy.ndarray, got {type(seam).__name__}")

    if seam.ndim != 1:
        raise ValueError(f"Expected 1D seam array, got ndim={seam.ndim}")

    if seam.dtype == bool or not np.issubdtype(seam.dtype, np.integer):
        raise ValueError(f"Seam must contain integer indices, got dtype {seam.dtype}")

    dir_lower = direction.lower()
    if dir_lower not in {"vertical", "horizontal"}:
        raise ValueError(
            f"Unsupported direction '{direction}'. Expected 'vertical' or 'horizontal'."
        )

    # Validate color
    if len(color) != 3 or any(not (0 <= int(c) <= 255) for c in color):
        raise ValueError(f"Color must be a sequence of 3 RGB values in [0, 255], got {color}")
    rgb_color = np.array(color, dtype=np.uint8)

    overlay = image.copy()

    if dir_lower == "vertical":
        if len(seam) != height:
            raise ValueError(
                f"Vertical seam length ({len(seam)}) does not match image height ({height})"
            )
        if np.any(seam < 0) or np.any(seam >= width):
            raise ValueError(
                f"Vertical seam column indices out of bounds [0, {width - 1}]"
            )
        overlay[np.arange(height), seam, :] = rgb_color

    else:  # horizontal
        if len(seam) != width:
            raise ValueError(
                f"Horizontal seam length ({len(seam)}) does not match image width ({width})"
            )
        if np.any(seam < 0) or np.any(seam >= height):
            raise ValueError(
                f"Horizontal seam row indices out of bounds [0, {height - 1}]"
            )
        overlay[seam, np.arange(width), :] = rgb_color

    return overlay


def save_seam_overlay(
    image: np.ndarray,
    seam: np.ndarray,
    output_path: Union[str, Path],
    direction: str = "vertical",
    color: Union[Tuple[int, int, int], Sequence[int]] = (255, 0, 0),
) -> Path:
    """Generate and save a highlighted seam overlay image to disk.

    Args:
        image: RGB NumPy array of shape (height, width, 3).
        seam: 1D NumPy array with integer coordinates.
        output_path: Path where the image will be saved.
        direction: 'vertical' or 'horizontal'.
        color: RGB tuple/sequence (default bright red (255, 0, 0)).

    Returns:
        Path: Absolute path to the saved image file.
    """
    overlay = draw_seam_overlay(image, seam, direction=direction, color=color)
    return save_image(overlay, output_path)


def map_vertical_seams_to_original_mask(
    orig_height: int,
    orig_width: int,
    vertical_seams: Sequence[np.ndarray],
) -> np.ndarray:
    """Map sequentially removed vertical seams back to original image coordinates.

    Because each removed vertical seam shifts subsequent columns left by 1,
    later seam coordinates must be inverted through all earlier removals to
    locate the exact pixels removed from the original image.

    Args:
        orig_height: Original image height in pixels.
        orig_width: Original image width in pixels.
        vertical_seams: Sequence of vertical seam column-index arrays in removal order.

    Returns:
        np.ndarray: Boolean mask of shape (orig_height, orig_width) where True
                    marks every pixel removed during vertical seam carving.
    """
    if orig_height <= 0 or orig_width <= 0:
        raise ValueError(f"Dimensions must be positive, got ({orig_height}, {orig_width})")

    v_mask = np.zeros((orig_height, orig_width), dtype=bool)
    num_seams = len(vertical_seams)
    if num_seams == 0:
        return v_mask

    if num_seams >= orig_width:
        raise ValueError(
            f"Number of vertical seams ({num_seams}) must be less than orig_width ({orig_width})"
        )

    orig_cols = np.empty((num_seams, orig_height), dtype=np.int32)
    for i, seam in enumerate(vertical_seams):
        seam_arr = np.asarray(seam, dtype=np.int32)
        if seam_arr.ndim != 1 or len(seam_arr) != orig_height:
            raise ValueError(
                f"Vertical seam {i} has invalid shape {seam_arr.shape}; expected ({orig_height},)"
            )
        step_width = orig_width - i
        if np.any(seam_arr < 0) or np.any(seam_arr >= step_width):
            raise ValueError(
                f"Vertical seam {i} indices out of bounds [0, {step_width - 1}]"
            )
        orig_cols[i] = seam_arr

    # Invert column-shift index offsets backwards from last removed seam to first
    for i in range(num_seams - 2, -1, -1):
        removed_at_step = orig_cols[i]
        orig_cols[i + 1:] += (orig_cols[i + 1:] >= removed_at_step[np.newaxis, :]).astype(np.int32)

    rows = np.arange(orig_height, dtype=np.int32)[np.newaxis, :]
    v_mask[rows, orig_cols] = True
    return v_mask


def map_horizontal_seams_to_original_mask(
    orig_height: int,
    orig_width: int,
    v_mask: np.ndarray,
    horizontal_seams: Sequence[np.ndarray],
) -> np.ndarray:
    """Map sequentially removed horizontal seams back to original image coordinates.

    Horizontal seams are computed after vertical seam removal completes (on an
    intermediate image of width target_width = orig_width - k_v). Each pixel in
    each horizontal seam is mapped back across both horizontal row shifts and
    vertical column removals to its exact pixel in the original image.

    Args:
        orig_height: Original image height in pixels.
        orig_width: Original image width in pixels.
        v_mask: Boolean mask (orig_height, orig_width) of pixels removed vertically.
        horizontal_seams: Sequence of horizontal seam row-index arrays in removal order.

    Returns:
        np.ndarray: Boolean mask of shape (orig_height, orig_width) where True
                    marks every pixel removed during horizontal seam carving.
    """
    if orig_height <= 0 or orig_width <= 0:
        raise ValueError(f"Dimensions must be positive, got ({orig_height}, {orig_width})")

    if not isinstance(v_mask, np.ndarray) or v_mask.shape != (orig_height, orig_width) or v_mask.dtype != bool:
        raise ValueError(
            f"v_mask must be a boolean array of shape ({orig_height}, {orig_width})"
        )

    h_mask = np.zeros((orig_height, orig_width), dtype=bool)
    num_seams = len(horizontal_seams)
    if num_seams == 0:
        return h_mask

    if num_seams >= orig_height:
        raise ValueError(
            f"Number of horizontal seams ({num_seams}) must be less than orig_height ({orig_height})"
        )

    # Confirm every row retains the identical post-vertical width
    row_counts = np.sum(~v_mask, axis=1)
    target_width = int(row_counts[0])
    if target_width <= 0 or not np.all(row_counts == target_width):
        raise ValueError("v_mask must leave an equal number of surviving columns per row")

    orig_rows = np.empty((num_seams, target_width), dtype=np.int32)
    for j, seam in enumerate(horizontal_seams):
        seam_arr = np.asarray(seam, dtype=np.int32)
        if seam_arr.ndim != 1 or len(seam_arr) != target_width:
            raise ValueError(
                f"Horizontal seam {j} has invalid shape {seam_arr.shape}; expected ({target_width},)"
            )
        step_height = orig_height - j
        if np.any(seam_arr < 0) or np.any(seam_arr >= step_height):
            raise ValueError(
                f"Horizontal seam {j} indices out of bounds [0, {step_height - 1}]"
            )
        orig_rows[j] = seam_arr

    # Invert row-shift index offsets backwards from last removed seam to first
    for j in range(num_seams - 2, -1, -1):
        removed_at_step = orig_rows[j]
        orig_rows[j + 1:] += (orig_rows[j + 1:] >= removed_at_step[np.newaxis, :]).astype(np.int32)

    if target_width < orig_width:
        _, col_indices = np.where(~v_mask)
        surviving_cols = col_indices.astype(np.int32).reshape(orig_height, target_width)
        cols_mid = np.arange(target_width, dtype=np.int32)[np.newaxis, :]
        orig_cols = surviving_cols[orig_rows, cols_mid]
    else:
        orig_cols = np.broadcast_to(
            np.arange(target_width, dtype=np.int32)[np.newaxis, :],
            orig_rows.shape,
        )

    h_mask[orig_rows, orig_cols] = True
    return h_mask


def draw_seam_mask_overlay(
    image: np.ndarray,
    seam_mask: np.ndarray,
    color: Union[Tuple[int, int, int], Sequence[int]] = (255, 0, 0),
    alpha: float = 0.75,
) -> np.ndarray:
    """Alpha-blend a boolean seam mask overlay onto an RGB image.

    Preserves underlying image details when multiple seams are overlaid while
    keeping the seam paths clearly distinguishable.

    Args:
        image: RGB NumPy array of shape (height, width, 3) and dtype uint8.
        seam_mask: Boolean mask of shape (height, width).
        color: RGB tuple/sequence of 3 integers in [0, 255].
        alpha: Blend factor in [0.0, 1.0]. Higher values make the overlay more opaque.

    Returns:
        np.ndarray: New RGB uint8 array of shape (height, width, 3).
    """
    if not isinstance(image, np.ndarray):
        raise TypeError(f"Expected image to be a numpy.ndarray, got {type(image).__name__}")

    if image.ndim != 3 or image.shape[2] != 3:
        raise ValueError(
            f"Expected RGB image array of shape (height, width, 3), got shape {image.shape}"
        )

    height, width, _ = image.shape
    if not isinstance(seam_mask, np.ndarray) or seam_mask.shape != (height, width) or seam_mask.dtype != bool:
        raise ValueError(
            f"Expected boolean seam_mask of shape ({height}, {width}), got shape {getattr(seam_mask, 'shape', None)}"
        )

    if len(color) != 3 or any(not (0 <= int(c) <= 255) for c in color):
        raise ValueError(f"Color must be a sequence of 3 RGB values in [0, 255], got {color}")

    if not (0.0 <= float(alpha) <= 1.0):
        raise ValueError(f"alpha must be in [0.0, 1.0], got {alpha}")

    overlay = image.copy()
    if not np.any(seam_mask) or alpha == 0.0:
        return overlay

    if alpha >= 1.0:
        overlay[seam_mask] = np.array(color, dtype=np.uint8)
    else:
        base = overlay[seam_mask].astype(np.float64)
        tint = np.array(color, dtype=np.float64)
        blended = np.clip(np.round((1.0 - alpha) * base + alpha * tint), 0, 255).astype(np.uint8)
        overlay[seam_mask] = blended

    return overlay


def save_seam_mask_overlay(
    image: np.ndarray,
    seam_mask: np.ndarray,
    output_path: Union[str, Path],
    color: Union[Tuple[int, int, int], Sequence[int]] = (255, 0, 0),
    alpha: float = 0.75,
) -> Path:
    """Render and save a boolean seam mask overlay image to disk."""
    overlay = draw_seam_mask_overlay(image, seam_mask, color=color, alpha=alpha)
    return save_image(overlay, output_path)


if __name__ == "__main__":
    import argparse
    import sys
    from algorithm.image_io import load_image
    from algorithm.energy import compute_energy

    parser = argparse.ArgumentParser(
        description="Calculate energy map and generate visual heatmap for an image."
    )
    parser.add_argument("input_image", help="Path to input image (JPEG or PNG)")
    parser.add_argument("output_heatmap", help="Path to save output heatmap (PNG or JPEG)")
    parser.add_argument(
        "--colormap",
        choices=["grayscale", "thermal"],
        default="grayscale",
        help="Visualization colormap (default: grayscale)",
    )

    args = parser.parse_args()

    try:
        print(f"Loading image from '{args.input_image}'...")
        img = load_image(args.input_image)
        print(f"Image loaded: shape={img.shape}, dtype={img.dtype}")

        print("Computing gradient energy map...")
        energy = compute_energy(img)
        print(f"Energy map computed: min={energy.min():.2f}, max={energy.max():.2f}, mean={energy.mean():.2f}")

        print(f"Rendering and saving {args.colormap} heatmap to '{args.output_heatmap}'...")
        saved = save_heatmap(energy, args.output_heatmap, colormap=args.colormap)
        print(f"Heatmap saved successfully to '{saved}'.")
    except Exception as err:
        print(f"Error: {err}", file=sys.stderr)
        sys.exit(1)
