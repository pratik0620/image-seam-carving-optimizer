"""Heatmap visualization module for Seam Carving energy maps.

Converts 2D numeric energy maps into visual heatmaps suitable for inspection
and saving. Supports grayscale visualization by default and an optional pure-NumPy
thermal color palette without requiring matplotlib or other external packages.
"""

from __future__ import annotations

from pathlib import Path
from typing import Union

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
        # Grayscale: repeat normalized brightness across 3 RGB channels
        gray_2d = np.clip(normalized * 255.0, 0, 255).astype(np.uint8)
        return np.dstack([gray_2d, gray_2d, gray_2d])

    elif colormap == "thermal":
        # Pure NumPy linear interpolation for each RGB channel across thermal anchors
        r = np.interp(normalized, _ANCHOR_POSITIONS, _THERMAL_ANCHORS[:, 0])
        g = np.interp(normalized, _ANCHOR_POSITIONS, _THERMAL_ANCHORS[:, 1])
        b = np.interp(normalized, _ANCHOR_POSITIONS, _THERMAL_ANCHORS[:, 2])
        rgb = np.dstack([r, g, b])
        return np.clip(rgb * 255.0, 0, 255).astype(np.uint8)

    else:
        raise ValueError(
            f"Unsupported colormap '{colormap}'. Supported: {', '.join(sorted(SUPPORTED_COLORMAPS))}"
        )


def create_heatmap(
    energy_map: np.ndarray,
    colormap: str = "grayscale",
) -> np.ndarray:
    """Convert a 2D numeric energy map into a visual RGB heatmap array.

    Args:
        energy_map: 2D NumPy array of shape (height, width) containing numeric energy values.
        colormap: Color mapping to apply. Options: 'grayscale' (default) or 'thermal'.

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

    # Normalize safely without modifying the original input array
    normalized = normalize_energy_map(energy_map)

    # Apply visualization colormap
    return _apply_colormap(normalized, colormap_lower)


def save_heatmap(
    energy_map: np.ndarray,
    output_path: Union[str, Path],
    colormap: str = "grayscale",
) -> Path:
    """Generate and save a heatmap directly to disk.

    Args:
        energy_map: 2D numeric NumPy array.
        output_path: File path to save heatmap image (.png, .jpg, .jpeg).
        colormap: Visual mapping ('grayscale' or 'thermal').

    Returns:
        Path: Absolute path to the saved heatmap image file.
    """
    heatmap_array = create_heatmap(energy_map, colormap=colormap)
    return save_image(heatmap_array, output_path)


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
