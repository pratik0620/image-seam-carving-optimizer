"""Seam Carving Pipeline Runner.

Provides a unified command-line and programmatic interface to content-aware
image resizing using the dynamic programming seam carving algorithm.

Workflow:
1. Resolves and loads the input image from 'uploads/input' (supporting JPG, JPEG, PNG).
2. Retrieves and displays original image metadata.
3. Validates target dimensions against original dimensions.
4. Generates and saves raw energy map ('energy_before.png') and colorized heatmap
   ('heatmap_before.png') for the original image.
5. Shrinks image width and/or height iteratively using minimum-energy seam carving.
6. Generates and saves raw energy map ('energy_after.png') and colorized heatmap
   ('heatmap_after.png') for the final resized image.
7. Saves the final resized image to 'outputs/resized.png'.
8. Displays a concise execution summary.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from typing import Any, Dict, Optional, Sequence, Tuple, Union

# Ensure project root is in sys.path so 'algorithm' package is always resolvable
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np

from algorithm.energy import compute_energy
from algorithm.heatmap import (
    map_horizontal_seams_to_original_mask,
    map_vertical_seams_to_original_mask,
    normalize_energy_map,
    save_heatmap,
    save_seam_mask_overlay,
)
from algorithm.image_io import (
    MAX_IMAGE_DIMENSION,
    MAX_IMAGE_PIXELS,
    ImageIOError,
    ImageNotFoundError,
    get_image_metadata,
    load_image,
    save_image,
)
from algorithm.pipeline import resize_height, resize_width

# Directory configuration relative to project root
DEFAULT_INPUT_DIR = PROJECT_ROOT / "uploads"
DEFAULT_INPUT_BASE = DEFAULT_INPUT_DIR / "input"
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "outputs"

# Seven required output filenames
DEFAULT_ENERGY_BEFORE_FILENAME = "energy_before.png"
DEFAULT_HEATMAP_BEFORE_FILENAME = "heatmap_before.png"
DEFAULT_ENERGY_AFTER_FILENAME = "energy_after.png"
DEFAULT_HEATMAP_AFTER_FILENAME = "heatmap_after.png"
DEFAULT_RESIZED_FILENAME = "resized.png"
DEFAULT_SEAM_VERTICAL_FILENAME = "seam_vertical.png"
DEFAULT_SEAM_HORIZONTAL_FILENAME = "seam_horizontal.png"

SUPPORTED_EXTENSIONS = {".png", ".jpg", ".jpeg"}


def resolve_input_path(input_target: Optional[Union[str, Path]] = None) -> Path:
    """Resolve the input image path, supporting extensionless 'uploads/input'.

    If input_target is not provided, defaults to 'uploads/input' in the project root.
    If the target does not have an extension or does not exist directly, searches
    for supported image extensions (.jpg, .jpeg, .png).

    Args:
        input_target: Optional file path or base name (str or Path).

    Returns:
        Path: The resolved existing file Path.

    Raises:
        ImageNotFoundError: If no matching file exists on disk.
    """
    if input_target is None:
        target = DEFAULT_INPUT_BASE
    else:
        target = Path(input_target)
        if not target.is_absolute():
            # Check relative to PROJECT_ROOT first, then relative to current working directory
            proj_candidate = (PROJECT_ROOT / target).resolve()
            if proj_candidate.exists() or any(
                proj_candidate.with_suffix(ext).exists() for ext in [".jpg", ".jpeg", ".png"]
            ):
                target = proj_candidate
            else:
                target = target.resolve()

    # 1. If target directly exists as a file and has a supported extension, return it
    if target.is_file() and target.suffix.lower() in SUPPORTED_EXTENSIONS:
        return target

    # 2. Check candidate extensions on the target path
    for ext in [".jpg", ".jpeg", ".png", ".JPG", ".JPEG", ".PNG"]:
        candidate = target.with_suffix(ext)
        if candidate.is_file():
            return candidate

        # Also check target.name + ext (handles targets with internal periods)
        candidate_name = target.parent / f"{target.name}{ext}"
        if candidate_name.is_file():
            return candidate_name

    # 3. If parent directory exists, search for any file with matching stem and supported extension
    parent_dir = target.parent
    if parent_dir.is_dir():
        stem_lower = target.stem.lower()
        for item in sorted(parent_dir.iterdir()):
            if (
                item.is_file()
                and item.stem.lower() == stem_lower
                and item.suffix.lower() in SUPPORTED_EXTENSIONS
            ):
                return item

    # 4. If target exists as a file (even without supported extension), return it
    # so load_image can raise the appropriate format error
    if target.is_file():
        return target

    raise ImageNotFoundError(
        f"Input image not found: '{input_target or DEFAULT_INPUT_BASE}'. "
        f"No image with supported extension (.jpg, .jpeg, .png) was found in '{parent_dir}'."
    )


def validate_dimensions(
    orig_width: int,
    orig_height: int,
    target_width: Any,
    target_height: Any,
) -> Tuple[int, int]:
    """Validate target dimensions before beginning seam carving operations.

    Args:
        orig_width: Current image width in pixels.
        orig_height: Current image height in pixels.
        target_width: Requested width.
        target_height: Requested height.

    Returns:
        Tuple[int, int]: Validated (target_width, target_height) as integers.

    Raises:
        TypeError: If target dimensions are boolean or non-integer.
        ValueError: If target dimensions are <= 0 or greater than original dimensions.
    """
    if isinstance(target_width, bool):
        raise TypeError(f"target_width must be an integer, got bool ({target_width})")
    if isinstance(target_height, bool):
        raise TypeError(f"target_height must be an integer, got bool ({target_height})")

    if not isinstance(target_width, (int, np.integer)):
        raise TypeError(
            f"target_width must be an integer, got {type(target_width).__name__}"
        )
    if not isinstance(target_height, (int, np.integer)):
        raise TypeError(
            f"target_height must be an integer, got {type(target_height).__name__}"
        )

    t_w = int(target_width)
    t_h = int(target_height)

    if t_w <= 0:
        raise ValueError(f"target_width must be positive, got {t_w}")
    if t_h <= 0:
        raise ValueError(f"target_height must be positive, got {t_h}")

    if orig_width > MAX_IMAGE_DIMENSION or orig_height > MAX_IMAGE_DIMENSION or (orig_width * orig_height) > MAX_IMAGE_PIXELS:
        raise ValueError(
            f"Image dimensions ({orig_width}x{orig_height} = {orig_width * orig_height:,} pixels) "
            f"exceed maximum supported limits (max dimension: {MAX_IMAGE_DIMENSION:,}px, "
            f"max pixels: {MAX_IMAGE_PIXELS:,}). Processing images of this size requires excessive memory."
        )

    if t_w > orig_width:
        raise ValueError(
            f"target_width ({t_w}) cannot be greater than original width ({orig_width}). "
            "Enlargement is not supported."
        )
    if t_h > orig_height:
        raise ValueError(
            f"target_height ({t_h}) cannot be greater than original height ({orig_height}). "
            "Enlargement is not supported."
        )

    return t_w, t_h


def run_seam_carving(
    target_width: int,
    target_height: int,
    input_path: Optional[Union[str, Path]] = None,
    output_dir: Optional[Union[str, Path]] = None,
    colormap: str = "thermal",
    verbose: bool = True,
) -> Dict[str, Any]:
    """Run the complete seam carving resizing and heatmap generation pipeline.

    Generates seven output files:
    1. energy_before.png: Raw energy map of the original image (grayscale).
    2. heatmap_before.png: Colorized heatmap of the original image.
    3. energy_after.png: Raw energy map of the final resized image (grayscale).
    4. heatmap_after.png: Colorized heatmap of the final resized image.
    5. seam_vertical.png: Overlay of all removed vertical seams on the original image.
    6. seam_horizontal.png: Overlay of all removed horizontal seams mapped to original coordinates.
    7. resized.png: The final content-aware resized image.

    Args:
        target_width: Desired output image width in pixels.
        target_height: Desired output image height in pixels.
        input_path: Optional path to input image (defaults to 'uploads/input.*').
        output_dir: Optional path to output directory (defaults to 'outputs/').
        colormap: Palette for colorized heatmaps ('thermal' by default, or 'grayscale').
        verbose: Whether to print progress and summary messages to stdout.

    Returns:
        Dict[str, Any]: Execution summary containing dimensions, paths, and timings.

    Raises:
        ImageNotFoundError: If input image is missing.
        InvalidImageFormatError: If image format is unsupported.
        CorruptedImageError: If image data cannot be decoded.
        TypeError: If target dimensions are non-integer.
        ValueError: If target dimensions are invalid or exceed original dimensions.
        RuntimeError: If output dimensions do not match target.
        OSError: If reading input or writing output files fails.
    """
    def log(msg: str = "") -> None:
        if verbose:
            print(msg)

    start_time = time.perf_counter()

    # 1. Resolve paths
    resolved_input = resolve_input_path(input_path)

    if output_dir is None:
        resolved_out_dir = DEFAULT_OUTPUT_DIR
    else:
        resolved_out_dir = Path(output_dir)
        if not resolved_out_dir.is_absolute():
            resolved_out_dir = (PROJECT_ROOT / resolved_out_dir).resolve()

    resolved_out_dir.mkdir(parents=True, exist_ok=True)
    energy_before_path = resolved_out_dir / DEFAULT_ENERGY_BEFORE_FILENAME
    heatmap_before_path = resolved_out_dir / DEFAULT_HEATMAP_BEFORE_FILENAME
    energy_after_path = resolved_out_dir / DEFAULT_ENERGY_AFTER_FILENAME
    heatmap_after_path = resolved_out_dir / DEFAULT_HEATMAP_AFTER_FILENAME
    resized_output_path = resolved_out_dir / DEFAULT_RESIZED_FILENAME
    seam_vertical_path = resolved_out_dir / DEFAULT_SEAM_VERTICAL_FILENAME
    seam_horizontal_path = resolved_out_dir / DEFAULT_SEAM_HORIZONTAL_FILENAME

    # 2. Load input image
    log(f"Loading input image: {resolved_input}")
    image = load_image(resolved_input)
    orig_h, orig_w, _ = image.shape

    # 3. Retrieve and print original image metadata
    metadata = get_image_metadata(resolved_input)
    log("\nOriginal Image Metadata:")
    log(f"  Dimensions:   {orig_w} x {orig_h} (width x height)")
    log(f"  Channels:     {metadata.get('channels', 3)}")
    log(f"  Format:       {metadata.get('format', 'RGB')}")
    log(f"  File Size:    {metadata.get('file_size_bytes', 0):,} bytes")
    log(f"  Total Pixels: {metadata.get('total_pixels', orig_w * orig_h):,}")

    # 4. Validate target dimensions before expensive operations
    target_w, target_h = validate_dimensions(orig_w, orig_h, target_width, target_height)
    log(f"\nTarget Dimensions: {target_w} x {target_h}")

    # 5. BEFORE RESIZING: Compute energy map and save raw visualization & colorized heatmap
    log("\nComputing gradient energy map of original image (before resizing)...")
    orig_energy = compute_energy(image)
    log(
        f"Original energy map: min={orig_energy.min():.2f}, "
        f"max={orig_energy.max():.2f}, mean={orig_energy.mean():.2f}"
    )

    orig_norm = normalize_energy_map(orig_energy)
    log(f"Saving raw energy map (before) to: {energy_before_path}")
    save_heatmap(orig_energy, energy_before_path, colormap="grayscale", normalized=orig_norm)

    log(f"Saving colorized heatmap (before, {colormap}) to: {heatmap_before_path}")
    save_heatmap(orig_energy, heatmap_before_path, colormap=colormap, normalized=orig_norm)
    del orig_norm

    # 6. Content-aware resizing (recording all removed seam coordinates)
    current_image = image
    seams_w = orig_w - target_w
    seams_h = orig_h - target_h
    vertical_seams = []
    horizontal_seams = []

    # Width reduction
    if target_w < orig_w:
        log(f"\nResizing width: {orig_w} -> {target_w} (removing {seams_w} vertical seams)...")
        current_image, vertical_seams = resize_width(current_image, target_w, return_seams=True)
        log(f"Width resized to {current_image.shape[1]}px.")
    else:
        log(f"\nWidth matches target ({target_w}px); skipping vertical seam removal.")

    # Height reduction
    if target_h < orig_h:
        log(f"\nResizing height: {orig_h} -> {target_h} (removing {seams_h} horizontal seams)...")
        current_image, horizontal_seams = resize_height(current_image, target_h, return_seams=True)
        log(f"Height resized to {current_image.shape[0]}px.")
    else:
        log(f"\nHeight matches target ({target_h}px); skipping horizontal seam removal.")

    # 6b. Map all actually removed seams back to original coordinates and save overlays
    log("\nGenerating vertical and horizontal seam visualizations (all removed seams)...")
    try:
        v_mask = map_vertical_seams_to_original_mask(orig_h, orig_w, vertical_seams)
        log(f"Saving vertical seams visualization ({seams_w} removed) to: {seam_vertical_path}")
        save_seam_mask_overlay(
            image, v_mask, seam_vertical_path, color=(255, 0, 0), alpha=0.75
        )
    except Exception as err:
        v_mask = np.zeros((orig_h, orig_w), dtype=bool)
        log(f"Warning: Could not generate vertical seam visualization: {err}")

    try:
        h_mask = map_horizontal_seams_to_original_mask(orig_h, orig_w, v_mask, horizontal_seams)
        log(f"Saving horizontal seams visualization ({seams_h} removed) to: {seam_horizontal_path}")
        save_seam_mask_overlay(
            image, h_mask, seam_horizontal_path, color=(255, 0, 0), alpha=0.75
        )
    except Exception as err:
        log(f"Warning: Could not generate horizontal seam visualization: {err}")

    # 7. Verify final dimensions
    out_h, out_w, _ = current_image.shape
    if out_w != target_w or out_h != target_h:
        raise RuntimeError(
            f"Output dimension mismatch: expected ({target_w}, {target_h}), got ({out_w}, {out_h})"
        )

    # 8. AFTER RESIZING: Compute energy map of final resized image and save visualizations
    log("\nComputing gradient energy map of final resized image (after resizing)...")
    final_energy = compute_energy(current_image)
    log(
        f"Final energy map: min={final_energy.min():.2f}, "
        f"max={final_energy.max():.2f}, mean={final_energy.mean():.2f}"
    )

    final_norm = normalize_energy_map(final_energy)
    log(f"Saving raw energy map (after) to: {energy_after_path}")
    save_heatmap(final_energy, energy_after_path, colormap="grayscale", normalized=final_norm)

    log(f"Saving colorized heatmap (after, {colormap}) to: {heatmap_after_path}")
    save_heatmap(final_energy, heatmap_after_path, colormap=colormap, normalized=final_norm)
    del final_norm

    # 9. Save final resized image
    log(f"\nSaving final resized image to: {resized_output_path}")
    save_image(current_image, resized_output_path)

    elapsed_time = time.perf_counter() - start_time

    # 10. Print concise summary
    log("\n" + "=" * 55)
    log("           Seam Carving Execution Summary")
    log("-" * 55)
    log(f"Original Dimensions:  {orig_w} x {orig_h}")
    log(f"Target Dimensions:    {target_w} x {target_h}")
    log(f"Actual Dimensions:    {out_w} x {out_h}")
    log(f"Elapsed Time:         {elapsed_time:.3f} seconds")
    log("Generated Files (7 total):")
    log(f"  - Resized Image:      {resized_output_path}")
    log(f"  - Energy (Before):    {energy_before_path}")
    log(f"  - Heatmap (Before):   {heatmap_before_path}")
    log(f"  - Energy (After):     {energy_after_path}")
    log(f"  - Heatmap (After):    {heatmap_after_path}")
    v_info = f"({seams_w} removed)" if seams_w > 0 else "(0 removed, none executed)"
    h_info = f"({seams_h} removed)" if seams_h > 0 else "(0 removed, none executed)"
    log(f"  - Seam (Vertical):    {seam_vertical_path} {v_info}")
    log(f"  - Seam (Horizontal):  {seam_horizontal_path} {h_info}")
    log("=" * 55 + "\n")

    return {
        "original_dimensions": (orig_w, orig_h),
        "target_dimensions": (target_w, target_h),
        "output_dimensions": (out_w, out_h),
        "vertical_seams_removed": seams_w,
        "horizontal_seams_removed": seams_h,
        "has_vertical_seams": seams_w > 0,
        "has_horizontal_seams": seams_h > 0,
        "seam_visualization_mode": "all_mapped_to_original",
        "elapsed_time_seconds": elapsed_time,
        "resized_image_path": resized_output_path,
        "energy_before_path": energy_before_path,
        "heatmap_before_path": heatmap_before_path,
        "energy_after_path": energy_after_path,
        "heatmap_after_path": heatmap_after_path,
        "seam_vertical_path": seam_vertical_path,
        "seam_horizontal_path": seam_horizontal_path,
        "energy_heatmap_path": heatmap_before_path,  # Backwards compatibility alias
        "metadata": metadata,
    }


def build_parser() -> argparse.ArgumentParser:
    """Construct command-line argument parser."""
    parser = argparse.ArgumentParser(
        description="Image Seam Carving Optimizer: Content-Aware Image Resizing Runner",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "target_width",
        type=int,
        nargs="?",
        default=None,
        metavar="TARGET_WIDTH",
        help="Desired output width in pixels (integer > 0)",
    )
    parser.add_argument(
        "target_height",
        type=int,
        nargs="?",
        default=None,
        metavar="TARGET_HEIGHT",
        help="Desired output height in pixels (integer > 0)",
    )
    parser.add_argument(
        "--target-width",
        "--width",
        "-W",
        type=int,
        dest="opt_target_width",
        default=None,
        help="Desired output width in pixels",
    )
    parser.add_argument(
        "--target-height",
        "--height",
        "-H",
        type=int,
        dest="opt_target_height",
        default=None,
        help="Desired output height in pixels",
    )
    parser.add_argument(
        "--input",
        "-i",
        type=str,
        default=None,
        help="Path to input image (default: uploads/input with .jpg/.jpeg/.png)",
    )
    parser.add_argument(
        "--output-dir",
        "-o",
        type=str,
        default=None,
        help="Directory to save generated outputs (default: outputs/)",
    )
    parser.add_argument(
        "--colormap",
        "-c",
        type=str,
        choices=["thermal", "grayscale"],
        default="thermal",
        help="Color palette for colorized heatmaps (default: thermal)",
    )
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    """Main CLI entry point for seam carving pipeline runner."""
    parser = build_parser()
    args = parser.parse_args(argv)

    target_width = (
        args.opt_target_width if args.opt_target_width is not None else args.target_width
    )
    target_height = (
        args.opt_target_height if args.opt_target_height is not None else args.target_height
    )

    if target_width is None or target_height is None:
        parser.print_usage(sys.stderr)
        print(
            "Error: Both target width and target height must be explicitly specified.",
            file=sys.stderr,
        )
        return 2

    try:
        run_seam_carving(
            target_width=target_width,
            target_height=target_height,
            input_path=args.input,
            output_dir=args.output_dir,
            colormap=args.colormap,
            verbose=True,
        )
        return 0
    except (ImageIOError, ValueError, TypeError, RuntimeError, OSError) as err:
        print(f"Error: {err}", file=sys.stderr)
        return 1
    except Exception as err:
        print(f"Unexpected error: {err}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
