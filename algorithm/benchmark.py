"""Performance benchmarking suite for Seam Carving Algorithm.

Measures execution time and computational throughput across multiple reduction
levels (small, moderate, and larger reductions) while isolating image loading
and setup overhead from the core dynamic programming seam carving pipeline.

Usage:
    # Run benchmark with reproducible synthetic image (400x300)
    python algorithm/benchmark.py

    # Run benchmark on a custom image
    python algorithm/benchmark.py --input uploads/input.png

    # Run with custom dimensions and multiple iterations
    python algorithm/benchmark.py --width 500 --height 350 --runs 2
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

# Ensure project root is in sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np

from algorithm.image_io import get_image_metadata, load_image
from algorithm.pipeline import resize_height, resize_width
from algorithm.run import resolve_input_path


def generate_benchmark_image(width: int = 400, height: int = 300, seed: int = 42) -> np.ndarray:
    """Generate a reproducible synthetic RGB test image with varied textures.

    Includes horizontal/vertical color gradients, high-frequency patterns, and
    contrasting regions so energy maps contain realistic gradient diversity.

    Args:
        width: Width in pixels.
        height: Height in pixels.
        seed: Random seed for reproducibility.

    Returns:
        np.ndarray: RGB array of shape (height, width, 3) and dtype uint8.
    """
    rng = np.random.default_rng(seed)

    # 1. Base gradient
    x = np.linspace(0, 1, width, endpoint=False)
    y = np.linspace(0, 1, height, endpoint=False)
    xx, yy = np.meshgrid(x, y)

    r_channel = (xx * 255).astype(np.uint8)
    g_channel = (yy * 255).astype(np.uint8)
    b_channel = (((xx + yy) / 2.0) * 255).astype(np.uint8)

    img = np.dstack([r_channel, g_channel, b_channel])

    # 2. Add high-contrast feature box in center (edges for seam avoidance)
    cy, cx = height // 2, width // 2
    box_h, box_w = max(4, height // 5), max(4, width // 5)
    img[cy - box_h : cy + box_h, cx - box_w : cx + box_w, :] = [240, 20, 20]

    # 3. Add low-amplitude noise for realistic texture gradients
    noise = rng.integers(-10, 11, size=(height, width, 3), dtype=np.int16)
    img = np.clip(img.astype(np.int16) + noise, 0, 255).astype(np.uint8)

    return img


def run_single_benchmark(
    image: np.ndarray,
    target_width: int,
    target_height: int,
    label: str = "Benchmark Run",
) -> Dict[str, Any]:
    """Execute a single seam-carving benchmark run and collect performance metrics.

    Args:
        image: RGB NumPy array of shape (height, width, 3) and dtype uint8.
        target_width: Desired width in pixels.
        target_height: Desired height in pixels.
        label: Name of the benchmark scenario.

    Returns:
        Dict[str, Any]: Benchmark metrics including dimensions, pixel counts, and timings.
    """
    orig_h, orig_w, _ = image.shape
    orig_pixels = orig_w * orig_h

    # Measure setup / copy time
    t_setup_start = time.perf_counter()
    current_image = image.copy()
    t_setup_end = time.perf_counter()
    setup_time = t_setup_end - t_setup_start

    # Measure actual dynamic programming seam carving time
    t_carve_start = time.perf_counter()

    seams_w = orig_w - target_width
    if seams_w > 0:
        current_image = resize_width(current_image, target_width)

    seams_h = orig_h - target_height
    if seams_h > 0:
        current_image = resize_height(current_image, target_height)

    t_carve_end = time.perf_counter()
    carve_time = t_carve_end - t_carve_start

    final_h, final_w, _ = current_image.shape
    final_pixels = final_w * final_h
    pixels_removed = orig_pixels - final_pixels
    reduction_pct = (pixels_removed / orig_pixels) * 100.0 if orig_pixels > 0 else 0.0

    total_time = setup_time + carve_time
    total_seams = seams_w + seams_h
    ms_per_seam = (carve_time / total_seams * 1000.0) if total_seams > 0 else 0.0

    return {
        "label": label,
        "original_width": orig_w,
        "original_height": orig_h,
        "target_width": target_width,
        "target_height": target_height,
        "seams_vertical": seams_w,
        "seams_horizontal": seams_h,
        "total_seams": total_seams,
        "original_pixels": orig_pixels,
        "final_pixels": final_pixels,
        "pixels_removed": pixels_removed,
        "reduction_pct": reduction_pct,
        "setup_time_sec": setup_time,
        "carving_time_sec": carve_time,
        "total_time_sec": total_time,
        "ms_per_seam": ms_per_seam,
    }


def run_benchmark_suite(
    image: Optional[np.ndarray] = None,
    image_path: Optional[Union[str, Path]] = None,
    default_shape: Tuple[int, int] = (400, 300),
    runs: int = 1,
) -> List[Dict[str, Any]]:
    """Run the standard three-tier benchmark suite (Small, Moderate, Larger reduction).

    Args:
        image: Optional in-memory RGB NumPy array.
        image_path: Optional path to an image file.
        default_shape: (width, height) to generate synthetic image if no image provided.
        runs: Number of repetition runs to average.

    Returns:
        List[Dict[str, Any]]: List of benchmark scenario results.
    """
    if image is not None:
        bench_img = image
    elif image_path is not None:
        resolved = resolve_input_path(image_path)
        bench_img = load_image(resolved)
    else:
        w, h = default_shape
        bench_img = generate_benchmark_image(width=w, height=h)

    h, w, _ = bench_img.shape

    # Define 3 reduction levels based on image dimensions
    # For a 400x300 image:
    # - Small: ~3% pixels (8 width, 4 height seams)
    # - Moderate: ~11% pixels (24 width, 16 height seams)
    # - Larger: ~22% pixels (50 width, 32 height seams)
    scenarios = [
        {
            "label": "Small Reduction",
            "target_w": max(1, w - max(1, int(round(w * 0.02)))),
            "target_h": max(1, h - max(1, int(round(h * 0.015)))),
        },
        {
            "label": "Moderate Reduction",
            "target_w": max(1, w - max(2, int(round(w * 0.06)))),
            "target_h": max(1, h - max(2, int(round(h * 0.05)))),
        },
        {
            "label": "Larger Reduction",
            "target_w": max(1, w - max(3, int(round(w * 0.12)))),
            "target_h": max(1, h - max(3, int(round(h * 0.10)))),
        },
    ]

    results: List[Dict[str, Any]] = []

    for sc in scenarios:
        run_samples = []
        for _ in range(max(1, runs)):
            res = run_single_benchmark(
                bench_img,
                target_width=sc["target_w"],
                target_height=sc["target_h"],
                label=sc["label"],
            )
            run_samples.append(res)

        # Average metrics across runs
        avg_res = dict(run_samples[0])
        avg_res["carving_time_sec"] = float(
            np.mean([s["carving_time_sec"] for s in run_samples])
        )
        avg_res["setup_time_sec"] = float(
            np.mean([s["setup_time_sec"] for s in run_samples])
        )
        avg_res["total_time_sec"] = float(
            np.mean([s["total_time_sec"] for s in run_samples])
        )
        avg_res["ms_per_seam"] = float(
            np.mean([s["ms_per_seam"] for s in run_samples])
        )
        results.append(avg_res)

    return results


def format_benchmark_table(results: List[Dict[str, Any]]) -> str:
    """Format benchmark results into a clean, human-readable ASCII table."""
    lines: List[str] = []
    bar = "=" * 115
    div = "-" * 115

    lines.append(bar)
    lines.append("                                Seam Carving Performance Benchmark Summary")
    lines.append(bar)
    header = (
        f"{'Scenario':<20} | {'Original':<11} | {'Target':<11} | "
        f"{'Seams (V/H)':<13} | {'Pixels Removed':<15} | {'Reduct %':<8} | "
        f"{'Carve Time':<10} | {'Total Time':<10}"
    )
    lines.append(header)
    lines.append(div)

    for r in results:
        orig_dim = f"{r['original_width']}x{r['original_height']}"
        target_dim = f"{r['target_width']}x{r['target_height']}"
        seams_str = f"{r['total_seams']} ({r['seams_vertical']}/{r['seams_horizontal']})"
        pixels_str = f"{r['pixels_removed']:,} px"
        pct_str = f"{r['reduction_pct']:.2f}%"
        carve_str = f"{r['carving_time_sec']:.3f}s"
        total_str = f"{r['total_time_sec']:.3f}s"

        row = (
            f"{r['label']:<20} | {orig_dim:<11} | {target_dim:<11} | "
            f"{seams_str:<13} | {pixels_str:<15} | {pct_str:<8} | "
            f"{carve_str:<10} | {total_str:<10}"
        )
        lines.append(row)

    lines.append(bar)
    return "\n".join(lines)


def build_parser() -> argparse.ArgumentParser:
    """Construct command-line argument parser for benchmark."""
    parser = argparse.ArgumentParser(
        description="Seam Carving Algorithm Performance Benchmark",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--input",
        "-i",
        type=str,
        default=None,
        help="Path to input image for benchmarking (default: synthetic 400x300 image)",
    )
    parser.add_argument(
        "--width",
        "-W",
        type=int,
        default=400,
        help="Width for synthetic benchmark image",
    )
    parser.add_argument(
        "--height",
        "-H",
        type=int,
        default=300,
        help="Height for synthetic benchmark image",
    )
    parser.add_argument(
        "--runs",
        "-r",
        type=int,
        default=1,
        help="Number of iterations to average per benchmark level",
    )
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    """CLI entry point for benchmark runner."""
    parser = build_parser()
    args = parser.parse_args(argv)

    print("Initiating Seam Carving Algorithm Benchmark...")
    if args.input:
        print(f"Benchmark Source: Image at '{args.input}'")
    else:
        print(f"Benchmark Source: Synthetic reproducible image ({args.width}x{args.height})")

    try:
        results = run_benchmark_suite(
            image_path=args.input,
            default_shape=(args.width, args.height),
            runs=args.runs,
        )
        print("\n" + format_benchmark_table(results) + "\n")
        return 0
    except Exception as err:
        print(f"Benchmark Error: {err}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
