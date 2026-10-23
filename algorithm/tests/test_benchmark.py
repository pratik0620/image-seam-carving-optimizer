"""Automated unit tests for algorithm/benchmark.py (Performance Benchmarking).

Verifies:
1. Synthetic benchmark image generation (dimensions, shape, dtype).
2. run_single_benchmark execution, metric calculations, and dimension tracking.
3. Multi-tier benchmark suite execution (Small, Moderate, Larger reductions).
4. Table formatting and ASCII rendering.
5. CLI main() execution with synthetic and custom inputs.
"""

from __future__ import annotations

import io
import shutil
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from algorithm.benchmark import (
    format_benchmark_table,
    generate_benchmark_image,
    main,
    run_benchmark_suite,
    run_single_benchmark,
)
from algorithm.image_io import save_image


class TestBenchmarkSuite(unittest.TestCase):
    """Test suite for the algorithm benchmark module."""

    def setUp(self) -> None:
        """Create a temporary directory for test fixtures."""
        self.temp_dir = tempfile.mkdtemp()
        self.temp_path = Path(self.temp_dir)

    def tearDown(self) -> None:
        """Clean up temporary directory."""
        shutil.rmtree(self.temp_dir, ignore_errors=True)

    def test_generate_benchmark_image(self) -> None:
        """Verify synthetic image generator produces valid RGB array with correct properties."""
        img = generate_benchmark_image(width=50, height=40, seed=123)
        self.assertEqual(img.shape, (40, 50, 3))
        self.assertEqual(img.dtype, np.uint8)

        # Ensure reproducible generation
        img2 = generate_benchmark_image(width=50, height=40, seed=123)
        np.testing.assert_array_equal(img, img2)

    def test_run_single_benchmark_metrics(self) -> None:
        """Verify metric calculations for a single benchmark run."""
        img = generate_benchmark_image(width=30, height=20, seed=42)
        res = run_single_benchmark(img, target_width=28, target_height=18, label="Test Run")

        self.assertEqual(res["label"], "Test Run")
        self.assertEqual(res["original_width"], 30)
        self.assertEqual(res["original_height"], 20)
        self.assertEqual(res["target_width"], 28)
        self.assertEqual(res["target_height"], 18)
        self.assertEqual(res["seams_vertical"], 2)
        self.assertEqual(res["seams_horizontal"], 2)
        self.assertEqual(res["total_seams"], 4)
        self.assertEqual(res["original_pixels"], 600)
        self.assertEqual(res["final_pixels"], 504)
        self.assertEqual(res["pixels_removed"], 96)
        self.assertAlmostEqual(res["reduction_pct"], 16.0, places=2)
        self.assertGreater(res["carving_time_sec"], 0.0)
        self.assertGreater(res["total_time_sec"], 0.0)

    def test_run_benchmark_suite(self) -> None:
        """Verify multi-tier benchmark suite returns all 3 expected reduction tiers."""
        img = generate_benchmark_image(width=40, height=30, seed=99)
        results = run_benchmark_suite(image=img, runs=1)

        self.assertEqual(len(results), 3)
        labels = [r["label"] for r in results]
        self.assertEqual(labels, ["Small Reduction", "Moderate Reduction", "Larger Reduction"])

        # Check progressive reduction percentages: Small < Moderate < Larger
        self.assertLess(results[0]["reduction_pct"], results[1]["reduction_pct"])
        self.assertLess(results[1]["reduction_pct"], results[2]["reduction_pct"])

    def test_format_benchmark_table(self) -> None:
        """Verify ASCII benchmark table output formatting."""
        img = generate_benchmark_image(width=30, height=20, seed=1)
        results = run_benchmark_suite(image=img, runs=1)
        table_str = format_benchmark_table(results)

        self.assertIn("Seam Carving Performance Benchmark Summary", table_str)
        self.assertIn("Small Reduction", table_str)
        self.assertIn("Moderate Reduction", table_str)
        self.assertIn("Larger Reduction", table_str)
        self.assertIn("Pixels Removed", table_str)

    def test_main_cli_synthetic(self) -> None:
        """Verify CLI main() runs on synthetic image and exits with code 0."""
        stdout_capture = io.StringIO()
        with patch("sys.stdout", stdout_capture):
            exit_code = main(["--width", "30", "--height", "20", "--runs", "1"])
        self.assertEqual(exit_code, 0)
        output = stdout_capture.getvalue()
        self.assertIn("Seam Carving Performance Benchmark Summary", output)

    def test_main_cli_with_file_input(self) -> None:
        """Verify CLI main() runs when given an explicit input image file."""
        test_file = self.temp_path / "bench_test.png"
        img = generate_benchmark_image(width=30, height=20)
        save_image(img, test_file)

        stdout_capture = io.StringIO()
        with patch("sys.stdout", stdout_capture):
            exit_code = main(["--input", str(test_file), "--runs", "1"])
        self.assertEqual(exit_code, 0)
        self.assertIn("Small Reduction", stdout_capture.getvalue())


if __name__ == "__main__":
    unittest.main()
