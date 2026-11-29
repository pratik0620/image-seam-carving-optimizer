/**
 * Resize Controller
 *
 * Handles HTTP requests for content-aware image resizing using seam carving.
 * Validates input parameters, checks uploaded image existence and dimensions,
 * ensures single-task processing safety, invokes the Python runner service,
 * verifies all generated output artifacts, and returns structured metadata.
 */

const sharp = require("sharp");
const fs = require("fs/promises");
const path = require("path");
const { runSeamCarver, PROJECT_ROOT } = require("../services/pythonRunner");

const UPLOAD_DIR = path.join(PROJECT_ROOT, "uploads");
const OUTPUT_DIR = path.join(PROJECT_ROOT, "outputs");

// Seven expected output artifacts
const OUTPUT_FILENAMES = {
  resized: "resized.png",
  energyBefore: "energy_before.png",
  heatmapBefore: "heatmap_before.png",
  energyAfter: "energy_after.png",
  heatmapAfter: "heatmap_after.png",
  seamVertical: "seam_vertical.png",
  seamHorizontal: "seam_horizontal.png",
};

// In-memory concurrency lock to prevent conflicting concurrent resize runs
let isProcessing = false;

/**
 * Locate the currently uploaded input image file in uploads/ directory.
 * Looks for 'input.png', 'input.jpg', or 'input.jpeg'.
 *
 * @returns {Promise<string|null>} Absolute path to the uploaded image, or null if missing.
 */
async function findUploadedImage() {
  try {
    const files = await fs.readdir(UPLOAD_DIR);
    const validExtensions = [".png", ".jpg", ".jpeg"];

    const candidates = files.filter((file) => {
      const ext = path.extname(file).toLowerCase();
      return validExtensions.includes(ext) && file.toLowerCase().startsWith("input");
    });

    if (candidates.length === 0) {
      return null;
    }

    // Return the first matching input image
    return path.join(UPLOAD_DIR, candidates[0]);
  } catch (error) {
    return null;
  }
}

/**
 * Remove previous output artifacts so stale files cannot be mistaken for successful runs.
 */
async function clearPreviousOutputs() {
  for (const filename of Object.values(OUTPUT_FILENAMES)) {
    const filePath = path.join(OUTPUT_DIR, filename);
    await fs.unlink(filePath).catch(() => {});
  }
}

/**
 * Verify that all seven expected output files exist on disk and are non-empty.
 *
 * @returns {Promise<string[]>} Array of any missing or empty file names.
 */
async function verifyOutputFiles() {
  const missingFiles = [];

  for (const filename of Object.values(OUTPUT_FILENAMES)) {
    const filePath = path.join(OUTPUT_DIR, filename);
    try {
      const stat = await fs.stat(filePath);
      if (!stat.isFile() || stat.size === 0) {
        missingFiles.push(filename);
      }
    } catch {
      missingFiles.push(filename);
    }
  }

  return missingFiles;
}

/**
 * POST /api/resize controller
 */
async function resizeImage(req, res, next) {
  // 1. Concurrency control: prevent simultaneous resize jobs
  if (isProcessing) {
    return res.status(409).json({
      status: "error",
      message: "A resize operation is already in progress. Please wait for it to finish.",
    });
  }

  // Acquire lock immediately before any asynchronous operation
  isProcessing = true;

  try {
    // 2. Validate presence of dimensions
    const { targetWidth, targetHeight } = req.body || {};

    const isWidthMissing =
      targetWidth === undefined || targetWidth === null || targetWidth === "";
    const isHeightMissing =
      targetHeight === undefined || targetHeight === null || targetHeight === "";

    if (isWidthMissing && isHeightMissing) {
      return res.status(400).json({
        status: "error",
        message: "Both targetWidth and targetHeight are required.",
      });
    }

    if (isWidthMissing) {
      return res.status(400).json({
        status: "error",
        message: "targetWidth is required.",
      });
    }

    if (isHeightMissing) {
      return res.status(400).json({
        status: "error",
        message: "targetHeight is required.",
      });
    }

    // 3. Validate dimension formats and values
    const widthNum = Number(targetWidth);
    const heightNum = Number(targetHeight);

    if (
      typeof targetWidth === "boolean" ||
      typeof targetHeight === "boolean" ||
      isNaN(widthNum) ||
      isNaN(heightNum) ||
      !Number.isInteger(widthNum) ||
      !Number.isInteger(heightNum)
    ) {
      return res.status(400).json({
        status: "error",
        message: "targetWidth and targetHeight must be valid integers.",
      });
    }

    if (widthNum <= 0 || heightNum <= 0) {
      return res.status(400).json({
        status: "error",
        message: "targetWidth and targetHeight must be positive integers greater than zero.",
      });
    }

    // 4. Check that an uploaded image exists in uploads/
    const inputImagePath = await findUploadedImage();
    if (!inputImagePath) {
      return res.status(404).json({
        status: "error",
        message: "No uploaded image found. Please upload an image first.",
      });
    }

    // 5. Read original dimensions using Sharp
    let originalMetadata;
    let origWidth;
    let origHeight;
    try {
      originalMetadata = await sharp(inputImagePath).metadata();
      const isRotated =
        originalMetadata.orientation &&
        originalMetadata.orientation >= 5 &&
        originalMetadata.orientation <= 8;
      origWidth = isRotated ? originalMetadata.height : originalMetadata.width;
      origHeight = isRotated ? originalMetadata.width : originalMetadata.height;

      if (!origWidth || !origHeight) {
        return res.status(400).json({
          status: "error",
          message: "The uploaded image has invalid dimensions or could not be decoded.",
        });
      }
    } catch (err) {
      return res.status(400).json({
        status: "error",
        message: `Failed to read uploaded image metadata: ${err.message}`,
      });
    }

    // 6. Check dimension bounds: enlargement is unsupported
    if (widthNum > origWidth || heightNum > origHeight) {
      return res.status(400).json({
        status: "error",
        message: `Target dimensions (${widthNum}x${heightNum}) cannot exceed original dimensions (${origWidth}x${origHeight}). Image enlargement is not supported.`,
      });
    }

    // Clear stale outputs before execution so failed runs never leave misleading artifacts
    await clearPreviousOutputs();

    // 7. Execute seam carving algorithm via pythonRunner
    const pythonResult = await runSeamCarver({
      targetWidth: widthNum,
      targetHeight: heightNum,
      inputPath: inputImagePath,
      outputDir: OUTPUT_DIR,
    });

    // 8. Verify all seven output files exist and are non-empty
    const missing = await verifyOutputFiles();
    if (missing.length > 0) {
      return res.status(500).json({
        status: "error",
        message: `Image resizing finished but missing output files: ${missing.join(", ")}`,
      });
    }

    // 9. Inspect final resized image dimensions using Sharp
    const resizedFilePath = path.join(OUTPUT_DIR, OUTPUT_FILENAMES.resized);
    const outputMetadata = await sharp(resizedFilePath).metadata();

    // 10. Return structured response
    return res.status(200).json({
      status: "success",
      message: "Image resized successfully",
      data: {
        original: {
          width: origWidth,
          height: origHeight,
        },
        target: {
          width: widthNum,
          height: heightNum,
        },
        output: {
          width: outputMetadata.width || widthNum,
          height: outputMetadata.height || heightNum,
        },
        verticalSeamsRemoved: Math.max(0, origWidth - widthNum),
        horizontalSeamsRemoved: Math.max(0, origHeight - heightNum),
        hasVerticalSeams: origWidth > widthNum,
        hasHorizontalSeams: origHeight > heightNum,
        executionTimeMs: pythonResult.executionTimeMs,
        outputs: {
          resized: `/outputs/${OUTPUT_FILENAMES.resized}`,
          energyBefore: `/outputs/${OUTPUT_FILENAMES.energyBefore}`,
          heatmapBefore: `/outputs/${OUTPUT_FILENAMES.heatmapBefore}`,
          energyAfter: `/outputs/${OUTPUT_FILENAMES.energyAfter}`,
          heatmapAfter: `/outputs/${OUTPUT_FILENAMES.heatmapAfter}`,
          seamVertical: `/outputs/${OUTPUT_FILENAMES.seamVertical}`,
          seamHorizontal: `/outputs/${OUTPUT_FILENAMES.seamHorizontal}`,
        },
      },
    });
  } catch (err) {
    console.error("Resize execution error:", err.message);
    if (err.stderr) {
      console.error("Python stderr:", err.stderr);
    }

    // Clean client-facing error message without internal stack traces
    const clientMessage =
      err.message && err.message.startsWith("Error: ")
        ? err.message.replace(/^Error:\s*/, "")
        : "Failed to resize image. Algorithm execution failed.";

    return res.status(500).json({
      status: "error",
      message: clientMessage,
    });
  } finally {
    // Release processing lock
    isProcessing = false;
  }
}

module.exports = {
  resizeImage,
  findUploadedImage,
  verifyOutputFiles,
};
