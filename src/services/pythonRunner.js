/**
 * Python Runner Service
 *
 * Executes the seam carving algorithm runner (`algorithm/run.py`) via a spawned
 * Python child process. Handles cross-platform executable discovery, argument
 * passing, stdout/stderr streaming, execution timing, timeouts, and error handling.
 */

const { spawn, spawnSync } = require("child_process");
const fs = require("fs");
const path = require("path");

// Project root directory (two levels up from src/services)
const PROJECT_ROOT = path.resolve(__dirname, "..", "..");
const SCRIPT_PATH = path.join(PROJECT_ROOT, "algorithm", "run.py");
const DEFAULT_OUTPUT_DIR = path.join(PROJECT_ROOT, "outputs");

/**
 * Detect the appropriate Python executable across platforms.
 * Priority:
 * 1. process.env.PYTHON_EXECUTABLE
 * 2. <projectRoot>/.venv/Scripts/python.exe (Windows venv)
 * 3. <projectRoot>/.venv/bin/python (POSIX/WSL venv)
 * 4. 'python' (System / PATH)
 * 5. 'python3' (System / PATH)
 *
 * @param {string} [projectRoot=PROJECT_ROOT] - Project root directory.
 * @returns {string} The resolved Python executable command or path.
 * @throws {Error} If no working Python interpreter is found.
 */
function findPythonExecutable(projectRoot = PROJECT_ROOT) {
  const candidates = [];

  // 1. Explicit environment variable override
  if (process.env.PYTHON_EXECUTABLE) {
    candidates.push(process.env.PYTHON_EXECUTABLE);
  }

  // 2. Windows virtualenv
  candidates.push(path.join(projectRoot, ".venv", "Scripts", "python.exe"));

  // 3. POSIX/WSL virtualenv
  candidates.push(path.join(projectRoot, ".venv", "bin", "python"));

  // 4. System python
  candidates.push("python");

  // 5. System python3
  candidates.push("python3");

  for (const candidate of candidates) {
    // If it is a file path (contains separators), verify existence on disk first
    if (candidate.includes("/") || candidate.includes("\\")) {
      if (!fs.existsSync(candidate)) {
        continue;
      }
    }

    // Test whether the candidate can be invoked successfully
    try {
      const probe = spawnSync(candidate, ["--version"], {
        stdio: "pipe",
        windowsHide: true,
        timeout: 3000,
      });

      if (probe.status === 0) {
        return candidate;
      }
    } catch {
      // Ignore and attempt next candidate
    }
  }

  throw new Error(
    "Python executable could not be resolved. Please install Python 3 or set the PYTHON_EXECUTABLE environment variable."
  );
}

/**
 * Normalizes input arguments whether passed as an options object or positional arguments.
 *
 * @param {number|Object} targetWidthOrOptions
 * @param {number} [targetHeight]
 * @param {Object} [options]
 * @returns {Object} Normalized parameters.
 */
function normalizeParams(targetWidthOrOptions, targetHeight, options = {}) {
  if (typeof targetWidthOrOptions === "object" && targetWidthOrOptions !== null) {
    return {
      targetWidth: targetWidthOrOptions.targetWidth,
      targetHeight: targetWidthOrOptions.targetHeight,
      inputPath: targetWidthOrOptions.inputPath,
      outputDir: targetWidthOrOptions.outputDir,
      colormap: targetWidthOrOptions.colormap,
      timeoutMs: targetWidthOrOptions.timeoutMs,
      pythonPath: targetWidthOrOptions.pythonPath,
    };
  }

  return {
    targetWidth: targetWidthOrOptions,
    targetHeight: targetHeight,
    inputPath: options.inputPath,
    outputDir: options.outputDir,
    colormap: options.colormap,
    timeoutMs: options.timeoutMs,
    pythonPath: options.pythonPath,
  };
}

/**
 * Execute algorithm/run.py via child process.
 *
 * @param {number|Object} targetWidthOrOptions - Desired output width, or options object.
 * @param {number} [targetHeight] - Desired output height (if width is first param).
 * @param {Object} [options] - Additional execution options.
 * @returns {Promise<Object>} Execution result containing output files, metrics, and logs.
 */
function runSeamCarver(targetWidthOrOptions, targetHeight, options = {}) {
  return new Promise((resolve, reject) => {
    const params = normalizeParams(targetWidthOrOptions, targetHeight, options);
    const {
      targetWidth,
      targetHeight: finalTargetHeight,
      inputPath,
      outputDir = DEFAULT_OUTPUT_DIR,
      colormap,
      timeoutMs = 600000, // 10 minutes default timeout
      pythonPath,
    } = params;

    // Validate dimensions
    if (
      targetWidth === undefined ||
      finalTargetHeight === undefined ||
      targetWidth === null ||
      finalTargetHeight === null
    ) {
      return reject(
        new TypeError("Both targetWidth and targetHeight are required positive integers.")
      );
    }

    const parsedWidth = Number(targetWidth);
    const parsedHeight = Number(finalTargetHeight);

    if (
      !Number.isInteger(parsedWidth) ||
      !Number.isInteger(parsedHeight) ||
      parsedWidth <= 0 ||
      parsedHeight <= 0
    ) {
      return reject(
        new ValueError(
          `Target dimensions must be positive integers. Received: width=${targetWidth}, height=${finalTargetHeight}`
        )
      );
    }

    // Resolve Python interpreter
    let pythonExecutable;
    try {
      pythonExecutable = pythonPath || findPythonExecutable(PROJECT_ROOT);
    } catch (err) {
      return reject(err);
    }

    // Build command-line arguments for algorithm/run.py
    const runArgs = [SCRIPT_PATH, String(parsedWidth), String(parsedHeight)];

    if (inputPath) {
      runArgs.push("--input", String(inputPath));
    }
    if (outputDir) {
      runArgs.push("--output-dir", String(outputDir));
    }
    if (colormap) {
      runArgs.push("--colormap", String(colormap));
    }

    const startTime = Date.now();
    let stdoutBuffer = "";
    let stderrBuffer = "";
    let timedOut = false;
    let timer = null;

    // Spawn child process with project root as working directory
    const child = spawn(pythonExecutable, runArgs, {
      cwd: PROJECT_ROOT,
      windowsHide: true,
      env: { ...process.env },
    });

    if (timeoutMs > 0) {
      timer = setTimeout(() => {
        timedOut = true;
        child.kill("SIGTERM");
      }, timeoutMs);
    }

    child.stdout.on("data", (chunk) => {
      stdoutBuffer += chunk.toString();
    });

    child.stderr.on("data", (chunk) => {
      stderrBuffer += chunk.toString();
    });

    child.on("error", (err) => {
      if (timer) clearTimeout(timer);
      const executionTimeMs = Date.now() - startTime;
      const error = new Error(`Failed to start Python process (${pythonExecutable}): ${err.message}`);
      error.code = err.code;
      error.executionTimeMs = executionTimeMs;
      return reject(error);
    });

    child.on("close", (code, signal) => {
      if (timer) clearTimeout(timer);
      const executionTimeMs = Date.now() - startTime;

      if (timedOut) {
        const error = new Error(
          `Python execution timed out after ${timeoutMs}ms (target: ${parsedWidth}x${parsedHeight})`
        );
        error.code = "ETIMEDOUT";
        error.executionTimeMs = executionTimeMs;
        error.stdout = stdoutBuffer;
        error.stderr = stderrBuffer;
        return reject(error);
      }

      if (code !== 0) {
        const errorMsg =
          stderrBuffer.trim() ||
          stdoutBuffer.trim() ||
          `Python process exited with code ${code}${signal ? ` (signal: ${signal})` : ""}`;
        const error = new Error(errorMsg);
        error.exitCode = code;
        error.signal = signal;
        error.executionTimeMs = executionTimeMs;
        error.stdout = stdoutBuffer;
        error.stderr = stderrBuffer;
        return reject(error);
      }

      const resolvedOutDir = path.resolve(PROJECT_ROOT, outputDir);

      resolve({
        success: true,
        exitCode: 0,
        stdout: stdoutBuffer,
        stderr: stderrBuffer,
        executionTimeMs,
        targetWidth: parsedWidth,
        targetHeight: parsedHeight,
        outputFiles: {
          resized: path.join(resolvedOutDir, "resized.png"),
          energyBefore: path.join(resolvedOutDir, "energy_before.png"),
          heatmapBefore: path.join(resolvedOutDir, "heatmap_before.png"),
          energyAfter: path.join(resolvedOutDir, "energy_after.png"),
          heatmapAfter: path.join(resolvedOutDir, "heatmap_after.png"),
          seamVertical: path.join(resolvedOutDir, "seam_vertical.png"),
          seamHorizontal: path.join(resolvedOutDir, "seam_horizontal.png"),
        },
      });
    });
  });
}

// Custom ValueError class for dimension validation errors
class ValueError extends Error {
  constructor(message) {
    super(message);
    this.name = "ValueError";
  }
}

module.exports = {
  findPythonExecutable,
  runSeamCarver,
  runPythonRunner: runSeamCarver,
  runSeamCarving: runSeamCarver,
  PROJECT_ROOT,
  SCRIPT_PATH,
};
