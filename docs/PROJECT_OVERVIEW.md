# Project Overview — Image Seam Carving Optimizer

A teammate handover and onboarding guide explaining how the **Image Seam Carving Optimizer** works end-to-end without requiring you to read every source file first.

---

## 1. Project Introduction

**Image Seam Carving Optimizer** is a web-based content-aware image resizing application built as a Design and Analysis of Algorithms (DAA) course project. Instead of stretching, squashing, or cropping images blindly, it uses the **Seam Carving** algorithm powered by **Dynamic Programming** to detect low-importance pixel paths ("seams") and remove them iteratively.

In addition to producing the resized image, the system generates visual diagnostics—energy maps, thermal heatmaps, and seam overlays—so users and evaluators can inspect *why* specific regions were removed and *what* visual structures were preserved.

---

## 2. Problem Statement

Conventional image resizing techniques have clear drawbacks when changing an image's aspect ratio or dimensions:

- **Uniform Scaling (Interpolation)**: Compresses or stretches the entire image equally, distorting important subjects such as faces, buildings, or objects when the aspect ratio changes.
- **Center/Edge Cropping**: Preserves proportions of the remaining region, but permanently discards content along the outer edges of the image.

Content-aware resizing solves this by removing pixels selectively from visually uniform or low-detail areas (such as sky, grass, or plain backgrounds) while keeping high-contrast edges and foreground subjects intact.

---

## 3. Project Objective

The project aims to:
1. Implement an accurate, optimized, and well-tested Dynamic Programming Seam Carving engine in Python using NumPy and Pillow.
2. Provide an intuitive browser interface where users can upload images, configure target dimensions or quick presets, and view the carved result alongside processing statistics.
3. Visualize the internal algorithm stages—before/after energy distributions and the exact vertical/horizontal seams carved out of the image.
4. Expose a clean Node.js/Express REST API bridging the browser UI and the Python algorithm engine.

---

## 4. Overall Working

Here is the exact end-to-end execution flow when a user resizes an image:

1. **User uploads an image**: Via drag-and-drop, the file picker, or the **Use Sample Image** button in the web UI. The frontend validates file type (`.jpg`, `.jpeg`, `.png`) and sends a `multipart/form-data` request to `POST /api/upload`.
2. **Backend validates and stores the image**: Multer enforces a 10 MB size limit and single-file upload (`image` field). Sharp inspects the image metadata, accounts for EXIF orientation tags (`5`–`8`), rejects invalid files, removes older files in `uploads/`, and saves the file as `uploads/input.jpg` or `uploads/input.png`.
3. **User selects target dimensions**: The frontend displays the uploaded image preview and metadata, pre-populates target dimensions at 85% of the original width and height, offers quick reduction presets, validates inputs (shrinking only), and submits `POST /api/resize`.
4. **Backend prepares and invokes the Python engine**: `resizeController.js` checks a single-job concurrency lock (`isProcessing`), re-validates target dimensions against original image dimensions, deletes stale files from `outputs/`, and calls `pythonRunner.js` to spawn `algorithm/run.py` as a child process.
5. **Python loads image and generates "before" diagnostics**: `algorithm/run.py` loads the image via `image_io.py` (applying EXIF transposition and converting RGBA/grayscale to RGB `uint8`), computes the initial dual-gradient energy map (`energy.py`), and saves `energy_before.png` (grayscale) and `heatmap_before.png` (thermal).
6. **Dynamic Programming finds and removes seams iteratively**:
   - If `targetWidth < origWidth`, `resize_width()` runs first: in each iteration, it recomputes the energy map, finds the minimum-energy vertical seam via Dynamic Programming (`seam_finder.py`), records the seam, and removes it (`seam_removal.py`).
   - If `targetHeight < origHeight`, `resize_height()` runs next on the width-resized image: in each iteration, it recomputes energy, finds the minimum-energy horizontal seam (by transposing the energy map and reusing `find_vertical_seam`), records it, and removes it.
7. **Python generates seam overlays and "after" diagnostics**: All recorded vertical and horizontal seams are mapped back to original image coordinates (`heatmap.py`) and rendered as red alpha-blended overlays (`seam_vertical.png` and `seam_horizontal.png`). The final energy map is computed on the resized image to save `energy_after.png` and `heatmap_after.png`, and the final image is saved as `outputs/resized.png`.
8. **Results are returned and displayed**: `resizeController.js` verifies all seven output files exist and are non-empty, inspects `resized.png` metadata with Sharp, and returns JSON containing dimensions, seam counts, execution time, and `/outputs/...` URLs. The frontend renders the 2×2 **Processing Analysis** grid, the **Resized Result**, and the **Image Information & Statistics** panel.

---

## 5. System Architecture

The application follows a three-tier local architecture: a modular **Vanilla JS SPA Frontend**, a **Node.js / Express Backend**, and a **Python Seam Carving Engine** invoked as a child process.

```mermaid
flowchart LR
    subgraph Browser["Frontend (Vanilla JS ES Modules)"]
        UI["UI Components\n(Uploader, Preview, Controls,\nAnalysis Grid, Result, Modal)"]
        State["StateStore\n(state.js)"]
        API["api.js\n(fetch /api/*)"]
        UI <--> State
        UI --> API
    end

    subgraph Server["Node.js / Express Backend (src/)"]
        Express["Express App (app.js)\nStatic + /api routes"]
        UploadCtrl["uploadController.js\n(Multer + Sharp)"]
        ResizeCtrl["resizeController.js\n(Lock + Validation + Sharp)"]
        Runner["pythonRunner.js\n(child_process.spawn)"]
        Express --> UploadCtrl
        Express --> ResizeCtrl
        ResizeCtrl --> Runner
    end

    subgraph Engine["Python Algorithm Module (algorithm/)"]
        RunPy["run.py (CLI Orchestrator)"]
        IO["image_io.py (Pillow)"]
        Pipe["pipeline.py"]
        Energy["energy.py (Dual-Gradient)"]
        Finder["seam_finder.py (DP)"]
        Removal["seam_removal.py"]
        Viz["heatmap.py (Maps & Masks)"]
        RunPy --> IO
        RunPy --> Pipe
        RunPy --> Viz
        Pipe --> Energy
        Pipe --> Finder
        Pipe --> Removal
    end

    subgraph Disk["Local Storage"]
        Uploads[("uploads/\ninput.png | input.jpg")]
        Outputs[("outputs/\n7 PNG artifacts")]
    end

    API -- "POST /api/upload\nPOST /api/resize" --> Express
    UploadCtrl --> Uploads
    ResizeCtrl --> Uploads
    Runner -- "spawns python algorithm/run.py" --> RunPy
    RunPy --> Uploads
    RunPy --> Outputs
    Express -- "Serves /uploads & /outputs\n(no-cache headers)" --> Browser
```

### Component Responsibilities

- **Frontend (`frontend/`)**: Single-page application written in standard HTML5, CSS3, and ES6 modules without a frontend build step or framework. A central reactive `StateStore` (`frontend/js/state.js`) coordinates section visibility and updates across UI components.
- **Node.js / Express Backend (`src/`)**:
  - Serves static frontend files (`frontend/`) as well as `/uploads` and `/outputs` with `no-cache` headers so overwritten files always refresh.
  - Exposes `GET /api/health`, `POST /api/upload`, and `POST /api/resize`.
  - Enforces upload limits (10 MB, JPG/JPEG/PNG), single-job concurrency (`isProcessing`), input validation, and output verification.
- **Python Invocation (`src/services/pythonRunner.js`)**:
  - Automatically discovers Python in order: `PYTHON_EXECUTABLE` env var → `.venv/Scripts/python.exe` (Windows) → `.venv/bin/python` (POSIX) → `python` → `python3`.
  - Runs `algorithm/run.py` via `child_process.spawn` with a default 10-minute (`600000` ms) timeout, captures stdout/stderr, and measures execution time in milliseconds (`executionTimeMs`).
- **Python Algorithm & Visualization Engine (`algorithm/`)**:
  - Implements image I/O (`image_io.py`), dual-gradient energy (`energy.py`), Dynamic Programming seam search (`seam_finder.py`), array slicing seam removal (`seam_removal.py`), iterative resizing (`pipeline.py`), and heatmap/seam visualization (`heatmap.py`).

---

## 6. Technology Stack

| Layer | Technology | Role in Project |
|---|---|---|
| Frontend | HTML5, CSS3, Vanilla JS (ES6 Modules) | Interactive SPA UI, validation, state management, Fetch API calls, lightbox modal |
| Backend Runtime | Node.js (CommonJS) | HTTP server runtime and process orchestration |
| Backend Framework | Express `^5.3.0` | Routing, JSON parsing, static asset hosting, error handling middleware |
| File Upload | Multer `^2.4.0` | `multipart/form-data` parsing, 10 MB file size limit, MIME filtering |
| Image Metadata | Sharp `^0.35.5` | Fast validation of uploaded image format, dimensions, and EXIF orientation |
| Algorithm Engine | Python 3 + NumPy `2.2.6` | Vectorized energy calculation, DP seam finding, seam removal, coordinate mapping |
| Image I/O | Pillow (`pillow==12.3.0`) | Decoding JPG/PNG, EXIF transposition, RGBA-to-RGB conversion, PNG encoding |
| Dev & Testing | Python `unittest` / `pytest`, Nodemon `^3.1.14` | 177 automated Python tests and auto-restarting dev server |

---

## 7. Important Features

- **Drag-and-Drop Upload & Sample Image**: Upload local JPG/JPEG/PNG files (up to 10 MB) or click **Use Sample Image** (which loads `/uploads/input.png` if present or generates a 400×300 canvas sample image on the fly).
- **Original Image Preview & Metadata**: Shows the uploaded image with file name, dimensions (`width × height px`), file size, and simplified aspect ratio, plus **Replace Image**, **Reset**, and click-to-expand preview.
- **Target Dimensions & Quick Presets**: Lets users enter exact integer target dimensions or click presets (`-10% Width`, `-20% Width`, `-15% Height`, `-10% Both`, `-15% Both`). Live projection displays the exact vertical/horizontal seam counts and pixel reduction percentage before running.
- **Processing Analysis (2×2 Grid)**:
  - **Energy Map**: Grayscale visualization of `energy_before.png`.
  - **Heatmap Before**: Thermal colormap visualization (`heatmap_before.png`) showing low-energy (dark navy/purple) vs. high-energy (orange/yellow/white) pixels.
  - **Heatmap After**: Thermal colormap visualization (`heatmap_after.png`) recalculated after seam removal.
  - **Seam Visualization**: Red alpha-blended overlays (`alpha=0.75`) showing **all** removed vertical and horizontal seams mapped back to the original image coordinates, with toggle buttons between **Vertical Seams** and **Horizontal Seams**.
- **Resized Result & Statistics Panel**: Side-by-side output canvas and 8 key metrics (original dimensions, target dimensions, actual output dimensions, original file size, processing time, vertical seams removed, horizontal seams removed, percentage of pixels removed) with one-click **Save Resized Image** download.
- **Lightbox Modal**: Click any preview, analysis card, or resized output image to inspect it at high resolution (`Esc` or click outside to close).

---

## 8. Input and Output

### Inputs
- **Supported Image Formats**: JPG, JPEG, and PNG (`image/jpeg`, `image/png`).
  - Web upload size limit: **10 MB** (`uploadMiddleware.js`).
  - Python memory-safety limits (`image_io.py`): max **10,000 px** per dimension and **50,000,000 pixels** (50 megapixels) total.
  - RGBA PNGs are composited onto a white `(255, 255, 255)` background; grayscale images are converted to 3-channel RGB; EXIF orientation tags are applied automatically.
- **Target Dimensions**: Positive integers `targetWidth` and `targetHeight` such that `1 <= targetWidth <= origWidth` and `1 <= targetHeight <= origHeight`. (In the frontend UI, leaving both equal to the original dimensions is blocked with a validation message prompting the user to reduce at least one dimension.)

### Outputs (Saved to `outputs/` as Lossless PNG)
1. `outputs/resized.png` — Final content-aware resized RGB image at `(targetWidth, targetHeight)`.
2. `outputs/energy_before.png` — Grayscale normalized dual-gradient energy map of the original image.
3. `outputs/heatmap_before.png` — Thermal-palette energy heatmap of the original image.
4. `outputs/energy_after.png` — Grayscale normalized dual-gradient energy map of the resized image (generated by `run.py` and returned by `POST /api/resize`).
5. `outputs/heatmap_after.png` — Thermal-palette energy heatmap of the resized image.
6. `outputs/seam_vertical.png` — Original image with all removed vertical seams highlighted in red (`alpha=0.75`).
7. `outputs/seam_horizontal.png` — Original image with all removed horizontal seams mapped back to original coordinates and highlighted in red (`alpha=0.75`).

### Processing Metrics Returned by `POST /api/resize`
- `original`, `target`, and `output` width/height
- `verticalSeamsRemoved` and `horizontalSeamsRemoved`
- `hasVerticalSeams` and `hasHorizontalSeams` booleans
- `executionTimeMs` (total Python subprocess runtime in milliseconds)
- Frontend additionally computes `pixelsRemoved` and `percentagePixelsRemoved`

---

## 9. Project Folder Structure

| Path | Responsibility |
|---|---|
| `frontend/` | Browser SPA: `index.html`, `css/style.css`, and `js/` (`app.js`, `state.js`, `components/`, `services/api.js`, `utils/`). |
| `src/` | Express backend: `server.js` (startup), `app.js` (middleware & routes), `routes/`, `controllers/`, `middleware/`, `services/pythonRunner.js`, `utils/errorHandler.js`. |
| `algorithm/` | Core Python seam carving engine: `energy.py`, `seam_finder.py`, `seam_removal.py`, `pipeline.py`, `heatmap.py`, `image_io.py`, `run.py`, `benchmark.py`, and `requirements.txt`. |
| `algorithm/tests/` | Automated Python `unittest`/`pytest` suite covering energy, DP seam finding, removal, pipelines, image I/O, visualization mapping, CLI runner, and benchmarks. |
| `uploads/` | Holds the currently uploaded input image (`input.png` or `input.jpg`). |
| `outputs/` | Holds the seven PNG artifacts generated by the most recent resize run. |
| `docs/` | Project overview and detailed technical algorithm documentation (Markdown and Word). |
| `index.html` | Root HTML file that redirects to `frontend/index.html`. |
| `package.json` | Node.js project manifest, scripts (`start`, `dev`), and npm dependencies. |

---

## 10. Limitations

1. **No Image Enlargement**: Both the backend (`resizeController.js`, `pythonRunner.js`) and Python engine (`pipeline.py`, `run.py`) strictly enforce `targetWidth <= origWidth` and `targetHeight <= origHeight`. Seam insertion/enlargement is not implemented.
2. **Distortion at High Reduction Percentages**: As more low-energy background seams are exhausted, subsequent seams are forced to pass through higher-energy regions, which can distort foreground subjects or structural proportions.
3. **Gradient Energy Is Not Semantic Importance**: The dual-gradient energy function only measures RGB pixel color differences. Smooth or low-contrast regions of important subjects (e.g., smooth skin on a face, uniform clothing, or calm sky inside an object) have low gradient energy and can be carved, whereas busy textures (e.g., foliage or water ripples) have high gradient energy and are preserved.
4. **Fixed Axis Order**: `algorithm/run.py` always removes all vertical seams first and all horizontal seams second, rather than choosing between vertical and horizontal seams dynamically per step.
5. **Single Concurrent Job & Single Workspace Slot**: `resizeController.js` uses an in-memory `isProcessing` lock (`409 Conflict` if busy), and `uploads/` / `outputs/` store one active image and one set of outputs at a time—not multi-user session isolation.
6. **File Size & Dimension Caps**: Web uploads are capped at 10 MB; Python rejects images larger than 10,000 px on any side or 50 megapixels total.

---

## 11. How to Run the Project

### Prerequisites
- Node.js and npm
- Python 3 and pip

### Setup & Launch
1. Install Node.js packages:
   ```bash
   npm install
   ```
2. Install Python dependencies (recommended inside a `.venv` at the project root, or globally):
   ```bash
   pip install -r algorithm/requirements.txt
   ```
3. Start the Express server:
   ```bash
   npm start
   ```
   *(Or `npm run dev` to run with `nodemon` during development.)*
4. Open `http://localhost:3000` in your browser.

### Running Tests & Benchmarks
- Run all 177 Python automated tests:
  ```bash
  python -m pytest
  # or
  python -m unittest discover -s algorithm/tests
  ```
- Run the Python performance benchmark:
  ```bash
  python algorithm/benchmark.py
  ```

*(Note: `package.json` defines an `npm test` script referencing `test_milestone4a_js.mjs`, `test_milestone4c_ux.mjs`, `test_milestone4d_js.mjs`, and `test_milestone5a_presets.mjs`, which are not present in the repository.)*

---

## 12. Team Handover

Use this quick map when diving into a specific subsystem:

- **Frontend Implementation**:
  - App orchestration & lifecycle: `frontend/js/app.js`
  - Central reactive state & defaults: `frontend/js/state.js`
  - UI components: `frontend/js/components/` (`ImageUploader.js`, `OriginalImagePreview.js`, `DimensionControls.js`, `ProcessingAnalysis.js`, `VisualizationCard.js`, `ResizedResult.js`, `ImageInformation.js`, `ImagePreviewModal.js`)
  - API calls & URL mapping: `frontend/js/services/api.js`
  - Validation & formatting: `frontend/js/utils/validators.js`, `frontend/js/utils/formatters.js`
- **Backend API**:
  - Express setup & static serving: `src/app.js`, `src/server.js`
  - Upload flow: `src/routes/uploadRoutes.js`, `src/middleware/uploadMiddleware.js`, `src/controllers/uploadController.js`
  - Resize flow & concurrency lock: `src/routes/resizeRoutes.js`, `src/controllers/resizeController.js`
  - Python subprocess bridge: `src/services/pythonRunner.js`
- **Image Processing Algorithm**:
  - Image loading/saving & EXIF: `algorithm/image_io.py`
  - Energy calculation: `algorithm/energy.py`
  - Dynamic Programming seam finding: `algorithm/seam_finder.py`
  - Seam removal: `algorithm/seam_removal.py`
  - Iterative pipelines: `algorithm/pipeline.py`
  - CLI & full 7-file runner: `algorithm/run.py`
- **Visualization Generation**:
  - Normalization, grayscale/thermal colormaps, original-coordinate seam masking, and alpha-blended overlays: `algorithm/heatmap.py`
- **Automated Tests & Benchmarks**:
  - Python unit, visualization, regression, and E2E tests: `algorithm/tests/` (`test_energy.py`, `test_seam_finder.py`, `test_seam_removal.py`, `test_pipeline.py`, `test_image_io.py`, `test_run.py`, `test_milestone4a_e2e.py`, `test_milestone4d_viz.py`, `test_benchmark.py`)
  - Performance benchmarking script: `algorithm/benchmark.py`
