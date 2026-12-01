# Image Seam Carving Optimizer

Content-aware image resizing web application and Python processing engine powered by the Seam Carving algorithm and Dynamic Programming.

---

## 1. Introduction

**Image Seam Carving Optimizer** is a full-stack academic and engineering project developed for Design and Analysis of Algorithms (DAA). It resizes images to user-specified target dimensions by intelligently removing low-importance pixel paths ("seams") instead of uniformly scaling or cropping pixels, while generating visual diagnostics of the image energy and carved seams.

---

## 2. Objective

Traditional resizing methods either distort proportions (uniform scaling) or discard outer regions (cropping). The objective of this project is to implement **content-aware image reduction** that:

- Preserves high-contrast visual structures such as edges, object boundaries, and textures.
- Removes low-energy, visually uniform regions iteratively using Dynamic Programming.
- Visualizes gradient energy maps, thermal heatmaps, and carved seam paths before and after resizing.

---

## 3. Methodology

The implemented pipeline follows five core stages:

1. **Image Upload and Preprocessing**: Accepts JPG, JPEG, and PNG images (up to 10 MB via the web UI), validates format and dimensions, applies EXIF orientation correction, and normalizes images to 3-channel RGB `uint8` arrays.
2. **Energy Map Calculation**: Computes pixel importance using the dual-gradient energy function across R, G, and B channels.
3. **Minimum-Energy Seam Identification**: Uses Dynamic Programming to find a connected vertical or horizontal path of pixels with the lowest cumulative energy.
4. **Seam Removal**: Iteratively removes each identified minimum-energy seam, shifting neighboring pixels and recalculating the energy map after every removal until target dimensions are reached.
5. **Visualization of Results**: Saves the resized image, grayscale energy maps (before/after), thermal heatmaps (before/after), and red alpha-blended overlays of all removed vertical and horizontal seams mapped back to original image coordinates.

---

## 4. How It Works

1. Open the web application and upload a JPG/JPEG/PNG image (drag-and-drop, file picker, or the built-in **Use Sample Image** button).
2. The Express backend validates the upload via Multer and Sharp (`POST /api/upload`), stores it in `uploads/`, and returns image metadata to the frontend preview.
3. Choose target width and height (either manually or via quick reduction presets) and click **Process Image**.
4. The backend validates dimensions (`POST /api/resize`), acquires a single-run processing lock, clears stale files in `outputs/`, and spawns `algorithm/run.py`.
5. The Python engine computes before-resizing energy/heatmap outputs, carves vertical seams first (if width is reduced) and horizontal seams second (if height is reduced), maps all removed seams back to original coordinates, computes after-resizing energy/heatmap outputs, and writes all seven PNG files to `outputs/`.
6. The frontend displays the 2×2 **Processing Analysis** grid, the final **Resized Result**, and an **Image Information & Statistics** panel with download and lightbox expansion support.

---

## 5. Algorithm Used

- **Dual-Gradient Energy Function** (`algorithm/energy.py`): Computes the L2 Euclidean norm of horizontal and vertical central color differences across all three RGB channels, using linearly extrapolated two-pixel differences at image boundaries.
- **Dynamic Programming** (`algorithm/seam_finder.py`): Builds cumulative minimum path energies row by row using rolling 1D buffers with $+\infty$ sentinels and an `int8` predecessor table, using deterministic left > center > right tie-breaking.
- **Minimum-Energy Seam Identification**: Backtracks from the minimum-cost entry in the final row to reconstruct an 8-connected seam path (`|col[y] - col[y-1]| <= 1`).
- **Seam Removal** (`algorithm/seam_removal.py`): Preallocates the `(H, W - 1, 3)` or `(H - 1, W, 3)` output array and copies pixel segments around the removed seam without modifying the input array.
- **Vertical and Horizontal Seam Processing** (`algorithm/run.py`, `algorithm/pipeline.py`):
  - **Processing order**: Vertical seams are removed first (`resize_width`) if `target_width < orig_width`, followed by horizontal seams (`resize_height`) if `target_height < orig_height`.
  - Horizontal seam finding transposes the 2D energy map and reuses `find_vertical_seam`.

---

## 6. Application Features

- **Image Upload and Preview**: Drag-and-drop or file selection for JPG, JPEG, and PNG images (max 10 MB), plus a **Use Sample Image** option, **Replace Image**, **Reset**, and click-to-expand lightbox modal.
- **Image Metadata**: Displays file name, dimensions (`width × height px`), file size, and aspect ratio upon upload.
- **Custom Target Dimensions**: Numeric width and height inputs with live validation (positive integers, shrinking only) and a real-time projection note showing seams and percentage of pixels to be removed.
- **Dimension Reduction Presets**: Quick preset buttons (`-10% Width`, `-20% Width`, `-15% Height`, `-10% Both`, `-15% Both`); new uploads default to 85% width and height.
- **Content-Aware Resizing**: Iterative DP seam carving with lossless PNG output and one-click **Save Resized Image** download.
- **Energy Maps Before and After Resizing**: `algorithm/run.py` and `/api/resize` generate and return both `energy_before.png` and `energy_after.png` (grayscale energy maps); the web UI's **Energy Map** card displays `energy_before.png`.
- **Heatmaps Before and After Resizing**: Generates and displays thermal-palette **Heatmap Before** (`heatmap_before.png`) and **Heatmap After** (`heatmap_after.png`) cards in the Processing Analysis grid.
- **Vertical and Horizontal Seam Visualizations**: Generates `seam_vertical.png` and `seam_horizontal.png` containing all removed seams mapped back to original coordinates (`alpha=0.75` red overlay), viewable via an interactive toggle in the **Seam Visualization** card.
- **Seam Counts and Processing Metrics**: Displays original dimensions, target dimensions, actual output dimensions, original file size, processing time, vertical seams removed, horizontal seams removed, and percentage of pixels removed.

---

## 7. Tech Stack

- **Frontend**: Vanilla JavaScript (ES6 Modules), HTML5, CSS3 (modular component architecture with reactive `StateStore`)
- **Backend**: Node.js, Express (`^5.3.0`), Multer (`^2.4.0`), Sharp (`^0.35.5`)
- **Algorithm / Image Processing**: Python 3, NumPy (`2.2.6`), Pillow (`12.3.0`)
- **Testing and Development Tools**: Python `unittest` / `pytest` (177 tests), Nodemon (`^3.1.14`), `python-docx` (for documentation generation)

---

## 8. Screenshots

> Place captured screenshots in the `screenshots/` directory using the paths below.

| 1. Application Home Page | 2. Image Upload and Preview |
| :---: | :---: |
| ![Application Home Page](screenshots/home.png) | ![Image Upload and Preview](screenshots/upload.png) |

| 3. Dimension Selection | 4. Resized Image Result |
| :---: | :---: |
| ![Dimension Selection](screenshots/dimension-selection.png) | ![Resized Image Result](screenshots/resized-result.png) |

### 5. Energy Map & Heatmap Before and After

<img src="screenshots/energy-heat-maps.png" alt="Energy Map & Heatmap Before and After" width="480" />

| 6. Vertical Seam Visualization | 7. Horizontal Seam Visualization |
| :---: | :---: |
| ![Vertical Seam Visualization](screenshots/vertical-seams.png) | ![Horizontal Seam Visualization](screenshots/horizontal-seams.png) |

---

## 9. Installation and Execution

### Prerequisites

- **Node.js** and **npm**
- **Python 3** with `pip`

### Dependency Installation

1. Install Node.js dependencies from the repository root:

   ```bash
   npm install
   ```

2. Install Python dependencies (optionally inside a `.venv` virtual environment at the project root, which the backend auto-detects):
   ```bash
   pip install -r algorithm/requirements.txt
   ```

### Start the Application

```bash
npm start
```

For development with auto-restart via `nodemon`:

```bash
npm run dev
```

### Local URL

Open your browser and navigate to:

```text
http://localhost:3000
```

### Running the Python Test Suite & CLI

```bash
python -m unittest discover -s algorithm/tests
# or
python -m pytest
```

Standalone CLI usage:

```bash
python algorithm/run.py <target_width> <target_height> --input uploads/input.png --output-dir outputs
```

---

## 10. Project Structure

```text
Project_Repo/
├── algorithm/                 # Python seam carving engine & tests
│   ├── __init__.py
│   ├── energy.py              # Dual-gradient energy map computation
│   ├── seam_finder.py         # Dynamic Programming vertical & horizontal seam finder
│   ├── seam_removal.py        # Vertical & horizontal seam carving
│   ├── pipeline.py            # Iterative resize_width & resize_height pipelines
│   ├── heatmap.py             # Energy normalization, heatmaps, & seam mask overlays
│   ├── image_io.py            # Image validation, EXIF handling, RGB loading/saving
│   ├── run.py                 # CLI & backend entry point producing 7 output artifacts
│   ├── benchmark.py           # Performance benchmarking suite
│   ├── requirements.txt       # Python dependencies (numpy, pillow)
│   └── tests/                 # Automated Python unit, visualization, & E2E tests
├── docs/                      # Project & algorithm documentation
│   ├── PROJECT_OVERVIEW.md
│   ├── ALGORITHM_DOCUMENTATION.md
│   └── ALGORITHM_DOCUMENTATION.docx
├── frontend/                  # Static SPA frontend (HTML, CSS, ES modules)
│   ├── index.html
│   ├── package.json
│   ├── css/style.css
│   └── js/
│       ├── app.js             # Main application controller
│       ├── state.js           # Reactive central StateStore
│       ├── components/        # UI section and modal components
│       ├── services/api.js    # Fetch wrapper for /api/upload and /api/resize
│       └── utils/             # Formatting & input validation helpers
├── src/                       # Node.js / Express backend
│   ├── app.js                 # Express app, static hosting, routes, error middleware
│   ├── server.js              # Server startup on PORT (default 3000)
│   ├── controllers/           # Upload & resize request handlers
│   ├── middleware/            # Multer upload configuration
│   ├── routes/                # API routes (/api/health, /api/upload, /api/resize)
│   ├── services/              # Python child-process runner
│   └── utils/                 # Global HTTP error handler
├── uploads/                   # Temporary storage for uploaded input image
├── outputs/                   # Generated PNG outputs (resized, energy, heatmaps, seams)
├── index.html                 # Root redirect to frontend/index.html
└── package.json               # Node.js dependencies and scripts
```

---

## 11. License

A formal project license has not yet been specified for this repository (no standalone `LICENSE` file is present; `package.json` contains the default `"ISC"` placeholder field).

