# Algorithm Documentation — Image Seam Carving Optimizer

**Technical Reference & Design and Analysis of Algorithms (DAA) Report**

---

## 1. Introduction to Seam Carving

### 1.1 What Seam Carving Is
**Seam Carving** (introduced by Avidan and Shamir, 2007) is a content-aware image retargeting algorithm that resizes an image by iteratively removing (or inserting) connected paths of low-importance pixels called **seams**, rather than uniformly scaling or cropping pixels.

In this project, the **Image Seam Carving Optimizer** implements content-aware **image reduction** (shrinking width, height, or both) using a dual-gradient energy function and Dynamic Programming.

### 1.2 Why It Is Content-Aware
Unlike geometric scaling or cropping, seam carving evaluates pixel importance across the image before choosing which pixels to discard:
- **High-energy pixels** (sharp edges, object silhouettes, textures, text) carry large local color gradients and are avoided by minimum-energy paths.
- **Low-energy pixels** (flat backgrounds, sky, water, uniform surfaces) have small local color differences and are preferentially removed.

### 1.3 Comparison with Traditional Resizing

| Method | Aspect Ratio Change | Visual Content Preservation | Mechanism |
|---|---|---|---|
| **Uniform Scaling** | Stretches or squashes all regions equally | Distorts foreground objects and proportions | Resamples pixel grid globally |
| **Cropping** | Removes outer strips only | Permanently discards subjects near borders | Rectangular slice removal |
| **Seam Carving** | Adapts width/height non-uniformly | Preserves high-gradient subjects while compressing low-energy background | Iterative DP minimum-energy seam removal |

### 1.4 What a Seam Represents
A **seam** is an 8-connected path of pixels spanning an image from one boundary to the opposite boundary, containing **exactly one pixel per row** (for a vertical seam) or **exactly one pixel per column** (for a horizontal seam):

- **Vertical seam** $S^V$ on an $H \times W$ image:
  $$S^V = \{(y, s_y)\}_{y=0}^{H-1}, \quad 0 \le s_y < W, \quad |s_y - s_{y-1}| \le 1 \;\forall\, 1 \le y < H$$
  Removing one vertical seam removes exactly one pixel from every row, reducing width from $W$ to $W - 1$.

- **Horizontal seam** $S^H$ on an $H \times W$ image:
  $$S^H = \{(s_x, x)\}_{x=0}^{W-1}, \quad 0 \le s_x < H, \quad |s_x - s_{x-1}| \le 1 \;\forall\, 1 \le x < W$$
  Removing one horizontal seam removes exactly one pixel from every column, reducing height from $H$ to $H - 1$.

---

## 2. Image Representation

In `algorithm/image_io.py`, supported input images (`.png`, `.jpg`, `.jpeg`) are decoded with Pillow, EXIF-transposed if orientation metadata is present (`ImageOps.exif_transpose`), converted to 3-channel RGB (compositing RGBA images onto a white `(255, 255, 255)` background), and stored as a row-major NumPy array $I$:

- **Image dimensions**: $H$ rows (height) and $W$ columns (width), validated against memory-safety limits (`MAX_IMAGE_DIMENSION = 10,000` px and `MAX_IMAGE_PIXELS = 50,000,000`).
- **Tensor shape and dtype**: $I \in \{0, 1, \dots, 255\}^{H \times W \times 3}$ with `dtype=uint8`.
- **RGB channels**: Channel index $c \in \{0, 1, 2\}$ corresponding to Red ($R$), Green ($G$), and Blue ($B$).
- **Pixel coordinates**: Row-major indexing $(y, x)$, where $y \in \{0, 1, \dots, H - 1\}$ is the vertical row index (top to bottom) and $x \in \{0, 1, \dots, W - 1\}$ is the horizontal column index (left to right). Thus $I_c(y, x)$ denotes the intensity of channel $c$ at row $y$, column $x$.
- **Energy matrix**: Computed by `compute_energy()` in `algorithm/energy.py` as a 2D array $E \in \mathbb{R}_{\ge 0}^{H \times W}$ with `dtype=float64`, where $E[y, x] = e(y, x)$ is the scalar dual-gradient energy at pixel $(y, x)$.

---

## 3. Energy Function

The energy module (`algorithm/energy.py`) implements the **dual-gradient energy function** (L2 Euclidean norm of central RGB color differences).

### 3.1 Horizontal and Vertical Gradients
For any interior pixel $(y, x)$ where $0 < x < W - 1$ and $0 < y < H - 1$, horizontal and vertical squared color differences across all three RGB channels are:

$$\Delta_x^2(y, x) = \sum_{c \in \{R, G, B\}} \left(I_c(y, x + 1) - I_c(y, x - 1)\right)^2$$

$$\Delta_y^2(y, x) = \sum_{c \in \{R, G, B\}} \left(I_c(y + 1, x) - I_c(y - 1, x)\right)^2$$

### 3.2 Dual-Gradient Energy Formula
The pixel energy $e(y, x)$ combines both directional gradients via the Euclidean (L2) norm:

$$e(y, x) = \sqrt{\Delta_x^2(y, x) + \Delta_y^2(y, x)}$$

Evaluating differences across all three color channels independently preserves boundaries between isoluminant colors (different hues of equal grayscale brightness) that grayscale-based energy functions miss.

### 3.3 Boundary Handling in the Implementation
Instead of zero-padding or wrapping borders (which either distort boundary energy or create artificial seams across opposite edges), `compute_energy()` uses **linearly extrapolated differences** at image boundaries so that one-sided differences match the 2-pixel span of interior central differences:

- **Horizontal border handling** (when $W > 1$):
  - Left edge ($x = 0$):
    $$\Delta_x(y, 0) = 2\big(I(y, 1) - I(y, 0)\big) \implies \Delta_x^2(y, 0) = 4 \sum_{c \in \{R, G, B\}} \left(I_c(y, 1) - I_c(y, 0)\right)^2$$
  - Right edge ($x = W - 1$):
    $$\Delta_x(y, W - 1) = 2\big(I(y, W - 1) - I(y, W - 2)\big) \implies \Delta_x^2(y, W - 1) = 4 \sum_{c \in \{R, G, B\}} \left(I_c(y, W - 1) - I_c(y, W - 2)\right)^2$$
  - If $W = 1$, no horizontal difference exists, so $\Delta_x^2(y, 0) = 0$.

- **Vertical border handling** (when $H > 1$):
  - Top edge ($y = 0$):
    $$\Delta_y(0, x) = 2\big(I(1, x) - I(0, x)\big) \implies \Delta_y^2(0, x) = 4 \sum_{c \in \{R, G, B\}} \left(I_c(1, x) - I_c(0, x)\right)^2$$
  - Bottom edge ($y = H - 1$):
    $$\Delta_y(H - 1, x) = 2\big(I(H - 1, x) - I(H - 2, x)\big) \implies \Delta_y^2(H - 1, x) = 4 \sum_{c \in \{R, G, B\}} \left(I_c(H - 1, x) - I_c(H - 2, x)\right)^2$$
  - If $H = 1$, no vertical difference exists, so $\Delta_y^2(0, x) = 0$.

- **Single-pixel image ($H = 1, W = 1$)**: Returns `np.zeros((1, 1), dtype=np.float64)`.

Because a linear intensity ramp $I(y, x) = s \cdot x$ has $I(y, x+1) - I(y, x-1) = 2s$ in the interior and $2(I(y, 1) - I(y, 0)) = 2s$ at the border, this convention guarantees identical energy across interior and boundary pixels without artificial edge drop-offs.

### 3.4 Why High Energy Represents Important Visual Content
Flat regions exhibit nearly zero difference between adjacent pixels ($e(y, x) \approx 0$). Edges, silhouettes, fine textures, and high-contrast features exhibit steep intensity transitions across neighboring pixels, producing large $\Delta_x^2 + \Delta_y^2$ values. Minimizing cumulative seam energy therefore steers seams through smooth regions and away from salient structures.

---

## 4. Dynamic Programming for Seam Finding

### 4.1 Why Dynamic Programming Is Used
For an $H \times W$ energy map, each row offers up to 3 connected transitions to the next row, resulting in $\Theta(W \cdot 3^{H-1})$ candidate vertical seams. Exhaustive enumeration is exponential in image height and intractable for real images. Dynamic Programming solves the global optimization problem in polynomial $\Theta(H \cdot W)$ time.

### 4.2 Optimal Substructure & Overlapping Subproblems
- **Optimal Substructure**: Any prefix $(0 \dots y)$ of an optimal vertical seam ending at pixel $(y, x)$ must itself be a minimum-energy connected vertical seam from row $0$ to $(y, x)$. Because seam costs are additive and energy values are non-negative, the optimal path to $(y, x)$ depends only on the optimal paths ending at its valid predecessors in row $y - 1$.
- **Overlapping Subproblems**: Multiple paths through row $y - 1$ share common prefixes from rows $0 \dots y - 2$. Storing the minimum cumulative cost for each pixel in the previous row avoids recomputing subpaths repeatedly.

### 4.3 Exact Recurrence Relation
Let $E[y, x] \ge 0$ be the energy at pixel $(y, x)$ for $0 \le y < H$ and $0 \le x < W$, and let $M[y, x]$ denote the minimum cumulative energy of any valid connected vertical seam from row $0$ to pixel $(y, x)$:

- **Base Case ($y = 0$)**:
  $$M[0, x] = E[0, x] \quad \forall\, 0 \le x < W$$

- **Recurrence Transition ($1 \le y < H$)**:
  $$M[y, x] = E[y, x] + \min_{\substack{k \in \{-1, 0, 1\} \\ 0 \le x + k < W}} M[y - 1, x + k]$$

### 4.4 Predecessor Storage and Deterministic Tie-Breaking
In `algorithm/seam_finder.py`, `find_vertical_seam()` maintains a predecessor choice table $P[y, x] \in \{0, 1, 2\}$ (`dtype=np.int8`), encoding the step offset $k = P[y, x] - 1$:
- $P[y, x] = 0 \implies$ arrived from left-up diagonal $(y - 1, x - 1)$
- $P[y, x] = 1 \implies$ arrived from directly above $(y - 1, x)$
- $P[y, x] = 2 \implies$ arrived from right-up diagonal $(y - 1, x + 1)$

Boundary out-of-range predecessors ($x = 0$ left, $x = W - 1$ right) are handled using $+\infty$ sentinel entries at indices $0$ and $W + 1$ of a padded rolling 1D row buffer `prev_padded` of length $W + 2$.

**Deterministic Tie-Breaking**: When two or three candidate predecessors share the exact same minimum cumulative cost, `find_vertical_seam()` strictly prefers **left ($0$) > center ($1$) > right ($2$)** using strict `<` comparisons:
1. `ch = (center < left).view(np.int8)` (chooses `1` only if strictly smaller than `left`, otherwise `0`).
2. `ch[right < min_lc] = 2` (chooses `2` only if strictly smaller than `min(left, center)`).

Similarly, on the final row $H - 1$, `np.argmin` selects the leftmost column achieving the minimum cumulative energy.

### 4.5 Backtracking
1. Locate the minimum-cost column in the final row:
   $$\text{seam}[H - 1] = \arg\min_{0 \le x < W} M[H - 1, x]$$
2. Trace upward for $y = H - 1$ down to $1$:
   $$\text{seam}[y - 1] = \text{seam}[y] + P[y, \text{seam}[y]] - 1$$

### 4.6 Fast-Path Edge Cases & Input Validation
`find_vertical_seam()` validates that `energy_map` is a 2D non-empty numeric NumPy array containing finite, non-negative values (`energy_map >= 0.0`). Fast paths handle degenerate shapes:
- $H = 1$: returns `[argmin(energy_map[0, :])]`.
- $W = 1$: returns `np.zeros(H, dtype=np.int64)`.

### 4.7 Horizontal Seam Finding via Transposition
In `algorithm/seam_finder.py`, `find_horizontal_seam(energy_map)` does **not** duplicate the DP logic. Instead, it transposes the 2D energy map from shape `(H, W)` to a C-contiguous `(W, H)` array and delegates directly to `find_vertical_seam()`:

```python
return find_vertical_seam(np.ascontiguousarray(energy_map.T))
```

A vertical seam in $E^T$ of length $W$ maps row index $x \in [0, W - 1]$ to column index $y \in [0, H - 1]$ with $|y_x - y_{x-1}| \le 1$, which is identically a minimum-energy connected horizontal seam in $E$. Making the transposed view C-contiguous preserves row-wise cache locality during the DP loop.

---

## 5. Seam Removal

Seam removal is implemented in `algorithm/seam_removal.py` through `remove_vertical_seam()` and `remove_horizontal_seam()`.

### 5.1 Vertical Seam Removal
- **Input**: RGB `uint8` image of shape `(H, W, 3)` (with $W \ge 2$) and 1D integer seam array `seam` of shape `(H,)` satisfying $0 \le \text{seam}[y] < W$ and $|\text{seam}[y] - \text{seam}[y - 1]| \le 1$.
- **Operation**: Preallocates a new array `removed` of shape `(H, W - 1, 3)` (`dtype=uint8`). For each row $y \in \{0, \dots, H - 1\}$ with $c = \text{seam}[y]$:
  - Pixels to the left (`x < c`) keep their column positions: `removed[y, :c] = image[y, :c]`.
  - Pixels to the right (`x > c`) shift left by one column: `removed[y, c:] = image[y, c + 1:]`.
- **Dimension change**: `(H, W, 3)` $\rightarrow$ `(H, W - 1, 3)`. The input image is never mutated.

### 5.2 Horizontal Seam Removal
- **Input**: RGB `uint8` image of shape `(H, W, 3)` (with $H \ge 2$) and 1D integer seam array `seam` of shape `(W,)` satisfying $0 \le \text{seam}[x] < H$ and $|\text{seam}[x] - \text{seam}[x - 1]| \le 1$.
- **Operation**: Rather than transposing the 3D RGB image twice, `remove_horizontal_seam()` directly preallocates `removed` of shape `(H - 1, W, 3)` (`dtype=uint8`). For each column $x \in \{0, \dots, W - 1\}$ with $r = \text{seam}[x]$:
  - Pixels above (`y < r`) keep their row positions: `removed[:r, x, :] = image[:r, x, :]`.
  - Pixels below (`y > r`) shift up by one row: `removed[r:, x, :] = image[r + 1:, x, :]`.
- **Dimension change**: `(H, W, 3)` $\rightarrow$ `(H - 1, W, 3)`. The input image is never mutated.

---

## 6. Complete Seam Carving Pipeline

The iterative pipelines in `algorithm/pipeline.py` (`resize_width` and `resize_height`) and the unified orchestrator `algorithm/run.py` (`run_seam_carving`) execute the following end-to-end sequence:

1. **Image Loading & Validation**: `load_image()` reads the input file, applies EXIF orientation, converts to `(H, W, 3)` RGB `uint8`, and validates limits. `validate_dimensions()` ensures `1 <= target_width <= orig_width` and `1 <= target_height <= orig_height` (enlargement is rejected).
2. **Pre-Resizing Energy & Heatmaps**: Computes `orig_energy = compute_energy(image)`, normalizes once via `normalize_energy_map(orig_energy)`, and writes `energy_before.png` (grayscale) and `heatmap_before.png` (thermal by default).
3. **Axis Sequencing**:
   - **Stage A — Width Reduction (`resize_width`)**: Executed first if `target_width < orig_width`. Removes $K_v = W - W_{\text{target}}$ vertical seams iteratively.
   - **Stage B — Height Reduction (`resize_height`)**: Executed second on the width-resized intermediate image if `target_height < orig_height`. Removes $K_h = H - H_{\text{target}}$ horizontal seams iteratively.
   - *(If `target_width == orig_width` or `target_height == orig_height`, that stage is skipped; if both match, no seam carving occurs and a copy of the original image is returned.)*
4. **Per-Iteration Loop Inside Each Resize Stage**:
   In every iteration $i$:
   - Recompute the dual-gradient energy map `compute_energy(current_image)`.
   - Find the minimum-energy seam (`find_vertical_seam` or `find_horizontal_seam`).
   - Record the seam (when `return_seams=True` in `run_seam_carving`).
   - Remove the seam (`remove_vertical_seam` or `remove_horizontal_seam`), shrinking the active dimension by 1 pixel.
   - **Why energy is recalculated every iteration**: Removing a seam makes previously non-adjacent pixels immediate neighbors, altering local horizontal/vertical color differences along the carved boundary. Recomputing energy ensures each subsequent DP search reflects the true current image geometry.
5. **Seam Visualization Mapping**: Maps all recorded vertical and horizontal seams back to original `(H, W)` coordinates and saves `seam_vertical.png` and `seam_horizontal.png`.
6. **Post-Resizing Energy, Heatmaps & Output**: Verifies final shape `(target_height, target_width, 3)`, computes `final_energy = compute_energy(current_image)`, saves `energy_after.png` and `heatmap_after.png`, and saves the final image to `outputs/resized.png`.

---

## 7. Seam Visualization

### 7.1 Actual Removed Seams vs. Illustrative Paths
In early prototypes, seam visualization might only overlay the *first* seam computed on the original image, which does not represent all pixels removed during multi-seam resizing. The live implementation in `algorithm/run.py` and `algorithm/heatmap.py` records **every seam removed during resizing** (`return_seams=True`) and maps all of them back to the original image coordinate frame (`seam_visualization_mode = "all_mapped_to_original"`).

- When $K_v = 0$ (no vertical seams removed), `v_mask` is all `False`, so `seam_vertical.png` matches the original image with **zero phantom seams**.
- When $K_h = 0$ (no horizontal seams removed), `h_mask` is all `False`, so `seam_horizontal.png` matches the original image with **zero phantom seams**.

### 7.2 Mapping Vertical Seams Back to Original Coordinates
Each vertical seam $i \in \{0, \dots, K_v - 1\}$ is computed on an image of width $W - i$, after $i$ earlier vertical seams shifted columns leftward. `map_vertical_seams_to_original_mask(orig_height, orig_width, vertical_seams)` reconstructs the exact original column coordinates in reverse removal order:

- Initialize `orig_cols[i, y] = vertical_seams[i][y]` for $0 \le i < K_v$.
- Iterate backward from $i = K_v - 2$ down to $0$:
  For every later seam $m > i$ and row $y$:
  $$\text{if } \text{orig\_cols}[m, y] \ge \text{orig\_cols}[i, y]: \quad \text{orig\_cols}[m, y] \leftarrow \text{orig\_cols}[m, y] + 1$$
- Mark `v_mask[y, orig_cols[i, y]] = True` for all $i, y$.

Every row in `v_mask` contains exactly $K_v$ `True` entries, and the surviving pixels `image[~v_mask].reshape(H, W - K_v, 3)` equal the exact intermediate image after `resize_width()`.

### 7.3 Mapping Horizontal Seams Back to Original Coordinates
Because `resize_height()` runs *after* `resize_width()`, each horizontal seam $j \in \{0, \dots, K_h - 1\}$ has length $W' = W - K_v$ and row coordinates in $[0, H - j - 1]$:

1. `map_horizontal_seams_to_original_mask(orig_height, orig_width, v_mask, horizontal_seams)` first inverts the vertical row shifts backward from $j = K_h - 2$ down to $0$:
   $$\text{if } \text{orig\_rows}[m, x'] \ge \text{orig\_rows}[j, x']: \quad \text{orig\_rows}[m, x'] \leftarrow \text{orig\_rows}[m, x'] + 1$$
2. It then maps each intermediate column $x' \in [0, W' - 1]$ at original row $r = \text{orig\_rows}[j, x']$ to its original column using the surviving column indices `surviving_cols` extracted from `~v_mask`.
3. Finally, it marks `h_mask[orig_rows, orig_cols] = True`.

By construction, `v_mask` and `h_mask` are strictly disjoint (`v_mask & h_mask` is all `False`), and removing `v_mask | h_mask` leaves the exact $W' \cdot (H - K_h)$ pixels of the final resized image.

### 7.4 Overlay Rendering
`draw_seam_mask_overlay()` and `save_seam_mask_overlay()` alpha-blend the boolean seam mask onto a copy of the original RGB image using `color=(255, 0, 0)` (bright red) and `alpha=0.75`:

$$I_{\text{out}}[p] = \text{clip}\left(\text{round}\big((1 - \alpha) \cdot I[p] + \alpha \cdot C\big),\, 0,\, 255\right) \quad \forall\, p \text{ where mask}[p] = \text{True}$$

Using $\alpha = 0.75$ makes dense clusters of carved seams clearly visible while preserving underlying image brightness and details beneath the overlay.

---

## 8. Energy Maps and Heatmaps

Visualizations of the 2D numeric energy array are generated by `algorithm/heatmap.py`:

### 8.1 Min-Max Normalization
`normalize_energy_map(energy_map)` linearly scales numeric energy values into $[0.0, 1.0]$:

$$E_{\text{norm}}[y, x] = \begin{cases} 0.0 & \text{if } \max(E) \approx \min(E) \text{ (via } \texttt{np.isclose}\text{)} \\ \dfrac{E[y, x] - \min(E)}{\max(E) - \min(E)} & \text{otherwise} \end{cases}$$

The `np.isclose(max_val, min_val)` guard prevents division-by-zero on uniform/constant-color images.

### 8.2 Grayscale Energy Map (`energy_before.png`, `energy_after.png`)
With `colormap="grayscale"`, the normalized value is scaled to `[0, 255]` `uint8` (`clip(norm * 255.0, 0, 255)`) and replicated across R, G, and B channels into a `(H, W, 3)` array. Low energy renders dark/black; high-gradient edges render bright white.

### 8.3 Thermal Heatmap (`heatmap_before.png`, `heatmap_after.png`)
With `colormap="thermal"`, `run_seam_carving()` uses a pure-NumPy 5-anchor linear interpolation (`np.interp`) without matplotlib:

| Normalized Energy | Anchor RGB `[0, 1]` | Visual Color |
|---|---|---|
| `0.00` | `(0.0, 0.0, 0.1)` | Deep dark navy / black (lowest energy) |
| `0.25` | `(0.4, 0.0, 0.5)` | Violet / purple |
| `0.50` | `(0.9, 0.2, 0.1)` | Vibrant reddish-orange |
| `0.75` | `(1.0, 0.8, 0.0)` | Bright golden yellow |
| `1.00` | `(1.0, 1.0, 1.0)` | Pure white (maximum energy) |

### 8.4 Before and After Comparison
`algorithm/run.py` computes and saves both grayscale and thermal visualizations **before** carving (`orig_energy`, shape `(H, W, 3)`) and **after** carving (`final_energy`, shape `(target_height, target_width, 3)`). Comparing before vs. after shows that low-energy dark navy/purple background bands shrink while high-energy orange/yellow/white subject contours occupy a larger proportion of the resized frame.

---

## 9. Pseudocode

### 9.1 Energy Calculation (`compute_energy`)
```text
FUNCTION ComputeEnergy(image[0..H-1, 0..W-1, 0..2]):
    IF H == 1 AND W == 1:
        RETURN zeros(1, 1, float64)

    energy_sq <- zeros(H, W, work_dtype)   // float32 if uint8 input, else float64

    IF W > 1:
        IF W > 2:
            FOR y <- 0 TO H - 1, x <- 1 TO W - 2:
                energy_sq[y, x] <- sum_{c=0..2} (image[y, x+1, c] - image[y, x-1, c])^2
        FOR y <- 0 TO H - 1:
            energy_sq[y, 0]   <- 4 * sum_{c=0..2} (image[y, 1, c] - image[y, 0, c])^2
            energy_sq[y, W-1] <- 4 * sum_{c=0..2} (image[y, W-1, c] - image[y, W-2, c])^2

    IF H > 1:
        IF H > 2:
            FOR y <- 1 TO H - 2, x <- 0 TO W - 1:
                energy_sq[y, x] <- energy_sq[y, x] + sum_{c=0..2} (image[y+1, x, c] - image[y-1, x, c])^2
        FOR x <- 0 TO W - 1:
            energy_sq[0, x]   <- energy_sq[0, x]   + 4 * sum_{c=0..2} (image[1, x, c] - image[0, x, c])^2
            energy_sq[H-1, x] <- energy_sq[H-1, x] + 4 * sum_{c=0..2} (image[H-1, x, c] - image[H-2, x, c])^2

    RETURN sqrt(energy_sq) as float64
```

### 9.2 Vertical Seam Finding using Dynamic Programming (`find_vertical_seam`)
```text
FUNCTION FindVerticalSeam(E[0..H-1, 0..W-1]):
    IF H == 1: RETURN [argmin_{0 <= x < W} E[0, x]]
    IF W == 1: RETURN zeros(H, int64)

    P <- array(H, W, int8)
    prev_padded <- array(W + 2, float64)
    prev_padded[0]     <- +INFINITY
    prev_padded[W + 1] <- +INFINITY
    prev_padded[1..W]  <- E[0, 0..W-1]

    FOR y <- 1 TO H - 1:
        FOR x <- 0 TO W - 1:
            left   <- prev_padded[x]
            center <- prev_padded[x + 1]
            right  <- prev_padded[x + 2]

            // Deterministic tie-breaking: left (0) > center (1) > right (2)
            min_lc <- min(left, center)
            min_all <- min(min_lc, right)
            choice <- 0
            IF center < left:   choice <- 1
            IF right < min_lc:  choice <- 2

            P[y, x] <- choice
            curr_row[x] <- E[y, x] + min_all
        prev_padded[1..W] <- curr_row[0..W-1]

    seam <- array(H, int64)
    seam[H - 1] <- argmin_{0 <= x < W} prev_padded[1 + x]
    FOR y <- H - 1 DOWNTO 1:
        seam[y - 1] <- seam[y] + P[y, seam[y]] - 1

    RETURN seam
```

### 9.3 Horizontal Seam Finding (`find_horizontal_seam`)
```text
FUNCTION FindHorizontalSeam(E[0..H-1, 0..W-1]):
    E_T <- contiguous_transpose(E)    // shape (W, H)
    RETURN FindVerticalSeam(E_T)
```

### 9.4 Vertical Seam Removal (`remove_vertical_seam`)
```text
FUNCTION RemoveVerticalSeam(image[0..H-1, 0..W-1, 0..2], seam[0..H-1]):
    // Validate W >= 2, seam bounds, and |seam[y] - seam[y-1]| <= 1
    removed <- array(H, W - 1, 3, uint8)
    FOR y <- 0 TO H - 1:
        c <- seam[y]
        removed[y, 0..c-1, :]   <- image[y, 0..c-1, :]
        removed[y, c..W-2, :]   <- image[y, c+1..W-1, :]
    RETURN removed
```

### 9.5 Horizontal Seam Removal (`remove_horizontal_seam`)
```text
FUNCTION RemoveHorizontalSeam(image[0..H-1, 0..W-1, 0..2], seam[0..W-1]):
    // Validate H >= 2, seam bounds, and |seam[x] - seam[x-1]| <= 1
    removed <- array(H - 1, W, 3, uint8)
    FOR x <- 0 TO W - 1:
        r <- seam[x]
        removed[0..r-1, x, :]   <- image[0..r-1, x, :]
        removed[r..H-2, x, :]   <- image[r+1..H-1, x, :]
    RETURN removed
```

### 9.6 Complete Seam Carving Pipeline (`run_seam_carving`)
```text
FUNCTION RunSeamCarving(input_path, target_w, target_h, output_dir, colormap):
    image <- LoadImage(input_path)                     // RGB uint8, shape (H, W, 3)
    ValidateDimensions(W, H, target_w, target_h)       // 1 <= target <= original

    orig_energy <- ComputeEnergy(image)
    orig_norm   <- NormalizeEnergyMap(orig_energy)
    SaveHeatmap(orig_energy, "energy_before.png",  "grayscale", orig_norm)
    SaveHeatmap(orig_energy, "heatmap_before.png", colormap,    orig_norm)

    current <- image
    vertical_seams   <- []
    horizontal_seams <- []

    // Stage 1: Width reduction
    FOR i <- 1 TO (W - target_w):
        E <- ComputeEnergy(current)
        s <- FindVerticalSeam(E)
        APPEND s TO vertical_seams
        current <- RemoveVerticalSeam(current, s)

    // Stage 2: Height reduction
    FOR j <- 1 TO (H - target_h):
        E <- ComputeEnergy(current)
        s <- FindHorizontalSeam(E)
        APPEND s TO horizontal_seams
        current <- RemoveHorizontalSeam(current, s)

    // Stage 3: Seam visualizations mapped to original coordinates
    v_mask <- MapVerticalSeamsToOriginalMask(H, W, vertical_seams)
    h_mask <- MapHorizontalSeamsToOriginalMask(H, W, v_mask, horizontal_seams)
    SaveSeamMaskOverlay(image, v_mask, "seam_vertical.png",   color=(255,0,0), alpha=0.75)
    SaveSeamMaskOverlay(image, h_mask, "seam_horizontal.png", color=(255,0,0), alpha=0.75)

    // Stage 4: Final energy, heatmaps, and resized image
    final_energy <- ComputeEnergy(current)
    final_norm   <- NormalizeEnergyMap(final_energy)
    SaveHeatmap(final_energy, "energy_after.png",  "grayscale", final_norm)
    SaveHeatmap(final_energy, "heatmap_after.png", colormap,    final_norm)
    SaveImage(current, "resized.png")
```

---

## 10. Time Complexity Analysis

Let:
- $H$ = initial image height (pixels)
- $W$ = initial image width (pixels)
- $K_v = W - W_{\text{target}}$ = number of vertical seams removed ($0 \le K_v < W$)
- $K_h = H - H_{\text{target}}$ = number of horizontal seams removed ($0 \le K_h < H$)
- $W' = W - K_v = W_{\text{target}}$ = width after vertical seam removal
- $H' = H - K_h = H_{\text{target}}$ = final height

### 10.1 Single-Iteration Operation Costs at Current Dimensions $(h, w)$
1. **Energy Calculation (`compute_energy`)**:
   Performs a constant number of vectorized element-wise subtractions, squarings, additions, and one square root over the $(h, w, 3)$ array and its 4 boundary vectors:
   $$T_{\text{energy}}(h, w) = \Theta(h \cdot w)$$
2. **DP Seam Finding (`find_vertical_seam` / `find_horizontal_seam`)**:
   - Forward DP pass executes $h - 1$ row iterations, each performing vectorized comparisons and additions across $w$ columns: $\Theta(h \cdot w)$.
   - Bottom-row minimum scan (`np.argmin`): $\Theta(w)$.
   - Backtracking loop executes $h - 1$ $O(1)$ predecessor lookups: $\Theta(h)$.
   - For `find_horizontal_seam`, creating `np.ascontiguousarray(energy_map.T)` takes $\Theta(h \cdot w)$, and the transposed DP pass takes $\Theta(w \cdot h)$.
   $$T_{\text{DP}}(h, w) = \Theta(h \cdot w)$$
3. **Seam Backtracking**:
   $h - 1$ steps for vertical seams ($\Theta(h)$) or $w - 1$ steps for horizontal seams ($\Theta(w)$).
4. **Seam Removal (`remove_vertical_seam` / `remove_horizontal_seam`)**:
   - Validation checks ($O(h)$ or $O(w)$) plus copying $(h \cdot (w - 1) \cdot 3)$ bytes (vertical) or $((h - 1) \cdot w \cdot 3)$ bytes (horizontal):
   $$T_{\text{remove}}(h, w) = \Theta(h \cdot w)$$

Thus, one complete seam carving iteration at dimensions $(h, w)$ takes:
$$T_{\text{step}}(h, w) = \Theta(h \cdot w)$$

### 10.2 Total Resizing Process (Accounting for Shrinking Dimensions)

**Vertical Seam Carving ($K_v$ iterations)** — height stays $H$, while width shrinks from $W$ down to $W - K_v + 1$:

$$T_{\text{vertical}} = \sum_{i=0}^{K_v - 1} \Theta\big(H \cdot (W - i)\big) = \Theta\!\left(H \sum_{i=0}^{K_v - 1} (W - i)\right) = \Theta\!\left(H \cdot K_v \left(W - \frac{K_v - 1}{2}\right)\right)$$

For small-to-moderate reductions ($K_v \ll W$), $W - \frac{K_v - 1}{2} \approx W$, giving $O(H \cdot K_v \cdot W)$. Even in the worst case ($K_v \to W$), the average width per iteration is $\approx W/2$, so the exact bound remains $\Theta(H \cdot K_v \cdot W)$ (bounded above by $O(H \cdot W^2)$).

**Horizontal Seam Carving ($K_h$ iterations)** — width is now fixed at $W' = W - K_v$, while height shrinks from $H$ down to $H - K_h + 1$:

$$T_{\text{horizontal}} = \sum_{j=0}^{K_h - 1} \Theta\big((H - j) \cdot W'\big) = \Theta\!\left(W' \cdot K_h \left(H - \frac{K_h - 1}{2}\right)\right) = \Theta(W' \cdot K_h \cdot H)$$

### 10.3 Auxiliary Pipeline Overhead (Visualizations & I/O)
- Before/after energy + heatmap generation (`compute_energy`, `normalize_energy_map`, `create_heatmap`, PNG encoding): $\Theta(H \cdot W + H' \cdot W')$.
- Seam coordinate inversion (`map_vertical_seams_to_original_mask` and `map_horizontal_seams_to_original_mask`): the backward offset-update loops update $(K_v - 1 - i)$ rows of length $H$ and $(K_h - 1 - j)$ rows of length $W'$, taking $\Theta(K_v^2 H + K_h^2 W' + H W)$ time.

### 10.4 Overall End-to-End Time Complexity
$$T_{\text{total}} = \Theta\!\left(H \cdot K_v \left(W - \frac{K_v - 1}{2}\right) + W' \cdot K_h \left(H - \frac{K_h - 1}{2}\right) + K_v^2 H + K_h^2 W' + H W\right)$$
In standard asymptotic notation for typical reductions:
$$T_{\text{total}} = O(H \cdot K_v \cdot W + W' \cdot K_h \cdot H)$$

---

## 11. Space Complexity Analysis

It is important to distinguish **rolling DP cost storage**, **total auxiliary algorithm space**, and **total pipeline memory including visualizations**.

### 11.1 Per-Component Memory Breakdown (at Dimensions $H \times W$)

1. **Image Representation (`uint8` RGB)**:
   - Original/current array `(H, W, 3)` `uint8`: $3 H W$ bytes.
2. **Energy Matrix (`compute_energy`)**:
   - Output energy map `(H, W)` `float64`: $8 H W$ bytes.
   - Temporary working arrays for `uint8` input: `arr` `(H, W, 3)` `float32` ($12 H W$ bytes), `energy_sq` `(H, W)` `float32` ($4 H W$ bytes), and one slice difference buffer `dx_in` or `dy_in` `(H, W-2, 3)` `float32` ($\approx 12 H W$ bytes, with `dx_in` explicitly deleted before `dy_in` is allocated).
   - No `(H + 2, W + 2, 3)` `float64` padded array is allocated.
3. **Dynamic Programming Buffers (`find_vertical_seam`)**:
   - **Rolling DP row buffers**: `prev_padded` of length $W + 2$, plus `min_lc`, `min_all`, and `curr_row` of length $W$ (all `float64`). Together, these occupy only **$8(4W + 2) = O(W)$ bytes**, fitting in L1 CPU cache and eliminating a full `(H, W)` `float64` cumulative energy table ($8 H W$ bytes).
   - **Predecessor table `predecessors`**: Shape `(H, W)` with `dtype=np.int8` ($1 \cdot H W$ bytes, storing choice $\in \{0, 1, 2\}$ instead of `int64` column indices which would require $8 H W$ bytes).
   - **Note on `find_horizontal_seam`**: Allocates `np.ascontiguousarray(energy_map.T)` of shape `(W, H)` `float64` ($8 H W$ bytes), rolling row buffers of size $O(H)$, and `predecessors` of shape `(W, H)` `int8` ($1 \cdot H W$ bytes).
4. **Seam Arrays**:
   - Single seam: `(H,)` or `(W,)` `int64` — $8H$ or $8W$ bytes ($O(\max(H, W))$).
   - Recorded seam history in `run_seam_carving()` (`return_seams=True`): $K_v$ vertical seams ($8 K_v H$ bytes) and $K_h$ horizontal seams ($8 K_h W'$ bytes).
5. **Seam Removal (`remove_vertical_seam` / `remove_horizontal_seam`)**:
   - Allocates only the output buffer `(H, W - 1, 3)` or `(H - 1, W, 3)` `uint8` ($\approx 3 H W$ bytes) without an intermediate `(H, W)` boolean mask.
6. **Visualization Masks & Overlays (`heatmap.py` / `run.py`)**:
   - Boolean masks `v_mask` and `h_mask` of shape `(H, W)` `bool`: $1 H W$ byte each.
   - Coordinate-mapping arrays `orig_cols` `(K_v, H)` `int32` ($4 K_v H$ bytes) and `orig_rows` `(K_h, W')` `int32` ($4 K_h W'$ bytes).
   - Rendered RGB overlays/heatmaps: `(H, W, 3)` `uint8` ($3 H W$ bytes) for before-images and `(H', W', 3)` `uint8` for after-images.

### 11.2 Auxiliary vs. Total Image-Processing Space
- **DP Cumulative-Cost Buffer Space**: **$O(W)$** for vertical seams (and **$O(H)$** for horizontal seams) due to rolling 1D row buffers.
- **Core Seam-Finding Auxiliary Space**: **$\Theta(H \cdot W)$**, dominated by the `int8` predecessor table ($1$ byte/pixel, down from $16$ bytes/pixel for full `float64` $M$ + `int64` $P$).
- **Total Pipeline Memory**: **$\Theta(H \cdot W + K_v \cdot H + K_h \cdot W')$**, bounded by $O(H \cdot W)$ since $K_v < W$ and $K_h < H$ (recording all seams uses at most $O(H \cdot W)$ total memory).

---

## 12. Optimization Techniques

The current implementation incorporates eight concrete performance and memory optimizations verified in the source code:

1. **Float32 Squared-Gradient Accumulation for `uint8` Images (`algorithm/energy.py`)**:
   - *Problem addressed*: Computing squared differences in `float64` doubles memory bandwidth and cache footprint.
   - *Optimization*: For `uint8` inputs, pixel differences lie in $[-255, 255]$ ($[-510, 510]$ at extrapolated borders), so summed squared differences never exceed $6 \times 510^2 = 1{,}560{,}600 < 2^{24}$ (the exact integer precision limit of IEEE-754 `float32`). `compute_energy()` accumulates `energy_sq` in `float32` and converts to `float64` only at the final `np.sqrt(..., dtype=np.float64)`.
2. **Pad-Free Gradient Calculation (`algorithm/energy.py`)**:
   - *Problem addressed*: Allocating an `(H + 2, W + 2, 3)` `float64` padded array and using `np.einsum` adds large allocation and copy overhead on every seam iteration.
   - *Optimization*: Computes interior central differences directly via slice views (`arr[:, 2:, :] - arr[:, :-2, :]` and `arr[2:, :, :] - arr[:-2, :, :]`), evaluates the four 1D border rows/columns explicitly, and frees `dx_in` before allocating `dy_in`.
3. **Rolling DP Row Buffers (`algorithm/seam_finder.py`)**:
   - *Problem addressed*: Storing the full `(H, W)` `float64` cumulative energy matrix $M$ wastes memory ($8 H W$ bytes) and causes CPU cache misses.
   - *Optimization*: Uses four preallocated 1D `float64` arrays (`prev_padded` with $+\infty$ sentinels at ends, `min_lc`, `min_all`, `curr_row`) so the active DP state stays in L1 CPU cache. `predecessors` uses `np.int8` (1 byte/pixel) instead of `np.int64` (8 bytes/pixel).
4. **Single-Pass Minimum Selection with Deterministic Tie-Breaking (`algorithm/seam_finder.py`)**:
   - *Problem addressed*: Stacking `(3, W)` arrays and running `np.argmin(..., axis=0)` per row allocates temporary buffers and incurs multi-pass indexing overhead.
   - *Optimization*: Computes row minima in-place via two `np.minimum(..., out=...)` calls and builds the `int8` predecessor choice vector in two boolean masks (`(center < left).view(np.int8)` and `ch[right < min_lc] = 2`), preserving exact left > center > right tie-breaking.
5. **Reusing Normalized Energy Values (`algorithm/heatmap.py`, `algorithm/run.py`)**:
   - *Problem addressed*: Generating both grayscale (`energy_before`/`after`) and thermal (`heatmap_before`/`after`) visualizations from the same energy map previously computed min/max and normalized the array twice.
   - *Optimization*: `run.py` calls `normalize_energy_map()` once for `orig_energy` (and once for `final_energy`) and passes `normalized=...` to both `save_heatmap()` calls.
6. **Preallocated Visualization and Removal Buffers (`algorithm/heatmap.py`, `algorithm/seam_removal.py`)**:
   - *Problem addressed*: `np.stack`/`np.dstack` in colormapping and boolean-mask indexing or double spatial transpositions in seam removal allocate extra temporary arrays.
   - *Optimization*: `_apply_colormap()` preallocates `out = np.empty(..., dtype=np.uint8)` and populates channels directly; `remove_vertical_seam()` and `remove_horizontal_seam()` preallocate `removed = np.empty(..., dtype=image.dtype)` and copy contiguous row or column segments directly without boolean masks or image transpositions. Additionally, `find_horizontal_seam()` passes `np.ascontiguousarray(energy_map.T)` so row-wise DP iterations read sequential memory.
7. **Lossless PNG Compression Optimization (`algorithm/image_io.py`)**:
   - *Problem addressed*: Pillow's default PNG compression level slows down saving 7 output PNGs per run.
   - *Optimization*: `save_image()` writes PNGs with `compress_level=1`, producing bit-identical lossless pixel data at substantially faster encoding speed.
8. **Avoiding Redundant Image Copies (`algorithm/image_io.py`, `algorithm/energy.py`, `algorithm/seam_finder.py`, `algorithm/run.py`)**:
   - *Problem addressed*: Unnecessary `.copy()` or `astype(..., copy=True)` calls duplicate multi-megabyte buffers.
   - *Optimization*: `load_image()` uses `np.array(img, dtype=np.uint8)` directly for RGB images; `compute_energy()` and `find_vertical_seam()` use `astype(..., copy=False)` when the input already matches the target dtype; `run_seam_carving()` passes `image` directly to `resize_width()`/`resize_height()`, which make a single working copy internally only when seams are actually removed.

---

## 13. Algorithm Limitations

1. **Gradient Energy Is Not Semantic Awareness**: Dual-gradient energy measures local RGB intensity change, not semantic importance. Smooth regions inside an important foreground subject (e.g., uniform skin, monochrome clothing, smooth car body) have low energy and can be carved, while noisy textures (trees, grass, water ripples) have high energy and resist carving.
2. **Faces and Structured Objects Can Distort**: Because no face detection, saliency model, or user protection mask is used, human faces, straight architectural lines, and geometric shapes can become warped if seams pass across them.
3. **Quality Degradation at High Reduction Percentages**: Once low-energy background pixels are exhausted, subsequent seams are forced through high-energy foreground edges, leading to noticeable tearing, jagged lines, or squashed subjects.
4. **Sequential Greedy Seam Removal**: Each iteration greedily removes the single lowest-energy seam at the current step and does not globally optimize the joint removal of $K$ seams, nor does it optimize the interleaving order of vertical vs. horizontal seams (the implementation always carves all vertical seams first, then all horizontal seams).
5. **No Enlargement (Seam Insertion)**: Target dimensions exceeding original width or height are explicitly rejected (`Enlargement is not supported`).
6. **Memory & Runtime Scaling on Very Large Images**: Although capped at 10,000 px / 50 MP (`image_io.py`) and 10 MB upload (`uploadMiddleware.js`), removing hundreds of seams from multi-megapixel images remains $O(H \cdot K_v \cdot W + W' \cdot K_h \cdot H)$ in Python/NumPy.

---

## 14. Testing and Correctness

The Python algorithm suite in `algorithm/tests/` uses Python's `unittest` framework (runnable via `python -m unittest discover -s algorithm/tests` or `python -m pytest`) and currently comprises **177 automated tests across 9 modules**, all passing:

| Test Module | Tests | Validated Scope |
|---|---|---|
| `test_energy.py` | 14 | Output shape/dtype, finiteness & non-negativity, constant images, step edges, linear-gradient boundary consistency, sharp borders, heatmap colormaps, constant-map normalization, input validation, immutability |
| `test_seam_finder.py` | 20 | Hand-calculated optimal seams, zigzag paths, left/right boundary predecessors, 1-row and 1-column maps, deterministic uniform-map tie-breaking, tall/wide maps, invalid inputs/NaNs/negatives, connectivity invariants, **exhaustive brute-force optimality checks** on small/random grids, horizontal seam finding |
| `test_seam_removal.py` | 35 | Exact pixel correspondence, `(H, W-1, 3)` and `(H-1, W, 3)` output shapes, `uint8` preservation, boundary seams, 1-row/1-column edge cases, rejection of disconnected/out-of-bounds/float/bool seams, immutability on success & failure, end-to-end integration |
| `test_pipeline.py` | 31 | Single/multi-seam/target-1 shrinking for both `resize_width` and `resize_height`, identity copy behavior, rejection of 0/negative/enlargement/float/bool targets, `unittest.mock.patch` verification that `compute_energy` and `find_*_seam` are recalculated on every shrinking step, feature preservation |
| `test_image_io.py` | 20 | PNG/JPEG loading and lossless PNG round-trip, RGBA and grayscale conversion to RGB, EXIF orientations 1–8, metadata extraction, missing/corrupted/unsupported file errors, 10,000 px / 50 MP dimension limit checks |
| `test_run.py` | 29 | Generation and dimensions of all 7 output files, before/after energy state matching, width-only/height-only/both/identity runs, stale file overwriting, extensionless input resolution, thermal/grayscale colormaps, CLI argument parsing and exit codes (`0`, `1`, `2`), seam count reporting |
| `test_milestone4a_e2e.py` | 14 | End-to-end regression coverage for EXIF orientation 1–8 photographs, linear-gradient boundary consistency, seam direction reporting, and output timestamp freshness |
| `test_milestone4d_viz.py` | 8 | Exact match between inverse seam mapping (`map_*_seams_to_original_mask`) and an independent forward `(y, x)` pixel-tracking reference, disjointness of `v_mask` & `h_mask`, pixel conservation, zero phantom seams on single-axis/identity runs, bit-for-bit equivalence of `resized.png` with `resize_width`/`resize_height`, alpha-overlay detail preservation |
| `test_benchmark.py` | 6 | Reproducible synthetic image generation, single benchmark metrics, 3-tier suite progression, ASCII table formatting, CLI execution |

---

## 15. Performance Evaluation

### 15.1 Benchmark Methodology
Performance is measured using `algorithm/benchmark.py`, which isolates image loading and array copying (`setup_time_sec`) from the core iterative DP seam carving execution (`carving_time_sec`) using `time.perf_counter()`. Synthetic reproducible test images (`generate_benchmark_image`) combine smooth RGB gradients, a high-contrast central feature box, and low-amplitude texture noise across three proportional reduction tiers (~3%, ~11%, and ~22% pixel reduction).

### 15.2 Verified Milestone 4E Benchmark Results
In Milestone 4E, paired before/after optimization benchmarks across four image resolutions (proportional multi-seam reductions) recorded the following wall-clock carving times:

| Image dimensions | Baseline | Optimized | Improvement |
|---|---:|---:|---:|
| 200 × 150 | 0.142 s | 0.104 s | 27.0% |
| 400 × 300 | 0.947 s | 0.544 s | 42.6% |
| 640 × 480 | 2.881 s | 1.479 s | 48.7% |
| 800 × 600 | 4.519 s | 2.437 s | 46.1% |

An earlier paired benchmark run across the same optimization set also observed an average speedup of approximately **45.8%** (compared with the repeated per-resolution measurements in the table above, which range from **27.0%** at 200 × 150 up to **48.7%** at 640 × 480).

*Note*: These measurements reflect controlled paired runs on the Milestone 4E test environment and workload; actual execution times vary with CPU hardware, Python/NumPy build, image resolution, and the number of vertical and horizontal seams removed ($K_v, K_h$). They should be interpreted as empirical evaluation results rather than universal runtime guarantees.

---

## 16. Conclusion

The **Image Seam Carving Optimizer** demonstrates how Dynamic Programming solves a combinatorial image-retouching problem efficiently and deterministically. By pairing a boundary-consistent dual-gradient energy function with rolling-buffer DP seam selection, non-mutating slice-based seam removal, exact original-coordinate seam mask mapping, and targeted NumPy memory/cache optimizations, the project achieves both algorithmic clarity and practical runtime performance, backed by a comprehensive web interface and 177 automated Python tests.
