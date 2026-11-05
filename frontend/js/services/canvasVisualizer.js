/**
 * Client-side Canvas Visualization Engine
 *
 * Generates illustrative image processing visualizations directly in the browser:
 * 1. Dual-gradient Energy Map (grayscale)
 * 2. Thermal Energy Heatmap Before
 * 3. Thermal Energy Heatmap After (scaled to target dimensions)
 * 4. Dynamic Minimum Seam Overlays (vibrant red paths over the image)
 * 5. Resized image preview scaled to target dimensions
 *
 * All operations are illustrative mock visualizations and run purely in the browser.
 */

/**
 * Loads an HTMLImageElement from a URL or object URL.
 * @param {string} src
 * @returns {Promise<HTMLImageElement>}
 */
export function loadImageElement(src) {
  return new Promise((resolve, reject) => {
    const img = new Image();
    img.crossOrigin = 'anonymous';
    img.onload = () => resolve(img);
    img.onerror = (err) => reject(new Error('Failed to load image into canvas: ' + err));
    img.src = src;
  });
}

/**
 * Maps a normalized energy value (0.0 to 1.0) to an RGB thermal colormap (Jet / Turbo style).
 * @param {number} t - Normalized value between 0 and 1
 * @returns {[number, number, number]} [r, g, b]
 */
function energyToHeatmapRGB(t) {
  // Clamp t
  const clamped = Math.max(0, Math.min(1, t));

  // Multi-stop colormap:
  // 0.00: Deep Navy/Black (15, 23, 42)
  // 0.25: Deep Blue (30, 64, 175)
  // 0.45: Cyan/Teal (20, 184, 166)
  // 0.65: Bright Green (74, 222, 128)
  // 0.85: Yellow/Orange (250, 204, 21)
  // 1.00: Vibrant Red (239, 68, 68)

  let r, g, b;
  if (clamped < 0.2) {
    const f = clamped / 0.2;
    r = Math.round(10 + f * 20);
    g = Math.round(20 + f * 50);
    b = Math.round(60 + f * 140);
  } else if (clamped < 0.4) {
    const f = (clamped - 0.2) / 0.2;
    r = Math.round(30 + f * 10);
    g = Math.round(70 + f * 110);
    b = Math.round(200 - f * 40);
  } else if (clamped < 0.65) {
    const f = (clamped - 0.4) / 0.25;
    r = Math.round(40 + f * 150);
    g = Math.round(180 + f * 30);
    b = Math.round(160 - f * 140);
  } else if (clamped < 0.85) {
    const f = (clamped - 0.65) / 0.2;
    r = Math.round(190 + f * 60);
    g = Math.round(210 - f * 60);
    b = Math.round(20 - f * 10);
  } else {
    const f = (clamped - 0.85) / 0.15;
    r = Math.round(250 + f * 5);
    g = Math.round(150 - f * 110);
    b = Math.round(10 - f * 5);
  }

  return [Math.min(255, r), Math.min(255, g), Math.min(255, b)];
}

/**
 * Computes dual-gradient energy matrix for an ImageData.
 * @param {ImageData} imageData
 * @returns {{ energy: Float32Array, maxEnergy: number }}
 */
function computeEnergyMatrix(imageData) {
  const { width, height, data } = imageData;
  const energy = new Float32Array(width * height);
  let maxEnergy = 1;

  for (let y = 0; y < height; y++) {
    const yPrev = y > 0 ? y - 1 : 0;
    const yNext = y < height - 1 ? y + 1 : height - 1;

    for (let x = 0; x < width; x++) {
      const xPrev = x > 0 ? x - 1 : 0;
      const xNext = x < width - 1 ? x + 1 : width - 1;

      // Horizontal difference
      const idxLeft = (y * width + xPrev) * 4;
      const idxRight = (y * width + xNext) * 4;
      const rx = data[idxRight] - data[idxLeft];
      const gx = data[idxRight + 1] - data[idxLeft + 1];
      const bx = data[idxRight + 2] - data[idxLeft + 2];
      const dx2 = rx * rx + gx * gx + bx * bx;

      // Vertical difference
      const idxTop = (yPrev * width + x) * 4;
      const idxBottom = (yNext * width + x) * 4;
      const ry = data[idxBottom] - data[idxTop];
      const gy = data[idxBottom + 1] - data[idxTop + 1];
      const by = data[idxBottom + 2] - data[idxTop + 2];
      const dy2 = ry * ry + gy * gy + by * by;

      const e = Math.sqrt(dx2 + dy2);
      energy[y * width + x] = e;
      if (e > maxEnergy) maxEnergy = e;
    }
  }

  return { energy, maxEnergy };
}

/**
 * Generates the Grayscale Energy Map data URL.
 */
export async function generateEnergyMap(imageElement) {
  const canvas = document.createElement('canvas');
  // Scale down slightly if massive for fast client rendering
  const maxDim = 800;
  let w = imageElement.naturalWidth || imageElement.width;
  let h = imageElement.naturalHeight || imageElement.height;
  if (w > maxDim || h > maxDim) {
    const scale = Math.min(maxDim / w, maxDim / h);
    w = Math.round(w * scale);
    h = Math.round(h * scale);
  }

  canvas.width = w;
  canvas.height = h;
  const ctx = canvas.getContext('2d');
  ctx.drawImage(imageElement, 0, 0, w, h);

  const imgData = ctx.getImageData(0, 0, w, h);
  const { energy, maxEnergy } = computeEnergyMatrix(imgData);

  const outData = ctx.createImageData(w, h);
  for (let i = 0; i < energy.length; i++) {
    // Non-linear perceptual scaling
    const normalized = Math.pow(energy[i] / maxEnergy, 0.65);
    const val = Math.min(255, Math.round(normalized * 255));
    const idx = i * 4;
    outData.data[idx] = val;
    outData.data[idx + 1] = val;
    outData.data[idx + 2] = val;
    outData.data[idx + 3] = 255;
  }

  ctx.putImageData(outData, 0, 0);
  return canvas.toDataURL('image/png');
}

/**
 * Generates the Heatmap data URL (Before or After).
 */
export async function generateHeatmap(imageElement, targetWidth, targetHeight) {
  const canvas = document.createElement('canvas');
  let w = targetWidth || imageElement.naturalWidth || imageElement.width;
  let h = targetHeight || imageElement.naturalHeight || imageElement.height;

  // Keep responsive resolution
  const maxDim = 800;
  if (w > maxDim || h > maxDim) {
    const scale = Math.min(maxDim / w, maxDim / h);
    w = Math.round(w * scale);
    h = Math.round(h * scale);
  }

  canvas.width = w;
  canvas.height = h;
  const ctx = canvas.getContext('2d');
  ctx.drawImage(imageElement, 0, 0, w, h);

  const imgData = ctx.getImageData(0, 0, w, h);
  const { energy, maxEnergy } = computeEnergyMatrix(imgData);

  const outData = ctx.createImageData(w, h);
  for (let i = 0; i < energy.length; i++) {
    const normalized = Math.pow(energy[i] / maxEnergy, 0.75);
    const [r, g, b] = energyToHeatmapRGB(normalized);
    const idx = i * 4;
    outData.data[idx] = r;
    outData.data[idx + 1] = g;
    outData.data[idx + 2] = b;
    outData.data[idx + 3] = 255;
  }

  ctx.putImageData(outData, 0, 0);
  return canvas.toDataURL('image/png');
}

/**
 * Generates the Seam Visualization data URL showing highlighted red seam paths.
 */
export async function generateSeamOverlay(imageElement, numVerticalSeams = 18, numHorizontalSeams = 10) {
  const canvas = document.createElement('canvas');
  let w = imageElement.naturalWidth || imageElement.width;
  let h = imageElement.naturalHeight || imageElement.height;

  const maxDim = 800;
  if (w > maxDim || h > maxDim) {
    const scale = Math.min(maxDim / w, maxDim / h);
    w = Math.round(w * scale);
    h = Math.round(h * scale);
  }

  canvas.width = w;
  canvas.height = h;
  const ctx = canvas.getContext('2d');
  ctx.drawImage(imageElement, 0, 0, w, h);

  // Compute energy to guide low-energy seam paths
  const imgData = ctx.getImageData(0, 0, w, h);
  const { energy } = computeEnergyMatrix(imgData);

  // Draw vertical seams in distinctive red
  ctx.lineWidth = Math.max(1.5, Math.round(w / 400));
  ctx.strokeStyle = '#EF4444'; // Red-500
  ctx.shadowColor = 'rgba(239, 68, 68, 0.5)';
  ctx.shadowBlur = 1;

  // Trace plausible low-energy vertical seam curves
  const vCount = Math.min(25, Math.max(6, Math.round(numVerticalSeams / 4)));
  const stepX = w / (vCount + 1);

  for (let s = 1; s <= vCount; s++) {
    ctx.beginPath();
    let currentX = Math.round(s * stepX + (Math.sin(s * 1.5) * stepX * 0.2));
    ctx.moveTo(currentX, 0);

    for (let y = 1; y < h; y++) {
      // Find lowest energy neighbor (x-1, x, x+1)
      let bestX = currentX;
      let minE = Infinity;

      for (let dx = -1; dx <= 1; dx++) {
        const candidateX = currentX + dx;
        if (candidateX >= 0 && candidateX < w) {
          const e = energy[y * w + candidateX];
          // Slight regularizing bias to avoid wild wandering
          const bias = Math.abs(candidateX - (s * stepX)) * 0.1;
          if (e + bias < minE) {
            minE = e + bias;
            bestX = candidateX;
          }
        }
      }

      currentX = bestX;
      ctx.lineTo(currentX, y);
    }
    ctx.stroke();
  }

  // Trace horizontal seams if requested
  const hCount = Math.min(15, Math.max(3, Math.round(numHorizontalSeams / 4)));
  if (hCount > 0) {
    const stepY = h / (hCount + 1);
    for (let s = 1; s <= hCount; s++) {
      ctx.beginPath();
      let currentY = Math.round(s * stepY);
      ctx.moveTo(0, currentY);

      for (let x = 1; x < w; x++) {
        let bestY = currentY;
        let minE = Infinity;
        for (let dy = -1; dy <= 1; dy++) {
          const candidateY = currentY + dy;
          if (candidateY >= 0 && candidateY < h) {
            const e = energy[candidateY * w + x];
            if (e < minE) {
              minE = e;
              bestY = candidateY;
            }
          }
        }
        currentY = bestY;
        ctx.lineTo(x, currentY);
      }
      ctx.stroke();
    }
  }

  return canvas.toDataURL('image/png');
}

/**
 * Generates the Resized Image preview scaled to target dimensions.
 */
export async function generateResizedPreview(imageElement, targetWidth, targetHeight) {
  const canvas = document.createElement('canvas');
  canvas.width = targetWidth;
  canvas.height = targetHeight;
  const ctx = canvas.getContext('2d');

  // Use crisp, high quality bicubic interpolation
  ctx.imageSmoothingEnabled = true;
  ctx.imageSmoothingQuality = 'high';

  ctx.drawImage(imageElement, 0, 0, targetWidth, targetHeight);
  return canvas.toDataURL('image/png');
}
