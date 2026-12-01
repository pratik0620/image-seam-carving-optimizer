/**
 * API Service
 *
 * Handles HTTP communication with the backend Express endpoints:
 * - POST /api/upload: Uploads image file via multipart FormData.
 * - POST /api/resize: Triggers content-aware image resizing using Python seam carving.
 *
 * Prevents stale browser caching of fixed output filenames by appending
 * cache-busting timestamps to generated URLs.
 */

export class ApiError extends Error {
  constructor(message, status = 500, data = null) {
    super(message);
    this.name = 'ApiError';
    this.status = status;
    this.data = data;
  }
}

/**
 * Upload an image file to the backend.
 *
 * @param {File|Blob} file - Image file to upload.
 * @param {string} [filename] - Optional filename if file is a Blob.
 * @returns {Promise<Object>} Upload metadata and accessible image URL.
 */
export async function uploadImage(file, filename) {
  if (!file) {
    throw new ApiError('Please select an image file to upload.', 400);
  }

  const formData = new FormData();
  // Field name 'image' matches upload.single('image') in backend uploadMiddleware.js
  if (filename) {
    formData.append('image', file, filename);
  } else {
    formData.append('image', file);
  }

  let response;
  try {
    // Note: Do not set Content-Type header manually; browser automatically sets
    // multipart/form-data with the correct boundary parameter.
    response = await fetch('/api/upload', {
      method: 'POST',
      body: formData,
    });
  } catch (netErr) {
    throw new ApiError(
      'Network error: Failed to connect to backend server. Please ensure the server is running.',
      0
    );
  }

  let json;
  try {
    json = await response.json();
  } catch {
    throw new ApiError(
      `Server returned invalid response (HTTP ${response.status}).`,
      response.status
    );
  }

  if (!response.ok) {
    const errorMsg = json?.message || `Image upload failed (HTTP ${response.status}).`;
    throw new ApiError(errorMsg, response.status, json);
  }

  const imageData = json.image || {};
  const cacheBuster = Date.now();
  // Build accessible image URL from storage path, with cache-busting parameter
  const imageUrl = imageData.storagePath
    ? `/${imageData.storagePath}?t=${cacheBuster}`
    : `/uploads/${imageData.filename || 'input.png'}?t=${cacheBuster}`;

  return {
    status: 'success',
    message: json.message || 'Image uploaded successfully.',
    image: {
      id: imageData.id || 'input',
      originalName: imageData.originalName || file.name || 'image.png',
      filename: imageData.filename || 'input.png',
      format: (imageData.format || 'png').toUpperCase(),
      width: imageData.width,
      height: imageData.height,
      sizeBytes: imageData.sizeBytes || file.size,
      totalPixels: imageData.totalPixels || imageData.width * imageData.height,
      aspectRatio: imageData.aspectRatio || `${imageData.width}:${imageData.height}`,
      storagePath: imageData.storagePath,
      url: imageUrl,
    },
  };
}

/**
 * Execute content-aware resizing via POST /api/resize.
 *
 * @param {number} targetWidth - Desired output width in pixels.
 * @param {number} targetHeight - Desired output height in pixels.
 * @param {Object} [originalInfo] - Original image metadata for stats calculation.
 * @returns {Promise<Object>} Structured seam-carving results with actual generated URLs.
 */
export async function resizeImage(targetWidth, targetHeight, originalInfo = {}) {
  let response;
  try {
    response = await fetch('/api/resize', {
      method: 'POST',
      headers: {
        'Content-Type': 'application/json',
      },
      body: JSON.stringify({
        targetWidth: Number(targetWidth),
        targetHeight: Number(targetHeight),
      }),
    });
  } catch (netErr) {
    throw new ApiError(
      'Network error: Failed to send resize request to server.',
      0
    );
  }

  let json;
  try {
    json = await response.json();
  } catch {
    throw new ApiError(
      `Server returned invalid response (HTTP ${response.status}).`,
      response.status
    );
  }

  if (!response.ok) {
    let errorMsg = json?.message;
    if (!errorMsg) {
      if (response.status === 409) {
        errorMsg = 'A resize operation is already in progress. Please wait for it to complete.';
      } else if (response.status === 404) {
        errorMsg = 'No uploaded image found. Please upload an image first.';
      } else if (response.status === 400) {
        errorMsg = 'Invalid target dimensions specified.';
      } else {
        errorMsg = `Image resizing failed (HTTP ${response.status}).`;
      }
    }
    throw new ApiError(errorMsg, response.status, json);
  }

  const data = json.data || {};
  const origW = data.original?.width || originalInfo.width;
  const origH = data.original?.height || originalInfo.height;
  const targetW = data.target?.width || Number(targetWidth);
  const targetH = data.target?.height || Number(targetHeight);
  const outW = data.output?.width || targetW;
  const outH = data.output?.height || targetH;

  // Exact calculations from actual dimensions
  const vSeams = Math.max(0, origW - outW);
  const hSeams = Math.max(0, origH - outH);
  const origPixels = origW * origH;
  const outPixels = outW * outH;
  const pixelsRemoved = Math.max(0, origPixels - outPixels);
  const percentPixelsRemoved = origPixels > 0 ? (pixelsRemoved / origPixels) * 100 : 0;
  const executionTimeMs = data.executionTimeMs || 0;
  const processingTimeSeconds = Number((executionTimeMs / 1000).toFixed(2));

  // Cache-busting timestamp to ensure fresh image load from outputs/
  const cacheBuster = Date.now();
  const outputs = data.outputs || {};

  const resizedUrl = outputs.resized
    ? `${outputs.resized}?t=${cacheBuster}`
    : `/outputs/resized.png?t=${cacheBuster}`;
  const energyBeforeUrl = outputs.energyBefore
    ? `${outputs.energyBefore}?t=${cacheBuster}`
    : `/outputs/energy_before.png?t=${cacheBuster}`;
  const heatmapBeforeUrl = outputs.heatmapBefore
    ? `${outputs.heatmapBefore}?t=${cacheBuster}`
    : `/outputs/heatmap_before.png?t=${cacheBuster}`;
  const energyAfterUrl = outputs.energyAfter
    ? `${outputs.energyAfter}?t=${cacheBuster}`
    : `/outputs/energy_after.png?t=${cacheBuster}`;
  const heatmapAfterUrl = outputs.heatmapAfter
    ? `${outputs.heatmapAfter}?t=${cacheBuster}`
    : `/outputs/heatmap_after.png?t=${cacheBuster}`;
  const seamVerticalUrl = outputs.seamVertical
    ? `${outputs.seamVertical}?t=${cacheBuster}`
    : `/outputs/seam_vertical.png?t=${cacheBuster}`;
  const seamHorizontalUrl = outputs.seamHorizontal
    ? `${outputs.seamHorizontal}?t=${cacheBuster}`
    : `/outputs/seam_horizontal.png?t=${cacheBuster}`;

  return {
    isMock: false,
    timestamp: new Date().toISOString(),
    metrics: {
      originalDimensions: { width: origW, height: origH },
      targetDimensions: { width: targetW, height: targetH },
      actualDimensions: { width: outW, height: outH },
      originalFileSize: originalInfo.sizeBytes || originalInfo.size || 0,
      processingTimeSeconds,
      verticalSeamsRemoved: vSeams,
      horizontalSeamsRemoved: hSeams,
      pixelsRemoved,
      percentagePixelsRemoved: Number(percentPixelsRemoved.toFixed(1)),
    },
    visualizations: {
      energyMap: {
        title: 'Energy Map',
        description: 'Calculated pixel energy of original image.',
        url: energyBeforeUrl,
        type: 'grayscale',
        caption: 'Dual-gradient energy e₁(x, y) calculated before seam removal',
      },
      heatmapBefore: {
        title: 'Heatmap Before',
        description: 'Original energy distribution.',
        url: heatmapBeforeUrl,
        type: 'thermal',
        caption: 'Thermal color gradient of original image energy map',
      },
      heatmapAfter: {
        title: 'Heatmap After',
        description: 'Energy distribution after resizing.',
        url: heatmapAfterUrl,
        type: 'thermal',
        caption: 'Recalculated thermal energy map of final resized image',
      },
      seamVisualization: {
        title: 'Seam Visualization',
        description: 'All lowest-energy dynamic programming seam paths removed.',
        verticalUrl: seamVerticalUrl,
        horizontalUrl: seamHorizontalUrl,
        verticalSeamsRemoved: vSeams,
        horizontalSeamsRemoved: hSeams,
        hasVerticalSeams: vSeams > 0,
        hasHorizontalSeams: hSeams > 0,
        url: vSeams > 0 ? seamVerticalUrl : (hSeams > 0 ? seamHorizontalUrl : seamVerticalUrl),
        type: 'overlay',
        caption: 'All removed minimum-energy seam paths mapped to original coordinates (red overlay)',
      },
    },
    resizedImage: {
      url: resizedUrl,
      caption: 'Final resized image',
      width: outW,
      height: outH,
    },
  };
}

export const apiService = {
  uploadImage,
  resizeImage,
};
