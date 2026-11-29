/**
 * Mock Seam Carving Service
 *
 * Simulates content-aware image resizing algorithm execution purely on the frontend.
 * Calculates theoretical metrics (seams removed, pixel reduction ratio, estimated execution time)
 * and generates illustrative visualizations using canvasVisualizer.
 *
 * NOTE: This file is intentionally decoupled from backend APIs.
 * When real backend integration is implemented in the future,
 * this service can be substituted with an API client calling the backend endpoints.
 */

import {
  loadImageElement,
  generateEnergyMap,
  generateHeatmap,
  generateSeamOverlay,
  generateResizedPreview,
} from './canvasVisualizer.js';

/**
 * Simulates algorithm execution with staged progress reporting.
 *
 * @param {Object} params
 * @param {string} params.imageSrc - Data URL or object URL of original image
 * @param {number} params.origWidth - Original image width in pixels
 * @param {number} params.origHeight - Original image height in pixels
 * @param {number} params.targetWidth - Requested width in pixels
 * @param {number} params.targetHeight - Requested height in pixels
 * @param {number} params.origFileSize - Size of original file in bytes
 * @param {boolean} [params.isSampleImage=false] - Whether using pre-bundled sample image
 * @param {Function} [params.onProgress] - Optional callback (progressPercent, stageMessage)
 * @returns {Promise<Object>} Execution result object
 */
export async function executeMockSeamCarving({
  imageSrc,
  origWidth,
  origHeight,
  targetWidth,
  targetHeight,
  origFileSize,
  isSampleImage = false,
  onProgress = () => {},
}) {
  const vSeams = Math.max(0, origWidth - targetWidth);
  const hSeams = Math.max(0, origHeight - targetHeight);
  const origPixels = origWidth * origHeight;
  const targetPixels = targetWidth * targetHeight;
  const pixelsRemoved = Math.max(0, origPixels - targetPixels);
  const percentPixelsRemoved = origPixels > 0 ? (pixelsRemoved / origPixels) * 100 : 0;

  // Staged progress simulation
  onProgress(15, 'Computing initial dual-gradient pixel energy map...');
  await new Promise((r) => setTimeout(r, 220));

  const imageElement = await loadImageElement(imageSrc);

  onProgress(40, 'Generating cumulative minimum energy table (Dynamic Programming)...');
  await new Promise((r) => setTimeout(r, 260));

  onProgress(65, 'Identifying and tracing optimal low-energy seams...');
  await new Promise((r) => setTimeout(r, 280));

  // If using sample image without dimensions change, we can use static sample outputs
  let energyMapUrl;
  let heatmapBeforeUrl;
  let heatmapAfterUrl;
  let seamVisualizationUrl;
  let resizedImageUrl;

  try {
    // Generate dynamic illustrative visualizations from the user's actual image
    const [energyMap, heatmapBefore, heatmapAfter, seamOverlay, resizedPreview] =
      await Promise.all([
        generateEnergyMap(imageElement),
        generateHeatmap(imageElement),
        generateHeatmap(imageElement, targetWidth, targetHeight),
        generateSeamOverlay(imageElement, vSeams, hSeams),
        generateResizedPreview(imageElement, targetWidth, targetHeight),
      ]);

    energyMapUrl = energyMap;
    heatmapBeforeUrl = heatmapBefore;
    heatmapAfterUrl = heatmapAfter;
    seamVisualizationUrl = seamOverlay;
    resizedImageUrl = resizedPreview;
  } catch (error) {
    console.warn('Canvas generator failed; falling back to bundled sample assets:', error);
    energyMapUrl = './assets/sample/energy_before.png';
    heatmapBeforeUrl = './assets/sample/heatmap_before.png';
    heatmapAfterUrl = './assets/sample/heatmap_after.png';
    seamVisualizationUrl = './assets/sample/seam_vertical.png';
    resizedImageUrl = './assets/sample/resized.png';
  }

  onProgress(90, 'Carving seams and reconstructing resized image...');
  await new Promise((r) => setTimeout(r, 220));

  onProgress(100, 'Processing complete');
  await new Promise((r) => setTimeout(r, 100));

  // Compute realistic algorithm runtime based on pixel operations
  const simulatedSeconds = Number(
    (0.45 + (vSeams * origHeight * 0.000003) + (hSeams * targetWidth * 0.000003) + (Math.random() * 0.15)).toFixed(2)
  );

  return {
    isMock: true,
    timestamp: new Date().toISOString(),
    metrics: {
      originalDimensions: { width: origWidth, height: origHeight },
      targetDimensions: { width: targetWidth, height: targetHeight },
      actualDimensions: { width: targetWidth, height: targetHeight },
      originalFileSize: origFileSize,
      processingTimeSeconds: simulatedSeconds,
      verticalSeamsRemoved: vSeams,
      horizontalSeamsRemoved: hSeams,
      pixelsRemoved,
      percentagePixelsRemoved: Number(percentPixelsRemoved.toFixed(1)),
    },
    visualizations: {
      energyMap: {
        title: 'Energy Map',
        description: 'Calculated pixel energy.',
        url: energyMapUrl,
        type: 'grayscale',
        caption: 'Dual-gradient pixel energy e₁(x, y)',
      },
      heatmapBefore: {
        title: 'Heatmap Before',
        description: 'Original energy distribution.',
        url: heatmapBeforeUrl,
        type: 'thermal',
        caption: 'Thermal color gradient before seam removal',
      },
      heatmapAfter: {
        title: 'Heatmap After',
        description: 'Energy distribution after resizing.',
        url: heatmapAfterUrl,
        type: 'thermal',
        caption: 'Recalculated energy distribution after resizing',
      },
      seamVisualization: {
        title: 'Seam Visualization',
        description: 'Selected low-energy paths.',
        url: seamVisualizationUrl,
        verticalUrl: seamVisualizationUrl,
        horizontalUrl: seamVisualizationUrl,
        verticalSeamsRemoved: vSeams,
        horizontalSeamsRemoved: hSeams,
        hasVerticalSeams: vSeams > 0,
        hasHorizontalSeams: hSeams > 0,
        type: 'overlay',
        caption: 'Optimal minimum-energy seam paths (red overlay)',
      },
    },
    resizedImage: {
      url: resizedImageUrl,
      caption: 'Final resized image',
      width: targetWidth,
      height: targetHeight,
    },
  };
}
