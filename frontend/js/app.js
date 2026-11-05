/**
 * Application Entry Point & Controller
 * Coordinates component lifecycle, state subscriptions, and user interaction flows.
 */

import { store } from './state.js';
import { createHeader } from './components/Header.js';
import { createImageUploader } from './components/ImageUploader.js';
import { createOriginalImagePreview } from './components/OriginalImagePreview.js';
import { createDimensionControls } from './components/DimensionControls.js';
import { createProcessingAnalysis } from './components/ProcessingAnalysis.js';
import { createResizedResult } from './components/ResizedResult.js';
import { createImagePreviewModal } from './components/ImagePreviewModal.js';
import { executeMockSeamCarving } from './services/mockSeamCarving.js';

class SeamCarvingApp {
  constructor() {
    this.root = document.getElementById('app');
    if (!this.root) {
      throw new Error('Application root element #app not found in document.');
    }

    this.init();
  }

  async init() {
    // 1. Build Header
    this.header = createHeader();
    this.root.appendChild(this.header);

    // 2. Build Image Uploader
    this.uploader = createImageUploader({
      onImageSelected: (imageData) => {
        this.handleImageSelected(imageData);
      },
      onLoadSample: () => {
        return this.loadSampleImage();
      },
    });
    this.root.appendChild(this.uploader);

    // 3. Build Original Image Preview
    this.originalPreview = createOriginalImagePreview({
      onReplaceImage: () => {
        const fileInput = document.getElementById('file-input');
        if (fileInput) fileInput.click();
      },
      onResetSession: () => {
        this.resetSession();
      },
      onPreviewClick: (src, title, desc) => {
        this.modal.open(src, title, desc);
      },
    });
    this.root.appendChild(this.originalPreview);

    // 4. Build Dimension Controls
    this.dimensionControls = createDimensionControls({
      onProcessRequest: (targetWidth, targetHeight) => {
        this.handleProcessRequest(targetWidth, targetHeight);
      },
    });
    this.root.appendChild(this.dimensionControls);

    // 5. Build Processing Analysis (2x2 grid)
    this.processingAnalysis = createProcessingAnalysis({
      onCardExpand: (src, title, desc) => {
        this.modal.open(src, title, desc);
      },
    });
    this.root.appendChild(this.processingAnalysis);

    // 6. Build Resized Result & Image Information
    this.resizedResult = createResizedResult({
      onPreviewClick: (src, title, desc) => {
        this.modal.open(src, title, desc);
      },
      onDownloadImage: (results) => {
        this.downloadResizedImage(results);
      },
    });
    this.root.appendChild(this.resizedResult);

    // 7. Build Image Preview Lightbox Modal
    this.modal = createImagePreviewModal({
      onClose: () => {
        store.closeModal();
      },
    });
    document.body.appendChild(this.modal);

    // Subscribe to state changes
    this.unsubscribe = store.subscribe((state, changedKeys) => {
      this.render(state, changedKeys);
    });

    // Initial render state
    this.render(store.getState(), ['image', 'results']);
  }

  handleImageSelected(imageData) {
    // Smoothly scroll down to preview
    setTimeout(() => {
      const el = document.getElementById('original-preview-section');
      if (el) {
        el.scrollIntoView({ behavior: 'smooth', block: 'start' });
      }
    }, 100);
  }

  async loadSampleImage() {
    const samplePath = './assets/sample/input.png';
    const response = await fetch(samplePath);
    if (!response.ok) {
      throw new Error(`Sample image not found at ${samplePath}`);
    }
    const blob = await response.blob();
    const objectUrl = URL.createObjectURL(blob);

    const img = new Image();
    return new Promise((resolve, reject) => {
      img.onload = () => {
        const sampleData = {
          file: null,
          name: 'sample_input.png',
          size: blob.size,
          url: objectUrl,
          width: img.naturalWidth || img.width,
          height: img.naturalHeight || img.height,
          isSample: true,
        };
        store.setImage(sampleData);
        this.handleImageSelected(sampleData);
        resolve();
      };
      img.onerror = () => reject(new Error('Could not load sample image format.'));
      img.src = objectUrl;
    });
  }

  async handleProcessRequest(targetWidth, targetHeight) {
    const state = store.getState();
    if (!state.image) return;

    store.setProcessing(true, 10, 'Initializing seam carving analysis...');

    try {
      const results = await executeMockSeamCarving({
        imageSrc: state.image.url,
        origWidth: state.image.width,
        origHeight: state.image.height,
        targetWidth,
        targetHeight,
        origFileSize: state.image.size,
        isSampleImage: state.image.isSample,
        onProgress: (pct, msg) => {
          store.setProcessing(true, pct, msg);
        },
      });

      store.setResults(results);

      // Scroll smoothly to Analysis section
      setTimeout(() => {
        const analysisEl = document.getElementById('processing-analysis-section');
        if (analysisEl) {
          analysisEl.scrollIntoView({ behavior: 'smooth', block: 'start' });
        }
      }, 150);
    } catch (error) {
      console.error('Error during mock processing:', error);
      store.setProcessing(false, 0, '');
      store.setErrors({ general: 'An error occurred during image processing: ' + error.message });
    }
  }

  downloadResizedImage(results) {
    if (!results || !results.resizedImage || !results.resizedImage.url) return;
    const a = document.createElement('a');
    a.href = results.resizedImage.url;
    const origName = store.getState().image?.name || 'image';
    const baseName = origName.substring(0, origName.lastIndexOf('.')) || origName;
    const w = results.metrics.actualDimensions.width;
    const h = results.metrics.actualDimensions.height;
    a.download = `${baseName}_seam_carved_${w}x${h}.png`;
    document.body.appendChild(a);
    a.click();
    document.body.removeChild(a);
  }

  resetSession() {
    store.reset();
    const fileInput = document.getElementById('file-input');
    if (fileInput) fileInput.value = '';
    window.scrollTo({ top: 0, behavior: 'smooth' });
  }

  render(state, changedKeys) {
    const hasImage = Boolean(state.image);
    const hasResults = Boolean(state.results);
    const isProcessing = state.processing.isActive;

    // Component visibility according to workflow rules:
    // Before image selection: hide preview, target dimensions, analysis, result
    this.originalPreview.update(state.image);
    this.dimensionControls.update(state.image, state.targetDimensions);
    this.dimensionControls.setProcessingState(isProcessing, state.processing.progress, state.processing.message);

    // Before processing: hide analysis and result sections
    if (hasImage && hasResults) {
      this.processingAnalysis.update(state.results.visualizations);
      this.resizedResult.update(state.results);
    } else {
      this.processingAnalysis.update(null);
      this.resizedResult.update(null);
    }

    // Modal state
    if (changedKeys.includes('modal')) {
      if (state.modal.isOpen) {
        this.modal.open(state.modal.imageSrc, state.modal.title, state.modal.description);
      } else {
        this.modal.close();
      }
    }
  }
}

// Instantiate application on DOM ready
document.addEventListener('DOMContentLoaded', () => {
  window.__seamCarvingApp = new SeamCarvingApp();
});
