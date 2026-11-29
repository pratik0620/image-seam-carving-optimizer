/**
 * Application Entry Point & Controller
 * Coordinates component lifecycle, state subscriptions, and user interaction flows.
 * Connects frontend directly to Express backend APIs:
 * - POST /api/upload
 * - POST /api/resize
 */

import { store } from './state.js';
import { createHeader } from './components/Header.js';
import { createImageUploader } from './components/ImageUploader.js';
import { createOriginalImagePreview } from './components/OriginalImagePreview.js';
import { createDimensionControls } from './components/DimensionControls.js';
import { createProcessingAnalysis } from './components/ProcessingAnalysis.js';
import { createResizedResult } from './components/ResizedResult.js';
import { createImagePreviewModal } from './components/ImagePreviewModal.js';
import { apiService } from './services/api.js';

class SeamCarvingApp {
  constructor() {
    this.root = document.getElementById('app');
    if (!this.root) {
      throw new Error('Application root element #app not found in document.');
    }

    this.isProcessing = false;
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

  /**
   * Generates or fetches a sample image and uploads it to the backend via POST /api/upload.
   */
  async loadSampleImage() {
    let sampleBlob = null;

    // First attempt to fetch the existing uploaded sample image from the server
    try {
      const resp = await fetch(`/uploads/input.png?t=${Date.now()}`);
      if (resp.ok) {
        sampleBlob = await resp.blob();
      }
    } catch {
      // Fallback to generating a canvas gradient image below
    }

    // If not found on server, generate a 400x300 sample image in-memory
    if (!sampleBlob) {
      const canvas = document.createElement('canvas');
      canvas.width = 400;
      canvas.height = 300;
      const ctx = canvas.getContext('2d');

      const gradient = ctx.createLinearGradient(0, 0, 400, 300);
      gradient.addColorStop(0, '#0D9488');
      gradient.addColorStop(0.5, '#F97316');
      gradient.addColorStop(1, '#0284C7');
      ctx.fillStyle = gradient;
      ctx.fillRect(0, 0, 400, 300);

      // Add edge features for interesting seam carving
      ctx.fillStyle = '#FFFFFF';
      ctx.beginPath();
      ctx.arc(200, 150, 45, 0, Math.PI * 2);
      ctx.fill();

      ctx.fillStyle = '#1E293B';
      ctx.font = 'bold 20px Inter, sans-serif';
      ctx.textAlign = 'center';
      ctx.fillText('DAA Seam Carving', 200, 155);

      sampleBlob = await new Promise((resolve) => canvas.toBlob(resolve, 'image/png'));
    }

    // Upload to real backend endpoint
    const result = await apiService.uploadImage(sampleBlob, 'sample_image.png');
    const imgInfo = result.image;

    const sampleData = {
      file: null,
      name: imgInfo.originalName || 'sample_image.png',
      size: imgInfo.sizeBytes || sampleBlob.size,
      url: imgInfo.url,
      width: imgInfo.width,
      height: imgInfo.height,
      format: imgInfo.format,
      storagePath: imgInfo.storagePath,
      isSample: true,
    };

    store.setImage(sampleData);
    this.handleImageSelected(sampleData);
  }

  /**
   * Primary processing handler: Calls POST /api/resize on backend and renders actual outputs.
   */
  async handleProcessRequest(targetWidth, targetHeight) {
    if (this.isProcessing) {
      return;
    }

    const state = store.getState();
    if (!state.image) {
      this.dimensionControls.showError('Please upload an image before resizing.');
      return;
    }

    // Clear any previous error and reset prior results
    this.dimensionControls.showError(null);
    store.clearErrors();
    store.setResults(null);

    // Set processing loading indicator (indeterminate, no fabricated percentage)
    this.isProcessing = true;
    store.setProcessing(true, null, 'Processing image...');

    try {
      const results = await apiService.resizeImage(targetWidth, targetHeight, state.image);

      store.setResults(results);

      // Scroll smoothly to Analysis section
      setTimeout(() => {
        const analysisEl = document.getElementById('processing-analysis-section');
        if (analysisEl) {
          analysisEl.scrollIntoView({ behavior: 'smooth', block: 'start' });
        }
      }, 150);
    } catch (error) {
      console.error('Error during seam carving execution:', error);
      store.setProcessing(false, null, '');

      const errorMsg = error.message || 'An error occurred during image processing.';
      this.dimensionControls.showError(errorMsg);
      store.setErrors({ general: errorMsg });
    } finally {
      this.isProcessing = false;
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
