/**
 * Component: OriginalImagePreview
 * Displays the dedicated original image preview, metadata chips, and session action buttons.
 */

import { formatBytes, formatDimensions } from '../utils/formatters.js';

export function createOriginalImagePreview({ onReplaceImage, onResetSession, onPreviewClick }) {
  const container = document.createElement('section');
  container.className = 'original-preview-section card';
  container.id = 'original-preview-section';

  container.innerHTML = `
    <div class="section-header-row">
      <div class="section-title-wrap">
        <h3 class="section-title">Original Image Preview</h3>
        <span class="section-subtitle">Reference input image before seam carving</span>
      </div>
      <div class="preview-actions">
        <button type="button" class="btn btn-secondary btn-sm" id="replace-image-btn" title="Choose a different image">
          <svg class="btn-icon" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2">
            <path d="M21 15v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4"/>
            <polyline points="17 8 12 3 7 8"/>
            <line x1="12" y1="3" x2="12" y2="15"/>
          </svg>
          Replace Image
        </button>
        <button type="button" class="btn btn-outline-danger btn-sm" id="reset-session-btn" title="Reset image and start over">
          <svg class="btn-icon" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2">
            <path d="M3 12a9 9 0 1 0 9-9 9.75 9.75 0 0 0-6.74 2.74L3 8"/>
            <path d="M3 3v5h5"/>
          </svg>
          Reset
        </button>
      </div>
    </div>

    <div class="original-image-stage">
      <div class="image-wrapper" id="original-image-wrapper" title="Click to view full size">
        <img id="original-image-element" class="contained-image" alt="Original input preview" />
        <div class="image-overlay-hint">
          <svg class="zoom-icon" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2">
            <circle cx="11" cy="11" r="8"/>
            <line x1="21" y1="21" x2="16.65" y2="16.65"/>
            <line x1="11" y1="8" x2="11" y2="14"/>
            <line x1="8" y1="11" x2="14" y2="11"/>
          </svg>
          Click to expand
        </div>
      </div>
    </div>

    <div class="metadata-grid" id="original-metadata-grid">
      <div class="metadata-card">
        <span class="metadata-label">File Name</span>
        <span class="metadata-value text-truncate" id="meta-filename">—</span>
      </div>
      <div class="metadata-card">
        <span class="metadata-label">Dimensions</span>
        <span class="metadata-value" id="meta-dimensions">—</span>
      </div>
      <div class="metadata-card">
        <span class="metadata-label">File Size</span>
        <span class="metadata-value" id="meta-filesize">—</span>
      </div>
      <div class="metadata-card">
        <span class="metadata-label">Aspect Ratio</span>
        <span class="metadata-value" id="meta-aspect">—</span>
      </div>
    </div>
  `;

  const imgEl = container.querySelector('#original-image-element');
  const imgWrapper = container.querySelector('#original-image-wrapper');
  const filenameEl = container.querySelector('#meta-filename');
  const dimensionsEl = container.querySelector('#meta-dimensions');
  const filesizeEl = container.querySelector('#meta-filesize');
  const aspectEl = container.querySelector('#meta-aspect');
  const replaceBtn = container.querySelector('#replace-image-btn');
  const resetBtn = container.querySelector('#reset-session-btn');

  let currentImageData = null;

  imgWrapper.addEventListener('click', () => {
    if (currentImageData && typeof onPreviewClick === 'function') {
      onPreviewClick(
        currentImageData.url,
        `Original Image: ${currentImageData.name}`,
        `${currentImageData.width} × ${currentImageData.height} px, ${formatBytes(currentImageData.size)}`
      );
    }
  });

  replaceBtn.addEventListener('click', () => {
    if (typeof onReplaceImage === 'function') onReplaceImage();
  });

  resetBtn.addEventListener('click', () => {
    if (typeof onResetSession === 'function') onResetSession();
  });

  function gcd(a, b) {
    return b === 0 ? a : gcd(b, a % b);
  }

  function getAspectRatio(w, h) {
    if (!w || !h) return '—';
    const divisor = gcd(w, h);
    const rw = w / divisor;
    const rh = h / divisor;
    if (rw <= 24 && rh <= 24) {
      return `${rw}:${rh}`;
    }
    return `${(w / h).toFixed(2)}:1`;
  }

  container.update = function (imageData) {
    currentImageData = imageData;
    if (!imageData) {
      container.style.display = 'none';
      return;
    }

    container.style.display = 'block';
    imgEl.src = imageData.url;
    filenameEl.textContent = imageData.name || 'image.png';
    filenameEl.title = imageData.name || '';
    dimensionsEl.textContent = formatDimensions(imageData.width, imageData.height);
    filesizeEl.textContent = formatBytes(imageData.size);
    aspectEl.textContent = getAspectRatio(imageData.width, imageData.height);
  };

  return container;
}
