/**
 * Component: ResizedResult
 * Section 6: Resized Result
 * Two-column layout:
 * - Left column (~65-70% width): Resized Image Preview with caption
 * - Right column (~30-35% width): Image Information Panel with actual algorithm statistics
 */

import { createImageInformation } from './ImageInformation.js';
import { formatDimensions } from '../utils/formatters.js';

export function createResizedResult({ onPreviewClick, onDownloadImage }) {
  const container = document.createElement('section');
  container.className = 'resized-result-section';
  container.id = 'resized-result-section';
  container.style.display = 'none'; // hidden until processed

  container.innerHTML = `
    <div class="section-title-wrap result-header-block">
      <div class="result-title-row">
        <h3 class="section-title">Resized Result</h3>
        <span class="academic-tag">Content-Aware Output</span>
      </div>
      <p class="section-description">
        The image resized to target dimensions via cumulative minimum-energy seam carving.
      </p>
    </div>

    <div class="result-layout-two-column">
      <!-- Left Column: Resized Image Preview (~65-70% width) -->
      <div class="result-preview-col card">
        <div class="result-preview-header">
          <div class="preview-badge-row">
            <span class="preview-role-tag">Output Canvas</span>
            <span class="dimensions-chip" id="result-dimensions-chip">—</span>
          </div>
          <span class="preview-role-tag" style="background: var(--color-accent-light); color: var(--color-accent-teal); border: 1px solid var(--color-accent-teal);" title="Actual content-aware seam carved output">Algorithm Output</span>
        </div>

        <div class="result-image-stage" id="result-image-stage" tabindex="0" role="button" aria-label="Expand resized image">
          <div class="result-image-wrapper">
            <img id="resized-image-element" class="contained-image" alt="Final resized output preview" />
            <div class="image-overlay-hint">
              <svg class="zoom-icon" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2">
                <circle cx="11" cy="11" r="8"/>
                <line x1="21" y1="21" x2="16.65" y2="16.65"/>
                <line x1="11" y1="8" x2="11" y2="14"/>
                <line x1="8" y1="11" x2="14" y2="11"/>
              </svg>
              Click to view full size
            </div>
          </div>
        </div>

        <div class="result-caption-wrap">
          <p class="result-caption-text">Final content-aware resized image</p>
          <span class="result-caption-subtext">Dimensions adapted through dynamic programming seam reduction</span>
        </div>
      </div>

      <!-- Right Column: Image Information Panel (~30-35% width) -->
      <div class="result-info-col" id="result-info-container">
        <!-- ImageInformation component will be mounted here -->
      </div>
    </div>
  `;

  const imgEl = container.querySelector('#resized-image-element');
  const stageEl = container.querySelector('#result-image-stage');
  const dimsChip = container.querySelector('#result-dimensions-chip');
  const infoMount = container.querySelector('#result-info-container');

  let currentResults = null;

  // Mount ImageInformation component
  const infoPanel = createImageInformation({
    onDownload: (results) => {
      if (typeof onDownloadImage === 'function') {
        onDownloadImage(results);
      }
    },
  });
  infoMount.appendChild(infoPanel);

  function expandImage() {
    if (imgEl.src && currentResults && typeof onPreviewClick === 'function') {
      const w = currentResults.metrics?.actualDimensions?.width;
      const h = currentResults.metrics?.actualDimensions?.height;
      onPreviewClick(
        imgEl.src,
        'Final Resized Image',
        `Carved dimensions: ${formatDimensions(w, h)} — ${currentResults.metrics?.percentagePixelsRemoved}% pixels removed`
      );
    }
  }

  stageEl.addEventListener('click', expandImage);
  stageEl.addEventListener('keydown', (e) => {
    if (e.key === 'Enter' || e.key === ' ') {
      e.preventDefault();
      expandImage();
    }
  });

  container.update = function (results) {
    currentResults = results;
    if (!results || !results.resizedImage) {
      container.style.display = 'none';
      return;
    }

    container.style.display = 'block';
    imgEl.src = results.resizedImage.url;
    dimsChip.textContent = formatDimensions(results.resizedImage.width, results.resizedImage.height);
    infoPanel.update(results.metrics, results);
  };

  return container;
}
