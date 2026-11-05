/**
 * Component: ImageInformation
 * Compact, academic information panel displaying seam removal statistics and execution metrics.
 */

import { formatBytes, formatDimensions, formatDuration, formatNumber, formatPercent } from '../utils/formatters.js';

export function createImageInformation({ onDownload }) {
  const container = document.createElement('div');
  container.className = 'image-info-panel card';
  container.id = 'image-info-panel';

  container.innerHTML = `
    <div class="panel-header">
      <h4 class="panel-title">Image Information & Statistics</h4>
      <span class="status-indicator">
        <span class="status-dot"></span> Execution Complete
      </span>
    </div>

    <div class="stats-list" id="stats-list">
      <!-- 8 Key Metrics specified in specifications -->
      <div class="stat-row">
        <span class="stat-label">Original Dimensions</span>
        <span class="stat-value" id="stat-orig-dim">—</span>
      </div>

      <div class="stat-row">
        <span class="stat-label">Target Dimensions</span>
        <span class="stat-value" id="stat-target-dim">—</span>
      </div>

      <div class="stat-row highlight-stat">
        <span class="stat-label">Actual Output Dimensions</span>
        <span class="stat-value" id="stat-actual-dim">—</span>
      </div>

      <div class="stat-row">
        <span class="stat-label">Original File Size</span>
        <span class="stat-value" id="stat-file-size">—</span>
      </div>

      <div class="stat-row highlight-teal">
        <span class="stat-label">Processing Time</span>
        <span class="stat-value font-mono" id="stat-time">—</span>
      </div>

      <div class="stat-row">
        <span class="stat-label">Vertical Seams Removed</span>
        <span class="stat-value font-mono" id="stat-v-seams">—</span>
      </div>

      <div class="stat-row">
        <span class="stat-label">Horizontal Seams Removed</span>
        <span class="stat-value font-mono" id="stat-h-seams">—</span>
      </div>

      <div class="stat-row highlight-stat">
        <span class="stat-label">Percentage of Pixels Removed</span>
        <span class="stat-value font-mono" id="stat-pct-removed">—</span>
      </div>
    </div>

    <div class="panel-footer">
      <div class="mock-notice" style="background-color: var(--color-accent-light); border-color: var(--color-accent-teal);">
        <svg class="notice-icon" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" style="color: var(--color-accent-teal);">
          <circle cx="12" cy="12" r="10"/>
          <polyline points="12 6 12 12 14 14"/>
        </svg>
        <span style="color: var(--color-text-primary);">Algorithm Complete: Output and metrics computed by Python Seam Carver.</span>
      </div>

      <button type="button" class="btn btn-secondary btn-sm w-100" id="download-output-btn">
        <svg class="btn-icon" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2">
          <path d="M21 15v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4"/>
          <polyline points="7 10 12 15 17 10"/>
          <line x1="12" y1="15" x2="12" y2="3"/>
        </svg>
        Save Resized Image
      </button>
    </div>
  `;

  const origDimEl = container.querySelector('#stat-orig-dim');
  const targetDimEl = container.querySelector('#stat-target-dim');
  const actualDimEl = container.querySelector('#stat-actual-dim');
  const fileSizeEl = container.querySelector('#stat-file-size');
  const timeEl = container.querySelector('#stat-time');
  const vSeamsEl = container.querySelector('#stat-v-seams');
  const hSeamsEl = container.querySelector('#stat-h-seams');
  const pctRemovedEl = container.querySelector('#stat-pct-removed');
  const downloadBtn = container.querySelector('#download-output-btn');

  let currentResults = null;

  downloadBtn.addEventListener('click', () => {
    if (typeof onDownload === 'function' && currentResults) {
      onDownload(currentResults);
    }
  });

  container.update = function (metrics, fullResults) {
    currentResults = fullResults;
    if (!metrics) {
      return;
    }

    origDimEl.textContent = formatDimensions(metrics.originalDimensions?.width, metrics.originalDimensions?.height);
    targetDimEl.textContent = formatDimensions(metrics.targetDimensions?.width, metrics.targetDimensions?.height);
    actualDimEl.textContent = formatDimensions(metrics.actualDimensions?.width, metrics.actualDimensions?.height);
    fileSizeEl.textContent = formatBytes(metrics.originalFileSize);
    timeEl.textContent = formatDuration(metrics.processingTimeSeconds);
    vSeamsEl.textContent = `${formatNumber(metrics.verticalSeamsRemoved)} seams`;
    hSeamsEl.textContent = `${formatNumber(metrics.horizontalSeamsRemoved)} seams`;
    pctRemovedEl.textContent = formatPercent(metrics.percentagePixelsRemoved);
  };

  return container;
}
