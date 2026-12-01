/**
 * Component: DimensionControls
 * Provides inputs for Target Width and Target Height, validation rules,
 * quick reduction presets, and the primary "Process Image" trigger button.
 */

import { validateTargetDimensions } from '../utils/validators.js';
import { store } from '../state.js';

export function createDimensionControls({ onProcessRequest }) {
  const container = document.createElement('section');
  container.className = 'dimensions-section card';
  container.id = 'dimensions-control-section';

  container.innerHTML = `
    <div class="section-header-row">
      <div class="section-title-wrap">
        <h3 class="section-title">Target Dimensions</h3>
        <span class="section-subtitle">Specify dimensions for content-aware shrinking (Dynamic Programming seam removal)</span>
      </div>
      <div class="constraint-badge">
        <span class="badge-icon">ℹ</span> Shrinking only supported
      </div>
    </div>

    <form id="dimensions-form" class="dimensions-form" novalidate>
      <div class="dimension-inputs-grid">
        <!-- Target Width -->
        <div class="input-group" id="width-input-group">
          <label for="target-width-input" class="input-label">
            Target Width (px)
            <span class="max-hint" id="max-width-hint">Max: —</span>
          </label>
          <div class="input-field-wrap">
            <input 
              type="number" 
              id="target-width-input" 
              class="form-control" 
              min="1" 
              step="1" 
              placeholder="e.g. 640" 
              required 
            />
            <span class="input-suffix">px</span>
          </div>
          <div class="field-error-message" id="width-error" style="display: none;"></div>
        </div>

        <!-- Target Height -->
        <div class="input-group" id="height-input-group">
          <label for="target-height-input" class="input-label">
            Target Height (px)
            <span class="max-hint" id="max-height-hint">Max: —</span>
          </label>
          <div class="input-field-wrap">
            <input 
              type="number" 
              id="target-height-input" 
              class="form-control" 
              min="1" 
              step="1" 
              placeholder="e.g. 480" 
              required 
            />
            <span class="input-suffix">px</span>
          </div>
          <div class="field-error-message" id="height-error" style="display: none;"></div>
        </div>
      </div>

      <!-- Quick presets -->
      <div class="presets-row">
        <span class="presets-label">Quick Presets:</span>
        <button type="button" class="preset-pill" data-w-pct="0.9" data-h-pct="1.0" aria-pressed="false">-10% Width</button>
        <button type="button" class="preset-pill" data-w-pct="0.8" data-h-pct="1.0" aria-pressed="false">-20% Width</button>
        <button type="button" class="preset-pill" data-w-pct="1.0" data-h-pct="0.85" aria-pressed="false">-15% Height</button>
        <button type="button" class="preset-pill" data-w-pct="0.9" data-h-pct="0.9" aria-pressed="false">-10% Both</button>
        <button type="button" class="preset-pill" data-w-pct="0.85" data-h-pct="0.85" aria-pressed="false">-15% Both</button>
      </div>

      <!-- Reduction projection note -->
      <div class="projection-note" id="projection-note">
        <span class="projection-icon">⇄</span>
        <span id="projection-text">Configure target width and height to carve seams.</span>
      </div>

      <!-- General form error banner -->
      <div class="error-banner" id="dimensions-general-error" style="display: none;" role="alert">
        <svg class="error-icon" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" style="width: 18px; height: 18px; flex-shrink: 0; margin-right: 0.5rem;">
          <circle cx="12" cy="12" r="10"/>
          <line x1="12" y1="8" x2="12" y2="12"/>
          <line x1="12" y1="16" x2="12.01" y2="16"/>
        </svg>
        <span class="error-text" id="dimensions-general-error-text"></span>
      </div>

      <!-- Process Image Button & Progress Container -->
      <div class="process-action-wrap">
        <button type="submit" class="btn btn-primary btn-lg btn-process" id="process-image-btn">
          <svg class="btn-icon process-idle-icon" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2">
            <polyline points="23 4 23 10 17 10"/>
            <polyline points="1 20 1 14 7 14"/>
            <path d="M3.51 9a9 9 0 0 1 14.85-3.36L23 10M1 14l4.64 4.36A9 9 0 0 0 20.49 15"/>
          </svg>
          <span class="spinner-inline" id="process-spinner" style="display: none;"></span>
          <span id="process-btn-text">Process Image</span>
        </button>
      </div>

      <!-- Live progress status bar for algorithm execution -->
      <div class="progress-container" id="process-progress-container" style="display: none;" role="status" aria-live="polite" aria-atomic="true">
        <div class="progress-bar-track" role="progressbar" aria-label="Processing image" aria-busy="false">
          <div class="progress-bar-fill progress-bar-indeterminate" id="process-progress-fill"></div>
        </div>
        <div class="progress-status-row">
          <span class="progress-status-text" id="process-status-text">Processing image...</span>
          <span class="progress-percent-text" id="process-percent-text" style="display: none;"></span>
        </div>
      </div>
    </form>
  `;

  const form = container.querySelector('#dimensions-form');
  const widthInput = container.querySelector('#target-width-input');
  const heightInput = container.querySelector('#target-height-input');
  const maxWidthHint = container.querySelector('#max-width-hint');
  const maxHeightHint = container.querySelector('#max-height-hint');
  const widthError = container.querySelector('#width-error');
  const heightError = container.querySelector('#height-error');
  const generalError = container.querySelector('#dimensions-general-error');
  const generalErrorText = container.querySelector('#dimensions-general-error-text');
  const projectionText = container.querySelector('#projection-text');
  const processBtn = container.querySelector('#process-image-btn');
  const processBtnText = container.querySelector('#process-btn-text');
  const processSpinner = container.querySelector('#process-spinner');
  const idleIcon = container.querySelector('.process-idle-icon');
  const progressContainer = container.querySelector('#process-progress-container');
  const progressFill = container.querySelector('#process-progress-fill');
  const statusText = container.querySelector('#process-status-text');
  const percentText = container.querySelector('#process-percent-text');
  const presetPills = container.querySelectorAll('.preset-pill');

  let origWidth = 0;
  let origHeight = 0;

  function updateProjection() {
    const tw = parseInt(widthInput.value, 10);
    const th = parseInt(heightInput.value, 10);

    if (origWidth && origHeight && tw && th && tw > 0 && th > 0 && tw <= origWidth && th <= origHeight) {
      const vSeams = origWidth - tw;
      const hSeams = origHeight - th;
      const origPixels = origWidth * origHeight;
      const targetPixels = tw * th;
      const pixelDiff = origPixels - targetPixels;
      const pct = ((pixelDiff / origPixels) * 100).toFixed(1);

      projectionText.innerHTML = `
        Target reduction: <strong>${vSeams}</strong> vertical seam${vSeams === 1 ? '' : 's'} (${((vSeams / origWidth) * 100).toFixed(1)}%), 
        <strong>${hSeams}</strong> horizontal seam${hSeams === 1 ? '' : 's'} (${((hSeams / origHeight) * 100).toFixed(1)}%). 
        Total pixels removed: <strong>${pct}%</strong>.
      `;
    } else {
      projectionText.textContent = 'Configure target width and height to carve seams.';
    }
  }

  function validate() {
    const rawW = String(widthInput.value !== undefined && widthInput.value !== null ? widthInput.value : '').trim();
    const rawH = String(heightInput.value !== undefined && heightInput.value !== null ? heightInput.value : '').trim();
    const tw = rawW === '' ? NaN : Number(rawW);
    const th = rawH === '' ? NaN : Number(rawH);

    const validation = validateTargetDimensions(tw, th, origWidth, origHeight);

    // Show/hide width error
    if (validation.widthError) {
      widthError.textContent = validation.widthError;
      widthError.style.display = 'block';
      widthInput.classList.add('is-invalid');
    } else {
      widthError.style.display = 'none';
      widthInput.classList.remove('is-invalid');
    }

    // Show/hide height error
    if (validation.heightError) {
      heightError.textContent = validation.heightError;
      heightError.style.display = 'block';
      heightInput.classList.add('is-invalid');
    } else {
      heightError.style.display = 'none';
      heightInput.classList.remove('is-invalid');
    }

    // Show/hide general error
    if (validation.generalError) {
      generalErrorText.textContent = validation.generalError;
      generalError.style.display = 'flex';
    } else {
      generalError.style.display = 'none';
    }

    updateProjection();
    return validation;
  }

  function computePresetTarget(pill) {
    const wPct = parseFloat(pill.dataset.wPct);
    const hPct = parseFloat(pill.dataset.hPct);
    return {
      width: Math.max(1, Math.round(origWidth * wPct)),
      height: Math.max(1, Math.round(origHeight * hPct)),
    };
  }

  function syncActivePreset(tw, th, explicitPill = null) {
    presetPills.forEach((pill) => {
      let isActive = false;
      if (origWidth && origHeight) {
        if (explicitPill) {
          isActive = pill === explicitPill;
        } else {
          const preset = computePresetTarget(pill);
          isActive = tw === preset.width && th === preset.height;
        }
      }
      if (isActive) {
        pill.classList.add('active');
        pill.setAttribute?.('aria-pressed', 'true');
      } else {
        pill.classList.remove('active');
        pill.setAttribute?.('aria-pressed', 'false');
      }
    });
  }

  widthInput.addEventListener('input', () => {
    generalError.style.display = 'none';
    const tw = Number(widthInput.value);
    const th = Number(heightInput.value);
    store.setTargetDimensions(tw, th);
    syncActivePreset(tw, th);
    validate();
  });

  heightInput.addEventListener('input', () => {
    generalError.style.display = 'none';
    const tw = Number(widthInput.value);
    const th = Number(heightInput.value);
    store.setTargetDimensions(tw, th);
    syncActivePreset(tw, th);
    validate();
  });

  // Handle Preset Clicks
  presetPills.forEach((pill) => {
    pill.addEventListener('click', () => {
      if (!origWidth || !origHeight || isProcessingCurrently) return;
      generalError.style.display = 'none';
      const { width: newW, height: newH } = computePresetTarget(pill);

      widthInput.value = newW;
      heightInput.value = newH;
      store.setTargetDimensions(newW, newH);
      syncActivePreset(newW, newH, pill);
      validate();
    });
  });

  // Handle Form Submission
  form.addEventListener('submit', (e) => {
    e.preventDefault();
    if (isProcessingCurrently) return;
    generalError.style.display = 'none';
    const validation = validate();
    if (!validation.isValid) return;

    const tw = parseInt(widthInput.value, 10);
    const th = parseInt(heightInput.value, 10);

    if (typeof onProcessRequest === 'function') {
      onProcessRequest(tw, th);
    }
  });

  container.update = function (imageData, targetDims) {
    if (!imageData) {
      container.style.display = 'none';
      return;
    }

    container.style.display = 'block';
    generalError.style.display = 'none';
    origWidth = imageData.width;
    origHeight = imageData.height;

    maxWidthHint.textContent = `Max: ${origWidth} px`;
    maxHeightHint.textContent = `Max: ${origHeight} px`;

    widthInput.max = origWidth;
    heightInput.max = origHeight;

    if (targetDims && targetDims.width && targetDims.height) {
      widthInput.value = targetDims.width;
      heightInput.value = targetDims.height;
      syncActivePreset(Number(targetDims.width), Number(targetDims.height));
    } else {
      // Default to 85%
      const defW = Math.max(1, Math.round(origWidth * 0.85));
      const defH = Math.max(1, Math.round(origHeight * 0.85));
      widthInput.value = defW;
      heightInput.value = defH;
      store.setTargetDimensions(defW, defH);
      syncActivePreset(defW, defH);
    }

    validate();
  };

  container.showError = function (errorMsg) {
    if (errorMsg) {
      generalErrorText.textContent = errorMsg;
      generalError.style.display = 'flex';
    } else {
      generalError.style.display = 'none';
      generalErrorText.textContent = '';
    }
  };

  let isProcessingCurrently = false;
  let statusInterval = null;
  const statusSteps = [
    'Analyzing image dimensions...',
    'Calculating energy map...',
    'Finding minimum-energy seams...',
    'Removing seams and resizing image...',
    'Generating visualizations...',
    'Finalizing results...',
  ];

  container.setProcessingState = function (isProcessing, progress = null, message = '') {
    if (statusInterval) {
      clearInterval(statusInterval);
      statusInterval = null;
    }

    if (isProcessing) {
      isProcessingCurrently = true;
      processBtn.disabled = true;
      processBtn.setAttribute('aria-disabled', 'true');
      widthInput.disabled = true;
      heightInput.disabled = true;
      presetPills.forEach((p) => (p.disabled = true));
      processBtnText.textContent = 'Processing Image...';
      processSpinner.style.display = 'inline-block';
      idleIcon.style.display = 'none';

      progressContainer.style.display = 'block';
      const track = container.querySelector('.progress-bar-track');
      if (track) track.setAttribute('aria-busy', 'true');

      progressFill.classList.add('progress-bar-indeterminate');
      progressFill.style.width = '';
      percentText.textContent = '';
      percentText.style.display = 'none';

      statusText.textContent = message || 'Processing image...';

      let stepIndex = 0;
      statusInterval = setInterval(() => {
        if (stepIndex < statusSteps.length) {
          statusText.textContent = statusSteps[stepIndex];
          stepIndex++;
        }
      }, 2500);
      if (typeof statusInterval?.unref === 'function') {
        statusInterval.unref();
      }
    } else {
      isProcessingCurrently = false;
      processBtn.disabled = false;
      processBtn.removeAttribute('aria-disabled');
      widthInput.disabled = false;
      heightInput.disabled = false;
      presetPills.forEach((p) => (p.disabled = false));
      processBtnText.textContent = 'Process Image';
      processSpinner.style.display = 'none';
      idleIcon.style.display = 'inline-block';

      const track = container.querySelector('.progress-bar-track');
      if (track) track.setAttribute('aria-busy', 'false');

      progressFill.classList.remove('progress-bar-indeterminate');
      progressFill.style.width = '0%';
      progressContainer.style.display = 'none';
      percentText.textContent = '';
      percentText.style.display = 'none';
    }
  };

  return container;
}
