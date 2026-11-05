/**
 * Component: ImageUploader
 * Handles drag-and-drop, native file selection, format validation, and local browser image previewing.
 */

import { validateImageFile } from '../utils/validators.js';
import { store } from '../state.js';

export function createImageUploader({ onImageSelected, onLoadSample }) {
  const container = document.createElement('section');
  container.className = 'upload-section card';
  container.id = 'image-upload-section';

  container.innerHTML = `
    <div class="upload-dropzone" id="upload-dropzone" tabindex="0" role="button" aria-label="Upload your image">
      <input type="file" id="file-input" class="file-input-hidden" accept=".jpg,.jpeg,.png,image/jpeg,image/png" />
      
      <div class="upload-icon-container">
        <svg class="upload-icon" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">
          <path d="M21 15v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4"/>
          <polyline points="17 8 12 3 7 8"/>
          <line x1="12" y1="3" x2="12" y2="15"/>
        </svg>
      </div>

      <h3 class="upload-heading">Upload your image</h3>
      <p class="upload-subtext">Drag and drop your image here or select an image from your device.</p>

      <div class="upload-actions">
        <button type="button" class="btn btn-primary" id="choose-image-btn">
          <svg class="btn-icon" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">
            <rect x="3" y="3" width="18" height="18" rx="2" ry="2"/>
            <circle cx="8.5" cy="8.5" r="1.5"/>
            <polyline points="21 15 16 10 5 21"/>
          </svg>
          Choose Image
        </button>

        <button type="button" class="btn btn-secondary" id="sample-image-btn" title="Quickly test with pre-bundled sample dataset image">
          Use Sample Image
        </button>
      </div>

      <div class="upload-formats-hint">
        Supported formats: <strong>JPG, JPEG, PNG</strong> (Max recommended: 4000 × 4000 px)
      </div>
    </div>

    <div class="error-banner" id="upload-error-banner" style="display: none;" role="alert">
      <svg class="error-icon" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2">
        <circle cx="12" cy="12" r="10"/>
        <line x1="12" y1="8" x2="12" y2="12"/>
        <line x1="12" y1="16" x2="12.01" y2="16"/>
      </svg>
      <span class="error-text" id="upload-error-text"></span>
    </div>
  `;

  const dropzone = container.querySelector('#upload-dropzone');
  const fileInput = container.querySelector('#file-input');
  const chooseBtn = container.querySelector('#choose-image-btn');
  const sampleBtn = container.querySelector('#sample-image-btn');
  const errorBanner = container.querySelector('#upload-error-banner');
  const errorText = container.querySelector('#upload-error-text');

  function showError(msg) {
    if (msg) {
      errorText.textContent = msg;
      errorBanner.style.display = 'flex';
      store.setErrors({ upload: msg });
    } else {
      errorBanner.style.display = 'none';
      errorText.textContent = '';
      store.setErrors({ upload: null });
    }
  }

  async function processSelectedFile(file) {
    showError(null);
    const validation = validateImageFile(file);
    if (!validation.isValid) {
      showError(validation.error);
      return;
    }

    try {
      const objectUrl = URL.createObjectURL(file);
      const img = new Image();
      img.onload = () => {
        const imageData = {
          file,
          name: file.name,
          size: file.size,
          url: objectUrl,
          width: img.naturalWidth || img.width,
          height: img.naturalHeight || img.height,
          isSample: false,
        };
        store.setImage(imageData);
        if (typeof onImageSelected === 'function') {
          onImageSelected(imageData);
        }
      };
      img.onerror = () => {
        showError('Could not decode the selected image. Please try another image.');
      };
      img.src = objectUrl;
    } catch (err) {
      showError('Error reading file: ' + err.message);
    }
  }

  // File input change
  fileInput.addEventListener('change', (e) => {
    const file = e.target.files && e.target.files[0];
    if (file) {
      processSelectedFile(file);
    }
  });

  // Choose image click
  chooseBtn.addEventListener('click', (e) => {
    e.stopPropagation();
    fileInput.click();
  });

  // Dropzone click opens picker (unless clicking buttons)
  dropzone.addEventListener('click', (e) => {
    if (e.target !== sampleBtn && !sampleBtn.contains(e.target)) {
      fileInput.click();
    }
  });

  dropzone.addEventListener('keydown', (e) => {
    if (e.key === 'Enter' || e.key === ' ') {
      e.preventDefault();
      fileInput.click();
    }
  });

  // Sample image loader
  sampleBtn.addEventListener('click', async (e) => {
    e.stopPropagation();
    showError(null);
    try {
      if (typeof onLoadSample === 'function') {
        await onLoadSample();
      }
    } catch (err) {
      showError('Failed to load sample image: ' + err.message);
    }
  });

  // Drag-and-drop events
  ['dragenter', 'dragover'].forEach((eventName) => {
    dropzone.addEventListener(eventName, (e) => {
      e.preventDefault();
      e.stopPropagation();
      dropzone.classList.add('dropzone-active');
    });
  });

  ['dragleave', 'dragend'].forEach((eventName) => {
    dropzone.addEventListener(eventName, (e) => {
      e.preventDefault();
      e.stopPropagation();
      dropzone.classList.remove('dropzone-active');
    });
  });

  dropzone.addEventListener('drop', (e) => {
    e.preventDefault();
    e.stopPropagation();
    dropzone.classList.remove('dropzone-active');
    const dt = e.dataTransfer;
    if (dt && dt.files && dt.files.length > 0) {
      processSelectedFile(dt.files[0]);
    }
  });

  return container;
}
