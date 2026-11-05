/**
 * Component: ImageUploader
 * Handles drag-and-drop, native file selection, format validation,
 * and server-side image upload via POST /api/upload.
 */

import { validateImageFile } from '../utils/validators.js';
import { store } from '../state.js';
import { uploadImage } from '../services/api.js';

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

      <h3 class="upload-heading" id="upload-heading">Upload your image</h3>
      <p class="upload-subtext" id="upload-subtext">Drag and drop your image here or select an image from your device.</p>

      <div class="upload-actions">
        <button type="button" class="btn btn-primary" id="choose-image-btn">
          <span class="spinner-inline" id="upload-spinner" style="display: none;"></span>
          <svg class="btn-icon" id="choose-icon" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">
            <rect x="3" y="3" width="18" height="18" rx="2" ry="2"/>
            <circle cx="8.5" cy="8.5" r="1.5"/>
            <polyline points="21 15 16 10 5 21"/>
          </svg>
          <span id="choose-btn-text">Choose Image</span>
        </button>

        <button type="button" class="btn btn-secondary" id="sample-image-btn" title="Quickly test with sample image">
          Use Sample Image
        </button>
      </div>

      <div class="upload-formats-hint">
        Supported formats: <strong>JPG, JPEG, PNG</strong> (Max file size: 10 MB)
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
  const chooseBtnText = container.querySelector('#choose-btn-text');
  const chooseIcon = container.querySelector('#choose-icon');
  const uploadSpinner = container.querySelector('#upload-spinner');
  const uploadHeading = container.querySelector('#upload-heading');
  const uploadSubtext = container.querySelector('#upload-subtext');
  const errorBanner = container.querySelector('#upload-error-banner');
  const errorText = container.querySelector('#upload-error-text');

  let isUploading = false;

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

  function setUploading(uploading) {
    isUploading = uploading;
    chooseBtn.disabled = uploading;
    sampleBtn.disabled = uploading;
    fileInput.disabled = uploading;

    if (uploading) {
      uploadSpinner.style.display = 'inline-block';
      chooseIcon.style.display = 'none';
      chooseBtnText.textContent = 'Uploading...';
      uploadHeading.textContent = 'Uploading image...';
      uploadSubtext.textContent = 'Sending image to backend server for processing.';
      dropzone.classList.add('dropzone-busy');
    } else {
      uploadSpinner.style.display = 'none';
      chooseIcon.style.display = 'inline-block';
      chooseBtnText.textContent = 'Choose Image';
      uploadHeading.textContent = 'Upload your image';
      uploadSubtext.textContent = 'Drag and drop your image here or select an image from your device.';
      dropzone.classList.remove('dropzone-busy');
    }
  }

  async function processSelectedFile(file) {
    if (isUploading) return;
    showError(null);

    const validation = validateImageFile(file);
    if (!validation.isValid) {
      showError(validation.error);
      return;
    }

    setUploading(true);

    try {
      // Execute actual POST /api/upload
      const result = await uploadImage(file);
      const imgInfo = result.image;

      const imageData = {
        file,
        name: imgInfo.originalName || file.name,
        size: imgInfo.sizeBytes || file.size,
        url: imgInfo.url,
        width: imgInfo.width,
        height: imgInfo.height,
        format: imgInfo.format,
        storagePath: imgInfo.storagePath,
        isSample: false,
      };

      store.setImage(imageData);

      if (typeof onImageSelected === 'function') {
        onImageSelected(imageData);
      }
    } catch (err) {
      showError(err.message || 'Failed to upload image.');
    } finally {
      setUploading(false);
      fileInput.value = '';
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
    if (!isUploading) {
      fileInput.click();
    }
  });

  // Dropzone click opens picker (unless clicking buttons)
  dropzone.addEventListener('click', (e) => {
    if (!isUploading && e.target !== sampleBtn && !sampleBtn.contains(e.target)) {
      fileInput.click();
    }
  });

  dropzone.addEventListener('keydown', (e) => {
    if (!isUploading && (e.key === 'Enter' || e.key === ' ')) {
      e.preventDefault();
      fileInput.click();
    }
  });

  // Sample image loader
  sampleBtn.addEventListener('click', async (e) => {
    e.stopPropagation();
    if (isUploading) return;
    showError(null);
    setUploading(true);

    try {
      if (typeof onLoadSample === 'function') {
        await onLoadSample();
      }
    } catch (err) {
      showError('Failed to load sample image: ' + err.message);
    } finally {
      setUploading(false);
    }
  });

  // Drag-and-drop events
  ['dragenter', 'dragover'].forEach((eventName) => {
    dropzone.addEventListener(eventName, (e) => {
      e.preventDefault();
      e.stopPropagation();
      if (!isUploading) {
        dropzone.classList.add('dropzone-active');
      }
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
    if (isUploading) return;

    const dt = e.dataTransfer;
    if (dt && dt.files && dt.files.length > 0) {
      processSelectedFile(dt.files[0]);
    }
  });

  return container;
}
