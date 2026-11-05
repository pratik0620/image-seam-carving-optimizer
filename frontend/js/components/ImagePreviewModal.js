/**
 * Component: ImagePreviewModal
 * Accessible lightbox / image modal for examining visualizations and images at high resolution.
 */

export function createImagePreviewModal({ onClose }) {
  const modal = document.createElement('div');
  modal.className = 'modal-backdrop';
  modal.id = 'image-preview-modal';
  modal.style.display = 'none';
  modal.setAttribute('role', 'dialog');
  modal.setAttribute('aria-modal', 'true');
  modal.setAttribute('aria-hidden', 'true');

  modal.innerHTML = `
    <div class="modal-dialog card" role="document">
      <div class="modal-header">
        <div class="modal-title-wrap">
          <h4 class="modal-title" id="modal-image-title">Image Preview</h4>
          <p class="modal-subtitle" id="modal-image-description"></p>
        </div>
        <button type="button" class="btn-close" id="modal-close-btn" aria-label="Close modal">
          <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2">
            <line x1="18" y1="6" x2="6" y2="18"/>
            <line x1="6" y1="6" x2="18" y2="18"/>
          </svg>
        </button>
      </div>

      <div class="modal-body">
        <div class="modal-image-wrapper">
          <img src="" alt="High resolution preview" id="modal-image-element" class="modal-image" />
        </div>
      </div>

      <div class="modal-footer">
        <span class="modal-hint">Press <kbd>Esc</kbd> or click outside to close</span>
        <button type="button" class="btn btn-secondary btn-sm" id="modal-done-btn">Close</button>
      </div>
    </div>
  `;

  const closeBtn = modal.querySelector('#modal-close-btn');
  const doneBtn = modal.querySelector('#modal-done-btn');
  const titleEl = modal.querySelector('#modal-image-title');
  const descEl = modal.querySelector('#modal-image-description');
  const imgEl = modal.querySelector('#modal-image-element');
  const dialog = modal.querySelector('.modal-dialog');

  function closeModal() {
    modal.style.display = 'none';
    modal.setAttribute('aria-hidden', 'true');
    imgEl.src = '';
    document.body.classList.remove('modal-open');
    if (typeof onClose === 'function') {
      onClose();
    }
  }

  closeBtn.addEventListener('click', closeModal);
  doneBtn.addEventListener('click', closeModal);

  // Click on backdrop (outside dialog)
  modal.addEventListener('click', (e) => {
    if (e.target === modal) {
      closeModal();
    }
  });

  // ESC key
  window.addEventListener('keydown', (e) => {
    if (modal.style.display !== 'none' && e.key === 'Escape') {
      closeModal();
    }
  });

  modal.open = function (src, title, description) {
    imgEl.src = src;
    titleEl.textContent = title || 'Image Preview';
    descEl.textContent = description || '';
    modal.style.display = 'flex';
    modal.setAttribute('aria-hidden', 'false');
    document.body.classList.add('modal-open');
    closeBtn.focus();
  };

  modal.close = closeModal;

  return modal;
}
