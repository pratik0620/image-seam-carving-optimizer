/**
 * Central State Store for Image Seam Carving Optimizer Frontend
 *
 * Implements a lightweight reactive observer pattern to coordinate UI components.
 */

const initialState = {
  // Image metadata & source
  image: null, // { file, name, size, url, width, height, isSample }

  // Target resizing parameters
  targetDimensions: {
    width: null,
    height: null,
  },

  // Input & validation errors
  errors: {
    upload: null,
    width: null,
    height: null,
    general: null,
  },

  // Processing state
  processing: {
    isActive: false,
    progress: null,
    message: '',
  },

  // Seam carving output data
  results: null, // { metrics, visualizations, resizedImage }

  // Lightbox / modal preview state
  modal: {
    isOpen: false,
    imageSrc: '',
    title: '',
    description: '',
  },
};

class StateStore {
  constructor() {
    this.state = JSON.parse(JSON.stringify(initialState));
    this.listeners = new Set();
  }

  getState() {
    return this.state;
  }

  subscribe(listener) {
    this.listeners.add(listener);
    return () => this.listeners.delete(listener);
  }

  notify(changedKeys = []) {
    for (const listener of this.listeners) {
      try {
        listener(this.state, changedKeys);
      } catch (err) {
        console.error('State subscriber error:', err);
      }
    }
  }

  /**
   * Sets newly selected image and computes initial target dimensions.
   */
  setImage(imageData) {
    this.state.image = imageData;
    if (imageData && imageData.width && imageData.height) {
      // Prepopulate sensible defaults: 85% of original dimensions rounded to nearest pixel
      const defaultW = Math.max(1, Math.round(imageData.width * 0.85));
      const defaultH = Math.max(1, Math.round(imageData.height * 0.85));
      this.state.targetDimensions = {
        width: defaultW,
        height: defaultH,
      };
    } else {
      this.state.targetDimensions = { width: null, height: null };
    }

    // Clear previous results & errors when image changes
    this.state.results = null;
    this.state.errors = { upload: null, width: null, height: null, general: null };
    this.notify(['image', 'targetDimensions', 'results', 'errors']);
  }

  setTargetDimensions(width, height) {
    this.state.targetDimensions = { width, height };
    this.notify(['targetDimensions']);
  }

  setErrors(newErrors) {
    this.state.errors = { ...this.state.errors, ...newErrors };
    this.notify(['errors']);
  }

  clearErrors() {
    this.state.errors = { upload: null, width: null, height: null, general: null };
    this.notify(['errors']);
  }

  setProcessing(isActive, progress = null, message = '') {
    this.state.processing = { isActive, progress, message };
    this.notify(['processing']);
  }

  setResults(results) {
    this.state.results = results;
    this.state.processing = { isActive: false, progress: null, message: results ? 'Complete' : '' };
    this.notify(['results', 'processing']);
  }

  openModal(imageSrc, title, description) {
    this.state.modal = {
      isOpen: true,
      imageSrc,
      title,
      description,
    };
    this.notify(['modal']);
  }

  closeModal() {
    this.state.modal = {
      isOpen: false,
      imageSrc: '',
      title: '',
      description: '',
    };
    this.notify(['modal']);
  }

  reset() {
    this.state = JSON.parse(JSON.stringify(initialState));
    this.notify(['image', 'targetDimensions', 'errors', 'processing', 'results', 'modal']);
  }
}

export const store = new StateStore();
