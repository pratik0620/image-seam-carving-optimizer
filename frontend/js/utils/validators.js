/**
 * Input validation utilities for files and image resizing dimensions.
 */

export const SUPPORTED_MIME_TYPES = ['image/jpeg', 'image/png', 'image/jpg'];
export const SUPPORTED_EXTENSIONS = ['.jpg', '.jpeg', '.png'];

/**
 * Validates whether an uploaded file is a supported image format.
 * @param {File} file
 * @returns {{ isValid: boolean, error?: string }}
 */
export function validateImageFile(file) {
  if (!file) {
    return { isValid: false, error: 'No file selected.' };
  }

  const name = file.name.toLowerCase();
  const hasSupportedExt = SUPPORTED_EXTENSIONS.some((ext) => name.endsWith(ext));
  const hasSupportedMime = SUPPORTED_MIME_TYPES.includes(file.type);

  if (!hasSupportedExt && !hasSupportedMime) {
    return {
      isValid: false,
      error: `Unsupported file format "${file.name}". Only JPG, JPEG, and PNG images are supported.`,
    };
  }

  return { isValid: true };
}

/**
 * Validates target dimensions against original image dimensions.
 * @param {number} targetWidth
 * @param {number} targetHeight
 * @param {number} origWidth
 * @param {number} origHeight
 * @returns {{ isValid: boolean, widthError?: string, heightError?: string, generalError?: string }}
 */
export function validateTargetDimensions(targetWidth, targetHeight, origWidth, origHeight) {
  const result = {
    isValid: true,
    widthError: null,
    heightError: null,
    generalError: null,
  };

  // Validate target width
  if (!targetWidth || isNaN(targetWidth)) {
    result.widthError = 'Target width is required.';
    result.isValid = false;
  } else if (!Number.isInteger(Number(targetWidth)) || Number(targetWidth) <= 0) {
    result.widthError = 'Target width must be a positive integer.';
    result.isValid = false;
  } else if (origWidth && Number(targetWidth) > origWidth) {
    result.widthError = `Target width (${targetWidth} px) cannot exceed original width (${origWidth} px). Shrinking only is supported.`;
    result.isValid = false;
  }

  // Validate target height
  if (!targetHeight || isNaN(targetHeight)) {
    result.heightError = 'Target height is required.';
    result.isValid = false;
  } else if (!Number.isInteger(Number(targetHeight)) || Number(targetHeight) <= 0) {
    result.heightError = 'Target height must be a positive integer.';
    result.isValid = false;
  } else if (origHeight && Number(targetHeight) > origHeight) {
    result.heightError = `Target height (${targetHeight} px) cannot exceed original height (${origHeight} px). Shrinking only is supported.`;
    result.isValid = false;
  }

  if (result.isValid && origWidth && origHeight) {
    if (Number(targetWidth) === origWidth && Number(targetHeight) === origHeight) {
      result.generalError = 'Target dimensions are identical to original dimensions. Please decrease width or height to carve seams.';
      result.isValid = false;
    }
  }

  return result;
}
