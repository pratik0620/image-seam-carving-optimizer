/**
 * Utility formatting functions for image dimensions, file sizes, percentages, and execution durations.
 */

export function formatBytes(bytes) {
  if (bytes === 0) return '0 B';
  if (!bytes || isNaN(bytes)) return '—';

  const units = ['B', 'KB', 'MB', 'GB'];
  const i = Math.floor(Math.log(bytes) / Math.log(1024));
  const val = (bytes / Math.pow(1024, i)).toFixed(i === 0 ? 0 : 1);
  return `${val} ${units[i]}`;
}

export function formatDimensions(width, height) {
  if (!width || !height) return '—';
  return `${width} × ${height} px`;
}

export function formatNumber(num) {
  if (num === null || num === undefined || isNaN(num)) return '—';
  return Number(num).toLocaleString();
}

export function formatPercent(value) {
  if (value === null || value === undefined) return '0.0%';
  const num = Number(value);
  if (isNaN(num)) return '0.0%';
  return `${num.toFixed(1)}%`;
}

export function formatDuration(seconds) {
  if (seconds === null || seconds === undefined || isNaN(seconds)) return '—';
  return `${Number(seconds).toFixed(2)} s`;
}
