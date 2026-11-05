/**
 * Component: Header and Introduction
 * Displays the title, subtitle, academic topic, and algorithm summary.
 */

export function createHeader() {
  const container = document.createElement('header');
  container.className = 'app-header';

  container.innerHTML = `
    <div class="header-badge">
      <span class="badge-dot"></span>
      <span class="badge-text">Design & Analysis of Algorithms — Course Project</span>
    </div>
    <h1 class="header-title">Image Seam Carving Optimizer</h1>
    <h2 class="header-subtitle">Content-Aware Image Resizing Using Dynamic Programming</h2>
    <p class="header-description">
      Resize images intelligently by identifying and removing low-energy seams while attempting to preserve important visual content. Explore the energy distribution, seam selection, and final resized result.
    </p>
  `;

  return container;
}
