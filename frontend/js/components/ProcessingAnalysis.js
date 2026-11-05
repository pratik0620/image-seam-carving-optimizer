/**
 * Component: ProcessingAnalysis
 * Renders Section 5 with title, description, and the 2 x 2 grid of visualization cards.
 */

import { createVisualizationCard } from './VisualizationCard.js';

export function createProcessingAnalysis({ onCardExpand }) {
  const container = document.createElement('section');
  container.className = 'processing-analysis-section';
  container.id = 'processing-analysis-section';
  container.style.display = 'none'; // hidden until processed

  container.innerHTML = `
    <div class="section-title-wrap analysis-header-block">
      <div class="analysis-title-row">
        <h3 class="section-title">Processing Analysis</h3>
        <span class="academic-note-badge">Dynamic Programming Phase Analysis</span>
      </div>
      <p class="section-description">
        Visualize how the algorithm identifies and removes low-energy seams.
      </p>
    </div>

    <div class="analysis-grid-2x2" id="analysis-cards-grid">
      <!-- 4 Cards will be appended here -->
    </div>
  `;

  const grid = container.querySelector('#analysis-cards-grid');

  // Initialize the 4 required visualization cards
  const cardEnergyMap = createVisualizationCard({
    id: 'energy-map',
    title: 'Energy Map',
    description: 'Calculated pixel energy.',
    caption: 'Dual-gradient energy e₁(x, y) — high energy at edges and textures',
    imageUrl: '',
    onExpand: onCardExpand,
  });

  const cardHeatmapBefore = createVisualizationCard({
    id: 'heatmap-before',
    title: 'Heatmap Before',
    description: 'Original energy distribution.',
    caption: 'Thermal spectrum of initial pixel energy before carving',
    imageUrl: '',
    onExpand: onCardExpand,
  });

  const cardHeatmapAfter = createVisualizationCard({
    id: 'heatmap-after',
    title: 'Heatmap After',
    description: 'Energy distribution after resizing.',
    caption: 'Energy density map recalculated after seam reduction',
    imageUrl: '',
    onExpand: onCardExpand,
  });

  const cardSeamViz = createVisualizationCard({
    id: 'seam-viz',
    title: 'Seam Visualization',
    description: 'Selected low-energy paths.',
    caption: 'Dynamic programming optimal minimum-energy paths (red)',
    imageUrl: '',
    onExpand: onCardExpand,
  });

  grid.appendChild(cardEnergyMap);
  grid.appendChild(cardHeatmapBefore);
  grid.appendChild(cardHeatmapAfter);
  grid.appendChild(cardSeamViz);

  container.update = function (visualizations) {
    if (!visualizations) {
      container.style.display = 'none';
      return;
    }

    container.style.display = 'block';

    if (visualizations.energyMap) {
      cardEnergyMap.update(visualizations.energyMap.url, visualizations.energyMap.caption);
    }
    if (visualizations.heatmapBefore) {
      cardHeatmapBefore.update(visualizations.heatmapBefore.url, visualizations.heatmapBefore.caption);
    }
    if (visualizations.heatmapAfter) {
      cardHeatmapAfter.update(visualizations.heatmapAfter.url, visualizations.heatmapAfter.caption);
    }
    if (visualizations.seamVisualization) {
      cardSeamViz.update(visualizations.seamVisualization.url, visualizations.seamVisualization.caption);
    }
  };

  return container;
}
