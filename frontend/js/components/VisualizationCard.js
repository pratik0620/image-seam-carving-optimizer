/**
 * Component: VisualizationCard
 * Renders an individual analysis card with title, description, contained preview,
 * algorithm output badge, and click-to-expand lightbox trigger.
 */

export function createVisualizationCard({
  id,
  title,
  description,
  imageUrl,
  caption,
  onExpand,
}) {
  const card = document.createElement('div');
  card.className = 'visualization-card card';
  card.id = `viz-card-${id}`;

  card.innerHTML = `
    <div class="viz-card-header">
      <div class="viz-title-wrap">
        <h4 class="viz-title">${title}</h4>
        <p class="viz-desc">${description}</p>
      </div>
      <span class="viz-tag" title="Algorithm output from seam carving optimizer">DP Output</span>
    </div>

    <div class="viz-image-container" tabindex="0" role="button" aria-label="Expand ${title}">
      <img src="${imageUrl || ''}" alt="${title}" class="viz-image" id="viz-img-${id}" />
      <div class="viz-hover-overlay">
        <svg class="zoom-icon" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2">
          <circle cx="11" cy="11" r="8"/>
          <line x1="21" y1="21" x2="16.65" y2="16.65"/>
          <line x1="11" y1="8" x2="11" y2="14"/>
          <line x1="8" y1="11" x2="14" y2="11"/>
        </svg>
        <span>Click to expand</span>
      </div>
    </div>

    <div class="viz-caption-row">
      <span class="viz-caption-text">${caption || ''}</span>
    </div>
  `;

  const imgContainer = card.querySelector('.viz-image-container');
  const imgEl = card.querySelector('.viz-image');
  const captionEl = card.querySelector('.viz-caption-text');
  let currentCaption = caption || '';
  let currentTitle = title;

  function triggerExpand() {
    if (typeof onExpand === 'function' && imgEl.src && imgEl.style.display !== 'none') {
      onExpand(imgEl.src, currentTitle, `${description} — ${currentCaption || ''}`);
    }
  }

  imgContainer.addEventListener('click', triggerExpand);
  imgContainer.addEventListener('keydown', (e) => {
    if (e.key === 'Enter' || e.key === ' ') {
      e.preventDefault();
      triggerExpand();
    }
  });

  card.update = function (newImageUrl, newCaption, updatedTitle) {
    if (newImageUrl) {
      imgEl.src = newImageUrl;
      imgEl.style.display = 'block';
    } else if (newImageUrl === '') {
      imgEl.removeAttribute('src');
      imgEl.style.display = 'none';
    }
    if (newCaption !== undefined) {
      currentCaption = newCaption;
      captionEl.textContent = newCaption;
    }
    if (updatedTitle) {
      currentTitle = updatedTitle;
      const titleEl = card.querySelector('.viz-title');
      if (titleEl) {
        titleEl.textContent = updatedTitle;
      }
    }
  };

  card.getImageSrc = function () {
    return imgEl.src;
  };

  return card;
}
