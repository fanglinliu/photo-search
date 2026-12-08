const categories = ['All', 'Nature', 'Wildlife', 'Architecture', 'Food', 'Space'];
const element = (id) => document.getElementById(id);
const form = element('search-form');
const query = element('query');
const clearQuery = element('clear-query');
const filters = element('filters');
const grid = element('photo-grid');
const count = element('result-count');
const empty = element('empty-state');
const resetSearch = element('reset-search');
const retrySearch = element('retry-search');
const cardTemplate = element('card-template');
const details = element('photo-details');

let photosById;
let activeCategory = 'All';
let searchTimer;
let searchController;

function httpsUrl(value) {
  try {
    const url = new URL(value);
    return url.protocol === 'https:' ? url.href : undefined;
  } catch {
    return undefined;
  }
}

function isPhoto(photo) {
  return photo &&
    typeof photo.id === 'string' && photo.id.length > 0 &&
    typeof photo.title === 'string' &&
    categories.slice(1).includes(photo.category) &&
    Array.isArray(photo.tags) && photo.tags.every((tag) => typeof tag === 'string') &&
    typeof photo.src === 'string' && /^images\/[a-z0-9-]+\.(?:jpe?g|png|webp)$/i.test(photo.src) &&
    Number.isSafeInteger(photo.width) && photo.width > 0 &&
    Number.isSafeInteger(photo.height) && photo.height > 0 &&
    typeof photo.creator === 'string' && typeof photo.license === 'string' &&
    httpsUrl(photo.licenseUrl) && httpsUrl(photo.sourceUrl);
}

function showPhoto(photo) {
  const image = element('detail-image');
  image.src = photo.src;
  image.alt = photo.title;
  element('photo-title').textContent = photo.title;
  element('photo-category').textContent = photo.category;
  element('photo-creator').textContent = photo.creator;

  const license = element('photo-license');
  license.textContent = photo.license;
  license.href = httpsUrl(photo.licenseUrl);
  element('photo-source').href = httpsUrl(photo.sourceUrl);
  element('photo-download').href = photo.src;
  details.showModal();
}

function createCard(photo, index) {
  const card = cardTemplate.content.cloneNode(true);
  const image = card.querySelector('.card-image');
  image.loading = index < 4 ? 'eager' : 'lazy';
  image.width = photo.width;
  image.height = photo.height;
  image.src = photo.src;
  card.querySelector('.card-title').textContent = photo.title;
  card.querySelector('.card-category').textContent = photo.category;
  card.querySelector('button').addEventListener('click', () => showPhoto(photo));
  return card;
}

function showEmptyState(heading, message, action) {
  element('empty-heading').textContent = heading;
  element('empty-message').textContent = message;
  resetSearch.hidden = action !== resetSearch;
  retrySearch.hidden = action !== retrySearch;
  empty.hidden = false;
}

function renderPhotos(results) {
  const cards = document.createDocumentFragment();
  results.forEach((photo, index) => cards.append(createCard(photo, index)));
  grid.replaceChildren(cards);
  grid.removeAttribute('aria-busy');
  count.textContent = `${results.length} ${results.length === 1 ? 'photo' : 'photos'}`;
  empty.hidden = results.length > 0;
  if (!results.length) {
    showEmptyState('No photos found', 'Try a different description or category.', resetSearch);
  }
}

async function searchPhotos(description, category, signal) {
  try {
    const response = await fetch('api/search', {
      method: 'POST',
      mode: 'same-origin',
      headers: { 'Content-Type': 'application/json', Accept: 'application/json' },
      body: JSON.stringify({ query: description, category }),
      signal,
    });
    if (!response.ok) throw new Error('Search failed');
    const ids = (await response.json())?.ids;
    if (!Array.isArray(ids) || ids.some((id) => !photosById.has(id)) || new Set(ids).size !== ids.length) {
      throw new Error('Invalid search results');
    }
    if (signal.aborted) return;
    renderPhotos(ids.map((id) => photosById.get(id)));
  } catch {
    if (signal.aborted) return;
    grid.removeAttribute('aria-busy');
    count.textContent = 'Search unavailable';
    showEmptyState('Could not search photos', 'Try again in a moment.', retrySearch);
  }
}

function updateResults(delay = 0) {
  clearQuery.hidden = query.value === '';
  for (const button of filters.children) {
    button.setAttribute('aria-pressed', String(button.textContent === activeCategory));
  }
  if (!photosById) return;

  clearTimeout(searchTimer);
  searchController?.abort();
  searchController = undefined;

  const description = query.value.trim();
  const category = activeCategory;
  if (!description) {
    renderPhotos([...photosById.values()].filter((photo) => category === 'All' || photo.category === category));
    return;
  }

  count.textContent = 'Searching photos…';
  grid.setAttribute('aria-busy', 'true');
  grid.replaceChildren();
  empty.hidden = true;

  const controller = new AbortController();
  searchController = controller;
  if (delay) {
    searchTimer = setTimeout(() => searchPhotos(description, category, controller.signal), delay);
  } else {
    searchPhotos(description, category, controller.signal);
  }
}

function showResults() {
  element('collection-title').focus({ preventScroll: true });
  element('collection').scrollIntoView({ block: 'start' });
}

for (const category of categories) {
  const button = document.createElement('button');
  button.type = 'button';
  button.textContent = category;
  button.setAttribute('aria-pressed', String(category === activeCategory));
  button.addEventListener('click', () => {
    activeCategory = category;
    updateResults();
  });
  filters.append(button);
}

form.addEventListener('submit', (event) => {
  event.preventDefault();
  updateResults();
  showResults();
});

query.addEventListener('input', () => updateResults(300));
clearQuery.addEventListener('click', () => {
  query.value = '';
  updateResults();
  query.focus();
});

for (const button of document.querySelectorAll('[data-query]')) {
  button.addEventListener('click', () => {
    query.value = button.dataset.query;
    activeCategory = 'All';
    updateResults();
    showResults();
  });
}

resetSearch.addEventListener('click', () => {
  query.value = '';
  activeCategory = 'All';
  updateResults();
  query.focus();
});

retrySearch.addEventListener('click', () => {
  updateResults();
  showResults();
});

async function loadPhotos() {
  try {
    const response = await fetch('photos.json');
    if (!response.ok) throw new Error('Could not load catalog');
    const catalog = await response.json();
    if (!Array.isArray(catalog) || !catalog.length || !catalog.every(isPhoto)) {
      throw new Error('Invalid photo catalog');
    }

    const entries = new Map(catalog.map((photo) => [photo.id, photo]));
    if (entries.size !== catalog.length) throw new Error('Duplicate photo IDs');
    photosById = entries;
    updateResults();
  } catch {
    count.textContent = 'Collection unavailable';
    showEmptyState('Could not load photos', 'Reload the page to try again.');
  }
}

loadPhotos();
