/* The links also open the original JPEGs without JavaScript. */
(() => {
  const card = document.querySelector('.photo-card');
  const viewer = document.querySelector('.photo-viewer');
  if (!card || !viewer || typeof viewer.showModal !== 'function') return;

  const photos = Array.from(card.querySelectorAll('.photo-strip a'));
  const stage = viewer.querySelector('.photo-stage');
  const photo = stage.querySelector('img');
  const original = viewer.querySelector('.photo-original');
  const title = viewer.querySelector('#photo-title');
  const position = viewer.querySelector('.photo-position');
  let index = 0;
  let start;

  function show(i) {
    index = (i + photos.length) % photos.length;
    const link = photos[index];
    title.textContent = link.dataset.title;
    position.textContent = (index + 1) + ' / ' + photos.length;
    photo.alt = link.querySelector('img').alt;
    photo.src = link.href;
    original.href = link.href;
    original.setAttribute('aria-label', 'Open original JPEG of ' + title.textContent + ' in a new tab');
  }

  card.addEventListener('click', event => {
    const link = event.target.closest('a');
    if (!link || event.defaultPrevented || event.button !== 0 ||
        event.ctrlKey || event.metaKey || event.altKey || event.shiftKey) return;
    event.preventDefault();
    show(link.classList.contains('photo-open') ? 0 : photos.indexOf(link));
    viewer.showModal();
  });

  viewer.querySelector('[data-close]').addEventListener('click', () => viewer.close());
  viewer.querySelector('[data-prev]').addEventListener('click', () => show(index - 1));
  viewer.querySelector('[data-next]').addEventListener('click', () => show(index + 1));
  viewer.addEventListener('keydown', event => {
    if (event.altKey || event.ctrlKey || event.metaKey || event.shiftKey) return;
    if (event.key !== 'ArrowLeft' && event.key !== 'ArrowRight') return;
    event.preventDefault();
    show(index + (event.key === 'ArrowLeft' ? -1 : 1));
  });
  viewer.addEventListener('click', event => {
    if (event.target === viewer) viewer.close();
  });
  viewer.addEventListener('close', () => { start = null; });

  // Leave two-finger pinch gestures and zoomed-in panning to the browser.
  stage.addEventListener('touchstart', event => {
    start = event.touches.length === 1 ? event.touches[0] : null;
  }, { passive: true });
  stage.addEventListener('touchcancel', () => { start = null; });
  stage.addEventListener('touchend', event => {
    if (!start || event.touches.length) return;
    const end = event.changedTouches[0];
    const dx = end.clientX - start.clientX;
    const dy = end.clientY - start.clientY;
    start = null;
    if (window.visualViewport && window.visualViewport.scale > 1.05) return;
    if (Math.abs(dx) >= 36 && Math.abs(dx) > 1.5 * Math.abs(dy)) {
      show(index + (dx < 0 ? 1 : -1));
    }
  }, { passive: true });
})();
