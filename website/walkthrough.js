(() => {
  const slides = Array.from(document.querySelectorAll('.slide'));
  const count = document.getElementById('step-count');
  const topic = document.getElementById('step-topic');
  const fill = document.getElementById('progress-fill');
  const progress = document.querySelector('.progress-track');
  const back = document.getElementById('back-button');
  const next = document.getElementById('next-button');
  const end = document.getElementById('lesson-end');
  const restart = document.getElementById('restart-button');
  let active = 0;
  let finished = false;

  function makeMatrix(host, rows, cols, value, rowClass) {
    for (let i = 0; i < rows; i += 1) {
      const row = document.createElement('div');
      row.className = rowClass;
      for (let j = 0; j < cols; j += 1) {
        const cell = document.createElement('span');
        cell.textContent = value;
        row.appendChild(cell);
      }
      host.appendChild(row);
    }
  }
  makeMatrix(document.getElementById('uniform-matrix'), 5, 6, '2/15', 'uniform-row');
  makeMatrix(document.getElementById('u-matrix'), 5, 5, '16/25', 'u-row');

  function render() {
    slides.forEach((slide, index) => {
      const shown = index === active;
      slide.hidden = !shown;
      slide.setAttribute('aria-hidden', String(!shown));
    });
    const current = slides[active];
    count.textContent = String(active + 1).padStart(2, '0') + ' / ' + slides.length;
    topic.textContent = current.dataset.topic;
    fill.style.width = (((active + 1) / slides.length) * 100) + '%';
    progress.setAttribute('aria-valuemax', String(slides.length));
    progress.setAttribute('aria-valuenow', String(active + 1));
    back.disabled = active === 0;
    next.textContent = active === slides.length - 1 ? 'Finish' : 'Next';
    const arrow = document.createElement('span');
    arrow.setAttribute('aria-hidden', 'true');
    arrow.textContent = active === slides.length - 1 ? '✓' : '→';
    next.appendChild(arrow);
    end.hidden = !finished;
  }

  function move(step) {
    if (finished && step > 0) return;
    if (active === slides.length - 1 && step > 0) {
      finished = true;
    } else {
      active = Math.max(0, Math.min(slides.length - 1, active + step));
    }
    render();
  }
  back.addEventListener('click', () => {
    if (finished) finished = false;
    move(-1);
  });
  next.addEventListener('click', () => move(1));
  restart.addEventListener('click', () => {
    active = 0;
    finished = false;
    render();
  });
  document.addEventListener('keydown', (event) => {
    if (event.altKey || event.ctrlKey || event.metaKey) return;
    if (event.key === 'ArrowRight') move(1);
    if (event.key === 'ArrowLeft') {
      if (finished) finished = false;
      move(-1);
    }
  });
  render();
})();
