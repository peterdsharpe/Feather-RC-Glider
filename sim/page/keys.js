// The keys on a drawn keyboard, in a color for each thing that they are for: once over the first launch, and then with key K. Keys that are pressed light up on it, and
// Space launches. It extends the flight of flight.js.
'use strict';
(function () {
  const { Flight } = window.FeatherSimulator, { Controls } = window.FeatherParts;
  // What a key is for: its color (page.css) and, on the key, what it does
  const USED = {
    w: ['steer', 'nose down'], s: ['steer', 'nose up'], a: ['steer', 'left'], d: ['steer', 'right'],
    arrowup: ['steer', 'nose down', '↑'], arrowdown: ['steer', 'nose up', '↓'], arrowleft: ['steer', 'left', '←'], arrowright: ['steer', 'right', '→'],
    shiftleft: ['motor', 'more power', 'Shift'], controlleft: ['motor', 'less power', 'Ctrl'], x: ['motor', 'motor off'], ' ': ['motor', 'launch, then hold it to climb', 'Space'],
    c: ['mouse', 'by mouse'], 1: ['see', 'ground'], 2: ['see', 'chase'], 3: ['see', 'onboard'], 4: ['see', 'around'], t: ['steer', 'gyro on, off'], f: ['see', 'forces'], r: ['see', 'air'], p: ['time', 'pause'], b: ['time', 'go back'],
  };
  const MORE = [['E', 'more power'], ['Q', 'less'], ['Z', 'full power: only “Aided” holds it'], ['.', 'trim nose up'], [',', 'nose down'], ['/', 'trim anew'], ['O', 'one step forward'], ['V', 'next view'], ['+ −', 'zoom'], ['H', 'hide the instruments'], ['L', 'lessons'], ['J', 'debrief'], ['N', 'sound'], ['M', 'full screen'], ['K', 'this keyboard']];
  const KINDS = [['steer', 'Steer'], ['motor', 'Motor'], ['mouse', 'Mouse'], ['see', 'See'], ['time', 'Time']];
  const U = 58; // [px] From key to key
  // Rows of [key, its width in keys]; null: a gap
  const ROWS = [
    [0, [['`', 1], ...'1234567890-='].map(k => (Array.isArray(k) ? k : [k, 1]))],
    [1.5, [...'qwertyuiop[]'].map(k => [k, 1])],
    [1.75, [...'asdfghjkl;\''].map(k => [k, 1])],
    [0, [['shiftleft', 2.25], ...[...'zxcvbnm,./'].map(k => [k, 1])]],
    [0, [['controlleft', 1.5], ['', 1.1], ['', 1.1], [' ', 6.2], ['', 1.1], ['', 1.25]]],
  ];
  const ARROWS = [['arrowup', 14.6, 3], ['arrowleft', 13.6, 4], ['arrowdown', 14.6, 4], ['arrowright', 15.6, 4]];

  function keyboard() {
    const cap = (k, x, y, w = 1) => {
      const [kind, does, name = k.toUpperCase()] = USED[k] || [], [px, py, pw, ph] = [x * U + 2, y * U + 2, w * U - 4, U - 4], middle = px + pw / 2;
      return kind ? `<g class="${kind}" data-key="${k}"><rect x="${px}" y="${py}" width="${pw}" height="${ph}" rx="7"/><text x="${middle}" y="${py + 24}" class="name">${name}</text><text x="${middle}" y="${py + 42}">${does}</text></g>` : `<rect x="${px}" y="${py}" width="${pw}" height="${ph}" rx="7"/>`;
    };
    const rows = ROWS.map(([x, keys], y) => { let at = x; return keys.map(([k, w]) => { const s = cap(k, at, y, w); at += w; return s; }).join(''); }).join('');
    // The mouse: its picture, and what it does without a key
    const [x, y] = [14.15 * U, 4];
    const mouse = `<g class="see"><path d="M${x} ${y + 40}v-12a26 26 0 0 1 52 0v44a26 26 0 0 1-52 0z"/><path d="M${x + 26} ${y + 14}v16" class="wheel"/><text x="${x + 60}" y="${y + 26}" class="by">wheel: zoom</text><text x="${x + 60}" y="${y + 66}" class="by">drag: look round</text></g>`;
    return `<svg class="keyboard" viewBox="0 0 ${17.2 * U} ${5 * U}" role="img" aria-label="The keys: ${Object.values(USED).map(([, does], i) => `${Object.keys(USED)[i].trim() || 'space'} ${does}`).join(', ')}">${rows}${ARROWS.map(a => cap(...a)).join('')}${mouse}</svg>`;
  }

  Object.assign(Flight, { keyboard, cap: (kind, name) => `<kbd class="${kind}">${name}</kbd>` });
  Object.assign(Flight.prototype, {
    keys(on) {
      if (this.keyed) this.keyed.remove();
      this.keyed = null;
      this.prefs.knows = true;
      this.save();
      if (!on) return this.stage.focus({ preventScroll: true });
      const el = this.keyed = document.createElement('div');
      el.className = 'glass keys';
      el.innerHTML = `<button type="button" class="close" data-do="keys" title="Key Esc">Close</button><div class="kinds">${KINDS.map(([kind, name]) => `<span class="${kind}">${name}</span>`).join('')}</div>${keyboard()}<div class="bar">${this.ready ? `<button type="button" data-do="throw"><b>Launch</b> ${Flight.cap('motor', 'Space')}</button>` : ''}${this.before ? '' : `<button type="button" data-do="full">Full screen ${Flight.cap('see', 'M')}</button>`}</div>
        <details><summary>More keys</summary><p>${MORE.map(([k, v]) => `<span><kbd>${k}</kbd> ${v}</span>`).join('')}</p></details>`;
      this.stage.append(el);
    },
    // A key goes down or up on the drawing
    lit(k, on) { const q = this.keyed && [...this.keyed.querySelectorAll('[data-key]')].find(g => g.dataset.key === k); if (q) q.classList.toggle('down', on); },
  });
})();
