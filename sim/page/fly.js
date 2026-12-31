// The tab "Fly" as it is before anything is loaded: a picture, what will be downloaded, and a button. Part of index.html (make_package.py);
// the rest of sim/page, the module and its files come as scripts of feather-sim/, since a page opened from a folder may not fetch.
'use strict';
(function () {
  const { TABS, kit } = window.Explorer, { F, esc, f } = kit;
  const d = F.designs[F.order[0]], have = d.package.simulator; // { parts: [[name, bytes, scripts]], bytes, version, still }
  const FOLDER = 'feather-sim/', AT_ONCE = 4;
  if (!have) {
    document.querySelector('[role=tab][aria-controls=fly]').remove();
    document.getElementById('fly').remove();
    return;
  }
  const NEEDS = 'It draws with WebGPU, which this browser does not offer. These do: Chrome and Edge on Windows, macOS and Android; Safari 26 or later; Firefox 141 or later on Windows.';

  // One script of the folder. It hands what it carries to FEATHER_SIM.put, or is code
  const script = src => new Promise((done, failed) => {
    const s = document.createElement('script');
    s.src = `${FOLDER}${src.split('/').map(encodeURIComponent).join('/')}?${have.version}`;
    s.onload = () => { s.remove(); done(); };
    s.onerror = () => { s.remove(); failed(new Error(`${FOLDER}${src} did not load. Check the connection, and start again.`)); };
    document.head.append(s);
  });

  // What holds for the next start only, as sim/page/controls.js keeps it: `picture`, its level; `start`: at once
  function once(what) {
    try {
      if (what) localStorage.setItem('feather-sim.once', JSON.stringify(what)); else return JSON.parse(localStorage.getItem('feather-sim.once')) || {};
    } catch { /* Not allowed here */ }
    return {};
  }

  function browser() {
    const all = navigator.userAgent, of = [['Edge', /Edg\w*\/(\d+)/], ['Opera', /OPR\/(\d+)/], ['Firefox', /Firefox\/(\d+)/], ['Chrome', /Chrome\/(\d+)/], ['Safari', /Version\/(\d+).*Safari/]].find(b => b[1].test(all));
    return of ? [of[0], of[1].exec(all)[1]] : ['this browser', ''];
  }

  async function bytesOf(text) {
    if (Uint8Array.fromBase64) return Uint8Array.fromBase64(text);
    const all = atob(text), out = new Uint8Array(all.length);
    for (let k = 0; k < all.length; k++) out[k] = all.charCodeAt(k);
    return out;
  }

  // Everything the simulator needs, by name: bytes, and pictures decoded. `tell(share, what)` as it goes
  async function load(tell, ended) {
    const waiting = new Map(), files = new Map();
    window.FEATHER_SIM = { put: (name, part, text) => waiting.set(`${name}/${part}`, text) };
    const parts = have.parts.filter(p => p[0] !== 'page' || !window.FeatherSimulator).flatMap(([name, bytes, scripts]) => Array.from({ length: scripts }, (_, k) => ({ name, k, scripts, bytes: bytes / scripts })));
    let got = 0;
    const unpack = async (name, scripts) => {
      if (name === 'page') return; // Code: it has run
      const pieces = [];
      for (let k = 0; k < scripts; k++) { pieces.push(await bytesOf(waiting.get(`${name}/${k}`))); waiting.delete(`${name}/${k}`); }
      const blob = new Blob(pieces);
      if (/\.(jpg|png|webp|avif)$/.test(name)) return files.set(name, await createImageBitmap(blob, { premultiplyAlpha: 'none', colorSpaceConversion: 'none' }));
      const body = name.endsWith('.gz') ? blob.stream().pipeThrough(new DecompressionStream('gzip')) : blob.stream();
      files.set(name.replace(/\.gz$/, ''), new Uint8Array(await new Response(body).arrayBuffer()));
    };
    const missing = new Map(have.parts.map(([name, , scripts]) => [name, scripts])), unpacked = []; // Each file as soon as all of it is here
    const next = async () => {
      for (let p; !ended() && (p = parts.shift());) {
        await script(p.scripts > 1 ? `${p.name}.${p.k}.js` : `${p.name}.js`);
        missing.set(p.name, missing.get(p.name) - 1);
        if (!missing.get(p.name)) { unpacked.push(unpack(p.name, p.scripts)); unpacked[unpacked.length - 1].catch(() => {}); } // Heard below
        got += p.bytes;
        tell(Math.min(1, got / have.bytes), `${f(got / 1e6, 0)} of ${f(have.bytes / 1e6, 0)} MB`);
      }
    };
    await Promise.all(Array.from({ length: AT_ONCE }, next));
    if (ended()) return null;
    tell(1, 'Unpacking');
    performance.mark('feather loaded');
    await Promise.all(unpacked);
    delete window.FEATHER_SIM;
    performance.mark('feather unpacked');
    return files;
  }

  TABS.fly = el => {
    el.innerHTML = `<h2>Fly it</h2>
      <p>Fly Feather over the meadow of Urnerboden, a high valley in Switzerland, by keyboard, mouse, touch, joystick, or an RC transmitter on USB. The flight model computes the airplane’s forces from this design’s own shape, masses, and airfoils.</p>
      <div class="viewer fly"><div class="stage start">${have.still ? `<img alt="Feather over the meadow in the simulator" src="${FOLDER}${have.still}?${have.version}">` : ''}
        <div class="begin"><button type="button" data-start>Start flying</button><p data-say></p><progress max="1" value="0" hidden></progress></div></div></div>
      <p class="meta">The valley is made from open data of the Swiss Federal Office of Topography, swisstopo.</p>${have.credits ? `<details><summary class="meta">Sources and licenses of all that the simulator loads</summary>${have.credits.map(p => `<p class="meta">${p}</p>`).join('')}</details>` : ''}`;
    const box = el.querySelector('.fly'), say = el.querySelector('[data-say]'), button = el.querySelector('[data-start]'), bar = el.querySelector('progress');
    const first = `Downloads ${f(have.bytes / 1e6, 0)} MB${location.protocol === 'file:' ? ' from this folder' : ''}. A computer with a graphics card gives the best picture.`;
    say.textContent = first;
    if (!navigator.gpu) { button.hidden = true; say.textContent = NEEDS; return; }
    let gone = false;
    const viewer = box.viewer = { dispose: () => { gone = true; } }; // As the 3D view, for the page to dispose of
    const back = (text, start, failed) => {
      TABS.fly(el);
      const says = el.querySelector('[data-say]'), again = el.querySelector('[data-start]'), [, lost, wrong] = /^(?:lost: (\w*)|picture: ([^]*))/.exec(failed || '') || [];
      if (text) says.textContent = text;
      if (start) again.textContent = start;
      if (lost != null) {
        // The graphics driver stopped. A page that this happened to may get no graphics card for a while, and does once it is loaded again
        says.textContent = 'The graphics driver stopped, and the simulator with it. Your settings are kept. Once the page is loaded again, the simulator starts by itself, with a simpler picture.';
        again.textContent = 'Reload the page';
        again.onclick = () => {
          once({ picture: { ultra: 'high', high: 'medium' }[lost] || 'low', start: true });
          location.hash = 'tab=fly';
          location.reload();
        };
        return;
      }
      if (!wrong) return;
      // Something of the picture could not be made: the way out, and the error for whoever wants to report it
      const [name, version] = browser(), others = ['Chrome', 'Edge'].filter(b => b !== name);
      says.textContent = `The simulator cannot draw its picture in ${name}${version ? ` ${version}` : ''} on this computer. ${others.join(' or ')} may work.`;
      again.textContent = 'Try again';
      const copy = Object.assign(document.createElement('button'), { type: 'button', textContent: 'Copy the error text' });
      copy.dataset.copy = `${wrong}\n${navigator.userAgent}`;
      copy.onclick = () => navigator.clipboard.writeText(copy.dataset.copy).then(() => { copy.textContent = 'Copied'; }, () => { says.textContent = copy.dataset.copy; });
      says.after(copy);
    };
    const { start, ...rest } = once(); // `start`: by itself, after the driver stopped
    button.onclick = async () => {
      button.hidden = true; bar.hidden = false;
      viewer.stays = true; // Not drawn anew by a change of the window's size, while it loads
      try {
        performance.mark('feather start');
        const files = await load((share, what) => { bar.value = share; say.textContent = what; }, () => gone);
        if (!files || gone) return;
        say.textContent = 'Building the valley';
        await new Promise(requestAnimationFrame);
        await window.FeatherSimulator.start(box, { files, design: d, kit, ended: back, tell: share => { bar.value = share; } });
      } catch (e) {
        console.error(e);
        if (gone) return;
        if (/^(lost|picture): /.test(String(e))) back(null, null, String(e));
        else if (start && /adapter/i.test(String(e))) back('The graphics driver stopped, and the browser now offers no graphics card. Close all of its windows, open it again, and start once more.');
        else back(`${/adapter|WebGPU/i.test(String(e)) ? `${NEEDS} It said: ` : 'It could not start: '}${String((e && e.message) || e)}`);
      }
    };
    if (start) { once(rest); button.click(); }
  };
})();
