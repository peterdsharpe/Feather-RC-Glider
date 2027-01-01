// The tab "Fly" as it is before anything is loaded: a picture, what will be downloaded, and a button. Part of index.html (make_package.py);
// the rest of sim/page, the module and its files come as scripts of feather-sim/, since a page opened from a folder may not fetch.
'use strict';
(function () {
  const { TABS, kit } = window.Explorer, { F, esc, f } = kit;
  const d = F.designs[F.order[0]], have = d.package.simulator; // { parts: [[name, bytes, scripts, mark of its content]], bytes, still }
  const FOLDER = 'feather-sim/', AT_ONCE = 4;
  if (!have) {
    document.querySelector('[role=tab][aria-controls=fly]').remove();
    document.getElementById('fly').remove();
    return;
  }
  const NEEDS = 'It draws with WebGPU, which this browser does not offer. These do: Chrome and Edge on Windows, macOS and Android; Safari 26 or later; Firefox 141 or later on Windows.';

  const CODE = { page: 'FeatherSimulator', unpack: 'featherUnpacker' }; // Scripts that run, and do not carry a file; and what each leaves

  // One script of the folder. It hands what it carries to FEATHER_SIM.put, or is code
  const script = (src, mark) => new Promise((done, failed) => {
    const s = document.createElement('script');
    s.src = `${FOLDER}${src.split('/').map(encodeURIComponent).join('/')}?${mark}`;
    s.onload = () => { s.remove(); done(); };
    s.onerror = () => { s.remove(); failed(new Error(`${FOLDER}${src} did not load. Check the connection, and start again.`)); };
    document.head.append(s);
  });

  // The files of the last visit, by name and content: GitHub's pages are kept by browsers for ten minutes only, and every release makes all of them new to it.
  // None for a page opened from a folder, whose files are here already, or where the browser keeps nothing
  const SERVED = location.protocol !== 'file:', KEPT = 'feather-sim', place = ([name, , , mark]) => `${new URL(FOLDER, location.href).pathname}${name}?${mark}`;
  const kept = async () => {
    try {
      if (!SERVED) throw 0;
      const cache = await Promise.race([caches.open(KEPT), new Promise((_, failed) => setTimeout(failed, 5000))]), here = new Set((await cache.keys()).map(r => { const u = new URL(r.url); return u.pathname + u.search; }));
      return { here: new Map(have.parts.filter(p => here.has(place(p))).map(p => [p[0], p])), of: p => cache.match(place(p)).then(r => r && r.blob()).catch(() => null), keep: (p, blob) => cache.put(place(p), new Response(blob)).catch(() => {}), old: () => { const now = new Set(have.parts.map(place)); for (const k of here) if (!now.has(k)) cache.delete(k); } };
    } catch { return { here: new Map(), keep: () => {}, old: () => {} }; }
  };

  // Whether a file is the one that the page was made with, to the last bit: a broken one would be kept, and break every start
  const sound = async ([, bytes, , mark], blob) => {
    if (!blob || blob.size !== bytes) return false;
    if (!SERVED || !crypto.subtle) return true;
    const sum = new Uint8Array(await crypto.subtle.digest('SHA-256', await blob.arrayBuffer()));
    return Array.from(sum.slice(0, mark.length / 2), b => b.toString(16).padStart(2, '0')).join('') === mark;
  };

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

  // Everything the simulator needs, each file on its way at once: `files` is a Map of names to promises of bytes, of pictures decoded, and of the module
  // compiled; `code` is fulfilled when the page's scripts have run, and `all` when nothing is missing. It is rejected with the first that failed, or once
  // `ended()`, and so are then all that are still to come. `tell(share, what)` as they arrive
  function load(tell, ended) {
    const waiting = new Map(), files = new Map(), jobs = new Map(), nameOf = p => p[0].replace(/\.pack$/, '.bin').replace(/\.gz$/, '');
    let unpacker, quiet;
    window.FEATHER_SIM = { put: (name, part, text) => waiting.set(`${name}/${part}`, text) };
    const code = have.parts.filter(p => CODE[p[0]] && !window[CODE[p[0]]]).map(p => [p, script(`${p[0]}.js`, p[3])]);
    for (const p of have.parts.filter(p => !CODE[p[0]])) {
      const file = new Promise((done, failed) => jobs.set(p, { done, failed }));
      file.catch(() => {}); // Heard by who waits for it, and by `all`
      files.set(nameOf(p), file);
    }
    const unpack = async (name, blob) => {
      if (/\.(jpg|png|webp|avif)$/.test(name)) return createImageBitmap(blob, { premultiplyAlpha: 'none', colorSpaceConversion: 'none' });
      if (name.endsWith('.wasm.gz')) return WebAssembly.compile(await new Response(blob.stream().pipeThrough(new DecompressionStream('gzip'))).arrayBuffer());
      const bytes = new Uint8Array(await blob.arrayBuffer());
      if (!name.endsWith('.pack')) return bytes;
      await Promise.all(code.map(c => c[1]));
      return (unpacker ||= window.featherUnpacker())(name, bytes);
    };
    const arrived = async p => {
      const [name, , scripts] = p, pieces = [];
      for (let k = 0; k < scripts; k++) { pieces.push(await bytesOf(waiting.get(`${name}/${k}`) || '')); waiting.delete(`${name}/${k}`); }
      const blob = new Blob(pieces);
      if (!await sound(p, blob)) throw new Error(`${FOLDER}${name} arrived broken. Check the connection, and start again.`);
      return blob;
    };
    const run = async () => {
      const cache = await kept(), ready = (p, blob) => unpack(p[0], blob).then(jobs.get(p).done, jobs.get(p).failed);
      const had = await Promise.all([...jobs.keys()].map(async p => { const blob = cache.here.has(p[0]) && await cache.of(p); return [p, await sound(p, blob) && blob]; }));
      had.filter(q => q[1]).sort((a, b) => b[0][1] - a[0][1]).forEach(q => ready(...q)); // The largest first, as they share the processor
      const news = had.filter(q => !q[1]).map(q => q[0]);
      const bytes = [...news, ...code.map(c => c[0])].reduce((sum, p) => sum + p[1], 0), missing = new Map(news.map(p => [p, p[2]]));
      const scripts = news.flatMap(p => Array.from({ length: p[2] }, (_, k) => [p, k]));
      let got = 0;
      // A connection that falls silent never fails: then he is told what to do
      const silent = () => { clearTimeout(quiet); quiet = setTimeout(() => tell(got / bytes, 'The connection is slow or has stopped. If nothing changes, load the page again: the files that are here already are kept.'), 30000); };
      silent();
      const more = n => { got += n; silent(); tell(got < bytes - 1 ? got / bytes : 1, `${f(got / 1e6, 0)} of ${f(bytes / 1e6, 0)} MB`); };
      const next = async () => {
        for (let s; !ended() && (s = scripts.shift());) {
          const [p, k] = s, [name, bytes, count, mark] = p;
          await script(count > 1 ? `${name}.${k}.js` : `${name}.js`, mark);
          missing.set(p, missing.get(p) - 1);
          if (!missing.get(p)) { // Each file as soon as all of it is here
            const blob = await arrived(p);
            cache.keep(p, blob);
            ready(p, blob);
          }
          more(bytes / count);
        }
      };
      await Promise.all([...code.map(([p, done]) => done.then(() => more(p[1]))), ...Array.from({ length: AT_ONCE }, next)]);
      if (ended()) throw 'stopped';
      clearTimeout(quiet);
      performance.mark('feather loaded');
      await Promise.all(files.values());
      performance.mark('feather unpacked');
      cache.old();
    };
    const all = run();
    all.catch(e => { clearTimeout(quiet); jobs.forEach(job => job.failed(e)); }).then(() => unpacker && unpacker.end());
    return { files, all, code: Promise.all(code.map(c => c[1])) };
  }

  TABS.fly = el => {
    el.innerHTML = `<h2>Fly it</h2>
      <p>Fly Feather over the meadow of Urnerboden, a high valley in Switzerland, by keyboard, mouse, touch, joystick, or an RC transmitter on USB. The flight model computes the airplane’s forces from this design’s own shape, masses, and airfoils.</p>
      <div class="viewer fly"><div class="stage start">${have.still ? `<img alt="Feather over the meadow in the simulator" src="${FOLDER}${have.still}">` : ''}
        <div class="begin"><button type="button" data-start>Start flying</button><p data-say></p><progress max="1" value="0" hidden></progress></div></div></div>
      <p class="meta">The valley is made from open data of the Swiss Federal Office of Topography, swisstopo.</p>${have.credits ? `<details><summary class="meta">Sources and licenses of all that the simulator loads</summary>${have.credits.map(p => `<p class="meta">${p}</p>`).join('')}</details>` : ''}`;
    const box = el.querySelector('.fly'), say = el.querySelector('[data-say]'), button = el.querySelector('[data-start]'), bar = el.querySelector('progress');
    const first = `Downloads ${f(have.bytes / 1e6, 0)} MB${location.protocol === 'file:' ? ' from this folder' : ''}. A computer with a graphics card gives the best picture.`;
    say.textContent = first;
    kept().then(({ here }) => {
      if (!here.size || say.textContent !== first) return;
      const left = have.parts.reduce((sum, p) => sum + (here.has(p[0]) ? 0 : p[1]), 0) / 1e6;
      say.textContent = left < 1 ? 'Ready: its files are still here from last time.' : `Downloads ${f(left, 0)} MB: the rest is still here from last time.`;
    });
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
        navigator.gpu.requestAdapter({ powerPreference: 'high-performance' }).catch(() => {}); // Awake by when the module asks
        let share = [1, 0], failed = false; // Of the files, and of what is made of them meanwhile
        const show = what => { bar.value = share[0] < 1 ? (2 * share[0] + share[1]) / 3 : share[1]; say.textContent = share[0] < 1 ? what : 'Building the valley'; };
        const { files, all, code } = load((loaded, what) => { share[0] = loaded; show(what); }, () => gone);
        all.catch(() => { failed = true; });
        const begin = async () => {
          await code;
          if (!gone) await window.FeatherSimulator.start(box, { files, design: d, kit, ended: back, gone: () => gone || failed, tell: made => { share[1] = made; show(say.textContent); } });
        };
        await Promise.all([all, begin()]); // Whichever fails first
      } catch (e) {
        if (gone) return;
        console.error(e);
        if (/^(lost|picture): /.test(String(e))) back(null, null, String(e));
        else if (start && /adapter/i.test(String(e))) back('The graphics driver stopped, and the browser now offers no graphics card. Close all of its windows, open it again, and start once more.');
        else back(`${/adapter|WebGPU/i.test(String(e)) ? `${NEEDS} It said: ` : 'It could not start: '}${String((e && e.message) || e)}`);
      }
    };
    if (start) { once(rest); button.click(); }
  };
})();
