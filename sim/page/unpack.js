// The files as sim/pack has written them, unpacked beside the page: `featherUnpack(name, bytes)` gives a promise of the file's own bytes, and takes
// the packed ones away. A few workers share the files, the largest first; `featherUnpack.end()` lets them go. sim/build.sh puts the module in.
'use strict';
window.featherUnpack = (() => {
  const MODULE = '@MODULE@', MOST = 6;
  const waiting = [], workers = [];
  let module;
  const work = () => {
    let pack;
    onmessage = async ({ data: { module, name, bytes } }) => {
      try {
        pack ||= (await WebAssembly.instantiate(module, {})).exports;
        const from = pack.room(bytes.length);
        new Uint8Array(pack.memory.buffer).set(bytes, from);
        const found = BigInt.asUintN(64, pack.unpacked(from, bytes.length)), at = Number(found >> 32n), size = Number(found & 0xffffffffn);
        if (!size) throw new Error(`${name} is broken. Load the page again.`);
        const out = new Uint8Array(pack.memory.buffer, at, size).slice();
        pack.gone(at, size);
        postMessage({ out }, [out.buffer]);
      } catch (e) { postMessage({ wrong: String((e && e.message) || e) }); }
    };
  };
  const next = worker => {
    const k = waiting.reduce((best, w, k) => (w.bytes.length > waiting[best].bytes.length ? k : best), 0), [job] = waiting.splice(k, 1);
    worker.job = job;
    if (job) module.then(module => worker.postMessage({ module, name: job.name, bytes: job.bytes }, [job.bytes.buffer]), job.failed);
  };
  const unpack = (name, bytes) => new Promise((done, failed) => {
    module ||= WebAssembly.compile(Uint8Array.from(atob(MODULE), c => c.charCodeAt(0)));
    waiting.push({ name, bytes, done, failed });
    let free = workers.find(w => !w.job);
    if (!free && workers.length < Math.min(MOST, Math.max(1, (navigator.hardwareConcurrency || 2) - 1))) {
      const url = URL.createObjectURL(new Blob([`(${work})()`], { type: 'text/javascript' }));
      workers.push(free = new Worker(url));
      URL.revokeObjectURL(url);
      free.onmessage = ({ data: { out, wrong } }) => { const { done, failed } = free.job; next(free); if (out) done(out); else failed(new Error(wrong)); };
      free.onerror = e => { const { failed } = free.job; next(free); failed(new Error(e.message || 'A worker did not start.')); };
    }
    if (free) next(free);
  });
  unpack.end = () => { workers.splice(0).forEach(w => w.terminate()); };
  return unpack;
})();
