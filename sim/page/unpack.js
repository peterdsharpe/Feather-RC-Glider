// The files as sim/pack has written them, unpacked beside the page: `const unpack = featherUnpacker()`; `unpack(name, bytes)` gives a promise of the
// file's own bytes, and takes the packed ones away. A few workers share the files; `unpack.end()` lets them go. sim/build.sh puts the module in.
'use strict';
window.featherUnpacker = () => {
  const MODULE = '@MODULE@', MOST = Math.min(6, Math.max(1, (navigator.hardwareConcurrency || 2) - 1));
  const workers = [];
  let module;
  const work = () => {
    let pack;
    onmessage = async ({ data: { module, name, bytes } }) => {
      pack ||= WebAssembly.instantiate(module, {}).then(made => made.exports);
      try {
        const { memory, room, unpacked, gone } = await pack, from = room(bytes.length);
        new Uint8Array(memory.buffer).set(bytes, from);
        const found = BigInt.asUintN(64, unpacked(from, bytes.length)), at = Number(found >> 32n), size = Number(found & 0xffffffffn);
        if (!size) throw new Error(`${name} is broken. Load the page again.`);
        const out = new Uint8Array(memory.buffer, at, size).slice();
        gone(at, size);
        postMessage({ name, out }, [out.buffer]);
      } catch (e) { postMessage({ name, wrong: String((e && e.message) || e) }); }
    };
  };
  // Each has its files at once, as the page has little time to hand them out one by one: the one with the least to do gets the next
  const unpack = async (name, bytes) => {
    module ||= WebAssembly.compile(Uint8Array.from(atob(MODULE), c => c.charCodeAt(0)));
    const made = await module;
    if (workers.length < MOST) {
      const url = URL.createObjectURL(new Blob([`(${work})()`], { type: 'text/javascript' })), worker = new Worker(url), jobs = new Map();
      worker.onmessage = ({ data: { name, out, wrong } }) => { const job = jobs.get(name); jobs.delete(name); if (out) job.done(out); else job.failed(new Error(wrong)); };
      worker.onerror = e => jobs.forEach(job => job.failed(new Error(e.message || 'A worker did not start.')));
      workers.push({ worker, url, jobs, bytes: 0 });
    }
    const least = workers.reduce((a, b) => (b.bytes < a.bytes ? b : a));
    least.bytes += bytes.length;
    return new Promise((done, failed) => {
      least.jobs.set(name, { done, failed });
      least.worker.postMessage({ module: made, name, bytes }, [bytes.buffer]);
    });
  };
  unpack.end = () => { workers.splice(0).forEach(w => { w.worker.terminate(); URL.revokeObjectURL(w.url); }); };
  return unpack;
};
