"""The tab Fly of a package in a Firefox of its own on Windows (a new profile, minimized): what pace it holds. On the graphics
card that Windows gives Firefox, whatever is asked for. Without a
window Firefox has no canvas for WebGPU, and a minimized one gets no animation frames: they are made up here, sixty a second.

    /home/psharpe/gh/aerozoo-talk/.venv/bin/python sim/dev/firefox.py build/feather-A-fly [--burden 4000] [--seconds 25]"""
import argparse, functools, http.server, json, queue, sys, threading
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from chrome import LOOK, _powershell, turn  # noqa: E402

EXE = r"C:\Program Files\Mozilla Firefox\firefox.exe"
PREFS = {"browser.shell.checkDefaultBrowser": False, "datareporting.policy.dataSubmissionEnabled": False, "app.update.enabled": False, "browser.aboutwelcome.enabled": False}
SCRIPT = """<script>
const say = o => fetch('/said', { method: 'POST', body: JSON.stringify(o) }), BURDEN = %d; let device;
addEventListener('error', e => say({ error: e.message })); addEventListener('unhandledrejection', e => say({ error: String(e.reason) + (e.reason && e.reason.stack || '') }));
addEventListener('load', async () => {
  say({ page: 'loaded', WebGPU: !!navigator.gpu });
  Object.defineProperty(document, 'hidden', { get: () => false }); Object.defineProperty(document, 'visibilityState', { get: () => 'visible' });
  const ask = GPUAdapter.prototype.requestDevice; GPUAdapter.prototype.requestDevice = async function (...a) { device = await ask.apply(this, a); device.addEventListener('uncapturederror', e => say({ error: 'WebGPU: ' + e.error.message.slice(0, 1500) })); return device; };
  const asked = [], bell = new MessageChannel(), first = performance.now(); let k = 0;
  bell.port1.onmessage = () => { const now = performance.now(), at = Math.floor((now - first) * 0.06); if (at > k) { k = at; for (const f of asked.splice(0)) f(first + k / 0.06); } bell.port2.postMessage(0); };
  window.requestAnimationFrame = f => asked.push(f); bell.port2.postMessage(0);
  document.querySelector('[data-start]').click();
  const start = performance.now();
  while (!document.querySelector('.fly.flying')) { if (performance.now() - start > 110000) return say({ error: document.querySelector('#fly').textContent }); await new Promise(r => setTimeout(r, 50)); }
  const flight = document.querySelector('.fly').viewer; say({ seconds: (performance.now() - start) / 1000, first: flight.sim.pace(), card: flight.card, start: performance.getEntriesByType('mark').map(m => `${m.name.slice(8)} ${Math.round(m.startTime)}`).join(', ') });
  if (BURDEN) {  // Work of its own ahead of each picture, for the graphics card alone
    const module = device.createShaderModule({ code: `@group(0) @binding(0) var<storage, read_write> out: array<f32>;
      @compute @workgroup_size(64) fn main(@builtin(global_invocation_id) id: vec3u) { var x = f32(id.x) * 0.001; for (var i = 0; i < ${BURDEN}; i++) { x = fract(sin(x) * 43.7 + 0.1); } out[id.x] = x; }` });
    const pipeline = await device.createComputePipelineAsync({ layout: 'auto', compute: { module, entryPoint: 'main' } }), buffer = device.createBuffer({ size: 4 * 64 * 16384, usage: GPUBufferUsage.STORAGE });
    const group = device.createBindGroup({ layout: pipeline.getBindGroupLayout(0), entries: [{ binding: 0, resource: { buffer } }] }), draw = flight.sim.draw;
    const work = () => { const e = device.createCommandEncoder(), p = e.beginComputePass(); p.setPipeline(pipeline); p.setBindGroup(0, group); p.dispatchWorkgroups(16384); p.end(); device.queue.submit([e.finish()]); };
    const t = performance.now(); for (let i = 0; i < 100; i++) work(); await device.queue.onSubmittedWorkDone(); say({ burden: (performance.now() - t) / 100 });
    flight.sim.draw = function (dt) { work(); draw.call(this, dt); };
  }
  flight.throwIt();
  for (let k = 0; k < %d; k++) {
    const gaps = [], end = performance.now() + 5000; let last = performance.now(), n = 0;
    const due = flight.sim.due; flight.sim.due = function (t) { const yes = due.call(this, t); if (yes) { gaps.push(performance.now() - last); last = performance.now(); } n++; return yes; };
    while (performance.now() < end) await new Promise(requestAnimationFrame);
    delete flight.sim.due; gaps.sort((a, b) => a - b);
    await say({ pictures: gaps.length / 5, refreshes: n / 5, median: gaps[gaps.length >> 1], late: gaps[Math.floor(gaps.length * .95)], longest: gaps[gaps.length - 1], pace: flight.sim.pace() });
  }
  { const [low, high] = %s; await say(high - low < 8 ? { error: `the canvas has one color: green ${low} to ${high}` } : { canvas: `green from ${low} to ${high}` }); }
  say({ done: flight.sim.times() + ' canvas ' + flight.canvas.width + ' x ' + flight.canvas.height });
});</script></body>"""


def main():
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("package", type=Path)
    a.add_argument("--seconds", type=int, default=25)
    a.add_argument("--burden", type=int, default=0, help="steps of a computation that the graphics card does besides: a slower one")
    a = a.parse_args()
    said, script = queue.Queue(), SCRIPT % (a.burden, a.seconds // 5, LOOK)

    class Page(http.server.SimpleHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def do_GET(self):
            if self.path.split("?")[0] != "/index.html":
                return super().do_GET()
            head, _, tail = (a.package / "index.html").read_text().rpartition("</body>")
            body = ((head or tail) + script).encode()
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_POST(self):
            said.put(json.loads(self.rfile.read(int(self.headers["Content-Length"]))))
            self.send_response(204)
            self.end_headers()

    server = http.server.ThreadingHTTPServer(("0.0.0.0", 0), functools.partial(Page, directory=str(a.package.resolve())))
    threading.Thread(target=server.serve_forever, daemon=True).start()
    folder = "$env:TEMP\\feather-firefox-rig"
    good = False
    with turn(True):
        try:
            prefs = "; ".join(f'user_pref("{k}", {json.dumps(v)})' for k, v in PREFS.items()) + ";"
            _powershell(f"New-Item -ItemType Directory -Force {folder} | Out-Null; Set-Content {folder}\\user.js '{prefs}'")
            _powershell(f"Start-Process -WindowStyle Minimized '{EXE}' -ArgumentList \"-no-remote -width 1920 -height 1080 -profile {folder} http://localhost:{server.server_address[1]}/index.html#tab=fly\"")
            while True:
                o = said.get(timeout=150)
                print({k: round(v, 1) if isinstance(v, float) else v for k, v in o.items()}, flush=True)
                if "done" in o or "error" in o:
                    good = "done" in o
                    break
        except queue.Empty:
            print("Firefox said nothing more")
        finally:  # That one and its children, by its own folder
            _powershell("$own = Get-CimInstance Win32_Process -Filter \"Name='firefox.exe'\" | Where-Object { $_.CommandLine -like '*feather-firefox-rig*' }; foreach ($p in $own) { "
                        "Get-CimInstance Win32_Process -Filter \"ParentProcessId=$($p.ProcessId)\" | Where-Object { $_.Name -eq 'firefox.exe' } | ForEach-Object { Stop-Process -Id $_.ProcessId -Force -ErrorAction SilentlyContinue }; "
                        f"Stop-Process -Id $p.ProcessId -Force -ErrorAction SilentlyContinue }}; Start-Sleep 1; Remove-Item -Recurse -Force {folder} -ErrorAction SilentlyContinue")
    sys.exit(not good)  # An error of WebGPU's, an empty canvas, or silence: it fails


if __name__ == "__main__":
    main()
