"""The tab Fly of a package in a Firefox of its own on Windows (a new profile, minimized), on either graphics card: what pace it holds. Without a
window Firefox has no canvas for WebGPU, and a minimized one gets no animation frames: they are made up here, sixty a second.

    /home/psharpe/gh/aerozoo-talk/.venv/bin/python sim/dev/firefox.py build/feather-A-fly [--intel] [--seconds 25]"""
import argparse, functools, http.server, json, queue, sys, threading
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from chrome import _powershell, turn  # noqa: E402

EXE = r"C:\Program Files\Mozilla Firefox\firefox.exe"
PREFS = {"browser.shell.checkDefaultBrowser": False, "datareporting.policy.dataSubmissionEnabled": False, "app.update.enabled": False, "browser.aboutwelcome.enabled": False}
SCRIPT = """<script>
const say = o => fetch('/said', { method: 'POST', body: JSON.stringify(o) }), POWER = '%s';
addEventListener('error', e => say({ error: e.message })); addEventListener('unhandledrejection', e => say({ error: String(e.reason && e.reason.stack || e.reason) }));
addEventListener('load', async () => {
  say({ page: 'loaded', WebGPU: !!navigator.gpu });
  Object.defineProperty(document, 'hidden', { get: () => false }); Object.defineProperty(document, 'visibilityState', { get: () => 'visible' });
  const ask = GPU.prototype.requestAdapter; GPU.prototype.requestAdapter = function (o) { return ask.call(this, { ...o, powerPreference: POWER }); };
  const asked = [], bell = new MessageChannel(), first = performance.now(); let k = 0;
  bell.port1.onmessage = () => { const now = performance.now(), at = Math.floor((now - first) * 0.06); if (at > k) { k = at; for (const f of asked.splice(0)) f(first + k / 0.06); } bell.port2.postMessage(0); };
  window.requestAnimationFrame = f => asked.push(f); bell.port2.postMessage(0);
  document.querySelector('[data-start]').click();
  const start = performance.now();
  while (!document.querySelector('.fly.flying')) { if (performance.now() - start > 110000) return say({ error: document.querySelector('#fly').textContent }); await new Promise(r => setTimeout(r, 50)); }
  const flight = document.querySelector('.fly').viewer; say({ seconds: (performance.now() - start) / 1000, first: flight.sim.pace(), card: flight.card });
  flight.throwIt();
  for (let k = 0; k < %d; k++) {
    const gaps = [], end = performance.now() + 5000; let last = performance.now(), n = 0;
    const due = flight.sim.due; flight.sim.due = function (t) { const yes = due.call(this, t); if (yes) { gaps.push(performance.now() - last); last = performance.now(); } n++; return yes; };
    while (performance.now() < end) await new Promise(requestAnimationFrame);
    delete flight.sim.due; gaps.sort((a, b) => a - b);
    await say({ pictures: gaps.length / 5, refreshes: n / 5, median: gaps[gaps.length >> 1], late: gaps[Math.floor(gaps.length * .95)], longest: gaps[gaps.length - 1], pace: flight.sim.pace() });
  }
  say({ done: flight.sim.times() + ' canvas ' + flight.canvas.width + ' x ' + flight.canvas.height });
});</script></body>"""


def main():
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("package", type=Path)
    a.add_argument("--intel", action="store_true")
    a.add_argument("--seconds", type=int, default=25)
    a = a.parse_args()
    said, script = queue.Queue(), SCRIPT % ("low-power" if a.intel else "high-performance", a.seconds // 5)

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
    with turn(True, a.intel):
        try:
            prefs = "; ".join(f'user_pref("{k}", {json.dumps(v)})' for k, v in PREFS.items()) + ";"
            _powershell(f"New-Item -ItemType Directory -Force {folder} | Out-Null; Set-Content {folder}\\user.js '{prefs}'")
            _powershell(f"Start-Process -WindowStyle Minimized '{EXE}' -ArgumentList \"-no-remote -width 1920 -height 1080 -profile {folder} http://localhost:{server.server_address[1]}/index.html#tab=fly\"")
            while True:
                o = said.get(timeout=150)
                print({k: round(v, 1) if isinstance(v, float) else v for k, v in o.items()}, flush=True)
                if "done" in o or "error" in o:
                    break
        except queue.Empty:
            print("Firefox said nothing more")
        finally:  # That one and its children, by its own folder
            _powershell("$own = Get-CimInstance Win32_Process -Filter \"Name='firefox.exe'\" | Where-Object { $_.CommandLine -like '*feather-firefox-rig*' }; foreach ($p in $own) { "
                        "Get-CimInstance Win32_Process -Filter \"ParentProcessId=$($p.ProcessId)\" | Where-Object { $_.Name -eq 'firefox.exe' } | ForEach-Object { Stop-Process -Id $_.ProcessId -Force -ErrorAction SilentlyContinue }; "
                        f"Stop-Process -Id $p.ProcessId -Force -ErrorAction SilentlyContinue }}; Start-Sleep 1; Remove-Item -Recurse -Force {folder} -ErrorAction SilentlyContinue")


if __name__ == "__main__":
    main()
