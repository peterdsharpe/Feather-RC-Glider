"""Chrome on Windows with this machine's real GPU, headless, driven from WSL by playwright over its debugging port: for looking at the simulator.

    with chrome() as browser: page = browser.new_page() ...

Two at a time over all agents (locks), as the GPU also draws Peter's desktop; `alone` for times that another one would falsify;
`intel` for the graphics in the laptop's processor, which is what a browser takes there unless it is told otherwise. Run with a Python that has playwright:
/home/psharpe/gh/aerozoo-talk/.venv/bin/python"""
import contextlib, fcntl, subprocess, time, urllib.request

EXE = r"C:\Program Files\Google\Chrome\Application\chrome.exe"
LOCKS = {9377: "/tmp/feather-sim-gpu.lock", 9378: "/tmp/feather-sim-gpu-2.lock"}  # By port
INTEL = {9379: "/tmp/feather-sim-intel.lock"}  # A queue of its own, one at a time

# Whether a canvas has something on it: its brightest and darkest greens, at a moment when a picture has just been drawn
LOOK = """(() => { const f = document.querySelector('.fly').viewer, c = document.createElement('canvas'), g = c.getContext('2d'); [c.width, c.height] = [64, 36]; f.sim.draw(0); g.drawImage(f.canvas, 0, 0, 64, 36);
  const p = g.getImageData(0, 0, 64, 36).data.filter((_, i) => i % 4 === 1); return [Math.min(...p), Math.max(...p)]; })()"""


def _powershell(command: str) -> str:
    return subprocess.run(["powershell.exe", "-NoProfile", "-Command", command], capture_output=True, text=True).stdout.strip()


@contextlib.contextmanager
def turn(alone: bool, intel: bool = False):
    """Waits for a free place and gives its port."""
    files = {port: open(path, "w") for port, path in (INTEL if intel else LOCKS).items()}
    try:
        port = None
        for f in files.values() if alone else ():  # Always in the same order, so that two of them cannot wait for one another
            fcntl.flock(f, fcntl.LOCK_EX)
            port = min(files)
        while port is None:
            for p, f in files.items():
                with contextlib.suppress(BlockingIOError):
                    fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    port = p
                    break
            else:
                time.sleep(0.2)
        yield port
    finally:
        for f in files.values():
            f.close()


@contextlib.contextmanager
def chrome(width: int = 1920, height: int = 1080, flags: tuple = (), alone: bool = False, intel: bool = False):
    from playwright.sync_api import sync_playwright

    with turn(alone, intel) as port:
        arguments = ",".join(f"'{a}'" for a in ("--headless=new", f"--remote-debugging-port={port}", "--no-first-run", "--force_low_power_gpu" if intel else "--force_high_performance_gpu", "--mute-audio", "--enable-webgpu-developer-features",
                                                "--disable-background-timer-throttling", "--disable-renderer-backgrounding", f"--window-size={width},{height}", *flags, "about:blank"))
        pid = _powershell(f"$p = Start-Process -PassThru -WindowStyle Hidden '{EXE}' -ArgumentList \"--user-data-dir=$env:TEMP\\feather-sim-rig-{port}\",{arguments}; $p.Id")
        try:
            for _ in range(100):
                try:
                    urllib.request.urlopen(f"http://localhost:{port}/json/version", timeout=1).read()
                    break
                except OSError:
                    time.sleep(0.1)
            with sync_playwright() as p:
                browser = p.chromium.connect_over_cdp(f"http://localhost:{port}")
                yield browser
                browser.close()
        finally:  # That one and its children, by its own folder
            _powershell(f"Get-CimInstance Win32_Process -Filter \"Name='chrome.exe'\" | Where-Object {{ $_.CommandLine -like '*feather-sim-rig-{port}*' }} | ForEach-Object {{ Stop-Process -Id $_.ProcessId -Force -ErrorAction SilentlyContinue }}")
