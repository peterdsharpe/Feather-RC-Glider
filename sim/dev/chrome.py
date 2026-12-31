"""Chrome on Windows with this machine's real GPU, headless, driven from WSL by playwright over its debugging port: for looking at the simulator.

    with chrome() as browser: page = browser.new_page() ...

One at a time over all agents (a lock), as the GPU also draws Peter's desktop. Run with a Python that has playwright:
/home/psharpe/gh/aerozoo-talk/.venv/bin/python"""
import contextlib, fcntl, subprocess, time, urllib.request

EXE = r"C:\Program Files\Google\Chrome\Application\chrome.exe"
LOCK = "/tmp/feather-sim-gpu.lock"


def _powershell(command: str) -> str:
    return subprocess.run(["powershell.exe", "-NoProfile", "-Command", command], capture_output=True, text=True).stdout.strip()


@contextlib.contextmanager
def chrome(port: int = 9377, width: int = 1920, height: int = 1080, flags: tuple = ()):
    from playwright.sync_api import sync_playwright

    with open(LOCK, "w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        arguments = ",".join(f"'{a}'" for a in ("--headless=new", f"--remote-debugging-port={port}", "--no-first-run", "--force_high_performance_gpu", "--mute-audio", "--enable-webgpu-developer-features",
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
