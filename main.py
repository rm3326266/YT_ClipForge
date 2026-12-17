from __future__ import annotations

import argparse
import json
import sys
import os
import shutil
import socket
import subprocess
import threading
import time
import urllib.request
import webbrowser

import uvicorn

from app.server import app
from app.config import DATA_DIR


def find_free_port(preferred: int = 8765) -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        if s.connect_ex(("127.0.0.1", preferred)) != 0:
            return preferred
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def wait_for_server(url: str, timeout: float = 90.0, server_thread=None) -> bool:
    # Readiness must not run encoder benchmarks or load model caches. Always
    # connect directly to loopback, even when a system HTTP proxy is configured.
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    deadline = time.monotonic() + timeout
    last_error = "No response received"
    while time.monotonic() < deadline:
        if server_thread is not None and not server_thread.is_alive():
            last_error = "Backend thread exited; see Uvicorn error above"
            break
        try:
            with opener.open(f"{url}/api/health", timeout=1.5) as resp:
                if resp.status == 200 and json.load(resp) == {"service": "yt-clipforge", "status": "ready", "version": app.version}:
                    return True
                last_error = "Unexpected health response"
        except Exception as exc:
            last_error = f"{type(exc).__name__}: {exc}"
        time.sleep(0.2)
    print(f"[Startup] Backend readiness failed at {url}: {last_error}", file=sys.stderr, flush=True)
    return False


def launch_edge_app_fallback(url: str) -> bool:
    candidates = [
        shutil.which("msedge"),
        r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
        r"C:\Program Files\Microsoft\Edge\Application\msedge.exe",
        shutil.which("chrome"),
        r"C:\Program Files\Google\Chrome\Application\chrome.exe",
    ]
    for exe in candidates:
        if exe and os.path.exists(exe):
            subprocess.Popen([exe, f"--app={url}", "--window-size=1380,880"])
            return True
    return False


def main() -> None:
    parser = argparse.ArgumentParser(description="YT ClipForge Desktop App")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--web", action="store_true", help="Open in browser instead of desktop window")
    parser.add_argument("--startup-timeout", type=float, default=90.0, help="Seconds allowed for backend startup/database migration")
    args = parser.parse_args()
    if not 1 <= args.startup_timeout <= 600:
        parser.error("--startup-timeout must be between 1 and 600 seconds")

    port = find_free_port(args.port)
    url = f"http://127.0.0.1:{port}"

    print(f"[Startup] Starting local backend at {url}", flush=True)
    server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port, log_level="info"))

    def run_backend():
        try:
            server.run()
        except (Exception, SystemExit) as exc:
            print(f"[Startup] Backend exited: {type(exc).__name__}: {exc}", file=sys.stderr, flush=True)
            raise

    server_thread = threading.Thread(target=run_backend, daemon=True, name="clipforge-backend")
    server_thread.start()

    if not wait_for_server(url, timeout=args.startup_timeout, server_thread=server_thread):
        server.should_exit = True
        raise RuntimeError("Failed to start local backend server. See [Startup] and Uvicorn errors above. Your project files have not been reset.")
    print(f"[Startup] Backend ready at {url}", flush=True)

    if not args.web:
        try:
            import webview

            webview.create_window(
                "YT ClipForge 4.3.5 — Viral Shorts Studio",
                url,
                width=1380,
                height=880,
                min_size=(1040, 680),
            )
            # Persist local UI preferences across desktop sessions.
            profile=DATA_DIR / "webview-profile"
            profile.mkdir(parents=True,exist_ok=True)
            webview.start(private_mode=False, storage_path=str(profile))
            return
        except Exception:
            pass

        if launch_edge_app_fallback(url):
            try:
                while True:
                    time.sleep(1)
            except KeyboardInterrupt:
                return

    webbrowser.open(url)
    try:
        while True:
            time.sleep(1)
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
