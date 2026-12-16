from __future__ import annotations

import argparse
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


def wait_for_server(url: str, timeout: float = 15.0) -> bool:
    deadline = time.time() + timeout
    while time.time() < deadline:
        try:
            with urllib.request.urlopen(f"{url}/api/system", timeout=1.5) as resp:
                if resp.status == 200:
                    return True
        except Exception:
            time.sleep(0.2)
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
    args = parser.parse_args()

    port = find_free_port(args.port)
    url = f"http://127.0.0.1:{port}"

    server_thread = threading.Thread(
        target=uvicorn.run,
        args=(app,),
        kwargs={"host": "127.0.0.1", "port": port, "log_level": "warning"},
        daemon=True,
    )
    server_thread.start()

    if not wait_for_server(url):
        raise RuntimeError("Failed to start local backend server.")

    if not args.web:
        try:
            import webview

            webview.create_window(
                "YT ClipForge 4.3.4 — Viral Shorts Studio",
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
