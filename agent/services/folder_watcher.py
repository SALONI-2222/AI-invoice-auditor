"""Watches the mounted incoming directory and hands each new file to a callback
(app.py passes a function that runs the workflow on it).

Polling (not inotify) on purpose: file-change events do not cross Docker
Desktop bind mounts reliably on Windows/macOS, polling always works.
Files are processed one at a time. Because this loop must run exactly once,
the agent runs a single uvicorn worker (see LLD: scaling notes).
"""
from __future__ import annotations

import logging
import threading
import time
from pathlib import Path
from typing import Any, Callable

log = logging.getLogger(__name__)


class FolderWatcher(threading.Thread):
    def __init__(self, on_file: Callable[[str], Any], folder: str, interval: float, settle_seconds: float,
                 on_start: Callable[[], Any] | None = None) -> None:
        super().__init__(name="folder-watcher", daemon=True)
        self.on_file = on_file
        self.on_start = on_start  # e.g. resume interrupted runs before the first scan
        self.folder = Path(folder)
        self.interval = interval
        self.settle_seconds = settle_seconds
        self._stop = threading.Event()
        self._seen: dict[str, tuple[int, int]] = {}  # path -> (size, mtime_ns) already handed to the graph

    def stop(self) -> None:
        self._stop.set()

    def run(self) -> None:
        if self.on_start is not None:
            try:
                self.on_start()
            except Exception:  # never stop the watcher because of a resume problem
                log.exception("startup task failed")
        log.info("watching %s every %.1fs", self.folder, self.interval)
        while not self._stop.is_set():
            try:
                self.scan_once()
            except Exception:  # keep watching even if one scan blows up
                log.exception("scan failed")
            self._stop.wait(self.interval)

    def scan_once(self) -> int:
        if not self.folder.is_dir():
            log.warning("incoming folder %s does not exist", self.folder)
            return 0
        handled = 0
        for path in sorted(self.folder.iterdir()):
            if not path.is_file() or path.name.startswith((".", "~$")):
                continue
            stat = path.stat()
            signature = (stat.st_size, stat.st_mtime_ns)
            if self._seen.get(str(path)) == signature:
                continue
            if time.time() - stat.st_mtime < self.settle_seconds:
                continue  # still being copied; pick it up next scan
            self._seen[str(path)] = signature
            self.on_file(str(path))
            handled += 1
        return handled
