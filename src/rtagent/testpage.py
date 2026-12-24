"""A test page, full screen in its own temporary browser."""
from __future__ import annotations

import asyncio
import subprocess
import tempfile
from contextlib import asynccontextmanager

from .pageserver import PageServer

CHROME = r"C:\Program Files\Google\Chrome\Application\chrome.exe"


async def until(pred, timeout: float = 10) -> None:
    async with asyncio.timeout(timeout):
        while not pred():
            await asyncio.sleep(0.01)


@asynccontextmanager
async def kiosk(task: str, run: str, seed: int):
    """Yields the page server and the page's own report of where its buttons are."""
    server = PageServer()
    try:
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as profile:
            chrome = subprocess.Popen(
                [CHROME, "--kiosk", "--no-first-run", "--no-default-browser-check",
                 f"--user-data-dir={profile}", server.page(task, run, seed)])
            try:
                await until(lambda: server.of(run, "ready"), 20)
                yield server, server.of(run, "ready")[-1]
            finally:
                chrome.terminate()
                chrome.wait(5)
    finally:
        server.close()
