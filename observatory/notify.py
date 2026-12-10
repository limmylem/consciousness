"""Optional notifications for firsts and concerns: desktop (notify-send) and a Discord webhook.

Both are off by default. The webhook is outbound network traffic and is used only if a URL is set
in observatory.discord_webhook (D-034). Sending happens in a background thread and never blocks.
"""

from __future__ import annotations

import json
import shutil
import subprocess
import threading
import time
import urllib.request
from typing import Any


class Notifier:
    def __init__(self, desktop: bool = False, discord_webhook: str | None = None, min_interval_s: float = 10.0):
        self.desktop = desktop and shutil.which("notify-send") is not None
        self.webhook = discord_webhook
        self.min_interval_s = min_interval_s
        self.last_t = 0.0
        self.sent = 0
        self.errors = 0

    @property
    def active(self) -> bool:
        return self.desktop or bool(self.webhook)

    def notify(self, ev: dict[str, Any]) -> bool:
        if not self.active or ev.get("kind") not in ("first", "concern"):
            return False
        now = time.time()
        if now - self.last_t < self.min_interval_s:
            return False
        self.last_t = now
        text = f"MIND {ev['kind']}: {ev['text']} (step {ev.get('step')})"
        threading.Thread(target=self._send, args=(text,), daemon=True).start()
        return True

    def _send(self, text: str) -> None:
        try:
            if self.desktop:
                subprocess.run(["notify-send", "MIND", text], timeout=5, check=False)
            if self.webhook:
                req = urllib.request.Request(self.webhook, data=json.dumps({"content": text}).encode(),
                                             headers={"Content-Type": "application/json"})
                urllib.request.urlopen(req, timeout=10).close()
            self.sent += 1
        except Exception:
            self.errors += 1
