"""What the app keeps on disk (all under data/app/, outside git): settings, cameras, events."""

from __future__ import annotations

import json
import os
import secrets
import threading
import time
from datetime import datetime
from pathlib import Path

from dss import paths
from dss.surveillance.alarm import Period, Schedule

ROOT = paths.DATA_ROOT / "app"
DEFAULT_SCHEDULE = paths.REPO_ROOT / "configs" / "store_hours.json"


def _write_private(path: Path, text: str) -> None:
    """Write atomically with mode 600: camera URLs can contain passwords."""
    tmp = path.with_suffix(path.suffix + ".tmp")
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w") as f:
        f.write(text)
    os.replace(tmp, path)


class Store:
    def __init__(self, root: Path = ROOT):
        self.root = root
        for d in ("events", "uploads"):
            (root / d).mkdir(parents=True, exist_ok=True)
        self.lock = threading.Lock()
        self.settings = self._load_settings()
        self.cameras: list[dict] = json.loads((root / "cameras.json").read_text()) if (root / "cameras.json").exists() else []
        self.events: list[dict] = []
        if (root / "events.jsonl").exists():
            self.events = [json.loads(x) for x in (root / "events.jsonl").read_text().splitlines() if x.strip()]

    # ---------- settings ----------
    def _load_settings(self) -> dict:
        f = self.root / "settings.json"
        if f.exists():
            s = json.loads(f.read_text())
        else:
            s = {"schedule": json.loads(DEFAULT_SCHEDULE.read_text())["periods"], "override": None,
                 "snapshots": True, "hold_s": 3.0}
        Schedule([Period(**p) for p in s["schedule"]])          # validates: every hour exactly once
        return s

    def update_settings(self, patch: dict) -> dict:
        with self.lock:
            s = dict(self.settings)
            if "schedule" in patch:
                periods = []
                for p in patch["schedule"]:
                    name = str(p["name"]).strip()[:32]
                    start, end, a = int(p["start"]) % 24, int(p["end"]) % 24, float(p["alpha"])
                    if not name or not 0.001 <= a <= 0.5:
                        raise ValueError("each period needs a name and a sensitivity between 0.001 and 0.5")
                    periods.append({"name": name, "start": start, "end": end, "alpha": a})
                Schedule([Period(**p) for p in periods])
                s["schedule"] = periods
            if "override" in patch:
                o = patch["override"]
                if o is not None and o not in [p["name"] for p in s["schedule"]]:
                    raise ValueError("unknown period")
                s["override"] = o
            if "snapshots" in patch:
                s["snapshots"] = bool(patch["snapshots"])
            if "hold_s" in patch:
                s["hold_s"] = min(30.0, max(0.0, float(patch["hold_s"])))
            if s.get("override") not in [None] + [p["name"] for p in s["schedule"]]:
                s["override"] = None
            self.settings = s
            _write_private(self.root / "settings.json", json.dumps(s, indent=1))
            return s

    def schedule(self) -> Schedule:
        return Schedule([Period(**p) for p in self.settings["schedule"]])

    def period_now(self, when: datetime | None = None) -> Period:
        sched = self.schedule()
        o = self.settings.get("override")
        if o:
            return next(p for p in sched.periods if p.name == o)
        return sched.period((when or datetime.now()).hour)

    # ---------- cameras ----------
    def save_cameras(self) -> None:
        _write_private(self.root / "cameras.json", json.dumps(self.cameras, indent=1))

    def add_camera(self, name: str, url: str) -> dict:
        with self.lock:
            cam = {"id": secrets.token_hex(4), "name": name.strip()[:60] or "Camera", "url": url.strip(),
                   "enabled": True, "added": time.time()}
            self.cameras.append(cam)
            self.save_cameras()
            return cam

    def update_camera(self, cid: str, patch: dict) -> dict:
        with self.lock:
            cam = next(c for c in self.cameras if c["id"] == cid)
            if "enabled" in patch:
                cam["enabled"] = bool(patch["enabled"])
            if "name" in patch:
                cam["name"] = str(patch["name"]).strip()[:60] or cam["name"]
            self.save_cameras()
            return cam

    def remove_camera(self, cid: str) -> None:
        with self.lock:
            self.cameras = [c for c in self.cameras if c["id"] != cid]
            self.save_cameras()

    # ---------- events ----------
    def add_event(self, ev: dict, snapshot: bytes | None) -> None:
        with self.lock:
            if snapshot and self.settings.get("snapshots", True):
                (self.root / "events" / f"{ev['id']}.jpg").write_bytes(snapshot)
                ev["snapshot"] = True
            self.events.append(ev)
            with open(self.root / "events.jsonl", "a") as f:
                f.write(json.dumps(ev) + "\n")
