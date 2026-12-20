"""Uploaded videos: analyse the whole file in the background, then play it back with the scores."""

from __future__ import annotations

import json
import secrets
import threading
import time
from pathlib import Path

import numpy as np

from dss.app.engine import SNIPPET_SEC, Engine
from dss.app.store import Store
from dss.app.video import probe, sample_file, transcode_for_browser

VIDEO_EXT = {".mp4", ".mov", ".mkv", ".avi", ".webm", ".m4v", ".mpg", ".mpeg", ".ts", ".wmv", ".flv", ".3gp"}


class Jobs:
    def __init__(self, store: Store):
        self.store = store
        self.root = store.root / "uploads"
        self.engine: Engine | None = None
        self.queue_lock = threading.Lock()           # one analysis at a time (GPU and CPU stay free for cameras)
        self.jobs: dict[str, dict] = {}
        for d in sorted(self.root.iterdir()):
            meta = d / "job.json"
            if meta.exists():
                j = json.loads(meta.read_text())
                if j["status"] not in ("done", "error"):
                    j["status"], j["error"] = "error", "interrupted (the program was closed)"
                self.jobs[j["id"]] = j

    def new(self, filename: str) -> tuple[dict, Path]:
        ext = Path(filename).suffix.lower()
        if ext not in VIDEO_EXT:
            raise ValueError(f"unsupported file type {ext or '(none)'}")
        jid = time.strftime("%Y%m%d-%H%M%S-") + secrets.token_hex(2)
        d = self.root / jid
        d.mkdir(parents=True)
        job = {"id": jid, "name": Path(filename).name[:120], "status": "uploading", "progress": 0.0,
               "created": time.time(), "error": None}
        self.jobs[jid] = job
        self._save(job)
        return job, d / f"source{ext}"

    def start(self, jid: str, src: Path) -> None:
        threading.Thread(target=self._run, args=(jid, src), daemon=True, name=f"job-{jid}").start()

    def _save(self, job: dict) -> None:
        (self.root / job["id"] / "job.json").write_text(json.dumps(job))

    def _run(self, jid: str, src: Path) -> None:
        job = self.jobs[jid]
        try:
            job["status"] = "queued"
            with self.queue_lock:
                while self.engine is None:
                    time.sleep(0.5)
                info = probe(src)
                job.update(status="analysing", duration=info["duration"], fps=info["fps"],
                           width=info["width"], height=info["height"])
                self._save(job)
                expected = max(1, int(info["duration"] / SNIPPET_SEC))
                feats, batch = [], []
                for rgb in sample_file(src, info["fps"]):
                    batch.append(rgb.copy())
                    if len(batch) == 64:
                        feats.append(self.engine.encode(batch))
                        batch = []
                        job["progress"] = min(0.95, sum(len(f) for f in feats) / expected * 0.9)
                if batch:
                    feats.append(self.engine.encode(batch))
                if not feats:
                    raise ValueError("no frames could be read")
                p, cls = self.engine.scores(np.concatenate(feats))
                result = {"id": jid, "name": job["name"], "duration": info["duration"], "snippet_s": SNIPPET_SEC,
                          "p": [round(float(x), 4) for x in p],
                          "cls": [[round(float(x), 3) for x in row] for row in cls]}
                (self.root / jid / "result.json").write_text(json.dumps(result, separators=(",", ":")))
                job.update(status="preparing video", progress=0.95)
                self._save(job)
            transcode_for_browser(src, self.root / jid / "video.mp4")
            job.update(status="done", progress=1.0, steps=len(p), finished=time.time())
        except Exception as e:                                  # reported in the interface
            job.update(status="error", error=str(e)[:300])
        self._save(job)

    def result(self, jid: str) -> dict | None:
        f = self.root / jid / "result.json"
        return json.loads(f.read_text()) if f.exists() else None

    def remove(self, jid: str) -> None:
        """Remove the app's own copy of an uploaded video (the original file of the user is untouched)."""
        import shutil
        self.jobs.pop(jid, None)
        d = self.root / jid
        if d.is_dir() and d.parent == self.root:
            shutil.rmtree(d)
