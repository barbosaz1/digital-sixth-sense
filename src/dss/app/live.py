"""Live sources: IP / USB cameras read with ffmpeg, and the browser's own camera.

Every source becomes a Track: one frame every 0.533 s goes to the model, the track keeps the score
history, applies the threshold of the current period and opens / closes alarm events.
"""

from __future__ import annotations

import io
import re
import secrets
import subprocess
import threading
import time
from collections import deque
from datetime import datetime
from pathlib import Path

import numpy as np
from PIL import Image

from dss.app.engine import SNIPPET_SEC, Engine
from dss.app.store import Store
from dss.app.video import H, W, redact

PREVIEW_FPS = 7.5                     # 4 preview frames per model step (4 / 7.5 s = 0.533 s)
UI_HISTORY = 240                      # ~2 min of scores for the charts
NETWORK = ("rtsp://", "rtsps://", "http://", "https://", "rtmp://", "rtmps://", "srt://", "udp://")
DEVICE = re.compile(r"^/dev/video\d+$")


def input_args(url: str, allow_files: bool) -> list[str]:
    """ffmpeg input options for a camera address. Only known protocols, never a shell."""
    u = url.strip()
    if u.startswith(("rtsp://", "rtsps://")):
        return ["-rtsp_transport", "tcp", "-timeout", "10000000", "-i", u]
    if u.startswith(NETWORK):
        extra = ["-reconnect", "1", "-reconnect_streamed", "1", "-reconnect_delay_max", "5"] if u.startswith("http") else []
        return [*extra, "-i", u]
    if DEVICE.match(u):
        return ["-f", "v4l2", "-i", u]
    if allow_files and Path(u).expanduser().is_file():
        return ["-re", "-stream_loop", "-1", "-i", str(Path(u).expanduser())]
    raise ValueError("unsupported address: use rtsp://, http(s)://, rtmp://, srt://, udp://, /dev/videoN"
                     + (" or a video file path" if allow_files else ""))


def probe_url(url: str, allow_files: bool) -> dict:
    """Open the stream for a few seconds and report what it is (for the 'Test' button)."""
    args = input_args(url, allow_files)
    drop = {"-re": 0, "-stream_loop": 1}                     # reading options ffprobe does not have
    keep, skip = [], 0
    for a in args:
        if skip:
            skip -= 1
        elif a in drop:
            skip = drop[a]
        else:
            keep.append(a)
    args = keep
    i = args.index("-i")
    cmd = ["ffprobe", "-v", "error", *args[:i], "-select_streams", "v:0", "-show_entries",
           "stream=width,height,avg_frame_rate,codec_name", "-of", "json", args[i + 1]]
    try:
        out = subprocess.run(cmd, capture_output=True, text=True, timeout=15)
    except subprocess.TimeoutExpired:
        raise ValueError("no answer in 15 s (address, port, network or password?)")
    if out.returncode != 0:
        last = out.stderr.strip().splitlines()[-1] if out.stderr.strip() else "could not open the stream"
        raise ValueError(redact(last))
    import json
    s = json.loads(out.stdout).get("streams") or []
    if not s:
        raise ValueError("no video stream")
    num, den = (float(x) for x in s[0].get("avg_frame_rate", "0/1").split("/"))
    return {"width": s[0].get("width"), "height": s[0].get("height"), "codec": s[0].get("codec_name"),
            "fps": round(num / den, 2) if den else None}


class Track:
    """Model state + alarm logic for one source."""

    def __init__(self, engine: Engine, store: Store, tid: str, name: str, kind: str):
        self.engine, self.store = engine, store
        self.id, self.name, self.kind = tid, name, kind
        self.stream = engine.stream()
        self.hist: deque = deque(maxlen=UI_HISTORY)        # (t, p, q)
        self.status, self.error = "starting", None
        self.p, self.q, self.period, self.alarm = 0.0, 1.0, "", False
        self.event: dict | None = None
        self.last_alarm_t = 0.0
        self.last_jpeg: bytes | None = None
        self.frame_time = 0.0
        self.lock = threading.Lock()

    def feed(self, rgb: np.ndarray, jpeg: bytes | None) -> None:
        t = time.time()
        p, c = self.stream.push(rgb, t)
        per = self.store.period_now()
        q = self.engine.threshold(per.alpha)
        with self.lock:
            self.p, self.q, self.period = p, q, per.name
            self.alarm = p > q
            self.hist.append((round(t, 2), round(p, 4), round(q, 4)))
            self._events(t, p, c, jpeg)

    def _events(self, t: float, p: float, c: np.ndarray, jpeg: bytes | None) -> None:
        hold = float(self.store.settings.get("hold_s", 3.0))
        if self.alarm:
            self.last_alarm_t = t
            if self.event is None:
                self.event = {"id": f"{int(t)}-{secrets.token_hex(3)}", "source": self.name, "source_id": self.id,
                              "kind": self.kind, "start": t, "end": t, "peak": p, "period": self.period,
                              "cls_sum": np.zeros_like(c), "n": 0, "snap": jpeg}
            e = self.event
            e["end"], e["n"] = t, e["n"] + 1
            e["cls_sum"] = e["cls_sum"] + c
            if p >= e["peak"]:
                e["peak"], e["snap"] = p, jpeg or e["snap"]
        elif self.event is not None and t - self.last_alarm_t > hold:
            self.close_event()

    def close_event(self) -> None:
        e, self.event = self.event, None
        if e is None:
            return
        cls = e.pop("cls_sum") / max(1, e.pop("n"))
        order = np.argsort(-cls)[:3]
        e["classes"] = [[self.engine.classes[i], round(float(cls[i]), 3)] for i in order]
        e["peak"] = round(float(e["peak"]), 4)
        e["duration"] = round(e["end"] - e["start"] + SNIPPET_SEC, 1)
        snap = e.pop("snap")
        self.store.add_event(e, snap)

    def state(self) -> dict:
        with self.lock:
            cls = self.stream.recent_classes(5.0)
            order = np.argsort(-cls)[:5]
            return {"id": self.id, "name": self.name, "kind": self.kind, "status": self.status, "error": self.error,
                    "p": round(self.p, 4), "q": round(self.q, 4), "period": self.period, "alarm": self.alarm,
                    "trend": round(self.stream.trend(10.0), 4),
                    "classes": [[self.engine.classes[i], round(float(cls[i]), 3)] for i in order],
                    "history": list(self.hist), "steps": self.stream.n,
                    "event_open": self.event is not None,
                    "event_start": self.event["start"] if self.event else None}


class Camera(Track):
    """An ffmpeg reader thread: MJPEG preview at 7.5 fps, every 4th frame goes to the model."""

    def __init__(self, engine: Engine, store: Store, cam: dict, allow_files: bool):
        super().__init__(engine, store, cam["id"], cam["name"], "camera")
        self.url, self.allow_files = cam["url"], allow_files
        self.cond = threading.Condition()
        self.frame_no = 0
        self.proc: subprocess.Popen | None = None
        self.running = True
        self.thread = threading.Thread(target=self._run, daemon=True, name=f"cam-{self.id}")
        self.thread.start()

    def stop(self) -> None:
        self.running = False
        if self.proc:
            self.proc.kill()
        with self.lock:
            if self.event:
                self.close_event()

    def _run(self) -> None:
        backoff = 2.0
        while self.running:
            try:
                args = input_args(self.url, self.allow_files)
            except ValueError as e:
                self.status, self.error = "error", str(e)
                return
            cmd = ["ffmpeg", "-v", "error", "-nostdin", *args, "-an", "-vf",
                   f"fps={PREVIEW_FPS},scale=-2:'min(540,ih)'", "-f", "image2pipe", "-c:v", "mjpeg", "-q:v", "4", "-"]
            self.status, self.error = "connecting", None
            proc = self.proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
            err_lines: deque = deque(maxlen=3)
            threading.Thread(target=lambda: [err_lines.append(line.decode(errors="replace").strip())
                                             for line in proc.stderr], daemon=True).start()
            got = self._read_mjpeg(proc)
            proc.kill()
            proc.wait()
            if not self.running:
                break
            self.status = "error"
            self.error = redact(err_lines[-1]) if err_lines else "stream ended"
            with self.lock:
                if self.event:
                    self.close_event()
            backoff = 2.0 if got else min(60.0, backoff * 2)
            time.sleep(backoff)
        self.status = "stopped"

    def _read_mjpeg(self, proc: subprocess.Popen) -> bool:
        buf, got = b"", False
        while self.running:
            chunk = proc.stdout.read1(65536) if hasattr(proc.stdout, "read1") else proc.stdout.read(65536)
            if not chunk:
                break
            buf += chunk
            while True:
                s = buf.find(b"\xff\xd8")
                e = buf.find(b"\xff\xd9", s + 2) if s >= 0 else -1
                if s < 0 or e < 0:
                    if s > 0:
                        buf = buf[s:]
                    break
                jpeg, buf = buf[s:e + 2], buf[e + 2:]
                got = True
                self.status = "live"
                with self.cond:
                    self.last_jpeg, self.frame_time = jpeg, time.time()
                    self.frame_no += 1
                    self.cond.notify_all()
                if self.frame_no % 4 == 1:          # one model step every 4 preview frames
                    try:
                        rgb = np.asarray(Image.open(io.BytesIO(jpeg)).convert("RGB").resize((W, H), Image.BILINEAR))
                        self.feed(rgb, jpeg)
                    except Exception as ex:          # a corrupt frame must not kill the camera
                        self.error = f"frame skipped: {ex}"
        return got


class Webcam(Track):
    """The browser's own camera: the page posts one JPEG every 0.533 s."""

    def __init__(self, engine: Engine, store: Store, sid: str):
        super().__init__(engine, store, sid, "This device", "webcam")
        self.status = "live"
        self.seen = time.time()

    def post(self, jpeg: bytes) -> dict:
        self.seen = time.time()
        img = Image.open(io.BytesIO(jpeg)).convert("RGB")
        self.last_jpeg = jpeg
        self.feed(np.asarray(img.resize((W, H), Image.BILINEAR)), jpeg)
        return self.state()
