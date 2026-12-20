"""Reading frames with ffmpeg: one frame every SNIPPET_SEC from files and live cameras."""

from __future__ import annotations

import json
import re
import subprocess
from collections.abc import Iterator
from pathlib import Path

import numpy as np

from dss.app.engine import SNIPPET_SEC

W, H = 340, 256          # VadCLIP's resize; the centre crop is done in numpy (engine.crop_224)
CRED = re.compile(r"(://[^:/@\s]+:)[^@\s]+@")


def redact(text: str) -> str:
    """Hide passwords in camera URLs (rtsp://user:secret@host -> rtsp://user:***@host)."""
    return CRED.sub(r"\1***@", text)


def probe(path: Path | str) -> dict:
    out = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
                          "stream=width,height,avg_frame_rate,codec_name:format=duration,format_name",
                          "-of", "json", str(path)], capture_output=True, text=True, timeout=30)
    if out.returncode != 0:
        raise ValueError(redact(out.stderr.strip().splitlines()[-1] if out.stderr.strip() else "not a video"))
    d = json.loads(out.stdout)
    if not d.get("streams"):
        raise ValueError("no video stream")
    s = d["streams"][0]
    num, den = (float(x) for x in s.get("avg_frame_rate", "0/1").split("/"))
    return {"width": s["width"], "height": s["height"], "fps": num / den if den else 0.0,
            "codec": s.get("codec_name", ""), "duration": float(d.get("format", {}).get("duration", 0) or 0),
            "container": d.get("format", {}).get("format_name", "")}


def sample_file(path: Path | str, fps: float | None = None) -> Iterator[np.ndarray]:
    """Yield 340x256 RGB frames at t = 0, 0.533, 1.067 ... s.

    ffmpeg decodes every frame and we keep frame floor(k * fps * 0.533): for a 30-fps video this is
    exactly frame 16 k, the frame VadCLIP used. (ffmpeg's own fps filter rounds timestamps and picks
    a neighbouring frame now and then, which lowered the match with the released features.)
    """
    fps = fps or probe(path)["fps"] or 30.0
    step = fps * SNIPPET_SEC
    cmd = ["ffmpeg", "-v", "error", "-nostdin", "-i", str(path), "-an", "-vf",
           f"scale={W}:{H}:flags=bilinear", "-f", "rawvideo", "-pix_fmt", "rgb24", "-"]
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
    size = W * H * 3
    n, k = 0, 0
    try:
        while True:
            buf = proc.stdout.read(size)
            if len(buf) < size:
                break
            if n == int(k * step + 1e-6):
                yield np.frombuffer(buf, np.uint8).reshape(H, W, 3)
                k += 1
            n += 1
    finally:
        proc.kill()
        proc.wait()


def transcode_for_browser(src: Path, dst: Path, max_h: int = 720) -> None:
    """H.264 + faststart, no audio, so every browser can play and seek it."""
    subprocess.run(["ffmpeg", "-v", "error", "-nostdin", "-y", "-i", str(src), "-an", "-c:v", "libx264",
                    "-preset", "veryfast", "-crf", "24", "-pix_fmt", "yuv420p",
                    "-vf", f"scale=-2:'min({max_h},trunc(ih/2)*2)'", "-movflags", "+faststart", str(dst)],
                   check=True, timeout=3600)
