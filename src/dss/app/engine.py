"""The model behind the CCTV app: raw RGB frames in, anomaly score and event type out.

Features. The models were trained on VadCLIP's released UCF-Crime features. We checked
(docs/cycles/12-cctv-app.md) that those are CLIP ViT-B/16 image embeddings of ONE frame every 16
(frame 16 i, 30 fps), resized to 340x256 and centre-cropped to 224x224. Cosine similarity between
our features and the released ones is ~0.99. So the app samples one frame every 16/30 s = 0.533 s
from any source, whatever its frame rate, and builds the same features.

Scores. Mean of the bundle's causal TCNs (probabilities and class softmax), then the mean of the
last 3 scores. Since cycle 14 each network also reads the frame's similarity to CLIP text prompts and
starts from CLIP's zero-shot answer (docs/cycles/14-unseen-video.md); both come from the same features. Alarm thresholds come from the conformal calibration
stored in the bundle (window maxima on held-out normal videos), one per period of the schedule.

Everything is causal: the score for a frame only uses that frame and the ones before it, so the
same code runs on an uploaded file and on a live camera.
"""

from __future__ import annotations

import os
import threading
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from dss import paths
from dss.surveillance import alarm, inputs
from dss.surveillance.model import CausalAnomalyNet

SNIPPET_SEC = 16 / 30                       # one model step = one sampled frame every 0.533 s
CLIP_ID = "openai/clip-vit-base-patch16"
BUNDLE = paths.DATA_ROOT / "app" / "model" / "cctv_bundle.pt"
CLIP_MEAN = (0.48145466, 0.4578275, 0.40821073)
CLIP_STD = (0.26862954, 0.26130258, 0.27577711)
HISTORY = 128                               # snippets kept per stream (> receptive field of 63)


def crop_224(rgb: np.ndarray) -> np.ndarray:
    """VadCLIP's centre crop: resize to 340x256 (bilinear), keep [16:240, 58:282]."""
    img = Image.fromarray(rgb).resize((340, 256), Image.BILINEAR)
    return np.asarray(img)[16:240, 58:282]


def load_net(m: dict, text: np.ndarray | None = None, text_normal: np.ndarray | None = None) -> CausalAnomalyNet:
    """One network of the bundle. m: {"args", "state", "in_dim"?, "zs_anchor"?}; the defaults are cycle 10's."""
    a = m["args"]
    zs = {"zs_text": torch.from_numpy(text), "zs_normal": torch.from_numpy(text_normal)} if m.get("zs_anchor") else {}
    net = CausalAnomalyNet(in_dim=m.get("in_dim", 512), d=a["d_model"], dropout=a["dropout"],
                           input_dropout=a["input_dropout"], **zs)
    net.load_state_dict(m["state"])
    return net.eval()


class Engine:
    """Loads CLIP + the TCNs once. Thread-safe: cameras and uploads share one GPU."""

    def __init__(self, bundle: Path = BUNDLE, device: str | None = None):
        if not Path(bundle).exists():
            raise FileNotFoundError(f"{bundle} not found. Build it once with: .venv/bin/python scripts/build_app_model.py")
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.half = self.device.type == "cuda"
        b = torch.load(bundle, map_location="cpu", weights_only=False)
        self.classes: list[str] = b["classes"]
        self.theft: list[str] = b["theft"]
        self.cal_maxima = np.asarray(b["cal_maxima"], dtype=np.float64)
        self.smooth: int = b["smooth"]
        self.window_s: float = b["window_s"]
        self.info = {k: b[k] for k in ("model", "calibration") if k in b}
        self.text: np.ndarray | None = b.get("text")            # CLIP text prompts (N, 512), or None (cycle 10)
        self.models = [load_net(m, self.text, b.get("text_normal")).to(self.device) for m in b["models"]]
        os.environ.setdefault("HF_HOME", str(paths.DATA_ROOT / "models" / "hf"))
        cached = list((Path(os.environ["HF_HOME"]) / "hub" / "models--openai--clip-vit-base-patch16").glob("snapshots/*/*.bin"))
        if cached:
            # no network at all once the weights are here (transformers would otherwise look for a
            # safetensors version online in the background); must be set before transformers is imported
            os.environ["HF_HUB_OFFLINE"] = "1"
        from transformers import CLIPVisionModelWithProjection
        from transformers.utils import logging as hf_logging
        hf_logging.set_verbosity_error()           # the text tower in the file is not used: no need to list it
        try:                                       # offline when the weights are already on disk (no network call)
            clip = CLIPVisionModelWithProjection.from_pretrained(CLIP_ID, local_files_only=True)
        except OSError:                            # first run only: ~600 MB from Hugging Face
            clip = CLIPVisionModelWithProjection.from_pretrained(CLIP_ID)
        self.clip = (clip.half() if self.half else clip).to(self.device).eval()
        self.mean = torch.tensor(CLIP_MEAN, device=self.device).view(1, 3, 1, 1)
        self.std = torch.tensor(CLIP_STD, device=self.device).view(1, 3, 1, 1)
        self.lock = threading.Lock()

    # ---------- features ----------
    @torch.no_grad()
    def encode(self, frames: list[np.ndarray] | np.ndarray, batch: int = 64) -> np.ndarray:
        """RGB uint8 frames (any size) -> (N, 512) CLIP features. Frames already 224x224 skip the crop."""
        out = []
        for i in range(0, len(frames), batch):
            crops = [f if f.shape[:2] == (224, 224) else crop_224(f) for f in frames[i:i + batch]]
            x = torch.from_numpy(np.stack(crops)).to(self.device).permute(0, 3, 1, 2).float() / 255
            x = (x - self.mean) / self.std
            with self.lock:
                emb = self.clip(pixel_values=x.half() if self.half else x).image_embeds
            out.append(emb.float().cpu().numpy())
        return np.concatenate(out) if out else np.zeros((0, 512), np.float32)

    # ---------- scores ----------
    @torch.no_grad()
    def raw_scores(self, feats: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """(T, 512) -> ensemble probability (T,) BEFORE smoothing, class probabilities (T, C)."""
        x = torch.from_numpy(inputs.build(np.asarray(feats, np.float32), None, self.text))[None].to(self.device)
        ps, cs = [], []
        with self.lock:
            for m in self.models:
                a, c = m(x)
                ps.append(torch.sigmoid(a[0]))
                cs.append(torch.softmax(c[0], -1))
        return torch.stack(ps).mean(0).cpu().numpy(), torch.stack(cs).mean(0).cpu().numpy()

    def scores(self, feats: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        p, c = self.raw_scores(feats)
        return alarm.causal_smooth(p, self.smooth), c

    def threshold(self, alpha: float) -> float:
        return alarm.threshold(self.cal_maxima, alpha)

    def stream(self) -> "Stream":
        return Stream(self)


@dataclass
class Stream:
    """Live state of one camera: push one frame every SNIPPET_SEC, read the latest score."""

    engine: Engine
    feats: deque = field(default_factory=lambda: deque(maxlen=HISTORY))
    raw: deque = field(default_factory=lambda: deque(maxlen=HISTORY))
    p: deque = field(default_factory=lambda: deque(maxlen=HISTORY))       # smoothed scores
    t: deque = field(default_factory=lambda: deque(maxlen=HISTORY))       # wall-clock seconds
    cls: deque = field(default_factory=lambda: deque(maxlen=HISTORY))
    n: int = 0                                                           # snippets seen in total

    def push(self, rgb: np.ndarray, t: float) -> tuple[float, np.ndarray]:
        self.feats.append(self.engine.encode([rgb])[0])
        p, c = self.engine.raw_scores(np.stack(self.feats))
        # Causal conv with left zero-padding: while the buffer is shorter than HISTORY this equals the
        # full-sequence run; after that, the last output only depends on the last 63 snippets anyway.
        self.raw.append(float(p[-1]))
        k = min(self.engine.smooth, len(self.raw))
        s = float(np.mean(list(self.raw)[-k:]))
        self.p.append(s)
        self.t.append(t)
        self.cls.append(c[-1])
        self.n += 1
        return s, c[-1]

    def recent_classes(self, seconds: float = 5.0) -> np.ndarray:
        k = max(1, int(round(seconds / SNIPPET_SEC)))
        return np.mean(list(self.cls)[-k:], 0) if self.cls else np.zeros(len(self.engine.classes))

    def trend(self, seconds: float = 10.0) -> float:
        """Slope of the score over the last seconds, in score units per 10 s (only the past)."""
        k = max(3, int(round(seconds / SNIPPET_SEC)))
        y = np.asarray(list(self.p)[-k:])
        if len(y) < 3:
            return 0.0
        x = np.arange(len(y)) * SNIPPET_SEC
        return float(np.polyfit(x, y, 1)[0] * 10)
