"""Cycle 14 (issue #13): CLIP text embeddings of the UCA captions (UCF-Crime Annotation, Yuan et al. CVPR 2024).

UCA gives, for 1854 UCF-Crime videos, every event (normal or not) as a sentence with start and end in seconds.
We embed each sentence with the same CLIP ViT-B/16 as the image features, so "what will happen next" can be
predicted in CLIP space and read back as text (open vocabulary).

Usage: .venv/bin/python scripts/uca_text.py   ->  data/cache/uca_text.npz
"""

from __future__ import annotations

import json
import os

import numpy as np
import torch

from dss import paths

UCA_DIR = paths.DATA_ROOT / "raw" / "ucf_crime" / "uca"
OUT = paths.DATA_ROOT / "cache" / "uca_text.npz"


def read_uca() -> dict[str, dict]:
    d = {}
    for part in ("Train", "Val", "Test"):
        d.update(json.loads((UCA_DIR / f"UCFCrime_{part}.json").read_text()))
    return d


def main() -> None:
    os.environ.setdefault("HF_HOME", str(paths.DATA_ROOT / "models" / "hf"))
    from transformers import CLIPModel, CLIPTokenizer
    tok = CLIPTokenizer.from_pretrained("openai/clip-vit-base-patch16")
    m = CLIPModel.from_pretrained("openai/clip-vit-base-patch16").eval().cuda().half()
    uca = read_uca()
    vids, starts, ends, sents = [], [], [], []
    for v, r in sorted(uca.items()):
        for (s, e), t in zip(r["timestamps"], r["sentences"]):
            vids.append(v)
            starts.append(float(s))
            ends.append(float(e))
            sents.append(t.strip())
    embs = []
    with torch.no_grad():
        for i in range(0, len(sents), 256):
            b = tok(sents[i:i + 256], padding=True, truncation=True, max_length=77, return_tensors="pt").to("cuda")
            e = m.get_text_features(**b)
            e = e.pooler_output if hasattr(e, "pooler_output") else e
            embs.append(torch.nn.functional.normalize(e.float(), dim=-1).cpu().numpy())
    emb = np.concatenate(embs).astype(np.float32)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    np.savez(OUT, emb=emb, video=np.array(vids), start=np.array(starts, np.float32), end=np.array(ends, np.float32),
             sentence=np.array(sents))
    print(f"wrote {OUT}: {emb.shape[0]} captions from {len(uca)} videos")


if __name__ == "__main__":
    main()
