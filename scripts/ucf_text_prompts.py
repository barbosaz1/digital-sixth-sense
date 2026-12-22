"""Cycle 13: CLIP text embeddings of a few CCTV prompts (one row per prompt), for inputs.text_sims.

Usage: .venv/bin/python scripts/ucf_text_prompts.py   ->  data/cache/ucf_text_prompts.npz
"""

from __future__ import annotations

import os

import numpy as np
import torch

from dss import paths
from dss.surveillance.inputs import TEXT_FILE

PROMPTS = {
    "Normal": ["a normal CCTV video of people walking", "an empty shop on a security camera", "a quiet street on CCTV"],
    "Abuse": ["a CCTV video of a person abusing someone"],
    "Arrest": ["a CCTV video of the police arresting a person"],
    "Arson": ["a CCTV video of someone setting a fire"],
    "Assault": ["a CCTV video of a person attacking someone"],
    "Burglary": ["a CCTV video of a burglar breaking into a building"],
    "Explosion": ["a CCTV video of an explosion"],
    "Fighting": ["a CCTV video of people fighting"],
    "RoadAccidents": ["a CCTV video of a car crash"],
    "Robbery": ["a CCTV video of an armed robbery in a shop"],
    "Shooting": ["a CCTV video of a person shooting a gun"],
    "Shoplifting": ["a CCTV video of a person shoplifting, hiding items"],
    "Stealing": ["a CCTV video of a person stealing a car or a bag"],
    "Vandalism": ["a CCTV video of someone vandalising property"],
}


def main() -> None:
    os.environ.setdefault("HF_HOME", str(paths.DATA_ROOT / "models" / "hf"))
    from transformers import CLIPModel, CLIPTokenizer
    tok = CLIPTokenizer.from_pretrained("openai/clip-vit-base-patch16")
    m = CLIPModel.from_pretrained("openai/clip-vit-base-patch16").eval()
    names, texts = [], []
    for k, v in PROMPTS.items():
        for t in v:
            names.append(k)
            texts.append(t)
    with torch.no_grad():
        e = m.get_text_features(**tok(texts, padding=True, return_tensors="pt"))
        e = e.pooler_output if hasattr(e, "pooler_output") else e
    e = torch.nn.functional.normalize(e, dim=-1).numpy().astype(np.float32)
    TEXT_FILE.parent.mkdir(parents=True, exist_ok=True)
    np.savez(TEXT_FILE, emb=e, names=np.array(names), texts=np.array(texts))
    print(f"wrote {TEXT_FILE}: {e.shape}")


if __name__ == "__main__":
    main()
