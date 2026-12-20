"""Figures for the docs/README from the JSON/NPZ results (reads whatever exists in results/)."""

from __future__ import annotations

import glob
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from dss import paths

FIG = paths.REPO_ROOT / "docs" / "figures"
plt.rcParams.update({"figure.dpi": 130, "font.size": 10, "axes.spines.top": False, "axes.spines.right": False})


def horizon_curves() -> None:
    files = sorted(glob.glob(str(paths.RESULTS / "cycle3_*_seed0.json")))
    if not files:
        return
    fig, ax = plt.subplots(figsize=(6, 3.6))
    for f in files:
        d = json.loads(Path(f).read_text())
        taus = sorted(float(t) for t in d["horizon_action_mcr@5"])
        ax.plot(taus, [d["horizon_action_mcr@5"][str(t)] for t in taus], marker="o", ms=3, label=d["tag"])
    ax.axvline(1.0, color="grey", lw=0.8, ls="--")
    ax.set_xlabel("anticipation time τ_a (s)")
    ax.set_ylabel("action mean top-5 recall (%)")
    ax.set_title("How far ahead can it see? (EK-100 validation)")
    ax.invert_xaxis()
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(FIG / "horizon_curve.png")


def aci_curves(tag: str) -> None:
    f = paths.RESULTS / f"cycle5_curves_{tag}_seed0.npz"
    if not f.exists():
        return
    d = np.load(f)
    w = 500
    roll = lambda x: np.convolve(x, np.ones(w) / w, mode="valid")
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(7, 5), sharex=True)
    for name, label in (("static", "static (calibrated on training participants)"),
                        ("aci_g0.005_update", "ACI γ=0.005 + learns from validated outcomes")):
        if f"{name}_err" in d:
            a1.plot(1 - roll(d[f"{name}_err"]), label=label, lw=1)
            a2.plot(roll(d[f"{name}_size"].astype(float)), lw=1)
    a1.axhline(0.9, color="k", lw=0.8, ls="--")
    a1.set_ylabel(f"coverage (rolling {w})")
    a1.legend(frameon=False, fontsize=8)
    a1.set_title("Noun sets, target 90%: the validation loop (passo 5) in action")
    a2.set_ylabel("mean set size")
    a2.set_xlabel("validation segments in temporal order")
    fig.tight_layout()
    fig.savefig(FIG / "aci_noun.png")


if __name__ == "__main__":
    FIG.mkdir(parents=True, exist_ok=True)
    horizon_curves()
    import sys
    aci_curves(sys.argv[1] if len(sys.argv) > 1 else "rgb_flow_obj")
    print(sorted(p.name for p in FIG.glob("*.png")))
