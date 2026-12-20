"""Cycle 8 (issue #1): ensemble of trained anticipation models.

Averages the log-softmax of every head (action, verb, noun, context, ...) over several prediction
files. Softmax of the averaged log-probabilities = the normalised geometric mean of the members:
a class must be likely for most members to stay on top, which removes single-model noise.
The result is saved as a new prediction file, so fuse_context.py and conformal_what.py work on it
unchanged.

Usage: .venv/bin/python scripts/ensemble_preds.py --inputs rgb_flow_obj:0 rgb_flow_obj:1 hp03:0 --out ens_a
       .venv/bin/python scripts/fuse_context.py --tag ens_a --seed 0
"""

from __future__ import annotations

import argparse

import numpy as np
import torch

from dss import paths


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--inputs", nargs="+", required=True, help="tag:seed pairs")
    ap.add_argument("--out", required=True, help="output tag (saved as {out}_seed0.npz)")
    args = ap.parse_args()
    files = [np.load(paths.DATA_ROOT / "preds" / f"{t}_seed{s}.npz", allow_pickle=True)
             for t, s in (x.rsplit(":", 1) for x in args.inputs)]
    ref = files[0]
    for f in files[1:]:
        assert (f["tune_ids"] == ref["tune_ids"]).all() and (f["val_ids"] == ref["val_ids"]).all(), "ids differ"
    keys = [k for k in ref.files if not k.endswith("_ids")]
    out = {"tune_ids": ref["tune_ids"], "val_ids": ref["val_ids"]}
    for k in keys:
        lp = [torch.log_softmax(torch.as_tensor(f[k]).float(), -1) for f in files]
        out[k] = torch.stack(lp).mean(0).numpy()
    dst = paths.DATA_ROOT / "preds" / f"{args.out}_seed0.npz"
    np.savez_compressed(dst, members=np.array(args.inputs), **out)
    print(f"wrote {dst} from {len(files)} members, heads: {keys}")


if __name__ == "__main__":
    main()
