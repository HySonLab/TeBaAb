#!/usr/bin/env python3
"""
Does swapping the description change the design?

The sharpest test of text conditioning, and the one an ablation cannot answer.
For each item it designs CDR-H3 several times from an identical starting state,
varying ONLY the description embedding:

    real      the item's own description
    zero      a zero vector
    shuffle_k another item's description, k = 1..K

The RNG is reseeded identically before every generation, so any difference
between two designs is caused by the description and nothing else. That is the
part a separate run of design_cdrh3.py cannot guarantee.

Reported:
  change_rate   fraction of items whose design differs at all from `real`
  hamming       mean per-position difference from the `real` design
  aar           recovery of each condition, for reference

Read it like this:

  real == zero == shuffle            text is ignored entirely
  real != zero, real == shuffle      the model uses the PRESENCE of a
                                     description, not its content. The
                                     text-conditioning claim does not hold.
  real != zero, real != shuffle      the content matters. Only then is a
                                     text-conditioning claim supported.

Usage:
  python scripts/experiments/text_counterfactual.py \
      --config runs/fixed_pdb_seed0/resolved_config.yaml \
      --checkpoint runs/fixed_pdb_seed0/checkpoints_mlm/checkpoint-*.ckpt \
      --test-csv datasets/abdes/pdb_desc/test.csv \
      --antigen-pkl datasets/abdes/pdb_desc/emb/test_antigen.pkl \
      --description-pkl datasets/abdes/pdb_desc/emb/test_description.pkl \
      --limit 200 --swaps 3 --out runs/fixed_pdb_seed0/counterfactual.csv
"""
from __future__ import annotations

import argparse
import os
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

from omegaconf import OmegaConf                                      # noqa: E402
from src.models.modules.cvae_mlm import MaskedLanguageCVAE           # noqa: E402
from src.utils.constants import convert_seqs2ids, get_token2id       # noqa: E402
from src.utils.cdr import cdr_h3, CDRError                           # noqa: E402

CHAIN_SEPARATOR = "|"


def hamming(a: str, b: str) -> float:
    if not a or len(a) != len(b):
        return float("nan")
    return sum(x != y for x, y in zip(a, b)) / len(a)


def recovery(native: str, designed: str) -> float:
    if not native:
        return float("nan")
    n = len(native)
    d = (designed or "")[:n].ljust(n, "-")
    return sum(x == y for x, y in zip(native, d)) / n


def load_pickle(p):
    with open(p, "rb") as fh:
        return pickle.load(fh)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--test-csv", required=True)
    ap.add_argument("--antigen-pkl", required=True)
    ap.add_argument("--description-pkl", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--limit", type=int, default=200)
    ap.add_argument("--swaps", type=int, default=3,
                    help="how many foreign descriptions to try per item")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--greedy", action="store_true",
                    help="argmax decoding. Recommended: it removes sampling noise "
                         "entirely, so a difference can only come from the text.")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--allow-motif-cdr", action="store_true")
    args = ap.parse_args()

    if not args.greedy:
        print("note: with stochastic decoding a reseed before each generation keeps "
              "the sampling path identical, but --greedy is the cleaner instrument.",
              file=sys.stderr)

    cfg = OmegaConf.load(args.config)
    model = MaskedLanguageCVAE.load_from_checkpoint(
        args.checkpoint, cfg=cfg, map_location=args.device).eval().to(args.device)
    conds = list(getattr(model, "latent_condition", []))
    print(f"checkpoint conditions on {conds}")
    if "des" not in conds:
        raise SystemExit(
            f"this checkpoint does not condition on text (latent_condition={conds}); "
            f"every condition below would be identical by construction. Run this on "
            f"a checkpoint trained with 'des'."
        )

    df = pd.read_csv(args.test_csv).head(args.limit)
    ag = load_pickle(args.antigen_pkl)
    des = load_pickle(args.description_pkl)
    t2i = get_token2id()
    id2tok = {v: k for k, v in t2i.items()}
    max_len = cfg.model.max_ab_seq_len
    des_dim = cfg.model.des_dimen
    rng = np.random.default_rng(args.seed)

    usable = [
        (str(r["pdb_id"]), r["heavy_chain"], r["light_chain"], r["antigen"])
        for _, r in df.iterrows()
        if isinstance(r["heavy_chain"], str) and isinstance(r["light_chain"], str)
        and r["antigen"] in ag and str(r["pdb_id"]) in des
    ]
    if len(usable) < 2:
        raise SystemExit(f"only {len(usable)} usable items; need at least 2 to swap")
    print(f"{len(usable)} usable items of {len(df)}")

    def design(ids, d_vec, a_vec):
        """One generation from a fixed RNG state."""
        torch.manual_seed(args.seed)
        np.random.seed(args.seed)
        d_t = torch.as_tensor(np.asarray(d_vec, dtype=np.float32)).reshape(1, -1).to(args.device)
        a_t = torch.as_tensor(np.asarray(a_vec, dtype=np.float32)).reshape(1, -1).to(args.device)
        with torch.inference_mode():
            out, _ = model.predict_masked_positions(
                ids, None, a_t, d_t,
                temperature=args.temperature, greedy=args.greedy)
        return out

    rows = []
    for i, (pdb_id, heavy, light, antigen) in enumerate(usable):
        try:
            lo, hi, method = cdr_h3(heavy, allow_motif=args.allow_motif_cdr)
        except CDRError:
            continue
        native_h3 = heavy[lo:hi]
        full = heavy + CHAIN_SEPARATOR + light
        base = torch.tensor(
            convert_seqs2ids([full], add_sos=True, add_eos=True, max_length=max_len)[0],
            dtype=torch.long).unsqueeze(0)
        start, end = lo + 1, hi + 1
        base[0, start:end] = t2i["<mask>"]
        base = base.to(args.device)
        a_vec = ag[antigen]

        def h3_of(ids):
            return "".join(id2tok.get(t, "X") for t in ids[0, start:end].tolist())

        conditions = [("real", des[pdb_id])]
        conditions.append(("zero", np.zeros(des_dim, dtype=np.float32)))
        # Foreign descriptions, drawn from items with a DIFFERENT antigen: a
        # swap within the same antigen is not a counterfactual, it is noise.
        others = [o for o in usable if o[3] != antigen and o[0] != pdb_id]
        if others:
            picks = rng.choice(len(others), size=min(args.swaps, len(others)),
                               replace=False)
            for j, pick in enumerate(picks):
                conditions.append((f"shuffle_{j}", des[others[int(pick)][0]]))

        designs = {}
        for name, d_vec in conditions:
            designs[name] = h3_of(design(base, d_vec, a_vec))

        ref = designs["real"]
        for name, seq in designs.items():
            rows.append({
                "pdb_id": pdb_id, "condition": name, "h3_len": hi - lo,
                "native_h3": native_h3, "designed_h3": seq,
                "aar": recovery(native_h3, seq),
                "hamming_vs_real": hamming(ref, seq),
                "changed": seq != ref,
                "cdr_method": method,
            })
        if (i + 1) % 25 == 0:
            print(f"  {i + 1}/{len(usable)}")

    if not rows:
        raise SystemExit("no items could be annotated")

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    res = pd.DataFrame(rows)
    res.to_csv(out, index=False)

    res["group"] = res["condition"].str.replace(r"shuffle_\d+", "shuffle", regex=True)
    n_items = res["pdb_id"].nunique()
    print(f"\n{n_items} items\n")
    summary = res.groupby("group").agg(
        n=("pdb_id", "size"),
        aar=("aar", "mean"),
        hamming_vs_real=("hamming_vs_real", "mean"),
        change_rate=("changed", "mean"),
    )
    print(summary.to_string(float_format=lambda v: f"{v:.4f}"))

    zero = summary.loc["zero"] if "zero" in summary.index else None
    shuf = summary.loc["shuffle"] if "shuffle" in summary.index else None
    print()
    if zero is not None and shuf is not None:
        zc, sc = zero["change_rate"], shuf["change_rate"]
        if zc < 0.01 and sc < 0.01:
            print("VERDICT: the design never changes. The text channel is wired but")
            print("  the model ignores it. No text-conditioning claim is supported.")
        elif sc < 0.01 <= zc:
            print("VERDICT: zeroing the description changes the design but swapping it")
            print("  does not. The model uses the PRESENCE of a description, not its")
            print("  content. A text-conditioning claim is NOT supported by this.")
        else:
            print(f"VERDICT: swapping the description changes {sc:.1%} of designs")
            print(f"  (mean Hamming {shuf['hamming_vs_real']:.3f}). The content matters.")
            print("  Confirm the direction with the AAR column: a real description")
            print("  should recover the native loop better than a foreign one.")
            if shuf["aar"] >= zero["aar"] and shuf["aar"] >= summary.loc["real", "aar"]:
                print("  CAUTION: a foreign description scores no worse than the real")
                print("  one, so the change is not an improvement - the model is")
                print("  reacting to the text without using it correctly.")
    print(f"\n-> {out}")


if __name__ == "__main__":
    main()
