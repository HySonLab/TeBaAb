#!/usr/bin/env python3
"""
Antigen-conditioned CDR-H3 redesign with a trained TeBaAb checkpoint.

This is the task AntibodyDesignBFN, ABOPD and AAMFM all run, so it is the only
one on which TeBaAb and those baselines produce comparable numbers. The heavy
chain's CDR-H3 is masked and regenerated; everything else is given.

Two outputs:

  <out>.csv        one row per design, with the native and designed H3, the
                   per-design recovery, and the window that was masked
  <out>.designs.csv  the same designs as antibody_bench `Design` records, for
                   antibody_baselines/ to pool with the other baselines
                   (written only with --bench-csv)

Recovery here is position-wise identity over the CDR-H3 window. Random is 5%.
The window comes from src.utils.cdr, which refuses a sequence it cannot number
rather than guessing: a window that slips onto the Cys-Ala-Arg motif ending
framework 3 collects near-free matches and inflates the figure.

Usage:
  python scripts/experiments/design_cdrh3.py \
      --config runs/fixed_pdb_seed0/resolved_config.yaml \
      --checkpoint runs/fixed_pdb_seed0/checkpoints_mlm/checkpoint-*.ckpt \
      --test-csv datasets/abdes/pdb_desc/test.csv \
      --antigen-pkl datasets/abdes/pdb_desc/emb/test_antigen.pkl \
      --description-pkl datasets/abdes/pdb_desc/emb/test_description.pkl \
      --out runs/fixed_pdb_seed0/cdrh3/designs
"""
from __future__ import annotations

import argparse
import json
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
from src.utils.constants import convert_seqs2ids, get_token2id, convert_ids2seqs  # noqa: E402
from src.utils.cdr import cdr_h3, CDRError, available_methods        # noqa: E402

RANDOM_AAR = 1.0 / 20.0
CHAIN_SEPARATOR = "|"


def recovery(native: str, designed: str) -> float:
    if not native:
        return float("nan")
    n = len(native)
    d = (designed or "")[:n].ljust(n, "-")
    return sum(a == b for a, b in zip(native, d)) / n


def load_pickle(path):
    with open(path, "rb") as fh:
        return pickle.load(fh)


def build_masked(heavy, light, lo, hi, max_len, device):
    """Token ids for <sos> HEAVY | LIGHT <eos> with heavy[lo:hi] masked."""
    t2i = get_token2id()
    full = heavy + CHAIN_SEPARATOR + light
    ids = torch.tensor(
        convert_seqs2ids([full], add_sos=True, add_eos=True, max_length=max_len)[0],
        dtype=torch.long,
    ).unsqueeze(0)
    # heavy index i sits at token i + 1 because of <sos>
    start, end = lo + 1, hi + 1
    if end > ids.shape[1]:
        raise ValueError(
            f"CDR-H3 window ends at token {end} but the window is only "
            f"{ids.shape[1]} tokens; raise model.max_ab_seq_len"
        )
    target = ids.clone()
    ids[0, start:end] = t2i["<mask>"]
    return ids.to(device), target.to(device), (start, end)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True,
                    help="the resolved_config.yaml the checkpoint was trained with")
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--test-csv", required=True)
    ap.add_argument("--antigen-pkl", required=True)
    ap.add_argument("--description-pkl", required=True)
    ap.add_argument("--antibody-pkl", default=None,
                    help="only for checkpoints whose latent_condition includes 'ab'")
    ap.add_argument("--out", required=True, help="output prefix (no extension)")
    ap.add_argument("--samples", type=int, default=1,
                    help="designs per item; >1 implies stochastic decoding")
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--greedy", action="store_true",
                    help="argmax decoding; ignores --temperature and forces samples=1")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--cdr-scheme", default="chothia")
    ap.add_argument("--allow-motif-cdr", action="store_true",
                    help="use the regex CDR fallback when ANARCI is absent. The "
                         "resulting windows are NOT comparable with ANARCI windows.")
    ap.add_argument("--description-mode", default="real",
                    choices=["real", "zero", "shuffle"],
                    help="serve each item its own description, a zero vector, or "
                         "another item's - the text-conditioning controls, applied "
                         "at inference without retraining")
    ap.add_argument("--bench-csv", action="store_true",
                    help="also write antibody_bench Design records")
    ap.add_argument("--bench-target", default=None,
                    help="target name for the Design records; default: the pdb_id")
    args = ap.parse_args()

    if args.greedy and args.samples != 1:
        print("--greedy is deterministic; forcing --samples 1", file=sys.stderr)
        args.samples = 1

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    print("CDR methods available:", available_methods())
    cfg = OmegaConf.load(args.config)
    max_len = cfg.model.max_ab_seq_len

    df = pd.read_csv(args.test_csv)
    for col in ("pdb_id", "heavy_chain", "light_chain", "antigen"):
        if col not in df.columns:
            raise SystemExit(f"{args.test_csv} has no {col!r} column")
    if args.limit:
        df = df.head(args.limit)

    ag_emb = load_pickle(args.antigen_pkl)
    des_emb = load_pickle(args.description_pkl)
    ab_emb = load_pickle(args.antibody_pkl) if args.antibody_pkl else None

    model = MaskedLanguageCVAE.load_from_checkpoint(
        args.checkpoint, cfg=cfg, map_location=args.device)
    model = model.eval().to(args.device)
    conds = list(getattr(model, "latent_condition", []))
    print(f"checkpoint conditions on {conds}; posterior={model.posterior}")
    if "ab" in conds and ab_emb is None:
        raise SystemExit(
            "this checkpoint conditions on 'ab' but no --antibody-pkl was given. "
            "Those embeddings must come from extract_embedding.py --mask_chain heavy, "
            "never from the complete antibody."
        )

    des_dim = cfg.model.des_dimen
    zero_des = np.zeros(des_dim, dtype=np.float32)

    # The shuffle control, applied at inference: item i is served item perm[i]'s
    # description. A derangement, so no item keeps its own.
    rng = np.random.default_rng(args.seed)
    perm = None
    if args.description_mode == "shuffle":
        n = len(df)
        perm = rng.permutation(n)
        for _ in range(100):
            if not np.any(perm == np.arange(n)):
                break
            perm = rng.permutation(n)

    rows, skipped = [], {}
    t2i = get_token2id()
    for i, (_, row) in enumerate(df.iterrows()):
        pdb_id = str(row["pdb_id"])
        heavy, light, antigen = row["heavy_chain"], row["light_chain"], row["antigen"]
        if not isinstance(heavy, str) or not isinstance(light, str):
            skipped["non-string chain"] = skipped.get("non-string chain", 0) + 1
            continue
        if antigen not in ag_emb:
            skipped["no antigen embedding"] = skipped.get("no antigen embedding", 0) + 1
            continue
        try:
            lo, hi, method = cdr_h3(heavy, scheme=args.cdr_scheme,
                                    allow_motif=args.allow_motif_cdr)
        except CDRError as exc:
            key = str(exc).splitlines()[-1][:70]
            skipped[key] = skipped.get(key, 0) + 1
            continue

        native_h3 = heavy[lo:hi]

        if args.description_mode == "zero":
            d = zero_des
        elif args.description_mode == "shuffle":
            src = str(df.iloc[perm[i]]["pdb_id"])
            d = des_emb.get(src, zero_des)
        else:
            d = des_emb.get(pdb_id, zero_des)
        if pdb_id not in des_emb and args.description_mode == "real":
            skipped["no description embedding"] = skipped.get("no description embedding", 0) + 1

        d_t = torch.as_tensor(np.asarray(d, dtype=np.float32)).reshape(1, -1).to(args.device)
        a_t = torch.as_tensor(np.asarray(ag_emb[antigen], dtype=np.float32)).reshape(1, -1).to(args.device)
        b_t = None
        if ab_emb is not None:
            key = (heavy, light)
            if key not in ab_emb:
                skipped["no antibody embedding"] = skipped.get("no antibody embedding", 0) + 1
                continue
            b_t = torch.as_tensor(np.asarray(ab_emb[key], dtype=np.float32)).reshape(1, -1).to(args.device)

        masked_ids, _, (start, end) = build_masked(heavy, light, lo, hi, max_len, args.device)

        for s in range(args.samples):
            with torch.inference_mode():
                completed_ids, _ = model.predict_masked_positions(
                    masked_ids, b_t, a_t, d_t,
                    temperature=args.temperature, greedy=args.greedy,
                )
            designed_tokens = completed_ids[0, start:end].tolist()
            id2tok = {v: k for k, v in t2i.items()}
            designed_h3 = "".join(
                id2tok.get(t, "X") for t in designed_tokens
            )
            designed_heavy = heavy[:lo] + designed_h3 + heavy[hi:]
            rows.append({
                "pdb_id": pdb_id,
                "sample_id": s,
                "region": "H_CDR3",
                "cdr_method": method,
                "cdr_scheme": args.cdr_scheme,
                "h3_start": lo,
                "h3_end": hi,
                "native_h3": native_h3,
                "designed_h3": designed_h3,
                "h3_len": hi - lo,
                "aar": recovery(native_h3, designed_h3),
                "native_heavy": heavy,
                "designed_heavy": designed_heavy,
                "light": light,
                "antigen": antigen,
                "description_mode": args.description_mode,
            })

        if (i + 1) % 100 == 0:
            print(f"  {i + 1}/{len(df)} items, {len(rows)} designs")

    if not rows:
        raise SystemExit(f"no designs produced. Skipped: {skipped}")

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    res = pd.DataFrame(rows)
    res.to_csv(out.with_suffix(".csv"), index=False)

    methods = sorted(res["cdr_method"].unique())
    aar = res["aar"]
    print(f"\n{len(res)} designs over {res['pdb_id'].nunique()} items")
    print(f"  CDR window method: {methods}")
    if len(methods) > 1:
        print("  WARNING: windows from more than one method are pooled here; those"
              "\n  are different region definitions and the mean below is not a"
              "\n  single quantity.")
    print(f"  CDR-H3 AAR: mean={aar.mean():.1%}  median={aar.median():.1%}  "
          f"sd={aar.std(ddof=1):.3f}  (random {RANDOM_AAR:.0%})")
    print(f"  H3 length:  median={int(res['h3_len'].median())}  "
          f"range=[{res['h3_len'].min()}, {res['h3_len'].max()}]")
    if skipped:
        print("  skipped:")
        for k, v in sorted(skipped.items(), key=lambda kv: -kv[1]):
            print(f"    {v:>5} x {k}")
    print(f"  -> {out.with_suffix('.csv')}")

    meta = {
        "checkpoint": str(args.checkpoint), "config": str(args.config),
        "test_csv": str(args.test_csv), "seed": args.seed,
        "samples": args.samples, "greedy": args.greedy,
        "temperature": args.temperature,
        "description_mode": args.description_mode,
        "latent_condition": conds, "posterior": model.posterior,
        "cdr_method": methods, "cdr_scheme": args.cdr_scheme,
        "n_designs": len(res), "n_items": int(res["pdb_id"].nunique()),
        "aar_mean": float(aar.mean()), "aar_median": float(aar.median()),
        "skipped": skipped,
    }
    out.with_suffix(".meta.json").write_text(json.dumps(meta, indent=2))

    if args.bench_csv:
        bench = pd.DataFrame([{
            "baseline": "TeBaAb",
            "target": args.bench_target or r["pdb_id"],
            "region": "H_CDR3",
            "sample_id": f"{r['pdb_id']}_{r['sample_id']}",
            "mode": "greedy" if args.greedy else "stochastic",
            "designed_seq": r["designed_h3"],
            "native_seq": r["native_h3"],
            "full_heavy": r["designed_heavy"],
            "full_light": r["light"],
            "length": r["h3_len"],
            "aar_reported": r["aar"],
            # TeBaAb emits sequences only. 'none' keeps the comparison from
            # pooling it with codesign or threaded coordinates.
            "structure_kind": "none",
            "structure_path": None,
            "loop_rmsd": None, "rmsd_sense": None, "bb_rmsd": None,
            "confidence": None, "confidence_kind": None,
            "cdr_method": r["cdr_method"],
            "description_mode": r["description_mode"],
        } for _, r in res.iterrows()])
        bench_path = out.with_suffix(".designs.csv")
        bench.to_csv(bench_path, index=False)
        print(f"  -> {bench_path}  (antibody_bench Design records)")


if __name__ == "__main__":
    main()
