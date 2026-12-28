#!/usr/bin/env python3
"""
Do the embedding pickles actually cover the CSV the config points at?

This is the silent failure that wastes a whole training run. `cmds` shows the
embeddings for pdb_desc were extracted from `new_train.csv`, while the configs
set `data.abset_path` to `train.csv` - a different file with ~1000 more rows.
Items missing an antigen embedding are dropped; items missing a *description*
embedding are served a ZERO VECTOR instead, so a run can be a partial no-text
ablation without anything failing.

The dataset does print the count at startup. This runs in seconds without a GPU
and tells you before you queue anything.

Usage:
  python scripts/repro/check_data.py pdb
  python scripts/repro/check_data.py pdb --csv datasets/abdes/pdb_desc/new_train.csv
"""
from __future__ import annotations

import argparse
import csv
import pickle
import sys
from pathlib import Path

csv.field_size_limit(10 ** 7)

#: Matches the folder each config's embedding paths point at, which is NOT what
#: the names suggest: training_both_optimized.yaml reads full_desc_w_chain_desc
#: and training_swiss_optimized.yaml reads with_chain_desc. Check with:
#:   grep ag_embedding_path configs/training_<ds>_optimized.yaml
SUBDIR = {"pdb": "pdb_desc", "both": "full_desc_w_chain_desc",
          "swiss": "with_chain_desc"}


def load(p):
    with open(p, "rb") as fh:
        return pickle.load(fh)


def report(name, rows, des, ag, ab, des_dim_hint=768):
    ids = [str(r.get("pdb_id")) for r in rows]
    pairs = [(r.get("heavy_chain"), r.get("light_chain")) for r in rows]
    ants = [r.get("antigen") for r in rows]
    n = len(rows)
    hit_d = sum(1 for i in ids if i in des)
    hit_a = sum(1 for a in ants if a in ag)
    hit_b = sum(1 for p in pairs if p in ab) if ab is not None else None

    print(f"\n  {name}  ({n} rows)")
    print(f"    antigen embedding     {hit_a:>6}/{n}  ({100.0 * hit_a / n:5.1f}%)"
          f"   <- missing ones are DROPPED")
    print(f"    description embedding {hit_d:>6}/{n}  ({100.0 * hit_d / n:5.1f}%)"
          f"   <- missing ones get a ZERO VECTOR")
    if hit_b is not None:
        print(f"    antibody embedding    {hit_b:>6}/{n}  ({100.0 * hit_b / n:5.1f}%)"
              f"   <- only used if latent_condition includes 'ab'")

    # Coverage is not content. SciBERT embeds an empty string happily, so a
    # folder can report 100% description coverage while most of the text is
    # blank - with_chain_desc is 74% empty. Those items all receive the SAME
    # constant embedding, which is a no-text ablation wearing a disguise.
    if "description" in rows[0]:
        texts = [(r.get("description") or "").strip() for r in rows]
        blank = sum(1 for t in texts if not t)
        mean_len = sum(len(t) for t in texts) / max(len(texts), 1)
        print(f"    description TEXT      {n - blank:>6}/{n}  "
              f"({100.0 * (n - blank) / n:5.1f}% non-empty, mean {mean_len:.0f} chars)")
        if blank:
            pct = 100.0 * blank / n
            print(f"    WARNING: {blank} items ({pct:.1f}%) have an EMPTY description"
                  f" string.")
            print(f"    They still have an embedding - of the empty string - so coverage")
            print(f"    above reads 100%. All of them share one constant vector, so this")
            print(f"    much of the run is a no-text ablation in disguise.")
            if pct > 50:
                print(f"    At {pct:.0f}% this dataset cannot support a text-conditioning")
                print(f"    claim. Use a CSV whose description column is populated.")
    elif any("desc" in c for c in rows[0]):
        print(f"    NOTE: no 'description' column; has "
              f"{[c for c in rows[0] if 'desc' in c]}. inference_mlm.py requires a")
        print(f"    column literally named 'description' and will refuse this file.")

    bad = n - hit_d
    if bad:
        frac = 100.0 * bad / n
        print(f"    WARNING: {bad} items ({frac:.1f}%) would train on a zero "
              f"description.")
        if frac > 5:
            print(f"    At {frac:.0f}% this run is partly a no-text ablation whether "
                  f"or not you meant it to be.")
            print(f"    Either point data.abset_path at the CSV the embeddings were "
                  f"built from,")
            print(f"    or re-extract: datasets/extract_embedding.py --modality text "
                  f"--input_csv <this csv>")
    return {"n": n, "antigen": hit_a, "description": hit_d, "antibody": hit_b}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dataset", choices=sorted(SUBDIR))
    ap.add_argument("--root", default="datasets/abdes")
    ap.add_argument("--csv", default=None,
                    help="check one CSV only; default: every CSV in the folder")
    args = ap.parse_args()

    d = Path(args.root) / SUBDIR[args.dataset]
    if not d.is_dir():
        raise SystemExit(f"no such directory: {d}")

    for split in ("train", "test"):
        emb = d / "emb"
        des_p, ag_p, ab_p = (emb / f"{split}_description.pkl",
                             emb / f"{split}_antigen.pkl",
                             emb / f"{split}_antibody.pkl")
        if not des_p.exists() or not ag_p.exists():
            # with_chain_desc keeps an older copy at the folder root
            des_p, ag_p, ab_p = (d / f"{split}_description.pkl",
                                 d / f"{split}_antigen.pkl",
                                 d / f"{split}_antibody.pkl")
        if not des_p.exists() or not ag_p.exists():
            print(f"\n== {split}: no embedding pickles found under {d}")
            continue

        des, ag = load(des_p), load(ag_p)
        ab = load(ab_p) if ab_p.exists() else None
        any_val = next(iter(des.values()), None)
        width = getattr(any_val, "shape", [None])[-1] if any_val is not None else "?"
        print(f"\n== {split}: {len(des)} descriptions (width {width}), "
              f"{len(ag)} antigens"
              + (f", {len(ab)} antibodies" if ab is not None else ""))
        print(f"   {des_p}")

        candidates = ([Path(args.csv)] if args.csv else
                      sorted(p for p in d.glob("*.csv")
                             if split in p.name
                             or (split == "train" and "train" in p.name)))
        if not candidates:
            print(f"   no {split} CSV in {d}")
            continue
        best = None
        for c in candidates:
            rows = list(csv.DictReader(open(c, encoding="utf-8", newline="")))
            if not rows or "pdb_id" not in rows[0]:
                continue
            st = report(c.name, rows, des, ag, ab)
            score = st["description"] / st["n"]
            if best is None or score > best[1]:
                best = (c.name, score)
        if best and not args.csv:
            print(f"\n    Best description coverage: {best[0]} "
                  f"({100.0 * best[1]:.1f}%). Point data.abset_path at that one,")
            print(f"    or re-extract embeddings from whichever CSV you intend to use.")
    print()


if __name__ == "__main__":
    main()
