#!/usr/bin/env python3
"""
Paired comparison of inference_mlm.py result CSVs, one per variant.

The existing evaluate_designed_seq_all*.py scripts report difflib ratios and a
pandas .describe(). That is not enough to claim a variant is better: the runs
share the same test items, so the comparison must be PAIRED, and a difference
of means without a confidence interval or a per-item test says nothing about
whether the ordering would survive a reseed.

Reports, per variant and against a chosen baseline:
  AAR   amino-acid recovery on the designed chain, the field-standard metric
        (position-wise identity over the aligned window; padded/truncated to
        the ground-truth length). Random is 1/20 = 5%.
  dAAR  paired difference vs baseline, with a bootstrap 95% CI over items and
        a two-sided Wilcoxon signed-rank p-value.

Usage:
  python scripts/repro/compare.py --baseline paper=runs/paper/results.csv \
      fixed=runs/fixed/results.csv no-text=runs/no-text/results.csv
"""
import argparse
import sys

import numpy as np
import pandas as pd

try:
    from scipy.stats import wilcoxon
except ImportError:
    wilcoxon = None

RANDOM_AAR = 1.0 / 20.0


def recovery(gt: str, designed: str) -> float:
    """Position-wise identity over the ground-truth length."""
    if not isinstance(gt, str) or not gt:
        return np.nan
    if not isinstance(designed, str):
        designed = ""
    n = len(gt)
    d = designed[:n].ljust(n, "-")
    return sum(a == b for a, b in zip(gt, d)) / n


def load(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    need = {"pdb_id", "chain_masked", "gt_heavy", "gt_light",
            "designed_heavy", "designed_light"}
    missing = need - set(df.columns)
    if missing:
        raise SystemExit(f"{path}: missing columns {sorted(missing)}")
    chains = set(df["chain_masked"].str.lower().unique())
    if len(chains) != 1:
        raise SystemExit(f"{path}: mixes chains {chains}; compare one chain at a time")
    chain = chains.pop()
    df["aar"] = [
        recovery(r[f"gt_{chain}"], r[f"designed_{chain}"]) for _, r in df.iterrows()
    ]
    # One row per item. Duplicate pdb_ids would silently weight some items more.
    if df["pdb_id"].duplicated().any():
        dup = int(df["pdb_id"].duplicated().sum())
        print(f"  note: {path} has {dup} duplicate pdb_id rows; keeping the first",
              file=sys.stderr)
        df = df.drop_duplicates("pdb_id", keep="first")
    return df.set_index("pdb_id")[["aar"]].rename(columns={"aar": "aar"})


def boot_ci(d: np.ndarray, n=10000, seed=0):
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(d), size=(n, len(d)))
    means = d[idx].mean(axis=1)
    return np.percentile(means, 2.5), np.percentile(means, 97.5)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("variants", nargs="+", metavar="NAME=CSV")
    ap.add_argument("--baseline", default=None,
                    help="name of the variant to compare against (default: the first)")
    args = ap.parse_args()

    frames = {}
    for spec in args.variants:
        if "=" not in spec:
            raise SystemExit(f"expected NAME=CSV, got {spec!r}")
        name, path = spec.split("=", 1)
        frames[name] = load(path)
        print(f"loaded {name:<14} n={len(frames[name])}  <- {path}")

    base = args.baseline or args.variants[0].split("=", 1)[0]
    if base not in frames:
        raise SystemExit(f"baseline {base!r} is not among {list(frames)}")

    common = set.intersection(*(set(f.index) for f in frames.values()))
    if not common:
        raise SystemExit("the variants share no pdb_id; are these the same test set?")
    common = sorted(common)
    print(f"\n{len(common)} items common to all variants"
          f" (random AAR = {RANDOM_AAR:.1%})\n")

    b = frames[base].loc[common, "aar"].to_numpy(dtype=float)
    print(f"{'variant':<16}{'AAR':>8}{'sd':>8}{'dAAR':>9}"
          f"{'95% CI':>20}{'p':>10}")
    print("-" * 71)
    for name, f in frames.items():
        a = f.loc[common, "aar"].to_numpy(dtype=float)
        row = f"{name:<16}{a.mean():>7.1%}{a.std(ddof=1):>8.3f}"
        if name == base:
            print(row + f"{'(baseline)':>39}")
            continue
        d = a - b
        lo, hi = boot_ci(d)
        p = ""
        if wilcoxon is not None and np.any(d != 0):
            try:
                p = f"{wilcoxon(a, b).pvalue:.3g}"
            except ValueError:
                p = "n/a"
        elif wilcoxon is None:
            p = "scipy?"
        print(row + f"{d.mean():>+9.1%}{f'[{lo:+.1%}, {hi:+.1%}]':>20}{p:>10}")

    print("\nA CI that straddles 0 means the difference is not resolved by this"
          "\ntest set. Run >=3 seeds per variant before reporting any ordering.")
    print("Reminder: 577 of 769 test records (75.0%) have their heavy+light pair in"
          "\nnew_train.csv, so every AAR here is inflated. Identity-cluster the"
          "\nsplit before these numbers go in a paper.")


if __name__ == "__main__":
    main()
