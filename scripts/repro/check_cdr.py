#!/usr/bin/env python3
"""
Validate CDR-H3 assignment over a dataset CSV before spending GPU time on it.

The CDR window decides what "CDR-H3 recovery" means. A window shifted two
residues upstream sits on the near-invariant Cys-Ala-Arg motif that closes
framework 3 and collects almost-free matches, so a wrong window inflates the
headline figure without any crash. This script reports, for a CSV:

  * which assignment methods this environment can use
  * how many heavy chains each one annotates, and why the rest fail
  * the H3 length distribution, against the known repertoire distribution
  * where available, the per-sequence agreement between ANARCI and the regex
    fallback, which is the only direct check on the fallback

No torch, no GPU, no checkpoint. Run it first.

Usage:
  python scripts/repro/check_cdr.py datasets/abdes/pdb_desc/test.csv
  python scripts/repro/check_cdr.py datasets/abdes/pdb_desc/test.csv --limit 500
"""
from __future__ import annotations

import argparse
import os
import statistics
import sys
from collections import Counter

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

import pandas as pd                                                  # noqa: E402

from src.utils.cdr import (annotate, cdr_h3, CDRError,               # noqa: E402
                           available_methods, _annotate_motif)

#: CDR-H3 lengths in the human/mouse repertoire run ~3-25, median ~13 (Chothia).
EXPECTED_MEDIAN = (8, 18)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("csv")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--scheme", default="chothia")
    ap.add_argument("--column", default="heavy_chain")
    args = ap.parse_args()

    methods = available_methods()
    print("CDR assignment methods importable here:")
    for k, v in methods.items():
        print(f"  {k:<10} {'yes' if v else 'NO'}")
    if not (methods["abnumber"] or methods["anarci"]):
        print("\n  Neither abnumber nor anarci is installed, so only the regex")
        print("  fallback is available. Windows from it are NOT the same windows")
        print("  the comparison baselines use, so a recovery figure measured on")
        print("  them is not comparable:")
        print("      conda install -c bioconda anarci abnumber")

    df = pd.read_csv(args.csv)
    if args.column not in df.columns:
        raise SystemExit(f"{args.csv} has no {args.column!r} column")
    if args.limit:
        df = df.head(args.limit)
    seqs = [s for s in df[args.column] if isinstance(s, str) and s]
    print(f"\n{len(seqs)} heavy chains from {args.csv}"
          f" ({len(df) - len(seqs)} rows had no usable sequence)")

    # ---- the method the pipeline would actually use ----------------------
    ok, lengths, used, failures = 0, [], Counter(), Counter()
    for s in seqs:
        try:
            lo, hi, method = cdr_h3(s, scheme=args.scheme, allow_motif=True)
        except CDRError as exc:
            failures[str(exc).splitlines()[-1][:70]] += 1
            continue
        ok += 1
        lengths.append(hi - lo)
        used[method] += 1

    print(f"\nannotated {ok}/{len(seqs)}  ({100.0 * ok / max(len(seqs), 1):.1f}%)")
    print(f"  by method: {dict(used)}")
    if len(used) > 1:
        print("  WARNING: more than one method was used across this file. Those are")
        print("  different window definitions; pooling recovery over them mixes two")
        print("  quantities. The dataset and design scripts refuse to do it.")
    if failures:
        print("  failures:")
        for reason, n in failures.most_common(5):
            print(f"    {n:>5} x {reason}")

    if lengths:
        lengths.sort()
        med = statistics.median(lengths)
        print(f"\nH3 length: min={lengths[0]} p25={lengths[len(lengths)//4]} "
              f"median={med} p75={lengths[3*len(lengths)//4]} max={lengths[-1]}")
        if not EXPECTED_MEDIAN[0] <= med <= EXPECTED_MEDIAN[1]:
            print(f"  WARNING: a median of {med} is outside the expected "
                  f"{EXPECTED_MEDIAN[0]}-{EXPECTED_MEDIAN[1]} for CDR-H3. The window "
                  f"is probably misplaced.")
        else:
            print("  consistent with the known CDR-H3 length distribution")

        first = Counter(s[lo] for s, (lo, hi) in
                        ((s, cdr_h3(s, scheme=args.scheme, allow_motif=True)[:2])
                         for s in seqs if _safe(s, args.scheme)))
        top = first.most_common(5)
        total = sum(first.values()) or 1
        print(f"\nfirst residue of the window: {top}")
        if top and top[0][1] / total > 0.5:
            print(f"  WARNING: {top[0][0]!r} opens {100.0 * top[0][1] / total:.0f}% of "
                  f"windows. A dominant first residue means the window includes a "
                  f"conserved framework anchor, which is near-free recovery.")
        else:
            print("  no dominant first residue - the conserved anchor is excluded")

    # ---- agreement between ANARCI and the fallback ----------------------
    if methods["abnumber"] or methods["anarci"]:
        agree = disagree = neither = 0
        shifts = Counter()
        for s in seqs:
            try:
                ann = annotate(s, "H", args.scheme, allow_motif=False)
                a = ann.span("H3")
            except CDRError:
                neither += 1
                continue
            try:
                b = _annotate_motif(s, "H").span("H3")
            except CDRError:
                neither += 1
                continue
            if a == b:
                agree += 1
            else:
                disagree += 1
                shifts[(b[0] - a[0], b[1] - a[1])] += 1
        total = agree + disagree
        if total:
            print(f"\nANARCI vs regex fallback on {total} chains: "
                  f"{agree} identical ({100.0 * agree / total:.1f}%), {disagree} differ")
            if shifts:
                print("  most common (start, end) offsets of the fallback:")
                for (ds, de), n in shifts.most_common(5):
                    print(f"    {n:>5} x start{ds:+d} end{de:+d}")
                print("  Any non-zero offset is a different region. Use ANARCI for")
                print("  anything you report.")
    print()


def _safe(s, scheme):
    try:
        cdr_h3(s, scheme=scheme, allow_motif=True)
        return True
    except CDRError:
        return False


if __name__ == "__main__":
    main()
