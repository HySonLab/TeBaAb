"""Command line: `python -m antibody_bench ...`

    python -m antibody_bench list
    python -m antibody_bench run abopd
    python -m antibody_bench run all --abopd-samples 32
    python -m antibody_bench compare
    python -m antibody_bench status
"""
from __future__ import annotations

import argparse
import sys

from . import CONFIG, compare, print_status, run, run_all
from .core import registry


def _add_scale_args(p):
    g = p.add_argument_group("run scale (defaults are small, to prove the pipeline)")
    g.add_argument("--seed", type=int)
    g.add_argument("--bfn-stochastic", type=int, metavar="N",
                   help="stochastic draws per CDR (default %d)" % CONFIG.bfn_stochastic)
    g.add_argument("--abopd-samples", type=int, metavar="N",
                   help="default %d; source notebook 16; paper protocol 100"
                        % CONFIG.abopd_samples)
    g.add_argument("--abopd-batch", type=int, metavar="N",
                   help="lower this on CUDA OOM (default %d)" % CONFIG.abopd_batch)
    g.add_argument("--aamfm-num-targets", type=int, metavar="N")
    g.add_argument("--aamfm-per-target", type=int, metavar="N")
    g.add_argument("--rf-num-designs", type=int, metavar="N",
                   help="RFdiffusion backbones (default %d; ~8 min each)"
                        % CONFIG.rf_num_designs)
    g.add_argument("--rf-num-seqs", type=int, metavar="N")
    g.add_argument("--rf-num-recycles", type=int, metavar="N",
                   help="RF2 recycles; 3 is a fast smoke test (default %d)"
                        % CONFIG.rf_num_recycles)


def _apply_scale(args):
    for key in ("seed", "bfn_stochastic", "abopd_samples", "abopd_batch",
                "aamfm_num_targets", "aamfm_per_target", "rf_num_designs",
                "rf_num_seqs", "rf_num_recycles"):
        val = getattr(args, key, None)
        if val is not None:
            setattr(CONFIG, key, val)
            print(f"config: {key} = {val}")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(
        prog="antibody_bench",
        description="Run antibody design baselines and compare their sequences "
                    "and structures.")
    sub = ap.add_subparsers(dest="cmd", required=True)

    sub.add_parser("list", help="show the baselines and what each produces")
    sub.add_parser("status", help="what has run so far")

    p_run = sub.add_parser("run", help="generate for one baseline, or all")
    p_run.add_argument("baseline", help="name, alias, or 'all'")
    p_run.add_argument("--force", action="store_true",
                       help="re-run even if designs.csv already exists")
    p_run.add_argument("--skip", nargs="*", default=[],
                       help="with 'all': baselines to leave out")
    _add_scale_args(p_run)

    p_cmp = sub.add_parser("compare", help="harvest, compare, draw, report")
    p_cmp.add_argument("--no-show", action="store_true",
                       help="save figures without trying to display them")

    args = ap.parse_args(argv)

    if args.cmd == "list":
        print(f"{'baseline':<22}{'structures':<12}{'rmsd sense':<20}task")
        print("-" * 96)
        for d in registry.describe():
            print(f"{d['baseline']:<22}{d['structure_kind']:<12}"
                  f"{str(d['rmsd_sense'] or '-'):<20}{d['task']}")
        print("\naliases: bfn, abopd, aamfm, rf")
        return 0

    if args.cmd == "status":
        print_status()
        return 0

    if args.cmd == "run":
        _apply_scale(args)
        if args.baseline.lower() == "all":
            run_all(force=args.force, skip=args.skip)
        else:
            run(args.baseline, force=args.force)
            print_status()
        return 0

    if args.cmd == "compare":
        compare(show=not args.no_show)
        return 0

    return 1


if __name__ == "__main__":
    sys.exit(main())
