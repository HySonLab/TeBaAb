"""antibody_bench — run antibody design baselines and compare them.

Four baselines, three Python environments, one schema. Each baseline produces
**sequences and structures** into its own folder under `runs/`, and the
comparison reads only those folders.

Generate for one baseline::

    import antibody_bench as ab
    ab.run("abopd")                 # or "bfn", "aamfm", "rfantibody"

Generate for all of them, then compare::

    ab.run_all()
    ab.compare()

Change the run scale first::

    ab.CONFIG.abopd_samples = 32
    ab.CONFIG.rf_num_designs = 20

What lands on disk::

    runs/<Baseline>/designs.csv        one row per design, shared schema
    runs/<Baseline>/sequences.fasta    the designed regions
    runs/<Baseline>/structures/*.pdb   one model per design
    runs/<Baseline>/meta.json          what ran, with what, how long
    runs/comparison/                   tables, figures, comparison_report.md

Three things this package refuses to do, because each is a way a comparison
quietly lies:

* score a *threaded* model (a sequence placed on the backbone it was
  conditioned on) against that same backbone — the RMSD is 0 by construction;
* pool a design-vs-native RMSD with a design-vs-re-prediction one;
* write 0 where a baseline cannot produce a metric, since 0 sorts as best.
"""
from __future__ import annotations

from pathlib import Path

from .config import CONFIG, RUNS, SCRATCH, RunConfig, Target, comparison_dir, prepare_dirs
from .core import registry

__all__ = [
    "CONFIG", "RUNS", "SCRATCH", "RunConfig", "Target",
    "run", "run_all", "compare", "status", "baselines", "get",
]

__version__ = "0.1.0"


def baselines() -> list[str]:
    """Names you can pass to `run`."""
    return registry.names()


def get(name: str, config: RunConfig | None = None):
    """The runner object for one baseline, for when you want finer control."""
    return registry.get(name, config=config or CONFIG)


def run(name: str, config: RunConfig | None = None, force: bool = False):
    """Generate sequences and structures for one baseline.

    Resumable: a baseline whose `designs.csv` already exists skips itself
    unless `force=True`.
    """
    prepare_dirs()
    runner = get(name, config)
    designs = runner.run(force=force)
    return designs


def run_all(config: RunConfig | None = None, force: bool = False,
            only: list[str] | None = None, skip: list[str] | None = None) -> dict:
    """Run every baseline in turn. One failure never stops the rest."""
    prepare_dirs()
    chosen = [registry.resolve(n) for n in (only or registry.names())]
    for n in (skip or []):
        canonical = registry.resolve(n)
        if canonical in chosen:
            chosen.remove(canonical)
    out = {}
    for name in chosen:
        out[name] = run(name, config=config, force=force)
    print_status()
    return out


def status(runs: Path | None = None) -> dict:
    from .comparison.harvest import present
    return present(runs)


def print_status(runs: Path | None = None) -> None:
    from .core.io import Stage
    st = status(runs)
    print(f"\n{'baseline':<22}{'designs':>8}{'structures':>12}{'minutes':>9}")
    print("-" * 51)
    for name, s in st.items():
        mins = next((v for k, v in Stage.times.items() if k.startswith(name)), None)
        total = sum(v for k, v in Stage.times.items() if k.startswith(name)) or None
        label = f"{total:.1f}" if total else ("FAILED" if s["failed"] else "-")
        print(f"{name:<22}{s['designs']:>8}{s['structures']:>12}{label:>9}")
    print("-" * 51)
    missing = [n for n, s in st.items() if not s["done"]]
    if missing:
        print(f"absent: {', '.join(missing)} - the comparison reports the gap "
              f"rather than guessing")


def compare(config: RunConfig | None = None, runs: Path | None = None,
            show: bool = True) -> dict:
    """Harvest every finished baseline, derive the comparable metrics, draw the
    figures, write the report. Works with whatever subset finished."""
    import pandas as pd

    from .comparison import figures as F
    from .comparison import harvest as H
    from .comparison import metrics as M
    from .comparison import report as R

    cfg = config or CONFIG
    out_dir = comparison_dir()
    fig_dir = out_dir / "figures"

    bundle = H.build(runs, verbose=True)
    designs = bundle["designs"]

    if len(bundle["agreement"]):
        print("\nCDR window agreement:")
        print(bundle["agreement"].to_string(index=False))
        ag = bundle["agreement"]
        bad = ag[ag["agrees"] == False]  # noqa: E712 - None means "not designed"
        skipped = int(ag["agrees"].isna().sum())
        if skipped:
            print(f"({skipped} window(s) designed by no baseline in this run, "
                  f"so not checked)")
        if len(bad):
            print(f"\n*** {len(bad)} window(s) disagree with the canonical reference. "
                  f"Treat any raw recovery,\n*** loop RMSD or diversity figure from "
                  f"those as unreliable until reconciled.")

    tables = {
        "designs_unified": designs.drop(columns=["_dir"], errors="ignore"),
        "summary_by_baseline": M.summary(designs),
        "recovery_window_split": M.recovery_split_table(designs),
        "diversity_by_batch": M.diversity(designs),
        "structural_agreement": M.structural_agreement(designs),
        "structure_quality": M.structure_quality(designs),
        "metric_availability": M.availability(designs),
        "cdr_window_agreement": bundle["agreement"],
    }
    for name, df in tables.items():
        if isinstance(df, pd.DataFrame) and len(df):
            df.to_csv(out_dir / f"{name}.csv",
                      index=name in ("summary_by_baseline", "metric_availability"))

    profiles = M.position_profiles(designs, bundle["canonical"])
    for (b, reg), prof in profiles.items():
        prof.to_csv(out_dir / f"positions_{b}_{reg}.csv", index=False)

    F.fig_head_to_head(designs, cfg.target.pdb_id, fig_dir, show=show)
    F.fig_position_profiles(profiles, designs, fig_dir, show=show)
    F.fig_per_cdr(designs, fig_dir, show=show)
    F.fig_loop_rmsd(designs, fig_dir, show=show)
    F.fig_structure_quality(designs, fig_dir, show=show)
    F.fig_denovo_filter(designs, fig_dir, cfg, show=show)
    F.fig_availability(tables["metric_availability"], fig_dir, show=show)

    text = R.build(bundle, cfg, out_dir)
    print("\n" + text)
    print(f"\nwritten to {out_dir}")
    return {**bundle, "tables": tables, "profiles": profiles, "report": text,
            "out_dir": out_dir}
