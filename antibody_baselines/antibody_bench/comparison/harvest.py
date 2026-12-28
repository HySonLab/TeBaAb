"""Read every baseline's designs.csv into one frame, and derive the metrics
that are actually comparable.

Nothing here invents a value. A baseline that did not run contributes no rows;
a metric a baseline cannot produce stays NaN.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from ..config import RUNS
from ..core import registry
from ..core.numbering import recovery_split, reconcile_window
from ..core.structure import structure_report

#: Columns every baseline's designs.csv carries.
CORE_COLUMNS = [
    "baseline", "target", "region", "sample_id", "mode",
    "designed_seq", "native_seq", "length", "aar_reported",
    "structure_path", "structure_kind", "loop_rmsd", "rmsd_sense", "bb_rmsd",
    "confidence", "confidence_kind",
]


def load_designs(runs: Path | None = None) -> pd.DataFrame:
    """Concatenate runs/<Baseline>/designs.csv for every baseline present."""
    runs = Path(runs or RUNS)
    frames = []
    for name in registry.names():
        csv = runs / name / "designs.csv"
        if not csv.exists() or csv.stat().st_size == 0:
            continue
        df = pd.read_csv(csv)
        df["baseline"] = name
        df["_dir"] = str(runs / name)
        frames.append(df)
    if not frames:
        raise FileNotFoundError(
            f"No baseline produced a designs.csv under {runs}. Run at least one "
            f"baseline first: antibody_bench.run('abopd')")
    out = pd.concat(frames, ignore_index=True)
    for c in CORE_COLUMNS:
        if c not in out:
            out[c] = np.nan
    out["sample_id"] = out["sample_id"].astype(str)
    return out


def present(runs: Path | None = None) -> dict:
    runs = Path(runs or RUNS)
    status = {}
    for name in registry.names():
        d = runs / name
        csv = d / "designs.csv"
        ok = csv.exists() and csv.stat().st_size > 0
        status[name] = {
            "done": ok,
            "designs": len(pd.read_csv(csv)) if ok else 0,
            "structures": len(list((d / "structures").glob("*.pdb"))) if d.exists() else 0,
            "failed": (d / "FAILED.txt").exists(),
        }
    return status


def canonical_cdrs(runs: Path | None = None) -> tuple[dict, str | None]:
    """The reference CDR windows every baseline is checked against.

    AntibodyDesignBFN's run writes them: `abnumber`/ANARCII renumbers to Chothia
    in-process, which is the most trustworthy labelling available here. ABOPD's
    verified windows are the fallback.
    """
    runs = Path(runs or RUNS)
    p = runs / "AntibodyDesignBFN" / "canonical_cdrs.json"
    if p.exists():
        blob = json.loads(p.read_text())
        return ({(blob["target"], k): v for k, v in blob["cdrs"].items()},
                f'AntibodyDesignBFN ({blob["scheme"]})')
    p = runs / "ABOPD" / "cdr_windows.json"
    if p.exists():
        blob = json.loads(p.read_text())
        meta = json.loads((runs / "ABOPD" / "meta.json").read_text())
        target = meta.get("config", {}).get("target", {}).get("pdb_id", "unknown")
        return ({(target, k): v for k, v in blob.items()},
                "ABOPD (Chothia-verified structure) - AntibodyDesignBFN did not run")
    return {}, None


def window_agreement(designs: pd.DataFrame, canonical: dict) -> pd.DataFrame:
    """Does every baseline window each CDR the same way?

    A window that slips onto the conserved `YYCAR` anchor closing FR3 pulls four
    near-invariant, rigid framework positions into every average: it inflates
    recovery, deflates loop RMSD and deflates diversity at once, and only the
    first of those is a number anyone thinks to re-check.
    """
    rows = []
    for (target, region), canon in sorted(canonical.items()):
        row = {"target": target, "region": region, "canonical": canon}
        for b in sorted(designs["baseline"].unique()):
            w = designs.loc[(designs.baseline == b) & (designs.region == region)
                            & (designs.target == target), "native_seq"].dropna()
            row[b] = w.iloc[0] if len(w) else "(not designed)"
        real = [v for k, v in row.items()
                if k not in ("target", "region", "canonical")
                and isinstance(v, str) and not v.startswith("(")]
        # Tri-state: a region no baseline designed is "not checked", not a
        # disagreement - otherwise an unused CDR looks like a failure.
        row["n_designed"] = len(real)
        row["agrees"] = (all(v == canon for v in real) if real else None)
        rows.append(row)
    return pd.DataFrame(rows)


def add_sequence_metrics(designs: pd.DataFrame, canonical: dict) -> pd.DataFrame:
    """Recovery decomposed into in-loop and framework-anchor parts."""
    out = []
    for _, r in designs.iterrows():
        canon = canonical.get((r["target"], r["region"]))
        split = recovery_split(
            r["native_seq"] if isinstance(r["native_seq"], str) else "",
            r["designed_seq"] if isinstance(r["designed_seq"], str) else "",
            canon or "")
        out.append(split)
    extra = pd.DataFrame(out, index=designs.index)
    extra = extra.rename(columns={"aar": "aar_recomputed"})
    return designs.join(extra)


def add_structure_metrics(designs: pd.DataFrame, verbose: bool = True) -> pd.DataFrame:
    """Per-structure quality: clashes, chain breaks, atom counts.

    These are the only structural numbers that mean the same thing for every
    baseline, because they need neither a native to compare against nor a
    structure predictor.
    """
    rows = []
    cache: dict = {}
    for _, r in designs.iterrows():
        rel = r.get("structure_path")
        if not isinstance(rel, str) or not rel:
            rows.append({})
            continue
        path = Path(r["_dir"]) / rel
        if not path.exists():
            rows.append({})
            continue
        if path not in cache:
            try:
                cache[path] = structure_report(path)
            except Exception as exc:
                if verbose:
                    print(f"  could not read {path.name}: {exc}")
                cache[path] = {}
        rows.append(cache[path])
    extra = pd.DataFrame(rows, index=designs.index)
    extra.columns = [f"struct_{c}" for c in extra.columns]
    if verbose and len(extra.columns):
        n = int(extra["struct_n_residues"].notna().sum()) if "struct_n_residues" in extra else 0
        print(f"read {n} structure(s) for geometry checks")
    return designs.join(extra)


def build(runs: Path | None = None, verbose: bool = True) -> dict:
    """Everything the comparison needs, in one call."""
    designs = load_designs(runs)
    canonical, source = canonical_cdrs(runs)
    if verbose:
        if canonical:
            print(f"canonical CDR windows from {source}:")
            for (t, reg), seq in sorted(canonical.items()):
                print(f"  {t} {reg:8s} {seq}")
        else:
            print("No canonical reference available; window reconciliation is skipped.")
    designs = add_sequence_metrics(designs, canonical)
    designs = add_structure_metrics(designs, verbose=verbose)
    agree = window_agreement(designs, canonical) if canonical else pd.DataFrame()

    # Our own recomputation of each repo's own number must agree with it.
    chk = designs.dropna(subset=["aar_reported", "aar_recomputed"])
    if len(chk):
        delta = (chk["aar_reported"] - chk["aar_recomputed"]).abs().max()
        if verbose:
            print(f"\nrecomputed vs reported AAR, max |difference| over "
                  f"{len(chk)} designs: {delta:.4f}")
        if delta > 0.005:
            raise AssertionError(
                f"recomputed recovery disagrees with the reported value by {delta:.4f} "
                f"- the harvest is reading the wrong columns")
    return {"designs": designs, "canonical": canonical, "canonical_source": source,
            "agreement": agree, "present": present(runs)}
