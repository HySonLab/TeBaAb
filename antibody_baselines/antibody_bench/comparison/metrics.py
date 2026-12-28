"""Aggregations over the harvested designs.

The rules that keep these honest:

* a metric a baseline cannot produce is NaN, never 0;
* recovery is only compared within one target;
* `vs_native`, `self_consistency` and `tautological` RMSDs are never pooled.
"""
from __future__ import annotations

import itertools

import numpy as np
import pandas as pd

#: Uniform choice over the 20 proteinogenic amino acids. Every recovery figure
#: should be read against this before it is read against another model.
RANDOM_RECOVERY = 1 / 20


def mean_pairwise_hamming(seqs) -> float:
    """Mean normalised Hamming distance over all pairs. Unequal lengths count as
    a full mismatch over the longer sequence, which is how a length change
    should read when loop length is itself a design variable."""
    seqs = [s for s in seqs if isinstance(s, str) and s]
    if len(seqs) < 2:
        return float("nan")
    ds = []
    for a, b in itertools.combinations(seqs, 2):
        n = max(len(a), len(b))
        ds.append((n - sum(x == y for x, y in zip(a, b))) / n)
    return float(np.mean(ds))


def head_to_head(designs: pd.DataFrame, target: str, region: str = "H_CDR3"):
    """Recovery for one region on one target — the only valid comparison.

    Returns ``(same_target, other_targets)``: the second holds baselines that
    reported this region on a different antibody, which must be shown but not
    ranked alongside.
    """
    sub = designs[(designs.region == region) & designs.aar_reported.notna()]
    same = (sub[sub.target == target].groupby(["baseline", "mode"])
            .agg(aar=("aar_reported", "mean"), n=("aar_reported", "size")))
    other = (sub[sub.target != target].groupby(["baseline", "target"])
             .agg(aar=("aar_reported", "mean"), n=("aar_reported", "size")))
    return same, other


def recovery_split_table(designs: pd.DataFrame) -> pd.DataFrame:
    """Per-mode recovery with the loop/anchor decomposition, where a window has
    slipped onto framework. For a clean window this is a no-op and
    `aar_in_loop` equals `aar_reported`."""
    sub = designs.dropna(subset=["aar_canonical"])
    if not len(sub):
        return pd.DataFrame()
    out = (sub.groupby(["baseline", "target", "region", "mode"])
           .agg(n=("aar_reported", "size"),
                aar_reported=("aar_reported", "mean"),
                aar_in_loop=("aar_canonical", "mean"),
                aar_anchor=("aar_framework", "mean"),
                loop_pos=("n_canonical", "first"),
                anchor_pos=("n_framework", "first"))
           .reset_index())
    out["anchor_share"] = (out["aar_anchor"].fillna(0) * out["anchor_pos"]) / (
        out["aar_reported"] * (out["loop_pos"] + out["anchor_pos"]))
    return out


def diversity(designs: pd.DataFrame) -> pd.DataFrame:
    """Mean pairwise Hamming within each stochastic batch.

    The only quantity every baseline can report on equal terms: it needs
    neither a native nor a structure predictor. A greedy decode has diversity 0
    by definition, so greedy draws are excluded rather than averaged in.
    """
    sub = designs[designs["mode"] != "greedy"]
    if not len(sub):
        return pd.DataFrame()
    out = (sub.groupby(["baseline", "target", "region"])
           .agg(n=("designed_seq", "size"),
                n_with_seq=("designed_seq", lambda s: s.notna().sum()),
                unique_seqs=("designed_seq", "nunique"),
                mean_pairwise_hamming=("designed_seq", mean_pairwise_hamming),
                mean_len=("length", "mean"))
           .reset_index())
    # No exported sequences reports n/a, never 0: a 0 here would read as total
    # sampler collapse, the opposite of what an absent column means.
    out.loc[out["n_with_seq"] == 0, ["unique_seqs", "mean_pairwise_hamming"]] = np.nan
    out["unique_frac"] = out["unique_seqs"] / out["n_with_seq"].replace(0, np.nan)
    return out


def structural_agreement(designs: pd.DataFrame) -> pd.DataFrame:
    """Loop RMSD, grouped by which of the three senses it carries.

    `tautological` rows are threaded models scored against the backbone they
    were threaded onto — zero by construction. They are reported so the absence
    is visible, and excluded from any ranking.
    """
    sub = designs.dropna(subset=["loop_rmsd"])
    if not len(sub):
        return pd.DataFrame()
    return (sub.groupby(["baseline", "rmsd_sense"])
            .agg(n=("loop_rmsd", "size"), mean_rmsd=("loop_rmsd", "mean"),
                 median_rmsd=("loop_rmsd", "median"), best_rmsd=("loop_rmsd", "min"),
                 worst_rmsd=("loop_rmsd", "max"))
            .reset_index())


def structure_quality(designs: pd.DataFrame) -> pd.DataFrame:
    """Geometry checks that mean the same thing for every baseline.

    Clashes and CA-CA breaks need no native and no folder, so unlike RMSD they
    can be compared across co-designed, threaded and predicted structures
    alike — with one caveat the table carries: a threaded model inherits a
    crystal backbone, so clean geometry there is the input's achievement, not
    the model's.
    """
    cols = [c for c in ("struct_clashes", "struct_ca_breaks", "struct_n_residues",
                        "struct_ca_dist_mean", "struct_frac_sidechain_missing")
            if c in designs]
    sub = designs.dropna(subset=["structure_path"])
    if not len(sub) or not cols:
        return pd.DataFrame()
    agg = {"n_structures": ("structure_path", "nunique")}
    for c in cols:
        agg[c.replace("struct_", "")] = (c, "mean")
    out = (sub.groupby(["baseline", "structure_kind"]).agg(**agg).reset_index())
    return out


def summary(designs: pd.DataFrame, order=None) -> pd.DataFrame:
    """One row per baseline: what it achieved, with absences left absent."""
    def agg(g):
        nat = g.dropna(subset=["aar_reported"])
        # only RMSDs that mean something go into the summary
        rmsd = g[g["rmsd_sense"].isin(["vs_native", "self_consistency"])
                 & g["loop_rmsd"].notna()]
        seqs = g["designed_seq"].notna()
        return pd.Series({
            "designs": len(g),
            "structures": g["structure_path"].notna().sum(),
            "structure_kind": (g["structure_kind"].dropna().iloc[0]
                               if g["structure_kind"].notna().any() else None),
            "targets": g["target"].nunique(),
            "regions": g["region"].nunique(),
            "aar_mean": nat["aar_reported"].mean() if len(nat) else np.nan,
            "aar_best": nat["aar_reported"].max() if len(nat) else np.nan,
            "aar_in_loop_mean": g["aar_canonical"].mean(),
            "loop_rmsd_mean": rmsd["loop_rmsd"].mean() if len(rmsd) else np.nan,
            "loop_rmsd_best": rmsd["loop_rmsd"].min() if len(rmsd) else np.nan,
            "rmsd_sense": (rmsd["rmsd_sense"].dropna().iloc[0]
                           if len(rmsd) and rmsd["rmsd_sense"].notna().any() else None),
            "unique_seq_frac": (g.loc[seqs, "designed_seq"].nunique() / seqs.sum()
                                if seqs.any() else np.nan),
            "clashes_mean": (g["struct_clashes"].mean()
                             if "struct_clashes" in g else np.nan),
        })
    out = designs.groupby("baseline").apply(agg, include_groups=False)
    if order:
        out = out.loc[[b for b in order if b in out.index]]
    return out


def availability(designs: pd.DataFrame) -> pd.DataFrame:
    """Which metrics each baseline can produce — derived from what it actually
    did, not asserted. Read this before any other table."""
    baselines = sorted(designs["baseline"].unique())

    def has(b, col, extra=None):
        g = designs[designs.baseline == b]
        if col not in g:
            return ""
        ok = g[col].notna().any()
        if ok and extra is not None:
            ok = extra(g)
        return "r" if ok else ""

    checks = [
        ("sequence recovery vs native", lambda b: has(b, "aar_reported")),
        ("designed loop exported", lambda b: has(b, "designed_seq")),
        ("full chain exported", lambda b: has(b, "full_heavy")),
        ("structure written", lambda b: has(b, "structure_path")),
        ("coordinates generated by the model",
         lambda b: "r" if (designs[designs.baseline == b]["structure_kind"]
                           == "codesign").any() else ""),
        ("structure threaded onto a fixed backbone",
         lambda b: "d" if (designs[designs.baseline == b]["structure_kind"]
                           == "threaded").any() else ""),
        ("recovery over canonical loop",
         lambda b: "d" if designs[designs.baseline == b]["aar_canonical"].notna().any()
         else ""),
        ("sampling diversity",
         lambda b: "d" if designs[(designs.baseline == b)
                                  & (designs["mode"] != "greedy")]
         ["designed_seq"].notna().sum() > 1 else ""),
        ("clash / geometry check",
         lambda b: "d" if ("struct_clashes" in designs
                           and designs[designs.baseline == b]
                           ["struct_clashes"].notna().any()) else ""),
        ("loop RMSD vs native",
         lambda b: "r" if (designs[designs.baseline == b]["rmsd_sense"]
                           == "vs_native").any() else ""),
        ("loop RMSD self-consistency",
         lambda b: "r" if (designs[designs.baseline == b]["rmsd_sense"]
                           == "self_consistency").any() else ""),
        ("per-design confidence", lambda b: has(b, "confidence")),
    ]
    rows = [{"metric": label, **{b: fn(b) for b in baselines}} for label, fn in checks]
    return pd.DataFrame(rows).set_index("metric")


def position_profiles(designs: pd.DataFrame, canonical: dict) -> dict:
    """Per-position recovery for every fixed-length window with sequences.

    A near-100% position on a fixed backbone is usually a residue with no
    alternative — a cysteine with a disulfide partner — not evidence the model
    learnt anything.
    """
    from ..core.numbering import split_positions
    out = {}
    sub = designs[designs.native_seq.notna() & designs.designed_seq.notna()
                  & (designs["mode"] != "greedy")]
    for (b, target, reg), g in sub.groupby(["baseline", "target", "region"]):
        if g["length"].nunique() != 1:
            continue
        native = g["native_seq"].iloc[0]
        canon = canonical.get((target, reg))
        in_loop, _, _ = (split_positions(native, canon) if canon
                         else (list(range(len(native))), [], ""))
        in_loop = set(in_loop)
        seqs = [s for s in g["designed_seq"] if isinstance(s, str) and len(s) == len(native)]
        rows = []
        for i, a in enumerate(native):
            most = pd.Series([s[i] for s in seqs]).value_counts() if seqs else pd.Series(dtype=int)
            rows.append({
                "pos": i + 1, "native": a,
                "part": "loop" if i in in_loop else "framework anchor",
                "recovered": (sum(s[i] == a for s in seqs) / len(seqs)) if seqs else np.nan,
                "modal_residue": most.index[0] if len(most) else None,
                "modal_frac": most.iloc[0] / len(seqs) if len(most) else np.nan,
            })
        out[(b, reg)] = pd.DataFrame(rows)
    return out
