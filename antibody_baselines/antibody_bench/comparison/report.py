"""The compiled comparison, written from the frames rather than typed in."""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from . import metrics as M


def _pct(x):
    return "n/a" if x is None or pd.isna(x) else f"{x * 100:.1f}%"


def _ang(x):
    return "n/a" if x is None or pd.isna(x) else f"{x:.2f} A"


def build(bundle, config, out_dir, region="H_CDR3") -> str:
    designs = bundle["designs"]
    canonical = bundle["canonical"]
    agree = bundle["agreement"]
    target = config.target.pdb_id
    L: list[str] = []
    A = L.append

    order = [b for b in ("AntibodyDesignBFN", "ABOPD", "AAMFM", "RFantibody")
             if b in set(designs.baseline)]
    absent = [b for b in ("AntibodyDesignBFN", "ABOPD", "AAMFM", "RFantibody")
              if b not in order]

    A("# Antibody design baselines: sequences, structures, comparison\n")
    A(f"Every number below comes from a run performed by this package. "
      f"{len(designs)} designs across {len(order)} baselines ({', '.join(order)}); "
      f"{int(designs['structure_path'].notna().sum())} structures written.\n")
    if absent:
        A(f"**Absent from this run:** {', '.join(absent)}. Those rows are missing, "
          f"not zero.\n")

    A(f"Run scale: ABOPD {config.abopd_samples} samples, RFantibody "
      f"{config.rf_num_designs} backbones x {config.rf_num_seqs} sequences, AAMFM "
      f"{config.aamfm_num_targets}x{config.aamfm_per_target} designs, "
      f"AntibodyDesignBFN 1 greedy + {config.bfn_stochastic} stochastic per CDR. "
      "The published protocols are far larger; treat this as a working pipeline "
      "rather than a result.\n")

    # ---------------------------------------------------------------- 1
    A("## 1. Sequence: the head-to-head\n")
    same, other = M.head_to_head(designs, target, region)
    if len(same) and len(agree):
        checked = agree[agree["agrees"].notna()]
        n_agree = int(checked["agrees"].sum())
        A(f"{n_agree} of {len(checked)} designed CDR windows are identical across the "
          f"baselines "
          f"that ran on {target}, so this is a true head-to-head and not two "
          "different experiments.\n")
        A("| baseline | mode | n | recovery | loop RMSD | RMSD means |")
        A("|---|---|---|---|---|---|")
        for (b, m), r in same.iterrows():
            g = designs[designs.baseline == b]
            scoreable = g[g["rmsd_sense"].isin(["vs_native", "self_consistency"])]
            sense = (scoreable["rmsd_sense"].dropna().iloc[0]
                     if len(scoreable) and scoreable["rmsd_sense"].notna().any()
                     else None)
            kind = g["structure_kind"].dropna().iloc[0] if g["structure_kind"].notna().any() else "none"
            rm = _ang(scoreable["loop_rmsd"].mean()) if len(scoreable) else "not scoreable"
            A(f"| {b} | {m} | {int(r['n'])} | {_pct(r['aar'])} | {rm} | "
              f"{sense or f'{kind} structure, nothing to score against'} |")
        A("")
        if len(other):
            A("Reported on a different target, so not comparable with the above:\n")
            for (b, t), r in other.iterrows():
                A(f"* {b} on `{t}`: {_pct(r['aar'])} over {int(r['n'])} designs")
            A("")
        near = [f"{b} {m} ({_pct(r['aar'])})" for (b, m), r in same.iterrows()
                if r["aar"] < M.RANDOM_RECOVERY * 2.5]
        A(f"Random choice over 20 amino acids recovers {_pct(M.RANDOM_RECOVERY)}. "
          + (f"{', '.join(near)} sit within striking distance of it, on a handful of "
             "samples, so the honest reading is that **none of these runs "
             "demonstrates CDR-H3 recovery** - not that one model beat another.\n"
             if near else "Every figure above clears that floor comfortably.\n"))
    else:
        A(f"Not enough baselines reported {region} recovery on {target}.\n")

    # ---------------------------------------------------------------- 2
    A("## 2. Structure: three different claims\n")
    A("Every baseline here now writes PDBs, but they do not mean the same thing, "
      "and the comparison refuses to pool them.\n")
    A("| baseline | structures | kind | what the coordinates are |")
    A("|---|---|---|---|")
    KIND = {
        "codesign": "the model generated them",
        "threaded": "the designed sequence placed on the fixed input backbone - "
                    "**not a prediction**",
        "predicted": "folded afterwards by an external predictor",
        "none": "no coordinates",
    }
    for b in order:
        g = designs[designs.baseline == b]
        kind = g["structure_kind"].dropna().iloc[0] if g["structure_kind"].notna().any() else "none"
        A(f"| {b} | {int(g['structure_path'].notna().sum())} | `{kind}` | "
          f"{KIND.get(kind, '?')} |")
    A("")
    threaded = designs[designs.structure_kind == "threaded"]["baseline"].unique()
    if len(threaded):
        A(f"**{', '.join(threaded)} is fixed-backbone**, so its structures are its "
          "designed sequences threaded onto the backbone they were conditioned on. "
          "A loop RMSD against that same backbone is 0 A by construction, which would "
          "make the baseline look perfect; the schema records the sense as "
          "`tautological` and leaves the metric out of every ranking. Side chains at "
          "redesigned positions are dropped rather than invented, so those models are "
          "backbone-only there.\n")

    struct = M.structural_agreement(designs)
    if len(struct):
        A("Loop RMSD, grouped by what it is measured against:\n")
        A("| baseline | sense | n | mean | best | worst |")
        A("|---|---|---|---|---|---|")
        for _, r in struct.iterrows():
            A(f"| {r['baseline']} | `{r['rmsd_sense']}` | {int(r['n'])} | "
              f"{_ang(r['mean_rmsd'])} | {_ang(r['best_rmsd'])} | "
              f"{_ang(r['worst_rmsd'])} |")
        A("")
        A("A *vs_native* figure says the model reproduced a known loop. A "
          "*self_consistency* figure says a sequence folds back to its own design and "
          "is silent on whether it binds. Averaging them produces a number with no "
          "referent.\n")

    # ---------------------------------------------------------------- 3
    A("## 3. Structure quality, which does compare across all of them\n")
    q = M.structure_quality(designs)
    if len(q):
        A("Clashes and chain breaks need neither a native nor a folder, so unlike "
          "RMSD they are comparable across co-designed and threaded structures alike.\n")
        cols = [c for c in ("clashes", "ca_breaks", "n_residues", "ca_dist_mean",
                            "frac_sidechain_missing") if c in q]
        A("| baseline | kind | structures | " + " | ".join(cols) + " |")
        A("|" + "---|" * (3 + len(cols)))
        for _, r in q.iterrows():
            vals = " | ".join(f"{r[c]:.2f}" if pd.notna(r[c]) else "n/a" for c in cols)
            A(f"| {r['baseline']} | `{r['structure_kind']}` | "
              f"{int(r['n_structures'])} | {vals} |")
        A("")
        A("Two caveats the table carries. A threaded model inherits a crystal "
          "backbone, so clean geometry there is the input's achievement, not the "
          "model's. And `frac_sidechain_missing` is the share of non-glycine residues with no side "
          "chain: for a threaded model that is the redesigned fraction, since side "
          "chains are dropped rather than invented there.\n")
    else:
        A("No structures were readable, so no geometry check.\n")

    # ---------------------------------------------------------------- 4
    A("## 4. Where the recovered residues sit\n")
    profiles = M.position_profiles(designs, canonical)
    focus = {k: v for k, v in profiles.items() if k[1] == region} or profiles
    if focus:
        for (b, reg), prof in focus.items():
            win = designs.loc[(designs.baseline == b) & (designs.region == reg),
                              "native_seq"].dropna().iloc[0]
            A(f"**{b}, {reg.replace('_', '-')}** (`{win}`):\n")
            A("| position | part of | native | recovered | modal residue |")
            A("|---|---|---|---|---|")
            for _, r in prof.iterrows():
                A(f"| {int(r['pos'])} | {r['part']} | `{r['native']}` | "
                  f"{_pct(r['recovered'])} | `{r['modal_residue']}` "
                  f"({_pct(r['modal_frac'])}) |")
            A("")
            anchors = prof[prof["part"] == "framework anchor"]
            if len(anchors):
                A(f"{len(anchors)} of these positions are framework anchor rather than "
                  f"loop, recovered {_pct(anchors['recovered'].mean())} of the time "
                  f"against {_pct(prof[prof['part'] == 'loop']['recovered'].mean())} "
                  "for the loop. A window including them inflates recovery, deflates "
                  "loop RMSD and deflates diversity at once - and only the first is a "
                  "number anyone re-checks.\n")
            else:
                A(f"The window is all loop, so no correction is needed. "
                  f"{int((prof['recovered'] == 0).sum())} of {len(prof)} positions were "
                  "never recovered; the modal residues show the sampler's own prior, "
                  "which is not the native loop.\n")
    else:
        A("No baseline exported fixed-length loop sequences.\n")

    # ---------------------------------------------------------------- 5
    A("## 5. Diversity, the one figure that transfers across all of them\n")
    div = M.diversity(designs)
    if len(div):
        A("| baseline | batch | n | unique | mean pairwise Hamming |")
        A("|---|---|---|---|---|")
        for _, r in div.iterrows():
            hm = ("n/a" if pd.isna(r["mean_pairwise_hamming"])
                  else f"{r['mean_pairwise_hamming']:.2f}")
            uq = ("n/a (no loops exported)" if pd.isna(r["unique_seqs"])
                  else f"{int(r['unique_seqs'])}")
            A(f"| {r['baseline']} | {r['target']} "
              f"{str(r['region']).replace('_', '-')} | {int(r['n'])} | {uq} | {hm} |")
        A("")

    # ---------------------------------------------------------------- 6
    A("## 6. Multi-CDR means are mostly a framework-copying score\n")
    gr = designs[(designs["mode"] == "greedy") & designs.aar_reported.notna()]
    multi = [b for b in order if gr[gr.baseline == b]["region"].nunique() > 1]
    if multi:
        for b in multi:
            g = gr[gr.baseline == b].sort_values("region")
            worst = g.loc[g["aar_reported"].idxmin()]
            A(f"{b}: **{_pct(g['aar_reported'].mean())}** over "
              f"{g['region'].nunique()} CDRs, but "
              f"**{_pct(g[g.region != worst['region']]['aar_reported'].mean())}** "
              f"excluding {worst['region'].replace('_', '-')}, where it scored "
              f"**{_pct(worst['aar_reported'])}**.\n")
        A("Framework-proximal loops are largely determined by the scaffold, so a high "
          "number there is weak evidence about a model. Compare on H-CDR3 or per loop.\n")
    else:
        A("No baseline in this run designed more than one CDR.\n")

    # ---------------------------------------------------------------- 7
    A("## 7. Reporting checklist\n")
    A("For any baseline added to this comparison, report per design:\n")
    A("1. **Validate the input numbering first** - six Chothia anchor lookups "
      "(`core.numbering.check_chothia_numbering`) are the cheapest check here and the "
      "only one that catches a silently shifted CDR window.")
    A("2. The loop sequence **with its window stated in residue numbers**.")
    A("3. Recovery over canonical loop positions only, beside the "
      f"{_pct(M.RANDOM_RECOVERY)} random-choice floor.")
    A("4. Loop RMSD **with its superposition frame named**, and the structure's "
      "`structure_kind` so a threaded model is never read as a prediction.")
    A("5. Samples drawn, and mean pairwise Hamming within the batch.")
    A("6. Absent metrics as NaN, never 0 - a NaN-as-0 sorts as best and inverts the "
      "ranking.\n")

    text = "\n".join(L)
    out = Path(out_dir) / "comparison_report.md"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(text)
    return text
