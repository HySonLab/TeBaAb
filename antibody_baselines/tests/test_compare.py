"""End-to-end test of the harvest -> metrics -> figures -> report path.

Builds four runs/<Baseline>/ folders in the shapes the real runners emit — with
real PDBs, including one threaded model and one co-designed one — then runs
`antibody_bench.compare()` over them. No GPU, no network.
"""
import json, shutil, sys, tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

ROOT = Path(tempfile.mkdtemp()) / "runs"
import os
os.environ["AB_RUNS"] = str(ROOT)
os.environ["AB_SCRATCH"] = str(ROOT.parent / "scratch")

import antibody_bench as ab
from antibody_bench.core import structure as S
from antibody_bench.core.schema import Design, write_designs, write_fasta, write_meta

FAILS = []


def check(name, cond, detail=""):
    print(f"  {'PASS' if cond else 'FAIL'}  {name}" + (f"  — {detail}" if detail else ""))
    if not cond:
        FAILS.append(name)


# --------------------------------------------------------------- fixtures
CANON = {"H_CDR1": "GFTFSSY", "H_CDR2": "KQDASE", "H_CDR3": "DLGILWFGDYP",
         "L_CDR1": "RASQGISNSLA", "L_CDR2": "AASTLES", "L_CDR3": "QQFYSTPRT"}
FRAMEWORK = "QVQLVESGGGLVQPGGSLRLSCAAS"


def write_chain(path, seq, chain="H", start=1, jitter=0.0, spacing=3.8):
    rng = np.random.default_rng(abs(hash(str(path))) % 2**31)
    lines, serial = [], 1
    for i, aa in enumerate(seq):
        res = S.AA1TO3.get(aa, "ALA")
        base = np.array([i * spacing, 0.0, 0.0]) + rng.normal(0, jitter, 3)
        atoms = [("N", (-1.2, 0.3, 0.0)), ("CA", (0.0, 0.0, 0.0)),
                 ("C", (1.2, 0.4, 0.0)), ("O", (1.3, 1.6, 0.0))]
        if aa not in ("G",):
            atoms += [("CB", (0.1, -1.1, 1.0)), ("CG", (0.2, -2.3, 1.8))]
        for atom, off in atoms:
            x, y, z = base + np.array(off)
            lines.append(f"ATOM  {serial:5d} {' ' + atom:<4s}{'':1s}{res:>3s} "
                         f"{chain}{start + i:4d}{'':1s}   "
                         f"{x:8.3f}{y:8.3f}{z:8.3f}  1.00  0.00          "
                         f"{atom[0]:>2s}")
            serial += 1
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text("\n".join(lines) + "\nTER\nEND\n")
    return Path(path)


def mutate(seq, n, rng):
    s = list(seq)
    for i in rng.choice(len(s), size=min(n, len(s)), replace=False):
        s[i] = "ACDEFGHIKLMNPQRSTVWY"[rng.integers(20)]
    return "".join(s)


rng = np.random.default_rng(0)

# ---- AntibodyDesignBFN: sequences only, structures THREADED ----------------
d = ROOT / "AntibodyDesignBFN"
(d / "structures").mkdir(parents=True, exist_ok=True)
heavy_seq = FRAMEWORK + CANON["H_CDR3"] + "WGQGTLVTVS"
backbone_pdb = write_chain(d / "7DK2_chothia.pdb", heavy_seq)
backbone = S.read_pdb(backbone_pdb)
bfn = []
for region in ("H_CDR1", "H_CDR3"):
    native = CANON[region]
    for mode, n in (("greedy", 1), ("stochastic", 4)):
        for i in range(n):
            des = native if (mode == "greedy" and region == "H_CDR1") \
                else mutate(native, 6 if mode == "stochastic" else 3, rng)
            rel = None
            if region == "H_CDR3":          # the one actually in our toy chain
                sel = backbone.find_subsequence("H", native)
                out = d / "structures" / f"AntibodyDesignBFN_{region}_{mode}-{i}.pdb"
                S.write_pdb(S.thread_sequence(backbone, sel, des), out)
                rel = f"structures/{out.name}"
            bfn.append(Design(
                baseline="AntibodyDesignBFN", target="7DK2", region=region,
                sample_id=f"{mode}-{i}", mode=mode,
                designed_seq=des, native_seq=native,
                aar_reported=round(sum(a == b for a, b in zip(des, native))
                                   / len(native), 4),
                structure_path=rel, structure_kind="threaded",
                confidence=round(1.3 + i * 40, 3), confidence_kind="perplexity"))
write_designs(bfn, d / "designs.csv")
write_fasta(bfn, d / "sequences.fasta")
write_meta(d / "meta.json", baseline="AntibodyDesignBFN", n_designs=len(bfn))
(d / "canonical_cdrs.json").write_text(json.dumps(
    {"source": "AntibodyDesignBFN", "target": "7DK2",
     "scheme": "chothia (abnumber/anarcii)", "cdrs": CANON}, indent=2))

# ---- ABOPD: co-design, real coordinates ------------------------------------
d = ROOT / "ABOPD"
(d / "structures").mkdir(parents=True, exist_ok=True)
abopd = []
for i in range(6):
    des = mutate(CANON["H_CDR3"], 9, rng)
    out = write_chain(d / "structures" / f"ABOPD_H_CDR3_{i}.pdb",
                      FRAMEWORK + des + "WGQGTLVTVS", jitter=0.25)
    abopd.append(Design(
        baseline="ABOPD", target="7DK2", region="H_CDR3", sample_id=str(i),
        mode="stochastic", designed_seq=des, native_seq=CANON["H_CDR3"],
        aar_reported=round(sum(a == b for a, b in zip(des, CANON["H_CDR3"])) / 11, 4),
        structure_path=f"structures/{out.name}", structure_kind="codesign",
        loop_rmsd=round(2.2 + 0.2 * i, 3), rmsd_sense="vs_native",
        bb_rmsd=round(2.1 + 0.2 * i, 3),
        extra={"ca_rmsd_direct": round(4.0 + 0.3 * i, 3), "n_params_M": 4.0}))
write_designs(abopd, d / "designs.csv")
write_fasta(abopd, d / "sequences.fasta")
write_meta(d / "meta.json", baseline="ABOPD", n_designs=len(abopd))
(d / "cdr_windows.json").write_text(json.dumps(CANON, indent=2))

# ---- AAMFM: other targets, no loop sequences exported ----------------------
d = ROOT / "AAMFM"
(d / "structures").mkdir(parents=True, exist_ok=True)
aamfm = []
for t, (target, aar, rmsd) in enumerate([("3nid_H_L_AD", 0.5833, 1.97),
                                         ("4ffv_H_L_A", 0.5000, 0.75)]):
    for s in range(2):
        out = write_chain(d / "structures" / f"AAMFM_{target}_{s}.pdb",
                          FRAMEWORK + "ACDEFGHIKLM", jitter=0.15)
        aamfm.append(Design(
            baseline="AAMFM", target=target, region="H_CDR3", sample_id=str(s),
            mode="stochastic", full_heavy=FRAMEWORK + "ACDEFGHIKLM",
            aar_reported=aar - 0.05 * s,
            structure_path=f"structures/{out.name}", structure_kind="codesign",
            loop_rmsd=rmsd + 0.02 * s, rmsd_sense="vs_native",
            confidence=0.9, confidence_kind="CN_score",
            extra={"clashes": 0, "tm_score_fv": 0.94}))
write_designs(aamfm, d / "designs.csv")
write_meta(d / "meta.json", baseline="AAMFM", n_designs=len(aamfm))

# ---- RFantibody: de novo, self-consistency only ----------------------------
d = ROOT / "RFantibody"
(d / "structures").mkdir(parents=True, exist_ok=True)
rf = []
for i, (pae, rmsd, h3) in enumerate([(20.18, 1.54, "SLQPA"), (5.31, 0.96, "GVTMVGYLY"),
                                     (18.57, 4.59, "DLVPA"), (16.52, 1.59, "GVTIVGYLY")]):
    out = write_chain(d / "structures" / f"RFantibody_bb{i}.pdb",
                      FRAMEWORK + h3 + "WGQGTLVTVS", jitter=0.2)
    rf.append(Design(
        baseline="RFantibody", target="flu_HA", region="H1+H2+H3",
        sample_id=f"bb{i}/seq0", mode="pipeline",
        designed_seq=h3, native_seq=None,
        structure_path=f"structures/{out.name}", structure_kind="codesign",
        loop_rmsd=rmsd, rmsd_sense="self_consistency",
        confidence=0.91, confidence_kind="pred_lDDT",
        extra={"h3": h3, "interaction_pae": pae,
               "target_aligned_cdr_rmsd": 30.6 if pae > 10 else 1.21,
               "framework_aligned_cdr_rmsd": 0.97,
               "passed_filters": pae < 10}))
write_designs(rf, d / "designs.csv")
write_meta(d / "meta.json", baseline="RFantibody", n_designs=len(rf))


# --------------------------------------------------------------- the run
print("\n== status ==")
st = ab.status()
check("all four detected", all(s["done"] for s in st.values()), str(list(st)))
check("structures counted",
      st["ABOPD"]["structures"] == 6 and st["AntibodyDesignBFN"]["structures"] == 5,
      f"ABOPD {st['ABOPD']['structures']}, BFN {st['AntibodyDesignBFN']['structures']}")

print("\n== compare ==")
res = ab.compare(show=False)
designs = res["designs"]
check("all designs harvested", len(designs) == len(bfn) + len(abopd) + len(aamfm) + len(rf),
      f"{len(designs)}")
check("canonical windows found", len(res["canonical"]) == 6)
ag = res["agreement"]
checked = ag[ag["agrees"].notna()]
check("designed windows all agree", bool(checked["agrees"].all()),
      f"{len(checked)} of {len(ag)} windows designed by at least one baseline")
check("undesigned windows are not counted as disagreements",
      bool(ag["agrees"].isna().any()) and not (ag["agrees"] == False).any())

print("\n== the refusals hold ==")
thr = designs[designs.structure_kind == "threaded"]
check("threaded designs present", len(thr) > 0)
check("no threaded design carries a vs_native RMSD",
      not (thr["rmsd_sense"] == "vs_native").any(),
      "a threaded loop scored against its own backbone would read 0.00 A")

struct = res["tables"]["structural_agreement"]
senses = set(struct["rmsd_sense"])
check("senses kept separate", senses == {"vs_native", "self_consistency"}, str(senses))
check("no row pools two baselines of different senses",
      struct.groupby("rmsd_sense")["baseline"].nunique().max() <= 2)

summ = res["tables"]["summary_by_baseline"]
check("RFantibody has no recovery", np.isnan(summ.loc["RFantibody", "aar_mean"]),
      "de novo: nothing to recover, and NaN never sorts as best")
check("AntibodyDesignBFN has no scoreable loop RMSD",
      np.isnan(summ.loc["AntibodyDesignBFN", "loop_rmsd_mean"]))
check("every baseline has structures",
      (summ["structures"] > 0).all(), str(summ["structures"].to_dict()))

print("\n== structure metrics ==")
check("clashes computed", designs["struct_clashes"].notna().sum() == 19,
      f"{int(designs['struct_clashes'].notna().sum())} structures read")
q = res["tables"]["structure_quality"]
check("quality table splits by structure_kind",
      set(q["structure_kind"]) == {"threaded", "codesign"}, str(set(q["structure_kind"])))
thr_frac = float(q.loc[q.structure_kind == "threaded",
                       "frac_sidechain_missing"].iloc[0])
cod_frac = float(q.loc[q.structure_kind == "codesign",
                       "frac_sidechain_missing"].mean())
check("threaded models are backbone-only where they were redesigned",
      0 < thr_frac < 1, f"{thr_frac:.2f} of residues have no side chain")
check("co-designed models keep side chains throughout", cod_frac == 0.0,
      f"{cod_frac:.2f}")

print("\n== head-to-head stays within one target ==")
from antibody_bench.comparison import metrics as M
same, other = M.head_to_head(designs, "7DK2")
check("only 7DK2 baselines in the head-to-head",
      set(b for b, _ in same.index) == {"AntibodyDesignBFN", "ABOPD"},
      str(sorted(set(b for b, _ in same.index))))
check("AAMFM listed separately", "AAMFM" in set(b for b, _ in other.index))

print("\n== diversity ==")
div = res["tables"]["diversity_by_batch"]
check("AAMFM reports n/a rather than 0 unique",
      bool(div.loc[div.baseline == "AAMFM", "unique_seqs"].isna().all()),
      "no loop sequences exported")
check("ABOPD diversity measured",
      float(div.loc[div.baseline == "ABOPD", "mean_pairwise_hamming"].iloc[0]) > 0)

print("\n== outputs ==")
out = res["out_dir"]
figs = sorted((out / "figures").glob("*.png"))
check("figures drawn", len(figs) >= 5, f"{len(figs)}: {[f.stem for f in figs]}")
check("report written", (out / "comparison_report.md").exists())
rep = (out / "comparison_report.md").read_text()
check("report names the threaded caveat", "tautological" in rep or "not a prediction" in rep)
check("report quotes the random floor", "random choice" in rep.lower()
      or "5.0%" in rep)
check("report lists the absent-metric rule", "never 0" in rep)

print("\n== the API the user asked for ==")
check("one call per baseline exists", callable(ab.run))
check("baselines discoverable", ab.baselines() == ["AntibodyDesignBFN", "ABOPD",
                                                   "AAMFM", "RFantibody"])
check("aliases resolve", ab.get("bfn").name == "AntibodyDesignBFN")
check("runner knows where its folder is",
      ab.get("abopd").dir == ROOT / "ABOPD", str(ab.get("abopd").dir))
check("finished baseline skips itself", ab.get("abopd").is_done())

print("\n" + "=" * 60)
print(f"{len(FAILS)} failure(s)" + (": " + ", ".join(FAILS) if FAILS else ""))
print(f"artifacts under {ROOT}")
sys.exit(1 if FAILS else 0)
