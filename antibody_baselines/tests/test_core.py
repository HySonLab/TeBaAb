"""Exercises the pure-Python core: PDB round-trip, threading, geometry,
numbering checks and the schema's refusals. No GPU, no network."""
import sys, math, tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

from antibody_bench.core import numbering as N
from antibody_bench.core import structure as S
from antibody_bench.core.schema import Design, write_designs, write_fasta

FAILS = []


def check(name, cond, detail=""):
    print(f"  {'PASS' if cond else 'FAIL'}  {name}" + (f"  — {detail}" if detail else ""))
    if not cond:
        FAILS.append(name)


def make_pdb(path, chain="H", seq="ACDEFGHIKL", start=20, spacing=3.8):
    """A straight poly-peptide with correct CA-CA spacing and full backbone."""
    lines, serial = [], 1
    for i, aa in enumerate(seq):
        res = S.AA1TO3[aa]
        num = start + i
        base = np.array([i * spacing, 0.0, 0.0])
        for atom, off in (("N", (-1.2, 0.3, 0.0)), ("CA", (0.0, 0.0, 0.0)),
                          ("C", (1.2, 0.4, 0.0)), ("O", (1.3, 1.6, 0.0)),
                          ("CB", (0.1, -1.1, 1.0)), ("CG", (0.2, -2.3, 1.8))):
            if aa == "G" and atom in ("CB", "CG"):
                continue          # glycine has no side chain
            if aa == "A" and atom == "CG":
                continue          # alanine's side chain is exactly CB
            x, y, z = base + np.array(off)
            # columns: 1-6 record, 7-11 serial, 13-16 atom, 17 altLoc,
            # 18-20 resName, 22 chainID, 23-26 resSeq, 27 iCode, 31-54 xyz
            lines.append(f"ATOM  {serial:5d} {' ' + atom:<4s}{'':1s}{res:>3s} "
                         f"{chain}{num:4d}{'':1s}   "
                         f"{x:8.3f}{y:8.3f}{z:8.3f}  1.00  0.00          "
                         f"{atom[0]:>2s}")
            serial += 1
    Path(path).write_text("\n".join(lines) + "\nTER\nEND\n")
    return Path(path)


print("\n== structure: parse and round-trip ==")
tmp = Path(tempfile.mkdtemp())
seq = "ACDEFGHIKL"
pdb = make_pdb(tmp / "a.pdb", seq=seq)
st = S.read_pdb(pdb)
check("residue count", len(st.residues) == len(seq), f"{len(st.residues)}")
check("sequence read back", st.sequence("H") == seq, st.sequence("H"))
check("chain list", st.chains() == ["H"], str(st.chains()))
check("glycine has no CB", "CB" not in st.residues[5].atoms,
      f"G at index 5 -> {sorted(st.residues[5].atoms)}")
check("other residues carry a side chain", "CG" in st.residues[2].atoms,
      f"D at index 2 -> {sorted(st.residues[2].atoms)}")

out = S.write_pdb(st, tmp / "b.pdb")
st2 = S.read_pdb(out)
check("round-trip sequence", st2.sequence("H") == seq)
check("round-trip atom count",
      sum(len(r.atoms) for r in st2.residues) == sum(len(r.atoms) for r in st.residues))
d = np.abs(st.ca_coords() - st2.ca_coords()).max()
check("round-trip coordinates within 1 mdeg", d < 1e-3, f"max delta {d:.2e}")

print("\n== structure: subsequence selection ==")
sel = st.find_subsequence("H", "DEFG")
check("selection length", len(sel) == 4)
check("selection is the right residues",
      "".join(r.one for r in sel) == "DEFG")
try:
    st.find_subsequence("H", "ZZZ")
    check("absent motif raises", False)
except LookupError:
    check("absent motif raises", True)
rep = S.read_pdb(make_pdb(tmp / "rep.pdb", seq="AAGGAAGG"))
try:
    rep.find_subsequence("H", "AAGG")
    check("ambiguous motif raises", False)
except LookupError as e:
    check("ambiguous motif raises", True, str(e)[:48])

print("\n== structure: threading ==")
threaded = S.thread_sequence(st, sel, "WWWW")
check("threaded sequence changed", threaded.sequence("H") == "ACWWWWHIKL",
      threaded.sequence("H"))
check("threaded backbone untouched",
      np.abs(threaded.ca_coords() - st.ca_coords()).max() < 1e-9)
mutated = [r for r in threaded.residues if r.resname == "TRP"]
check("side chains dropped at mutated positions",
      all(set(r.atoms) <= set(S.BACKBONE) | {"CB"} for r in mutated),
      f"atoms {sorted(mutated[0].atoms)}")
check("non-mutated residues keep their atoms",
      set(threaded.residues[0].atoms) == set(st.residues[0].atoms))
gly = S.thread_sequence(st, sel, "GGGG")
check("threading to glycine drops CB",
      all("CB" not in r.atoms for r in gly.residues if r.resname == "GLY"))
try:
    S.thread_sequence(st, sel, "WW")
    check("length mismatch raises", False)
except ValueError:
    check("length mismatch raises", True)

print("\n== structure: geometry ==")
breaks, dists = S.ca_break_count(st.residues)
check("no breaks in a clean chain", breaks == 0, f"{breaks} breaks")
check("CA-CA spacing recovered", abs(np.mean(dists) - 3.8) < 1e-6,
      f"{np.mean(dists):.4f} A")
broken = S.read_pdb(make_pdb(tmp / "broken.pdb", seq="ACDEF", spacing=8.0))
bb, _ = S.ca_break_count(broken.residues)
check("stretched chain flagged", bb == 4, f"{bb} breaks")

a = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]], float)
check("kabsch of identical sets is 0", S.kabsch_rmsd(a, a) < 1e-9)
rot = np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1]], float)
check("kabsch is rotation invariant", S.kabsch_rmsd(a, a @ rot.T) < 1e-9)
check("direct RMSD is not rotation invariant", S.direct_rmsd(a, a @ rot.T) > 0.5)
shifted = a + np.array([0.0, 0.0, 2.0])
check("direct RMSD sees a translation",
      abs(S.direct_rmsd(a, shifted) - 2.0) < 1e-9)
check("kabsch ignores a translation", S.kabsch_rmsd(a, shifted) < 1e-9)

print("\n== structure: clashes ==")
clean = S.count_clashes(st)
check("clean chain has no clashes", clean == 0, f"{clean}")
# two residues placed on top of each other, far apart in sequence
crash = S.read_pdb(make_pdb(tmp / "c.pdb", seq="ACDEFGHIKL"))
for atom in crash.residues[9].atoms:
    crash.residues[9].atoms[atom] = crash.residues[0].atoms.get(atom,
                                                                (0.0, 0.0, 0.0))
n = S.count_clashes(crash)
check("overlapping residues detected", n > 0, f"{n} clashing pairs")

rpt = S.structure_report(pdb)
check("report has the expected keys",
      {"n_residues", "clashes", "ca_breaks", "frac_sidechain_missing"} <= set(rpt))
check("intact structure is missing no side chains",
      rpt["frac_sidechain_missing"] == 0.0, f"{rpt['frac_sidechain_missing']:.2f}")
fully = S.structure_report(S.write_pdb(
    S.thread_sequence(st, st.residues, "W" * len(seq)), tmp / "t.pdb"))
check("a fully threaded model is missing every side chain",
      fully["frac_sidechain_missing"] == 1.0, f"{fully['frac_sidechain_missing']:.2f}")
half = S.structure_report(S.write_pdb(
    S.thread_sequence(st, sel, "WWWW"), tmp / "t2.pdb"))
check("a partly threaded model reports the redesigned fraction",
      0 < half["frac_sidechain_missing"] < 1,
      f"{half['frac_sidechain_missing']:.2f} of non-glycine residues")
check("glycine is excluded from the denominator",
      S.structure_report(make_pdb(tmp / "g.pdb", seq="GGGG"))
      ["frac_sidechain_missing"] != 1.0, "all-Gly chain is not 'stripped'")

print("\n== numbering: Chothia anchors ==")


def anchored_pdb(path, drift=0):
    """Chain H with C22, W36, C92 in the right places, optionally shifted."""
    length = 100
    seq = ["A"] * length
    for pos, aa in ((22, "C"), (36, "W"), (92, "C")):
        seq[pos - 1 + drift] = aa
    return make_pdb(path, chain="H", seq="".join(seq), start=1)


ok_pdb = anchored_pdb(tmp / "chothia.pdb")
try:
    N.check_chothia_numbering(ok_pdb, chains=("H",), verbose=False)
    check("correct numbering accepted", True)
except N.NumberingError as e:
    check("correct numbering accepted", False, str(e)[:60])

bad_pdb = anchored_pdb(tmp / "author.pdb", drift=4)
try:
    N.check_chothia_numbering(bad_pdb, chains=("H",), verbose=False)
    check("shifted numbering rejected", False)
except N.NumberingError as e:
    check("shifted numbering rejected", True, "drift reported" if "drift" in str(e) else "")

print("\n== numbering: window reconciliation ==")
CANON = "DLGILWFGDYP"
check("identical window aligns fully",
      N.reconcile_window(CANON, CANON) == (0, 0, len(CANON)))
shifted_window = "YCAR" + CANON[:4]        # the classic FR3-anchor slip
aln = N.reconcile_window(shifted_window, CANON)
# window[i] aligns with canonical[i - shift]; window[4:8] == canonical[0:4],
# so shift = +4 and the loop slice of the window is 4:8.
check("shifted window finds its overlap", aln == (4, 4, 8), str(aln))
in_loop, fw, note = N.split_positions(shifted_window, CANON)
check("4 loop positions", len(in_loop) == 4, note)
check("4 framework positions", len(fw) == 4)
check("unrelated window does not align",
      N.reconcile_window("QQQQQQQQ", CANON) is None)

split = N.recovery_split(shifted_window, "YCARWWWW", CANON)
check("anchor recovered fully", split["aar_framework"] == 1.0)
check("loop not recovered at all", split["aar_canonical"] == 0.0)
check("raw recovery is halfway", abs(split["aar"] - 0.5) < 1e-9,
      f"{split['aar']:.3f} — the number a careless table would print")
perfect = N.recovery_split(CANON, CANON, CANON)
check("perfect design scores 1 in loop", perfect["aar_canonical"] == 1.0)
check("length mismatch refuses to score",
      N.recovery_split(CANON, "SHORT", CANON)["aar"] is None)

try:
    N.check_labelled_cdr_h3("YCARDLGI")
    check("cysteine-led H3 rejected", False)
except N.NumberingError:
    check("cysteine-led H3 rejected", True)
check("clean H3 accepted", N.check_labelled_cdr_h3(CANON) is True)

print("\n== schema: the refusals ==")
d = Design(baseline="X", target="7DK2", region="H_CDR3", sample_id="0",
           designed_seq="DLGI", structure_kind="threaded", rmsd_sense="vs_native")
check("threaded + vs_native becomes tautological", d.rmsd_sense == "tautological",
      "so a threaded model can never be ranked as a perfect prediction")
check("length inferred from the sequence", d.length == 4)
try:
    Design(baseline="X", target="t", region="r", sample_id="0",
           structure_kind="invented")
    check("unknown structure_kind raises", False)
except ValueError:
    check("unknown structure_kind raises", True)
try:
    Design(baseline="X", target="t", region="r", sample_id="0",
           rmsd_sense="whatever")
    check("unknown rmsd_sense raises", False)
except ValueError:
    check("unknown rmsd_sense raises", True)

designs = [
    Design(baseline="X", target="7DK2", region="H_CDR3", sample_id="0",
           designed_seq="DLGI", native_seq="DLGI", aar_reported=1.0,
           extra={"custom": 7}),
    Design(baseline="X", target="7DK2", region="H_CDR3", sample_id="1",
           designed_seq="WWWW", native_seq="DLGI"),
]
csv_path = write_designs(designs, tmp / "designs.csv")
text = csv_path.read_text()
rows = text.strip().splitlines()
header = rows[0].split(",")
check("extras appended to the header", "custom" in header)
second = dict(zip(header, rows[2].split(",")))
check("absent metric is empty, not 0", second["aar_reported"] == "",
      "a 0 here would sort as the best design")
fa = write_fasta(designs, tmp / "s.fasta")
check("fasta has one record per design", fa.read_text().count(">") == 2)

print("\n== baselines: the collator trap ==")
# A class handed to a call site lets `Collate(batch)` build a collator whose
# first constructor argument is the batch - no error there, and a confusing
# "object is not subscriptable" several lines later. This is the bug that
# killed a whole AntibodyDesignBFN run, so it gets a regression test.
from antibody_bench.baselines.antibodydesignbfn import as_collator


class FakeCollate:
    def __init__(self, eight=True):
        self.eight = eight

    def __call__(self, batch):
        return {"generate_flag": batch}


check("a class is instantiated", isinstance(as_collator(FakeCollate), FakeCollate))
_inst = FakeCollate(eight=False)
check("an instance passes through unchanged", as_collator(_inst) is _inst)
check("the result is callable on a batch",
      as_collator(FakeCollate)([1, 2])["generate_flag"] == [1, 2])
check("the trap itself still bites without the normaliser",
      not isinstance(FakeCollate([1, 2]), dict),
      "Collate(batch) builds a collator, it does not collate")

import inspect
from antibody_bench.baselines import antibodydesignbfn as _bfn
_src = inspect.getsource(_bfn)
check("the call site uses the normalised collator",
      'api["collate"](' in _src and 'api["PaddingCollate"](' not in _src)

print("\n" + "=" * 60)
print(f"{len(FAILS)} failure(s)" + (": " + ", ".join(FAILS) if FAILS else ""))
sys.exit(1 if FAILS else 0)
