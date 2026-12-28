"""CDR windows: verifying a structure's numbering, and reconciling repos.

Two independent failure modes, both silent:

1. **A structure that is not Chothia-numbered.** CDRs assigned from residue
   numbers alone come out several residues off, with no crash and no warning.
   `check_chothia_numbering` refuses such a file.
2. **Two repos windowing the same loop differently.** Then their recovery
   figures are not comparable, and the difference can masquerade as a result.
   `reconcile_window` aligns one window onto a canonical loop and says which of
   its positions are loop and which are framework.
"""
from __future__ import annotations

from pathlib import Path

from .structure import read_pdb

#: Residues Chothia pins to fixed indices in every Fv.
#:
#: H92 is the one that matters: it sits *after* the CDRs, so it catches drift
#: accumulated through H1/H2 insertions. H22 and H36 sit before them and match
#: even in a sequentially numbered file, so on their own they prove nothing.
CHOTHIA_ANCHORS = {
    "H": {22: "C", 36: "W", 92: "C"},
    "L": {23: "C", 35: "W", 88: "C"},
}


class NumberingError(RuntimeError):
    """The structure is not numbered the way the CDR assignment assumes."""


def check_chothia_numbering(pdb_path, chains=("H", "L"), verbose: bool = True) -> bool:
    """Raise NumberingError unless the antibody chains carry Chothia numbering."""
    st = read_pdb(pdb_path)
    rows, problems = [], []
    for cid in chains:
        anchors = CHOTHIA_ANCHORS.get(cid)
        if not anchors or cid not in st.chains():
            continue
        seq = {r.resseq: r.one for r in st.chain(cid) if r.icode.strip() == ""}
        for number, expected in sorted(anchors.items()):
            found = seq.get(number, "-")
            rows.append((f"{cid}{number}", expected, found, found == expected))
            if found != expected:
                near = sorted(k for k, v in seq.items()
                              if v == expected and abs(k - number) <= 15)
                where = (f"nearest {expected} at {near} (drift {near[0] - number:+d})"
                         if near else f"no {expected} within +/-15")
                problems.append(f"{cid}{number}: expected {expected}, found {found} "
                                f"- {where}")
    if verbose:
        print(f"{'anchor':<8}{'expect':>7}{'found':>7}   status")
        print("-" * 42)
        for name, exp, found, ok in rows:
            print(f"{name:<8}{exp:>7}{found:>7}   {'ok' if ok else 'MISMATCH'}")
        print("-" * 42)
    if problems:
        raise NumberingError(
            "This structure is NOT Chothia-numbered.\n  " + "\n  ".join(problems) +
            "\n\nCDRs are assigned from residue numbers alone, so designing on this "
            "file would mask\nframework residues instead of the loop.")
    if verbose:
        print("Chothia numbering confirmed.")
    return True


def check_labelled_cdr_h3(h3_seq: str) -> bool:
    """A labelled CDR-H3 must not begin with the cysteine that ends FR3.

    `Cys-Ala-Arg` closes framework 3 immediately before H3. A cysteine in the
    first few positions of a window called "H3" means the window has slipped
    onto that anchor — the single most common way a recovery figure gets
    inflated, because those positions are near-invariant.
    """
    if h3_seq and "C" in h3_seq[:3]:
        raise NumberingError(
            f"labelled CDR-H3 is {h3_seq!r} - a cysteine in its first three residues "
            "means\nthe window has slipped onto the Cys-Ala-Arg motif ending FR3.")
    return True


def reconcile_window(window: str, canonical: str, min_overlap: int = 3):
    """Best gapless alignment of a repo's window onto the canonical loop.

    Returns ``(shift, lo, hi)`` where ``lo:hi`` is the slice of `window` landing
    inside the canonical loop, or None. Only an exactly matching overlap of at
    least `min_overlap` residues is accepted, so a coincidental partial match
    cannot be mistaken for the right frame.
    """
    if not window or not canonical:
        return None
    best = None
    for shift in range(-len(canonical) + 1, len(window)):
        lo, hi = max(0, shift), min(len(window), shift + len(canonical))
        n = hi - lo
        if n < min_overlap:
            continue
        if window[lo:hi] == canonical[lo - shift:hi - shift] and (
                best is None or n > best[2] - best[1]):
            best = (shift, lo, hi)
    return best


def split_positions(window: str, canonical: str):
    """Which positions of `window` are canonical loop and which are framework.

    Returns ``(in_loop, framework, note)`` as 0-based index lists.
    """
    aln = reconcile_window(window, canonical)
    if aln is None:
        return [], [], "window could not be aligned to the canonical loop"
    _, lo, hi = aln
    in_loop = list(range(lo, hi))
    framework = [i for i in range(len(window)) if not lo <= i < hi]
    return in_loop, framework, (f"{len(in_loop)}/{len(window)} window positions are "
                                f"loop; {len(framework)} are framework anchor")


def recovery_split(native: str, designed: str, canonical: str) -> dict:
    """Decompose one design's recovery into in-loop and framework-anchor parts."""
    out = {"aar": None, "aar_canonical": None, "aar_framework": None,
           "n_canonical": None, "n_framework": None, "window_note": None}
    if not native or not designed:
        out["window_note"] = "no native loop (de novo, or loops not exported)"
        return out
    if len(native) != len(designed):
        out["window_note"] = (f"native is {len(native)} residues and the design "
                              f"{len(designed)} - cannot be scored position-wise")
        return out
    out["aar"] = sum(a == b for a, b in zip(native, designed)) / len(native)
    if not canonical:
        out["window_note"] = "no canonical reference"
        return out
    in_loop, framework, note = split_positions(native, canonical)
    out["window_note"] = note
    out["n_canonical"], out["n_framework"] = len(in_loop), len(framework)
    if in_loop:
        out["aar_canonical"] = sum(native[i] == designed[i] for i in in_loop) / len(in_loop)
    if framework:
        out["aar_framework"] = (sum(native[i] == designed[i] for i in framework)
                                / len(framework))
    return out
