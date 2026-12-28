"""
CDR windows from an antibody sequence.

The benchmark baselines (AntibodyDesignBFN, ABOPD, AAMFM) all report recovery
over CDR-H3, so comparing TeBaAb with them requires the same window on the same
chain. Getting that window wrong is the single easiest way to inflate a
recovery figure: the Cys-Ala-Arg motif closing framework 3 sits immediately
before H3 and is near-invariant, so a window that slips two residues upstream
picks up two free matches per design.

Three methods, in descending order of trust. Each annotation records which one
produced it, and `require_same_method` refuses to pool windows from different
ones.

  'abnumber'  ANARCI via abnumber. Authoritative.
  'anarci'    ANARCI directly, for environments without abnumber.
  'motif'     A regex fallback: H3 is what lies between the second conserved
              cysteine and the Trp-Gly-x-Gly of framework 4. Correct for most
              human/mouse Fv sequences and wrong often enough that it must
              never silently stand in for ANARCI in a published number.

Install the real thing with:
    conda install -c bioconda anarci abnumber
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from functools import lru_cache
from typing import Dict, Optional, Tuple

#: Region name -> (start, end), 0-based half-open, indexing the chain sequence.
Span = Tuple[int, int]

#: Framework 4 opens with Trp-Gly-x-Gly in a heavy chain. The Trp is position 0
#: of the match, and CDR-H3 ends immediately before it.
FR4_HEAVY = re.compile(r"WG.G")

#: Framework 4 of a light chain opens with Phe-Gly-x-Gly.
FR4_LIGHT = re.compile(r"FG.G")

METHODS = ("abnumber", "anarci", "motif")


class CDRError(ValueError):
    """The sequence could not be annotated, or the window is implausible."""


@dataclass
class CDRAnnotation:
    """CDR windows for one chain."""
    chain: str                      # 'H' or 'L'
    sequence: str
    scheme: str                     # 'chothia' | 'imgt' | 'kabat' | 'motif'
    method: str                     # one of METHODS
    regions: Dict[str, Span] = field(default_factory=dict)

    def span(self, region: str) -> Span:
        if region not in self.regions:
            raise CDRError(
                f"{region!r} is not among {sorted(self.regions)} for this "
                f"{self.chain} chain (method={self.method})"
            )
        return self.regions[region]

    def subsequence(self, region: str) -> str:
        lo, hi = self.span(region)
        return self.sequence[lo:hi]

    def to_dict(self) -> dict:
        return {"chain": self.chain, "scheme": self.scheme, "method": self.method,
                "regions": {k: list(v) for k, v in self.regions.items()},
                "cdr_h3": self.subsequence("H3") if "H3" in self.regions else None}


def _validate_h3(seq: str, lo: int, hi: int, method: str) -> None:
    """Reject the windows that are wrong in the ways that inflate recovery."""
    h3 = seq[lo:hi]
    if hi <= lo:
        raise CDRError(f"empty CDR-H3 window [{lo}:{hi}] (method={method})")
    if len(h3) < 3:
        raise CDRError(
            f"CDR-H3 window is {len(h3)} residues ({h3!r}); no natural H3 is "
            f"that short, so the window is misplaced (method={method})"
        )
    if len(h3) > 40:
        raise CDRError(
            f"CDR-H3 window is {len(h3)} residues; the longest known H3 is ~35, "
            f"so the window has run into the framework (method={method})"
        )
    # Same check antibody_bench/core/numbering.py applies to labelled windows:
    # a cysteine in the first three positions means the window slipped onto the
    # Cys-Ala-Arg motif that ends FR3.
    if "C" in h3[:3]:
        raise CDRError(
            f"CDR-H3 window {h3!r} starts with a cysteine within three residues - "
            f"it has slipped onto the Cys-Ala-Arg motif ending framework 3, which "
            f"would add near-free matches to every recovery figure "
            f"(method={method})"
        )


def _annotate_abnumber(seq: str, chain: str, scheme: str) -> Optional[CDRAnnotation]:
    try:
        from abnumber import Chain as AbChain
    except Exception:
        return None
    try:
        ch = AbChain(seq, scheme=scheme)
    except Exception as exc:
        raise CDRError(f"abnumber could not number this {chain} chain: {exc}") from exc
    regions: Dict[str, Span] = {}
    cursor = 0
    # abnumber.regions is an ordered mapping region -> {position: aa}
    for name, residues in ch.regions.items():
        text = "".join(residues.values())
        if not text:
            continue
        found = seq.find(text, cursor)
        if found < 0:
            found = seq.find(text)
        if found < 0:
            continue
        regions[_normalise_region(name, chain)] = (found, found + len(text))
        cursor = found + len(text)
    return CDRAnnotation(chain=chain, sequence=seq, scheme=scheme,
                         method="abnumber", regions=regions)


def _annotate_anarci(seq: str, chain: str, scheme: str) -> Optional[CDRAnnotation]:
    try:
        from anarci import run_anarci
    except Exception:
        return None
    _, numbered, details, _ = run_anarci([("q", seq)], scheme=scheme)
    if not numbered or not numbered[0]:
        raise CDRError(f"ANARCI found no {chain} domain in this sequence")
    domain = numbered[0][0][0]
    # CDR boundaries by scheme, as residue numbers.
    bounds = {
        "chothia": {"H1": (26, 32), "H2": (52, 56), "H3": (95, 102),
                    "L1": (24, 34), "L2": (50, 56), "L3": (89, 97)},
        "kabat":   {"H1": (31, 35), "H2": (50, 65), "H3": (95, 102),
                    "L1": (24, 34), "L2": (50, 56), "L3": (89, 97)},
        "imgt":    {"H1": (27, 38), "H2": (56, 65), "H3": (105, 117),
                    "L1": (27, 38), "L2": (56, 65), "L3": (105, 117)},
    }.get(scheme)
    if bounds is None:
        raise CDRError(f"no CDR bounds defined for scheme {scheme!r}")

    # ANARCI returns [((number, insertion), aa), ...] with '-' for gaps.
    index, seq_pos = [], 0
    for (number, _icode), aa in domain:
        if aa == "-":
            index.append((number, None))
            continue
        index.append((number, seq_pos))
        seq_pos += 1
    offset = seq.find("".join(aa for _, aa in domain if aa != "-"))
    offset = max(offset, 0)

    regions: Dict[str, Span] = {}
    for name, (first, last) in bounds.items():
        if name[0] != chain:
            continue
        positions = [p for n, p in index if p is not None and first <= n <= last]
        if positions:
            regions[name] = (offset + positions[0], offset + positions[-1] + 1)
    return CDRAnnotation(chain=chain, sequence=seq, scheme=scheme,
                         method="anarci", regions=regions)


#: Residues that follow the second conserved cysteine in framework 3. The motif
#: `Cys-Ala-Arg` (or -Lys/-Thr/-Gly/-Val) closes FR3 immediately before CDR-H3,
#: and those two positions are near-invariant across the repertoire. Keeping
#: them inside the designed window hands the model two nearly free matches per
#: design, which is exactly how a CDR-H3 recovery figure gets inflated.
FR3_ANCHOR = re.compile(r"^A[RKTQVSGM]")


def _annotate_motif(seq: str, chain: str, trim_fr3_anchor: bool = True) -> CDRAnnotation:
    """Last-resort H3 window: between the second conserved Cys and FR4."""
    if chain != "H":
        raise CDRError("the motif fallback only locates CDR-H3 on a heavy chain")
    fr4 = None
    for m in FR4_HEAVY.finditer(seq):
        fr4 = m  # the LAST match: an internal WG.G in CDR-H3 itself is possible
    if fr4 is None:
        raise CDRError(
            "no Trp-Gly-x-Gly framework-4 motif in this heavy chain, so the end "
            "of CDR-H3 cannot be located. Install ANARCI."
        )
    end = fr4.start()
    cys = seq.rfind("C", 0, end)
    if cys < 0:
        raise CDRError(
            "no cysteine upstream of framework 4, so the start of CDR-H3 cannot "
            "be located. Install ANARCI."
        )
    start = cys + 1
    anchor = 0
    if trim_fr3_anchor and FR3_ANCHOR.match(seq[start:end]):
        anchor = 2
        start += anchor
    _validate_h3(seq, start, end, "motif")
    ann = CDRAnnotation(chain=chain, sequence=seq, scheme="motif",
                        method="motif", regions={"H3": (start, end)})
    # Recorded so a downstream window reconciliation can tell which convention
    # produced this span without re-deriving it.
    ann.regions["H3_with_anchor"] = (start - anchor, end)
    return ann


def _normalise_region(name: str, chain: str) -> str:
    """abnumber calls them CDR1..CDR3/FR1..FR4; here they are H1..H3 / L1..L3."""
    n = name.upper().replace("-", "").replace("_", "")
    m = re.fullmatch(r"CDR([123])", n)
    if m:
        return f"{chain}{m.group(1)}"
    return n


@lru_cache(maxsize=65536)
def annotate(seq: str, chain: str = "H", scheme: str = "chothia",
             allow_motif: bool = True) -> CDRAnnotation:
    """
    Annotate one chain. Cached: numbering several thousand sequences with
    ANARCI is the slow part of every script that uses this.

    Raises CDRError rather than returning an approximate window when every
    method fails.
    """
    if not isinstance(seq, str) or not seq:
        raise CDRError("empty sequence")
    chain = chain.upper()
    if chain not in ("H", "L"):
        raise CDRError(f"chain must be 'H' or 'L', got {chain!r}")

    errors = []
    for fn in (_annotate_abnumber, _annotate_anarci):
        try:
            ann = fn(seq, chain, scheme)
        except CDRError as exc:
            errors.append(f"{fn.__name__}: {exc}")
            continue
        if ann is not None and ann.regions:
            if f"{chain}3" in ann.regions:
                lo, hi = ann.regions[f"{chain}3"]
                if chain == "H":
                    _validate_h3(seq, lo, hi, ann.method)
            return ann
    if allow_motif:
        try:
            return _annotate_motif(seq, chain)
        except CDRError as exc:
            errors.append(f"motif: {exc}")
    raise CDRError(
        "could not annotate this chain.\n  " + "\n  ".join(errors or ["no method available"])
    )


def cdr_h3(seq: str, scheme: str = "chothia", allow_motif: bool = True) -> Tuple[int, int, str]:
    """`(start, end, method)` of CDR-H3 in a heavy chain, 0-based half-open."""
    ann = annotate(seq, "H", scheme, allow_motif)
    lo, hi = ann.span("H3")
    return lo, hi, ann.method


def require_same_method(annotations, where: str = "") -> str:
    """
    Refuse to pool windows produced by different methods.

    An ANARCI window and a motif window are not the same window, and mixing
    them inside one recovery average silently mixes two definitions of the
    region being scored.
    """
    methods = sorted({a.method if isinstance(a, CDRAnnotation) else a
                      for a in annotations})
    if len(methods) > 1:
        raise CDRError(
            f"{where or 'these annotations'} mix CDR-assignment methods {methods}. "
            f"Recovery over windows from different methods is not comparable. "
            f"Install ANARCI so every sequence takes the same path, or drop the "
            f"sequences that fall back."
        )
    return methods[0] if methods else "none"


def available_methods() -> Dict[str, bool]:
    """Which methods this environment can actually use."""
    out = {}
    try:
        import abnumber  # noqa: F401
        out["abnumber"] = True
    except Exception:
        out["abnumber"] = False
    try:
        import anarci  # noqa: F401
        out["anarci"] = True
    except Exception:
        out["anarci"] = False
    out["motif"] = True
    return out
