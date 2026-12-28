"""The one record every baseline emits, and the rules that keep it honest.

Two of those rules matter more than the rest:

* **Absent is NaN, never 0.** A zero in a metric column sorts as "best" and
  silently inverts a ranking. `Design` therefore defaults every optional metric
  to None and the writers keep it empty.
* **A structure is not just a structure.** A loop whose coordinates the model
  generated and a loop threaded onto a fixed input backbone are different
  claims, and comparing them as if they were the same is the easiest mistake to
  make here. `structure_kind` records which, and the comparison refuses to pool
  them.
"""
from __future__ import annotations

import csv
import json
from dataclasses import dataclass, field, asdict, fields
from pathlib import Path
from typing import Optional

#: How a design's coordinates came to exist.
STRUCTURE_KINDS = {
    # the model generated backbone coordinates for the designed region
    "codesign",
    # the designed sequence was placed on the fixed backbone it was conditioned
    # on. Standard for fixed-backbone design, but NOT a structure prediction:
    # loop RMSD against that same backbone is 0 by construction and meaningless.
    "threaded",
    # folded afterwards by an external predictor
    "predicted",
    # no coordinates at all
    "none",
}

#: What a loop RMSD is measured against. Never pool these.
RMSD_SENSES = {
    "vs_native",         # designed loop vs the crystallographic loop
    "self_consistency",  # designed loop vs a blind re-prediction of its own sequence
    "tautological",      # 0 by construction (a threaded loop against its own backbone)
}


@dataclass
class Design:
    """One design from one baseline."""

    baseline: str
    target: str
    region: str                      # "H_CDR3", "H1+H2+H3", ...
    sample_id: str
    mode: str = "stochastic"         # greedy | stochastic | pipeline

    # ---- sequence -------------------------------------------------------
    designed_seq: Optional[str] = None     # the designed region only
    native_seq: Optional[str] = None       # None for de novo design
    full_heavy: Optional[str] = None       # whole chain, when the repo gives it
    full_light: Optional[str] = None
    length: Optional[int] = None
    aar_reported: Optional[float] = None   # as the repo computed it

    # ---- structure ------------------------------------------------------
    structure_path: Optional[str] = None   # relative to the baseline folder
    structure_kind: str = "none"
    loop_rmsd: Optional[float] = None
    rmsd_sense: Optional[str] = None
    bb_rmsd: Optional[float] = None

    # ---- confidence -----------------------------------------------------
    confidence: Optional[float] = None
    confidence_kind: Optional[str] = None  # perplexity | pred_lDDT | CN_score | ...

    # ---- anything baseline-specific -------------------------------------
    extra: dict = field(default_factory=dict)

    def __post_init__(self):
        if self.structure_kind not in STRUCTURE_KINDS:
            raise ValueError(f"structure_kind {self.structure_kind!r} not in "
                             f"{sorted(STRUCTURE_KINDS)}")
        if self.rmsd_sense is not None and self.rmsd_sense not in RMSD_SENSES:
            raise ValueError(f"rmsd_sense {self.rmsd_sense!r} not in {sorted(RMSD_SENSES)}")
        if self.designed_seq and self.length is None:
            self.length = len(self.designed_seq)
        # A threaded loop sits on the backbone it was conditioned on, so its RMSD
        # against that backbone is exactly zero and says nothing about the model.
        # Recording it as a number would make the baseline look perfect.
        if self.structure_kind == "threaded" and self.rmsd_sense == "vs_native":
            self.rmsd_sense = "tautological"

    def to_row(self) -> dict:
        row = asdict(self)
        extra = row.pop("extra") or {}
        row.update({k: v for k, v in extra.items() if k not in row})
        return row


# Column order for designs.csv: the schema first, baseline extras after.
BASE_COLUMNS = [f.name for f in fields(Design) if f.name != "extra"]


def write_designs(designs: list[Design], path: Path) -> Path:
    """Write designs.csv. Absent values stay empty cells, never 0."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    rows = [d.to_row() for d in designs]
    extras = []
    for r in rows:
        for k in r:
            if k not in BASE_COLUMNS and k not in extras:
                extras.append(k)
    cols = BASE_COLUMNS + extras
    with path.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow({c: ("" if r.get(c) is None else r.get(c)) for c in cols})
    return path


def write_fasta(designs: list[Design], path: Path, which: str = "designed_seq") -> Path:
    """One record per design that has the requested sequence."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with path.open("w") as fh:
        for d in designs:
            seq = getattr(d, which, None)
            if not seq:
                continue
            fh.write(f">{d.baseline}|{d.target}|{d.region}|{d.sample_id}|{d.mode}\n")
            for i in range(0, len(seq), 60):
                fh.write(seq[i:i + 60] + "\n")
            n += 1
    return path


def write_meta(path: Path, **meta) -> Path:
    """meta.json: what ran, with what, and how long it took."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(meta, indent=2, default=str))
    return path
