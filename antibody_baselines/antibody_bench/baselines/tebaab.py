"""TeBaAb — text- and antigen-conditioned CDR-H3 redesign.

The one baseline here that is not cloned: it is the repository this benchmark
sits inside, so `setup()` only locates it and checks the artefacts exist.

Two things make TeBaAb only partly comparable with the other four, and both are
recorded rather than smoothed over:

1. **Sequences only.** TeBaAb emits no coordinates, so `structure_kind` is
   "none" and every structural column stays empty. The comparison already
   refuses to pool a codesign structure with a threaded one; an absent
   structure is the same kind of statement and must not be read as a zero.
2. **A different conditioning signal.** TeBaAb is conditioned on a natural-
   language description of the antibody as well as the antigen. The other
   baselines receive no text. Where those descriptions name the antibody — and
   in AbDes many do — TeBaAb has information no baseline has, so a win on
   recovery is not evidence of a better generative model. Run the `shuffle`
   description control (scripts/experiments/text_counterfactual.py) and report
   it alongside, or the comparison is not interpretable.

Generation is delegated to scripts/experiments/design_cdrh3.py, which owns the
CDR window logic, so the two cannot drift apart in what region they call H3.
"""
from __future__ import annotations

import csv
import os
import subprocess
import sys
from pathlib import Path

from ..core.schema import Design
from .base import Baseline


class TeBaAb(Baseline):
    name = "TeBaAb"
    task = "text + antigen conditioned CDR-H3 redesign (sequence only)"
    structure_kind = "none"
    rmsd_sense = None

    #: Set these on the instance before run(); there are no sensible defaults
    #: because they point at a checkpoint this benchmark did not train.
    checkpoint: str | None = None
    config: str | None = None          # the resolved_config.yaml of that run
    test_csv: str | None = None
    antigen_pkl: str | None = None
    description_pkl: str | None = None
    repo_root: str | None = None
    description_mode: str = "real"
    samples: int = 1
    greedy: bool = True
    temperature: float = 1.0
    seed: int = 0
    limit: int | None = None
    allow_motif_cdr: bool = False

    def _root(self) -> Path:
        if self.repo_root:
            return Path(self.repo_root)
        # antibody_baselines/antibody_bench/baselines/tebaab.py -> repo root
        return Path(__file__).resolve().parents[3]

    def setup(self) -> None:
        root = self._root()
        script = root / "scripts" / "experiments" / "design_cdrh3.py"
        if not script.exists():
            raise FileNotFoundError(
                f"{script} is missing. Set repo_root to the TeBaAb checkout."
            )
        missing = [
            label for label, path in (
                ("checkpoint", self.checkpoint), ("config", self.config),
                ("test_csv", self.test_csv), ("antigen_pkl", self.antigen_pkl),
                ("description_pkl", self.description_pkl),
            ) if not path
        ]
        if missing:
            raise ValueError(
                f"TeBaAb needs {missing} set on the runner. There is no default: "
                f"the checkpoint is one this benchmark did not train, and guessing "
                f"a path would silently benchmark the wrong model.\n"
                f"  b = TeBaAb(); b.checkpoint = '...'; b.config = '...'; ...; b.run()"
            )
        for label, path in (("checkpoint", self.checkpoint), ("config", self.config),
                            ("test_csv", self.test_csv),
                            ("antigen_pkl", self.antigen_pkl),
                            ("description_pkl", self.description_pkl)):
            if not Path(path).exists():
                raise FileNotFoundError(f"{label} not found: {path}")
        self.meta.update(
            checkpoint=str(self.checkpoint), config=str(self.config),
            test_csv=str(self.test_csv), description_mode=self.description_mode,
            samples=self.samples, greedy=self.greedy, seed=self.seed,
            note="sequence-only; conditioned on text that the other baselines "
                 "do not receive",
        )

    def generate(self) -> list[Design]:
        root = self._root()
        prefix = self.dir / "cdrh3"
        cmd = [
            sys.executable, str(root / "scripts" / "experiments" / "design_cdrh3.py"),
            "--config", str(self.config),
            "--checkpoint", str(self.checkpoint),
            "--test-csv", str(self.test_csv),
            "--antigen-pkl", str(self.antigen_pkl),
            "--description-pkl", str(self.description_pkl),
            "--out", str(prefix),
            "--samples", str(self.samples),
            "--temperature", str(self.temperature),
            "--seed", str(self.seed),
            "--description-mode", self.description_mode,
            "--bench-csv",
        ]
        if self.greedy:
            cmd.append("--greedy")
        if self.limit:
            cmd += ["--limit", str(self.limit)]
        if self.allow_motif_cdr:
            cmd.append("--allow-motif-cdr")

        print("  $ " + " ".join(cmd))
        subprocess.run(cmd, check=True, cwd=str(root))

        bench_csv = prefix.with_suffix(".designs.csv")
        if not bench_csv.exists():
            raise FileNotFoundError(f"design_cdrh3.py wrote no {bench_csv}")

        designs: list[Design] = []
        methods = set()
        with bench_csv.open(newline="") as fh:
            for row in csv.DictReader(fh):
                methods.add(row.get("cdr_method", "?"))
                designs.append(Design(
                    baseline=self.name,
                    target=row["target"],
                    region=row["region"],
                    sample_id=row["sample_id"],
                    mode=row["mode"],
                    designed_seq=row["designed_seq"] or None,
                    native_seq=row["native_seq"] or None,
                    full_heavy=row["full_heavy"] or None,
                    full_light=row["full_light"] or None,
                    length=int(row["length"]) if row["length"] else None,
                    aar_reported=float(row["aar_reported"]) if row["aar_reported"] else None,
                    structure_kind="none",
                    extra={"cdr_method": row.get("cdr_method"),
                           "description_mode": row.get("description_mode")},
                ))
        if len(methods) > 1:
            raise RuntimeError(
                f"designs carry CDR windows from more than one method {sorted(methods)}; "
                f"recovery over them is not a single quantity."
            )
        self.meta["cdr_method"] = next(iter(methods), None)
        if self.meta["cdr_method"] == "motif":
            print("  WARNING: these are regex CDR windows, not ANARCI windows. They "
                  "are not comparable with the other baselines' windows.")
        return designs
