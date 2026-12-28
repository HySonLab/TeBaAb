"""The contract every baseline implements.

A runner does four things, in order, and each is separately resumable:

    setup()    clone, build an environment, fetch weights
    generate() produce designs -> list[Design], writing PDBs into structures/
    save()     designs.csv + sequences.fasta + meta.json
    run()      all three, skipping if designs.csv is already there

Subclasses override `setup` and `generate`. Everything else is shared, so a new
baseline is one file and one registry entry.
"""
from __future__ import annotations

import json
import time
import traceback
from pathlib import Path

from ..config import CONFIG, RunConfig, baseline_dir
from ..core.io import Stage
from ..core.schema import Design, write_designs, write_fasta, write_meta


class Baseline:
    #: Display name, and the folder under runs/.
    name: str = "unnamed"
    #: One line for the comparison tables.
    task: str = ""
    #: What kind of coordinates this baseline produces, if any.
    structure_kind: str = "none"
    #: Which sense its loop RMSD carries, if it reports one.
    rmsd_sense: str | None = None

    def __init__(self, config: RunConfig | None = None):
        self.config = config or CONFIG
        self.dir = baseline_dir(self.name)
        self.structures = self.dir / "structures"
        self.meta: dict = {}

    # ------------------------------------------------------------ paths
    @property
    def designs_csv(self) -> Path:
        return self.dir / "designs.csv"

    @property
    def fasta(self) -> Path:
        return self.dir / "sequences.fasta"

    @property
    def meta_json(self) -> Path:
        return self.dir / "meta.json"

    def is_done(self) -> bool:
        return self.designs_csv.exists() and self.designs_csv.stat().st_size > 0

    def clear(self) -> None:
        for p in (self.designs_csv, self.fasta, self.meta_json):
            if p.exists():
                p.unlink()
        for p in self.structures.glob("*.pdb"):
            p.unlink()

    # ------------------------------------------------------------ hooks
    def setup(self) -> None:
        """Clone, build an environment, fetch weights. Idempotent."""
        raise NotImplementedError

    def generate(self) -> list[Design]:
        """Produce designs, writing any PDBs into self.structures."""
        raise NotImplementedError

    # ------------------------------------------------------------ driver
    def save(self, designs: list[Design]) -> None:
        write_designs(designs, self.designs_csv)
        write_fasta(designs, self.fasta)
        write_meta(self.meta_json,
                   baseline=self.name, task=self.task,
                   structure_kind=self.structure_kind, rmsd_sense=self.rmsd_sense,
                   n_designs=len(designs),
                   n_structures=len(list(self.structures.glob("*.pdb"))),
                   config=self.config.to_dict(), **self.meta)
        print(f"\n{len(designs)} design(s) -> {self.designs_csv}")
        print(f"{len(list(self.structures.glob('*.pdb')))} structure(s) "
              f"-> {self.structures}")

    def run(self, force: bool = False) -> list[Design] | None:
        """setup + generate + save, skipping when already complete.

        A failure is reported and returned as None rather than raised: one
        baseline falling over must not take the other three with it, and the
        comparison is built to report an absence rather than invent a number.
        """
        if force:
            self.clear()
        if self.is_done():
            print(f"{self.name}: {self.designs_csv.name} already present - skipping. "
                  f"Pass force=True to redo it.")
            return None
        t0 = time.time()
        try:
            with Stage(f"{self.name} - setup"):
                self.setup()
            with Stage(f"{self.name} - generate"):
                designs = self.generate()
            if not designs:
                print(f"{self.name}: produced no designs.")
                return None
            self.meta["wall_min"] = round((time.time() - t0) / 60, 2)
            self.save(designs)
            return designs
        except Exception as exc:
            print(f"\n*** {self.name} FAILED: {type(exc).__name__}: {exc}")
            traceback.print_exc()
            (self.dir / "FAILED.txt").write_text(
                f"{type(exc).__name__}: {exc}\n\n{traceback.format_exc()}")
            print(f"*** Written to {self.dir / 'FAILED.txt'}. The comparison will "
                  f"report {self.name} as absent rather than guessing.")
            return None

    # ------------------------------------------------------------ helpers
    def structure_name(self, region: str, sample_id) -> str:
        return f"{self.name}_{region}_{sample_id}.pdb"

    def rel(self, path: Path) -> str:
        """Path recorded in designs.csv, relative to the baseline folder."""
        try:
            return str(Path(path).relative_to(self.dir))
        except ValueError:
            return str(path)
