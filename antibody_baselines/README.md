# antibody_bench

Run antibody design baselines, get **sequences and structures** from each, and compare them.

Four baselines, three Python environments, one schema.

| Baseline | Task | Structures | Loop RMSD means |
|---|---|---|---|
| **AntibodyDesignBFN** | fixed-backbone CDR sequence design | `threaded` | — (nothing to score) |
| **ABOPD** | CDR sequence–structure co-design | `codesign` | `vs_native` |
| **AAMFM** | antigen-aware CDR-H3 redesign (ESM3 + adapter, 1.41 B) | `codesign` | `vs_native` |
| **RFantibody** | *de novo* nanobody binder design | `codesign` | `self_consistency` |

## Use

```python
import antibody_bench as ab

ab.CONFIG.abopd_samples = 16        # run scale lives here
ab.run("abopd")                     # one baseline: sequences + structures
ab.run_all(skip=["AAMFM"])          # several; one failure never stops the rest
ab.compare()                        # harvest, compare, draw, report
```

or from a shell:

```bash
python -m antibody_bench list
python -m antibody_bench run abopd
python -m antibody_bench run all --abopd-samples 32 --rf-num-designs 20
python -m antibody_bench compare
```

Aliases: `bfn`, `abopd`, `aamfm`, `rf`.

## What lands on disk

```
runs/<Baseline>/designs.csv        one row per design, shared schema
runs/<Baseline>/sequences.fasta    the designed regions
runs/<Baseline>/structures/*.pdb   one model per design
runs/<Baseline>/meta.json          what ran, with what, how long
runs/comparison/                   tables, figures, comparison_report.md
```

Every baseline is **resumable**: one whose `designs.csv` exists skips itself. Pass `force=True`
to redo it.

## Three things this package refuses to do

Each is a way a comparison quietly lies, and each is blocked in the schema rather than in a
comment.

1. **Scoring a threaded model against its own backbone.** AntibodyDesignBFN is fixed-backbone,
   so its "structure" is the designed sequence placed on the backbone it was conditioned on — a
   legitimate deliverable, but not a prediction. An RMSD against that backbone is 0 Å by
   construction and would rank the baseline as perfect. `structure_kind="threaded"` rewrites the
   RMSD sense to `tautological` and every ranking skips it. Side chains at redesigned positions
   are dropped rather than invented, so those models are backbone-only there.
2. **Pooling the two senses of loop RMSD.** Design-vs-native says a model reproduced a known
   loop; design-vs-re-prediction says a sequence folds back to its own design and is silent on
   binding. `rmsd_sense` keeps them in separate rows and separate panels.
3. **Writing 0 for a metric a baseline cannot produce.** A 0 sorts as best and inverts a
   ranking. Absences stay empty, all the way to the CSV.

A fourth guard runs before any design happens: `core.numbering.check_chothia_numbering` refuses
a structure whose anchors are off. CDRs assigned from residue numbers alone come out several
residues wrong on an author-numbered file, with no crash — and a window that slips onto the
conserved `YYCAR` motif inflates recovery, deflates loop RMSD *and* deflates diversity at once.

## Layout

```
antibody_bench/
├── config.py            paths, target, every run-scale knob
├── core/
│   ├── schema.py        Design record; the structure_kind / rmsd_sense rules
│   ├── io.py            subprocess, downloads, uv, staging, preflight
│   ├── structure.py     PDB read/write, threading, RMSD, clashes, chain breaks
│   ├── numbering.py     Chothia anchor check, window reconciliation
│   └── registry.py      name -> runner, with lazy imports
├── baselines/
│   ├── base.py          setup() / generate() / save() / run()
│   └── <one per baseline>
├── comparison/          harvest, metrics, figures, report
└── cli.py               python -m antibody_bench
```

## Adding a baseline

One file in `baselines/`, one line in `core/registry.py`:

```python
class MyModel(Baseline):
    name = "MyModel"
    task = "CDR redesign"
    structure_kind = "codesign"     # or "threaded" / "predicted" / "none"
    rmsd_sense = "vs_native"        # or "self_consistency" / None

    def setup(self): ...
    def generate(self) -> list[Design]: ...
```

`ab.run("mymodel")` and `ab.compare()` pick it up; the window reconciliation, recovery split,
diversity and geometry checks all apply automatically.

## Tests

```bash
python -I tests/test_core.py      # PDB round-trip, threading, geometry, numbering, schema
python -I tests/test_compare.py   # harvest -> metrics -> figures -> report, end to end
```

Both are pure Python: no GPU, no network. They do not exercise the four baseline runners, which
need a GPU and ~20 GB of weights.

## Requirements

A GPU and internet. On Kaggle: Accelerator **GPU T4 ×1**, Internet **On**.
`core.io.preflight()` checks both. Roughly 1 h 20 m and 20 GB of scratch for a full small run —
dominated by environment builds and weight downloads, not by sampling.
