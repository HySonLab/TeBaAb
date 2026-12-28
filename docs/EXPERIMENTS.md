# Experiments: text conditioning, and CDR-H3 redesign against the baselines

Two experiments, both runnable from a clean checkout on a GPU server.

- **A. Does the text do anything?** Ablations, a counterfactual, and attention
  attribution.
- **B. CDR-H3 redesign.** The one task TeBaAb and AntibodyDesignBFN / ABOPD /
  AAMFM can all be scored on.

Read [scripts/repro/README.md](../scripts/repro/README.md) first: it records why
the published numbers cannot be regenerated, and the 75–81% train/test overlap
that inflates every recovery figure measured on the shipped split.

---

## 0. Setup, once

```bash
conda env create -f environment.yml && conda activate tebaab

# ANARCI decides what "CDR-H3" means. Without it the code falls back to a regex
# whose windows are NOT the baselines' windows, and the design scripts refuse to
# run unless you explicitly pass --allow-motif-cdr.
conda install -c bioconda anarci abnumber

./scripts/repro/preflight.sh                       # packages, GPUs, data, checkpoints
python scripts/repro/check_data.py pdb             # do the embeddings cover the CSV?
python scripts/repro/check_cdr.py datasets/abdes/pdb_desc/new_test.csv
```

`check_data.py` catches the failure that wastes a whole run. The pdb_desc
embeddings were extracted from `new_train.csv`, while the configs named
`train.csv`. On `train.csv` that leaves 260 rows with no antigen embedding
(dropped) and **769 with no description embedding, served a zero vector** — a
tenth of the run becoming a no-text ablation with nothing failing.
`run_variant.sh` now prefers `new_train.csv` and `run_inference.sh` prefers
`new_test.csv`; run `check_data.py` anyway before a long job.

Count records with a CSV parser, not `wc -l`. The description fields hold
embedded newlines: `new_train.csv` is 9165 physical lines and 6915 records,
`new_test.csv` is 1074 lines and 769 records.

`check_cdr.py` needs no GPU. It reports which assignment method is available,
how many chains it annotates, the H3 length distribution, and — when ANARCI is
installed — the per-sequence offset between ANARCI and the regex fallback. A
median H3 length outside 8–18, or one residue opening more than half the
windows, means the window is misplaced and nothing downstream is worth running.

Then verify the model itself, on CPU, in about 30 seconds:

```bash
python scripts/repro/smoke_test.py --config configs/training_pdb_optimized.yaml
```

---

## A. Text conditioning

### A1. The ablation matrix

```bash
# ~12 h per run on 2x A100 at 300 epochs. 4 variants x 3 seeds = ~6 GPU-days.
# Shorten with EPOCHS=... while you are still checking the pipeline.
EPOCHS=2 ./scripts/repro/run_matrix.sh pdb 0          # pipeline check first
./scripts/repro/run_matrix.sh pdb 0 1 2               # the real matrix
```

This trains, runs inference, and prints a paired comparison per seed. The
variants:

| variant | `latent_condition` | `description_mode` | question |
|---|---|---|---|
| `fixed` | `[ag, des]` | `real` | the model under test |
| `no-text` | `[ag]` | — | does text help at all? |
| `zero-text` | `[ag, des]` | `zero` | is the channel's *presence* enough? |
| `shuffle-text` | `[ag, des]` | `shuffle` | does the *content* matter? |

**`zero-text` vs `shuffle-text` is the pair that decides the claim.** If `fixed`
beats `zero-text` but ties `shuffle-text`, the model is reacting to the fact
that a description exists, not to what it says, and text conditioning is not a
contribution. Also run `paper` and `paper-text` from
[scripts/repro/run_variant.sh](../scripts/repro/run_variant.sh) if you want the
published architecture in the same table.

Per-seed comparison on its own:

```bash
python scripts/repro/compare.py --baseline fixed \
    fixed=runs/fixed_pdb_seed0/inference/results_heavy.csv \
    no-text=runs/no-text_pdb_seed0/inference/results_heavy.csv \
    zero-text=runs/zero-text_pdb_seed0/inference/results_heavy.csv \
    shuffle-text=runs/shuffle-text_pdb_seed0/inference/results_heavy.csv
```

It reports paired differences with a bootstrap 95% CI and a Wilcoxon p-value
over items common to all variants. A CI straddling zero means the test set does
not resolve the difference. **A difference that changes sign across seeds is not
a result.**

### A2. The counterfactual — the decisive test

An ablation retrains the model, so its result confounds "text helps" with
"this run trained better". The counterfactual does not: it takes one checkpoint,
fixes the RNG, and varies only the description embedding.

```bash
python scripts/experiments/text_counterfactual.py \
    --config     runs/fixed_pdb_seed0/resolved_config.yaml \
    --checkpoint "$(ls runs/fixed_pdb_seed0/checkpoints_mlm/checkpoint-*.ckpt | head -1)" \
    --test-csv   datasets/abdes/pdb_desc/new_test.csv \
    --antigen-pkl     datasets/abdes/pdb_desc/emb/test_antigen.pkl \
    --description-pkl datasets/abdes/pdb_desc/emb/test_description.pkl \
    --limit 200 --swaps 3 --greedy \
    --out runs/fixed_pdb_seed0/counterfactual.csv
```

Each item is designed from an identical starting state with its own
description, a zero vector, and three descriptions belonging to items with a
**different antigen**. It prints a verdict:

| observation | reading |
|---|---|
| `real == zero == shuffle` | text is ignored entirely |
| `real != zero`, `real == shuffle` | only the channel's presence matters — **claim not supported** |
| `real != zero`, `real != shuffle` | content matters; check the AAR direction too |

The last case still needs the direction check the script prints: if a foreign
description recovers the native loop *no worse* than the real one, the model is
reacting to the text without using it correctly.

### A3. Attention attribution

With `decoder.conditioning: memory_tokens` the cross-attention memory is one
token per modality, so the weight on the text token *is* the weight the decoder
put on the text — no attribution method in between.

```bash
python scripts/experiments/attention_attribution.py \
    --config     runs/fixed_pdb_seed0/resolved_config.yaml \
    --checkpoint "$(ls runs/fixed_pdb_seed0/checkpoints_mlm/checkpoint-*.ckpt | head -1)" \
    --test-csv   datasets/abdes/pdb_desc/new_test.csv \
    --antigen-pkl     datasets/abdes/pdb_desc/emb/test_antigen.pkl \
    --description-pkl datasets/abdes/pdb_desc/emb/test_description.pkl \
    --limit 50 --out runs/fixed_pdb_seed0/attention.csv
```

Reports mean weight per modality, by layer, and inside vs outside the designed
span. It refuses to run on a `flat_projection` checkpoint, where the memory is
256 positional slots with every modality mixed into all of them and no weight
can be assigned to a modality.

---

## B. CDR-H3 redesign against the baselines

### B1. Train a CDR-H3 model

Masking a whole chain and then evaluating on one loop measures a different task
from the one the baselines run. Train with the loop as the design region:

```bash
./scripts/repro/run_variant.sh cdrh3 pdb 0              # the model under test
./scripts/repro/run_variant.sh cdrh3-no-text pdb 0      # text ablation, same task
./scripts/repro/run_variant.sh cdrh3-shuffle-text pdb 0 # content control, same task

# or directly:
python scripts/train_mlm.py \
  --config-path "$PWD/configs" --config-name training_pdb_optimized \
  model.mask_strategy=cdrh3 \
  data.cdr_scheme=chothia \
  data.ab_embedding_path=datasets/abdes/pdb_desc/emb/train_antibody.pkl \
  data.ag_embedding_path=datasets/abdes/pdb_desc/emb/train_antigen.pkl \
  data.ab_description_embedding_path=datasets/abdes/pdb_desc/emb/train_description.pkl \
  data.abset_path=datasets/abdes/pdb_desc/train.csv \
  trainer.model_output_dir=runs/cdrh3_pdb_seed0 \
  hydra.run.dir=runs/cdrh3_pdb_seed0/hydra
```

The dataset annotates every heavy chain at construction and **drops** the ones
it cannot number — 112 of 7,684 on `pdb_desc/train.csv` — rather than masking a
guessed window. It prints the kept/dropped counts and the H3 length
distribution, and refuses outright if windows from two different methods would
be mixed.

### B2. Design, with the text controls

```bash
./scripts/repro/run_cdrh3_bench.sh runs/cdrh3_pdb_seed0 pdb
```

Runs `description_mode` `real`, `zero` and `shuffle`, writes
`antibody_bench` `Design` records, copies the `real` designs to
`runs/bench/TeBaAb/designs.csv`, and prints recovery by mode. Knobs: `MODES`,
`SAMPLES`, `LIMIT`, `AB_RUNS`.

For a single run:

```bash
python scripts/experiments/design_cdrh3.py \
    --config     runs/cdrh3_pdb_seed0/resolved_config.yaml \
    --checkpoint "$(ls runs/cdrh3_pdb_seed0/checkpoints_mlm/checkpoint-*.ckpt | head -1)" \
    --test-csv   datasets/abdes/pdb_desc/new_test.csv \
    --antigen-pkl     datasets/abdes/pdb_desc/emb/test_antigen.pkl \
    --description-pkl datasets/abdes/pdb_desc/emb/test_description.pkl \
    --out runs/cdrh3_pdb_seed0/cdrh3/real --greedy --bench-csv
```

### B3. Pool with the other baselines

```bash
cd antibody_baselines
AB_RUNS=../runs/bench python -c "
import antibody_bench as b
print(b.compare())"
```

`TeBaAb` is now in the registry, so `harvest.load_designs` picks up
`runs/bench/TeBaAb/designs.csv` automatically, and `recovery_split` decomposes
its recovery into in-loop and framework-anchor parts against the canonical
windows `AntibodyDesignBFN` exports.

Or drive it through the `Baseline` interface:

```python
from antibody_bench.core import registry
b = registry.get("tebaab")
b.repo_root       = "/path/to/TeBaAb"
b.checkpoint      = ".../checkpoints_mlm/checkpoint-epoch=99-val_loss=1.02.ckpt"
b.config          = ".../resolved_config.yaml"
b.test_csv        = ".../datasets/abdes/pdb_desc/new_test.csv"
b.antigen_pkl     = ".../emb/test_antigen.pkl"
b.description_pkl = ".../emb/test_description.pkl"
b.run()
```

---

## What this comparison does and does not establish

Three things make the CDR-H3 table only partly like-for-like. All three are
recorded in the artefacts rather than left for a reader to notice.

1. **TeBaAb receives text; no baseline does.** Many AbDes descriptions name the
   antibody — one test description reads *"vaccine-elicited hiv-1 neutralizing
   antibody vfp20.01 in complex with…"*. Where that happens TeBaAb has
   information no baseline has, and a recovery win is not evidence of a better
   generative model. **Always report the `shuffle` row next to the `real` row.**
   `runs/bench/TeBaAb/meta.json` carries this note.

2. **TeBaAb emits no coordinates.** `structure_kind` is `"none"` and every
   structural column stays empty. The comparison reports absent as absent; a
   zero there would sort as best and invert the ranking.

3. **The split leaks.** 577 of 769 test records (75.0%) have their exact
   heavy+light pair in `new_train.csv` — identically in all three dataset
   variants, which share one split and differ only in the text. The baselines design
   for a target they never trained on; TeBaAb has usually seen the answer. **An
   identity-clustered re-split is a prerequisite for any published number, and
   it is not implemented yet.** Until it is, the CDR-H3 table shows that the
   pipeline is comparable, not that TeBaAb is better.

A useful intermediate: restrict the test set to items whose heavy+light pair is
absent from the training CSV, and report that subset separately. It is smaller
and noisier, but it is the only subset on which the comparison means what it
appears to mean.

---

## File map

| path | what |
|---|---|
| [src/utils/cdr.py](../src/utils/cdr.py) | CDR windows from sequence; abnumber → anarci → regex, each recorded |
| [src/data/masked_dataset.py](../src/data/masked_dataset.py) | `mask_strategy: cdrh3`, `description_mode` |
| [scripts/repro/check_data.py](../scripts/repro/check_data.py) | do the embedding pickles cover the CSV the config names? |
| [scripts/repro/check_cdr.py](../scripts/repro/check_cdr.py) | validate CDR assignment before using a GPU |
| [scripts/repro/run_matrix.sh](../scripts/repro/run_matrix.sh) | the ablation matrix, end to end |
| [scripts/repro/run_cdrh3_bench.sh](../scripts/repro/run_cdrh3_bench.sh) | CDR-H3 design + controls + bench records |
| [scripts/experiments/design_cdrh3.py](../scripts/experiments/design_cdrh3.py) | CDR-H3 redesign, owns the window logic |
| [scripts/experiments/text_counterfactual.py](../scripts/experiments/text_counterfactual.py) | swap the description, same RNG |
| [scripts/experiments/attention_attribution.py](../scripts/experiments/attention_attribution.py) | per-modality cross-attention |
| [antibody_baselines/antibody_bench/baselines/tebaab.py](../antibody_baselines/antibody_bench/baselines/tebaab.py) | the `Baseline` adapter |
