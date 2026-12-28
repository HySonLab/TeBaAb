# Reproducing the TeBaAb paper numbers

Short answer: **the published numbers cannot be regenerated, only re-derived by
retraining — and retraining will not land on them.** Four independent reasons,
each sufficient on its own.

## 1. No checkpoints exist

`find . -name '*.ckpt'` over the checkout returns nothing; there is no
`checkpoints/` directory. The `cmds` file points at

```
/home/huyhoang/.../scripts/outputs/2026-06-10/12-51-26/models/checkpoints_mlm/checkpoint-epoch=54-val_loss=1.14.ckpt
```

which exists only on the original machine. Every reported figure came from
weights that were never committed. **If those files still exist on that
machine, copying them here is by far the cheapest path to a real comparison —
do that before retraining anything.**

## 2. The oracle's inputs are missing

`datasets/affinity/` ships `train.csv` (411 pairs) but not
`train_antibody.pkl` / `train_antigen.pkl`, which `scripts/train_predictor.py`
requires. The abstract's headline — *"improves the predicted binding affinity
by an average of 10%"* — **is** the oracle's output, so it cannot be recomputed
until the oracle is rebuilt. `./oracle_embeddings.sh` regenerates the
embeddings; it needs the ESMC / IgBert / SciBERT weights.

A rebuilt oracle is a *different* oracle: a fresh CLIP stage, a fresh
regression head, a different train/val split. "10% better" measured against it
is not the same quantity as the published 10%.

## 3. The architecture has changed

Three bugs were fixed in this branch. Each changes the parameter shapes, so old
checkpoints could not be loaded even if you had them:

| | published | now (default) |
|---|---|---|
| text → decoder | **dropped on the floor** (`des_rep` never read) | concatenated / memory token |
| latent encoder input | `[ab, ag]` — reads the antibody being designed | `[ag, des]` |
| posterior | `q(z \| c)` — target sequence never enters | `q(z \| x, c)` + learned `p(z \| c)` |
| reparam noise | `eps ~ U[0,1)` | `eps ~ N(0, I)` |
| condition → decoder | `Linear(1856 → 131072)`, ~243M params | one memory token per modality, ~1M |
| teacher forcing | forced on at inference | 0.0 in eval |
| decoder `target_ids` | received the **masked** sequence | receives the true sequence |

Every one of these is reachable from config, so the published architecture can
still be run: `./run_variant.sh paper`. That is the only honest basis for a
before/after comparison — same data, same split, same hardware, same seeds,
only the architecture differing.

## 4. Nothing was deterministic

`seed_everything(cfg.seed, workers=True)` is called, but `Trainer` is never
given `deterministic=True`, training is DDP across 2 GPUs with
`accumulate_grad_batches: 2` and `bf16-mixed`, and the published runs used a
`random` train/val split where the default is now `antigen`-grouped. Even
byte-identical code on identical hardware would not land on `val_loss=1.14`.

**Treat every published figure as unreproducible and re-measure everything
under one protocol. Run ≥3 seeds per variant and report the spread.**

---

## Also: the test set overlaps the training set

81.3% of `pdb_desc/new_test.csv` rows (873/1074) have their exact heavy+light
pair in `new_train.csv`; 75.0% (577/769) for `with_chain_desc`. 588 of 780
unique `(H, L)` test pairs appear in train. **Every recovery number measured on
this split — published or new — is inflated**, and the inflation is not
constant across variants, so it can reorder them. An identity-clustered
re-split is a prerequisite for any number that goes in a paper. It is not in
these scripts; it is the next piece of work.

---

## Order of operations

```bash
# 0. Does this machine have what it needs?  (read-only, instant)
./scripts/repro/preflight.sh

# 1. Do the patches work?  (CPU, ~30 s — ALWAYS run before queuing a job)
python scripts/repro/smoke_test.py --config configs/training_pdb_optimized.yaml
python scripts/repro/smoke_test.py --config configs/training_pdb_optimized.yaml \
    --override model.posterior=condition_only \
               model.decoder.conditioning=flat_projection \
               model.latent_eps=uniform

# 2. One short run end to end, to catch data/path problems cheaply
EPOCHS=2 ./scripts/repro/run_variant.sh fixed pdb 0

# 3. The real runs. ~12 h each on 2x A100 at 300 epochs.
for seed in 0 1 2; do
  ./scripts/repro/run_variant.sh paper        pdb $seed   # published architecture
  ./scripts/repro/run_variant.sh fixed        pdb $seed   # all three fixes
  ./scripts/repro/run_variant.sh no-text      pdb $seed   # ablation 1
  ./scripts/repro/run_variant.sh shuffle-text pdb $seed   # ablation 2
done

# 4. Design the test set with each
./scripts/repro/run_inference.sh runs/paper_pdb_seed0 pdb heavy
./scripts/repro/run_inference.sh runs/fixed_pdb_seed0 pdb heavy

# 5. Paired comparison
python scripts/repro/compare.py --baseline paper \
    paper=runs/paper_pdb_seed0/inference/results_heavy.csv \
    fixed=runs/fixed_pdb_seed0/inference/results_heavy.csv \
    no-text=runs/no-text_pdb_seed0/inference/results_heavy.csv \
    shuffle-text=runs/shuffle-text_pdb_seed0/inference/results_heavy.csv

# 6. Affinity path (only if you need the 10% headline)
./scripts/repro/oracle_embeddings.sh
python scripts/train_predictor.py
```

### Variants

| variant | what it is |
|---|---|
| `paper` | published architecture: `q(z\|c)`, flat projection, uniform eps, text dead |
| `paper-text` | published architecture **but** text wired to the decoder — isolates the dead-conditioning bug alone |
| `fixed` | all three patches |
| `no-text` | `fixed` with `latent_condition=[ag]` |
| `zero-text` | `fixed` with a zero description vector — tests "is text present" |
| `shuffle-text` | `fixed` with another item's description — tests "is *this* text used" |
| `text-only` | `fixed` with `latent_condition=[des]` |

`zero-text` vs `shuffle-text` is the pair that matters. If `fixed` beats
`zero-text` but ties `shuffle-text`, the model is using the *presence* of a
description, not its content, and the text-conditioning claim does not hold.

### Known issues not fixed here

- `scripts/optimize.py:` initial elites are sorted `reverse=True` while later
  generations sort ascending. Lower ΔG is better, so one of the two is
  backwards. This is in the directed-evolution loop that produced the 10%
  figure — resolve it before re-running that path.
- `tests/structure_error.py` reports ABodyBuilder2's own predicted-error
  estimate from the B-factor column, not an RMSD against a reference. The
  "RMSPE < 1.0 Å" claim is a folding-confidence number, and is not comparable
  to any baseline's `loop_rmsd`.
