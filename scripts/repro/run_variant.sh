#!/usr/bin/env bash
# Train one architecture variant. Runs anywhere with a GPU - it overrides the
# /local/$USER/$SLURM_JOB_ID data paths the *_optimized configs use on SLURM.
#
#   ./scripts/repro/run_variant.sh <variant> [dataset] [seed]
#
#   variant  paper      | published architecture: q(z|c), flat projection,
#                         uniform eps, text never reaches the decoder
#            paper-text | published architecture WITH text wired to the decoder
#                         (isolates the dead-conditioning bug on its own)
#            fixed      | all three patches: CVAE posterior, memory tokens,
#                         Gaussian eps
#            no-text    | fixed, latent_condition=[ag]            (ablation 1)
#            zero-text  | fixed, description_mode=zero            (ablation 2a)
#            shuffle-text | fixed, description_mode=shuffle       (ablation 2b)
#            text-only  | fixed, latent_condition=[des]           (ablation 4)
#
#            cdrh3              | fixed, but the design region is CDR-H3 instead
#                                 of a whole chain. This is the task the
#                                 comparison baselines run.
#            cdrh3-no-text      | cdrh3 with latent_condition=[ag]
#            cdrh3-shuffle-text | cdrh3 with another item's description
#
#   dataset  pdb | both | swiss          (default: pdb)
#   seed     integer                     (default: 0)
#
# Env:
#   DATA_ROOT   where datasets/abdes lives (default: <repo>/datasets/abdes)
#   GPUS        number of GPUs            (default: all visible)
#   EPOCHS      max_epochs override       (default: config value)
#   OUT         output root               (default: <repo>/runs)
set -euo pipefail
cd "$(dirname "$0")/../.." || exit 1
REPO="$PWD"

VARIANT="${1:?usage: run_variant.sh <variant> [dataset] [seed]}"
DATASET="${2:-pdb}"
SEED="${3:-0}"

# Matches the folder each config's embedding paths point at - which is NOT what
# the names suggest: training_both_optimized.yaml reads full_desc_w_chain_desc
# and training_swiss_optimized.yaml reads with_chain_desc. Verify with:
#   grep ag_embedding_path configs/training_<ds>_optimized.yaml
case "$DATASET" in
  pdb)   SUBDIR=pdb_desc ;;
  both)  SUBDIR=full_desc_w_chain_desc ;;
  swiss) SUBDIR=with_chain_desc ;;
  *) echo "dataset must be pdb|both|swiss, got '$DATASET'" >&2; exit 2 ;;
esac

CONFIG_NAME="training_${DATASET}_optimized"
[ -f "configs/${CONFIG_NAME}.yaml" ] || { echo "no configs/${CONFIG_NAME}.yaml" >&2; exit 2; }

DATA_ROOT="${DATA_ROOT:-$REPO/datasets/abdes}"
D="$DATA_ROOT/$SUBDIR"
[ -d "$D" ] || { echo "no such data dir: $D  (set DATA_ROOT)" >&2; exit 2; }

# The three dataset variants do not agree on the train CSV filename.
#
# new_train.csv first, deliberately. pdb_desc also ships train.csv, which the
# config used to name - but the embeddings were extracted from new_train.csv, so
# on train.csv 260 rows have no antigen embedding (dropped) and 769 have no
# description embedding and would be served a ZERO VECTOR. A tenth of the run
# would be a no-text ablation with nothing failing. Check with:
#   python scripts/repro/check_data.py <dataset>
TRAIN_CSV="${TRAIN_CSV:-}"
if [ -z "$TRAIN_CSV" ]; then
  for c in "$D/new_train.csv" "$D/full_desc_new_train.csv" "$D/train.csv"; do
    [ -f "$c" ] && { TRAIN_CSV="$c"; break; }
  done
fi
[ -n "$TRAIN_CSV" ] || { echo "no train CSV under $D" >&2; exit 2; }

# How much of the description column is actually populated. Embedding coverage
# does not answer this: SciBERT embeds the empty string too, so a dataset can
# report 100% coverage while most of its text is blank and every blank item
# shares one constant vector. with_chain_desc is 26% non-empty.
python - "$TRAIN_CSV" "$VARIANT" <<'PY' || exit 2
import csv, os, sys
csv.field_size_limit(10**7)
path, variant = sys.argv[1], sys.argv[2]
rows = list(csv.DictReader(open(path, encoding="utf-8", newline="")))
if not rows or "description" not in rows[0]:
    print(f"NOTE: {path} has no 'description' column")
    sys.exit(0)
texts = [(r.get("description") or "").strip() for r in rows]
blank = sum(1 for t in texts if not t)
pct = 100.0 * (len(texts) - blank) / len(texts)
print(f"descriptions: {len(texts) - blank}/{len(texts)} non-empty ({pct:.0f}%), "
      f"mean {sum(map(len, texts)) / len(texts):.0f} chars")

# A variant that deliberately removes text does not care how blank the column is.
needs_text = variant not in ("no-text", "cdrh3-no-text", "paper")
if pct >= 50 or not needs_text or os.environ.get("ALLOW_BLANK_TEXT"):
    sys.exit(0)
sys.exit(
    f"\n{100 - pct:.0f}% of descriptions in\n  {path}\nare EMPTY. Every blank item "
    f"receives the SAME embedding - SciBERT's encoding of the empty string - so "
    f"this run is largely a no-text ablation while every coverage check reports "
    f"100%.\n\n"
    f"Populated alternatives: pdb (pdb_desc/new_train.csv) and both "
    f"(full_desc_w_chain_desc/full_desc_new_train.csv) are 100% non-empty.\n"
    f"To proceed deliberately: ALLOW_BLANK_TEXT=1 ./scripts/repro/run_variant.sh ..."
)
PY

GPUS="${GPUS:-$(python -c 'import torch;print(max(torch.cuda.device_count(),1))')}"
STRATEGY=ddp; [ "$GPUS" -le 1 ] && STRATEGY=auto
OUT="${OUT:-$REPO/runs}/${VARIANT}_${DATASET}_seed${SEED}"
mkdir -p "$OUT"

# ---- per-variant model overrides -------------------------------------------
# Defaults are the fixed architecture; each case below names only what differs.
OV=(
  "model.posterior=sequence"
  "model.latent_eps=gaussian"
  "model.decoder.conditioning=memory_tokens"
  "model.latent_condition=[ag,des]"
  "model.use_des_condition=true"
  "data.description_mode=real"
  "model.mask_strategy=both"
)
set_ov () { local k="$1" v="$2" i; for i in "${!OV[@]}"; do
  [[ "${OV[$i]}" == "$k="* ]] && { OV[$i]="$k=$v"; return; }; done; OV+=("$k=$v"); }

# EXTRA is an escape hatch for ad-hoc Hydra overrides, so a one-off diagnostic
# does not need an edit to this file:
#   EXTRA="model.decoder.teacher_forcing_ratio=0.0 model.expected_kl=5"
# Applied AFTER the per-variant cases below, so it wins. Hydra runs in struct
# mode: a key absent from the yaml is rejected, which is the intended guard
# against typos here.
read -r -a EXTRA_OV <<< "${EXTRA:-}"

case "$VARIANT" in
  paper)
    set_ov model.posterior condition_only
    set_ov model.latent_eps uniform
    set_ov model.decoder.conditioning flat_projection
    set_ov model.latent_condition '[ag]'      # the published decoder dropped des
    set_ov model.use_des_condition false
    ;;
  paper-text)
    set_ov model.posterior condition_only
    set_ov model.latent_eps uniform
    set_ov model.decoder.conditioning flat_projection
    ;;
  fixed) ;;
  no-text)
    set_ov model.latent_condition '[ag]'
    set_ov model.use_des_condition false
    ;;
  zero-text)    set_ov data.description_mode zero ;;
  shuffle-text) set_ov data.description_mode shuffle ;;
  text-only)    set_ov model.latent_condition '[des]' ;;
  cdrh3)        set_ov model.mask_strategy cdrh3 ;;
  cdrh3-no-text)
    set_ov model.mask_strategy cdrh3
    set_ov model.latent_condition '[ag]'
    set_ov model.use_des_condition false
    ;;
  cdrh3-shuffle-text)
    set_ov model.mask_strategy cdrh3
    set_ov data.description_mode shuffle
    ;;
  *) echo "unknown variant '$VARIANT'" >&2; exit 2 ;;
esac

ARGS=(
  --config-path "$REPO/configs" --config-name "$CONFIG_NAME"
  "seed=$SEED"
  "data.ab_embedding_path=$D/emb/train_antibody.pkl"
  "data.ag_embedding_path=$D/emb/train_antigen.pkl"
  "data.ab_description_embedding_path=$D/emb/train_description.pkl"
  "data.abset_path=$TRAIN_CSV"
  "data.description_seed=$SEED"
  "trainer.gpus=$GPUS"
  "trainer.strategy=$STRATEGY"
  "trainer.model_output_dir=$OUT"
  "hydra.run.dir=$OUT/hydra"
)
[ -n "${EPOCHS:-}" ] && ARGS+=("trainer.max_epochs=$EPOCHS")
for o in "${OV[@]}"; do ARGS+=("$o"); done

# mask_strategy=cdrh3 needs ANARCI. The dataset raises at construction without
# it, but that happens after Hydra has set up an output directory and, on SLURM,
# after the job has been scheduled - so check here, before any of that.
case "$VARIANT" in
  cdrh3*)
    if ! python - <<'PY'
import sys
sys.path.insert(0, ".")
from src.utils.cdr import available_methods
m = available_methods()
print("CDR methods:", m)
sys.exit(0 if (m["abnumber"] or m["anarci"]) else 1)
PY
    then
      if [ -n "${ALLOW_MOTIF:-}" ]; then
        set_ov data.allow_motif_cdr true
        echo
        echo "ALLOW_MOTIF is set: training on REGEX CDR windows." >&2
        echo "  Those are internally consistent, so comparisons BETWEEN this run" >&2
        echo "  and another regex run are valid. They are not the comparison" >&2
        echo "  baselines' windows, so an absolute CDR-H3 recovery figure from" >&2
        echo "  this run is not comparable with theirs." >&2
        echo
      else
        cat >&2 <<'MSG'

mask_strategy=cdrh3 needs ANARCI to assign CDR windows:
    conda install -c bioconda -c conda-forge abnumber

The regex fallback annotates ~99% of chains with a sane length distribution, and
is internally consistent, so the real/zero/shuffle comparisons would still hold.
It is not the window the comparison baselines use, so an absolute CDR-H3
recovery figure measured on it is not comparable with theirs.

To proceed on regex windows anyway:
    ALLOW_MOTIF=1 ./scripts/repro/run_variant.sh VARIANT DATASET SEED
MSG
        exit 2
      fi
    fi
    ;;
esac

for _kv in ${EXTRA_OV[@]+"${EXTRA_OV[@]}"}; do
  case "$_kv" in
    *=*) set_ov "${_kv%%=*}" "${_kv#*=}" ;;
    *) echo "ERROR: EXTRA entry '$_kv' is not key=value" >&2; exit 2 ;;
  esac
done

{
  echo "variant:   $VARIANT"
  echo "dataset:   $DATASET ($SUBDIR)"
  echo "train_csv: $TRAIN_CSV"
  echo "seed:      $SEED"
  echo "gpus:      $GPUS ($STRATEGY)"
  echo "commit:    $(git rev-parse HEAD 2>/dev/null)"
  echo "dirty:     $([ -n "$(git status --porcelain)" ] && echo yes || echo no)"
  echo "overrides:"; printf '  %s\n' "${OV[@]}"
  if [ -n "${EXTRA:-}" ]; then echo "EXTRA:     $EXTRA"; fi
} | tee "$OUT/run_manifest.txt"

# MaskedLanguageCVAE does not call save_hyperparameters(), so the checkpoint
# stores no architecture config: load_from_checkpoint rebuilds the modules from
# whatever yaml you hand it, and a mismatch in posterior / latent_eps /
# conditioning / latent_condition / max_ab_seq_len is a state_dict error at
# best and silently wrong shapes at worst. Freeze the resolved config here so
# run_inference.sh can reuse the exact one this run trained with.
python - "$CONFIG_NAME" "$OUT/resolved_config.yaml" "${OV[@]}" <<'PY'
import sys
from omegaconf import OmegaConf
cfg = OmegaConf.load(f"configs/{sys.argv[1]}.yaml")
if len(sys.argv) > 3:
    cfg = OmegaConf.merge(cfg, OmegaConf.from_dotlist(sys.argv[3:]))
OmegaConf.save(cfg, sys.argv[2])
print(f"froze resolved config -> {sys.argv[2]}")
PY

echo
echo ">>> python scripts/train_mlm.py ${ARGS[*]}"
echo
exec python scripts/train_mlm.py "${ARGS[@]}" 2>&1 | tee -a "$OUT/train.log"
