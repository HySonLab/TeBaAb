#!/usr/bin/env bash
# Design one chain with a trained checkpoint.
#
#   ./scripts/repro/run_inference.sh <run_dir> [dataset] [chain]
#
# <run_dir> is a directory produced by run_variant.sh (it reads
# run_manifest.txt to pick the matching testing_* config), or any directory
# containing checkpoints_mlm/.
set -euo pipefail
cd "$(dirname "$0")/../.." || exit 1
REPO="$PWD"

RUN_DIR="${1:?usage: run_inference.sh <run_dir> [dataset] [chain]}"
DATASET="${2:-pdb}"
CHAIN="${3:-heavy}"

# See run_variant.sh: 'both' is full_desc_w_chain_desc and 'swiss' is
# with_chain_desc, matching what each config's embedding paths point at.
case "$DATASET" in
  pdb)   SUBDIR=pdb_desc ;;
  both)  SUBDIR=full_desc_w_chain_desc ;;
  swiss) SUBDIR=with_chain_desc ;;
  *) echo "dataset must be pdb|both|swiss" >&2; exit 2 ;;
esac

CKPT="${CKPT:-}"
if [ -z "$CKPT" ]; then
  # Prefer the best val_loss over last.ckpt: last.ckpt is whatever epoch the
  # job happened to stop on, which is not the model EarlyStopping selected.
  CKPT=$(find "$RUN_DIR" -name 'checkpoint-*.ckpt' 2>/dev/null \
         | sed 's/.*val_loss=\([0-9.]*\)\.ckpt/\1 &/' | sort -n | head -1 | cut -d' ' -f2-)
  [ -z "$CKPT" ] && CKPT=$(find "$RUN_DIR" -name 'last.ckpt' | head -1)
fi
[ -n "$CKPT" ] && [ -f "$CKPT" ] || { echo "no checkpoint under $RUN_DIR (set CKPT=)" >&2; exit 2; }

DATA_ROOT="${DATA_ROOT:-$REPO/datasets/abdes}"
D="$DATA_ROOT/$SUBDIR"
# new_test.csv first, deliberately. pdb_desc also ships a 20-row test.csv,
# which is a sample: picking it would silently evaluate on 20 items and report
# a mean with a confidence interval wide enough to cover anything.
TEST_CSV="${TEST_CSV:-}"
if [ -z "$TEST_CSV" ]; then
  for c in "$D/new_test.csv" "$D/full_desc_new_test.csv" "$D/test.csv"; do
    [ -f "$c" ] && { TEST_CSV="$c"; break; }
  done
fi
[ -n "$TEST_CSV" ] || { echo "no test CSV under $D" >&2; exit 2; }
# Record count, not `wc -l`: description fields contain embedded newlines.
N_TEST=$(python -c "
import csv,sys; csv.field_size_limit(10**7)
print(sum(1 for _ in csv.DictReader(open(sys.argv[1], encoding='utf-8', newline=''))))
" "$TEST_CSV" 2>/dev/null || echo 0)
if [ "$N_TEST" -lt 100 ]; then
  echo "WARNING: $TEST_CSV has only $N_TEST rows - too few for a reportable" >&2
  echo "         number. Set TEST_CSV= to choose another file." >&2
fi

# The config must agree with the checkpoint on max_ab_seq_len,
# latent_condition, posterior, latent_eps and decoder.conditioning - all five
# determine the parameter shapes, and the checkpoint stores none of them
# (MaskedLanguageCVAE does not call save_hyperparameters()). run_variant.sh
# freezes the config it trained with, so prefer that over the generic
# testing_* yaml, which will not match any non-default variant.
CONFIG="${CONFIG:-}"
if [ -z "$CONFIG" ]; then
  if [ -f "$RUN_DIR/resolved_config.yaml" ]; then
    CONFIG="$RUN_DIR/resolved_config.yaml"
  else
    CONFIG="$REPO/configs/testing_${DATASET}_optimized.yaml"
    echo "WARNING: no resolved_config.yaml in $RUN_DIR; falling back to" >&2
    echo "         $CONFIG - this only matches a default 'fixed' run." >&2
  fi
fi
[ -f "$CONFIG" ] || { echo "no such config: $CONFIG" >&2; exit 2; }

OUT="$RUN_DIR/inference"
mkdir -p "$OUT"

echo "checkpoint: $CKPT"
echo "config:     $CONFIG"
echo "test csv:   $TEST_CSV"
echo "chain:      $CHAIN"
if [ -f "$RUN_DIR/run_manifest.txt" ]; then
  echo "--- training manifest ---"; cat "$RUN_DIR/run_manifest.txt"
  echo "-------------------------"
fi
echo

exec python scripts/inference_mlm.py \
  --config "$CONFIG" \
  --checkpoint "$CKPT" \
  --test_csv "$TEST_CSV" \
  --antigen_pkl "$D/emb/test_antigen.pkl" \
  --description_pkl "$D/emb/test_description.pkl" \
  --chain "$CHAIN" \
  --output "$OUT/results_${CHAIN}.csv" 2>&1 | tee "$OUT/inference_${CHAIN}.log"
