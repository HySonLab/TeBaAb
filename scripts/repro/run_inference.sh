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
# The test CSV is chosen per folder, to match the file the description
# embeddings were extracted from (see `cmds`). Order matters twice over:
#
#  * pdb_desc also ships a 20-row test.csv, which is a sample. Picking it
#    would evaluate on 20 items and report a mean whose interval covers
#    anything.
#  * full_desc_w_chain_desc ships BOTH full_desc_new_test.csv (populated
#    descriptions, mean 645 chars) and a new_test.csv copied from
#    with_chain_desc whose description column is 73% EMPTY. Both report 100%
#    embedding coverage, because SciBERT embeds the empty string too, so the
#    wrong one fails silently.
TEST_CSV="${TEST_CSV:-}"
if [ -z "$TEST_CSV" ]; then
  case "$SUBDIR" in
    full_desc_w_chain_desc) order="full_desc_new_test.csv new_test.csv" ;;
    *)                      order="new_test.csv test.csv" ;;
  esac
  for c in $order; do
    [ -f "$D/$c" ] && { TEST_CSV="$D/$c"; break; }
  done
fi

# Report how much of the description column is actually populated. A dataset
# that is mostly blank cannot support a text-conditioning claim, and nothing
# downstream will tell you.
if [ -n "$TEST_CSV" ]; then
  python - "$TEST_CSV" <<'PY' || true
import csv, sys
csv.field_size_limit(10**7)
rows = list(csv.DictReader(open(sys.argv[1], encoding="utf-8", newline="")))
if rows and "description" in rows[0]:
    t = [(r.get("description") or "").strip() for r in rows]
    blank = sum(1 for x in t if not x)
    print(f"test descriptions: {len(t)-blank}/{len(t)} non-empty "
          f"(mean {sum(map(len,t))/max(len(t),1):.0f} chars)")
    if blank > len(t) // 2:
        print(f"  WARNING: {100*blank/len(t):.0f}% are EMPTY. They share one constant"
              f" embedding;\n  this evaluation is largely text-free.")
PY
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
