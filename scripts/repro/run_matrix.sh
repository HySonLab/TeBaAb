#!/usr/bin/env bash
# The whole text-conditioning experiment, end to end. Resumable: a variant whose
# run directory already holds a checkpoint is skipped.
#
#   ./scripts/repro/run_matrix.sh [dataset] [seeds...]
#
# Default: pdb, seeds 0 1 2. At 300 epochs each run is ~12 h on 2x A100, so the
# default matrix (4 variants x 3 seeds) is ~6 GPU-days. Use EPOCHS to shorten it
# while you are still checking the pipeline.
#
# Env: DATA_ROOT, GPUS, EPOCHS, OUT, VARIANTS, CHAIN
set -euo pipefail
cd "$(dirname "$0")/../.." || exit 1
REPO="$PWD"

DATASET="${1:-pdb}"; shift || true
SEEDS=("$@"); [ ${#SEEDS[@]} -eq 0 ] && SEEDS=(0 1 2)
OUT="${OUT:-$REPO/runs}"
CHAIN="${CHAIN:-heavy}"

# fixed vs no-text answers "does text help at all".
# zero-text vs shuffle-text answers "does the CONTENT help, or only its presence".
# That second pair is the one that decides whether the claim holds.
read -r -a VARIANTS <<< "${VARIANTS:-fixed no-text zero-text shuffle-text}"

echo "dataset:  $DATASET"
echo "variants: ${VARIANTS[*]}"
echo "seeds:    ${SEEDS[*]}"
echo "output:   $OUT"
echo

for seed in "${SEEDS[@]}"; do
  for v in "${VARIANTS[@]}"; do
    d="$OUT/${v}_${DATASET}_seed${seed}"
    if compgen -G "$d/checkpoints_mlm/*.ckpt" > /dev/null; then
      echo "== skip $v seed$seed (checkpoint present)"
      continue
    fi
    echo "== train $v seed$seed"
    OUT="$OUT" ./scripts/repro/run_variant.sh "$v" "$DATASET" "$seed"
  done
done

for seed in "${SEEDS[@]}"; do
  for v in "${VARIANTS[@]}"; do
    d="$OUT/${v}_${DATASET}_seed${seed}"
    r="$d/inference/results_${CHAIN}.csv"
    if [ -s "$r" ]; then echo "== skip inference $v seed$seed"; continue; fi
    compgen -G "$d/checkpoints_mlm/*.ckpt" > /dev/null || {
      echo "== no checkpoint for $v seed$seed, skipping inference" >&2; continue; }
    echo "== infer $v seed$seed"
    ./scripts/repro/run_inference.sh "$d" "$DATASET" "$CHAIN"
  done
done

echo
echo "================ whole-chain comparison, per seed ================"
for seed in "${SEEDS[@]}"; do
  args=()
  for v in "${VARIANTS[@]}"; do
    r="$OUT/${v}_${DATASET}_seed${seed}/inference/results_${CHAIN}.csv"
    [ -s "$r" ] && args+=("$v=$r")
  done
  if [ ${#args[@]} -lt 2 ]; then
    echo "seed $seed: fewer than two result files, nothing to compare"; continue
  fi
  echo
  echo "---- seed $seed ----"
  python scripts/repro/compare.py --baseline "${VARIANTS[0]}" "${args[@]}"
done

cat <<'EOF'

================================================================
A difference that does not hold the same sign across every seed
above is not a result. Report the spread, not the best seed.

Next, the two analyses an ablation cannot do:

  scripts/experiments/text_counterfactual.py   does swapping the
      description change the design? (the decisive test)
  scripts/experiments/attention_attribution.py how much decoder
      attention does the text token actually receive?

Commands in docs/EXPERIMENTS.md.
EOF
