#!/usr/bin/env bash
# Antigen-conditioned CDR-H3 redesign: TeBaAb plus the text controls, written
# as antibody_bench Design records so harvest pools them with the other
# baselines.
#
#   ./scripts/repro/run_cdrh3_bench.sh <run_dir> [dataset]
#
# <run_dir> is a directory from run_variant.sh (it needs resolved_config.yaml
# and checkpoints_mlm/).
#
# Env:
#   AB_RUNS    where antibody_bench keeps runs/<Baseline>/   (default: <repo>/runs/bench)
#   MODES      description modes to run  (default: "real zero shuffle")
#   SAMPLES    designs per item          (default: 1)
#   LIMIT      cap the test set          (default: all)
#   DATA_ROOT  datasets/abdes location
set -euo pipefail
cd "$(dirname "$0")/../.." || exit 1
REPO="$PWD"

RUN_DIR="${1:?usage: run_cdrh3_bench.sh <run_dir> [dataset]}"
DATASET="${2:-pdb}"
case "$DATASET" in
  # See run_variant.sh: 'both' is full_desc_w_chain_desc and 'swiss' is
  # with_chain_desc, matching what each config's embedding paths point at.
  pdb) SUBDIR=pdb_desc ;; both) SUBDIR=full_desc_w_chain_desc ;;
  swiss) SUBDIR=with_chain_desc ;;
  *) echo "dataset must be pdb|both|swiss" >&2; exit 2 ;;
esac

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

CONFIG="$RUN_DIR/resolved_config.yaml"
[ -f "$CONFIG" ] || { echo "no $CONFIG - was this run made by run_variant.sh?" >&2; exit 2; }

CKPT="${CKPT:-}"
if [ -z "$CKPT" ]; then
  CKPT=$(find "$RUN_DIR" -name 'checkpoint-*.ckpt' 2>/dev/null \
         | sed 's/.*val_loss=\([0-9.]*\)\.ckpt/\1 &/' | sort -n | head -1 | cut -d' ' -f2-)
  [ -z "$CKPT" ] && CKPT=$(find "$RUN_DIR" -name 'last.ckpt' | head -1)
fi
[ -n "$CKPT" ] && [ -f "$CKPT" ] || { echo "no checkpoint under $RUN_DIR" >&2; exit 2; }

read -r -a MODES <<< "${MODES:-real zero shuffle}"
SAMPLES="${SAMPLES:-1}"
OUTROOT="$RUN_DIR/cdrh3"
mkdir -p "$OUTROOT"

# ANARCI decides which window is called CDR-H3. Without it the script falls back
# to a regex, and a regex window is not the baselines' window, so the recovery
# figures would not be comparable. Check once, loudly, before spending the GPU.
python - <<'PY'
import sys
sys.path.insert(0, ".")
from src.utils.cdr import available_methods
m = available_methods()
print("CDR methods:", m)
if not (m["abnumber"] or m["anarci"]):
    print("\nWARNING: neither abnumber nor anarci is importable. design_cdrh3.py will"
          "\nrefuse to run unless you pass --allow-motif-cdr, and a motif window is NOT"
          "\ncomparable with the baselines' ANARCI windows. Install them with:"
          "\n    conda install -c bioconda anarci abnumber\n")
PY

for mode in "${MODES[@]}"; do
  out="$OUTROOT/$mode"
  echo
  echo "== CDR-H3 design, description_mode=$mode"
  python scripts/experiments/design_cdrh3.py \
    --config "$CONFIG" --checkpoint "$CKPT" \
    --test-csv "$TEST_CSV" \
    --antigen-pkl "$D/emb/test_antigen.pkl" \
    --description-pkl "$D/emb/test_description.pkl" \
    --out "$out" --samples "$SAMPLES" --greedy \
    --description-mode "$mode" --bench-csv \
    ${LIMIT:+--limit "$LIMIT"} ${ALLOW_MOTIF:+--allow-motif-cdr} \
    2>&1 | tee "$OUTROOT/design_${mode}.log"
done

# Place the 'real' designs where antibody_bench's harvest looks for them.
AB_RUNS="${AB_RUNS:-$REPO/runs/bench}"
mkdir -p "$AB_RUNS/TeBaAb/structures"
if [ -s "$OUTROOT/real.designs.csv" ]; then
  cp "$OUTROOT/real.designs.csv" "$AB_RUNS/TeBaAb/designs.csv"
  python - "$OUTROOT/real.meta.json" "$AB_RUNS/TeBaAb/meta.json" <<'PY'
import json, sys
src = json.load(open(sys.argv[1]))
json.dump({
    "baseline": "TeBaAb",
    "task": "text + antigen conditioned CDR-H3 redesign (sequence only)",
    "structure_kind": "none", "rmsd_sense": None,
    "n_designs": src.get("n_designs"), "n_structures": 0,
    # Recorded so the comparison cannot be read as a like-for-like win: TeBaAb
    # sees a natural-language description of the antibody and the other
    # baselines do not.
    "conditioning_note": "conditioned on a text description of the antibody, which "
                         "no other baseline receives; report the shuffle control "
                         "alongside any recovery figure",
    "source": src,
}, open(sys.argv[2], "w"), indent=2)
print(f"meta -> {sys.argv[2]}")
PY
  echo "designs -> $AB_RUNS/TeBaAb/designs.csv"
fi

echo
echo "== recovery by description mode"
python - "$OUTROOT" <<'PY'
import sys, glob, os
import pandas as pd
root = sys.argv[1]
rows = []
for p in sorted(glob.glob(os.path.join(root, "*.csv"))):
    if p.endswith(".designs.csv"):
        continue
    df = pd.read_csv(p)
    if "aar" not in df or "description_mode" not in df:
        continue
    rows.append({
        "mode": df["description_mode"].iloc[0],
        "n": len(df),
        "aar_mean": df["aar"].mean(),
        "aar_median": df["aar"].median(),
        "h3_len_median": df["h3_len"].median(),
    })
if rows:
    t = pd.DataFrame(rows).set_index("mode")
    print(t.to_string(float_format=lambda v: f"{v:.4f}"))
    print("\nrandom CDR-H3 recovery is 5.0%.")
    if "real" in t.index and "shuffle" in t.index:
        d = t.loc["real", "aar_mean"] - t.loc["shuffle", "aar_mean"]
        print(f"real - shuffle = {d:+.1%}")
        if abs(d) < 0.01:
            print("A gap this small means the model is not using the description's"
                  "\ncontent. Do not report text conditioning as a contribution.")
PY

cat <<EOF

Pool with the other baselines:
  AB_RUNS=$AB_RUNS python -c "import antibody_bench as b; print(b.compare())"
  (from antibody_baselines/)

TeBaAb contributes sequences only, so every structural column stays empty.
Absent is not zero: the comparison reports it as absent.
EOF
