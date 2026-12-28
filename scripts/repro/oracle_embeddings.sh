#!/usr/bin/env bash
# Rebuilds the affinity-oracle embeddings, which are NOT in the repo.
#
# datasets/affinity/ ships only train.csv (411 pairs). train_predictor.py wants
# train_antibody.pkl and train_antigen.pkl next to it. Without them the oracle
# cannot be trained, and without the oracle the paper's headline result - "10%
# improved predicted binding affinity" - cannot be recomputed at all, because
# that number IS the oracle's output.
#
# Needs the encoder weights:
#   ESMC_CACHE    esmc_300m_2024_12_v0.pth   (antigen, 960-d)
#   IGBERT_CACHE  Exscientia/IgBert          (antibody, 1024-d)
#   SCIBERT_CACHE allenai/scibert_scivocab_uncased
# Download with:
#   hf download biohub/esmc-300m-2024-12 --local-dir hf_models/esmc-300
#   hf download Exscientia/IgBert         --local-dir hf_models/igbert
#   hf download allenai/scibert_scivocab_uncased --local-dir hf_models/scibert
set -euo pipefail
cd "$(dirname "$0")/../.." || exit 1
REPO="$PWD"

: "${ESMC_CACHE:=$REPO/hf_models/esmc-300/data/weights/esmc_300m_2024_12_v0.pth}"
: "${IGBERT_CACHE:=$REPO/hf_models/igbert}"
: "${SCIBERT_CACHE:=$REPO/hf_models/scibert}"
DEVICE="${DEVICE:-cuda:0}"

for p in "$ESMC_CACHE" "$IGBERT_CACHE" "$SCIBERT_CACHE"; do
  [ -e "$p" ] || { echo "missing encoder weights: $p" >&2; exit 2; }
done
[ -s datasets/affinity/train.csv ] || { echo "missing datasets/affinity/train.csv" >&2; exit 2; }

cd datasets
for MOD in antibody antigen; do
  echo ">>> $MOD"
  python extract_embedding.py \
    --input_csv ./affinity/train.csv \
    --output_dir ./affinity \
    --output_prefix train \
    --modality "$MOD" \
    --embedding_type pooler \
    --device "$DEVICE" \
    --esmc_cache "$ESMC_CACHE" \
    --igbert_cache "$IGBERT_CACHE" \
    --scibert_cache "$SCIBERT_CACHE"
done

cd "$REPO"
python - <<'PY'
import pickle, pandas as pd
df = pd.read_csv("datasets/affinity/train.csv")
ab = pickle.load(open("datasets/affinity/train_antibody.pkl", "rb"))
ag = pickle.load(open("datasets/affinity/train_antigen.pkl", "rb"))
hit = sum(1 for _, r in df.iterrows()
          if (r.heavy_chain, r.light_chain) in ab and r.antigen in ag)
print(f"\n{hit}/{len(df)} affinity rows have both embeddings")
if hit < len(df):
    print("  rows without both will be dropped by CLIPDataset -- note the")
    print("  effective n when you report the oracle's correlation.")
PY
echo
echo "Next: python scripts/train_predictor.py   (writes checkpoints/affinity_predictor/)"
