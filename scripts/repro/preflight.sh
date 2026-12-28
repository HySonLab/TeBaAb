#!/usr/bin/env bash
# Reports whether this checkout can reproduce anything, BEFORE you burn GPU hours.
# Read-only: touches nothing.
set -uo pipefail
cd "$(dirname "$0")/../.." || exit 1
REPO="$PWD"

ok()   { printf '  \033[0;32mOK\033[0m    %s\n' "$*"; }
bad()  { printf '  \033[0;31mMISS\033[0m  %s\n' "$*"; FAIL=$((FAIL+1)); }
warn() { printf '  \033[1;33mWARN\033[0m  %s\n' "$*"; }
hdr()  { printf '\n\033[1m== %s\033[0m\n' "$*"; }
FAIL=0

hdr "repo"
echo "  $REPO"
echo "  branch $(git rev-parse --abbrev-ref HEAD 2>/dev/null)  commit $(git rev-parse --short HEAD 2>/dev/null)"
[ -n "$(git status --porcelain 2>/dev/null)" ] && warn "working tree dirty - record the diff with your results"

hdr "python / cuda"
python -c 'import sys; print("  python", sys.version.split()[0])' || bad "python"
python - <<'PY' 2>/dev/null || bad "torch"
import torch
print("  torch", torch.__version__, "| cuda", torch.cuda.is_available(),
      "| devices", torch.cuda.device_count())
for i in range(torch.cuda.device_count()):
    p = torch.cuda.get_device_properties(i)
    print(f"    [{i}] {p.name}  {p.total_memory/1e9:.0f} GB")
PY
for m in pytorch_lightning hydra omegaconf pandas numpy rootutils sklearn scipy; do
  python -c "import $m" 2>/dev/null && ok "import $m" || bad "import $m"
done

hdr "MLM training data (committed)"
for v in pdb_desc with_chain_desc full_desc_w_chain_desc; do
  d="datasets/abdes/$v"
  [ -d "$d" ] || { bad "$d"; continue; }
  n=0
  for f in emb/train_antigen.pkl emb/train_description.pkl emb/test_antigen.pkl emb/test_description.pkl; do
    [ -s "$d/$f" ] && n=$((n+1))
  done
  csv=$(ls "$d"/new_train.csv "$d"/*train*.csv 2>/dev/null | head -1)
  if [ "$n" -eq 4 ] && [ -n "$csv" ]; then
    # Record count, not `wc -l`. Description fields contain embedded newlines,
    # so physical lines overcount badly: pdb_desc/new_train.csv is 9165 lines
    # and 6915 records.
    rows=$(python -c "
import csv,sys; csv.field_size_limit(10**7)
print(sum(1 for _ in csv.DictReader(open(sys.argv[1], encoding='utf-8', newline=''))))
" "$csv" 2>/dev/null || echo "?")
    ok "$v  ($n/4 embeddings, $rows records in $(basename "$csv"))"
  else
    bad "$v  ($n/4 embeddings)"
  fi
done

hdr "affinity oracle (paper's 10% headline depends on this)"
[ -s datasets/affinity/train.csv ] \
  && ok "datasets/affinity/train.csv ($(( $(wc -l < datasets/affinity/train.csv) - 1 )) pairs)" \
  || bad "datasets/affinity/train.csv"
for f in datasets/affinity/train_antibody.pkl datasets/affinity/train_antigen.pkl; do
  [ -s "$f" ] && ok "$f" || bad "$f  -> run ./scripts/repro/oracle_embeddings.sh"
done

hdr "published checkpoints"
found=$(find . -name '*.ckpt' -not -path './.git/*' 2>/dev/null | wc -l)
if [ "$found" -eq 0 ]; then
  bad "no .ckpt anywhere in the checkout"
  echo "        The paper's checkpoints were never committed. 'cmds' points at"
  echo "        /home/huyhoang/.../outputs/2026-06-10/... on the original machine."
  echo "        => Published numbers can only be re-derived by RETRAINING, and"
  echo "           retraining is seed- and hardware-dependent (see README.md)."
else
  ok "$found checkpoint(s) found"
  find . -name '*.ckpt' -not -path './.git/*' -printf '        %p\n' 2>/dev/null | head
fi

hdr "encoder weights for re-extracting embeddings"
for v in HF_HOME TRANSFORMERS_CACHE ESMC_CACHE SCIBERT_CACHE IGBERT_CACHE; do
  [ -n "${!v:-}" ] && ok "$v=${!v}" || warn "$v unset (only needed to re-extract embeddings)"
done

hdr "verdict"
if [ "$FAIL" -eq 0 ]; then
  echo "  Everything needed is present."
else
  echo "  $FAIL blocking item(s) above. See scripts/repro/README.md."
fi
exit 0
