#!/usr/bin/env python3
"""
How much decoder attention each conditioning modality receives.

With `decoder.conditioning: memory_tokens` the cross-attention memory is one
token per modality, in the order `model.seqDecoder.memory_keys`. So the
attention weight on token k IS the weight the decoder put on modality k, with
no attribution method in between. This is direct evidence about text use that
no ablation can give: an ablation tells you the loss changes when text is
removed, this tells you where the model looked.

It does NOT work with `flat_projection`, where the memory is 256 positional
slots carrying all modalities mixed together. The script says so and exits.

Reported per modality:
  mean weight       averaged over heads, layers, decoding steps and items
  by layer          whether conditioning is read early or late
  inside vs outside the designed span   text should matter more inside it

Usage:
  python scripts/experiments/attention_attribution.py \
      --config runs/fixed_pdb_seed0/resolved_config.yaml \
      --checkpoint runs/fixed_pdb_seed0/checkpoints_mlm/checkpoint-*.ckpt \
      --test-csv datasets/abdes/pdb_desc/test.csv \
      --antigen-pkl datasets/abdes/pdb_desc/emb/test_antigen.pkl \
      --description-pkl datasets/abdes/pdb_desc/emb/test_description.pkl \
      --limit 50 --out runs/fixed_pdb_seed0/attention.csv
"""
from __future__ import annotations

import argparse
import os
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

from omegaconf import OmegaConf                                      # noqa: E402
from src.models.modules.cvae_mlm import MaskedLanguageCVAE           # noqa: E402
from src.utils.constants import convert_seqs2ids, get_token2id       # noqa: E402
from src.utils.cdr import cdr_h3, CDRError                           # noqa: E402

CHAIN_SEPARATOR = "|"


class AttentionRecorder:
    """
    Captures cross-attention weights from every decoder layer.

    PyTorch's TransformerDecoderLayer calls multihead_attn with
    need_weights=False, so the weights are never materialised. This wraps each
    layer's cross-attention module to force need_weights=True and stash the
    result. It is a wrapper rather than a forward hook because the weights are a
    return value that the hook signature does not expose.
    """

    def __init__(self, transformer_decoder: nn.TransformerDecoder):
        self.layers = list(transformer_decoder.layers)
        self.captured: list[torch.Tensor] = []
        self._originals = []

    def __enter__(self):
        for layer in self.layers:
            mha = layer.multihead_attn
            original = mha.forward
            self._originals.append((mha, original))

            def wrapped(*a, _orig=original, **kw):
                kw["need_weights"] = True
                kw["average_attn_weights"] = True
                out, weights = _orig(*a, **kw)
                if weights is not None:
                    # [batch, tgt_len, mem_len] -> keep the last query only:
                    # the decoder is called once per step with the whole prefix,
                    # so the final row is this step's attention.
                    self.captured.append(weights[:, -1, :].detach().float().cpu())
                return out, weights
            mha.forward = wrapped
        return self

    def __exit__(self, *exc):
        for mha, original in self._originals:
            mha.forward = original
        self._originals.clear()
        return False

    def stack(self, n_layers: int) -> np.ndarray:
        """-> [steps, layers, mem_len], in call order."""
        if not self.captured:
            return np.zeros((0, n_layers, 0))
        arr = torch.cat(self.captured, dim=0).numpy()   # [steps*layers, mem_len]
        steps = arr.shape[0] // n_layers
        return arr[:steps * n_layers].reshape(steps, n_layers, arr.shape[-1])


def load_pickle(p):
    with open(p, "rb") as fh:
        return pickle.load(fh)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--test-csv", required=True)
    ap.add_argument("--antigen-pkl", required=True)
    ap.add_argument("--description-pkl", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--limit", type=int, default=50)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--allow-motif-cdr", action="store_true")
    args = ap.parse_args()

    cfg = OmegaConf.load(args.config)
    model = MaskedLanguageCVAE.load_from_checkpoint(
        args.checkpoint, cfg=cfg, map_location=args.device).eval().to(args.device)

    dec = model.seqDecoder
    if getattr(dec, "conditioning", None) != "memory_tokens":
        raise SystemExit(
            f"this checkpoint uses decoder.conditioning="
            f"{getattr(dec, 'conditioning', '?')!r}. Per-modality attention is only "
            f"attributable under 'memory_tokens', where the memory is one token "
            f"per modality. Under 'flat_projection' the memory is "
            f"{dec.max_len} positional slots with every modality mixed into all of "
            f"them, and no weight can be assigned to a modality.\n"
            f"Retrain with decoder.conditioning: memory_tokens, or use the "
            f"ablations in scripts/repro/run_variant.sh instead."
        )
    keys = list(dec.memory_keys)
    print(f"memory tokens: {keys}")
    if "des" not in keys:
        raise SystemExit(
            f"this checkpoint does not condition on 'des' (memory_keys={keys}), "
            f"so there is no text attention to measure."
        )

    df = pd.read_csv(args.test_csv).head(args.limit)
    ag = load_pickle(args.antigen_pkl)
    des = load_pickle(args.description_pkl)
    t2i = get_token2id()
    max_len = cfg.model.max_ab_seq_len
    n_layers = len(dec.transformer_decoder.layers)

    rows = []
    for i, (_, r) in enumerate(df.iterrows()):
        heavy, light, antigen = r["heavy_chain"], r["light_chain"], r["antigen"]
        pdb_id = str(r["pdb_id"])
        if not isinstance(heavy, str) or not isinstance(light, str):
            continue
        if antigen not in ag or pdb_id not in des:
            continue
        try:
            lo, hi, _ = cdr_h3(heavy, allow_motif=args.allow_motif_cdr)
        except CDRError:
            continue

        full = heavy + CHAIN_SEPARATOR + light
        ids = torch.tensor(
            convert_seqs2ids([full], add_sos=True, add_eos=True, max_length=max_len)[0],
            dtype=torch.long).unsqueeze(0)
        start, end = lo + 1, hi + 1
        ids[0, start:end] = t2i["<mask>"]
        ids = ids.to(args.device)

        d_t = torch.as_tensor(np.asarray(des[pdb_id], dtype=np.float32)).reshape(1, -1).to(args.device)
        a_t = torch.as_tensor(np.asarray(ag[antigen], dtype=np.float32)).reshape(1, -1).to(args.device)

        with AttentionRecorder(dec.transformer_decoder) as rec:
            with torch.inference_mode():
                z, _, _, _, _ = model.encode_precomputed_emb(None, a_t, d_t)
                dec(z, d_t, a_t, target_ids=None, teacher_forcing_ratio=0.0,
                    context_ids=ids)
            att = rec.stack(n_layers)      # [steps, layers, mem_len]

        if att.size == 0 or att.shape[-1] != len(keys):
            print(f"  {pdb_id}: captured {att.shape}, expected mem_len={len(keys)}; "
                  f"skipping", file=sys.stderr)
            continue

        in_span = np.zeros(att.shape[0], dtype=bool)
        in_span[start:min(end, att.shape[0])] = True
        for li in range(att.shape[1]):
            for ki, key in enumerate(keys):
                w = att[:, li, ki]
                rows.append({
                    "pdb_id": pdb_id, "layer": li, "modality": key,
                    "weight_mean": float(w.mean()),
                    "weight_in_span": float(w[in_span].mean()) if in_span.any() else np.nan,
                    "weight_outside_span": float(w[~in_span].mean()) if (~in_span).any() else np.nan,
                    "h3_len": hi - lo,
                })
        if (i + 1) % 10 == 0:
            print(f"  {i + 1}/{len(df)}")

    if not rows:
        raise SystemExit("no attention captured")

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    res = pd.DataFrame(rows)
    res.to_csv(out, index=False)

    print(f"\n{res['pdb_id'].nunique()} items, {n_layers} layers\n")
    overall = res.groupby("modality")[["weight_mean", "weight_in_span",
                                       "weight_outside_span"]].mean()
    print("mean attention weight per modality (rows sum to 1 across modalities):")
    print(overall.to_string(float_format=lambda v: f"{v:.4f}"))
    print("\nby layer:")
    print(res.pivot_table(index="layer", columns="modality", values="weight_mean")
          .to_string(float_format=lambda v: f"{v:.4f}"))

    uniform = 1.0 / len(keys)
    d = overall.loc["des", "weight_mean"] if "des" in overall.index else float("nan")
    print(f"\nuniform attention over {len(keys)} tokens would be {uniform:.4f}; "
          f"text receives {d:.4f}")
    if d < uniform * 0.5:
        print("Text is attended well below uniform: the decoder is largely ignoring"
              "\nit even though the channel is wired. Check the ablation runs before"
              "\nmaking any text-conditioning claim.")
    print(f"\n-> {out}")


if __name__ == "__main__":
    main()
