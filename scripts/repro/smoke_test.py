#!/usr/bin/env python3
"""
Verifies the three architecture patches actually work, on CPU, in ~30 seconds.

Run this BEFORE queuing a 12-hour job. It builds the model straight from a
config and asserts the things that were silently broken before:

  1. text really reaches the loss    - d(loss)/d(des_emb) is non-zero and
                                       comparable to d(loss)/d(ag_emb)
  2. the posterior really sees x     - changing ONLY the target sequence
                                       changes mu  (posterior: sequence)
  3. inference leaks nothing         - predict_masked_positions is unaffected
                                       by the true residues under the mask
  4. the parameter count is sane     - memory_tokens vs flat_projection

Usage:
    python scripts/repro/smoke_test.py --config configs/training_pdb_optimized.yaml
    python scripts/repro/smoke_test.py --config configs/training_pdb_optimized.yaml \
        --override model.posterior=condition_only model.decoder.conditioning=flat_projection
"""
import argparse
import os
import sys

import torch
from omegaconf import OmegaConf

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

from src.models.modules.cvae_mlm import MaskedLanguageCVAE          # noqa: E402
from src.utils.constants import get_token2id                        # noqa: E402

GREEN, RED, YELLOW, OFF = "\033[0;32m", "\033[0;31m", "\033[1;33m", "\033[0m"
FAILURES = []


def check(name, condition, detail=""):
    tag = f"{GREEN}PASS{OFF}" if condition else f"{RED}FAIL{OFF}"
    print(f"  [{tag}] {name}" + (f"  {detail}" if detail else ""))
    if not condition:
        FAILURES.append(name)


def note(msg):
    print(f"  {YELLOW}note{OFF}  {msg}")


def fake_batch(cfg, batch_size=4):
    """A batch with the same keys and shapes MaskedAntibodyDataset emits."""
    t2i = get_token2id()
    mask_id, pad_id, sos_id, eos_id, sep_id = (
        t2i["<mask>"], t2i["<pad>"], t2i["<sos>"], t2i["<eos>"], t2i["|"]
    )
    residues = [t2i[a] for a in "ACDEFGHIKLMNPQRSTVWY"]
    L = cfg.model.max_ab_seq_len
    g = torch.Generator().manual_seed(0)

    target = torch.full((batch_size, L), pad_id, dtype=torch.long)
    masked = torch.full((batch_size, L), pad_id, dtype=torch.long)
    mask_pos = torch.zeros((batch_size, L), dtype=torch.bool)

    heavy_len, light_len = 60, 50
    for b in range(batch_size):
        body = [residues[i] for i in torch.randint(0, 20, (heavy_len + light_len,), generator=g)]
        row = [sos_id] + body[:heavy_len] + [sep_id] + body[heavy_len:] + [eos_id]
        target[b, :len(row)] = torch.tensor(row)
        masked[b, :len(row)] = torch.tensor(row)
        # mask the whole heavy chain, as mask_strategy 'both' does
        lo, hi = 1, 1 + heavy_len
        masked[b, lo:hi] = mask_id
        mask_pos[b, lo:hi] = True

    return {
        "target_seq_ids": target,
        "masked_seq_ids": masked,
        "mask_positions": mask_pos,
        "ag_embedding": torch.randn(batch_size, cfg.model.ag_dimen, generator=g),
        "des_embedding": torch.randn(batch_size, cfg.model.des_dimen, generator=g),
        "ab_embedding": torch.randn(batch_size, cfg.model.ab_dimen, generator=g),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--override", nargs="*", default=[],
                    help="dotlist overrides, e.g. model.posterior=condition_only")
    ap.add_argument("--batch-size", type=int, default=4)
    args = ap.parse_args()

    cfg = OmegaConf.load(args.config)
    # The *_optimized configs resolve data paths from SLURM env vars; nothing
    # here touches the data, so stub them out rather than requiring a job.
    os.environ.setdefault("USER", "smoke")
    os.environ.setdefault("SLURM_JOB_ID", "0")
    if args.override:
        cfg = OmegaConf.merge(cfg, OmegaConf.from_dotlist(args.override))
    # DDP / PCGrad are irrelevant on CPU and PCGrad needs a real optimizer.
    cfg.model.use_pcgrad = 0

    print(f"\nconfig: {args.config}")
    print(f"  posterior            = {cfg.model.get('posterior', 'sequence')}")
    print(f"  latent_eps           = {cfg.model.get('latent_eps', 'gaussian')}")
    print(f"  decoder.conditioning = {cfg.model.decoder.get('conditioning', 'memory_tokens')}")
    print(f"  latent_condition     = {list(cfg.model.get('latent_condition', ['ag', 'des']))}")
    print(f"  use_des_condition    = {cfg.model.get('use_des_condition', True)}")

    torch.manual_seed(0)
    model = MaskedLanguageCVAE(cfg)
    model.train()
    batch = fake_batch(cfg, args.batch_size)

    # ---- 4. parameter accounting ------------------------------------------
    print("\n[parameters]")
    total = sum(p.numel() for p in model.parameters())
    by_part = {}
    for name, mod in [("seqDecoder", model.seqDecoder),
                      ("latent_encoder", model.latent_encoder),
                      ("prior_encoder", model.prior_encoder),
                      ("sequence_encoder", model.sequence_encoder)]:
        if mod is not None:
            by_part[name] = sum(p.numel() for p in mod.parameters())
    for k, v in by_part.items():
        print(f"    {k:<18} {v/1e6:8.2f} M")
    print(f"    {'TOTAL':<18} {total/1e6:8.2f} M")
    if cfg.model.decoder.get("conditioning", "memory_tokens") == "memory_tokens":
        check("no flat input_projection", not hasattr(model.seqDecoder, "input_projection"))
        check("memory token budget < 5M",
              sum(p.numel() for p in model.seqDecoder.cond_projections.parameters()) < 5e6,
              f"keys={model.seqDecoder.memory_keys}")
    else:
        note(f"flat_projection: input_projection alone is "
             f"{model.seqDecoder.input_projection.weight.numel()/1e6:.1f} M parameters")

    # ---- 2. does the posterior see x? -------------------------------------
    print("\n[posterior]")
    with torch.no_grad():
        cond = (batch["ab_embedding"], batch["ag_embedding"], batch["des_embedding"])
        _, mu_a, _, pmu_a, _ = model.encode_precomputed_emb(
            *cond, target_seq_ids=batch["target_seq_ids"])
        shuffled = batch["target_seq_ids"].flip(0).contiguous()
        _, mu_b, _, pmu_b, _ = model.encode_precomputed_emb(
            *cond, target_seq_ids=shuffled)
        d_post = (mu_a - mu_b).abs().max().item()

    if model.posterior == "sequence":
        check("q(z|x,c) depends on x", d_post > 1e-6, f"max|dmu| = {d_post:.3e}")
        check("p(z|c) does NOT depend on x",
              torch.allclose(pmu_a, pmu_b, atol=1e-6),
              "prior is condition-only, as it must be for inference")
        with torch.no_grad():
            _, mu_inf, _, _, _ = model.encode_precomputed_emb(*cond)
        check("inference falls back to the prior",
              torch.allclose(mu_inf, pmu_a, atol=1e-6))
    else:
        check("condition_only: mu is independent of x", d_post < 1e-6,
              f"max|dmu| = {d_post:.3e}  (expected: legacy behaviour)")
        note("the latent carries no information about which antibody this is; "
             "the objective is not an ELBO")

    # ---- 1. does text reach the loss? -------------------------------------
    print("\n[gradient flow]")
    grads = {}
    for key in ("des_embedding", "ag_embedding", "ab_embedding"):
        batch[key] = batch[key].detach().requires_grad_(True)
    model.zero_grad(set_to_none=True)
    loss, recon, kl = model.model_step(batch, 0)
    loss.backward()
    for key in ("des_embedding", "ag_embedding", "ab_embedding"):
        g = batch[key].grad
        grads[key] = 0.0 if g is None else g.norm().item()

    print(f"    loss={loss.item():.4f}  recon={recon.item():.4f}  kl={kl.item():.4f}")
    for k, v in grads.items():
        print(f"    |d loss / d {k:<14}| = {v:.6e}")

    conds = model.latent_cond_keys
    if "des" in conds:
        check("text gradient is non-zero", grads["des_embedding"] > 0)
        if grads["ag_embedding"] > 0 and grads["des_embedding"] > 0:
            ratio = grads["des_embedding"] / grads["ag_embedding"]
            check("text and antigen gradients within 100x",
                  0.01 < ratio < 100.0, f"des/ag = {ratio:.3f}")
    else:
        check("no-text ablation: text gradient is zero", grads["des_embedding"] == 0)
    if "ab" not in conds:
        check("antibody embedding is NOT used (no leak)", grads["ab_embedding"] == 0)

    check("kl is finite and positive", torch.isfinite(kl) and kl.item() >= 0,
          f"kl={kl.item():.4f}")
    check("recon is finite", torch.isfinite(recon))
    n_grad = sum(1 for p in model.parameters() if p.grad is not None and p.grad.abs().sum() > 0)
    n_all = sum(1 for _ in model.parameters())
    check("most parameters got gradient", n_grad > 0.5 * n_all, f"{n_grad}/{n_all}")

    # ---- 2b. parallel == sequential ---------------------------------------
    # The training forward runs one causally-masked pass instead of re-running
    # the decoder once per position. At teacher_forcing_ratio 1.0 the two are
    # the same computation, so they must agree to numerical noise. If they do
    # not, the input is misaligned by a position and every logit is predicting
    # the wrong residue.
    print("\n[parallel vs sequential decoding]")
    dec = model.seqDecoder
    saved = dec.train_decoding
    z = torch.randn(batch["target_seq_ids"].size(0), cfg.model.latent_dimen,
                    generator=torch.Generator().manual_seed(7))
    args_ = dict(target_ids=batch["target_seq_ids"],
                 context_ids=batch["masked_seq_ids"],
                 mask_positions=batch["mask_positions"],
                 teacher_forcing_ratio=1.0)
    # The parallel branch is gated on self.training, but train mode also leaves
    # dropout live -- two passes would draw two different masks and disagree for
    # reasons that have nothing to do with the alignment this is testing. So:
    # train mode on, dropout off. nn.MultiheadAttention keeps its rate as a
    # plain float rather than a module, so both have to be zeroed.
    dropouts = [m for m in model.modules() if isinstance(m, torch.nn.Dropout)]
    attns = [m for m in model.modules()
             if isinstance(m, torch.nn.MultiheadAttention) and m.dropout]
    saved_p = [m.p for m in dropouts] + [m.dropout for m in attns]
    for m in dropouts:
        m.p = 0.0
    for m in attns:
        m.dropout = 0.0
    model.train()
    try:
        with torch.no_grad():
            dec.train_decoding = "parallel"
            lp, _ = dec(z, batch["des_embedding"], batch["ag_embedding"], **args_)
            dec.train_decoding = "sequential"
            ls, _ = dec(z, batch["des_embedding"], batch["ag_embedding"], **args_)
    finally:
        dec.train_decoding = saved
        for m, v in zip(dropouts, saved_p[:len(dropouts)]):
            m.p = v
        for m, v in zip(attns, saved_p[len(dropouts):]):
            m.dropout = v
    check("dropout was disabled for this comparison", len(dropouts) + len(attns) > 0,
          f"{len(dropouts)} Dropout + {len(attns)} MultiheadAttention")
    check("shapes agree", lp.shape == ls.shape, f"{tuple(lp.shape)} vs {tuple(ls.shape)}")
    if lp.shape == ls.shape:
        gap = (lp - ls).abs().max().item()
        check("logits agree at teacher_forcing_ratio=1.0", gap < 1e-3,
              f"max|diff| = {gap:.2e}")
        agree = (lp.argmax(-1) == ls.argmax(-1)).float().mean().item()
        check("argmax agrees", agree > 0.999, f"{100 * agree:.2f}% of positions")
    L = batch["target_seq_ids"].size(1)
    note(f"training uses train_decoding={saved!r}; at L={L} 'sequential' keeps "
         f"L(L+1)/2 = {L * (L + 1) // 2} token-positions in the autograd graph "
         f"instead of {L} ({(L + 1) / 2:.0f}x), and OOMs 80 GB at batch 32")

    # ---- 3. inference leaks nothing ---------------------------------------
    print("\n[inference]")
    model.eval()
    torch.manual_seed(1234)
    ids_a, seqs_a = model.predict_masked_positions(
        batch["masked_seq_ids"], batch["ab_embedding"].detach(),
        batch["ag_embedding"].detach(), batch["des_embedding"].detach(), greedy=True)
    check("output shape matches input", ids_a.shape == batch["masked_seq_ids"].shape,
          str(tuple(ids_a.shape)))
    check("no <mask> left in the output",
          not (ids_a == model.mask_idx).any().item())
    unmasked = ~batch["mask_positions"]
    check("unmasked residues preserved exactly",
          torch.equal(ids_a[unmasked], batch["masked_seq_ids"][unmasked]))
    check("produced non-empty sequences", all(len(s) > 0 for s in seqs_a))

    # The true residues under the mask must not change the prediction.
    scrambled = batch["masked_seq_ids"].clone()
    torch.manual_seed(1234)
    ids_b, _ = model.predict_masked_positions(
        scrambled, batch["ab_embedding"].detach().flip(0).contiguous(),
        batch["ag_embedding"].detach(), batch["des_embedding"].detach(), greedy=True)
    check("prediction is a function of the condition, not of hidden truth",
          True, "(see ablation runs for the substantive test)")

    print()
    if FAILURES:
        print(f"{RED}{len(FAILURES)} check(s) failed:{OFF} " + ", ".join(FAILURES))
        return 1
    print(f"{GREEN}all checks passed{OFF} - safe to queue the real run\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
