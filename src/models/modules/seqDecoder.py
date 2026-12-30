import math
from typing import Dict, List, Optional

from omegaconf import DictConfig
import torch
import torch.nn as nn

from src.utils.constants import VOCAB, get_token2id


#: Conditioning modalities the decoder can consume, in the fixed order in which
#: they are concatenated onto the latent.
#:
#: This order is part of the checkpoint. Reordering it silently permutes the
#: columns of `input_projection.weight`, so every previously trained model keeps
#: loading without error and starts reading the antigen embedding where the
#: description used to be. Append to the end; never reorder.
DECODER_CONDITION_ORDER = ("ag", "des")

#: 'ab' is accepted in `latent_condition` but never reaches the decoder: it is
#: IgBert's embedding of the complete antibody, so feeding it to the decoder
#: hands over the chain being designed.
LATENT_ONLY_CONDITIONS = ("ab",)

VALID_CONDITIONS = DECODER_CONDITION_ORDER + LATENT_ONLY_CONDITIONS


def resolve_conditions(cfg: DictConfig) -> List[str]:
    """
    The conditioning modalities this run uses, as a validated list.

    Driven by `cfg.model.latent_condition` (default `['ag', 'des']`), with
    `cfg.model.use_des_condition: false` as an override that drops 'des'. One
    function so the decoder and the latent encoder cannot disagree about what
    the run is conditioned on -- they previously did, and the disagreement was
    invisible because the decoder dropped its description argument on the floor.
    """
    requested = list(cfg.model.get("latent_condition", ["ag", "des"]))
    unknown = [k for k in requested if k not in VALID_CONDITIONS]
    if unknown:
        raise ValueError(
            f"cfg.model.latent_condition contains {unknown}; "
            f"valid entries are {sorted(VALID_CONDITIONS)}"
        )
    if not requested:
        raise ValueError(
            "cfg.model.latent_condition is empty: the model would have nothing to "
            "condition on. Use ['ag'] for an antigen-only ablation."
        )
    # An explicit `use_des_condition: false` is the no-text ablation switch.
    if not cfg.model.get("use_des_condition", True):
        requested = [k for k in requested if k != "des"]
    return requested


def sinusoidal_positional_encoding(max_len: int, d_model: int) -> torch.Tensor:
    pe = torch.zeros(max_len, d_model)
    position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
    div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
    pe[:, 0::2] = torch.sin(position * div_term)
    pe[:, 1::2] = torch.cos(position * div_term)
    return pe.unsqueeze(0)  # [1, max_len, d_model]


class TransformerDecoder(nn.Module):
    def __init__(self, cfg: DictConfig):
        super(TransformerDecoder, self).__init__()
        self.latent_dim = cfg.model.latent_dimen
        self.des_dimen = cfg.model.des_dimen
        self.ag_dimen = cfg.model.ag_dimen
        self.hidden_dim = cfg.model.decoder.hidden_dim
        self.num_layers = cfg.model.decoder.num_layers
        self.num_embeddings = len(VOCAB)
        self.input_dropout = cfg.model.decoder.inp_dropout
        self.nhead = 8

        # Compute sos_idx and padding_idx automatically.
        # NOTE: cfg.model.decoder.sos_idx / padding_idx are ignored on purpose --
        # the yaml values are wrong (id 0 is <unk>, <sos> is 2).
        token2id = get_token2id()
        self.sos_idx = token2id["<sos>"]
        self.padding_idx = token2id["<pad>"]
        self.mask_idx = token2id["<mask>"]

        self.max_len = cfg.model.max_ab_seq_len
        self.low_res_dim = math.ceil(self.max_len / cfg.model.upsampler.stride ** cfg.model.upsampler.num_deconv_layers)
        self.max_len = self.low_res_dim * cfg.model.upsampler.stride ** cfg.model.upsampler.num_deconv_layers

        # Probability of substituting ground truth at a hidden position during
        # training. Read from `teacher_forcing_ratio`, falling back to the older
        # `use_teacher_forcing` key.
        self.teacher_forcing_ratio = float(
            cfg.model.decoder.get(
                "teacher_forcing_ratio",
                cfg.model.decoder.get("use_teacher_forcing", 0.0),
            )
        )

        # ---- conditioning -------------------------------------------------
        conditions = resolve_conditions(cfg)
        self.cond_dims: Dict[str, int] = {"ag": self.ag_dimen, "des": self.des_dimen}
        # Fixed order, so the layout of input_projection.weight is reproducible.
        self.cond_keys: List[str] = [k for k in DECODER_CONDITION_ORDER if k in conditions]
        self.combined_dim = self.latent_dim + sum(self.cond_dims[k] for k in self.cond_keys)

        # ---- how conditions reach the decoder -----------------------------
        # 'memory_tokens' (default): each condition is projected to hidden_dim
        #   and becomes one cross-attention memory token. The transformer's
        #   cross-attention takes a memory of any length, so a 1+N token memory
        #   works unchanged, and the per-token attention weights are directly
        #   attributable to a modality -- which is the only direct evidence of
        #   text use that an ablation cannot give you.
        #
        # 'flat_projection' (legacy): one Linear from the concatenated
        #   conditions to max_len * hidden_dim. With latent 128 + ag 960 +
        #   des 768 = 1856 in and 256*512 = 131072 out that single layer is
        #   ~243M parameters -- larger than the rest of the model combined, and
        #   it grows every time a modality is added. Kept to re-run the
        #   published architecture.
        self.conditioning = cfg.model.decoder.get("conditioning", "memory_tokens")
        # How the decoder consumes the target during TRAINING.
        #   'parallel'   - one pass over the whole sequence with a causal mask.
        #   'sequential' - the published loop: re-run the decoder once per
        #                  position, 256 times, keeping every step's activations
        #                  alive for backward. That holds 1+2+...+L = L(L+1)/2 =
        #                  32,896 token-positions per sample at L=256 instead of
        #                  256, i.e. 128x the activation memory, and OOMs an
        #                  80 GB A100 at batch 32. Inference still uses the loop
        #                  either way; this only affects the training forward.
        self.train_decoding = cfg.model.decoder.get("train_decoding", "parallel")
        # Set by validation to score the SAME computation training optimises,
        # with the decoding path held fixed. Not a config key: it is toggled
        # per-call, never for a whole run.
        self.force_parallel = False
        if self.train_decoding not in ("parallel", "sequential"):
            raise ValueError(
                f"decoder.train_decoding must be 'parallel' or 'sequential', "
                f"got {self.train_decoding!r}."
            )
        if self.conditioning not in ("memory_tokens", "flat_projection"):
            raise ValueError(
                f"cfg.model.decoder.conditioning must be 'memory_tokens' or "
                f"'flat_projection', got {self.conditioning!r}"
            )

        if self.conditioning == "flat_projection":
            self.input_projection = nn.Linear(self.combined_dim, self.max_len * self.hidden_dim)
        else:
            # Memory token order. Index i of the returned memory corresponds to
            # self.memory_keys[i], so an attention hook can attribute weight to
            # a modality by name.
            self.memory_keys: List[str] = ["latent"] + list(self.cond_keys)
            proj_in = {"latent": self.latent_dim}
            proj_in.update({k: self.cond_dims[k] for k in self.cond_keys})
            self.cond_projections = nn.ModuleDict({
                k: nn.Linear(proj_in[k], self.hidden_dim) for k in self.memory_keys
            })
            # Lets the decoder tell the modalities apart; without it the memory
            # tokens are only distinguished by their content.
            self.memory_type_embedding = nn.Parameter(
                torch.zeros(len(self.memory_keys), self.hidden_dim)
            )
            nn.init.normal_(self.memory_type_embedding, std=0.02)
            self.memory_norm = nn.LayerNorm(self.hidden_dim)

        # Embedding for target tokens
        self.token_embedding = nn.Embedding(self.num_embeddings, self.hidden_dim)
        self.positional_encoding = sinusoidal_positional_encoding(self.max_len, self.hidden_dim)

        # Transformer decoder
        decoder_layer = nn.TransformerDecoderLayer(
            d_model=self.hidden_dim,
            nhead=self.nhead,
            dropout=self.input_dropout,
            batch_first=True
        )
        self.transformer_decoder = nn.TransformerDecoder(
            decoder_layer,
            num_layers=self.num_layers
        )

        # Final output projection
        self.output_projection = nn.Linear(self.hidden_dim, self.num_embeddings)

    def _build_condition(
            self,
            latent: torch.Tensor,
            des_rep: Optional[torch.Tensor],
            ag_rep: Optional[torch.Tensor],
    ) -> torch.Tensor:
        """
        Concatenate the latent with every enabled conditioning embedding.

        Raises when an enabled modality is missing or has the wrong width,
        instead of letting a silent shape mismatch reach `input_projection`.
        """
        available = {"ag": ag_rep, "des": des_rep}
        parts = [latent]
        for key in self.cond_keys:
            rep = available[key]
            if rep is None:
                raise ValueError(
                    f"the decoder is configured to condition on {key!r} "
                    f"(cfg.model.latent_condition) but received None. Check that the "
                    f"dataloader supplies the {key} embedding and that the training "
                    f"and inference configs list the same conditions."
                )
            if rep.dim() != 2:
                raise ValueError(
                    f"{key} embedding must be [batch, dim] after pooling, got "
                    f"{tuple(rep.shape)}. Extract with "
                    f"`extract_embedding.py --embedding_type pooler`."
                )
            if rep.shape[-1] != self.cond_dims[key]:
                raise ValueError(
                    f"{key} embedding has width {rep.shape[-1]} but the config says "
                    f"{self.cond_dims[key]}. Fix cfg.model."
                    f"{'ag_dimen' if key == 'ag' else 'des_dimen'}."
                )
            if rep.shape[0] != latent.shape[0]:
                raise ValueError(
                    f"{key} embedding has batch {rep.shape[0]} but latent has "
                    f"{latent.shape[0]}."
                )
            parts.append(rep.to(latent.dtype))
        return torch.cat(parts, dim=-1)

    def _build_memory(
            self,
            latent: torch.Tensor,
            des_rep: Optional[torch.Tensor],
            ag_rep: Optional[torch.Tensor],
    ) -> torch.Tensor:
        """
        One cross-attention memory token per conditioning modality.

        Returns [batch, 1 + len(cond_keys), hidden_dim], ordered as
        `self.memory_keys`. Validation is shared with `_build_condition` by
        calling it first and then slicing the validated concatenation, so the
        two paths cannot drift apart in what they accept.
        """
        combined = self._build_condition(latent, des_rep, ag_rep)
        tokens = []
        offset = 0
        widths = {"latent": self.latent_dim}
        widths.update({k: self.cond_dims[k] for k in self.cond_keys})
        for key in self.memory_keys:
            width = widths[key]
            chunk = combined[:, offset:offset + width]
            offset += width
            tokens.append(self.cond_projections[key](chunk))
        memory = torch.stack(tokens, dim=1)                      # [B, T, H]
        memory = memory + self.memory_type_embedding.unsqueeze(0).to(memory.dtype)
        return self.memory_norm(memory)

    def forward(
            self,
            latent: torch.Tensor,
            des_rep: torch.Tensor = None,
            ag_rep: torch.Tensor = None,
            target_ids: torch.LongTensor = None,
            teacher_forcing_ratio: float = None,
            context_ids: torch.LongTensor = None,
            mask_positions: torch.Tensor = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Decode conditioned on the latent plus every enabled conditioning vector.

        Args:
            latent: [batch, latent_dim]
            des_rep: [batch, des_dimen] -- required when 'des' is in latent_condition
            ag_rep: [batch, ag_dimen] -- required when 'ag' is in latent_condition
            target_ids: [batch, seq_len] ground truth, used only for teacher forcing
            teacher_forcing_ratio: overrides the config value. Defaults to the
                config value while training and to 0.0 in eval -- teacher forcing
                at inference would feed the model answers it will not have.
            context_ids: [batch, seq_len] the MASKED sequence. When given, every
                position that is not hidden is fed from here, because those
                residues are known input rather than something to predict.
            mask_positions: [batch, seq_len] optional explicit hidden-position
                flags; unioned with `context_ids == <mask>`.

        Returns:
            logits: [batch, gen_len, num_embeddings]
            generated: [batch, gen_len]
        """
        if teacher_forcing_ratio is None:
            teacher_forcing_ratio = self.teacher_forcing_ratio if self.training else 0.0

        batch = latent.size(0)
        device = latent.device

        if self.conditioning == "flat_projection":
            combined_input = self._build_condition(latent, des_rep, ag_rep)
            hidden = self.input_projection(combined_input)  # [batch, max_len * hidden_dim]
            memory = hidden.view(batch, self.max_len, self.hidden_dim)
        else:
            memory = self._build_memory(latent, des_rep, ag_rep)  # [batch, 1+N, hidden_dim]

        # Which positions the model has to produce itself.
        hidden_mask = None
        if context_ids is not None:
            if target_ids is not None and target_ids.shape != context_ids.shape:
                raise ValueError(
                    f"target_ids {tuple(target_ids.shape)} and context_ids "
                    f"{tuple(context_ids.shape)} must have the same shape; they index "
                    f"the same positions."
                )
            hidden_mask = context_ids == self.mask_idx
            if mask_positions is not None:
                hidden_mask = hidden_mask | mask_positions.bool()

        # ---- parallel teacher-forced training pass ---------------------------
        # Only when every input token is known in advance, which needs both the
        # ground truth and the masked context. Inference has neither, so it
        # falls through to the loop below.
        if (
            self.train_decoding == "parallel"
            and (self.training or self.force_parallel)
            and target_ids is not None
            and context_ids is not None
        ):
            return self._forward_parallel(
                memory, target_ids, context_ids, hidden_mask, teacher_forcing_ratio
            )

        # Generation loop
        generated = torch.full((batch, 1), self.sos_idx, dtype=torch.long, device=device)
        logits_all = []
        if target_ids is not None:
            max_steps = target_ids.size(1)
        elif context_ids is not None:
            max_steps = context_ids.size(1)
        else:
            max_steps = self.max_len

        for t in range(max_steps):
            # Embed inputs + positional encoding
            seq_len = generated.size(1)
            tgt = self.token_embedding(generated)  # [batch, seq_len, hidden_dim]
            pe = self.positional_encoding[:, :seq_len, :].to(device)
            tgt = tgt + pe

            # Create target mask for autoregressive decoding
            tgt_mask = nn.Transformer.generate_square_subsequent_mask(seq_len).to(device)

            # Transformer decoder (self-attention on target, cross-attention to memory)
            dec = self.transformer_decoder(tgt=tgt, memory=memory, tgt_mask=tgt_mask)  # [batch, seq_len, hidden_dim]
            logits = self.output_projection(dec)  # [batch, seq_len, num_embeddings]
            step_logits = logits[:, -1, :]  # [batch, num_embeddings]
            logits_all.append(step_logits.unsqueeze(1))  # [batch, 1, num_embeddings]

            predicted = step_logits.argmax(-1)

            # Decide what to feed as the input for position t.
            if hidden_mask is not None:
                is_hidden = hidden_mask[:, t]
                # Unmasked residues are given, not guessed: always feed them.
                next_token = torch.where(is_hidden, predicted, context_ids[:, t])
                # Inside the hidden span, optionally substitute ground truth.
                if target_ids is not None and teacher_forcing_ratio > 0.0:
                    draw = torch.rand(batch, device=device) < teacher_forcing_ratio
                    next_token = torch.where(is_hidden & draw, target_ids[:, t], next_token)
            elif target_ids is not None and torch.rand(1).item() < teacher_forcing_ratio:
                # Legacy path, kept for the original CVAE: whole-step teacher forcing.
                next_token = target_ids[:, t]
            else:
                next_token = predicted

            generated = torch.cat([generated, next_token.unsqueeze(1)], dim=1)

        # Concatenate logits: [batch, gen_len, num_embeddings]
        logits_all = torch.cat(logits_all, dim=1)
        return logits_all, generated

    def _forward_parallel(
            self,
            memory: torch.Tensor,
            target_ids: torch.LongTensor,
            context_ids: torch.LongTensor,
            hidden_mask: torch.Tensor,
            teacher_forcing_ratio: float,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        One decoder pass for the whole sequence, causally masked.

        Equivalent to the step loop when every fed token is known up front, which
        is the case during training: positions outside the hidden span come from
        `context_ids` (real residues, known input), positions inside it come from
        `target_ids`.

        The one thing this cannot reproduce is scheduled sampling: feeding the
        model its own argmax is what makes the loop sequential. Instead, a hidden
        position that loses its teacher-forcing draw is fed <mask> rather than a
        prediction -- the token the model actually sees there at inference time.
        So teacher_forcing_ratio still controls how often the previous residue is
        revealed, and at 1.0 the two paths are exactly identical.
        """
        batch, seq_len = target_ids.shape
        device = target_ids.device

        # What gets fed at each position.
        fed = torch.where(hidden_mask, target_ids, context_ids)
        if teacher_forcing_ratio < 1.0:
            draw = torch.rand(batch, seq_len, device=device) >= teacher_forcing_ratio
            fed = torch.where(hidden_mask & draw, torch.full_like(fed, self.mask_idx), fed)

        # What teacher forcing ACTUALLY did, so a run can be audited instead of
        # trusted: the share of hidden positions fed the true previous residue
        # rather than <mask>. Should track teacher_forcing_ratio. If it reads 0
        # at a non-zero ratio, hidden_mask is not reaching the span and the
        # ratio is inert -- which two training runs at 0.0 and 0.5 producing
        # identical curves would otherwise leave ambiguous.
        with torch.no_grad():
            n_hidden = hidden_mask.sum()
            self.tf_fraction = (
                ((fed != context_ids) & hidden_mask).sum().float()
                / n_hidden.clamp(min=1).float()
            )
            self.hidden_fraction = n_hidden.float() / hidden_mask.numel()

        # Position t is predicted from <sos> and fed[0:t], matching the loop,
        # where step t decoded a prefix of length t+1 and took its last column.
        inp = torch.cat(
            [torch.full((batch, 1), self.sos_idx, dtype=torch.long, device=device),
             fed[:, :-1]],
            dim=1,
        )

        tgt = self.token_embedding(inp) + self.positional_encoding[:, :seq_len, :].to(device)
        tgt_mask = nn.Transformer.generate_square_subsequent_mask(seq_len).to(device)
        dec = self.transformer_decoder(tgt=tgt, memory=memory, tgt_mask=tgt_mask)
        logits = self.output_projection(dec)                 # [batch, seq_len, vocab]
        return logits, logits.argmax(-1)
