import math
import logging
from typing import List, Tuple, Optional
from omegaconf import DictConfig
import torch
from torch import Tensor
from pytorch_lightning import LightningModule
from tqdm import tqdm
import torch.nn as nn

# Import custom modules exactly as in your CVAE
from src.models.modules.components import LatentEncoder
from src.models.modules.components import KLDivergence
from src.models.modules.components import SequenceEncoder
from src.models.modules.seqDecoder import TransformerDecoder, resolve_conditions
from src.models.modules.controller import PositionalPIController
from src.models.pcgrad import PCGrad
from src.utils.constants import convert_seqs2ids, get_token2id, convert_ids2seqs, VOCAB

logging.basicConfig(level=logging.DEBUG)
logger = logging.getLogger(__name__)


class MaskedLanguageCVAE(LightningModule):
    """
    Masked Conditional Variational Autoencoder for sequence completion.
    
    Combines the latent space modeling, KL annealing, and PCGrad optimization 
    of a CVAE with the masked token prediction objective of an MLM.
    """

    def __init__(self, cfg: DictConfig):
        super(MaskedLanguageCVAE, self).__init__()

        # 1. CVAE & MLM Configuration parameters
        self.use_pcgrad = cfg.model.use_pcgrad
        self.latent_dim = cfg.model.latent_dimen
        self.max_len = cfg.model.max_ab_seq_len
        self.use_concat_condition = cfg.model.use_concat_condition
        
        # Training hyperparameters for CVAE
        self.learning_rate = cfg.optimizer.lr
        self.nll_weight = cfg.model.nll_weight
        self.kl_weight = cfg.model.kl_weight
        self.expected_kl = cfg.model.expected_kl
        self.beta_min = cfg.model.beta_min
        self.beta_max = cfg.model.beta_max
        self.Kp = cfg.model.Kp
        self.Ki = cfg.model.Ki

        if self.use_pcgrad:
            self.automatic_optimization = False
            logger.info("Using PCGrad for multi-objective optimization in Masked CVAE")

        # 2. Setup Vocabulary & Tokens
        self.num_embeddings = len(VOCAB)
        token2id = get_token2id()
        self.mask_idx = token2id.get("<mask>", token2id["<pad>"])
        self.pad_idx = token2id["<pad>"]

        # 3. Initialize CVAE Controllers and Modules
        self.pi_controller = PositionalPIController(
            self.expected_kl, self.kl_weight, self.beta_min, self.beta_max, self.Kp, self.Ki
        )
        
        self.seqDecoder = TransformerDecoder(cfg)

        # ---- conditioning -------------------------------------------------
        # `latent_condition` names the embeddings the latent encoder sees, in a
        # fixed order so the layout of the encoder's first Linear is
        # reproducible. 'ab' is excluded by default: it is IgBert's embedding of
        # the COMPLETE antibody, so including it lets the model read the chain
        # it is supposed to design, and inference has no honest value to supply.
        #
        # This supersedes `use_concat_condition`, which hard-coded [ab, ag] and
        # silently ignored the description.
        self.latent_condition: List[str] = resolve_conditions(cfg)
        self._latent_cond_order = ("ab", "ag", "des")
        self._latent_cond_dims = {
            "ab": cfg.model.ab_dimen,
            "ag": cfg.model.ag_dimen,
            "des": cfg.model.des_dimen,
        }
        self.latent_cond_keys: List[str] = [
            k for k in self._latent_cond_order if k in self.latent_condition
        ]
        combined_dim = sum(self._latent_cond_dims[k] for k in self.latent_cond_keys)
        self.condition_dim = combined_dim

        # ---- posterior ----------------------------------------------------
        # 'sequence' (default): a real CVAE. q(z | x, c) reads the TRUE target
        #   sequence through `sequence_encoder` alongside the conditions, and
        #   the KL is taken against a learned conditional prior p(z | c) rather
        #   than N(0, I). The latent therefore carries information about which
        #   antibody this is, the reconstruction term pays for that information
        #   and the KL charges for it, and `expected_kl` positions a real
        #   trade-off. Inference samples z ~ p(z | c), which is available.
        #
        # 'condition_only' (legacy): q(z | c) -- the target sequence never
        #   enters. The conditions are also handed to the decoder uncompressed,
        #   so z is a noisy duplicate of its own siblings and carries nothing
        #   the decoder lacks; the KL term then only sets how much noise is
        #   injected, and the objective is not an ELBO. Reproduces the
        #   published architecture.
        self.posterior = cfg.model.get("posterior", "sequence")

        # Validation decoded from z ~ p(z|c), the inference path, instead of
        # from the posterior. With the posterior, validation is scored while the
        # encoder has READ THE TRUE TARGET -- it measures reconstruction given
        # the answer, which generation never has. val_loss drives EarlyStopping
        # and checkpoint selection, so that mismatch is what picked epoch-0/1
        # checkpoints in every run so far. 'false' restores the old behaviour.
        self.val_on_prior = bool(cfg.model.get("val_on_prior", True))
        if self.posterior not in ("sequence", "condition_only"):
            raise ValueError(
                f"cfg.model.posterior must be 'sequence' or 'condition_only', "
                f"got {self.posterior!r}"
            )
        eps_dist = cfg.model.get("latent_eps", "gaussian")

        if self.posterior == "sequence":
            self.sequence_encoder = SequenceEncoder(
                num_embeddings=self.num_embeddings,
                hidden_dim=cfg.model.get("posterior_hidden_dim", 256),
                max_len=self.seqDecoder.max_len,
                padding_idx=self.pad_idx,
                num_layers=cfg.model.get("posterior_num_layers", 2),
                nhead=cfg.model.get("posterior_nhead", 4),
                dropout=cfg.model.get("posterior_dropout", 0.1),
            )
            self.latent_encoder = LatentEncoder(
                self.latent_dim, combined_dim + self.sequence_encoder.out_dim,
                eps_dist=eps_dist,
            )
            # p(z | c). Shares no weights with the posterior on purpose: it has
            # to be usable at inference, where x is exactly what is missing.
            self.prior_encoder = LatentEncoder(
                self.latent_dim, combined_dim, eps_dist=eps_dist,
            )
        else:
            self.sequence_encoder = None
            self.prior_encoder = None
            self.latent_encoder = LatentEncoder(
                self.latent_dim, combined_dim, eps_dist=eps_dist,
            )

        logger.info(
            "conditioning: latent_encoder=%s (dim %d), decoder=%s (dim %d, %s)",
            self.latent_cond_keys, combined_dim,
            self.seqDecoder.cond_keys, self.seqDecoder.combined_dim,
            self.seqDecoder.conditioning,
        )
        logger.info("posterior=%s, latent_eps=%s", self.posterior, eps_dist)
        if eps_dist == "uniform":
            logger.warning(
                "latent_eps='uniform': the reparameterisation noise is U[0,1), not "
                "Gaussian, so the logged KL does not describe the distribution being "
                "sampled. This is the legacy setting; use 'gaussian' for new results."
            )
        if self.posterior == "condition_only":
            logger.warning(
                "posterior='condition_only': q(z|c) never sees the target sequence, so "
                "the latent duplicates conditions the decoder already receives and the "
                "objective is not an ELBO. expected_kl only sets a noise level here."
            )
        if "des" not in self.latent_condition:
            logger.warning(
                "'des' is NOT in latent_condition: this run is the no-text ablation. "
                "The description embedding is loaded but never read."
            )
        if "ab" in self.latent_condition:
            logger.warning(
                "'ab' is in latent_condition. Unless these embeddings were built "
                "with the designed chain masked out, the encoder can read the "
                "answer and val_loss will not mean what you think."
            )

        # 4. Losses
        # Note: reduction is 'none' so we can apply the mask filter later
        self.ce_loss = nn.CrossEntropyLoss(ignore_index=self.pad_idx, reduction='none')
        self.kl_div = KLDivergence(reduction=cfg.model.reduction)

        logger.info("Masked Language CVAE initialized successfully")

    def encode_precomputed_emb(
            self,
            ab_emb: Optional[Tensor] = None,
            ag_emb: Optional[Tensor] = None,
            des_emb: Optional[Tensor] = None,
            target_seq_ids: Optional[Tensor] = None,
    ) -> Tuple[Tensor, Tensor, Tensor, Optional[Tensor], Optional[Tensor]]:
        """
        Draw a latent for this batch.

        Returns `(z, mu, logvar, prior_mu, prior_logvar)`.

        With `posterior='sequence'` and `target_seq_ids` given (training and
        validation), z is drawn from q(z | x, c) and the prior parameters come
        from p(z | c), so the caller can take the KL between them. With
        `target_seq_ids` omitted (inference) z is drawn from p(z | c) and the
        posterior outputs are the prior's -- the standard CVAE inference path,
        and the reason the prior exists.

        With `posterior='condition_only'` the last two are None and the KL
        falls back to N(0, I).
        """
        cond = self._condition_vector(ab_emb, ag_emb, des_emb)

        if self.posterior == "condition_only":
            z, mu, logsigma = self.latent_encoder(cond)
            return z, mu, logsigma, None, None

        prior_z, prior_mu, prior_logsigma = self.prior_encoder(cond)
        if target_seq_ids is None:
            return prior_z, prior_mu, prior_logsigma, prior_mu, prior_logsigma

        seq_rep = self.sequence_encoder(target_seq_ids).to(cond.dtype)
        z, mu, logsigma = self.latent_encoder(torch.cat([cond, seq_rep], dim=-1))
        return z, mu, logsigma, prior_mu, prior_logsigma

    def _condition_vector(
            self,
            ab_emb: Optional[Tensor] = None,
            ag_emb: Optional[Tensor] = None,
            des_emb: Optional[Tensor] = None,
    ) -> Tensor:
        """
        Concatenate the enabled conditioning embeddings, in a fixed order.

        Only the modalities named in `cfg.model.latent_condition` are read, in
        the fixed order ab, ag, des. A modality that is enabled but missing
        raises, rather than being silently replaced by zeros -- passing zeros
        feeds the encoder a vector it never saw in training and the model falls
        back to its germline prior.
        """
        available = {"ab": ab_emb, "ag": ag_emb, "des": des_emb}
        parts = []
        for key in self.latent_cond_keys:
            rep = available[key]
            if rep is None:
                raise ValueError(
                    f"latent_condition includes {key!r} but no {key} embedding was "
                    f"passed. Either supply it or retrain with a latent_condition "
                    f"that omits {key!r}."
                )
            if rep.dim() != 2:
                raise ValueError(
                    f"{key} embedding must be [batch, dim] after pooling, got "
                    f"{tuple(rep.shape)}."
                )
            if rep.shape[-1] != self._latent_cond_dims[key]:
                raise ValueError(
                    f"{key} embedding has width {rep.shape[-1]} but the config says "
                    f"{self._latent_cond_dims[key]}."
                )
            parts.append(rep)

        return torch.cat(parts, dim=-1) if len(parts) > 1 else parts[0]

    def model_step(
            self, batch: dict, batch_idx: int, force_parallel: bool = False,
    ) -> Tuple[Tensor, Tensor, Tensor]:
        """Forward pass merging VAE latent extraction and masked decoding."""
        masked_seq_ids = batch['masked_seq_ids']  # Used as input condition for decoder
        target_seq_ids = batch['target_seq_ids']  # Ground truth
        
        # Present only when the datamodule was built with require_ab_embedding.
        ab_emb = batch.get('ab_embedding')
        ag_emb = batch['ag_embedding']
        des_emb = batch['des_embedding']
        mask_positions = batch.get('mask_positions', None)

        # 1. Draw a latent. With posterior='sequence' the TRUE target sequence
        #    is what makes q(z|x,c) depend on x at all, so it is passed here and
        #    only here -- predict_masked_positions must not pass it.
        z, mu, log_var, prior_mu, prior_log_var = self.encode_precomputed_emb(
            ab_emb, ag_emb, des_emb, target_seq_ids=target_seq_ids,
        )

        # mu/log_var stay the POSTERIOR's, so the KL term and its metric are
        # unchanged; only what the decoder is handed changes.
        if not self.training and self.val_on_prior and prior_mu is not None:
            z = prior_mu + torch.randn_like(prior_mu) * torch.exp(0.5 * prior_log_var)

        # 2. Decode. `context_ids` is the masked sequence, so the decoder feeds
        #    itself the real residues outside the design region and only has to
        #    produce the hidden span; `target_ids` supplies ground truth for the
        #    teacher-forcing draws inside that span. Previously masked_seq_ids
        #    was passed as target_ids, which fed <mask> as the previous token.
        # In eval, forward() defaults teacher forcing to 0.0; when validation is
        # deliberately scoring the training computation it has to use the
        # training ratio too, or the two still are not the same thing.
        self.seqDecoder.force_parallel = force_parallel
        tf_ratio = (
            self.seqDecoder.teacher_forcing_ratio
            if force_parallel and not self.training else None
        )
        try:
            recon_sequence_logits, _ = self.seqDecoder(
                z,
                des_emb,
                ag_emb,
                target_ids=target_seq_ids,
                context_ids=masked_seq_ids,
                mask_positions=mask_positions,
                teacher_forcing_ratio=tf_ratio,
            )
        finally:
            self.seqDecoder.force_parallel = False

        # 3. Compute masked CVAE loss
        total_loss, recon_loss, kl_div = self.loss_function(
            recon_sequence_logits, target_seq_ids, mask_positions, mu, log_var,
            prior_mu, prior_log_var,
        )

        return total_loss, recon_loss, kl_div

    def loss_function(
            self, 
            recon_logits: Tensor, 
            target_seq: Tensor, 
            mask_positions: Optional[Tensor], 
            mu: Tensor, 
            log_var: Tensor,
            prior_mu: Optional[Tensor] = None,
            prior_log_var: Optional[Tensor] = None,
    ) -> Tuple[Tensor, Tensor, Tensor]:
        """Compute VAE loss specifically filtered by masked positions."""
        
        # [batch, seq_len, vocab_size] -> [batch, vocab_size, seq_len] for CrossEntropy
        recon_logits = recon_logits.permute(0, 2, 1) 
        
        # Calculate cross-entropy token by token
        unreduced_recon_loss = self.ce_loss(recon_logits, target_seq) # Shape: [batch, seq_len]

        # Apply loss ONLY to masked positions if a mask is provided
        if mask_positions is not None:
            mask_reshaped = mask_positions.bool()
            if mask_reshaped.any():
                recon_loss = unreduced_recon_loss[mask_reshaped].mean()
            else:
                recon_loss = torch.tensor(0.0, device=recon_logits.device, requires_grad=True)
        else:
            # Fallback to computing across all valid tokens
            recon_loss = unreduced_recon_loss.mean()

        # KL of the posterior from its prior. With posterior='sequence' that is
        # the learned p(z|c); with 'condition_only' prior_mu is None and this
        # falls back to N(0, I).
        kl_div = self.kl_div(mu, log_var, prior_mu, prior_log_var)

        # Total Loss
        total_loss = self.nll_weight * recon_loss + self.kl_weight * kl_div

        # PI Controller Update (Train only)
        if self.training:
            self.kl_weight = self.pi_controller(kl_div.detach())

        return total_loss, recon_loss, kl_div

    def training_step(self, batch: dict, batch_idx: int) -> Optional[Tensor]:
        """Training step with PCGrad."""
        loss, recon_loss, kl_div = self.model_step(batch, batch_idx)

        self.log("train_loss", loss, on_epoch=True, sync_dist=True)
        self.log("train_recon_loss", recon_loss, on_epoch=True, sync_dist=True)
        self.log("train_kl_div", kl_div, on_epoch=True, sync_dist=True)
        self.log("kl_weight", self.kl_weight, on_epoch=True, sync_dist=True)

        # Audit of what the decoder was actually fed; see seqDecoder.
        tf_frac = getattr(self.seqDecoder, "tf_fraction", None)
        if tf_frac is not None:
            self.log("tf_fraction", tf_frac, on_epoch=True, sync_dist=True)
        hid_frac = getattr(self.seqDecoder, "hidden_fraction", None)
        if hid_frac is not None:
            self.log("hidden_fraction", hid_frac, on_epoch=True, sync_dist=True)

        if not self.use_pcgrad:
            return loss

        # PCGrad multi-objective optimization workflow
        opt = self.optimizers()
        opt.optimizer.zero_grad()

        losses = [recon_loss, kl_div]
        opt.optimizer.pc_backward(losses)

        import torch.distributed as dist
        if self.trainer.strategy.__class__.__name__ == "DDPStrategy" and dist.is_initialized():
            for param in self.parameters():
                if param.grad is not None:
                    dist.all_reduce(param.grad.data, op=dist.ReduceOp.SUM)
                    param.grad.data /= dist.get_world_size()

        opt.optimizer.step()
        return loss

    def validation_step(self, batch: dict, batch_idx: int) -> Tensor:
        """Validation step."""
        # Two numbers, because they answer different questions and conflating
        # them is what made overfitting and exposure bias indistinguishable:
        #   val_recon_loss  - free-running sequential decoding, what inference
        #                     does. Drives EarlyStopping and checkpointing.
        #   val_recon_tf    - the parallel teacher-forced pass, i.e. exactly the
        #                     computation training minimises. Comparable to
        #                     train_recon_loss, so train vs val on THIS pair is
        #                     a clean generalisation gap with the decoding path
        #                     held fixed.
        # A large train/val_recon_tf gap means genuine overfitting; a small one
        # with val_recon_loss still high means error compounding in the loop.
        loss, recon_loss, kl_div = self.model_step(batch, batch_idx)

        self.log("val_loss", loss, on_epoch=True, sync_dist=True)
        self.log("val_recon_loss", recon_loss, on_epoch=True, sync_dist=True)
        self.log("val_kl_div", kl_div, on_epoch=True, sync_dist=True)

        _, recon_tf, _ = self.model_step(batch, batch_idx, force_parallel=True)
        self.log("val_recon_tf", recon_tf, on_epoch=True, sync_dist=True)
        
        return loss

    def predict_masked_positions(
            self,
            masked_seq_ids: Tensor,
            ab_emb: Optional[Tensor],
            ag_emb: Tensor,
            des_emb: Tensor,
            temperature: float = 1.0,
            greedy: bool = True
    ) -> Tuple[Tensor, List[str]]:
        """Inference wrapper to complete masks utilizing latent space."""
        with torch.inference_mode():
            # 1. Sample the latent from p(z|c). No target_seq_ids: the whole
            #    point of inference is that x is unknown, and with
            #    posterior='sequence' passing it would feed the model the chain
            #    it is designing.
            z, _, _, _, _ = self.encode_precomputed_emb(ab_emb, ag_emb, des_emb)

            # 2. Decode conditioned on latents and context. No ground truth and
            #    teacher forcing pinned to 0: the config value is a training-time
            #    knob, and applying it here would feed the model residues of the
            #    very chain it is designing.
            logits, _ = self.seqDecoder(
                z,
                des_emb,
                ag_emb,
                target_ids=None,
                teacher_forcing_ratio=0.0,
                context_ids=masked_seq_ids,
            )

            if greedy:
                predicted_ids = torch.argmax(logits, dim=-1)
            else:
                logits_scaled = logits / temperature
                probs = torch.softmax(logits_scaled, dim=-1)
                predicted_ids = torch.multinomial(
                    probs.view(-1, self.num_embeddings), 1
                ).view(probs.shape[0], probs.shape[1])

            # 3. Replace only the <mask> indices in the sequence
            completed_ids = masked_seq_ids.clone()
            mask_positions = (masked_seq_ids == self.mask_idx)
            completed_ids[mask_positions] = predicted_ids[mask_positions]

            completed_seqs = convert_ids2seqs(completed_ids.cpu().tolist())

            return completed_ids, completed_seqs

    def configure_optimizers(self) -> dict:
        """Optimizer logic using PCGrad if configured."""
        opt = torch.optim.Adam(self.parameters(), lr=self.learning_rate)

        if self.use_pcgrad:
            pcgrad_optimizer = PCGrad(opt)
            return {"optimizer": pcgrad_optimizer}
        else:
            return opt