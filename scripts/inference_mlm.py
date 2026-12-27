import os
import sys

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import argparse
import pickle
from typing import Dict, List, Optional, Tuple
import logging

import pandas as pd
import torch
import yaml
from omegaconf import OmegaConf, DictConfig
from tqdm import tqdm

from src.models.modules.maskedLanguageModel import MaskedLanguageModel
from src.models.modules.cvae_mlm import MaskedLanguageCVAE
from src.utils.constants import convert_seqs2ids, get_token2id

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

CHAIN_SEPARATOR = "|"
# <sos> + <sep> + <eos>
N_SPECIAL_TOKENS = 3


def _to_batch(emb: torch.Tensor, device: torch.device) -> torch.Tensor:
    """
    Give a stored embedding a batch dimension.

    extract_embedding.py writes `[D]` for `--embedding_type pooler` and `[L, D]`
    for `sequence`, so a single unsqueeze covers both; the decoder mean-pools
    anything per-token.
    """
    if emb.dim() in (1, 2):
        emb = emb.unsqueeze(0)
    elif emb.dim() != 3:
        raise ValueError(f"unexpected embedding shape {tuple(emb.shape)}")
    return emb.to(device)


class AntibodyMaskedInference:
    """Inference engine for masked language model-based antibody design."""

    def __init__(self, config_path: str):
        self.cfg = self._load_config(config_path)
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model = None
        self.results = []

    def _load_config(self, config_path: str) -> DictConfig:
        with open(config_path, "r") as f:
            raw_cfg = yaml.safe_load(f)
        return OmegaConf.create(raw_cfg)

    def _load_model(self, checkpoint_path: str) -> None:
        """Load the trained MLM model."""
        if not os.path.exists(checkpoint_path):
            raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")

        logger.info(f"Loading MLM from: {checkpoint_path}")
        self.model = MaskedLanguageCVAE.load_from_checkpoint(
            checkpoint_path,
            cfg=self.cfg,
            map_location=self.device
        )
        self.model = self.model.eval().to(self.device)
        logger.info(f"Model loaded on device: {self.device}")

    def _load_sequences(self, file_path: str) -> pd.DataFrame:
        """Load sequences from CSV."""
        df = pd.read_csv(file_path)
        required_cols = ['heavy_chain', 'light_chain', 'antigen', 'description', 'pdb_id']

        missing_cols = [col for col in required_cols if col not in df.columns]
        if missing_cols:
            raise ValueError(f"Missing columns in CSV: {missing_cols}")

        logger.info(f"Loaded {len(df)} sequences from {file_path}")
        return df

    def _load_embeddings(self, file_path: str) -> Dict:
        """Load embeddings from pickle file."""
        with open(file_path, "rb") as f:
            embeddings = pickle.load(f)
        logger.info(f"Loaded embeddings from {file_path}")
        return embeddings

    # ------------------------------------------------------------------
    # Sequence length / tokenization checks
    # ------------------------------------------------------------------

    @staticmethod
    def required_max_len(df: pd.DataFrame) -> int:
        """Token window needed to hold the longest heavy|light pair in `df`."""
        lengths = df['heavy_chain'].astype(str).str.len() + df['light_chain'].astype(str).str.len()
        return int(lengths.max()) + N_SPECIAL_TOKENS

    def report_lengths(self, df: pd.DataFrame) -> int:
        """Log the configured vs required token window and return the requirement."""
        heavy = df['heavy_chain'].astype(str).str.len()
        light = df['light_chain'].astype(str).str.len()
        required = self.required_max_len(df)
        configured = int(self.cfg.model.max_ab_seq_len)

        logger.info("heavy_chain length: max=%d mean=%.1f", heavy.max(), heavy.mean())
        logger.info("light_chain length: max=%d mean=%.1f", light.max(), light.mean())
        logger.info(
            "required max_ab_seq_len = %d (longest pair %d + %d special tokens)",
            required, required - N_SPECIAL_TOKENS, N_SPECIAL_TOKENS,
        )
        logger.info("configured cfg.model.max_ab_seq_len = %d", configured)

        n_truncated = int((heavy + light + N_SPECIAL_TOKENS > configured).sum())
        if n_truncated:
            logger.error(
                "%d/%d pairs (%.1f%%) do not fit the configured window and will be "
                "truncated.", n_truncated, len(df), 100.0 * n_truncated / len(df),
            )
        return required

    def _preflight(self, df: pd.DataFrame, chain_to_mask: str) -> None:
        """
        Fail before the loop if the window cannot hold the region to design.

        This is the check that was missing. A light-chain region starting past
        the end of the token tensor produced an empty PyTorch slice assignment -
        no error, no mask tokens written - so the "designed" light chain was just
        the truncated tail of the heavy chain.
        """
        required = self.report_lengths(df)
        configured = int(self.cfg.model.max_ab_seq_len)
        if configured >= required:
            return

        msg = (
            f"cfg.model.max_ab_seq_len={configured} is too small for this dataset: "
            f"{required} tokens are needed. Masking the {chain_to_mask} chain would "
            f"write into a truncated window"
        )
        if chain_to_mask.lower() == "light":
            msg += (
                " - for the light chain the region falls off the end entirely, "
                "producing zero mask tokens and an empty design"
            )
        msg += (
            f".\nSet max_ab_seq_len >= {required} and retrain: a model trained at "
            f"{configured} has never seen a token position beyond that, so raising "
            f"the value at inference alone gives untrained positions, not designs."
        )
        raise ValueError(msg)

    # ------------------------------------------------------------------
    # Masking
    # ------------------------------------------------------------------

    def _mask_chain_region(
            self,
            seq_ids: torch.Tensor,
            heavy_chain: str,
            light_chain: str,
            chain_to_mask: str,
            token2id: Dict[str, int],
    ) -> Tuple[torch.Tensor, int]:
        """
        Replace the requested chain with <mask>, anchored in *token* space.

        The separator is located by searching the token tensor rather than
        computed as `1 + len(heavy_chain)`, so this stays correct if the
        tokenizer ever stops being one token per character, and it detects
        truncation instead of silently clamping the slice.
        """
        chain = chain_to_mask.lower()
        if chain not in ("heavy", "light"):
            raise ValueError(f"Invalid chain_to_mask: {chain_to_mask}")

        if "<mask>" not in token2id:
            raise KeyError(
                "VOCAB has no '<mask>' token; the old fallback to <pad> made every "
                "padding slot look like a position to fill."
            )
        mask_token_id = token2id["<mask>"]
        if CHAIN_SEPARATOR not in token2id:
            raise KeyError(f"VOCAB has no '{CHAIN_SEPARATOR}' separator token.")
        sep_id = token2id[CHAIN_SEPARATOR]

        row = seq_ids[0]
        seq_len = row.numel()

        sep_hits = (row == sep_id).nonzero(as_tuple=True)[0]
        if sep_hits.numel() == 0:
            raise ValueError(
                f"chain separator '{CHAIN_SEPARATOR}' is not in the token tensor "
                f"(length {seq_len}). The pair needs "
                f"{len(heavy_chain) + len(light_chain) + N_SPECIAL_TOKENS} tokens but "
                f"max_ab_seq_len={self.cfg.model.max_ab_seq_len}, so the separator - "
                f"and the whole light chain - was truncated away."
            )
        sep_idx = int(sep_hits[0].item())

        expected_sep = 1 + len(heavy_chain)
        if sep_idx != expected_sep:
            logger.warning(
                "separator at token %d but heavy chain is %d residues (expected %d); "
                "tokenization may not be one token per residue",
                sep_idx, len(heavy_chain), expected_sep,
            )

        if chain == "heavy":
            start, end = 1, sep_idx
            expected_n = len(heavy_chain)
        else:
            start = sep_idx + 1
            end = start + len(light_chain)
            expected_n = len(light_chain)

        end = min(end, seq_len)
        if start >= seq_len:
            raise ValueError(
                f"{chain} chain region starts at token {start} but the tensor is only "
                f"{seq_len} long: the region is entirely outside the window. Raise "
                f"cfg.model.max_ab_seq_len (need "
                f"{len(heavy_chain) + len(light_chain) + N_SPECIAL_TOKENS})."
            )

        # Never overwrite structural tokens inside the region.
        region = torch.zeros(seq_len, dtype=torch.bool, device=row.device)
        region[start:end] = True
        protected = torch.zeros_like(region)
        for name in ("<pad>", "<eos>", "<sos>"):
            tid = token2id.get(name)
            if tid is not None:
                protected |= row == tid
        protected |= row == sep_id
        region &= ~protected

        n_masked = int(region.sum().item())
        if n_masked == 0:
            raise ValueError(
                f"no <mask> tokens written for the {chain} chain "
                f"(region [{start}:{end}] of a {seq_len}-token tensor). "
                f"Nothing would be predicted and the input would be returned as-is."
            )
        if n_masked < expected_n:
            raise ValueError(
                f"only {n_masked} of {expected_n} {chain}-chain residues fit in the "
                f"{seq_len}-token window; the design would be truncated. Raise "
                f"cfg.model.max_ab_seq_len to at least "
                f"{len(heavy_chain) + len(light_chain) + N_SPECIAL_TOKENS}."
            )

        seq_ids[0, region] = mask_token_id
        return seq_ids, n_masked

    def design_masked_region(
            self,
            full_sequence: str,
            chain_to_mask: str,  # "heavy" or "light"
            des_emb: torch.Tensor,
            antigen_emb: torch.Tensor,
            ab_emb: Optional[torch.Tensor] = None,
            temperature: float = 1.0,
            greedy: bool = True
    ) -> str:
        """
        Design a masked region of an antibody sequence.

        Args:
            full_sequence: Full antibody sequence (heavy|light)
            chain_to_mask: Which chain to mask ("heavy" or "light")
            des_emb: Description embedding
            antigen_emb: Antigen embedding
            ab_emb: Antibody embedding, only when the checkpoint conditions on
                "ab". It must come from embeddings extracted with
                --mask_chain <chain_to_mask>, never from the complete antibody.
            temperature: Sampling temperature
            greedy: Use greedy decoding if True

        Returns:
            Designed sequence with the masked region filled
        """
        token2id = get_token2id()

        # Parse heavy and light chains
        parts = full_sequence.split(CHAIN_SEPARATOR)
        if len(parts) != 2:
            raise ValueError(f"Invalid sequence format: {full_sequence}")

        heavy_chain, light_chain = parts

        # 1. Construct original unmasked sequence
        full_original_seq = heavy_chain + CHAIN_SEPARATOR + light_chain

        # 2. Convert to token IDs (add_sos=True adds <sos> at index 0)
        seq_ids = torch.tensor(
            convert_seqs2ids(
                [full_original_seq],
                add_sos=True,
                add_eos=True,
                max_length=self.cfg.model.max_ab_seq_len,
            )[0],
            dtype=torch.long
        ).unsqueeze(0).to(self.device)

        # 3. Mask the requested chain, anchored on the separator token
        seq_ids, n_masked = self._mask_chain_region(
            seq_ids, heavy_chain, light_chain, chain_to_mask, token2id
        )
        logger.debug(
            "masked %d tokens for the %s chain (len_h=%d len_l=%d window=%d)",
            n_masked, chain_to_mask, len(heavy_chain), len(light_chain), seq_ids.shape[1],
        )

        # Prepare embeddings
        des_emb = _to_batch(des_emb, self.device)
        antigen_emb = _to_batch(antigen_emb, self.device)
        ab_emb = _to_batch(ab_emb, self.device) if ab_emb is not None else None

        # Get predictions from model
        with torch.inference_mode():
            completed_ids, completed_seqs = self.model.predict_masked_positions(
                seq_ids,
                ab_emb,
                antigen_emb,
                des_emb,
                temperature=temperature,
                greedy=greedy
            )

        return completed_seqs[0]

    def run_inference(
            self,
            checkpoint_path: str,
            test_csv_path: str = None,
            description_pkl_path: str = None,
            antigen_pkl_path: str = None,
            antibody_pkl_path: str = None,
            output_path: str = None,
            chain_to_mask: str = "heavy",
            temperature: float = 1.0
    ) -> pd.DataFrame:
        """
        Run inference to design masked antibody regions.

        Args:
            checkpoint_path: Path to trained MLM checkpoint
            test_csv_path: Path to test CSV
            description_pkl_path: Path to description embeddings
            antigen_pkl_path: Path to antigen embeddings
            antibody_pkl_path: Path to *masked* antibody embeddings, required only
                when the checkpoint conditions on "ab"
            output_path: Where to save results
            chain_to_mask: Which chain to design ("heavy" or "light")
            temperature: Sampling temperature

        Returns:
            DataFrame with results
        """
        # Load model
        self._load_model(checkpoint_path)

        # Load data
        # 1. Safely grab the 'data' subset of your config (default to empty dict if missing)
        data_cfg = self.cfg.get("data", {})

        # 2. Get the specific paths using the correct YAML keys
        test_csv_path = test_csv_path or data_cfg.get("test_csv", "../datasets/abdes/test.csv")
        description_pkl_path = description_pkl_path or data_cfg.get("ab_description_embedding_path", "../datasets/abdes/.pkl")
        antigen_pkl_path = antigen_pkl_path or data_cfg.get("ag_embedding_path", "../datasets/abdes/.pkl")
        sequence_df = self._load_sequences(test_csv_path)

        # 3. Fail now, loudly, if the token window cannot hold the design region
        self._preflight(sequence_df, chain_to_mask)

        des_embs = self._load_embeddings(description_pkl_path)
        antigen_embs = self._load_embeddings(antigen_pkl_path)

        needs_ab = "ab" in getattr(self.model, "latent_condition", [])
        ab_embs = None
        if needs_ab:
            antibody_pkl_path = antibody_pkl_path or data_cfg.get("ab_embedding_path", None)
            if not antibody_pkl_path:
                raise ValueError(
                    "This checkpoint conditions on the antibody embedding "
                    "(cfg.model.latent_condition includes 'ab') but no antibody "
                    "pickle was given. Pass --antibody_pkl with embeddings built by "
                    f"`extract_embedding.py --mask_chain {chain_to_mask}`, or retrain "
                    "with latent_condition: [ag, des]. Passing zeros here - as this "
                    "script used to - feeds the encoder a vector it never saw in "
                    "training, and the model falls back to germline consensus."
                )
            ab_embs = self._load_embeddings(antibody_pkl_path)
        elif antibody_pkl_path:
            logger.warning(
                "--antibody_pkl given but the checkpoint does not condition on 'ab'; ignoring."
            )

        self.results = []
        logger.info(f"Starting inference for {chain_to_mask} chain design...")
        n_failed = 0

        for idx, row in tqdm(sequence_df.iterrows(), total=len(sequence_df), desc="Designing antibodies"):
            try:
                pdb_id = row['pdb_id']
                antigen_key = row['antigen']

                # Get embeddings
                if pdb_id not in des_embs:
                    logger.warning(f"Description embedding not found for PDB: {pdb_id}")
                    n_failed += 1
                    continue

                if antigen_key not in antigen_embs:
                    logger.warning(f"Antigen embedding not found for: {antigen_key}")
                    n_failed += 1
                    continue

                des_emb = torch.tensor(des_embs[pdb_id], dtype=torch.float32)
                antigen_emb = torch.tensor(antigen_embs[antigen_key], dtype=torch.float32)

                ab_emb = None
                if needs_ab:
                    ab_key = (row['heavy_chain'], row['light_chain'])
                    if ab_key not in ab_embs:
                        logger.warning(f"Antibody embedding not found for PDB: {pdb_id}")
                        n_failed += 1
                        continue
                    ab_emb = torch.tensor(ab_embs[ab_key], dtype=torch.float32)

                # Original full sequence
                original_seq = row['heavy_chain'] + CHAIN_SEPARATOR + row['light_chain']

                # Design masked region
                designed_seq = self.design_masked_region(
                    original_seq,
                    chain_to_mask=chain_to_mask,
                    des_emb=des_emb,
                    antigen_emb=antigen_emb,
                    ab_emb=ab_emb,
                    temperature=temperature,
                    greedy=True
                )

                # Parse designed sequence
                if CHAIN_SEPARATOR in designed_seq:
                    des_heavy, des_light = designed_seq.split(CHAIN_SEPARATOR, 1)
                else:
                    des_heavy, des_light = designed_seq, ""

                # A design that came back empty means nothing was generated; do not
                # let it into the results where it scores as a valid prediction.
                designed_target = des_light if chain_to_mask.lower() == "light" else des_heavy
                if not designed_target.strip():
                    raise ValueError(
                        f"empty {chain_to_mask} chain in the decoded output "
                        f"({designed_seq[:60]!r}); nothing was generated"
                    )

                # Store result
                result = {
                    'pdb_id': pdb_id,
                    'gt_heavy': row['heavy_chain'],
                    'gt_light': row['light_chain'],
                    'designed_heavy': des_heavy,
                    'designed_light': des_light,
                    'chain_masked': chain_to_mask,
                    'antigen': row['antigen'],
                    'description': row['description'],
                    'full_designed': designed_seq
                }

                self.results.append(result)

            except Exception as e:
                logger.error(f"Error processing sequence {idx} (PDB: {row.get('pdb_id', 'N/A')}): {e}")
                n_failed += 1
                continue

        if n_failed:
            logger.warning("%d/%d sequences produced no design", n_failed, len(sequence_df))

        results_df = pd.DataFrame(self.results)

        if output_path:
            self.save_results(results_df, output_path)

        return results_df

    def save_results(self, results_df: pd.DataFrame, output_path: str) -> None:
        """Save results to CSV."""
        os.makedirs(os.path.dirname(output_path) if os.path.dirname(output_path) else '.', exist_ok=True)
        results_df.to_csv(output_path, index=False)
        logger.info(f"Saved {len(results_df)} results to: {output_path}")

    def print_sample_results(self, results_df: pd.DataFrame, n_samples: int = 5) -> None:
        """Print sample results."""
        logger.info(f"\n=== Sample Results ({n_samples}) ===")
        for idx, row in results_df.head(n_samples).iterrows():
            chain = row['chain_masked']
            print(f"\nPDB: {row['pdb_id']}")
            print(f"GT {chain.upper()}: {row[f'gt_{chain}'][:60]}")
            print(f"Designed:     {row[f'designed_{chain}'][:60]}")


def parse_arguments():
    parser = argparse.ArgumentParser(description="Masked Language Model Inference for Antibody Design")

    parser.add_argument(
        "--config", "-c",
        type=str,
        default="configs/training.yaml",
        help="Path to config file"
    )

    parser.add_argument(
        "--checkpoint",
        type=str,
        default=None,
        help="Path to trained MLM checkpoint (not needed with --report_lengths)"
    )

    parser.add_argument(
        "--test_csv",
        type=str,
        default=None,
        help="Path to test CSV file"
    )

    parser.add_argument(
        "--description_pkl",
        type=str,
        default=None,
        help="Path to description embeddings pickle file"
    )

    parser.add_argument(
        "--antigen_pkl",
        type=str,
        default=None,
        help="Path to antigen embeddings pickle file"
    )

    parser.add_argument(
        "--antibody_pkl",
        type=str,
        default=None,
        help="Path to MASKED antibody embeddings, only for checkpoints whose "
             "cfg.model.latent_condition includes 'ab'"
    )

    parser.add_argument(
        "--output",
        type=str,
        default="inference_results/mlm_design_results.csv",
        help="Output path for results CSV"
    )

    parser.add_argument(
        "--chain",
        type=str,
        choices=["heavy", "light"],
        default="heavy",
        help="Which chain to design"
    )

    parser.add_argument(
        "--temperature",
        type=float,
        default=1.0,
        help="Sampling temperature"
    )

    parser.add_argument(
        "--report_lengths",
        action="store_true",
        help="Print the token window the dataset needs vs the configured "
             "max_ab_seq_len, then exit without loading a checkpoint"
    )

    return parser.parse_args()


if __name__ == "__main__":
    args = parse_arguments()

    # Create inference engine
    inference = AntibodyMaskedInference(args.config)

    if args.report_lengths:
        data_cfg = inference.cfg.get("data", {})
        csv_path = args.test_csv or data_cfg.get("test_csv", "../datasets/abdes/test.csv")
        inference.report_lengths(inference._load_sequences(csv_path))
        sys.exit(0)

    if not args.checkpoint:
        raise SystemExit("--checkpoint is required unless --report_lengths is given")

    # Run inference
    results_df = inference.run_inference(
        checkpoint_path=args.checkpoint,
        test_csv_path=args.test_csv,
        description_pkl_path=args.description_pkl,
        antigen_pkl_path=args.antigen_pkl,
        antibody_pkl_path=args.antibody_pkl,
        output_path=args.output,
        chain_to_mask=args.chain,
        temperature=args.temperature
    )

    # Print sample results
    if len(results_df) > 0:
        inference.print_sample_results(results_df, n_samples=5)
        logger.info(f"\nTotal designed: {len(results_df)}")
    else:
        logger.warning("No results generated!")