import pickle
import os
import pandas as pd
import torch
import numpy as np
from torch.utils.data import Dataset
from tqdm import tqdm
import rootutils

from src.utils.constants import convert_seqs2ids, get_token2id, VOCAB

root_dir = os.path.abspath(__file__)
root = rootutils.setup_root(root_dir, pythonpath=True)

#: <sos>, the '|' chain separator, and <eos>.
N_SPECIAL_TOKENS = 3

MASK_STRATEGIES = ("random", "heavy", "light", "both", "cdrh3")

#: 'cdrh3' masks only the CDR-H3 loop of the heavy chain, which is the task the
#: comparison baselines (AntibodyDesignBFN, ABOPD, AAMFM) all run. It needs CDR
#: windows, so the dataset annotates each heavy chain through src.utils.cdr and
#: DROPS items it cannot annotate rather than masking an arbitrary window -- a
#: misplaced window overlaps the near-invariant framework anchors and inflates
#: recovery.

#: How the description embedding is served. Anything but "real" is an ablation.
#:
#: * real     - the description of this antibody
#: * zero     - a zero vector: the channel is present but carries nothing
#: * shuffle  - another item's description, drawn by a fixed permutation
#:
#: "shuffle" is the control that separates *using the text* from *using the fact
#: that text is there*. A model that scores the same on real and shuffled
#: descriptions is not reading them.
DESCRIPTION_MODES = ("real", "zero", "shuffle")


def load_embeddings(file_path):
    """Load embeddings from a pickle file."""
    with open(file_path, "rb") as f:
        embeddings = pickle.load(f)
    return embeddings


def load_sequences(file_path):
    """Load sequences from a CSV file."""
    df = pd.read_csv(file_path)
    return {
        "heavy_chain": df['heavy_chain'].values,
        "light_chain": df['light_chain'].values,
        "antigen": df['antigen'].values,
        "description": df['description'].values,
        "pdb_id": df['pdb_id'].values
    }


class MaskedAntibodyDataset(Dataset):
    """
    Dataset for masked language modeling on antibody sequences.

    Masks a region (heavy chain, light chain, or a scattered fraction) and
    creates training targets for predicting the masked positions.
    """

    def __init__(
            self,
            ab_embedding_path: str,
            ag_embedding_path: str,
            ab_description_embedding_path: str,
            abset_path: str,
            mask_strategy: str = "random",  # "random", "heavy", "light", "both"
            mask_ratio: float = 0.15,
            max_ab_seq_len: int = 256,
            require_ab_embedding: bool = True,
            des_dimen: int = 768,
            strict_lengths: bool = False,
            description_mode: str = "real",
            description_seed: int = 0,
            cdr_scheme: str = "chothia",
            allow_motif_cdr: bool = False,
    ):
        """
        Initialize the masked dataset.

        Args:
            ab_embedding_path: Path to antibody embeddings
            ag_embedding_path: Path to antigen embeddings
            ab_description_embedding_path: Path to description embeddings
            abset_path: Path to sequence CSV
            mask_strategy: How to mask sequences
            mask_ratio: Fraction of tokens to mask (for "random" strategy)
            max_ab_seq_len: Maximum sequence length
            require_ab_embedding: Load and serve the antibody embedding. Leave
                False unless the model conditions on it: it is IgBert's
                embedding of the complete antibody, so it contains the chain
                being designed. When False the antibody pickle is not read at
                all and items are no longer filtered on its keys, which usually
                admits more rows.
            des_dimen: Width of the description embedding, used for the
                zero-vector fallback when a pdb_id has none. Previously
                hard-coded to 768, which produced a silent shape mismatch for
                any other encoder.
            strict_lengths: Raise at construction if any antibody pair does not
                fit in `max_ab_seq_len`. `convert_seqs2ids` does not truncate,
                so an over-long pair yields a longer tensor and only surfaces as
                a confusing collate error much later.
            description_mode: 'real', 'zero', or 'shuffle'. See DESCRIPTION_MODES.
            description_seed: Seed for the 'shuffle' permutation, so the control
                is reproducible across runs and ranks.
            cdr_scheme: Numbering scheme for mask_strategy='cdrh3'.
            allow_motif_cdr: Permit the regex fallback when ANARCI is absent.
                Default False: a motif window and an ANARCI window are not the
                same window, so mixing them inside one recovery average mixes
                two definitions of the region being scored. Set True only for a
                smoke test, never for a reported number.
        """
        if mask_strategy not in MASK_STRATEGIES:
            raise ValueError(
                f"mask_strategy={mask_strategy!r} is not one of {list(MASK_STRATEGIES)}"
            )
        if description_mode not in DESCRIPTION_MODES:
            raise ValueError(
                f"description_mode={description_mode!r} is not one of "
                f"{list(DESCRIPTION_MODES)}"
            )
        if not 0.0 < mask_ratio <= 1.0:
            raise ValueError(f"mask_ratio={mask_ratio} must be in (0, 1]")
        self.cdr_scheme = cdr_scheme
        self.allow_motif_cdr = allow_motif_cdr
        #: heavy-chain sequence -> (start, end) of CDR-H3, filled when
        #: mask_strategy == 'cdrh3'.
        self.cdr_h3_spans: dict = {}
        self.cdr_method: Optional[str] = None

        abset_path = os.path.join(root, abset_path)
        ag_embedding_path = os.path.join(root, ag_embedding_path)
        ab_description_embedding_path = os.path.join(root, ab_description_embedding_path)

        self.require_ab_embedding = require_ab_embedding
        self.des_dimen = des_dimen
        self.description_mode = description_mode

        # Load embeddings. The antibody pickle is the largest of the three and
        # is only read when the model actually conditions on it.
        if require_ab_embedding:
            ab_embedding_path = os.path.join(root, ab_embedding_path)
            self.ab_embedding = load_embeddings(ab_embedding_path)
        else:
            self.ab_embedding = None
        self.ag_embedding = load_embeddings(ag_embedding_path)
        self.ab_description_embedding = load_embeddings(ab_description_embedding_path)

        # Load sequences
        sequence_df = load_sequences(abset_path)

        # Create pairs
        self.pairs = [
            {
                "heavy_chain": h,
                "light_chain": l,
                "antigen": ag,
                "description": d,
                "pdb_id": pdb_id,
                "antibody_key": (h, l),
                "antigen_key": ag
            }
            for h, l, ag, d, pdb_id in tqdm(
                zip(
                    sequence_df["heavy_chain"],
                    sequence_df["light_chain"],
                    sequence_df["antigen"],
                    sequence_df["description"],
                    sequence_df["pdb_id"]
                ),
                desc="Loading masked dataset"
            )
            # A blank chain used to be excluded as a side effect of the
            # `(h, l) in ab_embedding` lookup. With require_ab_embedding=False
            # that lookup is gone, so NaN is rejected explicitly -- otherwise it
            # reaches len() and raises deep inside __getitem__.
            if isinstance(h, str) and h and isinstance(l, str) and l
            and ag in self.ag_embedding
            and (not require_ab_embedding or (h, l) in self.ab_embedding)
        ]

        n_rows = len(sequence_df["pdb_id"])
        if not self.pairs:
            raise ValueError(
                f"no usable items from {abset_path}: none of its {n_rows} rows had "
                f"an antigen embedding"
                + ("" if not require_ab_embedding else " and an antibody embedding")
                + ". Check that the embedding pickles were built from this CSV."
            )
        print(
            f"kept {len(self.pairs)}/{n_rows} rows "
            f"(require_ab_embedding={require_ab_embedding})"
        )

        self.mask_strategy = mask_strategy
        self.mask_ratio = mask_ratio
        self.max_ab_seq_len = max_ab_seq_len

        # Get token IDs
        self.token2id = get_token2id()  # Store as class attribute for easier access later
        if "<mask>" not in self.token2id:
            raise KeyError(
                "VOCAB has no '<mask>' token. The old fallback to <pad> made every "
                "padding slot indistinguishable from a position to be predicted."
            )
        self.mask_idx = self.token2id["<mask>"]
        self.pad_idx = self.token2id["<pad>"]
        self.sep_idx = self.token2id["|"]

        if self.mask_strategy == "cdrh3":
            self._annotate_cdr_h3()

        # How many descriptions are actually present. A run where most of these
        # are the zero fallback is a no-text ablation whether or not it was meant
        # to be one, so this is reported rather than left to be discovered.
        self.n_missing_description = sum(
            1 for p in self.pairs if p["pdb_id"] not in self.ab_description_embedding
        )
        if self.n_missing_description:
            frac = 100.0 * self.n_missing_description / len(self.pairs)
            print(
                f"WARNING: {self.n_missing_description}/{len(self.pairs)} items "
                f"({frac:.1f}%) have no description embedding and will receive a "
                f"zero vector of width {des_dimen}."
            )
        if description_mode != "real":
            print(
                f"description_mode={description_mode!r}: this run is a text-"
                f"conditioning ablation, not a normal run."
            )

        # Fixed permutation for the shuffle control: item i is served item
        # perm[i]'s description. Built once so every epoch, rank and worker
        # agrees, and derangement-checked so an item cannot keep its own text.
        self._des_perm = None
        if description_mode == "shuffle":
            n = len(self.pairs)
            rng = np.random.default_rng(description_seed)
            perm = rng.permutation(n)
            if n > 1:
                fixed = np.nonzero(perm == np.arange(n))[0]
                for i in fixed:
                    j = (i + 1) % n
                    perm[i], perm[j] = perm[j], perm[i]
            self._des_perm = perm

        # Validate that every pair fits in the token window.
        if strict_lengths:
            needed = [
                len(p["heavy_chain"]) + len(p["light_chain"]) + N_SPECIAL_TOKENS
                for p in self.pairs
            ]
            worst = int(max(needed))
            n_over = sum(1 for v in needed if v > max_ab_seq_len)
            if n_over:
                raise ValueError(
                    f"{n_over} of {len(self.pairs)} antibody pairs need more than "
                    f"max_ab_seq_len={max_ab_seq_len} tokens; the longest needs "
                    f"{worst}. convert_seqs2ids does not truncate, so these produce "
                    f"longer tensors and fail in the collate function. Set "
                    f"cfg.model.max_ab_seq_len to at least {worst} (round up to a "
                    f"multiple of upsampler.stride ** upsampler.num_deconv_layers, "
                    f"normally 8) in BOTH the training and testing configs, or drop "
                    f"the offending rows from the CSV."
                )
            print(f"length check passed: longest pair needs {worst}/{max_ab_seq_len} tokens")

    def __len__(self):
        return len(self.pairs)

    def _get_description(self, idx: int) -> torch.Tensor:
        """The description embedding this item should be served."""
        if self.description_mode == "zero":
            return torch.zeros(self.des_dimen)

        source_idx = idx if self._des_perm is None else int(self._des_perm[idx])
        pdb_id = self.pairs[source_idx]["pdb_id"]
        emb = self.ab_description_embedding.get(pdb_id)
        if emb is None:
            return torch.zeros(self.des_dimen)
        emb = torch.as_tensor(emb)
        if emb.shape[-1] != self.des_dimen:
            raise ValueError(
                f"description embedding for {pdb_id!r} has width {emb.shape[-1]} but "
                f"cfg.model.des_dimen is {self.des_dimen}."
            )
        return emb

    def __getitem__(self, idx):
        item = self.pairs[idx]

        # Get full antibody sequence
        full_seq = item["heavy_chain"] + "|" + item["light_chain"]

        # Create target sequence (original)
        target_ids = torch.tensor(
            convert_seqs2ids([full_seq], add_sos=True, add_eos=True, max_length=self.max_ab_seq_len)[0],
            dtype=torch.long
        )

        # Create masked sequence and mask positions
        masked_ids, mask_positions = self._create_masked_sequence(full_seq, target_ids)

        out = {
            "pdb_id": item["pdb_id"],
            "ab_sequence_heavy": item["heavy_chain"],
            "ab_sequence_light": item["light_chain"],
            "ab_sequences": full_seq,
            "antigen": item["antigen"],
            "description": item["description"],

            "masked_seq_ids": masked_ids,
            "target_seq_ids": target_ids,
            "mask_positions": mask_positions,

            "ag_embedding": self.ag_embedding[item["antigen_key"]].clone().detach().to(dtype=torch.float32),
            "des_embedding": self._get_description(idx).clone().detach().to(dtype=torch.float32),
        }
        # Served only when the model conditions on it, so that an accidental
        # dependency on the full-antibody embedding fails loudly with a KeyError
        # instead of quietly leaking the answer.
        if self.require_ab_embedding:
            out["ab_embedding"] = (
                self.ab_embedding[item["antibody_key"]].clone().detach().to(dtype=torch.float32)
            )
        return out

    def _annotate_cdr_h3(self) -> None:
        """
        Locate CDR-H3 in every heavy chain and drop the items that cannot be
        annotated.

        Dropping is deliberate. The alternative - masking a guessed window -
        puts framework positions inside the designed region, and framework
        positions are near-invariant, so every such item quietly raises the
        reported recovery. An item that cannot be annotated is removed and
        counted instead.
        """
        from src.utils.cdr import cdr_h3, CDRError, available_methods

        methods = available_methods()
        if not (methods["abnumber"] or methods["anarci"]) and not self.allow_motif_cdr:
            raise RuntimeError(
                "mask_strategy='cdrh3' needs ANARCI to assign CDR windows, and "
                "neither abnumber nor anarci is importable here.\n"
                "  conda install -c bioconda anarci abnumber\n"
                "Pass allow_motif_cdr=True to use the regex fallback instead, but "
                "note that a motif window and an ANARCI window are not the same "
                "window: recovery over the two is not comparable, so use it only "
                "for a smoke test."
            )

        kept, dropped, reasons = [], 0, {}
        seen_methods = set()
        for pair in self.pairs:
            heavy = pair["heavy_chain"]
            try:
                lo, hi, method = cdr_h3(
                    heavy, scheme=self.cdr_scheme, allow_motif=self.allow_motif_cdr
                )
            except CDRError as exc:
                dropped += 1
                key = str(exc).splitlines()[-1][:80]
                reasons[key] = reasons.get(key, 0) + 1
                continue
            self.cdr_h3_spans[heavy] = (lo, hi)
            seen_methods.add(method)
            kept.append(pair)

        if not kept:
            raise ValueError(
                f"mask_strategy='cdrh3' annotated none of {len(self.pairs)} heavy "
                f"chains. Reasons: {reasons}"
            )

        if len(seen_methods) > 1:
            raise RuntimeError(
                f"CDR windows came from more than one method {sorted(seen_methods)}. "
                f"Those are different window definitions and recovery over them is "
                f"not comparable. Install ANARCI so every sequence takes the same "
                f"path."
            )
        self.cdr_method = next(iter(seen_methods))

        lengths = [hi - lo for lo, hi in self.cdr_h3_spans.values()]
        lengths.sort()
        print(
            f"CDR-H3 annotated by {self.cdr_method!r} ({self.cdr_scheme}): "
            f"kept {len(kept)}/{len(self.pairs)}, dropped {dropped}; "
            f"H3 length min={lengths[0]} median={lengths[len(lengths) // 2]} "
            f"max={lengths[-1]}"
        )
        if dropped:
            for reason, n in sorted(reasons.items(), key=lambda kv: -kv[1])[:3]:
                print(f"    {n:>5} x {reason}")
        if self.cdr_method == "motif":
            print(
                "    WARNING: these are regex windows, not ANARCI windows. Do not "
                "report a recovery figure measured on them."
            )
        self.pairs = kept

    def _create_masked_sequence(
            self,
            full_seq: str,
            target_ids: torch.Tensor
    ) -> tuple:
        """
        Create masked sequence based on masking strategy.

        Args:
            full_seq: Full sequence string (heavy|light)
            target_ids: Original sequence IDs

        Returns:
            masked_ids: Masked sequence IDs
            mask_positions: Binary mask (1 where masked, 0 otherwise)
        """
        masked_ids = target_ids.clone()
        mask_positions = torch.zeros_like(target_ids, dtype=torch.bool)

        token2id = self.token2id
        sep_token_id = self.sep_idx

        # Find separator position (where '|' is)
        sep_hits = (target_ids == sep_token_id).nonzero(as_tuple=True)[0]
        sep_idx = int(sep_hits[0].item()) if sep_hits.numel() else -1
        if sep_idx < 0:
            raise ValueError(
                f"the '|' separator is not in the token window for a pair of length "
                f"{len(full_seq)}; the light chain was truncated away. Raise "
                f"cfg.model.max_ab_seq_len, or construct the dataset with "
                f"strict_lengths=True to catch this at startup."
            )

        # Positions that must never be masked: they are structure, not content.
        protected = torch.zeros_like(mask_positions)
        for name in ("<sos>", "<eos>", "<pad>"):
            protected |= target_ids == token2id[name]
        protected |= target_ids == sep_token_id

        if self.mask_strategy == "random":
            # Randomly mask tokens (excluding special tokens)
            maskable_positions = (~protected).nonzero(as_tuple=True)[0].tolist()
            num_to_mask = max(1, int(len(maskable_positions) * self.mask_ratio))
            if maskable_positions:
                mask_idxs = np.random.choice(
                    maskable_positions,
                    size=min(num_to_mask, len(maskable_positions)),
                    replace=False,
                )
                for idx in mask_idxs:
                    masked_ids[idx] = self.mask_idx
                    mask_positions[idx] = True

        elif self.mask_strategy == "cdrh3":
            # Token layout is <sos> HEAVY | LIGHT <eos>, so a heavy-chain index
            # i sits at token i + 1.
            heavy = full_seq.split("|", 1)[0]
            span = self.cdr_h3_spans.get(heavy)
            if span is None:
                raise KeyError(
                    "no CDR-H3 span for this heavy chain. _annotate_cdr_h3 drops "
                    "un-annotatable items, so reaching here means self.pairs was "
                    "modified after construction."
                )
            lo, hi = span
            start, end = lo + 1, hi + 1
            if end > sep_idx:
                raise ValueError(
                    f"CDR-H3 window [{lo}:{hi}] runs past the chain separator at "
                    f"token {sep_idx}; the heavy chain was truncated. Raise "
                    f"cfg.model.max_ab_seq_len."
                )
            region = torch.zeros_like(mask_positions)
            region[start:end] = True
            region &= ~protected
            masked_ids[region] = self.mask_idx
            mask_positions |= region

        else:
            if self.mask_strategy == "heavy":
                chain = "heavy"
            elif self.mask_strategy == "light":
                chain = "light"
            else:  # "both": alternate per item
                chain = "heavy" if np.random.randint(0, 2) == 0 else "light"

            if chain == "heavy":
                start, end = 1, sep_idx
            else:
                start, end = sep_idx + 1, len(target_ids)

            region = torch.zeros_like(mask_positions)
            region[start:end] = True
            region &= ~protected

            masked_ids[region] = self.mask_idx
            mask_positions |= region

        if not bool(mask_positions.any()):
            raise ValueError(
                f"no positions were masked for a {len(full_seq)}-residue pair with "
                f"mask_strategy={self.mask_strategy!r}. The loss is computed only "
                f"over masked positions, so this item would contribute nothing."
            )

        return masked_ids, mask_positions.long()
