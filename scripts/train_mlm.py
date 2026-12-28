import os
import sys

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import logging
from collections import Counter
from functools import partial

import hydra
import numpy as np
from omegaconf import DictConfig, OmegaConf
import rootutils
import torch
torch.set_float32_matmul_precision('medium')
from torch.utils.data import DataLoader, Subset, random_split
from pytorch_lightning import LightningDataModule, Trainer, callbacks, seed_everything

# os.environ["CUDA_VISIBLE_DEVICES"] = '0'
root_dir = os.path.abspath(__file__)
root = rootutils.setup_root(root_dir, indicator='train_mlm.py', pythonpath=True)

from src.models.modules.cvae_mlm import MaskedLanguageCVAE
from src.data.masked_dataset import MaskedAntibodyDataset

logger = logging.getLogger(__name__)


def collate_batch(batch, pad_idx):
    """
    Collate masked-LM items.

    `MaskedAntibodyDataset` already pads every item to `max_ab_seq_len`, so this
    stacks rather than pads; a length mismatch is therefore a bug and is raised
    instead of being papered over by pad_sequence.
    """
    lengths = {item['masked_seq_ids'].numel() for item in batch}
    if len(lengths) != 1:
        raise ValueError(
            f"items in this batch have different lengths {sorted(lengths)}; "
            f"the dataset should pad everything to max_ab_seq_len"
        )

    out = {
        'pdb_id': [item['pdb_id'] for item in batch],
        'ab_sequences': [item['ab_sequences'] for item in batch],
        'antigen': [item['antigen'] for item in batch],
        'masked_seq_ids': torch.stack([item['masked_seq_ids'] for item in batch]),
        'target_seq_ids': torch.stack([item['target_seq_ids'] for item in batch]),
        'mask_positions': torch.stack([item['mask_positions'] for item in batch]),
        'ag_embedding': torch.stack([item['ag_embedding'] for item in batch]),
        'des_embedding': torch.stack([item['des_embedding'] for item in batch]),
    }
    # Present only when the dataset was built with require_ab_embedding=True.
    if 'ab_embedding' in batch[0]:
        out['ab_embedding'] = torch.stack([item['ab_embedding'] for item in batch])
    return out


def grouped_split(groups, train_frac: float, seed: int):
    """
    Split indices so that no group (antigen) appears in both halves.

    A plain `random_split` puts the same antigen — often the same antibody with
    a one-residue difference — in train and val, so `val_loss` measures
    memorisation. `EarlyStopping` and `ModelCheckpoint` both key on `val_loss`,
    so that choice decides which weights get kept.
    """
    counts = Counter(groups)
    uniq = sorted(counts)
    rng = np.random.default_rng(seed)
    rng.shuffle(uniq)

    target = int(train_frac * len(groups))
    train_groups, n = set(), 0
    for g in uniq:
        if n >= target:
            break
        train_groups.add(g)
        n += counts[g]

    train_idx = [i for i, g in enumerate(groups) if g in train_groups]
    val_idx = [i for i, g in enumerate(groups) if g not in train_groups]
    return train_idx, val_idx


class MaskedDataModule(LightningDataModule):
    """Data module for masked language modeling."""

    def __init__(self, cfg: DictConfig):
        super().__init__()
        self.cfg = cfg
        self.batch_size = cfg.data.batch_size
        self.num_workers = cfg.data.num_workers
        self.seed = cfg.seed

        # mask_strategy must be explicit. It was previously
        # `cfg.model.get('mask_strategy', 'random')`, and because no config set
        # the key, every run silently trained on scattered 15% masking while
        # inference masked a whole chain.
        if 'mask_strategy' not in cfg.model:
            raise KeyError(
                "cfg.model.mask_strategy is not set. Use 'both' for chain "
                "design (masks the whole heavy or whole light chain per item), "
                "or 'random' only for an infilling ablation."
            )
        self.mask_strategy = cfg.model.mask_strategy
        self.mask_ratio = cfg.model.get('mask_ratio', 0.15)
        self.split_by = cfg.data.get('split_by', 'antigen')
        if self.split_by not in ('antigen', 'random'):
            raise ValueError(f"cfg.data.split_by={self.split_by!r} must be 'antigen' or 'random'")

        # The antibody embedding is only loaded when the model conditions on it.
        self.require_ab_embedding = 'ab' in list(
            cfg.model.get('latent_condition', ['ag', 'des'])
        )

        # Text-conditioning ablations. 'real' is a normal run; 'zero' serves a
        # zero vector; 'shuffle' serves another item's description. Comparing
        # 'real' against 'shuffle' is what separates using the text from using
        # the fact that text is present.
        self.description_mode = cfg.data.get('description_mode', 'real')
        self.description_seed = cfg.data.get('description_seed', cfg.seed)
        # Only read when mask_strategy == 'cdrh3'.
        self.cdr_scheme = cfg.data.get('cdr_scheme', 'chothia')
        self.allow_motif_cdr = cfg.data.get('allow_motif_cdr', False)

        self.dataset = None
        self.train_dataset = None
        self.val_dataset = None
        self.collate_fn = None

    def setup(self, stage=None):
        if self.dataset is not None:
            return

        self.dataset = MaskedAntibodyDataset(
            ab_embedding_path=self.cfg.data.ab_embedding_path,
            ag_embedding_path=self.cfg.data.ag_embedding_path,
            ab_description_embedding_path=self.cfg.data.ab_description_embedding_path,
            abset_path=self.cfg.data.abset_path,
            mask_strategy=self.mask_strategy,
            mask_ratio=self.mask_ratio,
            max_ab_seq_len=self.cfg.model.max_ab_seq_len,
            require_ab_embedding=self.require_ab_embedding,
            des_dimen=self.cfg.model.des_dimen,
            strict_lengths=True,
            description_mode=self.description_mode,
            description_seed=self.description_seed,
            cdr_scheme=self.cdr_scheme,
            allow_motif_cdr=self.allow_motif_cdr,
        )
        self.collate_fn = partial(collate_batch, pad_idx=self.dataset.pad_idx)

        n = len(self.dataset)
        train_frac = self.cfg.data.train_size

        if self.split_by == 'antigen':
            groups = [p["antigen"] for p in self.dataset.pairs]
            train_idx, val_idx = grouped_split(groups, train_frac, self.seed)
            if not val_idx or not train_idx:
                raise ValueError(
                    f"antigen-grouped split produced {len(train_idx)}/{len(val_idx)} "
                    f"items. There are only {len(set(groups))} distinct antigens; "
                    f"set cfg.data.split_by=random if that is expected."
                )
            self.train_dataset = Subset(self.dataset, train_idx)
            self.val_dataset = Subset(self.dataset, val_idx)
            logger.info(
                "antigen-grouped split: train=%d val=%d (%.1f%% val), "
                "%d distinct antigens, no antigen in both halves",
                len(train_idx), len(val_idx), 100.0 * len(val_idx) / n,
                len(set(groups)),
            )
        else:
            train_size = int(train_frac * n)
            self.train_dataset, self.val_dataset = random_split(
                self.dataset,
                lengths=[train_size, n - train_size],
                generator=torch.Generator().manual_seed(self.seed),
            )
            logger.warning(
                "split_by='random': the same antigen appears in train and val, "
                "so val_loss is optimistic and both EarlyStopping and "
                "ModelCheckpoint are keyed on it."
            )

    def _loader(self, dataset, shuffle: bool):
        return DataLoader(
            dataset,
            batch_size=self.batch_size,
            num_workers=self.num_workers,
            shuffle=shuffle,
            collate_fn=self.collate_fn,
            pin_memory=True,
            persistent_workers=self.num_workers > 0,
        )

    def train_dataloader(self):
        return self._loader(self.train_dataset, shuffle=True)

    def val_dataloader(self):
        return self._loader(self.val_dataset, shuffle=False)


@hydra.main(config_path='../configs', config_name='training', version_base="1.1")
def train_mlm(cfg: DictConfig) -> None:
    """
    Train the Masked Language Model.

    Args:
        cfg: Hydra configuration
    """
    seed_everything(cfg.seed, workers=True)

    # Record what this run is actually doing, since several of these were
    # previously implicit defaults that did not match the inference task.
    logger.info(
        "run config: mask_strategy=%s max_ab_seq_len=%s latent_condition=%s "
        "use_des_condition=%s description_mode=%s "
        "teacher_forcing_ratio=%s precision=%s accumulate_grad_batches=%s",
        cfg.model.get('mask_strategy'),
        cfg.model.max_ab_seq_len,
        list(cfg.model.get('latent_condition', ['ag', 'des'])),
        cfg.model.get('use_des_condition', True),
        cfg.data.get('description_mode', 'real'),
        cfg.model.decoder.get('teacher_forcing_ratio',
                              cfg.model.decoder.get('use_teacher_forcing')),
        cfg.trainer.get('precision', '32-true'),
        cfg.trainer.get('accumulate_grad_batches', 1),
    )

    # Create data module
    data_module = MaskedDataModule(cfg)

    # Create model
    model = MaskedLanguageCVAE(cfg)

    # Setup callbacks
    callback_list = [
        callbacks.ModelCheckpoint(
            dirpath=os.path.join(cfg.trainer.model_output_dir, 'checkpoints_mlm'),
            filename="checkpoint-{epoch:02d}-{val_loss:.2f}",
            monitor="val_loss",
            verbose=True,
            save_top_k=cfg.trainer.save_top_k,
            save_weights_only=False,
            save_last=True,
            every_n_epochs=cfg.trainer.save_every_n_epochs,
        ),
        callbacks.EarlyStopping(
            monitor="val_loss",
            min_delta=cfg.trainer.early_stopping_min_delta,
            patience=cfg.trainer.early_stopping_patience,
            verbose=True,
            mode="min"
        )
    ]

    # Setup trainer. `precision` and `accumulate_grad_batches` are read from the
    # config here; previously they were set in the yaml but never passed, so
    # every run was fp32 with an un-accumulated batch.
    trainer = Trainer(
        max_epochs=cfg.trainer.max_epochs,
        default_root_dir=cfg.trainer.model_output_dir,
        accelerator=cfg.trainer.accelerator,
        devices=cfg.trainer.gpus,
        strategy=cfg.trainer.strategy,
        callbacks=callback_list,
        num_nodes=cfg.trainer.num_nodes,
        precision=cfg.trainer.get('precision', '32-true'),
        accumulate_grad_batches=cfg.trainer.get('accumulate_grad_batches', 1),
    )

    # Train. Passing the datamodule lets Lightning call setup() on each rank at
    # the right point, instead of building the dataset in __init__.
    trainer.fit(model, datamodule=data_module)


if __name__ == '__main__':
    train_mlm()