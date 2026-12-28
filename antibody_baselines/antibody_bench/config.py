"""Paths and run-scale settings for the whole benchmark.

Everything that decides *what* gets run and *how much* lives here, so a baseline
module never hard-codes a path or a sample count.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field, asdict
from pathlib import Path


# --------------------------------------------------------------------------- paths
ON_KAGGLE = Path("/kaggle").exists()

#: Big, disposable things: cloned repos, venvs, weight caches.
SCRATCH = Path(os.environ.get(
    "AB_SCRATCH", "/kaggle/temp" if ON_KAGGLE else Path.home() / "ab_scratch"))

#: Durable output: one folder per baseline, plus `comparison/`.
RUNS = Path(os.environ.get(
    "AB_RUNS", "/kaggle/working/runs" if ON_KAGGLE else Path.cwd() / "runs"))


def baseline_dir(name: str) -> Path:
    """`runs/<Baseline>/` — designs.csv, sequences.fasta, structures/, meta.json."""
    d = RUNS / name
    (d / "structures").mkdir(parents=True, exist_ok=True)
    return d


def comparison_dir() -> Path:
    d = RUNS / "comparison"
    (d / "figures").mkdir(parents=True, exist_ok=True)
    return d


def prepare_dirs() -> None:
    for d in (SCRATCH, RUNS):
        d.mkdir(parents=True, exist_ok=True)
    # Keep every large cache off the small overlay and out of the 20 GB working quota.
    os.environ.setdefault("HF_HOME", str(SCRATCH / "hf"))
    os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
    os.environ.setdefault("UV_CACHE_DIR", str(SCRATCH / "uv-cache"))
    (SCRATCH / "hf").mkdir(parents=True, exist_ok=True)


# --------------------------------------------------------------------------- target
@dataclass
class Target:
    """The antibody/antigen complex the redesign baselines share."""
    pdb_id: str = "7DK2"           # SARS-CoV-2 spike RBD + Fab MW07
    heavy: str = "A"
    light: str = "B"
    antigen: str = "C"


# --------------------------------------------------------------------------- settings
@dataclass
class RunConfig:
    """Run-scale knobs. The defaults are deliberately small — enough to prove the
    pipeline end to end. Every source notebook's value is in the comment."""
    seed: int = 2022
    target: Target = field(default_factory=Target)

    # AntibodyDesignBFN ----------------------------------------------------
    bfn_cdrs: tuple = ("H_CDR1", "H_CDR2", "H_CDR3", "L_CDR1", "L_CDR2", "L_CDR3")
    bfn_stochastic: int = 5          # stochastic draws per CDR, plus one greedy

    # ABOPD ----------------------------------------------------------------
    abopd_cdr: str = "H_CDR3"
    abopd_samples: int = 8           # source notebook: 16 | paper protocol: 100
    abopd_batch: int = 4             # lower on CUDA OOM
    abopd_sampler: str = "truncated_sample"
    abopd_steps: int = 80            # of the model's 100-step schedule

    # AAMFM ----------------------------------------------------------------
    aamfm_cdr_mode: str = "h3"
    aamfm_temperature: float = 0.7
    aamfm_num_targets: int = 2       # repo default: 60
    aamfm_per_target: int = 2        # repo default: 10
    aamfm_seed: int = 42

    # RFantibody -----------------------------------------------------------
    rf_num_designs: int = 2          # source notebook: 6 | campaigns: 1000-10000
    rf_diffuser_t: int = 50
    rf_num_seqs: int = 2
    rf_mpnn_temp: float = 0.2
    rf_design_loops: str = "H1:7,H2:6,H3:5-13"
    rf_mpnn_loops: str = "H1,H2,H3"
    rf_hotspots: str = "B146,B170,B177"   # chain ID as it appears in flu_HA.pdb
    rf_num_recycles: int = 10
    rf_hotspot_show: float = 0.0
    rf_max_pae: float = 10.0
    rf_max_cdr_rmsd: float = 2.0

    # AAMFM's torch 2.6 pin flipped torch.load to weights_only=True while the repo
    # omits the argument in 10 of its 11 calls. This sets torch's own escape hatch
    # for the subprocesses that run it. It permits arbitrary code execution from a
    # malicious .pt, and is only on because the weights come from the official
    # Hugging Face repos named in baselines/aamfm.py.
    trust_checkpoints: bool = True

    def to_dict(self) -> dict:
        d = asdict(self)
        d["bfn_cdrs"] = list(self.bfn_cdrs)
        return d


#: Importable default. Mutate it, or pass your own RunConfig to a runner.
CONFIG = RunConfig()
