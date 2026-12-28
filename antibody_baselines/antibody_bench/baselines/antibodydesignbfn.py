"""AntibodyDesignBFN — fixed-backbone CDR sequence design.

A discrete Bayesian Flow Network over a geometric transformer (Invariant Point
Attention). The backbone is held fixed and only sequence is sampled, so the
model generates **no coordinates of its own**.

To still deliver a structure, each designed sequence is threaded onto the very
backbone it was conditioned on. That is exactly what fixed-backbone design
claims to produce — but it is not a prediction, and a loop RMSD against that
backbone is zero by construction. `structure_kind = "threaded"` records this,
and `Design.__post_init__` rewrites any `vs_native` sense to `tautological` so
the comparison cannot quietly rank this baseline as perfect.

Two Kaggle-specific installation points, both easy to get wrong:

* `abnumber` depends on `anarcii`, which depends on `torch`; a plain install
  resolves that to a fresh wheel and overwrites the image's CUDA build. Both go
  in with `--no-deps`.
* `design_seq.py` renumbers through `abnumber.Chain(..., scheme='chothia')`,
  which by default routes to classic ANARCI and needs HMMER's `hmmscan`
  binary. ANARCII is a PyTorch reimplementation whose weights ship inside the
  wheel, so a one-line patch removes an apt dependency entirely.
"""
from __future__ import annotations

import copy
import json
import os
import sys
import tempfile
from pathlib import Path

from ..config import SCRATCH
from ..core.io import sh
from ..core.schema import Design
from ..core.structure import read_pdb, thread_sequence, write_pdb
from .base import Baseline

AA_LETTERS = "ACDEFGHIKLMNPQRSTVWY"
HF_REPO = "YueHuLab/AntibodyDesignBFN"


def as_collator(cls_or_instance):
    """Return something ready to call on a batch, whichever form we were handed.

    `PaddingCollate` is a class: `PaddingCollate()` builds a collator and
    `PaddingCollate()(batch)` runs it. Passing the class straight to a call site
    lets `PaddingCollate(batch)` construct a collator whose first constructor
    argument is the batch - no error at that point, and a confusing
    "object is not subscriptable" several lines later. Normalising here means
    the call site cannot get it wrong.
    """
    return cls_or_instance() if isinstance(cls_or_instance, type) else cls_or_instance


class AntibodyDesignBFN(Baseline):
    name = "AntibodyDesignBFN"
    task = "fixed-backbone CDR sequence design"
    structure_kind = "threaded"
    rmsd_sense = None          # no coordinates generated, so nothing to score

    repo = SCRATCH / "AntibodyDesignBFN"

    # ------------------------------------------------------------ setup
    def setup(self) -> None:
        if not (self.repo / ".git").exists():
            sh(f"git clone --depth 1 https://github.com/YueHuLab/AntibodyDesignBFN.git "
               f"{self.repo}")
        sh(f"{sys.executable} -m pip install -q easydict lmdb joblib biopython "
           f"gemmi msgpack psutil sortedcontainers")
        sh(f"{sys.executable} -m pip install -q --no-deps anarcii abnumber")
        sh(f"{sys.executable} -m pip install -q -e . --no-deps", cwd=self.repo)
        self._patch_numbering()
        self.ckpt, self.ckpt_name = self._fetch_checkpoint()

    def _patch_numbering(self) -> None:
        run_py = self.repo / "antibodydesignbfn/tools/renumber/run.py"
        src = run_py.read_text()
        old = "abchain = abnumber.Chain(seq, scheme='chothia')"
        new = ("abchain = abnumber.Chain(seq, scheme='chothia', "
               "use_anarcii=True, anarcii_args={'verbose': False})")
        if "use_anarcii" in src:
            print("numbering patch already applied")
        elif old in src:
            run_py.write_text(src.replace(old, new))
            print("patched -> ANARCII backend (no HMMER required)")
        else:
            raise RuntimeError(
                "expected abnumber.Chain(...) call not found in run.py - the repo has "
                "changed. Either install classic ANARCI + HMMER, or pass "
                "use_anarcii=True by hand.")

    def _fetch_checkpoint(self):
        from huggingface_hub import list_repo_files, hf_hub_download
        ckpts = sorted(f for f in list_repo_files(HF_REPO)
                       if f.endswith(".pt") and "/" not in f)
        if not ckpts:
            raise RuntimeError(f"no top-level checkpoint in {HF_REPO}")
        name = ckpts[0]
        path = hf_hub_download(repo_id=HF_REPO, filename=name,
                               local_dir=str(SCRATCH / "bfn-ckpt"))
        print(f"checkpoint {name} ({os.path.getsize(path) / 1e6:.0f} MB)")
        return path, name

    # ------------------------------------------------------------ model
    def _import_repo(self):
        if str(self.repo) not in sys.path:
            sys.path.insert(0, str(self.repo))
        from antibodydesignbfn.datasets.custom import preprocess_antibody_structure
        from antibodydesignbfn.models import get_model
        from antibodydesignbfn.utils.train import recursive_to
        from antibodydesignbfn.utils.data import PaddingCollate
        from antibodydesignbfn.utils.transforms import get_transform
        from antibodydesignbfn.utils.misc import seed_all
        from antibodydesignbfn.tools.renumber import renumber
        # collate is normalised to a ready-to-call instance; see as_collator.
        return dict(preprocess=preprocess_antibody_structure, get_model=get_model,
                    recursive_to=recursive_to, collate=as_collator(PaddingCollate),
                    get_transform=get_transform, seed_all=seed_all, renumber=renumber)

    def _load_model(self, api, device):
        import torch
        ck = torch.load(self.ckpt, map_location="cpu", weights_only=False)
        mcfg = ck["config"].model
        if hasattr(ck["config"], "train") and hasattr(ck["config"].train, "loss_weights"):
            mcfg["loss_weight"] = dict(ck["config"].train.loss_weights)
        model = api["get_model"](mcfg).to(device)
        model.load_state_dict(ck["model"])
        model.eval()
        return model, ck

    def _sample(self, api, model, structure, cdr, device, n, stochastic):
        import torch
        data = api["get_transform"]([
            {"type": "mask_single_cdr", "selection": cdr, "augmentation": False},
            {"type": "merge_chains"},
            {"type": "patch_around_anchor"},
        ])(copy.deepcopy(structure))
        batch = api["recursive_to"](api["collate"]([data]), device)
        gen = batch["generate_flag"][0].bool()
        if gen.sum() == 0:
            return [], None
        native = "".join(AA_LETTERS[a] if a < 20 else "X"
                         for a in batch["aa"][0][gen].cpu().tolist())
        out = []
        for i in range(n):
            with torch.no_grad():
                traj = model.sample(batch, sample_opt={"deterministic": not stochastic})
            pred = traj[0][2][0][gen]
            seq = "".join(AA_LETTERS[a] if a < 20 else "X" for a in pred.cpu().tolist())
            logits = traj["pred_logits"][0][gen]
            logp = torch.log_softmax(logits[..., :20], dim=-1)
            ppl = float(torch.exp(-logp[range(len(pred)), pred].mean()))
            out.append((i, seq, ppl, sum(a == b for a, b in zip(seq, native)) / len(native)))
        return out, native

    # ------------------------------------------------------------ generate
    def generate(self) -> list[Design]:
        import torch
        api = self._import_repo()
        cfg = self.config
        device = "cuda" if torch.cuda.is_available() else "cpu"

        api["seed_all"](cfg.seed)
        model, ck = self._load_model(api, device)
        n_params = sum(p.numel() for p in model.parameters())
        print(f"model on {device}: {n_params / 1e6:.2f} M parameters, "
              f"iteration {ck.get('iteration', '?')}")

        # Renumber once and keep the file: it is both the model's input and the
        # backbone every threaded structure is written onto.
        src_pdb = self.repo / f"{cfg.target.pdb_id}_AB_C.pdb"
        numbered = self.dir / f"{cfg.target.pdb_id}_chothia.pdb"
        h_chains, l_chains = api["renumber"](str(src_pdb), str(numbered))
        heavy_id = h_chains[0] if h_chains else cfg.target.heavy
        light_id = l_chains[0] if l_chains else cfg.target.light
        print(f"renumbered -> {numbered.name} (heavy {heavy_id}, light {light_id})")

        structure = api["preprocess"]({
            "id": src_pdb.stem, "pdb_path": str(numbered),
            "heavy_id": heavy_id, "light_id": light_id,
            "antigen_id": cfg.target.antigen})
        if structure is None:
            raise RuntimeError(f"failed to parse {numbered}")

        backbone = read_pdb(numbered)
        designs, canonical = [], {}

        for cdr in cfg.bfn_cdrs:
            greedy, native = self._sample(api, model, structure, cdr, device, 1, False)
            if not greedy:
                print(f"{cdr}: no residues found, skipping")
                continue
            canonical[cdr] = native
            chain_id = heavy_id if cdr.startswith("H") else light_id
            try:
                region_res = backbone.find_subsequence(chain_id, native)
            except LookupError as exc:
                print(f"{cdr}: cannot locate the window in the structure ({exc}); "
                      f"sequences kept, no threaded model written")
                region_res = None

            draws = [(m, s) for m, s in
                     [("greedy", greedy)] +
                     [("stochastic",
                       self._sample(api, model, structure, cdr, device,
                                    cfg.bfn_stochastic, True)[0])]]
            for mode, rows in draws:
                for i, seq, ppl, rec in rows:
                    sid = f"{mode}-{i}"
                    rel = None
                    if region_res is not None:
                        threaded = thread_sequence(backbone, region_res, seq)
                        out = self.structures / self.structure_name(cdr, sid)
                        write_pdb(threaded, out)
                        rel = self.rel(out)
                    designs.append(Design(
                        baseline=self.name, target=cfg.target.pdb_id, region=cdr,
                        sample_id=sid, mode=mode,
                        designed_seq=seq, native_seq=native, aar_reported=round(rec, 4),
                        structure_path=rel, structure_kind="threaded",
                        confidence=round(ppl, 4), confidence_kind="perplexity",
                        extra={"n_params_M": round(n_params / 1e6, 2),
                               "checkpoint": self.ckpt_name,
                               "threaded_onto": numbered.name,
                               "chain": chain_id},
                    ))
            g = greedy[0]
            print(f"{cdr}  native={native}")
            print(f"{' ' * len(cdr)}  greedy={g[1]}  recovery={g[3]:.1%}  ppl={g[2]:.2f}")

        # The canonical Chothia windows every other baseline is checked against.
        (self.dir / "canonical_cdrs.json").write_text(json.dumps(
            {"source": self.name, "target": cfg.target.pdb_id,
             "scheme": "chothia (abnumber/anarcii)", "cdrs": canonical}, indent=2))
        self.meta.update(n_params_M=round(n_params / 1e6, 2), checkpoint=self.ckpt_name,
                         numbered_pdb=numbered.name, canonical_cdrs=canonical,
                         note="structures are threaded models on the conditioned "
                              "backbone, not predictions")

        del model
        torch.cuda.empty_cache()
        return designs
