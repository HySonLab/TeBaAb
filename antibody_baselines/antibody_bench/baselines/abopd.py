"""ABOPD — CDR sequence-structure co-design.

A DiffAb-derived diffusion model distilled on-policy. It generates backbone
coordinates as well as sequence, so unlike AntibodyDesignBFN it has a genuine
design-vs-native RMSD, reported two ways:

* **direct** — the loop left in the frame of the conditioned framework, so it
  reflects placement as well as shape;
* **aligned** — a Kabsch fit of the loop alone, so it reflects shape only. This
  is the figure comparable to other repos.

The structure has to be Chothia-numbered, and this module checks before it
designs anything. CDRs here are assigned from residue numbers alone; an
author-numbered RCSB file agrees with Chothia through roughly the first 40
residues and then drifts by however many insertions the CDRs carry, giving six
confident-looking CDRs with the heavy-chain windows several residues off — no
crash, no warning, just wrong answers.
"""
from __future__ import annotations

import copy
import json
import shutil
import sys
from pathlib import Path

from ..config import SCRATCH
from ..core.io import http_get, sh
from ..core.numbering import check_chothia_numbering, check_labelled_cdr_h3
from ..core.schema import Design
from .base import Baseline


class ABOPD(Baseline):
    name = "ABOPD"
    task = "CDR sequence-structure co-design"
    structure_kind = "codesign"
    rmsd_sense = "vs_native"

    repo = SCRATCH / "ABOPD"
    ckpt_path = SCRATCH / "abopd-ckpt" / "abopd.pt"

    # ------------------------------------------------------------ setup
    def setup(self) -> None:
        # No `pip install -e .`: the project caps Python at <3.12 and Kaggle's
        # kernel is 3.13. The packages import fine from the repo root.
        if not (self.repo / ".git").exists():
            sh(f"git clone --depth 1 https://github.com/little1d/ABOPD.git {self.repo}")
        for module, package in [("easydict", "easydict"), ("lmdb", "lmdb"),
                                ("Bio", "biopython")]:
            try:
                __import__(module)
            except ImportError:
                sh(f"{sys.executable} -m pip install -q {package}")
        if str(self.repo) not in sys.path:
            sys.path.insert(0, str(self.repo))

        if not self.ckpt_path.exists():
            self.ckpt_path.parent.mkdir(parents=True, exist_ok=True)
            try:
                from huggingface_hub import hf_hub_download
                shutil.copy(hf_hub_download(repo_id="little1d/ABOPD",
                                            filename="abopd.pt"), self.ckpt_path)
            except Exception as exc:
                print("huggingface_hub failed:", exc, "- direct download")
                sh(f'curl -sSL -o "{self.ckpt_path}" '
                   f'"https://huggingface.co/little1d/ABOPD/resolve/main/abopd.pt"')
        print(f"checkpoint: {self.ckpt_path.name} "
              f"({self.ckpt_path.stat().st_size / 1e6:.1f} MB)")
        self.prepared_pdb = self._prepare_structure()

    # -------------------------------------------------- structure sourcing
    def _prepare_structure(self) -> Path:
        from Bio import PDB
        cfg = self.config
        pdb_lc, pdb_uc = cfg.target.pdb_id.lower(), cfg.target.pdb_id.upper()
        struct_dir = SCRATCH / "abopd-structures"
        struct_dir.mkdir(parents=True, exist_ok=True)
        raw = SCRATCH / f"{pdb_lc}_chothia.pdb"
        prepared = struct_dir / f"{pdb_lc}_{cfg.abopd_cdr}.pdb"

        sources = [
            ("SAbDab entry archive",
             f"https://opig.stats.ox.ac.uk/webapps/abdb/entries/{pdb_lc}/structure/"
             f"chothia/{pdb_lc}.pdb"),
            ("SAbDab legacy webapp",
             f"https://opig.stats.ox.ac.uk/webapps/sabdab-sabpred/sabdab/pdb/{pdb_lc}/"
             f"?scheme=chothia"),
            ("RCSB (author numbering, NOT Chothia)",
             f"https://files.rcsb.org/download/{pdb_uc}.pdb"),
        ]
        if not raw.exists():
            for label, url in sources:
                try:
                    n = http_get(url, raw)
                    print(f"source: {label} ({n} bytes)")
                    if label.startswith("RCSB"):
                        print("  NOTE: author numbering - the check below will "
                              "likely reject it.")
                    break
                except Exception as exc:
                    print(f"  {label} failed: {exc}")
            else:
                raise RuntimeError(
                    "Every source failed. Download a Chothia-numbered PDB by hand "
                    "(SAbDab -> the structure's Downloads tab), attach it as a Kaggle "
                    "Dataset, and point AB_SCRATCH/<pdb>_chothia.pdb at it.")

        # keep the selected chains, rename to H / L / free letters
        model = PDB.PDBParser(QUIET=True).get_structure("ab", raw)[0]
        present = [c.id for c in model]
        for want in (cfg.target.heavy, cfg.target.light, cfg.target.antigen):
            if want not in present:
                raise KeyError(f"chain {want!r} not in {raw} (present: {present})")
        keep = {cfg.target.heavy: "H", cfg.target.light: "L"}
        free = iter([c for c in "ABCDEFGIJKMNOPQRSTUVWXYZ" if c not in ("H", "L")])
        ag = cfg.target.antigen
        keep[ag] = ag if ag not in ("H", "L") else next(free)
        for chain in list(model):          # drop first, so renaming cannot collide
            if chain.id not in keep:
                model.detach_child(chain.id)
        for chain in model:
            chain.id = f"__{chain.id}"
        for chain in model:
            chain.id = keep[chain.id[2:]]
        io = PDB.PDBIO(); io.set_structure(model); io.save(str(prepared))
        print("chain map (new <- original):", {v: k for k, v in keep.items()})

        check_chothia_numbering(prepared)
        self.struct_dir = struct_dir
        return prepared

    # ------------------------------------------------------------ generate
    def generate(self) -> list[Design]:
        import torch
        from diffab.datasets.custom import CustomDataset, preprocess_antibody_structure
        from diffab.models import get_model
        from diffab.modules.common.geometry import reconstruct_backbone_partially
        from diffab.modules.common.so3 import so3vec_to_rotation
        from diffab.utils.data import PaddingCollate, apply_patch_to_tensor
        from diffab.utils.inference import RemoveNative, find_cdrs
        from diffab.utils.misc import seed_all
        from diffab.utils.protein import constants
        from diffab.utils.protein.writers import save_pdb
        from diffab.utils.train import recursive_to
        from diffab.utils.transforms import (Compose, MaskSingleCDR, MergeChains,
                                             PatchAroundAnchor)

        cfg = self.config
        AA_INDEX_TO_SYMBOL = {i: a for a, i in constants.ressymb_to_resindex.items()}

        def to_seq(aa, mask=None):
            vals = aa[mask] if mask is not None else aa
            return "".join(AA_INDEX_TO_SYMBOL.get(int(v), "X") for v in vals.tolist())

        probe = preprocess_antibody_structure(
            {"id": self.prepared_pdb.name, "pdb_path": str(self.prepared_pdb)})
        if probe is None:
            raise RuntimeError("parsing failed - almost always numbering or chain IDs")
        heavy = probe.get("heavy") or {}
        check_labelled_cdr_h3(heavy.get("H3_seq", ""))

        dataset = CustomDataset(structure_dir=str(self.struct_dir), reset=True)
        dataset._connect_db()
        structure = dataset[dataset.db_ids.index(self.prepared_pdb.name)]
        available = find_cdrs(structure)
        print("CDRs detected:", available)
        if cfg.abopd_cdr not in available:
            raise ValueError(f"{cfg.abopd_cdr} not labelled. Available: {available}")

        windows = {}
        for key, tag in (("heavy", "H"), ("light", "L")):
            part = structure.get(key)
            if part:
                for k, v in part.items():
                    if k.endswith("_seq"):
                        windows[f"{tag}_CDR{k[1]}"] = v
        print("ABOPD CDR windows:", windows)
        (self.dir / "cdr_windows.json").write_text(json.dumps(windows, indent=2))

        device = "cuda" if torch.cuda.is_available() else "cpu"
        ck = torch.load(self.ckpt_path, map_location="cpu", weights_only=False)
        model = get_model(ck.get("model_cfg") or ck["config"].model)
        model.load_state_dict(ck["model"])
        model = model.to(device).eval()
        n_params = sum(p.numel() for p in model.parameters())
        print(f"{type(model).__name__}: {n_params / 1e6:.1f}M parameters, "
              f"{model.diffusion.num_steps} diffusion steps")

        BB = [int(constants.BBHeavyAtom.N), int(constants.BBHeavyAtom.CA),
              int(constants.BBHeavyAtom.C), int(constants.BBHeavyAtom.O)]
        CA = int(constants.BBHeavyAtom.CA)

        def kabsch(pred, ref):
            if pred.size(0) < 3:
                return float("nan")
            p = pred.float() - pred.float().mean(0, keepdim=True)
            q = ref.float() - ref.float().mean(0, keepdim=True)
            u, _, vh = torch.linalg.svd(p.t() @ q)
            corr = torch.eye(3, device=p.device, dtype=p.dtype)
            corr[-1, -1] = torch.sign(torch.det(u @ vh))
            return float(torch.sqrt((((p @ (u @ corr @ vh)) - q) ** 2).sum(-1).mean()))

        def direct(pred, ref, mask):
            if int(mask.sum()) == 0:
                return float("nan")
            d2 = ((pred - ref) ** 2).sum(-1)
            return float(torch.sqrt((d2 * mask.float()).sum() / mask.float().sum()))

        masker = MaskSingleCDR(cfg.abopd_cdr, augmentation=False)
        native_merged = Compose([masker, MergeChains()])(copy.deepcopy(structure))
        native_cropped = PatchAroundAnchor()(copy.deepcopy(native_merged))
        weak = RemoveNative(remove_structure=True,
                            remove_sequence=True)(copy.deepcopy(native_cropped))
        gen_flag = native_cropped["generate_flag"]
        native_seq = to_seq(native_cropped["aa"], gen_flag)
        print(f"\n[{cfg.abopd_cdr}] {int(gen_flag.sum())} positions to design, "
              f"native = {native_seq}, cropped context = "
              f"{native_cropped['aa'].size(0)} residues")

        # the conditioned complex, for reference alongside the designs
        save_pdb(native_merged, path=str(self.dir / "reference.pdb"))

        def repeat(data, n):
            return recursive_to(
                PaddingCollate(eight=False)([copy.deepcopy(data) for _ in range(n)]),
                device)

        designs, sample_id = [], 0
        with torch.no_grad():
            for start in range(0, cfg.abopd_samples, cfg.abopd_batch):
                n = min(cfg.abopd_batch, cfg.abopd_samples - start)
                weak_b, native_b = repeat(weak, n), repeat(native_cropped, n)
                seed_all(cfg.seed + start)
                opt = {"sample_structure": True, "sample_sequence": True, "pbar": False}
                if cfg.abopd_sampler == "truncated_sample":
                    original = model.diffusion.num_steps
                    try:
                        model.diffusion.num_steps = cfg.abopd_steps
                        traj = model.sample(weak_b, sample_opt=opt)
                    finally:
                        model.diffusion.num_steps = original
                else:
                    traj = model.sample(weak_b, sample_opt=opt)

                v_final, ca_final, aa_final = (t.to(device) for t in traj[0])
                pos_new, mask_new = reconstruct_backbone_partially(
                    pos_ctx=weak_b["pos_heavyatom"], R_new=so3vec_to_rotation(v_final),
                    t_new=ca_final, aa=aa_final, chain_nb=weak_b["chain_nb"],
                    res_nb=weak_b["res_nb"], mask_atoms=weak_b["mask_heavyatom"],
                    mask_recons=weak_b["generate_flag"])

                designed = native_b["generate_flag"] & native_b["mask"]
                ca_mask = designed & native_b["mask_heavyatom"][:, :, CA] \
                    & mask_new[:, :, CA]
                bb_mask = (designed[:, :, None]
                           & native_b["mask_heavyatom"][:, :, BB] & mask_new[:, :, BB])

                for i in range(n):
                    m = designed[i]
                    pred_aa, true_aa = aa_final[i], native_b["aa"][i]
                    aar = float(((pred_aa == true_aa).float() * m.float()).sum()
                                / m.float().sum().clamp_min(1.0))
                    pred_ca = ca_final[i]
                    true_ca = native_b["pos_heavyatom"][i, :, CA]
                    pred_bb = pos_new[i][:, BB].reshape(-1, 3)
                    true_bb = native_b["pos_heavyatom"][i][:, BB].reshape(-1, 3)
                    flat = bb_mask[i].reshape(-1)

                    # write the co-designed complex back into the full frame
                    patch_idx = weak["patch_idx"]
                    aa_full = apply_patch_to_tensor(native_merged["aa"],
                                                    pred_aa.cpu(), patch_idx)
                    mask_full = apply_patch_to_tensor(native_merged["mask_heavyatom"],
                                                      mask_new[i].cpu(), patch_idx)
                    pos_full = apply_patch_to_tensor(
                        native_merged["pos_heavyatom"],
                        pos_new[i].cpu() + weak_b["origin"][i].view(1, 1, 3).cpu(),
                        patch_idx)
                    out = self.structures / self.structure_name(cfg.abopd_cdr, sample_id)
                    save_pdb({"chain_nb": native_merged["chain_nb"],
                              "chain_id": native_merged["chain_id"],
                              "resseq": native_merged["resseq"],
                              "icode": native_merged["icode"],
                              "aa": aa_full, "mask_heavyatom": mask_full,
                              "pos_heavyatom": pos_full}, path=str(out))

                    designs.append(Design(
                        baseline=self.name, target=cfg.target.pdb_id,
                        region=cfg.abopd_cdr, sample_id=str(sample_id),
                        mode="stochastic",
                        designed_seq=to_seq(pred_aa, m), native_seq=to_seq(true_aa, m),
                        length=int(m.sum()), aar_reported=round(aar, 4),
                        structure_path=self.rel(out), structure_kind="codesign",
                        loop_rmsd=round(kabsch(pred_ca[ca_mask[i]],
                                               true_ca[ca_mask[i]]), 4),
                        rmsd_sense="vs_native",
                        bb_rmsd=round(kabsch(pred_bb[flat], true_bb[flat]), 4),
                        extra={"ca_rmsd_direct": round(direct(pred_ca, true_ca,
                                                              ca_mask[i]), 4),
                               "n_params_M": round(n_params / 1e6, 1),
                               "sampler": cfg.abopd_sampler,
                               "sample_steps": cfg.abopd_steps},
                    ))
                    sample_id += 1
                print(f"  sampled {sample_id}/{cfg.abopd_samples}")

        self.meta.update(n_params_M=round(n_params / 1e6, 1),
                         diffusion_steps=int(model.diffusion.num_steps),
                         cdr_windows=windows, reference_pdb="reference.pdb")
        del model
        torch.cuda.empty_cache()
        return designs
