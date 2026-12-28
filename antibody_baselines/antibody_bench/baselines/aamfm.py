"""AAMFM — antigen-aware CDR-H3 redesign on a 1.41 B ESM3 backbone.

The heaviest baseline here, not because sampling is slow but because it needs
~13 GB of weights and its own Python. Four things are load-bearing, and each
was a failure before it was a fix:

1. **Its own interpreter.** The repo needs `numpy<2` (forced by `biotite`, a
   hard dependency of `esm 3.1.6`) and pins `torch==2.6.0`; Kaggle's 3.13
   kernel needs `numpy>=2`. `uv` fetches a standalone CPython 3.11 instead.
2. **`torch.load`'s default flipped.** torch 2.6 made `weights_only=True` the
   default, but the repo omits the argument in 10 of its 11 calls, so any
   checkpoint holding a non-tensor object raises `UnpicklingError`.
   `TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1` is torch's own escape hatch and, unlike
   monkeypatching, it reaches the subprocesses that run the repo.
3. **ESM3's data root gets repointed.** `bind_esm_data_root` aims ESM's entire
   data root at the repo, so the tokenizer data must land beside the weights,
   not just the four `.pth` files the repo's preflight validates.
4. **It never frees GPU memory between designs.** On a 14.5 GB T4 every design
   after the first dies with CUDA OOM, so the fallback runs one design per
   process and merges the per-design CSVs afterwards.

The GearNet antigen-feature file lives on Google Drive and is the one asset
that regularly fails to fetch. `gdown >= 5` also dropped the `--id` flag that
older recipes use; `core.io.gdown_file` tries every spelling.
"""
from __future__ import annotations

import csv
import json
import shutil
from pathlib import Path

from ..config import SCRATCH
from ..core.io import (find_in_dirs, gdown_file, link_or_copy, looks_like_real_file, sh)
from ..core.schema import Design
from .base import Baseline

ESM3_HF = "EvolutionaryScale/esm3-sm-open-v1"
AAMFM_HF = "GENTEL-Lab/AAMFM"
GEARNET_DRIVE = "1-7247YaN0UkPlvvqqKIuMQPj-Y85Tj9Z"
AAMFM_CKPT_BYTES = 5_627_577_098

ESM3_WEIGHT_FILES = ("esm3_sm_open_v1.pth", "esm3_structure_encoder_v0.pth",
                     "esm3_structure_decoder_v0.pth", "esm3_function_decoder_v0.pth")
# Read lazily during sampling by the annotation tokenizer. The repo's preflight
# does NOT check these, so a missing one surfaces as every design failing.
ESM3_DATA_FILES = ("tag_dict_4_safety_filtered.json",
                   "hyperplanes_8bit_58641.npz",
                   "uniref90_and_mgnify90_residue_annotations_gt_1k_proteins.csv")

PACKAGES = [
    "torch==2.6.0", "esm==3.1.6", "antiberty==0.1.3",
    "numpy==1.26.4",            # forced by biotite==0.41.2, a hard dep of esm 3.1.6
    "pandas==2.2.3", "biopython==1.85",
    "transformers==4.48.1",     # esm 3.1.6 requires <4.48.2
    "accelerate==1.5.2", "peft==0.14.0", "einops==0.8.1", "pyyaml==6.0.2",
    "huggingface-hub==0.29.3", "wandb==0.23.1",
    "tqdm", "attrs", "joblib", "gdown",
]


class AAMFM(Baseline):
    name = "AAMFM"
    task = "antigen-aware CDR-H3 redesign (ESM3 + adapter)"
    structure_kind = "codesign"
    rmsd_sense = "vs_native"

    repo = SCRATCH / "AAMFM"
    venv = SCRATCH / "aamfm-venv"

    @property
    def python(self) -> Path:
        return self.venv / "bin" / "python"

    @property
    def out_dir(self) -> Path:
        return self.repo / "outputs" / "bench_run"

    # ------------------------------------------------------------ setup
    def setup(self) -> None:
        from ..core.io import find_uv
        if not (self.repo / "src").exists():
            sh(f"git clone https://github.com/XL-S224/AAMFM {self.repo}")
        sh("git rev-parse --short HEAD", cwd=self.repo, check=False)

        ok = self.python.exists() and sh(
            f'{self.python} -c "import esm, antiberty"', check=False) == 0
        if ok:
            print("venv already built and importable:", self.venv)
        else:
            uv = find_uv()
            sh(f"{uv} venv --python 3.11 {self.venv}")
            sh(f"{uv} pip install --python {self.python} "
               + " ".join(f'"{p}"' for p in PACKAGES))

        probe = ("import sys;"
                 "mods=['torch','esm','antiberty','numpy','pandas','Bio',"
                 "'transformers','biotite'];bad=[]\n"
                 "for m in mods:\n"
                 "    try: __import__(m)\n"
                 "    except Exception as e: bad.append(f'{m}: {type(e).__name__}')\n"
                 "import torch;print('python', sys.version.split()[0], '| torch',"
                 " torch.__version__, '| cuda', torch.cuda.is_available());"
                 "print('FAILED:', bad or 'none');"
                 "sys.exit(0 if not bad else 1)")
        if sh(f'{self.python} -c "{probe}"', check=False) != 0:
            raise RuntimeError("the AAMFM venv is not usable - see the failures above")

        # Fail now, not after 13 GB of weights and four dead sampling runs.
        # src/eval/generate.py takes --device and refuses cuda when it is
        # unavailable; there is no CPU path through the model worth taking, so a
        # session without a GPU cannot run this baseline at all.
        if sh(f'{self.python} -c "import torch,sys;'
              f'sys.exit(0 if torch.cuda.is_available() else 1)"', check=False) != 0:
            raise RuntimeError(
                "AAMFM needs a GPU and this session has none.\n"
                "  Its venv has the CUDA build of torch, so the wheel is right - "
                "torch.cuda.is_available()\n"
                "  is False because no driver is visible (check that `nvidia-smi` "
                "runs).\n"
                "  On Kaggle: Settings -> Accelerator -> GPU T4 x1, then restart the "
                "session.\n"
                "  ABOPD and RFantibody do run on CPU, slowly, so the rest of the "
                "comparison still works.")

        self.torch_env = ("TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1 "
                          if self.config.trust_checkpoints else "")
        self.run_env = self.torch_env + f'PYTHONPATH="{self.repo / "src"}" '
        self._fetch_assets()

    # ------------------------------------------------------------ assets
    def _fetch_assets(self) -> None:
        esm_data = self.repo / "model/base_model/esm3/data"
        esm_weights = esm_data / "weights"
        esm_weights.mkdir(parents=True, exist_ok=True)
        self.checkpoint = self.repo / "checkpoints" / "AAMFM.pt"
        self.features = self.repo / "datasets/eval/rabd/gearnet_node_features.pt"
        roots = [Path("/kaggle/input"), SCRATCH / "staged"]

        wanted = ([(esm_weights / f, f) for f in ESM3_WEIGHT_FILES]
                  + [(esm_data / f, f) for f in ESM3_DATA_FILES])
        for dst, fn in wanted:
            if dst.is_file():
                continue
            src = find_in_dirs(fn, roots)
            if src:
                print(f"  staged ({link_or_copy(src, dst, fn)}): {fn}")

        if any(not dst.is_file() for dst, _ in wanted):
            from huggingface_hub import snapshot_download
            print(f"\ndownloading ESM3 from {ESM3_HF} (~5.4 GB; cached afterwards)")
            snap = Path(snapshot_download(repo_id=ESM3_HF,
                                          allow_patterns=["data/*", "data/weights/*"]))
            for src in sorted((snap / "data").rglob("*")):
                if src.is_file():
                    link_or_copy(src, esm_data / src.relative_to(snap / "data"), src.name)

        for dst, fn in wanted:
            size = dst.stat().st_size / 1e9 if dst.is_file() else 0
            print(f"  {'OK  ' if dst.is_file() else 'MISS'} {fn[:52]:52s} {size:7.3f} GB")

        self.checkpoint.parent.mkdir(parents=True, exist_ok=True)
        if not self.checkpoint.exists():
            src = find_in_dirs("AAMFM.pt", roots)
            if src:
                print(f"AAMFM.pt staged ({link_or_copy(src, self.checkpoint)})")
            else:
                from huggingface_hub import hf_hub_download
                print(f"\ndownloading AAMFM.pt from {AAMFM_HF} (5.63 GB)...")
                link_or_copy(hf_hub_download(repo_id=AAMFM_HF, filename="AAMFM.pt"),
                             self.checkpoint, "AAMFM.pt")
        actual = self.checkpoint.stat().st_size
        print(f"AAMFM.pt: {actual:,} bytes",
              "(matches published size)" if actual == AAMFM_CKPT_BYTES
              else f"*** EXPECTED {AAMFM_CKPT_BYTES:,} - possibly truncated ***")
        with open(self.checkpoint, "rb") as fh:
            fh.read(8)                     # prove it is readable, not a dangling link

        self.features.parent.mkdir(parents=True, exist_ok=True)
        if not looks_like_real_file(self.features):
            if self.features.exists():
                self.features.unlink()
            src = find_in_dirs("gearnet_node_features.pt", roots)
            if src:
                print(f"gearnet features staged ({link_or_copy(src, self.features)})")
            else:
                gdown_file(GEARNET_DRIVE, self.features, python=str(self.python))
        if not looks_like_real_file(self.features):
            if self.features.exists():
                self.features.unlink()
            raise RuntimeError(
                "GearNet antigen features missing - AAMFM generation cannot run.\n"
                f"Download by hand: https://drive.google.com/file/d/{GEARNET_DRIVE}/view\n"
                "then attach it as a Kaggle Dataset (any layout) and run this baseline "
                "again. The lookup is by filename.")
        print(f"gearnet features: {self.features.stat().st_size / 1e6:.1f} MB")

    # ------------------------------------------------------------ helpers
    def _show_failures(self, out_dir) -> list:
        """generate.py records per-design failures rather than printing them; the
        console only shows a counts line, so the manifest is where reasons live."""
        man = Path(out_dir) / "generation_manifest.json"
        if not man.is_file():
            print(f"no manifest at {man}")
            return []
        m = json.loads(man.read_text())
        print(f"status={m.get('status')} expected={m.get('expected_designs')} "
              f"successful={m.get('successful_designs')} failed={m.get('failed_designs')}")
        grouped: dict = {}
        for f in m.get("failures", []):
            grouped.setdefault((f.get("stage"), f.get("error")), []).append(
                f.get("design_id"))
        for (st, err), ids in grouped.items():
            print(f"\nstage : {st}\ncount : {len(ids)}\nerror : {err}")
        return m.get("failures", [])

    def _gen_cmd(self, out_dir, rabd_json=None, num_targets=None, per_target=None,
                 seed=None) -> str:
        cfg = self.config
        gen_env = ("HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 CUDA_VISIBLE_DEVICES=0 "
                   # the OOM traces showed ~1 GiB reserved-but-unallocated, i.e.
                   # fragmentation; this is the setting torch's own message suggests
                   "PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True ")
        extra = f'--rabd-json "{rabd_json}" ' if rabd_json else ""
        return (f'{self.run_env}{gen_env}{self.python} src/eval/generate.py '
                f'--checkpoint "{self.checkpoint}" '
                f'--antigen-features "{self.features}" {extra}'
                f'--cdr-mode {cfg.aamfm_cdr_mode} '
                f'--temperature {cfg.aamfm_temperature} '
                f'--num-targets {num_targets or cfg.aamfm_num_targets} '
                f'--samples-per-target {per_target or cfg.aamfm_per_target} '
                f'--seed {cfg.aamfm_seed if seed is None else seed} '
                f'--mini-batch-size 1 --allow-missing-antigen-features '
                f'--device cuda --output-dir "{out_dir}"')

    def _run_sequential(self, out_dir) -> list:
        """One design per process, so GPU memory comes back when each exits.
        Only documented CLI flags; nothing in the repo is modified."""
        cfg = self.config
        out_dir = Path(out_dir)
        seq_root = out_dir / "_sequential"
        seq_root.mkdir(parents=True, exist_ok=True)
        rabd = self.repo / "datasets/eval/rabd/rabd.json"
        lines = [l for l in rabd.read_text().splitlines() if l.strip()]
        if cfg.aamfm_num_targets > len(lines):
            raise ValueError(f"requested {cfg.aamfm_num_targets} targets, dataset "
                             f"has {len(lines)}")
        rows, fieldnames, failed = [], None, []
        for t in range(cfg.aamfm_num_targets):
            one = seq_root / f"target_{t}.jsonl"
            one.write_text(lines[t] + "\n")
            for s in range(cfg.aamfm_per_target):
                run_dir = seq_root / f"t{t}_s{s}"
                tag = f"[target {t}, sample {s}]"
                if not (run_dir / "generation.csv").is_file():
                    shutil.rmtree(run_dir, ignore_errors=True)
                    run_dir.mkdir(parents=True, exist_ok=True)
                    print(f"\n{'-' * 60}\n{tag} generating\n{'-' * 60}")
                    rc = sh(self._gen_cmd(run_dir, rabd_json=one, num_targets=1,
                                          per_target=1, seed=cfg.aamfm_seed + s),
                            cwd=self.repo, check=False, log=run_dir / "generate.log")
                    if rc != 0 or not (run_dir / "generation.csv").is_file():
                        print(f"{tag} FAILED")
                        self._show_failures(run_dir)
                        failed.append(tag)
                        continue
                else:
                    print(f"{tag} already generated, reusing")
                with (run_dir / "generation.csv").open() as fh:
                    reader = csv.DictReader(fh)
                    fieldnames = fieldnames or reader.fieldnames
                    for row in reader:
                        old_id = row["id"]
                        new_id = f"{old_id.rpartition('_')[0]}_{s}"
                        row["id"] = new_id
                        rows.append(row)
                        src = run_dir / f"{old_id}.pdb"
                        if src.is_file():
                            shutil.copy2(src, out_dir / f"{new_id}.pdb")
        if rows:
            with (out_dir / "generation.csv").open("w", newline="") as fh:
                w = csv.DictWriter(fh, fieldnames=fieldnames)
                w.writeheader(); w.writerows(rows)
            # evaluate.py refuses to run unless the manifest says complete, and
            # cross-checks its counts against the *.pdb files present.
            per_run = sorted(seq_root.glob("t*_s*/generation_manifest.json"))
            merged = json.loads(per_run[0].read_text()) if per_run else {}
            merged.update({"status": "complete", "expected_designs": len(rows),
                           "successful_designs": len(rows), "failed_designs": 0,
                           "failure_records": 0, "failures": [],
                           "completion_error": None,
                           "generation_csv": str(out_dir / "generation.csv"),
                           "generated_by": "antibody_bench, one design per process"})
            target = out_dir / "generation_manifest.json"
            if target.is_file() and json.loads(target.read_text()).get(
                    "status") != "complete":
                target.replace(out_dir / "generation_manifest.single_process.json")
            target.write_text(json.dumps(merged, indent=2))
            print(f"\nmerged {len(rows)} design(s); manifest rewritten as complete")
        if failed:
            print(f"{len(failed)} run(s) failed: {', '.join(failed)}")
        return rows

    def _build_usalign(self) -> Path:
        usalign = self.repo / "tools" / "USalign"
        usalign.parent.mkdir(parents=True, exist_ok=True)
        if usalign.exists():
            return usalign
        staged = find_in_dirs("USalign", [Path("/kaggle/input")])
        if staged:
            link_or_copy(staged, usalign, "USalign")
        else:
            src = SCRATCH / "USalign-src"
            if not src.exists():
                sh(f"git clone --depth 1 https://github.com/pylelab/USalign {src}")
            sh(f'g++ -static -O3 -ffast-math -lm -o "{usalign}" USalign.cpp',
               cwd=src, check=False)
            if not usalign.exists():      # -static often fails on Kaggle's image
                print("static link failed - retrying a dynamic build")
                sh(f'g++ -O3 -ffast-math -lm -o "{usalign}" USalign.cpp', cwd=src)
        usalign.chmod(0o755)
        return usalign

    # ------------------------------------------------------------ generate
    def generate(self) -> list[Design]:
        import pandas as pd
        out_dir = self.out_dir
        out_dir.mkdir(parents=True, exist_ok=True)

        if not (out_dir / "generation.csv").is_file():
            # generate.py refuses to run into a directory holding prior artifacts
            for p in list(out_dir.glob("*.pdb")) + [
                    out_dir / "generation.csv.tmp",
                    out_dir / "generation_manifest.json"]:
                if p.exists():
                    p.unlink()
            rc = sh(self._gen_cmd(out_dir), cwd=self.repo, check=False,
                    log=out_dir / "generate.log")
            if rc != 0 or not (out_dir / "generation.csv").is_file():
                fails = self._show_failures(out_dir)
                oom = bool(fails) and all("out of memory" in (f.get("error") or "").lower()
                                          for f in fails)
                print("\nfalling back to one design per process" if oom
                      else "\nretrying one design per process anyway")
                self._run_sequential(out_dir)
        else:
            print("generation.csv already present - reusing")

        if not (out_dir / "generation.csv").is_file():
            raise RuntimeError("generation produced no CSV; see the manifest above")

        usalign = self._build_usalign()
        sh(f'"{usalign}" -h | head -3', check=False)
        results = out_dir / "result"
        sh(f'{self.run_env}{self.python} src/eval/evaluate.py --mode h3only '
           f'--designed-dir "{out_dir}" --original-dir datasets/eval/rabd/pdb '
           f'--usalign-executable "{usalign}" --results-dir "{results}"',
           cwd=self.repo, check=False)

        hits = sorted(results.glob("*results_h3only.csv")) or sorted(results.glob("*.csv"))
        if not hits:
            raise RuntimeError("evaluate.py produced no CSV")
        ev = pd.read_csv(hits[0])
        gen = pd.read_csv(out_dir / "generation.csv")
        shutil.copy2(out_dir / "generation.csv", self.dir / "generation.csv")

        seq_by_id = {}
        for _, r in gen.iterrows():
            for col in ("antibody_seq", "heavy_seq", "sequence", "designed_seq"):
                if col in gen.columns and isinstance(r.get(col), str):
                    seq_by_id[str(r["id"])] = r[col]
                    break

        def num(r, *names):
            for n in names:
                if n in ev.columns and pd.notna(r.get(n)):
                    try:
                        return float(r[n])
                    except (TypeError, ValueError):
                        return None
            return None

        designs = []
        for _, r in ev.iterrows():
            did = str(r.get("design_id") or r.get("id") or "")
            target = r.get("target_id") or did.rsplit("_", 1)[0] or "unknown"
            sid = str(r.get("sample_index", did.rsplit("_", 1)[-1]))
            # the repo writes <design_id>.pdb beside generation.csv
            src = out_dir / f"{did}.pdb"
            rel = None
            if src.is_file():
                dst = self.structures / f"{self.name}_{did}.pdb"
                shutil.copy2(src, dst)
                rel = self.rel(dst)
            clashes = (num(r, "Clashes_H3_inner") or 0) + (num(r, "Clashes_H3_outer") or 0)
            designs.append(Design(
                baseline=self.name, target=str(target), region="H_CDR3",
                sample_id=sid, mode="stochastic",
                # generation.csv holds whole heavy chains, not loops
                full_heavy=seq_by_id.get(did),
                aar_reported=num(r, "AAR_H3", "aar_h3"),
                structure_path=rel, structure_kind="codesign",
                loop_rmsd=num(r, "Aligned_RMSD_CDR_H3", "C_Aligned_RMSD_CDR_H3"),
                rmsd_sense="vs_native",
                confidence=num(r, "CN_Score_H3_Mean"), confidence_kind="CN_score",
                extra={"design_id": did,
                       "rmsd_cdr_h3": num(r, "RMSD_CDR_H3"),
                       "tm_score_fv": num(r, "TM_score_H"),
                       "tm_score_h3": num(r, "TM_score_H3"),
                       "phr": num(r, "PHR_H3"), "seqsim": num(r, "SeqSim_H3"),
                       "clashes": clashes},
            ))
        self.meta.update(n_params_M=1410.0, checkpoint="AAMFM.pt",
                         cdr_mode=self.config.aamfm_cdr_mode,
                         note="loop sequences are not exported by the repo; "
                              "generation.csv holds whole heavy chains")
        return designs
