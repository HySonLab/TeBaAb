"""RFantibody — de novo nanobody design against an epitope.

RFdiffusion builds CDR backbones onto a fixed VHH framework, ProteinMPNN writes
sequences for the designed loops, and RF2 blindly re-predicts each one.

There is **no native antibody**, so there is nothing to recover: this baseline
reports no sequence recovery at all, and its RMSD is a *self-consistency*
number — design versus a blind re-prediction of its own sequence — which must
never be pooled with the design-versus-native RMSD the redesign baselines give.

Two configuration details worth knowing:

* **Hotspots take the chain ID as it appears in the target PDB**, not `T`.
  `flu_HA.pdb` uses chain B while `rsv_site3.pdb` in the same folder uses T.
  Getting this wrong is the usual cause of designs that ignore the epitope.
* **`include/download_weights.sh` chains its downloads with `&&`** and includes
  a TCR checkpoint irrelevant here, so one hiccup aborts the lot. The three
  antibody checkpoints are pulled directly instead.
"""
from __future__ import annotations

import os
import shutil
from collections import defaultdict
from pathlib import Path

import numpy as np

from ..config import SCRATCH
from ..core.io import find_uv, sh
from ..core.schema import Design
from ..core.structure import AA3TO1
from .base import Baseline

WEIGHT_BASE = "https://files.ipd.uw.edu/pub/RFantibody"
WEIGHTS = ("RFdiffusion_Ab.pt", "ProteinMPNN_v48_noise_0.2.pt", "RF2_ab.pt")


def parse_pdb_loops(path):
    """CA-level reader plus the repo's own CDR labels, which it writes as
    `REMARK PDBinfo-LABEL:` lines."""
    chains, labels = defaultdict(list), defaultdict(list)
    for line in Path(path).read_text().splitlines():
        if line.startswith("ATOM") and line[12:16].strip() == "CA":
            chains[line[21]].append((
                int(line[22:26]), line[17:20].strip(),
                np.array([float(line[30 + 8 * i:38 + 8 * i]) for i in range(3)])))
        elif line.startswith("REMARK PDBinfo-LABEL:"):
            idx, loop = line.split(":")[1].split()
            labels[loop].append(int(idx))
    return chains, labels


class RFantibody(Baseline):
    name = "RFantibody"
    task = "de novo nanobody binder design"
    structure_kind = "codesign"
    rmsd_sense = "self_consistency"

    repo = SCRATCH / "RFantibody"
    weights = SCRATCH / "rf-weights"
    workdir = SCRATCH / "rf-run"

    # ------------------------------------------------------------ setup
    def setup(self) -> None:
        self.workdir.mkdir(parents=True, exist_ok=True)
        self.weights.mkdir(parents=True, exist_ok=True)
        self.uv = find_uv()

        if not (self.repo / ".git").exists():
            sh(f"git clone --depth 1 https://github.com/RosettaCommons/RFantibody.git "
               f"{self.repo}")
        sh("git log -1 --format='commit %h  %ad' --date=short", cwd=self.repo,
           check=False)

        print("\nuv sync - ~4 GB of wheels, the cu118 PyTorch download is the slow part")
        sh(f"{self.uv} sync", cwd=self.repo)
        sh(f'{self.uv} run python -c "import torch, dgl; '
           f"print('torch', torch.__version__, '| dgl', dgl.__version__); "
           f"print('cuda available:', torch.cuda.is_available())\"",
           cwd=self.repo, check=False)

        for fn in WEIGHTS:
            dst = self.weights / fn
            if dst.exists() and dst.stat().st_size > 1_000_000:
                print(f"  {fn} already present ({dst.stat().st_size / 1e6:.0f} MB)")
            else:
                sh(f'wget -q --show-progress -O "{dst}" "{WEIGHT_BASE}/{fn}"')
        os.environ["RFANTIBODY_WEIGHTS"] = str(self.weights)

        ex = self.repo / "scripts/examples/example_inputs"
        self.target_pdb = ex / "flu_HA.pdb"
        self.framework_pdb = ex / "h-NbBCII10.pdb"
        if not (self.target_pdb.exists() and self.framework_pdb.exists()):
            raise FileNotFoundError(f"example inputs missing under {ex}")
        self._check_hotspots()

    def _check_hotspots(self) -> None:
        """Every hotspot must exist and the three must form one contiguous patch;
        scattered residues quietly produce nonsense designs."""
        chains, _ = parse_pdb_loops(self.target_pdb)
        coords, names = [], []
        for h in self.config.rf_hotspots.split(","):
            cid, num = h[0], int(h[1:])
            hit = [r for r in chains.get(cid, []) if r[0] == num]
            if not hit:
                raise AssertionError(f"hotspot {cid}{num} not in "
                                     f"{self.target_pdb.name} - check the chain ID")
            coords.append(hit[0][2]); names.append(f"{hit[0][1]}{num}")
        coords = np.array(coords)
        spread = max(np.linalg.norm(coords[i] - coords[j])
                     for i in range(len(coords)) for j in range(i + 1, len(coords)))
        print(f"\nhotspots: {', '.join(names)}  |  max spread {spread:.1f} A -",
              "one contiguous patch" if spread < 25 else
              "wider than a typical nanobody paratope; designs may not engage all three")

    # ------------------------------------------------------------ generate
    def generate(self) -> list[Design]:
        import pandas as pd
        cfg = self.config
        q1 = self.workdir / "1_rfdiffusion.qv"
        q2 = self.workdir / "2_proteinmpnn.qv"
        q3 = self.workdir / "3_rf2.qv"

        if not q1.exists():
            sh(f'{self.uv} run rfdiffusion --target "{self.target_pdb}" '
               f'--framework "{self.framework_pdb}" --output-quiver "{q1}" '
               f'--num-designs {cfg.rf_num_designs} '
               f'--design-loops "{cfg.rf_design_loops}" '
               f'--hotspots "{cfg.rf_hotspots}" --diffuser-t {cfg.rf_diffuser_t} '
               f'--deterministic --no-trajectory', cwd=self.repo)
        else:
            print(f"{q1.name} already exists - reusing")

        if not q2.exists():
            sh(f'{self.uv} run proteinmpnn --input-quiver "{q1}" --output-quiver "{q2}" '
               f'--loops "{cfg.rf_mpnn_loops}" --seqs-per-struct {cfg.rf_num_seqs} '
               f'--temperature {cfg.rf_mpnn_temp} --deterministic', cwd=self.repo)
        else:
            print(f"{q2.name} already exists - reusing")

        if not q3.exists():
            sh(f'{self.uv} run rf2 --input-quiver "{q2}" --output-quiver "{q3}" '
               f'--num-recycles {cfg.rf_num_recycles} '
               f'--hotspot-show-prop {cfg.rf_hotspot_show} --seed 0', cwd=self.repo)
        else:
            print(f"{q3.name} already exists - reusing")

        scores = self._read_quiver_scores(q3)
        print(f"\n{len(scores)} predictions, {scores.shape[1] - 1} score columns")

        mask = pd.Series(True, index=scores.index)
        if "interaction_pae" in scores:
            mask &= scores["interaction_pae"] < cfg.rf_max_pae
        if "target_aligned_cdr_rmsd" in scores:
            mask &= scores["target_aligned_cdr_rmsd"] < cfg.rf_max_cdr_rmsd
        scores["passed_filters"] = mask
        print(f"{int(mask.sum())} / {len(scores)} passed "
              f"(pAE < {cfg.rf_max_pae}, target-aligned CDR RMSD < "
              f"{cfg.rf_max_cdr_rmsd} A)")
        if not mask.any():
            print("Nothing passed. At this many backbones that is ordinary, not a bug -")
            print("published hit rates mean campaigns run thousands of designs.")

        # Extract every design, not just the survivors: the comparison needs the
        # whole distribution, and a filter is only informative beside what it cut.
        extract = self.workdir / "extracted"
        if extract.exists():
            shutil.rmtree(extract)
        extract.mkdir(parents=True, exist_ok=True)
        sh(f'{self.uv} run qvextractspecific "{q3}" '
           + " ".join(f'"{t}"' for t in scores["tag"])
           + f' -o "{extract}" --force', cwd=self.repo, check=False)

        loops = {}
        for pdb in sorted(extract.glob("*.pdb")):
            chains, labels = parse_pdb_loops(pdb)
            h = chains.get("H", [])
            seq = "".join(AA3TO1.get(r[1], "X") for r in h)
            by_num = {r[0]: i for i, r in enumerate(h)}
            row = {"vhh_len": len(h)}
            for loop in ("H1", "H2", "H3"):
                idx = sorted(labels.get(loop, []))
                row[loop.lower()] = "".join(seq[by_num[i]] for i in idx if i in by_num)
            row["heavy_seq"] = seq
            row["_path"] = pdb
            loops[pdb.stem.replace("_best", "")] = row

        designs = []
        for _, r in scores.iterrows():
            key = str(r["tag"]).replace("_best", "")
            info = loops.get(key, {})
            rel = None
            if info.get("_path"):
                dst = self.structures / f"{self.name}_{key}.pdb"
                shutil.copy2(info["_path"], dst)
                rel = self.rel(dst)
            sid = key.replace("samples_design_", "bb").replace("_dldesign_", "/seq")
            designs.append(Design(
                baseline=self.name, target="flu_HA", region="H1+H2+H3",
                sample_id=sid, mode="pipeline",
                designed_seq=info.get("h3"),          # H3 is the comparable loop
                native_seq=None,                      # de novo: nothing to recover
                full_heavy=info.get("heavy_seq"),
                aar_reported=None,
                structure_path=rel, structure_kind="codesign",
                loop_rmsd=_f(r.get("framework_aligned_H3_rmsd")),
                rmsd_sense="self_consistency",
                confidence=_f(r.get("pred_lddt")), confidence_kind="pred_lDDT",
                extra={"h1": info.get("h1"), "h2": info.get("h2"),
                       "h3": info.get("h3"), "vhh_len": info.get("vhh_len"),
                       "interaction_pae": _f(r.get("interaction_pae")),
                       "target_aligned_cdr_rmsd": _f(r.get("target_aligned_cdr_rmsd")),
                       "framework_aligned_cdr_rmsd": _f(
                           r.get("framework_aligned_cdr_rmsd")),
                       "passed_filters": bool(r.get("passed_filters"))},
            ))
        self.meta.update(num_designs=cfg.rf_num_designs, num_seqs=cfg.rf_num_seqs,
                         hotspots=cfg.rf_hotspots, recycles=cfg.rf_num_recycles,
                         n_passed=int(mask.sum()),
                         filters={"max_pae": cfg.rf_max_pae,
                                  "max_cdr_rmsd": cfg.rf_max_cdr_rmsd})
        return designs

    @staticmethod
    def _read_quiver_scores(path):
        import pandas as pd
        rows = []
        with open(path) as fh:
            for line in fh:
                if not line.startswith("QV_SCORE"):
                    continue
                _, tag, score_str = line.split(None, 2)
                row = {"tag": tag}
                for kv in score_str.strip().split("|"):
                    if "=" in kv:
                        k, v = kv.split("=", 1)
                        try:
                            row[k] = float(v)
                        except ValueError:
                            row[k] = v
                rows.append(row)
        return pd.DataFrame(rows)


def _f(v):
    try:
        return None if v is None else float(v)
    except (TypeError, ValueError):
        return None
