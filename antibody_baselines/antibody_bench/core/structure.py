"""PDB reading, writing, threading and geometry.

Deliberately dependency-light: numpy only. Biopython is used when present but
nothing here requires it, because the baselines already disagree about which
Python they run in and a shared parser must work everywhere.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

AA3TO1 = {
    "ALA": "A", "ARG": "R", "ASN": "N", "ASP": "D", "CYS": "C", "GLN": "Q",
    "GLU": "E", "GLY": "G", "HIS": "H", "ILE": "I", "LEU": "L", "LYS": "K",
    "MET": "M", "PHE": "F", "PRO": "P", "SER": "S", "THR": "T", "TRP": "W",
    "TYR": "Y", "VAL": "V",
}
AA1TO3 = {v: k for k, v in AA3TO1.items()}
BACKBONE = ("N", "CA", "C", "O")


@dataclass
class Residue:
    chain: str
    resseq: int
    icode: str
    resname: str
    atoms: dict = field(default_factory=dict)   # atom name -> (x, y, z)

    @property
    def one(self) -> str:
        return AA3TO1.get(self.resname, "X")

    @property
    def key(self) -> tuple:
        return (self.chain, self.resseq, self.icode)

    @property
    def label(self) -> str:
        return f"{self.chain}{self.resseq}{self.icode.strip()}"

    def ca(self):
        return self.atoms.get("CA")


@dataclass
class Structure:
    """A single model, residues in file order."""
    residues: list = field(default_factory=list)
    header: list = field(default_factory=list)   # REMARK lines worth keeping

    # ---- access ---------------------------------------------------------
    def chains(self) -> list[str]:
        seen = []
        for r in self.residues:
            if r.chain not in seen:
                seen.append(r.chain)
        return seen

    def chain(self, chain_id: str) -> list:
        return [r for r in self.residues if r.chain == chain_id]

    def sequence(self, chain_id: str) -> str:
        return "".join(r.one for r in self.chain(chain_id))

    def by_key(self) -> dict:
        return {r.key: r for r in self.residues}

    def ca_coords(self, residues=None) -> np.ndarray:
        residues = self.residues if residues is None else residues
        return np.array([r.ca() for r in residues if r.ca() is not None], dtype=float)

    def backbone_coords(self, residues=None) -> np.ndarray:
        residues = self.residues if residues is None else residues
        out = []
        for r in residues:
            for a in BACKBONE:
                if a in r.atoms:
                    out.append(r.atoms[a])
        return np.array(out, dtype=float)

    # ---- selection ------------------------------------------------------
    def find_subsequence(self, chain_id: str, motif: str) -> list:
        """Residues of `chain_id` matching `motif` exactly, once. Raises if the
        motif is absent or ambiguous — a silently wrong window is the failure
        mode this whole package exists to avoid."""
        res = self.chain(chain_id)
        seq = "".join(r.one for r in res)
        hits = []
        start = seq.find(motif)
        while start != -1:
            hits.append(start)
            start = seq.find(motif, start + 1)
        if not hits:
            raise LookupError(f"{motif!r} not found in chain {chain_id} "
                              f"({len(seq)} residues)")
        if len(hits) > 1:
            raise LookupError(f"{motif!r} occurs {len(hits)} times in chain "
                              f"{chain_id}; cannot choose a window unambiguously")
        return res[hits[0]:hits[0] + len(motif)]


# ------------------------------------------------------------------ parsing
def read_pdb(path, model: int = 1) -> Structure:
    """Minimal ATOM/HETATM reader. Keeps the first model unless told otherwise."""
    st = Structure()
    cur, in_model, seen_model = None, model == 1, False
    for line in Path(path).read_text().splitlines():
        rec = line[:6]
        if rec == "MODEL ":
            seen_model = True
            in_model = int(line[10:14]) == model
            continue
        if rec == "ENDMDL":
            if seen_model and in_model:
                break
            continue
        if line.startswith("REMARK PDBinfo-LABEL:"):
            st.header.append(line)
            continue
        if rec not in ("ATOM  ", "HETATM") or not in_model:
            continue
        altloc = line[16]
        if altloc not in (" ", "A"):
            continue
        resname = line[17:20].strip()
        if resname not in AA3TO1:
            continue
        chain, resseq, icode = line[21], int(line[22:26]), line[26]
        key = (chain, resseq, icode)
        if cur is None or cur.key != key:
            cur = Residue(chain, resseq, icode, resname)
            st.residues.append(cur)
        cur.atoms[line[12:16].strip()] = (
            float(line[30:38]), float(line[38:46]), float(line[46:54]))
    return st


def write_pdb(st: Structure, path, keep_header: bool = True) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    lines, serial = [], 1
    if keep_header:
        lines += st.header
    last_chain = None
    for r in st.residues:
        if last_chain is not None and r.chain != last_chain:
            lines.append(f"TER   {serial:5d}")
            serial += 1
        for name, (x, y, z) in r.atoms.items():
            elem = (name[0] if name[0] not in "0123456789" else name[1]).rjust(2)
            an = f" {name:<3s}" if len(name) < 4 else name
            lines.append(
                f"ATOM  {serial:5d} {an}{'':1s}{r.resname:>3s} {r.chain}"
                f"{r.resseq:4d}{r.icode}   {x:8.3f}{y:8.3f}{z:8.3f}"
                f"{1.00:6.2f}{0.00:6.2f}          {elem}")
            serial += 1
        last_chain = r.chain
    lines.append(f"TER   {serial:5d}")
    lines.append("END")
    path.write_text("\n".join(lines) + "\n")
    return path


# ------------------------------------------------------------------ threading
def thread_sequence(st: Structure, residues: list, new_seq: str,
                    drop_sidechains: bool = True) -> Structure:
    """Rename `residues` to `new_seq`, in place on a copy of `st`.

    This is what fixed-backbone design actually produces: the input backbone
    carrying a new sequence. Side chains of the redesigned positions are dropped
    rather than invented — a mutated residue's old side chain is simply the
    wrong shape, and keeping it would be a fabricated coordinate. The result is
    a backbone-only model at those positions, which is honest about what the
    method computed.

    Callers must set `structure_kind="threaded"` on the resulting Design; the
    schema then refuses to score it against the backbone it came from.
    """
    if len(residues) != len(new_seq):
        raise ValueError(f"{len(residues)} residues but {len(new_seq)} letters")
    out = Structure(residues=[], header=list(st.header))
    targets = {r.key: aa for r, aa in zip(residues, new_seq)}
    for r in st.residues:
        aa = targets.get(r.key)
        if aa is None:
            out.residues.append(Residue(r.chain, r.resseq, r.icode, r.resname,
                                        dict(r.atoms)))
            continue
        name3 = AA1TO3.get(aa.upper())
        if name3 is None:
            raise ValueError(f"{aa!r} is not a standard amino-acid letter")
        atoms = ({k: v for k, v in r.atoms.items() if k in BACKBONE}
                 if drop_sidechains else dict(r.atoms))
        # CB is backbone-determined, so it survives any substitution but glycine.
        if not drop_sidechains or name3 != "GLY":
            if "CB" in r.atoms:
                atoms["CB"] = r.atoms["CB"]
        out.residues.append(Residue(r.chain, r.resseq, r.icode, name3, atoms))
    return out


# ------------------------------------------------------------------ geometry
def kabsch_rmsd(p: np.ndarray, q: np.ndarray) -> float:
    """RMSD after optimal superposition. Shape only."""
    p, q = np.asarray(p, float), np.asarray(q, float)
    if p.shape != q.shape or len(p) < 3:
        return float("nan")
    p = p - p.mean(0)
    q = q - q.mean(0)
    u, _, vh = np.linalg.svd(p.T @ q)
    d = np.sign(np.linalg.det(u @ vh))
    corr = np.diag([1.0, 1.0, d])
    return float(np.sqrt((((p @ (u @ corr @ vh)) - q) ** 2).sum(-1).mean()))


def direct_rmsd(p: np.ndarray, q: np.ndarray) -> float:
    """RMSD in place, with no superposition: shape *and* placement."""
    p, q = np.asarray(p, float), np.asarray(q, float)
    if p.shape != q.shape or not len(p):
        return float("nan")
    return float(np.sqrt(((p - q) ** 2).sum(-1).mean()))


def ca_break_count(residues, lo: float = 3.4, hi: float = 4.2) -> tuple:
    """Consecutive CA-CA distances outside the peptide range.

    A trans peptide puts consecutive CA atoms at 3.8 A. Anything far off is a
    chain break or a geometry failure, and it is the cheapest structural sanity
    check there is.
    """
    cas = [r.ca() for r in residues]
    bad, dists = 0, []
    for a, b in zip(cas, cas[1:]):
        if a is None or b is None:
            continue
        d = float(np.linalg.norm(np.array(a) - np.array(b)))
        dists.append(d)
        if not (lo <= d <= hi):
            bad += 1
    return bad, dists


def count_clashes(st: Structure, cutoff: float = 2.0, skip_neighbours: int = 1) -> int:
    """Heavy-atom pairs closer than `cutoff`, ignoring atoms within
    `skip_neighbours` residues of each other along the chain.

    O(n^2) on a grid-free implementation would be slow for a whole Fab, so this
    bins atoms into cubes of side `cutoff` and only compares neighbouring bins.
    """
    coords, owner = [], []
    for i, r in enumerate(st.residues):
        for xyz in r.atoms.values():
            coords.append(xyz)
            owner.append(i)
    if not coords:
        return 0
    xyz = np.asarray(coords, float)
    own = np.asarray(owner)
    cell = np.floor(xyz / cutoff).astype(int)
    buckets: dict = {}
    for idx, c in enumerate(map(tuple, cell)):
        buckets.setdefault(c, []).append(idx)

    offs = [(i, j, k) for i in (-1, 0, 1) for j in (-1, 0, 1) for k in (-1, 0, 1)]
    seen, clashes = set(), 0
    for c, members in buckets.items():
        for off in offs:
            nb = (c[0] + off[0], c[1] + off[1], c[2] + off[2])
            other = buckets.get(nb)
            if not other:
                continue
            for a in members:
                for b in other:
                    if a >= b:
                        continue
                    if abs(own[a] - own[b]) <= skip_neighbours:
                        continue
                    pair = (a, b)
                    if pair in seen:
                        continue
                    seen.add(pair)
                    if np.linalg.norm(xyz[a] - xyz[b]) < cutoff:
                        clashes += 1
    return clashes


def _sidechain_missing(residue) -> bool:
    """Has this residue lost the side chain its type should have?

    Glycine has none, and alanine's is exactly CB, so for those two "backbone
    plus CB" is complete. For every larger residue it means the side chain was
    dropped - which is what threading does rather than invent coordinates.
    """
    if residue.resname == "GLY":
        return False
    if residue.resname == "ALA":
        return "CB" not in residue.atoms
    return set(residue.atoms) <= set(BACKBONE) | {"CB"}


def _frac_sidechain_missing(residues) -> float:
    scored = [r for r in residues if r.resname != "GLY"]
    if not scored:
        return float("nan")
    return sum(_sidechain_missing(r) for r in scored) / len(scored)


def structure_report(path, region_residues=None) -> dict:
    """Cheap, model-agnostic quality numbers for one PDB.

    These are the only structural metrics that mean the same thing for every
    baseline here, because they need neither a native to compare against nor a
    structure predictor.
    """
    st = read_pdb(path)
    breaks, dists = ca_break_count(st.residues)
    out = {
        "n_residues": len(st.residues),
        "n_atoms": sum(len(r.atoms) for r in st.residues),
        "chains": "".join(st.chains()),
        "clashes": count_clashes(st),
        "ca_breaks": breaks,
        "ca_dist_mean": float(np.mean(dists)) if dists else float("nan"),
        # Fraction of residues whose side chain is absent although the residue
        # type has one. Glycine is excluded: it has no side chain by definition,
        # so counting it would make every structure look partly stripped.
        # A co-designed all-atom model reads 0; a threaded model reads the
        # fraction it redesigned, since side chains are dropped there rather
        # than invented.
        "frac_sidechain_missing": _frac_sidechain_missing(st.residues),
    }
    if region_residues:
        sub = [r for r in st.residues if r.key in {x.key for x in region_residues}]
        out["region_clashes"] = count_clashes(
            Structure(residues=sub)) if sub else float("nan")
    return out
