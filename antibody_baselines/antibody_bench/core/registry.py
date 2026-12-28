"""Name -> runner. Importing a baseline module is deferred until it is asked
for, so a missing heavy dependency in one baseline cannot stop the others."""
from __future__ import annotations

#: canonical name -> "module:ClassName"
_REGISTRY = {
    "AntibodyDesignBFN": "antibody_bench.baselines.antibodydesignbfn:AntibodyDesignBFN",
    "ABOPD":             "antibody_bench.baselines.abopd:ABOPD",
    "AAMFM":             "antibody_bench.baselines.aamfm:AAMFM",
    "RFantibody":        "antibody_bench.baselines.rfantibody:RFantibody",
    "TeBaAb":            "antibody_bench.baselines.tebaab:TeBaAb",
}

#: lowercase and common shorthands -> canonical name
_ALIASES = {
    "bfn": "AntibodyDesignBFN", "antibodydesignbfn": "AntibodyDesignBFN",
    "abopd": "ABOPD",
    "aamfm": "AAMFM",
    "rf": "RFantibody", "rfab": "RFantibody", "rfantibody": "RFantibody",
    "tebaab": "TeBaAb", "ours": "TeBaAb",
}


def names() -> list[str]:
    return list(_REGISTRY)


def resolve(name: str) -> str:
    """Canonical name from any accepted spelling."""
    if name in _REGISTRY:
        return name
    key = name.strip().lower().replace("-", "").replace("_", "")
    if key in _ALIASES:
        return _ALIASES[key]
    raise KeyError(f"unknown baseline {name!r}. Known: {', '.join(_REGISTRY)} "
                   f"(aliases: {', '.join(sorted(_ALIASES))})")


def get(name: str, config=None):
    """Instantiate a baseline runner by name."""
    canonical = resolve(name)
    module_path, _, cls_name = _REGISTRY[canonical].partition(":")
    import importlib
    cls = getattr(importlib.import_module(module_path), cls_name)
    return cls(config=config)


def describe() -> list[dict]:
    """Name, task and structure kind for each baseline, without importing the
    heavy modules — read off the class attributes only."""
    import importlib
    out = []
    for name, spec in _REGISTRY.items():
        module_path, _, cls_name = spec.partition(":")
        try:
            cls = getattr(importlib.import_module(module_path), cls_name)
            out.append({"baseline": name, "task": cls.task,
                        "structure_kind": cls.structure_kind,
                        "rmsd_sense": cls.rmsd_sense})
        except Exception as exc:
            out.append({"baseline": name, "task": f"(import failed: {exc})",
                        "structure_kind": "?", "rmsd_sense": None})
    return out
