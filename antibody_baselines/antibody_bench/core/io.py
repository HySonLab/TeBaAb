"""Subprocess, download and environment helpers shared by every baseline."""
from __future__ import annotations

import gzip
import os
import shutil
import subprocess
import sys
import time
import urllib.request
from pathlib import Path


def sh(cmd, cwd=None, check=True, log=None, tail=25, env=None) -> int:
    """Run a shell command, echo it live, keep a copy, attach the tail to a failure.

    The repos report fatal errors as a single line on stderr before exiting,
    which is easy to lose when a child writes straight to the kernel's streams.
    Merging the two and keeping the tail means a failure never arrives without
    its reason.
    """
    print("$", cmd, flush=True)
    lines: list[str] = []
    proc = subprocess.Popen(cmd, shell=True, cwd=cwd and str(cwd), text=True,
                            stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                            bufsize=1, env={**os.environ, **(env or {})})
    for line in proc.stdout:          # type: ignore[union-attr]
        print(line, end="")
        lines.append(line)
    proc.wait()
    if log:
        Path(log).parent.mkdir(parents=True, exist_ok=True)
        Path(log).write_text("".join(lines))
    if check and proc.returncode != 0:
        detail = "".join(lines[-tail:]).strip() or "(no output at all)"
        raise RuntimeError(f"command failed ({proc.returncode}): {cmd}\n\n"
                           f"--- last {tail} lines ---\n{detail}")
    return proc.returncode


def http_get(url: str, dst, timeout: int = 180, min_bytes: int = 10_000) -> int:
    """Download, gunzip if needed, and refuse to accept an error page as a file."""
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        body = resp.read()
    if body[:2] == b"\x1f\x8b":
        body = gzip.decompress(body)
    if len(body) < min_bytes:
        raise RuntimeError(f"{url} returned only {len(body)} bytes")
    dst = Path(dst)
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.write_bytes(body)
    return len(body)


def gdown_file(file_id: str, dst, python: str = sys.executable) -> bool:
    """Fetch a Google Drive file, tolerating gdown's CLI change.

    gdown >= 5 removed `--id`; older builds require it. Try the modern form
    first, then the legacy one, then a plain URL with --fuzzy.
    """
    dst = Path(dst)
    dst.parent.mkdir(parents=True, exist_ok=True)
    url = f"https://drive.google.com/uc?id={file_id}"
    attempts = [
        f'{python} -m gdown "{file_id}" -O "{dst}"',
        f'{python} -m gdown --id {file_id} -O "{dst}"',
        f'{python} -m gdown --fuzzy "{url}" -O "{dst}"',
    ]
    for cmd in attempts:
        if sh(cmd, check=False) == 0 and looks_like_real_file(dst):
            return True
    return False


def looks_like_real_file(path, min_bytes: int = 100_000) -> bool:
    """A throttled Drive download saves an HTML page under the requested name,
    which passes is_file() and then blows up inside torch.load."""
    path = Path(path)
    if not path.is_file() or path.stat().st_size < min_bytes:
        return False
    head = path.open("rb").read(64).lstrip()
    if head[:1] in (b"<", b"{"):
        return False
    return True


def find_uv() -> str:
    """uv, from PATH or installed into the current interpreter. Pure Python, so
    installing it cannot disturb a CUDA PyTorch build."""
    home_uv = Path.home() / ".local/bin/uv"
    cands = ("uv", str(home_uv), f"{sys.executable} -m uv")
    for c in cands:
        if subprocess.run(f"{c} --version", shell=True,
                          capture_output=True).returncode == 0:
            return c
    sh(f"{sys.executable} -m pip install -q uv", check=False)
    sh("curl -LsSf https://astral.sh/uv/install.sh | sh", check=False)
    for c in cands:
        if subprocess.run(f"{c} --version", shell=True,
                          capture_output=True).returncode == 0:
            return c
    raise RuntimeError("uv is unavailable and could not be installed; AAMFM and "
                       "RFantibody both need it to build their own interpreters.")


def find_in_dirs(name: str, roots) -> Path | None:
    """Locate a file by basename anywhere under any of `roots`, so an attached
    Kaggle Dataset can use whatever layout it likes."""
    for root in roots:
        root = Path(root)
        if not root.exists():
            continue
        for p in root.rglob(name):
            if p.is_file():
                return p
    return None


def link_or_copy(src, dst, label: str = "") -> str:
    """Place src at dst as cheaply as the filesystems allow, then verify it.

    Resolve src FIRST: Hugging Face keeps downloads in <cache>/blobs/<sha> and
    exposes them under snapshots/ as *relative* symlinks. os.link() hard-links
    the symlink inode rather than its target, so the placed file inherits that
    relative target, is resolved against its NEW directory, looks fine to `ls`
    and is dangling.
    """
    src, dst = Path(src), Path(dst)
    real = src.resolve(strict=True)
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.is_symlink() and not dst.exists():
        dst.unlink()
    if dst.exists():
        return "already there"
    for name, fn in (("hardlink", lambda: os.link(real, dst)),
                     ("symlink", lambda: dst.symlink_to(real)),
                     ("copy", lambda: shutil.copy2(real, dst))):
        try:
            fn()
            if not dst.is_file():
                raise OSError("placed but not readable")
            return name
        except OSError:
            continue
    raise OSError(f"could not place {label or src} at {dst}")


class Stage:
    """Context manager that prints a banner and records elapsed minutes."""

    times: dict[str, float] = {}

    def __init__(self, name: str):
        self.name = name

    def __enter__(self):
        self.t0 = time.time()
        print(f"\n{'=' * 70}\n{self.name}\n{'=' * 70}", flush=True)
        return self

    def __exit__(self, *exc):
        Stage.times[self.name] = (time.time() - self.t0) / 60
        print(f"\n[{self.name}: {Stage.times[self.name]:.1f} min]", flush=True)
        return False


def preflight(scratch, work) -> dict:
    """GPU, internet and disk, checked before anything downloads 13 GB."""
    out = {}
    print("=== GPU ===")
    try:
        r = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total,driver_version",
                            "--format=csv,noheader"],
                           capture_output=True, text=True, check=True)
        print(r.stdout.strip())
        out["gpu"] = r.stdout.strip()
    except Exception as exc:
        out["gpu"] = None
        print("no GPU visible:", exc)
        print("*** Settings -> Accelerator -> GPU, then restart. Every baseline needs it.")

    print("\n=== Internet ===")
    try:
        urllib.request.urlopen("https://pypi.org", timeout=10)
        out["net"] = True
        print("reachable")
    except Exception as exc:
        out["net"] = False
        print("UNREACHABLE:", exc)
        print("*** Settings -> Internet -> On, then restart.")

    print("\n=== Disk ===")
    out["free_gib"] = {}
    for p in (scratch, work):
        free = shutil.disk_usage(p).free / 2 ** 30
        out["free_gib"][str(p)] = round(free, 1)
        print(f"{str(p):28s} {free:6.1f} GiB free")
    print("\nAAMFM alone needs ~13 GiB and RFantibody ~6 GiB, both under scratch.")
    return out
