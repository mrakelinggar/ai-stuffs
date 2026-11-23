"""Which code produced a checkpoint: a fingerprint saved next to the settings.

The settings alone don't pin down a model when the code changes between runs (a default changes,
a bug gets fixed). So every checkpoint also stores:
  hash   a short hash of the Part 2 source files, so it works even inside the Colab zip (no git there)
  git    the git commit and whether there were uncommitted changes, when git is available
  torch  the PyTorch version
"""
import hashlib
import subprocess
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent


def code_hash() -> str:
    h = hashlib.sha256()
    for f in sorted(HERE.glob("*.py")):
        h.update(f.name.encode() + b"\0" + f.read_bytes() + b"\0")
    return h.hexdigest()[:12]


def _git(*args):
    try:
        return subprocess.run(["git", *args], cwd=HERE, capture_output=True, text=True, timeout=5,
                              check=True).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return None


def code_version() -> dict:
    commit = _git("rev-parse", "--short", "HEAD")
    dirty = bool(_git("status", "--porcelain", "--", str(HERE))) if commit else None
    return {"hash": code_hash(), "git": commit, "git_dirty": dirty, "torch": torch.__version__}


def describe(v: dict | None) -> str:
    if not v:
        return "code version: not recorded (checkpoint from before 2026-11-23)"
    git = "no git" if not v.get("git") else v["git"] + (" + uncommitted changes" if v.get("git_dirty") else "")
    return f"code version: hash {v['hash']} | git {git} | torch {v.get('torch')}"
