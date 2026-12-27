"""Apply the patches for what the checks found to a SAD source tree."""

from __future__ import annotations

import subprocess
from importlib import resources
from pathlib import Path


def patch_file(name: str) -> Path:
    """Path of a patch in sadcheck/patches."""
    return Path(str(resources.files(__package__) / "patches" / name))


def _patch(src: Path, patch: Path, *args: str) -> bool:
    proc = subprocess.run(["patch", "-p1", "--batch", *args, "-i", str(patch)],
                          cwd=src, capture_output=True, text=True)
    return proc.returncode == 0


def apply_patch(src: Path, name: str, dry_run: bool = False) -> str:
    """Try to apply one patch. Returns a one-line report."""
    patch = patch_file(name)
    if not (src / "src").is_dir():
        return f"{name}: {src} is not a SAD source tree (no src/)"
    if _patch(src, patch, "--dry-run", "--reverse", "--force"):
        return (f"{name}: already applied in {src}; the SAD executable was not "
                "rebuilt after it (run make all)")
    if not _patch(src, patch, "--dry-run", "--forward"):
        return (f"{name}: does not apply to this SAD source (it differs from the "
                f"version the patch was made for); fix by hand, see {patch}")
    if dry_run:
        return f"{name}: applies cleanly (dry run, nothing changed)"
    if not _patch(src, patch, "--forward"):
        return f"{name}: failed to apply"
    return f"{name}: applied; rebuild SAD (make all) and run the checks again"
