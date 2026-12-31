"""Command line: shinku-sadcheck [--sad PATH] [--fix [SRC]] ..."""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
from pathlib import Path

from ..sad.runner import SadError
from . import cache
from .checks import CHECKS, Status, run_checks
from .fix import apply_patch
from .notes import USAGE_NOTES

MARK = {Status.OK: "ok     ", Status.BUG: "BUG    ", Status.DIFFERS: "differs",
        Status.UNKNOWN: "unknown"}
FOUND = (Status.BUG, Status.DIFFERS)


def main(argv=None) -> int:
    """The command ``shinku-sadcheck``."""
    ap = argparse.ArgumentParser(
        prog="shinku-sadcheck",
        description="Check the radiation in a SAD executable with small test lattices "
                    "against theory, and optionally patch its source.")
    ap.add_argument("--sad", help="path to SAD's bin/gs (default: $SHINKU_SAD, then PATH)")
    ap.add_argument("--check", action="append", choices=list(CHECKS),
                    help="run only this check (repeatable)")
    ap.add_argument("--no-cache", action="store_true", help="ignore remembered results")
    ap.add_argument("--json", action="store_true", help="print results as JSON")
    ap.add_argument("--fix", nargs="?", const="", metavar="SRC",
                    help="apply patches for what the checks found to the SAD source tree "
                         "SRC (default: the tree that holds bin/gs)")
    ap.add_argument("--dry-run", action="store_true", help="with --fix: only test the patches")
    ap.add_argument("--experimental", action="store_true",
                    help="with --fix: also apply experimental patches (proposals not "
                         "confirmed by the authors of SAD)")
    ap.add_argument("--quiet", action="store_true", help="do not print the usage notes")
    args = ap.parse_args(argv)

    try:
        return check(args)
    except (SadError, OSError) as e:
        if args.json:
            print(json.dumps({"sad": args.sad or os.environ.get("SHINKU_SAD"), "fingerprint": None,
                              "results": [], "error": str(e)}, indent=1))
        print(f"shinku-sadcheck: {e}", file=sys.stderr)
        return 2


def check(args) -> int:
    """Run the checks, print the results; returns the exit code."""
    gs = cache.resolve(args.sad)
    key = cache.fingerprint(gs)
    cached = None if (args.no_cache or args.check or key is None) else cache.load(key)
    if cached is not None:
        results = cached
    else:
        results = run_checks(sad=gs, names=args.check)
        if key is not None and not args.check and all(r.status != Status.UNKNOWN for r in results):
            cache.store(key, [r.to_dict() for r in results])

    if args.json:
        rows = [r.to_dict() for r in results]
        for row in rows:
            for field in ("value", "expected_ok", "expected_bug"):
                if not math.isfinite(row[field]):
                    row[field] = None
        print(json.dumps({"sad": str(gs), "fingerprint": key, "results": rows},
                         indent=1, allow_nan=False))
    else:
        print(f"SAD: {gs}" + ("  (remembered result)" if cached is not None else ""))
        for r in results:
            print(f"  {MARK[r.status]} {r.name}: value {r.value:.4g} "
                  f"(theory {r.expected_ok:g}, builds that differ {r.expected_bug:g})")
            if r.status != Status.OK:
                print(f"          {r.summary}")
                print(f"          {r.detail}")
        if not args.quiet:
            print("Usage notes:")
            for title, text in USAGE_NOTES:
                print(f"  - {title}: {text}")

    if any(r.status == Status.UNKNOWN for r in results):
        if args.fix is not None:
            print("shinku-sadcheck: a check could not be made; no patch was applied", file=sys.stderr)
        return 2
    if args.fix is not None:
        src = Path(args.fix) if args.fix else cache.sad_root(gs)
        todo = [r for r in results if r.status in FOUND]
        done = set()
        for r in todo:
            if not r.patch:
                print(f"{r.name}: no patch available")
            elif r.experimental and not args.experimental:
                print(f"{r.name}: only an experimental patch ({r.patch}), not applied; "
                      "add --experimental to apply it")
            elif r.patch not in done:       # one patch can cover several checks
                done.add(r.patch)
                print(("experimental: " if r.experimental else "")
                      + apply_patch(src, r.patch, dry_run=args.dry_run))
        if not todo:
            print("nothing to fix")

    return 1 if any(r.status in FOUND for r in results) else 0


if __name__ == "__main__":
    sys.exit(main())
