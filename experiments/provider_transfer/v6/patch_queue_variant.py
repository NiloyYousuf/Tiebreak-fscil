"""Add a --variant switch to an existing campaign queue without rewriting it.

The queue scripts encode each study's real setup: backbone bundles, prompt
subsets, corruption manifests, arrival orders, calibration temperatures.  Those
must not be re-derived by hand, so the queue is reused verbatim except for two
surgical changes: the deployed structure becomes a variable, and the run
directory moves so nothing overwrites a published artifact.

Fails loudly if an expected invocation is missing, so a silently unpatched
queue can never run and be mistaken for an upgraded result.
"""
from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

TARGETS = (
    "derive_multiscore_compact.py",
    "run_exact_multiscore.py",
    "derive_calibration_temperatures.py",
    "audit_runtime_invariance.py",
)


def patch(
    text: str,
    variant_default: str = "canonical",
    rewrites: tuple[tuple[str, str], ...] = (),
) -> tuple[str, dict]:
    counts = {name: 0 for name in TARGETS}

    # Studies read their operating points from a sibling run.  Under an upgraded
    # structure those must come from the upgraded sibling, never the published
    # canonical one -- the loader rejects the mismatch, but rewriting here is
    # what actually makes the study runnable.
    for old, new in rewrites:
        text, n = re.subn(re.escape(old), new, text)
        counts["rewrite:%s" % old] = n

    for name in TARGETS:
        # Match the script path as it appears inside the invocation, then append
        # the flag directly after the closing quote so argparse sees it ahead of
        # any positionals (which it accepts interleaved).
        pattern = re.compile(r'(/%s")' % re.escape(name))
        text, n = pattern.subn(r'\1 --variant "${VARIANT}"', text)
        counts[name] = n

    if not any(counts[name] for name in TARGETS):
        raise SystemExit("no known invocation found; refusing to emit an unpatched queue")

    # Declare VARIANT after the shebang/set line so it is defined before any use.
    lines = text.splitlines()
    insert_at = 0
    for index, line in enumerate(lines[:5]):
        if line.startswith("set ") or line.startswith("#!"):
            insert_at = index + 1
    lines.insert(
        insert_at,
        'VARIANT=${TIEBREAK_VARIANT:-%s}' % variant_default,
    )
    return "\n".join(lines) + "\n", counts


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("source")
    parser.add_argument("--out", required=True)
    parser.add_argument("--variant-default", default="canonical")
    parser.add_argument(
        "--rewrite",
        action="append",
        default=[],
        metavar="OLD=NEW",
        help="replace a sibling run directory name; repeatable",
    )
    args = parser.parse_args()

    rewrites = []
    for item in args.rewrite:
        if "=" not in item:
            raise SystemExit("--rewrite expects OLD=NEW, got %r" % item)
        old, new = item.split("=", 1)
        rewrites.append((old, new))

    text = Path(args.source).read_text()
    patched, counts = patch(text, args.variant_default, tuple(rewrites))
    Path(args.out).write_text(patched)

    for name, n in counts.items():
        print("  %-32s %d invocation(s) patched" % (name, n))
    if "VARIANT=" not in patched:
        raise SystemExit("VARIANT declaration missing after patch")
    print("wrote %s" % args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
