#!/usr/bin/env python3
"""Check copied inputs, frozen selection traces, and 20-draw scorer parity."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    args = parser.parse_args()
    root = args.root.resolve()
    canonical = root / "canonical"
    code = root / "code_v5"
    output = root / "v5/portable_regression"
    output.mkdir(parents=True, exist_ok=True)
    (root / "tmp").mkdir(exist_ok=True)
    os.environ.update(BIMC_ROOT=str(canonical), TMPDIR=str(root / "tmp"),
                      PYTHONPYCACHEPREFIX=str(root / "tmp/pycache"), PYTHONNOUSERSITE="1")
    relocation = json.loads((canonical / "PORTABILITY_PATCHES.json").read_text())
    for rel, digest in json.loads((canonical / "INPUT_SHA256.json").read_text()).items():
        if rel in relocation:
            assert relocation[rel]["original_sha256"] == digest, rel
            digest = relocation[rel]["deployed_sha256"]
        assert hashlib.sha256((canonical / rel).read_bytes()).hexdigest() == digest, rel
    for rel, digest in json.loads((canonical / "SUPPLEMENTAL_SHA256.json").read_text()).items():
        assert hashlib.sha256((canonical / rel).read_bytes()).hexdigest() == digest, rel
    provenance = json.loads((code / "CODE_V5_PROVENANCE.json").read_text())
    for rel, digest in provenance["sha256_v5"].items():
        if rel.endswith(".py") and rel not in provenance.get("added_scripts", {}):
            assert hashlib.sha256((code / rel).read_bytes()).hexdigest() == digest, rel
    print("Input and frozen-code hashes verified", flush=True)
    for anchor, variant, reference in [
        ("simpleshot", "repaired", "scorers_cifar100_simpleshot"),
        ("teen", "final_comparative_only", "comparative_only_cifar100_teen"),
    ]:
        target = output / (reference + ".json")
        subprocess.run([sys.executable, str(code / "derive_multiscore_compact.py"),
                        "cifar100", anchor, "--shots", "5", "--episodes", "6",
                        "--variant", variant, "--out", str(target)], check=True)
        actual = json.loads(target.read_text())
        expected = json.loads((root / "code/v5/ref" / (reference + ".json")).read_text())
        strip = lambda value: {k: v for k, v in value.items() if k != "conditional_nll_diagnostic"}
        assert strip(actual["best"]) == strip(expected["best"]), reference
        assert [strip(t) for t in actual["trace"]] == [strip(t) for t in expected["trace"]], reference
        print("Exact selector parity:", reference, flush=True)
    result = output / "cifar100.json"
    subprocess.run([sys.executable, str(code / "run_exact_multiscore.py"), "cifar100",
                    "--anchors", "simpleshot,fecam,ranpac,tip_adapter", "--shots", "5",
                    "--variant", "repaired", "--operating-dir", str(root / "v5/k5_extras"),
                    "--seeds", "1-20", "--support-map-dir",
                    str(canonical / "experiments/ojcs_extensions_20260810/support_maps"),
                    "--out", str(result)], check=True)
    actual = json.loads(result.read_text())
    expected = json.loads((root / "code/v5/parity_expected.json").read_text())
    assert actual["completed_seeds"] == list(range(1, 21))
    assert actual["integrity"]["all_pass"] is True
    for name, record in expected.items():
        a, b = actual["arms"]["anchor_" + name], actual["arms"]["tiebreak_" + name]
        values = [y["avg"] - x["avg"] for x, y in zip(a["per_seed"], b["per_seed"])]
        assert max(abs(x - y) for x, y in zip(values, record["values"])) < 1e-9, name
        assert abs(a["mean_avg"] - record["anchor_avg"]) < 1e-9, name
        assert abs(b["mean_avg"] - record["ours_avg"]) < 1e-9, name
    (output / "PASS").write_text("Frozen selection traces and all 20 per-draw effects reproduced.\n")
    print("Portable worker regression passed", flush=True)


if __name__ == "__main__":
    main()
