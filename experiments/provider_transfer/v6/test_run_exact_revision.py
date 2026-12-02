"""Fail-closed provenance checks for final-facing operating artifacts."""
from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest

from multiscore_anchors import ANCHORS
from final_tiebreak import METHOD_REVISION, REPAIRED
from run_exact_multiscore import load_operating


class RunExactRevisionTests(unittest.TestCase):
    def _write_operating(self, directory: Path, revision: str) -> None:
        for anchor in ANCHORS:
            payload = {
                "schema": "tiebreak_compact-multiscore-derivation-v1",
                "dataset": "cifar100",
                "variant": REPAIRED,
                "method_revision": revision,
                "anchor": anchor,
                "anchor_parameters_selected": False,
                "backbone_bundle": None,
                "pair_cache": None,
                "shots": 5,
                "public_config": {"K": 5, "eta": 0.5},
                "decision_rule": (
                    "argmax over the corrected top-K anchor shortlist only"
                ),
                "isolation_audit": {
                    "all_pseudo_sessions_included": True,
                    "rows_by_K": {"2": 10, "5": 10},
                },
            }
            (directory / ("cifar100_%s.json" % anchor)).write_text(
                json.dumps(payload)
            )

    def test_current_final_revision_is_accepted(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            self._write_operating(directory, METHOD_REVISION)
            operating, _, shots = load_operating(
                directory, "cifar100", variant=REPAIRED
            )
            self.assertEqual(set(operating), set(ANCHORS))
            self.assertEqual(shots, 5)

    def test_stale_final_revision_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            self._write_operating(directory, "final-stale-v0")
            with self.assertRaisesRegex(
                RuntimeError, "final-method revision mismatch"
            ):
                load_operating(directory, "cifar100", variant=REPAIRED)


if __name__ == "__main__":
    unittest.main()
