"""Predeclared gate-free TIEBREAK simplification candidates.

The registry is intentionally small and question-driven.  Every candidate
uses the exact frozen BiMC-Ens score row; only the TIEBREAK layer changes.  The
derivation script independently selects K, nu_D (unless removed), and the
non-negative correction strength(s) from labelled-base pseudo episodes.
"""
from __future__ import annotations

from core import tiebreak_defaults


# ``drop_shrinkage`` removes nu_D from the search as well as deployment.
# Empty overrides mean the E032 statistic/weights/roles with only the gate
# removed.  Combined candidates test whether individually dispensable pieces
# can be deleted together without a hidden interaction.
VARIANTS = {
    "full_gatefree": {
        "question": "Does a genuinely gate-free derivation preserve TIEBREAK?",
        "overrides": {},
    },
    "no_agreement": {
        "question": "Does prompt/support agreement improve accuracy?",
        "overrides": {"agree": False},
    },
    "no_reliability": {
        "question": "Does support concentration improve accuracy?",
        "overrides": {"rel": False},
    },
    "no_shrinkage": {
        "question": "Does variance shrinkage improve accuracy?",
        "overrides": {},
        "drop_shrinkage": True,
    },
    "shared_strength": {
        "question": "Are separate novel-touching/base-base strengths needed?",
        "overrides": {"roles": "shared"},
    },
    "lean_shared": {
        "question": "Can agreement and the second strength be removed together?",
        "overrides": {"agree": False, "roles": "shared"},
    },
    "lean_shared_no_shrinkage": {
        "question": "Can agreement, the second strength, and shrinkage all be removed?",
        "overrides": {"agree": False, "roles": "shared"},
        "drop_shrinkage": True,
    },
    "minimal": {
        "question": "Can all auxiliary weights, the second strength, and shrinkage be removed?",
        "overrides": {"agree": False, "rel": False, "roles": "shared"},
        "drop_shrinkage": True,
    },
    "lean_pooled": {
        "question": "Is an equal-variance predictive score cleaner and at least as accurate?",
        "overrides": {"agree": False, "roles": "shared", "stat": "lr_pooled"},
    },
    "lean_pooled_no_shrinkage": {
        "question": "Can the pooled score also remove shrinkage?",
        "overrides": {"agree": False, "roles": "shared", "stat": "lr_pooled"},
        "drop_shrinkage": True,
    },
    "novel_only": {
        "question": "Can TIEBREAK use one strength by correcting only novel-touching pairs?",
        "overrides": {"roles": "novel_only"},
    },
    "novel_only_no_agreement": {
        "question": "Does the one-strength novel-only form need agreement weighting?",
        "overrides": {"agree": False, "roles": "novel_only"},
    },
    "novel_only_no_reliability": {
        "question": "Does the one-strength novel-only form need support concentration?",
        "overrides": {"rel": False, "roles": "novel_only"},
    },
    "novel_only_no_agreement_no_shrinkage": {
        "question": "Can the novel-only form remove agreement and shrinkage together?",
        "overrides": {"agree": False, "roles": "novel_only"},
        "drop_shrinkage": True,
    },
    "novel_only_clean": {
        "question": "Can one novel-only strength be the complete auxiliary-free TIEBREAK?",
        "overrides": {"agree": False, "rel": False, "roles": "novel_only"},
        "drop_shrinkage": True,
    },
    "novel_only_pooled_clean": {
        "question": "Does the auxiliary-free novel-only form prefer pooled prediction?",
        "overrides": {
            "agree": False,
            "rel": False,
            "roles": "novel_only",
            "stat": "lr_pooled",
        },
        "drop_shrinkage": True,
    },
}


def names():
    return tuple(VARIANTS)


def config(dataset: str, name: str, *, K=None, nuD=None):
    spec = VARIANTS[name]
    cfg = tiebreak_defaults(dataset, gate="open", **spec["overrides"])
    # q is not part of a gate-free method.  tiebreak_parts does not consult it
    # when gate='open', so deleting it makes accidental downstream use fail.
    cfg.pop("q", None)
    if K is not None:
        cfg["K"] = K
    if nuD is not None:
        cfg["nuD"] = float(nuD)
    return cfg


def nu_grid(name: str):
    return [0.0] if VARIANTS[name].get("drop_shrinkage") else [0.0, 1.0, 2.0, 4.0]
