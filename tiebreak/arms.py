"""Frozen arm registry.

Every arm is declared here, before any target evaluation, so the reported set
is preregistered rather than selected after seeing accuracies.  An arm is

    dict(name, anchor=AnchorCfg, tiebreak=None|dict, eta='frozen'|'derived'|'both',
         group=<final question this arm answers>)

`tiebreak=None` means the arm stops at the anchor (OJCS-E030 uses only such arms so
that anchor and correction effects never mix).
"""
from __future__ import annotations

from core import DERIVED, TIEBREAK, INHERITED_AB, anchor_defaults, tiebreak_defaults, gate_q


def _A(ds, **over):
    return anchor_defaults(ds, **over)


def matched_bimc_anchor(ds):
    """The exact inherited BiMC-Ens scorer used by the matched comparator.

    Unlike ``anchor_inherited_full``, this keeps BiMC's soft calibration of
    incremental prototypes (lambda_i and tau) instead of replacing it with a
    plain support mean.  TIEBREAK experiments that claim an unchanged BiMC-Ens
    anchor must use this configuration.
    """
    ia, ib = INHERITED_AB[ds]
    return _A(
        ds,
        alpha=ia,
        beta=ib,
        text="inherited",
        load="inherited",
        novel="bimc",
    )


def anchor_arms(ds):
    """OJCS-E030 decomposition + OJCS-E031 anchor family, all before TIEBREAK."""
    ia, ib = INHERITED_AB[ds]
    da, db = DERIVED[ds]["alpha"], DERIVED[ds]["beta"]
    inherited_full = dict(alpha=ia, beta=ib, text="inherited",
                          load="inherited", novel="support_only")
    out = [
        ("anchor_derived", _A(ds), "E030/reference"),
        ("anchor_inherited_ab", _A(ds, alpha=ia, beta=ib), "E030/inherited-alpha-beta"),
        ("anchor_inherited_full", _A(ds, **inherited_full), "E030/inherited-configuration"),
        ("anchor_bimc_exact", matched_bimc_anchor(ds), "E032/exact-matched-anchor"),
        # one-at-a-time removals from the full data-derived anchor
        ("oaat_alpha_inherited", _A(ds, alpha=ia), "E030/one-at-a-time"),
        ("oaat_beta_inherited", _A(ds, beta=ib), "E030/one-at-a-time"),
        ("oaat_text_inherited", _A(ds, text="inherited"), "E030/one-at-a-time"),
        ("oaat_load_inherited", _A(ds, load="inherited"), "E030/one-at-a-time"),
        ("oaat_novel_uniform_donors", _A(ds, novel="uniform_donors"), "E030/one-at-a-time"),
        ("oaat_novel_support_only", _A(ds, novel="support_only"), "E030/one-at-a-time"),
        ("oaat_cov_removed", _A(ds, cov="off"), "E030/one-at-a-time"),
        # expert composition and fusion extremes
        ("experts_fused_only", _A(ds, experts="fused"), "E030/expert-composition"),
        ("experts_aux_only", _A(ds, experts="aux"), "E030/expert-composition"),
        ("alpha_1_fused", _A(ds, alpha=1.0), "E030/alpha"),
        ("alpha_0_aux", _A(ds, alpha=0.0), "E030/alpha"),
        ("beta_0_image_only", _A(ds, beta=0.0), "E030/text-image-fusion"),
        ("beta_1_text_only", _A(ds, beta=1.0), "E030/text-image-fusion"),
        # cumulative ladder: inherited configuration -> full data-derived anchor
        ("ladder0_inherited", _A(ds, **inherited_full), "E030/cumulative"),
        ("ladder1_plus_alpha", _A(ds, alpha=da, beta=ib, text="inherited",
                                  load="inherited", novel="support_only"), "E030/cumulative"),
        ("ladder2_plus_beta", _A(ds, alpha=da, beta=db, text="inherited",
                                 load="inherited", novel="support_only"), "E030/cumulative"),
        ("ladder3_plus_text", _A(ds, alpha=da, beta=db, text="resultant",
                                 load="inherited", novel="support_only"), "E030/cumulative"),
        ("ladder4_plus_load", _A(ds, alpha=da, beta=db, text="resultant",
                                 load="derived", novel="support_only"), "E030/cumulative"),
        ("ladder5_plus_novel", _A(ds), "E030/cumulative"),
        # portability anchor family (OJCS-E031)
        ("anchor_ncm", _A(ds, family="ncm"), "E031/anchor"),
        ("anchor_lda", _A(ds, family="lda"), "E031/anchor"),
        ("anchor_bimc_sgl", _A(ds, alpha=ia, beta=ib, experts="fused",
                               text="inherited", load="inherited",
                               novel="support_only"), "E031/anchor"),
    ]
    return [dict(name=n, anchor=a, tiebreak=None, eta=None, group=g) for n, a, g in out]


# anchors that OJCS-E031 attaches an independently derived TIEBREAK to
PORTABILITY = ["anchor_ncm", "anchor_lda", "anchor_bimc_sgl",
               "anchor_inherited_full", "anchor_derived"]


def tiebreak_arms(ds):
    """OJCS-E015/E016/E025/E026 -- all on the frozen data-derived anchor."""
    D = tiebreak_defaults
    q = gate_q(ds)
    K = TIEBREAK[ds]["K"]
    nu = TIEBREAK[ds]["nuD"]
    out = [
        # ---- reference ------------------------------------------------
        ("tiebreak_full", D(ds), "E014/reference"),
        # ---- ambiguity gate (E016 + E025) -----------------------------
        ("gate_closed", D(ds, gate="closed"), "E025/gate"),
        ("gate_open", D(ds, gate="open"), "E025/gate"),
        # ---- candidate set --------------------------------------------
        ("shortlist_K2", D(ds, K=2), "E025/shortlist"),
        ("shortlist_all", D(ds, K="all"), "E025/shortlist"),
        # ---- pair statistic (E015 fair cosine control) ----------------
        ("stat_cosine", D(ds, stat="cosine"), "E015/E025/statistic"),
        # ---- prompt/support agreement ---------------------------------
        ("agree_off", D(ds, agree=False), "E025/agreement"),
        # ---- support reliability --------------------------------------
        ("reliability_off", D(ds, rel=False), "E025/reliability"),
        # ---- predictive variance --------------------------------------
        ("shrink_off", D(ds, nuD=0.0), "E025/shrinkage"),
        ("shrink_strong", D(ds, nuD=8.0), "E025/shrinkage"),
        ("variance_pooled", D(ds, stat="lr_pooled"), "E025/E026/variance"),
        # ---- pair roles ------------------------------------------------
        ("roles_shared", D(ds, roles="shared"), "E025/roles"),
        ("roles_novel_only", D(ds, roles="novel_only"), "E025/roles"),
        ("roles_base_only", D(ds, roles="base_only"), "E025/roles"),
        # ---- gate x shortlist interaction ------------------------------
        ("gate_open_K2", D(ds, gate="open", K=2), "E025/interaction"),
        ("gate_open_Kall", D(ds, gate="open", K="all"), "E025/interaction"),
        # ---- predictive-score family (E026) ----------------------------
        ("sf_lr_raw", D(ds, stat="lr_raw"), "E026/bounding"),
        ("sf_lda_pooled_global", D(ds, stat="lda"), "E026/discriminant"),
        ("sf_axis_unit", D(ds, axis="unit"), "E026/axis"),
        ("sf_cosine_unit_axis", D(ds, stat="cosine", axis="unit"), "E026/axis"),
    ]
    arms = []
    for n, c, g in out:
        arms.append(dict(name=n, anchor=_A(ds), tiebreak=c, eta="both", group=g))
    return arms


def all_arms(ds):
    return anchor_arms(ds) + tiebreak_arms(ds)


def shot_scope_arms(ds, shot_operating=None):
    """OJCS-E019 controls at one requested shot count.

    ``tiebreak_fixed5`` carries the deployed five-shot operating values unchanged.
    ``tiebreak_rederived`` is present only when every TIEBREAK operating quantity was
    rederived from base-only pseudo-episodes at the requested shot count.
    """
    ia, ib = INHERITED_AB[ds]
    inherited = _A(
        ds,
        alpha=ia,
        beta=ib,
        text="inherited",
        load="inherited",
        novel="support_only",
    )
    out = [
        dict(name="clip_zeroshot", anchor=_A(ds, family="zeroshot"), tiebreak=None,
             eta=None, group="E019/control"),
        dict(name="bimc_ens", anchor=inherited, tiebreak=None, eta=None,
             group="E019/control"),
        dict(name="anchor_derived", anchor=_A(ds), tiebreak=None, eta=None,
             group="E019/control"),
        dict(name="tiebreak_fixed5", anchor=_A(ds), tiebreak=tiebreak_defaults(ds),
             eta="fixed", etaN=TIEBREAK[ds]["etaN"], etaB=TIEBREAK[ds]["etaB"],
             eta_source="deployed-five-shot", group="E019/fixed-five-shot"),
    ]
    if shot_operating:
        best = shot_operating["best"]
        selected = best["acc_selector"]
        out.append(
            dict(
                name="tiebreak_rederived",
                anchor=_A(ds),
                tiebreak=tiebreak_defaults(
                    ds, K=best["K"], nuD=best["nuD"], q=best["q"]
                ),
                eta="fixed",
                etaN=selected["etaN"],
                etaB=selected["etaB"],
                eta_source="shot-specific-base-only-accuracy",
                group="E019/rederived",
            )
        )
    return out


def prompt_scope_arms(ds, prompt_operating=None):
    """OJCS-E028: one prompt condition with every quantity independently derived."""
    out = [
        dict(name="anchor_derived", anchor=_A(ds), tiebreak=None, eta=None,
             group="E028/reference"),
    ]
    if prompt_operating:
        best = prompt_operating["best"]
        selected = best["acc_selector"]
        out.append(dict(
            name="tiebreak_prompt", anchor=_A(ds),
            tiebreak=tiebreak_defaults(
                ds, K=best["K"], q=best["q"], nuD=best["nuD"],
                axis_mode=prompt_operating["axis_mode"],
                agree=prompt_operating.get("agreement", True),
            ),
            eta="fixed", etaN=selected["etaN"], etaB=selected["etaB"],
            eta_source="prompt-condition-base-only-accuracy",
            group="E028/prompt-structure",
        ))
    return out
