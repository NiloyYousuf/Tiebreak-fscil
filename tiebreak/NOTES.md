# TIEBREAK experiment and submitted-reference suite

## Submitted method (current)

`submitted_tiebreak.py` is the public reference wrapper for the paper's final
method. It fixes the promoted structural key
`failure2_semantic_soft` internally and exposes only `K` and
`eta`. `test_submitted_tiebreak.py` requires exact tensor and prediction parity
with the experiment path and verifies session-0 identity. Structural variant
names remain available only in `design_tiebreak.py` so the ablations and historical
method-development chronology can be reproduced.  The final structure is
frozen: no structural selector is part of the submitted method or its reruns.
The immutable definition and split final-rerun protocol are recorded in
`FINAL_TIEBREAK_FREEZE_20260816.json` and
`../../FINAL_TIEBREAK_FREEZE_AND_RERUN_20260816.md`. No parsimony-selection queue
exists or will be launched; every named component arm is ablation-only.

The human-readable `fixed_method` field in some frozen pre-wrapper artifacts
was inherited from the earlier compact rule and is stale. Those artifacts are
not rewritten: their `variant` field, source snapshot, and hashes identify the
executed rule. New runs serialize the immutable structural key explicitly.

## Historical simplification suite

This suite uses the direct frozen BiMC-Ens scoring function from E032.  It
removes the ambiguity gate from both labelled-base derivation and deployment,
then tests whether agreement weighting, support concentration, variance
shrinkage, separate pair-role strengths, or the heteroscedastic score earn
their complexity.

The independently derived candidates answer the fair operating-calibration
question.  Fixed one-factor arms hold the gate-free parent's operating values
constant and isolate local mechanism effects.  Selection of the compact
candidate is development evidence; subsequent class-order, prompt-source,
backbone, and external-data runs must be treated as prospective validation.

Native trained FSCIL comparators are intentionally outside this queue.

## Historical compact method after pruning

`compact_tiebreak.py` is the readable implementation selected by the earlier
pruning suite. It is retained to reproduce that development checkpoint and is
not the submitted rule. Its public configuration contains exactly `K` and `eta`. Pooled
variance, bounded half-log likelihood ratio, uniform averaging,
novel-touching scope, and the raw antisymmetric axis are fixed method choices,
not configurable switches.  `test_compact_tiebreak.py` checks the vectorized
implementation against the direct formula, verifies exact session-0 identity,
and rejects undeclared configuration fields.

The generic registry and runner remain in this directory to reproduce the
component decisions and the promoted rule. Their structural fields are
experiment controls, not submitted TIEBREAK knobs.

The canonical clean-implementation evidence is stored under
`../results/TIEBREAK_COMPACT/`.  Across all three datasets and 20 support
seeds, it produces exactly the same predictions, session metrics, and behavior
counts as the independently repeated generic result in
`../results/TIEBREAK_FINAL/`.  The largest absolute corrected-score
discrepancy is `4.76837158203125e-07`, consistent with float32 operation.

`derive_compact_exact.py` is the corrected canonical selector.  Unlike the
historical generic solver, it includes every pseudo-session, clips `K` exactly
as deployment does, and restricts every selector prediction to the corrected
shortlist.  `run_compact_derivation_v2_queue.sh` fails closed unless all `K`
values see identical rows and the serialized public configuration contains
exactly `K` and `eta`.

## Final-closure campaigns

The current non-trained campaign is indexed in
[`../../STRICT_FINAL_CAMPAIGN_20260811.md`](../../STRICT_FINAL_CAMPAIGN_20260811.md).
It includes exact six-scorer shot and backbone studies; independently derived
design controls; prompt-member, selector, and operating sensitivity; frozen
arrival orders; support stress tests; rich failure strata; runtime/invariance;
and base-only-temperature reliability. Each remote run directory contains its
own immutable `code_v1` snapshot and hashes. Diagnostic target sweeps are
explicitly marked so they cannot replace the submitted base-only selection.

The direct pooled bound-removal extensions are archived under
`../results/TIEBREAK_BOUNDING-ONESHOT-20260813/` and
`../results/TIEBREAK_BOUNDING-MULTISHOT-20260813/`. Together with the
five-shot design stage, they cover BiMC-Ens at 1, 5, 10, and 20 shots on all
three datasets. Every bounded and unbounded arm receives its own shot-matched
base-only derivation.
