# Current Arbiter implementation

The main rule averages the comparative and class-name predictive votes and antisymmetrizes the result. It has no separate support-reliability multiplier. `final_tiebreak.py` contains the rule; `METHOD.json` records the source hashes and revision. Existing scorer implementations, Student-t densities, native margins, shortlist restriction and bounded correction are retained.

The authors adopted this rule directly on 25 November 2026. The superseded simplification audit is historical and cannot block adoption or edit the paper.

The existing 24 five-shot cells for the identical arithmetic are reused without changing their selected K and eta, predictions or per-draw measurements. `collected/v6/primary_summary.json` records hashes and remote sources; `SOFTWARE_IDENTITY.json` records a software equivalence check. Original records remain intact. The former control name in historical sources is a provenance identifier, not a new ablation in the paper.

`refresh_worker.py` updates secondary-study outputs under the new method revision. `collect_refresh.py` accepts only complete 20-draw outputs with passing integrity checks. The paper's `tools/derive_eight.py` uses these records and marks missing cells pending; it does not reuse previous-formula companion results. Prompt text audits and scorer-only diagnostics are unchanged inputs.

The workers use the author-authorized remote workstations, including both WORKERC GPUs, and wait when unrelated processes occupy the required memory. They do not stop other workloads. `collected/v6/TASKS.json` and `REFRESH_STATUS.json` record scope and progress.
