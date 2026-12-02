#!/usr/bin/env python3
"""Render the completed base-only rho audit, with explicit coverage limits."""
import argparse
import json
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
CAMPAIGN = HERE.parent / "experiments/provider-transfer-20261121"
COL = CAMPAIGN / "collected/simplify"
DS = {"cifar100": "CIFAR-100", "cub200": "CUB-200", "miniimagenet": "miniImageNet"}
SC = {"clip_zeroshot": "CLIP zero-shot", "simpleshot": "SimpleShot", "teen": "TEEN",
      "fecam": "FeCAM", "ranpac": "RanPAC", "tip_adapter": "Tip-Adapter", "bimc_sgl": "BiMC", "bimc_ens": "BiMC-Ens"}
CN = {"clean5": "Clean, five supports", "clean1": "Clean, one support", "drop_one": "Drop one",
      "duplicate_one": "Duplicate one", "cross_class_one": "Wrong new class",
      "base_mismatch_one": "Wrong base class", "antipodal_outlier_one": "Antipodal outlier"}


def signed(value):
    return ("%+.3f" % value).replace("-", "$-$")


def insert_block(path, marker, text, before):
    content = path.read_text()
    begin = "% BEGIN " + marker
    end = "% END " + marker
    block = begin + "\n" + text.rstrip() + "\n" + end + "\n"
    if begin in content:
        left, rest = content.split(begin, 1)
        _, right = rest.split(end, 1)
        content = left + block + right.lstrip("\n")
    else:
        assert content.count(before) == 1, before
        content = content.replace(before, block + before)
    path.write_text(content)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--publish", action="store_true")
    args = p.parse_args()
    decision = json.loads((COL / "DECISION.json").read_text())
    if decision["promote_unweighted"]:
        print("Unweighted candidate passed: its main-method campaign must be rebuilt before publication.")
        return
    data = {"protocol_sha256": decision["protocol_sha256"], "promote_unweighted": False,
            "stopped_early": decision["stopped_early"], "families": decision["families"],
            "necessary_failures": decision["necessary_failures"]}
    (HERE / "data/simplification_audit.json").write_text(json.dumps(data, indent=1) + "\n")
    families = decision["families"]
    total = sum(f["contexts"] for f in families.values())
    text = (
        "After inspecting the five-shot ablation, we evaluated the simpler rule with $\\rho=1$ on labelled-base pseudo-sessions. "
        "Each variant used its own base-selected $(K,\\eta)$, fitted on pseudo-episodes 0--5; the one-shot and five-shot settings were fitted separately. "
        "Twenty further pseudo-episodes (indices 24,001--24,020) supplied paired validation, with identical query rows, supports, scorer scores and corruption for both variants. "
        "The five corruption modes inherited each variant's own clean-five-shot settings. FeCAM was excluded at one shot because its covariance is undefined. "
        "Target test features and labels were removed before pseudo-episode construction, and future-class training features were poisoned with NaNs to detect accidental use. "
        "These are held-out resamplings on the same labelled-base split, not a new benchmark.\n\n"
        "The fixed preservation gate used an average-accuracy margin of 0.1 percentage points and required a macro-mean difference of at least $-0.05$ points, "
        "a mean difference of at least $-0.1$ points in every context, and a one-sided exact sign test of noninferiority passing Holm correction "
        "over the 24 scorer--dataset contexts of each condition (21 at one shot). "
        "Additional mean-loss guards were 0.5 points for final new-class accuracy and 0.25 points for the mean incremental harmonic accuracy.\n\n"
    )
    if decision["stopped_early"]:
        text += ("The audit stopped after a completed 20-episode comparison violated a necessary gate, with both one-shot and all five corruption modes already represented. "
                 "This rejection rule was recorded after partial diagnostics became available; it does not change the candidate, validation episodes, margins or promotion criteria. "
                 "No early promotion was allowed. Table~\\ref{tab:rhoaudit} covers the " + str(total)
                 + " completed contexts; the remaining contexts were not evaluated to completion.\n\n")
    else:
        text += "Table~\\ref{tab:rhoaudit} covers all completed comparisons.\n\n"
    failures = decision["necessary_failures"]
    if failures:
        failure = failures[0]
        family = families[failure["condition"]]
        cell = next(c for c in family["cells"] if c["dataset"] == failure["dataset"] and c["anchor"] == failure["anchor"])
        avg = cell["metrics"]["avg"]
        text += ("For " + SC[failure["anchor"]] + " on " + DS[failure["dataset"]] + " (" + CN[failure["condition"]].lower()
                 + "), the unweighted-minus-weighted average-accuracy difference is " + signed(avg["mean"])
                 + " points, with a paired 95\\% interval of [" + signed(avg["lo"]) + ", " + signed(avg["hi"]) + "]. ")
        if avg["mean"] < -0.1:
            text += "Its mean falls below the predeclared $-0.1$-point floor. "
        elif cell["avg_noninferiority_p"] > 0.05:
            text += ("Noninferiority at the 0.1-point margin is not established (raw one-sided $p="
                     + ("%.4g" % cell["avg_noninferiority_p"]) + "$, before multiplicity correction). ")
    text += ("The unweighted simplification did not meet the preservation gate, so the weighted rule remains the main method. "
             "The five-shot target ablation and this base-only audit answer different questions: the former shows near-equal accuracy at five clean supports, "
             "whereas the latter checks whether the extra weight can be removed across support conditions.\n")
    (HERE / "generated/rho_audit_text.tex").write_text(text)
    table = ["\\begin{tabular}{lrrrrr}", "\\toprule",
             "Condition & Contexts & Mean $\\Delta$ Avg & Worst $\\Delta$ Avg & Worst $\\Delta$ new & Worst $\\Delta H$ " + chr(92) * 2, "\\midrule"]
    for condition, family in families.items():
        row = [CN[condition], str(family["contexts"]) + "/" + str(family["required_contexts"])]
        for key in ["macro_avg_difference_pp", "worst_avg_difference_pp", "worst_novel_final_difference_pp", "worst_harm_avg_difference_pp"]:
            row.append("--" if family[key] is None else signed(family[key]))
        table.append(" & ".join(row) + " \\\\")
    table += ["\\bottomrule", "\\end{tabular}"]
    (HERE / "generated/tab_rho_audit.tex").write_text("\n".join(table) + "\n")
    if args.publish:
        section = ("\\subsection*{G. Base-only audit of the support weight}\n"
                   "\\input{generated/rho_audit_text}\n"
                   "\\begin{table}[H]\n"
                   "\\caption{\\textbf{Base-only comparison of unweighted and weighted evidence.} "
                   "Differences are unweighted minus weighted, in percentage points, over 20 paired pseudo-episodes. "
                   "Contexts reports completed versus planned scorer--dataset comparisons; means and minima cover only completed contexts. "
                   "New: final pseudo-new-class accuracy; $H$: mean incremental harmonic accuracy.}\n"
                   "\\label{tab:rhoaudit}\n\\centering\\scriptsize\\setlength{\\tabcolsep}{3pt}\n"
                   "\\input{generated/tab_rho_audit}\n\\end{table}\n")
        insert_block(HERE / "S1_Text.tex", "RHO_BASE_AUDIT", section, "\\bibliographystyle{plos2025}")
        message = ("A further base-only audit tested whether this extra weight could be removed across support conditions; "
                   "the unweighted rule did not meet the predeclared preservation gate (S1 Text, Section G).\n")
        insert_block(HERE / "main_plos.tex", "RHO_BASE_AUDIT", message, "\\emph{A pair-specific correction.}")
    print("Rendered base-only simplification audit:", total, "completed contexts; weighted method retained.")


if __name__ == "__main__":
    main()
