"""Formula and parity tests for the predeclared compact-TIEBREAK design controls."""
from __future__ import annotations

import math
import unittest

import torch
import torch.nn.functional as F

from compact_tiebreak import (
    VARIANCE_FLOOR,
    CompactTIEBREAKConfig,
    antisymmetric_axes,
    apply_compact_tiebreak,
    pair_moments,
)
from design_tiebreak import (
    DesignConfig,
    SPECS,
    _evidence,
    _pooled_predictive_log_ratio,
    adaptive_variant_key,
    apply_design_tiebreak,
    design_axes,
    design_pair_moments,
)


class DesignTIEBREAKTest(unittest.TestCase):
    def setUp(self) -> None:
        torch.manual_seed(29)
        self.classes, self.dimension, self.queries = 7, 11, 17
        self.pair = F.normalize(
            torch.randn(self.classes, self.classes, self.dimension), dim=-1
        )
        self.names = F.normalize(torch.randn(self.classes, self.dimension), dim=-1)
        self.features = [
            F.normalize(torch.randn(9 if index < 4 else 5, self.dimension), dim=-1)
            for index in range(self.classes)
        ]
        self.query = F.normalize(torch.randn(self.queries, self.dimension), dim=-1)
        self.anchor = torch.randn(self.queries, self.classes)
        self.ids = torch.arange(self.classes)
        self.is_base = self.ids < 4

    def test_canonical_is_exact_compact_implementation(self) -> None:
        axes = design_axes(self.pair, self.names, "antisymmetric")
        moments = design_pair_moments(axes, self.features, antisymmetric=True)
        observed = apply_design_tiebreak(
            self.anchor,
            self.query,
            self.ids,
            axes,
            moments,
            self.is_base,
            DesignConfig(K=5, eta=0.83, variant="canonical"),
        )
        compact_axes = antisymmetric_axes(self.pair)
        means, variances = pair_moments(compact_axes, self.features)
        expected = apply_compact_tiebreak(
            self.anchor,
            self.query,
            self.ids,
            compact_axes,
            means,
            variances,
            self.is_base,
            CompactTIEBREAKConfig(K=5, eta=0.83),
        )
        torch.testing.assert_close(observed.correction, expected.correction)
        self.assertTrue(torch.equal(observed.prediction_classes, expected.prediction_classes))

    def test_every_registered_arm_is_finite(self) -> None:
        for key, spec in SPECS.items():
            axes = design_axes(self.pair, self.names, spec.axis)
            moments = design_pair_moments(
                axes,
                self.features,
                antisymmetric=spec.axis in {
                    "antisymmetric", "antisymmetric_unit", "directed_mean", "class_name"
                },
            )
            secondary_axes = None
            secondary_moments = None
            if spec.secondary_axis is not None:
                secondary_axes = design_axes(self.pair, self.names, spec.secondary_axis)
                secondary_moments = design_pair_moments(
                    secondary_axes,
                    self.features,
                    antisymmetric=spec.secondary_axis in {
                        "antisymmetric",
                        "antisymmetric_unit",
                        "directed_mean",
                        "class_name",
                    },
                )
            output = apply_design_tiebreak(
                self.anchor,
                self.query,
                self.ids,
                axes,
                moments,
                self.is_base,
                DesignConfig(K=5, eta=0.7, variant=key),
                secondary_axes=secondary_axes,
                secondary_moments=secondary_moments,
            )
            self.assertTrue(torch.isfinite(output.corrected_scores).all(), key)

    def test_dual_semantic_is_exact_equal_evidence_fusion(self) -> None:
        comparative_axes = design_axes(self.pair, self.names, "antisymmetric")
        name_axes = design_axes(self.pair, self.names, "class_name")
        comparative_moments = design_pair_moments(
            comparative_axes, self.features, antisymmetric=True
        )
        name_moments = design_pair_moments(name_axes, self.features, antisymmetric=True)
        dual = apply_design_tiebreak(
            self.anchor,
            self.query,
            self.ids,
            comparative_axes,
            comparative_moments,
            self.is_base,
            DesignConfig(K=5, eta=0.7, variant="dual_semantic"),
            secondary_axes=name_axes,
            secondary_moments=name_moments,
        )
        comparative = apply_design_tiebreak(
            self.anchor,
            self.query,
            self.ids,
            comparative_axes,
            comparative_moments,
            self.is_base,
            DesignConfig(K=5, eta=0.7, variant="canonical"),
        )
        names = apply_design_tiebreak(
            self.anchor,
            self.query,
            self.ids,
            name_axes,
            name_moments,
            self.is_base,
            DesignConfig(K=5, eta=0.7, variant="class_name_axis"),
        )
        torch.testing.assert_close(
            dual.correction, 0.5 * (comparative.correction + names.correction)
        )

    def test_pooled_predictive_is_defined_at_one_shot(self) -> None:
        one_shot = [
            features if index < 4 else features[:1]
            for index, features in enumerate(self.features)
        ]
        axes = design_axes(self.pair, self.names, "antisymmetric")
        moments = design_pair_moments(axes, one_shot, antisymmetric=True)
        output = apply_design_tiebreak(
            self.anchor,
            self.query,
            self.ids,
            axes,
            moments,
            self.is_base,
            DesignConfig(K=5, eta=0.7, variant="pooled_predictive_t"),
        )
        self.assertTrue(torch.isfinite(output.corrected_scores).all())

    def test_pooled_predictive_matches_scalar_student_t_formula(self) -> None:
        projection = torch.tensor([0.22], dtype=torch.float64)
        mean_first = torch.tensor([0.41], dtype=torch.float64)
        mean_second = torch.tensor([-0.17], dtype=torch.float64)
        variance_first = torch.tensor([0.09 + VARIANCE_FLOOR], dtype=torch.float64)
        variance_second = torch.tensor([0.16 + VARIANCE_FLOOR], dtype=torch.float64)
        count_first = torch.tensor([5])
        count_second = torch.tensor([3])
        observed = _pooled_predictive_log_ratio(
            projection,
            mean_first,
            variance_first,
            mean_second,
            variance_second,
            count_first,
            count_second,
        )

        degrees = 6.0
        pooled = (5.0 * 0.09 + 3.0 * 0.16) / degrees + VARIANCE_FLOOR

        def log_density(value: float, mean: float, scale_squared: float) -> float:
            return (
                math.lgamma(0.5 * (degrees + 1.0))
                - math.lgamma(0.5 * degrees)
                - 0.5 * math.log(degrees * math.pi * scale_squared)
                - 0.5
                * (degrees + 1.0)
                * math.log1p((value - mean) ** 2 / (degrees * scale_squared))
            )

        expected = log_density(0.22, 0.41, pooled * 1.2) - log_density(
            0.22, -0.17, pooled * (1.0 + 1.0 / 3.0)
        )
        torch.testing.assert_close(
            observed, torch.tensor([expected], dtype=torch.float64), atol=1e-12, rtol=1e-12
        )

    def test_pooled_predictive_both_one_shot_is_exact_gaussian_fallback(self) -> None:
        projection = torch.tensor([-0.14, 0.32], dtype=torch.float64)
        mean_first = torch.tensor([0.25, 0.51], dtype=torch.float64)
        mean_second = torch.tensor([-0.33, -0.08], dtype=torch.float64)
        variance_first = torch.tensor([0.07, 0.12], dtype=torch.float64)
        variance_second = torch.tensor([0.15, 0.04], dtype=torch.float64)
        counts = torch.ones(2, dtype=torch.long)
        observed = _pooled_predictive_log_ratio(
            projection,
            mean_first,
            variance_first,
            mean_second,
            variance_second,
            counts,
            counts,
        )
        pooled = 0.5 * (variance_first + variance_second)
        expected = (
            (mean_first - mean_second)
            * (projection - 0.5 * (mean_first + mean_second))
            / pooled
        )
        torch.testing.assert_close(observed, expected, atol=0.0, rtol=0.0)

    def test_final_component_controls_change_only_declared_spec_fields(self) -> None:
        full = SPECS["failure2_semantic_soft"]
        expected = {
            "component_no_bound": {"statistic", "secondary_statistic"},
            "component_separate_predictive": {"statistic", "secondary_statistic"},
            "component_gaussian": {"statistic", "secondary_statistic"},
            "component_plugin_gaussian": {"statistic", "secondary_statistic"},
            "component_comparative_only": {
                "secondary_axis",
                "secondary_statistic",
                "fusion",
                "semantic_temperature",
            },
            "component_class_name_only": {
                "axis",
                "secondary_axis",
                "secondary_statistic",
                "fusion",
                "semantic_temperature",
            },
            "component_equal_fusion": {"fusion", "semantic_temperature"},
            "component_forward_axis": {"axis"},
            "component_reverse_axis": {"axis"},
            "component_all_pairs": {"pair_roles"},
        }
        ignored = {"key", "question"}
        for key, allowed in expected.items():
            control = SPECS[key]
            changed = {
                field
                for field in full.__dataclass_fields__
                if field not in ignored and getattr(full, field) != getattr(control, field)
            }
            self.assertEqual(changed, allowed, key)

    def test_matched_plugin_gaussian_uses_full_rules_pooled_residual(self) -> None:
        projection = torch.tensor([0.17], dtype=torch.float64)
        mean_first = torch.tensor([0.42], dtype=torch.float64)
        mean_second = torch.tensor([-0.11], dtype=torch.float64)
        variance_first = torch.tensor([0.08 + VARIANCE_FLOOR], dtype=torch.float64)
        variance_second = torch.tensor([0.21 + VARIANCE_FLOOR], dtype=torch.float64)
        count_first = torch.tensor([10])
        count_second = torch.tensor([5])
        observed, observed_prebound = _evidence(
            "pooled_residual_gaussian",
            projection,
            mean_first,
            variance_first,
            mean_second,
            variance_second,
            count_first,
            count_second,
            torch.tensor(999.0, dtype=torch.float64),
        )
        pooled = (10.0 * 0.08 + 5.0 * 0.21) / 13.0 + VARIANCE_FLOOR
        expected_prebound = 0.5 * (0.42 + 0.11) * (
            0.17 - 0.5 * (0.42 - 0.11)
        ) / pooled
        torch.testing.assert_close(
            observed_prebound,
            torch.tensor([expected_prebound], dtype=torch.float64),
            atol=1e-12,
            rtol=1e-12,
        )
        torch.testing.assert_close(
            observed,
            torch.tanh(torch.tensor([expected_prebound], dtype=torch.float64)),
            atol=1e-12,
            rtol=1e-12,
        )

    def test_support_selected_semantic_uses_more_separating_axis(self) -> None:
        # A symmetric pair bank has a zero antisymmetric comparative axis, so
        # every non-diagonal class-name axis with nonzero separation must win.
        symmetric = 0.5 * (self.pair + self.pair.transpose(0, 1))
        comparative_axes = design_axes(symmetric, self.names, "antisymmetric")
        name_axes = design_axes(symmetric, self.names, "class_name")
        comparative_moments = design_pair_moments(
            comparative_axes, self.features, antisymmetric=True
        )
        name_moments = design_pair_moments(name_axes, self.features, antisymmetric=True)
        selected = apply_design_tiebreak(
            self.anchor,
            self.query,
            self.ids,
            comparative_axes,
            comparative_moments,
            self.is_base,
            DesignConfig(K=5, eta=0.7, variant="support_selected_semantic"),
            secondary_axes=name_axes,
            secondary_moments=name_moments,
        )
        names = apply_design_tiebreak(
            self.anchor,
            self.query,
            self.ids,
            name_axes,
            name_moments,
            self.is_base,
            DesignConfig(K=5, eta=0.7, variant="class_name_axis"),
        )
        torch.testing.assert_close(selected.correction, names.correction)

    def test_adaptive_mixture_endpoints_match_submitted_controls(self) -> None:
        comparative_axes = design_axes(self.pair, self.names, "antisymmetric")
        name_axes = design_axes(self.pair, self.names, "class_name")
        comparative_moments = design_pair_moments(
            comparative_axes, self.features, antisymmetric=True
        )
        name_moments = design_pair_moments(name_axes, self.features, antisymmetric=True)

        def apply(variant: str):
            return apply_design_tiebreak(
                self.anchor,
                self.query,
                self.ids,
                comparative_axes,
                comparative_moments,
                self.is_base,
                DesignConfig(K=5, eta=0.7, variant=variant),
                secondary_axes=name_axes,
                secondary_moments=name_moments,
            )

        gaussian = apply("support_selected_semantic")
        adaptive_gaussian = apply(adaptive_variant_key(0.0, 0.0))
        predictive = apply("support_selected_semantic_predictive_t")
        adaptive_predictive = apply(adaptive_variant_key(1.0, 0.0))
        torch.testing.assert_close(
            adaptive_gaussian.correction, gaussian.correction, atol=0.0, rtol=0.0
        )
        torch.testing.assert_close(
            adaptive_predictive.correction,
            predictive.correction,
            atol=0.0,
            rtol=0.0,
        )

    def test_adaptive_half_mix_is_exact_evidence_midpoint(self) -> None:
        comparative_axes = design_axes(self.pair, self.names, "antisymmetric")
        name_axes = design_axes(self.pair, self.names, "class_name")
        comparative_moments = design_pair_moments(
            comparative_axes, self.features, antisymmetric=True
        )
        name_moments = design_pair_moments(name_axes, self.features, antisymmetric=True)

        def correction(variant: str) -> torch.Tensor:
            return apply_design_tiebreak(
                self.anchor,
                self.query,
                self.ids,
                comparative_axes,
                comparative_moments,
                self.is_base,
                DesignConfig(K=5, eta=0.7, variant=variant),
                secondary_axes=name_axes,
                secondary_moments=name_moments,
            ).correction

        gaussian = correction(adaptive_variant_key(0.0, 0.0))
        predictive = correction(adaptive_variant_key(1.0, 0.0))
        half = correction(adaptive_variant_key(0.5, 0.0))
        torch.testing.assert_close(half, 0.5 * (gaussian + predictive))

    def test_confidence_guard_is_exact_inverse_margin_scaling(self) -> None:
        comparative_axes = design_axes(self.pair, self.names, "antisymmetric")
        name_axes = design_axes(self.pair, self.names, "class_name")
        comparative_moments = design_pair_moments(
            comparative_axes, self.features, antisymmetric=True
        )
        name_moments = design_pair_moments(name_axes, self.features, antisymmetric=True)

        def correction(variant: str) -> torch.Tensor:
            return apply_design_tiebreak(
                self.anchor,
                self.query,
                self.ids,
                comparative_axes,
                comparative_moments,
                self.is_base,
                DesignConfig(K=5, eta=0.7, variant=variant),
                secondary_axes=name_axes,
                secondary_moments=name_moments,
            ).correction

        incumbent = correction("support_selected_semantic_predictive_t")
        guarded = correction("failure_conf_s100")
        top = self.anchor.topk(5, dim=1).values
        standardized = (top - top.mean(1, keepdim=True)) / top.std(
            1, unbiased=False, keepdim=True
        ).clamp_min(1e-6)
        top_two = standardized.topk(2, dim=1).values
        gate = 1.0 / (1.0 + top_two[:, 0] - top_two[:, 1])
        torch.testing.assert_close(guarded, incumbent * gate.unsqueeze(1))

    def test_common_degree_aggregation_is_zero_sum(self) -> None:
        comparative_axes = design_axes(self.pair, self.names, "antisymmetric")
        name_axes = design_axes(self.pair, self.names, "class_name")
        comparative_moments = design_pair_moments(
            comparative_axes, self.features, antisymmetric=True
        )
        name_moments = design_pair_moments(name_axes, self.features, antisymmetric=True)
        output = apply_design_tiebreak(
            self.anchor,
            self.query,
            self.ids,
            comparative_axes,
            comparative_moments,
            self.is_base,
            DesignConfig(K=5, eta=0.7, variant="failure_common_degree"),
            secondary_axes=name_axes,
            secondary_moments=name_moments,
        )
        torch.testing.assert_close(
            output.correction.sum(1),
            torch.zeros(self.queries),
            atol=2e-6,
            rtol=0.0,
        )

    def test_base_anchor_guard_leaves_novel_anchor_rows_unchanged(self) -> None:
        comparative_axes = design_axes(self.pair, self.names, "antisymmetric")
        name_axes = design_axes(self.pair, self.names, "class_name")
        comparative_moments = design_pair_moments(
            comparative_axes, self.features, antisymmetric=True
        )
        name_moments = design_pair_moments(name_axes, self.features, antisymmetric=True)

        def correction(variant: str) -> torch.Tensor:
            return apply_design_tiebreak(
                self.anchor,
                self.query,
                self.ids,
                comparative_axes,
                comparative_moments,
                self.is_base,
                DesignConfig(K=5, eta=0.7, variant=variant),
                secondary_axes=name_axes,
                secondary_moments=name_moments,
            ).correction

        incumbent = correction("support_selected_semantic_predictive_t")
        guarded = correction("failure2_base_anchor_guard")
        top = self.anchor.topk(5, dim=1)
        standardized = (top.values - top.values.mean(1, keepdim=True)) / top.values.std(
            1, unbiased=False, keepdim=True
        ).clamp_min(1e-6)
        top_two = standardized.topk(2, dim=1).values
        soft_gate = 1.0 / (1.0 + top_two[:, 0] - top_two[:, 1])
        gate = torch.where(
            self.is_base[top.indices[:, 0]], soft_gate, torch.ones_like(soft_gate)
        )
        torch.testing.assert_close(guarded, incumbent * gate.unsqueeze(1))

    def test_half_rival_mixture_is_exact_correction_midpoint(self) -> None:
        comparative_axes = design_axes(self.pair, self.names, "antisymmetric")
        name_axes = design_axes(self.pair, self.names, "class_name")
        comparative_moments = design_pair_moments(
            comparative_axes, self.features, antisymmetric=True
        )
        name_moments = design_pair_moments(name_axes, self.features, antisymmetric=True)

        def correction(variant: str) -> torch.Tensor:
            return apply_design_tiebreak(
                self.anchor,
                self.query,
                self.ids,
                comparative_axes,
                comparative_moments,
                self.is_base,
                DesignConfig(K=5, eta=0.7, variant=variant),
                secondary_axes=name_axes,
                secondary_moments=name_moments,
            ).correction

        uniform = correction("support_selected_semantic_predictive_t")
        rival = correction("failure_rival_t100")
        mixture = correction("failure2_rival_mix50")
        torch.testing.assert_close(mixture, 0.5 * (uniform + rival))

    def test_table4_arms_are_finite_with_one_shot_novel_support(self) -> None:
        one_shot = [
            features if index < 4 else features[:1]
            for index, features in enumerate(self.features)
        ]
        for key in ("canonical", "cosine", "heteroscedastic_raw", "heteroscedastic"):
            spec = SPECS[key]
            axes = design_axes(self.pair, self.names, spec.axis)
            moments = design_pair_moments(axes, one_shot, antisymmetric=True)
            output = apply_design_tiebreak(
                self.anchor,
                self.query,
                self.ids,
                axes,
                moments,
                self.is_base,
                DesignConfig(K=5, eta=0.7, variant=key),
            )
            self.assertTrue(torch.isfinite(output.corrected_scores).all(), key)


if __name__ == "__main__":
    unittest.main()
