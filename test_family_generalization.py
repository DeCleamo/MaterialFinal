"""Focused tests for chemical-system-held-out evaluation."""

import unittest

import numpy as np
import pandas as pd

from evaluate_family_generalization import (
    evaluate_interpolator_system_holdout,
    evaluate_random_forest_system_holdout,
    evaluate_split_protocols,
)
from run_electrode_screening import composition_key


class FamilyGeneralizationTests(unittest.TestCase):
    def test_random_forest_holds_out_complete_element_systems(self):
        formulas = np.asarray([
            "Fe1", "Fe0.8Co0.2", "Fe0.6Co0.4",
            "Ni1", "Ni0.8Cu0.2", "Ni0.6Cu0.4",
            "Al1", "Al0.8Mg0.2", "Al0.6Mg0.4",
            "Ti1", "Ti0.8V0.2", "Ti0.6V0.4",
        ])
        groups = np.asarray([
            "Fe", "Co-Fe", "Co-Fe",
            "Ni", "Cu-Ni", "Cu-Ni",
            "Al", "Al-Mg", "Al-Mg",
            "Ti", "Ti-V", "Ti-V",
        ])
        features = pd.DataFrame({
            "feature_a": np.arange(len(formulas), dtype=float),
            "feature_b": np.square(np.arange(len(formulas), dtype=float)),
        })
        targets = np.arange(len(formulas), dtype=float) + 1

        summary, predictions = evaluate_random_forest_system_holdout(
            features, targets, formulas, groups, n_splits=2, n_estimators=10
        )

        self.assertEqual(summary["records"], len(formulas))
        self.assertTrue(np.isfinite(predictions["predicted_Tc_K"]).all())
        self.assertEqual(predictions.groupby("element_system")["fold"].nunique().max(), 1)

    def test_local_interpolator_abstains_on_every_held_out_system(self):
        formulas = ["Fe1", "Ni1", "Al1", "Ti1"]
        known = pd.DataFrame({
            "formula": formulas,
            "composition": [composition_key(formula) for formula in formulas],
            "tc_median_K": [2.0, 3.0, 4.0, 5.0],
        })

        summary, predictions = evaluate_interpolator_system_holdout(known, n_splits=2)

        self.assertEqual(summary["interpolator_predictions"], 0)
        self.assertEqual(summary["interpolator_coverage"], 0.0)
        self.assertIsNone(summary["interpolator_mae_K"])
        self.assertTrue(predictions["predicted_Tc_K"].isna().all())
        self.assertTrue(np.isfinite(summary["global_training_median_baseline_mae_K"]))

    def test_fixed_models_share_row_formula_and_system_splits(self):
        formulas = np.asarray([
            "Fe1", "Fe0.8Co0.2", "Fe0.6Co0.4",
            "Ni1", "Ni0.8Cu0.2", "Ni0.6Cu0.4",
            "Al1", "Al0.8Mg0.2", "Al0.6Mg0.4",
            "Ti1", "Ti0.8V0.2", "Ti0.6V0.4",
        ])
        systems = np.asarray([
            "Fe", "Co-Fe", "Co-Fe",
            "Ni", "Cu-Ni", "Cu-Ni",
            "Al", "Al-Mg", "Al-Mg",
            "Ti", "Ti-V", "Ti-V",
        ])
        features = pd.DataFrame({
            "feature_a": np.arange(len(formulas), dtype=float),
            "feature_b": np.square(np.arange(len(formulas), dtype=float)),
        })
        targets = np.arange(len(formulas), dtype=float) + 1

        summary, predictions = evaluate_split_protocols(
            features, targets, formulas, systems, n_splits=2, n_estimators=10
        )

        self.assertEqual(set(summary["protocols"]), {
            "random_row", "exact_composition", "element_system"
        })
        self.assertIn("ridge", summary["protocols"]["element_system"]["models"])
        self.assertIn("hist_gradient_boosting", summary["protocols"]["element_system"]["models"])
        self.assertEqual(predictions.filter(like="_Tc_K").isna().sum().sum(), 0)
        system_fold = predictions.groupby("element_system").element_system_fold.nunique()
        self.assertEqual(system_fold.max(), 1)


if __name__ == "__main__":
    unittest.main()
