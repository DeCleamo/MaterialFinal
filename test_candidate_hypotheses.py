"""Tests for unranked candidate-hypothesis selection."""

import unittest

import pandas as pd

from prepare_candidate_hypotheses import build_hypotheses, build_reference_lookup
from run_electrode_screening import composition_key


class CandidateHypothesisTests(unittest.TestCase):
    def test_only_supported_proposals_are_exported_without_rank(self):
        proposals = pd.DataFrame([
            {
                "formula": "Ti0.9Nb0.1N",
                "parent": "TiN",
                "crystal_prototype": "rocksalt",
                "structure_evidence": "ideal and unrelaxed",
                "tc_predicted_K": 7.0,
                "tc_estimate_low_K": 4.0,
                "tc_estimate_high_K": 10.0,
                "tc_error_basis": "empirical error scale",
                "nearest_distance": 0.01,
                "nearby_same_system_compositions": 3,
                "neighbors_used": "three local measurements",
                "novelty_evidence": "formula absent from input",
                "phase_stability": "not computed",
                "separate_ordering_dft": "",
            },
            {
                "formula": "Ti0.95Nb0.05N",
                "parent": "TiN",
                "crystal_prototype": "rocksalt",
                "structure_evidence": "ideal and unrelaxed",
                "tc_predicted_K": float("nan"),
                "tc_estimate_low_K": float("nan"),
                "tc_estimate_high_K": float("nan"),
                "tc_error_basis": "",
                "nearest_distance": 0.02,
                "nearby_same_system_compositions": 2,
                "neighbors_used": "",
                "novelty_evidence": "formula absent from input",
                "phase_stability": "not computed",
                "separate_ordering_dft": "",
            },
        ])
        known = pd.DataFrame([
            {"formula": "Nb1", "tc_records": 2, "tc_median_K": 9.0, "tc_min_K": 8.0, "tc_max_K": 10.0},
            {"formula": "Ta1", "tc_records": 3, "tc_median_K": 4.0, "tc_min_K": 3.0, "tc_max_K": 5.0},
            {"formula": "N1Ti1", "tc_records": 4, "tc_median_K": 5.0, "tc_min_K": 4.0, "tc_max_K": 6.0},
        ])

        result = build_hypotheses(proposals, known)

        self.assertEqual(result.candidate_formula.tolist(), ["Ti0.9Nb0.1N"])
        self.assertNotIn("rank", result.columns)
        self.assertEqual(result.iloc[0].status, "unvalidated hypothesis")
        self.assertEqual(result.iloc[0].Nb_reference_Tc_median_K, 9.0)
        self.assertEqual(result.iloc[0].TiN_reference_Tc_median_K, 5.0)
        self.assertIn("not proof of novelty", result.iloc[0].novelty_status)

    def test_reference_lookup_is_formula_order_invariant(self):
        known = pd.DataFrame([
            {"formula": "Nb1", "tc_records": 1, "tc_median_K": 9.0, "tc_min_K": 9.0, "tc_max_K": 9.0},
            {"formula": "Ta1", "tc_records": 1, "tc_median_K": 4.0, "tc_min_K": 4.0, "tc_max_K": 4.0},
            {"formula": "N1Ti1", "tc_records": 1, "tc_median_K": 5.0, "tc_min_K": 5.0, "tc_max_K": 5.0},
        ])
        self.assertEqual(composition_key("TiN"), composition_key("N1Ti1"))
        with self.assertRaisesRegex(ValueError, "missing"):
            build_reference_lookup(known.iloc[:2])


if __name__ == "__main__":
    unittest.main()
