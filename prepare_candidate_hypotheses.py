"""Export an unranked, evidence-labeled set of supported material hypotheses."""

import argparse
from pathlib import Path

import pandas as pd

from run_electrode_screening import composition_key


REFERENCE_FORMULAS = {
    "Nb": "Nb",
    "Ta": "Ta",
    "TiN": "TiN",
}


def build_reference_lookup(known):
    lookup = {}
    for row in known.itertuples(index=False):
        key = composition_key(row.formula)
        if key in lookup:
            raise ValueError(f"Duplicate normalized reference composition: {row.formula}")
        lookup[key] = row

    references = {}
    for reference, formula in REFERENCE_FORMULAS.items():
        row = lookup.get(composition_key(formula))
        if row is None:
            raise ValueError(f"Reference composition {reference} ({formula}) is missing.")
        references[reference] = row
    return references


def build_hypotheses(proposals, known):
    """Keep proposals with local support and compare Tc to measured UCI references."""
    required = {
        "formula",
        "parent",
        "crystal_prototype",
        "structure_evidence",
        "tc_predicted_K",
        "tc_estimate_low_K",
        "tc_estimate_high_K",
        "tc_error_basis",
        "nearest_distance",
        "nearby_same_system_compositions",
        "neighbors_used",
        "novelty_evidence",
        "phase_stability",
        "separate_ordering_dft",
    }
    missing = required.difference(proposals.columns)
    if missing:
        raise ValueError(f"Proposal table is missing columns: {sorted(missing)}")
    references = build_reference_lookup(known)

    supported = proposals.loc[
        proposals.tc_predicted_K.notna()
        & proposals.nearby_same_system_compositions.ge(3)
    ].copy()
    rows = []
    for row in supported.itertuples(index=False):
        output = {
            "candidate_formula": row.formula,
            "status": "unvalidated hypothesis",
            "parent_template": row.parent,
            "crystal_prototype": row.crystal_prototype,
            "estimated_Tc_K": row.tc_predicted_K,
            "stored_empirical_low_K": row.tc_estimate_low_K,
            "stored_empirical_high_K": row.tc_estimate_high_K,
            "error_scale_basis": row.tc_error_basis,
            "nearest_neighbor_distance": row.nearest_distance,
            "same_system_neighbors_within_threshold": row.nearby_same_system_compositions,
            "neighbor_measurements": row.neighbors_used,
            "selection_rationale": (
                "Predefined substitution template; retained because at least three "
                "same-element-system compositions fall within TV distance 0.08. "
                "Candidates are not ranked by Tc or a qubit-suitability score."
            ),
            "novelty_status": (
                "Not assessed outside the UCI input; absence from that dataset is not proof of novelty."
            ),
            "structure_status": row.structure_evidence,
            "phase_stability_status": row.phase_stability,
            "separate_DFT_evidence": row.separate_ordering_dft,
            "experimental_validation_status": (
                "No candidate film, resonator-loss, or qubit-coherence measurements are available."
            ),
        }
        for reference, ref_row in references.items():
            prefix = f"{reference}_reference"
            output[f"{prefix}_formula_in_dataset"] = ref_row.formula
            output[f"{prefix}_Tc_median_K"] = ref_row.tc_median_K
            output[f"{prefix}_Tc_min_K"] = ref_row.tc_min_K
            output[f"{prefix}_Tc_max_K"] = ref_row.tc_max_K
            output[f"{prefix}_record_count"] = ref_row.tc_records
        rows.append(output)

    columns = [
        "candidate_formula",
        "status",
        "parent_template",
        "crystal_prototype",
        "estimated_Tc_K",
        "stored_empirical_low_K",
        "stored_empirical_high_K",
        "error_scale_basis",
        "nearest_neighbor_distance",
        "same_system_neighbors_within_threshold",
        "neighbor_measurements",
        "selection_rationale",
        "novelty_status",
        "structure_status",
        "phase_stability_status",
        "separate_DFT_evidence",
        "experimental_validation_status",
    ]
    for reference in REFERENCE_FORMULAS:
        prefix = f"{reference}_reference"
        columns.extend([
            f"{prefix}_formula_in_dataset",
            f"{prefix}_Tc_median_K",
            f"{prefix}_Tc_min_K",
            f"{prefix}_Tc_max_K",
            f"{prefix}_record_count",
        ])
    result = pd.DataFrame(rows, columns=columns)
    if result.candidate_formula.duplicated().any():
        raise ValueError("Candidate proposal formulas must be unique.")
    if not result.empty:
        result = result.sort_values(
            ["crystal_prototype", "candidate_formula"]
        ).reset_index(drop=True)
    return result


def main():
    root = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--proposals",
        type=Path,
        default=root / "results" / "electrode_screening" / "proposed_compositions.csv",
    )
    parser.add_argument(
        "--known",
        type=Path,
        default=root / "results" / "electrode_screening" / "known_compositions.csv",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=root / "results" / "family_holdout" / "candidate_hypotheses.csv",
    )
    args = parser.parse_args()

    proposals = pd.read_csv(args.proposals)
    known = pd.read_csv(args.known)
    hypotheses = build_hypotheses(proposals, known)
    if hypotheses.empty:
        raise ValueError("No supported proposals meet the predeclared evidence threshold.")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    hypotheses.to_csv(args.output, index=False, float_format="%.6g")
    print(
        f"Exported {len(hypotheses)} unranked, unvalidated hypotheses "
        f"with Nb/Ta/TiN Tc references to {args.output}"
    )


if __name__ == "__main__":
    main()
