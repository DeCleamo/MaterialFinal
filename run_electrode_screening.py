"""Rank electrode candidates and check composition-only Tc interpolation."""

import argparse
import json
import re
from collections import defaultdict
from fractions import Fraction
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import KFold

from compare_prototype_qe import DEFAULT_RUNS
from src.electrode_structures import METAL_SITES, TEMPLATES, write_poscar


FORMULA_TOKEN = re.compile(r"([A-Z][a-z]?)(\d+(?:\.\d*)?|\.\d+)?")
REFERENCES = ("Al", "Nb", "Ta", "TiN", "NbN")
ELECTRODE_STUDY = "https://doi.org/10.1038/s41467-021-22030-5"
MIN_NEIGHBORS = 3
MAX_DISTANCE = 0.08
PROPOSAL_SYSTEMS = {template.elements for template in TEMPLATES if template.anion}


def composition_key(formula):
    """Represent a formula by its exact normalized elemental ratios."""
    tokens = FORMULA_TOKEN.findall(formula)
    if not tokens or "".join(symbol + count for symbol, count in tokens) != formula:
        raise ValueError(f"Unrecognized formula: {formula!r}")

    amounts = defaultdict(Fraction)
    for symbol, count in tokens:
        amounts[symbol] += Fraction(count or "1")
    return normalized_ratios(amounts)


def normalized_ratios(amounts):
    total = sum(amounts.values())
    if total <= 0:
        raise ValueError(f"Formula must contain a positive amount: {formula!r}")
    return tuple((symbol, amount / total) for symbol, amount in sorted(amounts.items()) if amount)


def aggregate_measurements(source):
    data = pd.read_csv(source, usecols=["formula", "actual_Tc_K"])
    if data.isna().any().any() or not np.isfinite(data.actual_Tc_K).all():
        raise ValueError("Expected a formula and a finite reported Tc for every record.")
    data["composition"] = data.formula.map(composition_key)
    data = data.sort_values(["formula", "actual_Tc_K"])
    return (
        data.groupby("composition", sort=True)
        .agg(
            formula=("formula", "first"),
            formula_variants=("formula", "nunique"),
            tc_records=("actual_Tc_K", "size"),
            tc_median_K=("actual_Tc_K", "median"),
            tc_min_K=("actual_Tc_K", "min"),
            tc_max_K=("actual_Tc_K", "max"),
        )
        .reset_index()
    )


def system(composition):
    return tuple(symbol for symbol, _ in composition)


def fractions(composition):
    return [float(amount) for _, amount in composition]


def make_reference_vectors(elements):
    references = [dict(composition_key(formula)) for formula in REFERENCES]
    return np.array([[float(reference.get(element, 0)) for element in elements]
                     for reference in references])


def add_ranking(rows, threshold, tc_field, upper_field):
    """Apply the same Tc margin and reference-similarity rule to both lists."""
    compositions = rows.composition
    elements = sorted({element for key in compositions for element in system(key)}
                      | {element for ref in REFERENCES for element in system(composition_key(ref))})
    vectors = np.array([[float(lookup.get(element, 0)) for element in elements]
                        for lookup in compositions.map(dict)])
    distances = np.abs(vectors[:, None, :] - make_reference_vectors(elements)).sum(axis=2) / 2
    closest = distances.argmin(axis=1)
    rows["closest_reference"] = np.asarray(REFERENCES)[closest]
    rows["reference_similarity_proxy"] = np.round(1 - distances.min(axis=1), 8)
    rows["tc_margin_status"] = np.select(
        [rows[tc_field].isna(), rows[tc_field].ge(threshold), rows[upper_field].lt(threshold)],
        ["insufficient evidence", "meets margin", "below margin"],
        default="straddles margin",
    )
    rows["tc_margin_required_K"] = threshold
    rows["microwave_loss_evidence"] = "no data in this screen"
    rows["rank_reason"] = (
        "Tc screen: " + rows.tc_margin_status + "; composition similarity to "
        + rows.closest_reference + " is a proxy for chemical proximity"
    )
    margin_order = {"meets margin": 0, "straddles margin": 1,
                    "insufficient evidence": 2, "below margin": 3}
    rows = rows.sort_values(
        ["tc_margin_status", "reference_similarity_proxy", "formula"],
        ascending=[True, False, True],
        key=lambda values: values.map(margin_order) if values.name == "tc_margin_status" else values,
    ).drop(columns="composition").reset_index(drop=True)
    rows.insert(0, "rank", np.arange(1, len(rows) + 1))
    return rows


def index_by_system(training):
    entries = defaultdict(list)
    for row in training.itertuples(index=False):
        entries[system(row.composition)].append(row)
    return {
        elements: (rows, np.array([fractions(row.composition) for row in rows]))
        for elements, rows in entries.items()
    }


def neighborhood(composition, index):
    rows, matrix = index.get(system(composition), ([], None))
    if not rows:
        return [], np.array([])
    distances = np.abs(matrix - fractions(composition)).sum(axis=1) / 2
    nearest = np.argsort(distances, kind="stable")
    return [rows[i] for i in nearest], distances[nearest]


def interpolate(neighbors, distances):
    nearby = distances <= MAX_DISTANCE + 1e-12
    if np.count_nonzero(nearby) < MIN_NEIGHBORS:
        return np.nan
    selected = neighbors[:MIN_NEIGHBORS]
    weights = 1 / np.maximum(distances[:MIN_NEIGHBORS], 1e-12)
    return float(np.average([row.tc_median_K for row in selected], weights=weights))


def evaluate(known):
    """Cross-validate on distinct normalized compositions."""
    results = []
    for train_idx, test_idx in KFold(n_splits=5, shuffle=True, random_state=42).split(known):
        training = known.iloc[train_idx]
        index = index_by_system(training)
        for row in known.iloc[test_idx].itertuples(index=False):
            neighbors, distances = neighborhood(row.composition, index)
            prediction = interpolate(neighbors, distances)
            baseline = float(np.median([neighbor.tc_median_K for neighbor in neighbors])) if neighbors else np.nan
            results.append({
                "formula": row.formula,
                "actual_K": row.tc_median_K,
                "predicted_K": prediction,
                "system_median_K": baseline,
                "contains_nitrogen": "N" in system(row.composition),
                "proposal_system": system(row.composition) in PROPOSAL_SYSTEMS,
            })
    return pd.DataFrame(results)


def summarize(evaluation):
    supported = evaluation.dropna(subset=["predicted_K"])
    errors = (supported.predicted_K - supported.actual_K).abs()
    return {
        "held_out_compositions": len(evaluation),
        "predicted_compositions": len(supported),
        "coverage": len(supported) / len(evaluation) if len(evaluation) else None,
        "mae_K": float(errors.mean()) if len(errors) else None,
        "same_system_median_baseline_mae_K": (
            float((supported.system_median_K - supported.actual_K).abs().mean()) if len(errors) else None
        ),
        "p90_absolute_error_K": float(errors.quantile(0.90)) if len(errors) else None,
    }


def phase_evidence(path):
    """Index compatible Materials Project summary records by exact composition."""
    matches = defaultdict(list)
    if path is None:
        return matches
    payload = json.loads(path.read_text())
    records = payload["data"] if isinstance(payload, dict) else payload
    for record in records:
        counts = record.get("composition_reduced") or record["composition"]
        key = normalized_ratios({element: Fraction(str(value)) for element, value in counts.items()})
        entry = (record["material_id"], record.get("energy_above_hull"))
        matches[key].append(entry)
    return matches


def attach_phases(rows, matches, snapshot):
    by_system = defaultdict(list)
    for key, entries in matches.items():
        by_system[system(key)].extend((key, entry_id) for entry_id, _ in entries)
    phases = rows.composition.map(lambda key: matches.get(key, []))
    rows["materials_project_matches"] = phases.map(
        lambda entries: " ".join(f"https://materialsproject.org/materials/{entry_id}"
                                 for entry_id, _ in entries)
    )
    rows["materials_project_same_system_other_ratios"] = rows.composition.map(
        lambda key: " ".join(f"https://materialsproject.org/materials/{entry_id}"
                             for match, entry_id in by_system.get(system(key), ()) if match != key)
    )
    rows["min_mp_energy_above_hull_eV_atom"] = phases.map(
        lambda entries: min((value for _, value in entries if value is not None), default=np.nan)
    )
    rows["phase_evidence"] = np.where(
        phases.map(bool),
        "database records match the formula ratio; geometry match unverified",
        "no exact formula ratio found in supplied snapshot" if snapshot else "no phase snapshot supplied",
    )


def attach_prototype_dft(rows, source):
    """Link a separate ordered model by exact composition, without scoring it."""
    rows["separate_ordering_dft"] = ""
    if not source.is_file():
        return
    results = pd.read_csv(source)
    checks = results.loc[results.stage.isin(["refine", "check"])]
    for formula, group in checks.groupby("candidate"):
        target = composition_key(formula)
        match = rows.composition.map(lambda key: key == target)
        pairs = group.pivot(index="reference", columns="stage", values="candidate_minus_reference_meV_atom")
        differences = ", ".join(
            f"{ref} ({pair.refine:+.2f} to {pair.check:+.2f})"
            for ref, pair in pairs.iterrows()
        )
        rows.loc[match, "separate_ordering_dft"] = (
            f"Separate 10-atom {formula} ordering (QE/PBE). Candidate minus mixture "
            f"in meV/atom from the 5x5x5 to the 6x6x6 grid for {differences}. "
            "Residual stress on finer grid. Full hull unknown. "
            "See results/electrode_prototype/qe/comparisons.csv"
        )


def propose(known, error_scales, output, prototype_only):
    known_keys = set(known.composition)
    index = index_by_system(known)
    rows = []
    folder = output / "structures"
    folder.mkdir(parents=True, exist_ok=True)
    templates = TEMPLATES[:1] if prototype_only else TEMPLATES
    percentages = (10, 15, 20) if prototype_only else (5, 10, 15, 20)
    for template in templates:
        host, dopant = template.host, template.dopant
        error_K, error_basis = error_scales[template.prototype]
        for dopant_percent in percentages:
            formula = f"{host}{(100 - dopant_percent) / 100:g}{dopant}{dopant_percent / 100:g}{template.anion}"
            key = composition_key(formula)
            if key in known_keys:
                continue
            neighbors, distances = neighborhood(key, index)
            predicted = interpolate(neighbors, distances)
            nearby = int(np.count_nonzero(distances <= MAX_DISTANCE + 1e-12))
            structure_path = folder / f"{formula}.vasp"
            write_poscar(structure_path, template, METAL_SITES * dopant_percent // 100)
            rows.append({
                "composition": key,
                "formula": formula,
                "parent": template.parent,
                "crystal_prototype": template.prototype,
                "structure_file": structure_path.relative_to(output).as_posix(),
                "structure_evidence": "ideal parent with explicit metal-site substitutions; unrelaxed",
                "phase_stability": "generated structure has no computed formation or hull energy",
                "substitution": f"Replace {dopant_percent}% of {host} with {dopant} on the metal sublattice",
                "novelty_evidence": "formula ratio absent from the input dataset",
                "transmon_use_review": "literature search not completed",
                "tc_evidence": "composition model estimate" if np.isfinite(predicted) else "prediction withheld",
                "tc_predicted_K": predicted,
                "tc_estimate_low_K": max(0.0, predicted - error_K) if np.isfinite(predicted) else np.nan,
                "tc_estimate_high_K": predicted + error_K,
                "tc_error_basis": error_basis if np.isfinite(predicted) else "",
                "nearest_formula": neighbors[0].formula if neighbors else "",
                "nearest_distance": distances[0] if len(distances) else np.nan,
                "nearby_same_system_compositions": nearby,
                "coverage_reason": f"{nearby} same-system neighbors within distance {MAX_DISTANCE}; "
                                   f"requires at least {MIN_NEIGHBORS}",
                "neighbors_used": "; ".join(
                    f"{neighbor.formula} (median {neighbor.tc_median_K:g} K, "
                    f"{neighbor.tc_records} records; distance {distance:.4f})"
                    for neighbor, distance in zip(neighbors[:MIN_NEIGHBORS], distances)
                ) if np.isfinite(predicted) else "",
            })
    return pd.DataFrame(rows)


def main():
    root = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=root / "results/rankings/full_ranking.csv")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--prototype", action="store_true", help="Generate only the three Ti-Nb-N examples")
    parser.add_argument("--phase-data", type=Path, help="Optional Materials Project summary JSON snapshot")
    parser.add_argument("--operating-temperature", type=float, default=0.015, help="Kelvin")
    parser.add_argument("--margin-factor", type=float, default=10.0)
    args = parser.parse_args()
    if args.output is None:
        args.output = root / "results" / ("electrode_prototype" if args.prototype else "electrode_screening")
    if not np.isfinite(args.operating_temperature) or args.operating_temperature <= 0:
        parser.error("--operating-temperature must be finite and positive")
    if not np.isfinite(args.margin_factor) or args.margin_factor < 1:
        parser.error("--margin-factor must be finite and at least 1")
    threshold = args.operating_temperature * args.margin_factor

    known = aggregate_measurements(args.input)
    evaluation = evaluate(known)
    overall = summarize(evaluation)
    nitrogen = summarize(evaluation[evaluation.contains_nitrogen])
    proposal_systems = summarize(evaluation[evaluation.proposal_system])
    low_tc = summarize(evaluation[evaluation.actual_K <= 10])
    bcc_systems = {template.elements for template in TEMPLATES if not template.anion}
    proposal_metals = summarize(evaluation[evaluation.formula.map(
        lambda formula: system(composition_key(formula)) in bcc_systems
    )])

    if proposal_systems["predicted_compositions"] >= 20:
        error, basis = proposal_systems["p90_absolute_error_K"], "the proposed nitride element systems"
    elif nitrogen["predicted_compositions"] >= 20:
        error, basis = nitrogen["p90_absolute_error_K"], "nitrogen-containing"
    else:
        error, basis = overall["p90_absolute_error_K"], "all supported"
    if error is None:
        raise ValueError("Cross-validation produced no supported Tc estimates.")
    basis = f"90th percentile of absolute held-out errors for {basis} compositions"
    metal_error = proposal_metals["p90_absolute_error_K"]
    if proposal_metals["predicted_compositions"] >= 20:
        metal_basis = "90th percentile of absolute held-out errors for proposed alloy systems"
    else:
        metal_error = overall["p90_absolute_error_K"]
        metal_basis = "90th percentile of absolute held-out errors across supported compositions"
    matches = phase_evidence(args.phase_data)
    predictions = propose(known, {"rocksalt": (error, basis), "bcc": (metal_error, metal_basis)},
                          args.output, args.prototype)
    if predictions.empty:
        parser.error("The input already contains all formulas generated for this run.")
    predicted_count = int(predictions.tc_predicted_K.notna().sum())

    args.output.mkdir(parents=True, exist_ok=True)
    attach_phases(predictions, matches, args.phase_data)
    attach_prototype_dft(predictions, DEFAULT_RUNS / "comparisons.csv")
    attach_phases(known, matches, args.phase_data)
    known["tc_evidence"] = "reported experimental Tc; grouped by elemental ratio"
    electrode_sources = {
        composition_key("Ta"): ELECTRODE_STUDY,
        composition_key("Nb"): ELECTRODE_STUDY,
    }
    known["transmon_electrode_use_source"] = known.composition.map(electrode_sources.get).fillna("")
    known["transmon_electrode_use_evidence"] = np.where(
        known.transmon_electrode_use_source.ne(""),
        "documented electrode reference",
        "application use not reviewed",
    )
    if not args.prototype:
        add_ranking(known, threshold, "tc_min_K", "tc_max_K").to_csv(
            args.output / "known_compositions.csv", index=False, float_format="%.6g"
        )
    add_ranking(predictions, threshold, "tc_estimate_low_K", "tc_estimate_high_K").to_csv(
        args.output / "proposed_compositions.csv", index=False, float_format="%.6g"
    )
    summary = {
        "input": str(args.input),
        "records": int(known.tc_records.sum()),
        "known_compositions": len(known),
        "run_scope": "three-composition prototype" if args.prototype else "full dataset",
        "phase_snapshot": str(args.phase_data) if args.phase_data else None,
        "proposal_structures": len(predictions),
        "proposals_absent_from_input_dataset": len(predictions),
        "proposals_with_tc_estimate": predicted_count,
        "operating_temperature_K": args.operating_temperature,
        "margin_factor": args.margin_factor,
        "required_tc_K": threshold,
        "reference_compositions": REFERENCES,
        "ranking_rule": "Tc margin status, then reference similarity (1 minus total variation distance). "
                        "Reference similarity is a chemistry proxy. Tc above the margin adds no score.",
        "references": "Al, Nb and Ta are electrode references. TiN and NbN are related nitride "
                      "references. The reference set is a screening choice.",
        "tc_prediction_rule": "Inverse-distance average of three nearby same-system composition medians. "
                              "Distances are total variation of atomic fractions.",
        "maximum_neighbor_distance": MAX_DISTANCE,
        "minimum_neighbor_count": MIN_NEIGHBORS,
        "validation": "Five-fold cross-validation after exact elemental ratio aggregation; "
                      "errors are for the supported held-out compositions only.",
        "overall_cv": overall,
        "nitrogen_containing_cv": nitrogen,
        "proposed_nitride_systems_cv": proposal_systems,
        "proposed_alloy_systems_cv": proposal_metals,
        "tc_10_K_or_below_cv": low_tc,
        "proposal_error_K": error,
        "proposal_error_basis": basis,
        "alloy_proposal_error_K": metal_error,
        "alloy_proposal_error_basis": metal_basis,
        "proposal_error_interpretation": "Prediction plus or minus empirical held-out error; "
                                         "no per-formula coverage guarantee.",
        "evidence_limits": "Microwave loss, film fabrication, phase stability, and application novelty "
                           "require separate evidence. Formula absence refers only to the input dataset.",
    }
    (args.output / "validation.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(f"Analyzed {len(known):,} known compositions. Proposed {len(predictions)} substitutions "
          f"with {predicted_count} supported Tc estimates. Outputs: {args.output}")


if __name__ == "__main__":
    main()
