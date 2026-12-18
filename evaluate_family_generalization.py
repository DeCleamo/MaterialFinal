"""Evaluate Tc models with entire elemental systems held out."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold, KFold
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from run_electrode_screening import (
    aggregate_measurements,
    composition_key,
    index_by_system,
    interpolate,
    neighborhood,
    system,
)


def element_system(formula):
    """Return a stable label for a formula's set of elements."""
    return "-".join(system(composition_key(formula)))


def load_aligned_uci_data(train_path, formula_path):
    """Load UCI descriptors and verify formula/target row alignment."""
    data = pd.read_csv(train_path)
    formula_data = pd.read_csv(formula_path, usecols=["critical_temp", "material"])
    if "critical_temp" not in data:
        raise ValueError(f"{train_path} must contain a critical_temp column.")
    if len(data) != len(formula_data):
        raise ValueError("UCI feature and formula files have different row counts.")
    if not np.array_equal(data["critical_temp"].to_numpy(), formula_data["critical_temp"].to_numpy()):
        raise ValueError("UCI feature and formula files have misaligned critical_temp rows.")
    if formula_data["material"].isna().any() or formula_data["material"].astype(str).str.strip().eq("").any():
        raise ValueError("Every UCI row must have a non-empty material formula.")

    feature_columns = [column for column in data.columns if column != "critical_temp"]
    features = data[feature_columns]
    targets = data["critical_temp"].to_numpy(dtype=float)
    if features.shape[1] != 81:
        raise ValueError(f"Expected 81 UCI descriptors; found {features.shape[1]}.")
    if not np.isfinite(features.to_numpy(dtype=float)).all() or not np.isfinite(targets).all():
        raise ValueError("UCI inputs must contain only finite numeric values.")

    formulas = formula_data["material"].astype(str).to_numpy()
    groups = np.asarray([element_system(formula) for formula in formulas])
    return features, targets, formulas, groups


def metric_summary(actual, predicted):
    return {
        "r2": float(r2_score(actual, predicted)),
        "mae_K": float(mean_absolute_error(actual, predicted)),
        "rmse_K": float(np.sqrt(mean_squared_error(actual, predicted))),
    }


def build_benchmark_models(n_estimators):
    """Create fixed, untuned baselines for a split-protocol comparison."""
    return {
        "median_baseline": lambda: DummyRegressor(strategy="median"),
        "ridge": lambda: make_pipeline(StandardScaler(), Ridge(alpha=1.0)),
        "random_forest": lambda: RandomForestRegressor(
            n_estimators=n_estimators,
            max_depth=20,
            min_samples_split=5,
            min_samples_leaf=3,
            max_features="sqrt",
            n_jobs=-1,
            random_state=42,
        ),
        "hist_gradient_boosting": lambda: HistGradientBoostingRegressor(
            max_iter=150,
            learning_rate=0.08,
            max_leaf_nodes=31,
            l2_regularization=1.0,
            random_state=42,
        ),
    }


def evaluate_split_protocols(features, targets, formulas, systems, n_splits=5,
                              n_estimators=500):
    """Compare fixed regressors under row-, formula-, and system-held-out CV."""
    if n_splits < 2:
        raise ValueError("n_splits must be at least 2.")
    if len(targets) != len(formulas) or len(targets) != len(systems):
        raise ValueError("Features, targets, formulas, and systems must have equal lengths.")

    formula_groups = np.asarray([
        repr(composition_key(formula)) for formula in formulas
    ])
    protocols = {
        "random_row": (KFold(n_splits=n_splits, shuffle=True, random_state=42), None),
        "exact_composition": (
            GroupKFold(n_splits=n_splits),
            formula_groups,
        ),
        "element_system": (GroupKFold(n_splits=n_splits), systems),
    }
    predictions = pd.DataFrame({
        "formula": formulas,
        "composition_group": formula_groups,
        "element_system": systems,
        "actual_Tc_K": targets,
    })
    protocol_summaries = {}
    models = build_benchmark_models(n_estimators)

    for protocol_name, (splitter, groups) in protocols.items():
        fold_ids = np.full(len(targets), -1, dtype=int)
        protocol_predictions = {
            model_name: np.full(len(targets), np.nan) for model_name in models
        }
        fold_metrics = {model_name: [] for model_name in models}
        split_iterator = splitter.split(features, targets, groups)

        for fold_id, (train_idx, test_idx) in enumerate(split_iterator, start=1):
            if groups is not None and set(groups[train_idx]).intersection(groups[test_idx]):
                raise RuntimeError(f"Group leakage detected in {protocol_name}, fold {fold_id}.")
            fold_ids[test_idx] = fold_id

            for model_name, factory in models.items():
                model = factory()
                model.fit(features.iloc[train_idx], targets[train_idx])
                fold_prediction = model.predict(features.iloc[test_idx])
                protocol_predictions[model_name][test_idx] = fold_prediction
                fold_metrics[model_name].append({
                    "fold": fold_id,
                    "training_records": int(len(train_idx)),
                    "held_out_records": int(len(test_idx)),
                    **metric_summary(targets[test_idx], fold_prediction),
                })

        if (fold_ids < 1).any():
            raise RuntimeError(f"{protocol_name} did not predict every row exactly once.")

        model_summaries = {}
        for model_name, values in protocol_predictions.items():
            if np.isnan(values).any():
                raise RuntimeError(f"{model_name} did not predict every {protocol_name} row.")
            predictions[f"{protocol_name}_{model_name}_Tc_K"] = values
            absolute_errors = np.abs(targets - values)
            per_system_errors = pd.DataFrame({
                "system": systems,
                "absolute_error": absolute_errors,
            }).groupby("system").absolute_error.mean()
            model_summaries[model_name] = {
                **metric_summary(targets, values),
                "system_macro_mae_K": float(per_system_errors.mean()),
                "folds": fold_metrics[model_name],
            }

        predictions[f"{protocol_name}_fold"] = fold_ids
        protocol_summaries[protocol_name] = {
            "method": (
                "5-fold shuffled row KFold; same formulas/systems may occur across folds."
                if protocol_name == "random_row"
                else (
                    "5-fold GroupKFold by exact normalized elemental ratios."
                    if protocol_name == "exact_composition"
                    else "5-fold GroupKFold by exact elemental-system set."
                )
            ),
            "groups": int(len(np.unique(groups))) if groups is not None else None,
            "models": model_summaries,
        }

    return {
        "fold_count": n_splits,
        "feature_count": int(features.shape[1]),
        "record_count": int(len(targets)),
        "target": "reported critical temperature in K",
        "models": {
            "median_baseline": "DummyRegressor(strategy='median')",
            "ridge": "StandardScaler + Ridge(alpha=1.0)",
            "random_forest": (
                f"RandomForestRegressor(n_estimators={n_estimators}, max_depth=20, "
                "min_samples_split=5, min_samples_leaf=3, max_features='sqrt')"
            ),
            "hist_gradient_boosting": (
                "HistGradientBoostingRegressor(max_iter=150, learning_rate=0.08, "
                "max_leaf_nodes=31, l2_regularization=1.0)"
            ),
        },
        "tuning": (
            "No hyperparameter search was performed. These are fixed baseline comparisons; "
            "do not select a final model from these CV scores without nested validation."
        ),
        "protocols": protocol_summaries,
    }, predictions


def evaluate_random_forest_system_holdout(features, targets, formulas, groups,
                                          n_splits=5, n_estimators=500):
    """Fit the project's RF hyperparameters on raw UCI descriptors per fold."""
    if len(np.unique(groups)) < n_splits:
        raise ValueError("The number of distinct elemental systems must be at least n_splits.")

    predictions = np.full(len(targets), np.nan)
    baseline_predictions = np.full(len(targets), np.nan)
    fold_ids = np.full(len(targets), -1, dtype=int)
    splitter = GroupKFold(n_splits=n_splits)
    folds = []

    for fold_id, (train_idx, test_idx) in enumerate(
        splitter.split(features, targets, groups), start=1
    ):
        train_groups = set(groups[train_idx])
        test_groups = set(groups[test_idx])
        if train_groups.intersection(test_groups):
            raise RuntimeError("An elemental system appears in both train and test.")

        model = RandomForestRegressor(
            n_estimators=n_estimators,
            max_depth=20,
            min_samples_split=5,
            min_samples_leaf=3,
            max_features="sqrt",
            n_jobs=-1,
            random_state=42,
        )
        model.fit(features.iloc[train_idx], targets[train_idx])
        predictions[test_idx] = model.predict(features.iloc[test_idx])
        baseline_predictions[test_idx] = np.median(targets[train_idx])
        fold_ids[test_idx] = fold_id

        folds.append({
            "fold": fold_id,
            "training_records": int(len(train_idx)),
            "held_out_records": int(len(test_idx)),
            "training_element_systems": int(len(train_groups)),
            "held_out_element_systems": int(len(test_groups)),
            "random_forest": metric_summary(targets[test_idx], predictions[test_idx]),
            "training_median_baseline": metric_summary(
                targets[test_idx], baseline_predictions[test_idx]
            ),
        })

    if np.isnan(predictions).any() or (fold_ids < 1).any():
        raise RuntimeError("Grouped cross-validation did not generate one prediction per row.")

    out_of_fold = pd.DataFrame({
        "formula": formulas,
        "element_system": groups,
        "fold": fold_ids,
        "actual_Tc_K": targets,
        "predicted_Tc_K": predictions,
        "training_median_baseline_K": baseline_predictions,
    })
    summary = {
        "method": "GroupKFold grouped by the exact set of elements in each formula",
        "fold_count": n_splits,
        "held_out_element_systems": int(len(np.unique(groups))),
        "records": int(len(targets)),
        "predicted_records": int(np.isfinite(predictions).sum()),
        "prediction_coverage": float(np.isfinite(predictions).mean()),
        "features": int(features.shape[1]),
        "model": (
            "RandomForestRegressor using project defaults (500 trees, max_depth=20, "
            "min_samples_split=5, min_samples_leaf=3, max_features=sqrt); raw 81 UCI descriptors"
        ),
        "random_forest": metric_summary(targets, predictions),
        "training_median_baseline": metric_summary(targets, baseline_predictions),
        "folds": folds,
        "interpretation": (
            "This is a new raw-descriptor RF system-transfer benchmark, not a rerun of the "
            "saved 104-feature pipeline or its random row split."
        ),
    }
    return summary, out_of_fold


def evaluate_interpolator_system_holdout(known, n_splits=5):
    """Measure abstention and a global-median baseline on unseen element systems."""
    groups = np.asarray([
        "-".join(system(composition)) for composition in known["composition"]
    ])
    if len(np.unique(groups)) < n_splits:
        raise ValueError("The number of distinct elemental systems must be at least n_splits.")

    splitter = GroupKFold(n_splits=n_splits)
    rows = []
    folds = []
    for fold_id, (train_idx, test_idx) in enumerate(
        splitter.split(known, groups=groups), start=1
    ):
        training = known.iloc[train_idx]
        testing = known.iloc[test_idx]
        train_groups = set(groups[train_idx])
        test_groups = set(groups[test_idx])
        if train_groups.intersection(test_groups):
            raise RuntimeError("An elemental system appears in both train and test.")

        index = index_by_system(training)
        global_median = float(training["tc_median_K"].median())
        supported_count = 0
        for row in testing.itertuples(index=False):
            neighbors, distances = neighborhood(row.composition, index)
            predicted = interpolate(neighbors, distances)
            supported_count += int(np.isfinite(predicted))
            rows.append({
                "formula": row.formula,
                "element_system": "-".join(system(row.composition)),
                "fold": fold_id,
                "actual_Tc_K": row.tc_median_K,
                "predicted_Tc_K": predicted,
                "global_training_median_baseline_K": global_median,
            })

        folds.append({
            "fold": fold_id,
            "training_element_systems": len(train_groups),
            "held_out_element_systems": len(test_groups),
            "held_out_compositions": len(testing),
            "interpolator_predictions": supported_count,
        })

    evaluation = pd.DataFrame(rows)
    supported = evaluation.dropna(subset=["predicted_Tc_K"])
    summary = {
        "method": "GroupKFold grouped by the exact set of elements in each formula",
        "fold_count": n_splits,
        "held_out_element_systems": int(len(np.unique(groups))),
        "held_out_compositions": int(len(evaluation)),
        "interpolator_predictions": int(len(supported)),
        "interpolator_coverage": float(len(supported) / len(evaluation)),
        "interpolator_mae_K": (
            float(mean_absolute_error(supported["actual_Tc_K"], supported["predicted_Tc_K"]))
            if len(supported) else None
        ),
        "global_training_median_baseline_mae_K": float(mean_absolute_error(
            evaluation["actual_Tc_K"], evaluation["global_training_median_baseline_K"]
        )),
        "folds": folds,
        "interpretation": (
            "The local interpolator requires neighbors from the same elemental system. "
            "With every system held out as a group, it abstains for all compositions; "
            "its error is therefore undefined, not zero."
        ),
    }
    return summary, evaluation


def main():
    root = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", type=Path, default=root / "data" / "train.csv")
    parser.add_argument("--formulas", type=Path, default=root / "data" / "unique_m.csv")
    parser.add_argument(
        "--ranking", type=Path, default=root / "results" / "rankings" / "full_ranking.csv"
    )
    parser.add_argument("--output", type=Path, default=root / "results" / "family_holdout")
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--trees", type=int, default=500)
    args = parser.parse_args()
    if args.folds < 2:
        parser.error("--folds must be at least 2")
    if args.trees < 1:
        parser.error("--trees must be positive")

    features, targets, formulas, groups = load_aligned_uci_data(args.train, args.formulas)
    benchmark_summary, benchmark_predictions = evaluate_split_protocols(
        features, targets, formulas, groups, args.folds, args.trees
    )
    system_results = benchmark_summary["protocols"]["element_system"]["models"]
    rf_summary = {
        "method": benchmark_summary["protocols"]["element_system"]["method"],
        "fold_count": args.folds,
        "held_out_element_systems": int(len(np.unique(groups))),
        "records": int(len(targets)),
        "features": int(features.shape[1]),
        "random_forest": {
            key: value for key, value in system_results["random_forest"].items()
            if key != "folds"
        },
        "training_median_baseline": {
            key: value for key, value in system_results["median_baseline"].items()
            if key != "folds"
        },
        "prediction_coverage": 1.0,
        "model": benchmark_summary["models"]["random_forest"],
        "interpretation": (
            "Raw-descriptor RF system-transfer benchmark. The split-protocol table also "
            "reports exact-composition and random-row comparisons."
        ),
    }
    rf_predictions = benchmark_predictions.loc[
        :, [
            "formula",
            "element_system",
            "element_system_fold",
            "actual_Tc_K",
            "element_system_random_forest_Tc_K",
            "element_system_median_baseline_Tc_K",
        ]
    ].rename(columns={
        "element_system_fold": "fold",
        "element_system_random_forest_Tc_K": "predicted_Tc_K",
        "element_system_median_baseline_Tc_K": "training_median_baseline_K",
    })
    known = aggregate_measurements(args.ranking)
    interpolation_summary, interpolation_predictions = evaluate_interpolator_system_holdout(
        known, args.folds
    )

    args.output.mkdir(parents=True, exist_ok=True)
    rf_predictions.to_csv(args.output / "random_forest_predictions.csv", index=False)
    benchmark_predictions.to_csv(
        args.output / "split_protocol_predictions.csv", index=False
    )
    interpolation_predictions.to_csv(
        args.output / "interpolator_predictions.csv", index=False
    )
    summary = {
        "source": "UCI Superconductivity dataset (ID 464)",
        "data_integrity": {
            "records": int(len(features)),
            "feature_count": int(features.shape[1]),
            "formula_target_rows_exactly_aligned": True,
            "distinct_element_systems": int(len(np.unique(groups))),
        },
        "supervised_random_forest": rf_summary,
        "fixed_model_split_benchmark": benchmark_summary,
        "same_system_composition_interpolator": interpolation_summary,
    }
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps({
        "records": len(features),
        "element_systems": len(np.unique(groups)),
        "random_forest_system_holdout_mae_K": rf_summary["random_forest"]["mae_K"],
        "interpolator_coverage": interpolation_summary["interpolator_coverage"],
        "output": str(args.output),
    }, indent=2))


if __name__ == "__main__":
    main()
