"""
Optuna Hyperparameter Tuning Module
====================================
Bayesian optimization for all model hyperparameters using Optuna's
Tree-structured Parzen Estimator (TPE) with median pruning.

Novel contribution: Joint optimization of 6 diverse base learners
before assembling the stacking ensemble.
"""

import numpy as np
import optuna
from sklearn.model_selection import cross_val_score, KFold
from sklearn.ensemble import RandomForestRegressor, ExtraTreesRegressor
from sklearn.metrics import mean_squared_error
from xgboost import XGBRegressor

optuna.logging.set_verbosity(optuna.logging.WARNING)


def _cv_score(model, X, y, n_splits=5):
    """Compute negative RMSE via cross-validation."""
    kf = KFold(n_splits=n_splits, shuffle=True, random_state=42)
    scores = cross_val_score(
        model, X, y, cv=kf, scoring="neg_root_mean_squared_error", n_jobs=-1
    )
    return scores.mean()


# ═══════════════════════════════════════════════════════════════
# OBJECTIVE FUNCTIONS FOR EACH MODEL
# ═══════════════════════════════════════════════════════════════

def _objective_rf(trial, X, y):
    """Random Forest hyperparameter search space."""
    params = {
        "n_estimators": trial.suggest_int("n_estimators", 300, 1500, step=100),
        "max_depth": trial.suggest_int("max_depth", 10, 50),
        "min_samples_split": trial.suggest_int("min_samples_split", 2, 20),
        "min_samples_leaf": trial.suggest_int("min_samples_leaf", 1, 10),
        "max_features": trial.suggest_categorical("max_features", ["sqrt", "log2", 0.3, 0.5, 0.7]),
        "n_jobs": -1,
        "random_state": 42,
    }
    model = RandomForestRegressor(**params)
    return _cv_score(model, X, y)


def _objective_xgb(trial, X, y):
    """XGBoost hyperparameter search space."""
    params = {
        "n_estimators": trial.suggest_int("n_estimators", 500, 3000, step=100),
        "learning_rate": trial.suggest_float("learning_rate", 0.005, 0.3, log=True),
        "max_depth": trial.suggest_int("max_depth", 3, 12),
        "min_child_weight": trial.suggest_int("min_child_weight", 1, 10),
        "subsample": trial.suggest_float("subsample", 0.5, 1.0),
        "colsample_bytree": trial.suggest_float("colsample_bytree", 0.3, 1.0),
        "reg_alpha": trial.suggest_float("reg_alpha", 1e-8, 10.0, log=True),
        "reg_lambda": trial.suggest_float("reg_lambda", 1e-8, 10.0, log=True),
        "gamma": trial.suggest_float("gamma", 1e-8, 5.0, log=True),
        "tree_method": "hist",
        "device": "cpu",
        "random_state": 42,
        "verbosity": 0,
    }
    model = XGBRegressor(**params)
    return _cv_score(model, X, y)


def _objective_lgbm(trial, X, y):
    """LightGBM hyperparameter search space."""
    import lightgbm as lgb
    params = {
        "n_estimators": trial.suggest_int("n_estimators", 500, 3000, step=100),
        "learning_rate": trial.suggest_float("learning_rate", 0.005, 0.3, log=True),
        "max_depth": trial.suggest_int("max_depth", 3, 15),
        "num_leaves": trial.suggest_int("num_leaves", 15, 127),
        "min_child_samples": trial.suggest_int("min_child_samples", 5, 100),
        "subsample": trial.suggest_float("subsample", 0.5, 1.0),
        "colsample_bytree": trial.suggest_float("colsample_bytree", 0.3, 1.0),
        "reg_alpha": trial.suggest_float("reg_alpha", 1e-8, 10.0, log=True),
        "reg_lambda": trial.suggest_float("reg_lambda", 1e-8, 10.0, log=True),
        "min_split_gain": trial.suggest_float("min_split_gain", 1e-8, 1.0, log=True),
        "random_state": 42,
        "verbosity": -1,
        "n_jobs": -1,
    }
    model = lgb.LGBMRegressor(**params)
    return _cv_score(model, X, y)


def _objective_catboost(trial, X, y):
    """CatBoost hyperparameter search space."""
    from catboost import CatBoostRegressor
    params = {
        "iterations": trial.suggest_int("iterations", 500, 3000, step=100),
        "learning_rate": trial.suggest_float("learning_rate", 0.005, 0.3, log=True),
        "depth": trial.suggest_int("depth", 4, 10),
        "l2_leaf_reg": trial.suggest_float("l2_leaf_reg", 1e-3, 10.0, log=True),
        "bagging_temperature": trial.suggest_float("bagging_temperature", 0.0, 10.0),
        "random_strength": trial.suggest_float("random_strength", 1e-8, 10.0, log=True),
        "border_count": trial.suggest_int("border_count", 32, 255),
        "random_seed": 42,
        "verbose": 0,
        "thread_count": -1,
    }
    model = CatBoostRegressor(**params)
    return _cv_score(model, X, y)


def _objective_extratrees(trial, X, y):
    """ExtraTrees hyperparameter search space."""
    params = {
        "n_estimators": trial.suggest_int("n_estimators", 300, 1500, step=100),
        "max_depth": trial.suggest_int("max_depth", 10, 50),
        "min_samples_split": trial.suggest_int("min_samples_split", 2, 20),
        "min_samples_leaf": trial.suggest_int("min_samples_leaf", 1, 10),
        "max_features": trial.suggest_categorical("max_features", ["sqrt", "log2", 0.3, 0.5, 0.7]),
        "n_jobs": -1,
        "random_state": 42,
    }
    model = ExtraTreesRegressor(**params)
    return _cv_score(model, X, y)


# ═══════════════════════════════════════════════════════════════
# MAIN TUNING ENTRY POINT
# ═══════════════════════════════════════════════════════════════

OBJECTIVE_MAP = {
    "RandomForest": _objective_rf,
    "XGBoost": _objective_xgb,
    "LightGBM": _objective_lgbm,
    "CatBoost": _objective_catboost,
    "ExtraTrees": _objective_extratrees,
}


def tune_model(model_name, X, y, n_trials=100, n_splits=5):
    """
    Run Optuna Bayesian optimization for a single model.

    Args:
        model_name: Name of the model (must be in OBJECTIVE_MAP)
        X: Training features (DataFrame or ndarray)
        y: Training targets (1D array)
        n_trials: Number of Optuna trials
        n_splits: Number of CV folds for evaluation

    Returns:
        dict: Best hyperparameters found
    """
    if model_name not in OBJECTIVE_MAP:
        print(f"  [SKIP] No tuning defined for {model_name}")
        return {}

    print(f"\n{'─' * 50}")
    print(f"  OPTUNA TUNING: {model_name} ({n_trials} trials)")
    print(f"{'─' * 50}")

    y_flat = y.values.ravel() if hasattr(y, "values") else y.ravel()

    study = optuna.create_study(
        direction="maximize",  # maximize neg RMSE (less negative = better)
        sampler=optuna.samplers.TPESampler(seed=42),
        pruner=optuna.pruners.MedianPruner(n_startup_trials=10),
    )

    def objective(trial):
        return OBJECTIVE_MAP[model_name](trial, X, y_flat)

    study.optimize(objective, n_trials=n_trials, show_progress_bar=True)

    best = study.best_params
    best_score = study.best_value

    print(f"  Best RMSE: {-best_score:.4f} K")
    print(f"  Best params: {best}")

    return best


def tune_all_models(X, y, n_trials=100, model_names=None):
    """
    Tune all models and return best hyperparameters.

    Args:
        X: Training features
        y: Training targets
        n_trials: Trials per model
        model_names: List of model names to tune (default: all)

    Returns:
        dict: {model_name: best_params}
    """
    if model_names is None:
        model_names = list(OBJECTIVE_MAP.keys())

    print("\n" + "=" * 70)
    print("  BAYESIAN HYPERPARAMETER OPTIMIZATION (OPTUNA TPE)")
    print("=" * 70)
    print(f"  Models: {model_names}")
    print(f"  Trials per model: {n_trials}")

    all_best_params = {}

    for name in model_names:
        best_params = tune_model(name, X, y, n_trials=n_trials)
        all_best_params[name] = best_params

    print("\n" + "=" * 70)
    print("  TUNING COMPLETE — Best Parameters Summary")
    print("=" * 70)
    for name, params in all_best_params.items():
        print(f"\n  {name}:")
        for k, v in params.items():
            print(f"    {k}: {v}")

    return all_best_params
