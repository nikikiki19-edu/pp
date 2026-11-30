from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.base import BaseEstimator, RegressorMixin

class SeasonalNaive(RegressorMixin, BaseEstimator):
    def fit(self, X, y=None): return self
    def predict(self, X): return X["trips_lag_7"].to_numpy()

from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from .common import ensure_dirs, load_config, path_from_config, stable_hash, write_json


def regression_metrics(y_true: pd.Series | np.ndarray, y_pred: pd.Series | np.ndarray) -> dict[str, float]:
    actual = np.asarray(y_true, dtype=float)
    predicted = np.asarray(y_pred, dtype=float)
    error = actual - predicted
    return {
        "MAE": float(np.mean(np.abs(error))),
        "RMSE": float(np.sqrt(np.mean(error**2))),
        "WAPE": float(np.sum(np.abs(error)) / max(np.sum(np.abs(actual)), 1e-9)),
        "MAPE": float(np.mean(np.abs(error) / np.maximum(np.abs(actual), 1))) * 100,
    }


def time_split(table: pd.DataFrame, config: dict) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    dates = np.array(sorted(table["date"].unique()))
    train_cut = int(len(dates) * config["validation"]["train_fraction"])
    val_cut = int(len(dates) * (config["validation"]["train_fraction"] + config["validation"]["validation_fraction"]))
    train_dates, val_dates, test_dates = dates[:train_cut], dates[train_cut:val_cut], dates[val_cut:]
    train = table[table["date"].isin(train_dates)].copy()
    validation = table[table["date"].isin(val_dates)].copy()
    test = table[table["date"].isin(test_dates)].copy()
    return train, validation, test


def _model_pipeline(model, numeric: list[str], categorical: list[str]) -> Pipeline:
    numeric_pipe = Pipeline([("impute", SimpleImputer(strategy="median")), ("scale", StandardScaler())])
    categorical_pipe = Pipeline(
        [
            ("impute", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )
    preprocess = ColumnTransformer(
        [("numeric", numeric_pipe, numeric), ("categorical", categorical_pipe, categorical)],
        remainder="drop",
        verbose_feature_names_out=True,
    )
    return Pipeline([("preprocess", preprocess), ("model", model)])


def model_factories(seed: int, numeric: list[str], categorical: list[str], parameters=None) -> dict[str, Pipeline]:
    result = {
        "ridge": _model_pipeline(Ridge(alpha=2.0), numeric, categorical),
        "random_forest": _model_pipeline(
            RandomForestRegressor(n_estimators=220, min_samples_leaf=2, random_state=seed, n_jobs=-1), numeric, categorical
        ),
        "hist_gradient_boosting": _model_pipeline(
            HistGradientBoostingRegressor(max_iter=180, learning_rate=0.06, max_leaf_nodes=24, random_state=seed), numeric, categorical
        ),
    }

    for name, values in (parameters or {}).items():
        result[name].set_params(**{f'model__{k}': v for k, v in values.items()})
    return result


def _features_from_metadata(processed: Path) -> tuple[list[str], list[str]]:
    metadata = json.loads((processed / "feature_metadata.json").read_text(encoding="utf-8"))
    return metadata["numeric"], metadata["categorical"]


def _select_features(train: pd.DataFrame, numeric: list[str], target: str, artifacts: Path) -> list[str]:
    """Select a compact numeric space using only the training period."""
    with np.errstate(invalid="ignore", divide="ignore"):
        scores = train[numeric].corrwith(train[target]).abs().fillna(0).sort_values(ascending=False)
    selected = scores.head(min(18, len(scores))).index.tolist()
    # Keep the business-critical temporal and weather signals even if a small
    # sample gives them a low univariate score.
    for required in ["trips_lag_7", "trips_roll_mean_7", "temp_c_prev_day", "rain_mm_prev_day"]:
        if required in numeric and required not in selected:
            selected.append(required)
    pd.DataFrame({"feature": scores.index, "abs_train_correlation": scores.values, "selected": scores.index.isin(selected)}).to_csv(
        artifacts / "feature_selection.csv", index=False
    )
    return selected


def train_models(config: dict | None = None) -> dict:
    config = config or load_config()
    ensure_dirs(config)
    processed = path_from_config(config, "processed")
    artifacts = path_from_config(config, "artifacts")
    table = pd.read_csv(processed / "features.csv")
    numeric_all, categorical = _features_from_metadata(processed)
    train, validation, test = time_split(table, config)
    numeric = _select_features(train, numeric_all, "trips", artifacts)
    feature_cols = numeric + categorical
    y_train, y_val, y_test = train["trips"], validation["trips"], test["trips"]

    models = model_factories(int(config["seed"]), numeric, categorical, config.get("model_parameters"))
    metrics: dict[str, dict] = {}
    validation_predictions: dict[str, np.ndarray] = {}
    test_predictions: dict[str, np.ndarray] = {}
    validation_predictions["seasonal_naive"] = validation["trips_lag_7"].to_numpy()
    test_predictions["seasonal_naive"] = test["trips_lag_7"].to_numpy()
    metrics["seasonal_naive"] = {"validation": regression_metrics(y_val, validation_predictions["seasonal_naive"])}

    for name, model in models.items():
        model.fit(train[feature_cols], y_train)
        validation_predictions[name] = model.predict(validation[feature_cols])
        metrics[name] = {"validation": regression_metrics(y_val, validation_predictions[name])}

    full = model_factories(int(config['seed']), numeric_all, categorical, config.get('model_parameters'))['ridge']
    full.fit(train[numeric_all + categorical], y_train)
    write_json(artifacts / 'feature_ablation.json', {
        'all_features_validation': regression_metrics(y_val, full.predict(validation[numeric_all + categorical])),
        'selected_features_validation': metrics['ridge']['validation'],
        'selection_uses_train_only': True})
    selection = min(metrics, key=lambda key: metrics[key]["validation"]["MAE"])
    selected_model = SeasonalNaive() if selection == "seasonal_naive" else models[selection]
    selected_model.fit(pd.concat([train, validation])[feature_cols], pd.concat([y_train, y_val]))
    test_predictions[selection] = selected_model.predict(test[feature_cols])
    for name, model in models.items():
        if name not in test_predictions:
            model.fit(pd.concat([train, validation])[feature_cols], pd.concat([y_train, y_val]))
            test_predictions[name] = model.predict(test[feature_cols])
        metrics[name]["holdout"] = regression_metrics(y_test, test_predictions[name])
    metrics["seasonal_naive"]["holdout"] = regression_metrics(y_test, test_predictions["seasonal_naive"])

    now = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    data_version = json.loads((processed / "quality_report.json").read_text(encoding="utf-8"))["data_version"]
    model_version = f"{selection}-{stable_hash({'data_version': data_version, 'seed': config['seed'], 'selection': selection, 'created_at': now})}"
    if selection == "seasonal_naive":
        serving_name = "ridge"
    else:
        serving_name = selection
    versioned_artifact = artifacts / f"model_{model_version}.joblib"
    joblib.dump(selected_model, versioned_artifact)
    joblib.dump(selected_model, artifacts / "model.joblib")

    all_test = test[["date", "district", "trips"]].rename(columns={"trips": "actual"}).copy()
    all_test["selected_model"] = selection
    all_test["selected_pred"] = test_predictions[selection]
    all_test["baseline_pred"] = test_predictions["seasonal_naive"]
    all_test["residual"] = all_test["actual"] - all_test["selected_pred"]
    all_test.to_csv(artifacts / "predictions.csv", index=False)

    experiment = {
        "experiment_id": f"exp-{now}",
        "timestamp": now,
        "data_version": data_version,
        "seed": int(config["seed"]),
        "models": list(metrics),
        "parameters": {name: model.named_steps["model"].get_params() for name, model in models.items()},
        "selected_model": selection,
        "features": feature_cols,
        "validation": {"train_end": train["date"].max(), "validation_end": validation["date"].max(), "holdout_start": test["date"].min()},
        "metrics": metrics,
        "config": config,
        "model_parameters": config.get("model_parameters", {}),
    }
    snapshot = artifacts / "experiments" / experiment["experiment_id"]
    snapshot.mkdir(parents=True, exist_ok=True)
    table.to_csv(snapshot / "features.csv", index=False)
    for filename in ("feature_metadata.json", "quality_report.json"):
        (snapshot / filename).write_bytes((processed / filename).read_bytes())
    write_json(snapshot / "experiment.json", experiment)
    with (artifacts / "experiment_log.jsonl").open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(experiment, ensure_ascii=False, indent=None) + "\n")
    write_json(artifacts / "metrics.json", experiment)
    write_json(
        artifacts / "model_metadata.json",
        {
            "model_version": model_version,
            "selected_model": selection,
            "serving_artifact": "model.joblib",
            "features": feature_cols,
            "numeric_features": numeric,
            "categorical_features": categorical,
            "target": "trips",
            "reference_mae": metrics[selection]["validation"]["MAE"],
            "seed": int(config["seed"]),
            "data_version": data_version,
            "created_at": now,
            "trained_through": validation["date"].max(),
            "model_parameters": config.get("model_parameters", {}),
        },
    )
    metadata = json.loads((artifacts / "model_metadata.json").read_text())
    metadata["serving_artifact"] = versioned_artifact.name
    write_json(artifacts / f"metadata_{model_version}.json", metadata)
    registry_path = artifacts / "model_registry.json"
    previous_registry = json.loads(registry_path.read_text(encoding="utf-8")) if registry_path.exists() else {"versions": []}
    previous_versions = previous_registry.get("versions", [])
    for item in previous_versions:
        if item.get("status") == "production":
            item["status"] = "archived"
    registry = {
        "active_version": model_version,
        "versions": previous_versions
        + [
            {
                "version": model_version,
                "model": selection,
                "artifact": versioned_artifact.name,
                "metadata_artifact": f"metadata_{model_version}.json",
                "status": "production",
                "metrics": metrics[selection],
                "features": feature_cols,
                "data_version": data_version,
                "created_at": now,
            "trained_through": validation["date"].max(),
            "model_parameters": config.get("model_parameters", {}),
            }
        ],
        "rollback_rule": "Restore the latest archived version if monitoring recommends rollback and its holdout MAE is better.",
    }
    write_json(artifacts / "model_registry.json", registry)
    return {"selection": selection, "metrics": metrics, "model_version": model_version, "rows": len(table)}


if __name__ == "__main__":
    print(json.dumps(train_models(), ensure_ascii=False, indent=2))
