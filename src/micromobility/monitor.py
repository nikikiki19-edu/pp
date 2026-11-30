from __future__ import annotations

import json
import shutil
import joblib

import numpy as np
import pandas as pd

from .common import ensure_dirs, load_config, path_from_config, write_json
from .models import regression_metrics, time_split


def _psi(expected: pd.Series, actual: pd.Series, bins: int = 10) -> float:
    expected = pd.to_numeric(expected, errors="coerce").dropna()
    actual = pd.to_numeric(actual, errors="coerce").dropna()
    if expected.empty or actual.empty or expected.nunique() < 2:
        return 0.0
    edges = np.unique(np.quantile(expected, np.linspace(0, 1, bins + 1)))
    if len(edges) < 3:
        return 0.0
    edges[0], edges[-1] = -np.inf, np.inf
    e = np.histogram(expected, bins=edges)[0].astype(float) + 1e-6
    a = np.histogram(actual, bins=edges)[0].astype(float) + 1e-6
    e /= e.sum()
    a /= a.sum()
    return float(np.sum((a - e) * np.log(a / e)))


def monitor_model(config: dict | None = None, simulate_drift: bool = False) -> dict:
    config = config or load_config()
    ensure_dirs(config)
    processed = path_from_config(config, "processed")
    artifacts = path_from_config(config, "artifacts")
    table = pd.read_csv(processed / "features.csv")
    metadata = json.loads((artifacts / "model_metadata.json").read_text(encoding="utf-8"))
    predictions = pd.read_csv(artifacts / "predictions.csv")
    train, validation, test = time_split(table, config)

    # Score the active version only on dates after its training cutoff.
    if "trained_through" in metadata:
        test = table[table.date > metadata["trained_through"]].copy()
        if test.empty:
            raise ValueError("No post-training actuals are available for monitoring")
        model = joblib.load(artifacts / "model.joblib")
        predictions = test[["date", "district", "trips"]].rename(columns={"trips": "actual"})
        predictions["selected_pred"] = model.predict(test[metadata["features"]])
        predictions["baseline_pred"] = test["trips_lag_7"].to_numpy()
    compare_test = test.copy()
    if simulate_drift:
        # Demonstration mode for the defense: the monitoring system should react
        # to a changed weather distribution without modifying source data.
        compare_test["temp_c_prev_day"] = compare_test["temp_c_prev_day"] + 8
        compare_test["rain_mm_prev_day"] = compare_test["rain_mm_prev_day"] * 1.8
        # A labelled demonstration stream also degrades forecast quality.
        predictions['actual'] = predictions['actual'] * 2.5 + 200

    numeric = metadata["numeric_features"]
    calendar_features = {"dow", "month", "day_of_year", "is_weekend", "is_holiday"}
    monitored_features = [feature for feature in numeric if feature not in calendar_features]
    reference_rows = int(config.get("monitoring", {}).get("reference_window_days", 180)) * len(config.get("districts", []))
    reference = train.sort_values("date").tail(reference_rows)
    drift_rows = [{"feature": feature, "psi": _psi(reference[feature], compare_test[feature]), "simulated": simulate_drift} for feature in monitored_features]
    drift = pd.DataFrame(drift_rows).sort_values("psi", ascending=False)
    drift.to_csv(artifacts / "drift.csv", index=False)

    quality = regression_metrics(predictions["actual"], predictions["selected_pred"])
    baseline_quality = regression_metrics(predictions["actual"], predictions["baseline_pred"])
    recent = predictions.tail(int(config["monitoring"]["recent_window_days"]) * len(config["districts"]))
    recent_quality = regression_metrics(recent["actual"], recent["selected_pred"])
    psi_threshold = float(config["monitoring"]["psi_warning"])
    quality_threshold = float(config["monitoring"]["quality_multiplier"])
    drift_alert = bool(drift["psi"].max() > psi_threshold)
    evaluation = json.loads((artifacts / 'metrics.json').read_text())
    reference_mae = metadata.get('reference_mae', evaluation['metrics'][metadata['selected_model']]['validation']['MAE'])
    quality_alert = bool(recent_quality["MAE"] > reference_mae * quality_threshold)
    action = "retrain_and_compare" if drift_alert or quality_alert else "keep_current"

    result = {
        "model_version": metadata["model_version"],
        "selected_model": metadata["selected_model"],
        "simulate_drift": simulate_drift,
        "drift_alert": drift_alert,
        "quality_alert": quality_alert,
        "action": action,
        "thresholds": {"psi": psi_threshold, "quality_multiplier": quality_threshold},
        "quality": quality,
        "baseline_quality": baseline_quality,
        "recent_quality": recent_quality,
        "quality_reference_mae": reference_mae,
        "max_psi": float(drift["psi"].max()),
        "rule": "Retrain when any monitored non-calendar feature has PSI above the threshold or recent MAE exceeds saved reference MAE by the configured multiplier.",
    }
    result['evaluated_start'] = test.date.min()
    result['evaluated_end'] = test.date.max()
    from datetime import datetime, timezone
    result['checked_at'] = datetime.now(timezone.utc).isoformat()
    with (artifacts / 'monitoring_log.jsonl').open('a') as handle:
        handle.write(json.dumps(result) + '\n')
    write_json(artifacts / "monitoring.json", result)
    return result


def rollback_registry(config: dict | None = None) -> dict:
    from .lifecycle import rollback
    return rollback(config)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--simulate-drift", action="store_true")
    args = parser.parse_args()
    print(json.dumps(monitor_model(simulate_drift=args.simulate_drift), ensure_ascii=False, indent=2))
