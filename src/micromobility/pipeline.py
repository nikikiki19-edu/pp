from __future__ import annotations

import argparse
import json

from .common import load_config
from .explain import explain_model, explain_prediction
from .features import build_features
from .ingest import ingest_sources
from .models import train_models
from .monitor import monitor_model
from .synthetic import generate_sources
from .lifecycle import forecast_next, retrain, rollback
from .experiments import tune, replay


def run_all(force_sources: bool = False) -> dict:
    config = load_config()
    generated = generate_sources(config, force=force_sources)
    load_tail = ingest_sources(config)
    features = build_features(config)
    config = tune(config)
    training = train_models(config)
    monitoring = monitor_model(config)
    retraining = retrain(config)
    future = forecast_next(config)
    explanation = explain_model(config)
    return {
        "generated": generated,
        "loads": load_tail.to_dict(orient="records"),
        "feature_rows": len(features),
        "training": training,
        "explanation": explanation,
        "monitoring": monitoring,
        "retraining": retraining,
        "future_forecast": future,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="End-to-end micromobility forecasting pipeline")
    parser.add_argument("command", choices=["generate", "ingest", "features", "train", "explain", "monitor", "forecast", "retrain", "rollback", "tune", "replay", "all"])
    parser.add_argument("--force", action="store_true", help="Regenerate deterministic source files")
    parser.add_argument("--simulate-drift", action="store_true", help="Run monitoring demonstration with a distribution shift")
    parser.add_argument('--date')
    parser.add_argument('--district')
    parser.add_argument('--experiment-id')
    args = parser.parse_args()
    config = load_config()
    if args.command == "generate":
        result = generate_sources(config, force=args.force)
    elif args.command == "ingest":
        result = ingest_sources(config).to_dict(orient="records")
    elif args.command == "features":
        result = {"rows": len(build_features(config))}
    elif args.command == "train":
        result = train_models(config)
    elif args.command == "explain":
        result = explain_prediction(args.date, args.district, config) if args.date and args.district else explain_model(config)
    elif args.command == "monitor":
        result = monitor_model(config, simulate_drift=args.simulate_drift)
        result["retraining"] = retrain(config)
        forecast_next(config)
        explain_model(config)
    elif args.command == "forecast":
        result = forecast_next(config)
    elif args.command == "retrain":
        result = retrain(config, force=args.force)
        forecast_next(config)
        explain_model(config)
    elif args.command == "rollback":
        result = rollback(config)
        forecast_next(config)
        explain_model(config)
    elif args.command == 'tune':
        result = tune(config)
    elif args.command == 'replay':
        if not args.experiment_id: parser.error('--experiment-id is required')
        result = replay(args.experiment_id, config)
    else:
        result = run_all(force_sources=args.force)
    print(json.dumps(result, ensure_ascii=False, indent=2, default=str))


if __name__ == "__main__":
    main()
