from __future__ import annotations

import json

import joblib
import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance

from .common import ensure_dirs, load_config, path_from_config
from .models import time_split


def _mae(model, X: pd.DataFrame, y: pd.Series) -> float:
    return float(np.mean(np.abs(y.to_numpy() - model.predict(X))))


def explain_model(config: dict | None = None) -> dict:
    config = config or load_config()
    ensure_dirs(config)
    processed = path_from_config(config, "processed")
    artifacts = path_from_config(config, "artifacts")
    table = pd.read_csv(processed / "features.csv")
    metadata = json.loads((artifacts / "model_metadata.json").read_text(encoding="utf-8"))
    model = joblib.load(artifacts / "model.joblib")
    numeric = metadata["numeric_features"]
    categorical = metadata["categorical_features"]
    features = metadata["features"]
    train = table[table.date <= metadata['trained_through']]
    test = table[table.date > metadata['trained_through']]
    if test.empty: raise ValueError('No unseen actuals for global explanation')
    dates = sorted(test.date.unique())
    validation = test[test.date.isin(dates[:max(1,len(dates)//2)])]
    later = test[test.date.isin(dates[max(1,len(dates)//2):])]


    # Method 1: permutation importance on the holdout period.
    perm = permutation_importance(
        model,
        test[features],
        test["trips"],
        scoring="neg_mean_absolute_error",
        n_repeats=6,
        random_state=int(config["seed"]),
    )
    permutation_df = pd.DataFrame(
        {"feature": features, "importance": perm.importances_mean, "std": perm.importances_std, "method": "permutation"}
    ).sort_values("importance", ascending=False)

    # Method 2: model-agnostic drop-column/neutralisation importance.
    base_mae = _mae(model, test[features], test["trips"])
    drop_rows = []
    for feature in features:
        modified = test[features].copy()
        if feature in numeric:
            replacement = float(train[feature].median())
        else:
            replacement = train[feature].mode().iloc[0]
        modified[feature] = replacement
        drop_rows.append({"feature": feature, "importance": _mae(model, modified, test["trips"]) - base_mae, "method": "neutralisation"})
    neutral_df = pd.DataFrame(drop_rows).sort_values("importance", ascending=False)
    pd.concat([permutation_df, neutral_df], ignore_index=True).to_csv(artifacts / "importance.csv", index=False)

    # Local explanation: contribution relative to a typical row.
    row = test.sort_values(["date", "district"]).iloc[[0]][features].copy()
    base_prediction = float(model.predict(row)[0])
    local_rows = []
    for feature in features:
        changed = row.copy()
        changed[feature] = train[feature].median() if feature in numeric else train[feature].mode().iloc[0]
        changed_prediction = float(model.predict(changed)[0])
        local_rows.append(
            {
                "feature": feature,
                "value": row.iloc[0][feature],
                "reference_value": changed.iloc[0][feature],
                "contribution": base_prediction - changed_prediction,
                "prediction": base_prediction,
            }
        )
    pd.DataFrame(local_rows).sort_values("contribution", key=np.abs, ascending=False).to_csv(artifacts / "local_explanation.csv", index=False)

    # Partial dependence for the most influential numeric feature.
    top_numeric = next((f for f in permutation_df["feature"] if f in numeric), numeric[0])
    representative = train[features].tail(200).copy()
    quantiles = np.linspace(0.05, 0.95, 10)
    dependence_rows = []
    for quantile in quantiles:
        value = float(train[top_numeric].quantile(quantile))
        changed = representative.copy()
        changed[top_numeric] = value
        dependence_rows.append({"feature": top_numeric, "value": value, "prediction": float(model.predict(changed).mean())})
    pd.DataFrame(dependence_rows).to_csv(artifacts / "dependence.csv", index=False)

    # Period comparison required by the optional interpretability component.
    period_rows = []
    for period_name, frame in [("early_unseen", validation), ("late_unseen", later if len(later) else test)]:
        result = permutation_importance(
            model,
            frame[features],
            frame["trips"],
            scoring="neg_mean_absolute_error",
            n_repeats=4,
            random_state=int(config["seed"]),
        )
        for feature, value in zip(features, result.importances_mean):
            period_rows.append({"period": period_name, "feature": feature, "importance": float(value)})
    pd.DataFrame(period_rows).to_csv(artifacts / "period_importance.csv", index=False)
    selected = test.sort_values(['date','district']).iloc[0]
    local = explain_prediction(selected['date'], selected['district'], config)
    pd.DataFrame(local['contributions']).to_csv(artifacts / 'local_explanation.csv', index=False)
    from .common import write_json
    write_json(artifacts / 'local_explanation.json', local)
    write_json(artifacts / 'explanation_metadata.json', {'model_version': metadata['model_version'], 'evaluation_start': test.date.min(), 'evaluation_end': test.date.max(), 'dependence': 'Mean over last 200 training reference rows', 'importance_periods': ['early_unseen','late_unseen']})
    return {"base_prediction": base_prediction, "top_feature": top_numeric, "base_mae": base_mae}




def explain_prediction(date: str, district: str, config=None):
    """Additive contributions averaged over 32 deterministic feature orders.

    Each path starts at an explicitly recorded reference row and ends at the
    selected observation, so baseline + contributions equals model prediction.
    This is a permutation approximation, not a causal effect estimate.
    """
    from .lifecycle import active
    from .features import load_panel, transform_panel
    config = config or load_config()
    _, item, metadata, model = active(config)
    panel = load_panel(config)
    next_day = panel.date.max() + pd.Timedelta(days=1)
    if pd.Timestamp(date) > next_day:
        raise ValueError("Можно выбрать историческую дату или следующий день после данных")
    if pd.Timestamp(date) == next_day:
        future = pd.DataFrame({'date': next_day, 'district': sorted(panel.district.unique()), 'trips': np.nan})
        panel = pd.concat([panel, future], ignore_index=True)
    table = transform_panel(panel)
    row = table[(table.date == date) & (table.district == district)]
    if len(row) != 1:
        raise ValueError("Для выбранных даты и района недостаточно истории")
    features = metadata['features']
    history = table[table.date < min(date, metadata['trained_through'])]

    actual_district = district
    reference = row[features].copy()
    for feature in features:
        values = history[feature].dropna()
        reference[feature] = (values.median() if len(values) else 0.0) if feature in metadata['numeric_features'] else (values.mode().iloc[0] if len(values) else actual_district)
    base = float(model.predict(reference)[0])
    actual = row[features].copy()
    rng = np.random.default_rng(metadata['seed'])
    paths = []
    orders = [rng.permutation(len(features)) for _ in range(32)]
    for order in orders:
        state = reference.copy()
        paths.append(state.copy())
        for index in order:
            state[features[index]] = actual.iloc[0][features[index]]
            paths.append(state.copy())
    predictions = model.predict(pd.concat(paths, ignore_index=True)).reshape(32, len(features) + 1)
    contribution = np.zeros(len(features))
    for order, changes in zip(orders, np.diff(predictions, axis=1)):
        contribution[order] += changes / len(orders)
    forecast = float(model.predict(actual)[0])
    rows = [{'feature': f, 'value': str(actual.iloc[0][f]), 'reference': str(reference.iloc[0][f]), 'contribution': float(v)} for f, v in zip(features, contribution)]
    return {'date': date, 'district': district, 'model_version': item['version'], 'prediction': forecast, 'reference_prediction': base, 'sum_check': float(base + contribution.sum() - forecast), 'contributions': rows, 'method': '32 fixed-seed permutation paths from a past-only reference'}
