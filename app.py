from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import sys
sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

PROJECT_ROOT = Path(__file__).resolve().parent
ARTIFACTS = PROJECT_ROOT / "artifacts"


def run_dashboard() -> None:
    import plotly.express as px
    import streamlit as st

    st.set_page_config(page_title="Micromobility Forecast", layout="wide")
    st.title("Спрос на городской велопрокат")
    st.caption("Прогноз поездок по районам для планирования перераспределения велосипедов")
    predictions = pd.read_csv(ARTIFACTS / "predictions.csv")
    predictions["date"] = pd.to_datetime(predictions["date"])
    metrics = json.loads((ARTIFACTS / "metrics.json").read_text(encoding="utf-8"))
    monitoring = json.loads((ARTIFACTS / "monitoring.json").read_text(encoding="utf-8"))

    st.subheader("Прогноз на следующий день")
    future_path = ARTIFACTS / "future_forecast.csv"
    if future_path.exists():
        future = pd.read_csv(future_path)
        st.caption(f"Дата прогноза: {future['date'].iloc[0]}. Последний день данных: {future['observed_through'].iloc[0]}.")
        st.dataframe(future[["district", "forecast"]].rename(columns={"district": "Район", "forecast": "Ожидаемое число поездок"}), hide_index=True)
        st.caption("Используются погода и состояние станций предыдущего дня.")
    st.subheader("Проверка на исторических данных")
    districts = ["Все районы"] + sorted(predictions["district"].unique().tolist())
    district = st.sidebar.selectbox("Район", districts)
    view = predictions if district == "Все районы" else predictions[predictions["district"] == district]
    if view.empty:
        st.warning("Нет данных для выбранного фильтра")
        return

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Прогноз поездок", f"{view['selected_pred'].sum():,.0f}")
    col2.metric("Факт поездок", f"{view['actual'].sum():,.0f}")
    col3.metric("MAE", f"{view['actual'].sub(view['selected_pred']).abs().mean():.1f}")
    col4.metric("Модель", metrics["selected_model"])

    chart_data = view.groupby("date", as_index=False)[["actual", "selected_pred", "baseline_pred"]].sum()
    chart_long = chart_data.melt("date", var_name="series", value_name="trips")
    st.plotly_chart(px.line(chart_long, x="date", y="trips", color="series", title="Факт и прогноз на отложенном периоде"), width="stretch")

    risk = view.assign(error=(view["actual"] - view["selected_pred"]).abs()).groupby("district", as_index=False)["error"].mean().sort_values("error", ascending=False)
    st.plotly_chart(px.bar(risk, x="district", y="error", title="Средняя абсолютная ошибка по районам"), width="stretch")

    st.subheader("Интерпретация модели")
    importance_path = ARTIFACTS / "importance.csv"
    if importance_path.exists():
        importance = pd.read_csv(importance_path)
        top = importance[importance["method"] == "permutation"].head(12)
        st.plotly_chart(px.bar(top.sort_values("importance"), x="importance", y="feature", orientation="h", title="Важность признаков: permutation importance"), width="stretch")

    st.subheader("Объяснение выбранного прогноза")
    from micromobility.explain import explain_prediction
    from micromobility.common import load_config
    from micromobility.lifecycle import active
    features_table = pd.read_csv(PROJECT_ROOT / 'data/processed/features.csv')
    dates = sorted(features_table.date.unique().tolist())
    if future_path.exists(): dates += [str(future['date'].iloc[0])]
    chosen_district = st.selectbox('Район для объяснения', sorted(features_table.district.unique()), key='explain_district')
    chosen_date = st.selectbox('Дата прогноза', dates, index=len(dates)-1, key='explain_date')
    cfg = load_config()
    local = explain_prediction(chosen_date, chosen_district, cfg)
    st.write(f"Прогноз: {local['prediction']:.1f} поездки. Отправное значение: {local['reference_prediction']:.1f}.")
    st.caption(f"Версия: {local['model_version']}. Объясняется действующая модель, а не старая историческая версия.")
    contributions = pd.DataFrame(local['contributions'])
    st.plotly_chart(px.bar(contributions.sort_values('contribution'), x='contribution', y='feature', orientation='h', title='Вклад признаков в число поездок'), width='stretch')
    st.caption('Вклады суммируются с отправным значением до прогноза. Это объяснение модели, а не доказательство причинности.')
    st.dataframe(contributions, hide_index=True)
    dependence = pd.read_csv(ARTIFACTS / 'dependence.csv')
    st.plotly_chart(px.line(dependence, x='value', y='prediction', title='Средний прогноз при изменении ведущего признака'), width='stretch')
    periods = pd.read_csv(ARTIFACTS / 'period_importance.csv')
    st.plotly_chart(px.bar(periods, x='feature', y='importance', color='period', barmode='group', title='Важность признаков в двух периодах'), width='stretch')
    search = ARTIFACTS / 'search_results.csv'
    if search.exists():
        st.subheader('Сравнение экспериментов')
        st.dataframe(pd.read_csv(search), hide_index=True)
        st.caption('Бюджет: 6 конфигураций. Итоговый период не используется для подбора.')
    st.subheader("Контроль качества")
    st.write('Рекомендуется переобучение' if monitoring['action']=='retrain_and_compare' else 'Модель продолжает работать')
    st.write(f"PSI: {monitoring['max_psi']:.3f}. MAE: {monitoring['quality']['MAE']:.2f} поездки.")
    registry = json.loads((ARTIFACTS / 'model_registry.json').read_text())
    st.caption(f"Действующая версия: {registry['active_version']}")
    st.dataframe(pd.DataFrame(registry['versions'])[['version','status']], hide_index=True)
    if (ARTIFACTS / 'monitoring_log.jsonl').exists():
        with st.expander('История проверок'):
            log = pd.read_json(ARTIFACTS / 'monitoring_log.jsonl', lines=True)
            st.dataframe(log[['checked_at','model_version','action','quality_alert','max_psi']], hide_index=True)
    st.caption(f"Последний эксперимент: {metrics['experiment_id']}")
    st.code(f"PYTHONPATH=src python3 -m micromobility.pipeline replay --experiment-id {metrics['experiment_id']}", language="bash")


if __name__ == "__main__":
    import streamlit as st
    st.fragment(run_every="60s")(run_dashboard)()
