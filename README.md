# Прогноз спроса на велопрокат

Стек: Python, pandas, scikit-learn, Streamlit и Plotly. Файловое хранение CSV/JSON, модели Joblib.

Архитектура: источники → загрузка → признаки → модели → дашборд; [схема](docs/architecture.md).

Требуется Python 3.11. Команды выполняются из папки проекта.

```bash
git clone https://github.com/nikikiki19-edu/pp.git
cd pp
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements-lock.txt
PYTHONPATH=src python3 -m micromobility.pipeline all --force
streamlit run app.py
```

Откройте адрес, который напечатает Streamlit, обычно http://localhost:8501.

В Windows PowerShell вместо активации и запуска расчёта используйте:

```powershell
.\.venv\Scripts\Activate.ps1
$env:PYTHONPATH = "src"
python -m micromobility.pipeline all --force
```

