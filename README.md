# UK Road Safety Intelligence

Final year project (COMP1682, University of Greenwich): **An Explainable Machine Learning Framework for UK Road Accident Severity Analysis and Risk Assessment**.

A website that analyses police-reported road collisions in Great Britain (DfT STATS19, 2021–2025), predicts how severe a collision would likely be in a given situation, explains each prediction, and forecasts collision risk along a real journey.

## Pages

| Page | What it does |
|---|---|
| Dashboard | Headline figures, trends, bank holiday effect, who gets hurt |
| Journey Risk | Enter a trip: expected collisions vs a normal weekday, crash severity for each stretch, the best time to leave, and reported hazards near the route |
| Accident Map | Where collisions happen, with filters and the worst areas |
| Scenario Lab | What-if severity prediction for a road, conditions and vehicle, explained with SHAP |
| Accident Explorer | When collisions happen and when they are most serious (hour, weekday, condition) |
| Area Report | Safety profile of a town or city compared with Great Britain, with a PDF report |
| Road Hazards | Users report road hazards; administrators approve, reject or mark them fixed; approved hazards on a map and on Journey Risk routes |
| Model Performance | How the models were tested and compared |
| Reports & Method | PDF reports and a plain-language explanation of the method |
| Account, My saved items, Admin panel | Login, saved journeys and scenarios, alerts, hazard reports, user management and hazard review |

## How it was built

| Notebook | Purpose |
|---|---|
| `01_load_clean` | Load and clean the collision, vehicle and casualty files; leakage audit |
| `02_severity_model` | Train and compare models (time-based split: train 2021–23, validate 2024, test 2025) |
| `03_shap_explanations` | SHAP explanations and probability correction |
| `04_website_data` | Summary files for the Dashboard and Explorer |
| `05_forecast_model` | Collision forecast per area and 4-hour slot (Poisson gradient boosting) |
| `06_map_data` | Data for the Accident Map |
| `07_casualty_data` | Casualty breakdowns (road user type, age) |

The notebooks run in Google Colab. The website only uses the small files they produce in `models/` and `app_data/`.

## Run it on your computer

Needs Python 3.13.

```
python -m venv .venv
.venv\Scripts\activate          (Windows)   or   source .venv/bin/activate   (Mac/Linux)
pip install -r requirements.txt
streamlit run app/app.py
```

Demo accounts: `demo` / `Demo@2026` (user) and `admin` / `Admin@2026` (admin).

## Tests

```
python -m pytest -v
```

## Limitations

Patterns in past police-reported collisions, not a prediction that anyone will crash. Great Britain only. Journey Risk assumes speed limits from the road type and uses no live traffic or weather.

## Data

Department for Transport, Road Safety Data (STATS19). Contains public sector information licensed under the Open Government Licence v3.0.
