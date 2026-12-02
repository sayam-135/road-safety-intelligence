"""Tests for report.py: the PDF reports are made without errors."""
import core
import report

MODEL = dict(name="Random forest", trained_on="2021–2023", n_models=3, macro_f1=0.44, recall_serious=0.41, recall_fatal=0.14)


def test_scenario_report_is_a_pdf():
    result = dict(proba=[0.7, 0.27, 0.03], fatal_x_avg=2.0, ksi=0.30, ksi_x_avg=1.3, rule_class="Serious")
    s = dict(speed_limit=60, urban_or_rural_area=2, light_conditions=6, weather_conditions=2)
    context = report.scenario_context(s, core.load_json("dashboard.json"))
    pdf = report.scenario_report([("Speed limit", "60 mph → rural")], result, [("Speed limit: 60 mph", 4.0)],
                                 [("Daylight", -1.0)], [("Another car", 0.3, 0.03)], "Another car", context, MODEL, "Demo")
    assert pdf.startswith(b"%PDF") and len(pdf) > 2000


def test_journey_report_is_a_pdf():
    trip = dict(start="London", end="Manchester", leaving="Saturday 26 December 2026, 09:00", day_type="Bank holiday",
                vehicle="Car", weather="Fine", surface="Dry", distance="320 km", duration="3 h 50 min", summary="Quieter.")
    care = dict(place="M6 motorway near Stoke", time="11:00", fatal_pct=0.03, fatal_x=2.0, avg_pct=0.015, up=["70 mph"], down=[])
    pdf = report.journey_report(trip, [("09:00", "M1 motorway near Luton", "Fewer crashes", "Average")], care, MODEL,
                                dict(trained_on="2021-2023", improvement=0.03))
    assert pdf.startswith(b"%PDF")
