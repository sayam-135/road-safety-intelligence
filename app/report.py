# ===== report.py: THE DOWNLOADABLE PDF REPORTS (ReportLab) =====
# The pages work out the numbers and words; this file only lays them out on A4 pages.
"""PDF reports (Module 8). The pages work out all the numbers and words; this file only lays them out.
Uses ReportLab, a standard Python PDF library."""
from datetime import datetime
from io import BytesIO

from reportlab.graphics.shapes import Drawing, Rect, String
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.platypus import KeepTogether, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

# Colours, page width and text styles used in the PDFs
BLUE = colors.HexColor("#1d4f9c")
GREY = colors.HexColor("#5a6475")
LIGHT = colors.HexColor("#f2f5f9")
SEV_COLOURS = [colors.HexColor("#d99a00"), colors.HexColor("#d9621a"), colors.HexColor("#c8102e")]
RED, GREEN = colors.HexColor("#c8102e"), colors.HexColor("#21894d")
WIDTH = 170 * mm

_base = getSampleStyleSheet()
STYLES = {
    "title": ParagraphStyle("title", parent=_base["Title"], fontSize=20, leading=24, textColor=BLUE, alignment=0, spaceAfter=2),
    "sub": ParagraphStyle("sub", parent=_base["Normal"], fontSize=9, textColor=GREY, spaceAfter=10),
    "h2": ParagraphStyle("h2", parent=_base["Heading2"], fontSize=13, leading=16, textColor=BLUE, spaceBefore=10, spaceAfter=4),
    "body": ParagraphStyle("body", parent=_base["Normal"], fontSize=10, leading=14),
    "small": ParagraphStyle("small", parent=_base["Normal"], fontSize=8.5, leading=11.5, textColor=GREY),
    "big": ParagraphStyle("big", parent=_base["Normal"], fontSize=12, leading=16),
}


# ----- small building blocks: clean text, paragraphs, tables, bar charts -----
def clean(text):
    """The built-in PDF fonts can't draw a few symbols, so swap them for plain text."""
    return (str(text).replace("→", "to").replace("≥", ">=").replace("≤", "<=").replace("‘", "'").replace("’", "'")
            .replace("“", '"').replace("”", '"').replace("…", "...").replace("🔔", ""))


def p(text, style="body"):
    return Paragraph(clean(text), STYLES[style])


def table(rows, widths, header=True):
    data = [[p(c, "body") if isinstance(c, str) else c for c in r] for r in rows]
    t = Table(data, colWidths=widths, hAlign="LEFT")
    style = [("VALIGN", (0, 0), (-1, -1), "TOP"), ("LINEBELOW", (0, 0), (-1, -1), 0.4, colors.HexColor("#d7dee8")),
             ("TOPPADDING", (0, 0), (-1, -1), 3), ("BOTTOMPADDING", (0, 0), (-1, -1), 3)]
    if header:
        style += [("BACKGROUND", (0, 0), (-1, 0), LIGHT), ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold")]
    t.setStyle(TableStyle(style))
    return t


def bars(rows, max_value, value_text, colour, label_width=55 * mm):
    """Simple horizontal bar chart: rows of (label, value)."""
    row_h, bar_w = 7 * mm, WIDTH - label_width - 32 * mm
    d = Drawing(WIDTH, row_h * len(rows))
    for i, (label, value) in enumerate(rows):
        y = row_h * (len(rows) - i - 1) + 1.5 * mm
        d.add(String(0, y + 1, clean(label)[:40], fontName="Helvetica", fontSize=9, fillColor=colors.black))
        d.add(Rect(label_width, y, bar_w, 4 * mm, fillColor=LIGHT, strokeColor=None))
        d.add(Rect(label_width, y, max(0.5, bar_w * value / max_value), 4 * mm, fillColor=colour(i, value), strokeColor=None))
        d.add(String(label_width + bar_w + 2 * mm, y + 1, clean(value_text(value)), fontName="Helvetica", fontSize=9))
    return d


def signed_bars(rows, label_width=70 * mm):
    """Bars that go right (red, raised the risk) or left (green, lowered it): rows of (label, points)."""
    row_h = 7 * mm
    half = (WIDTH - label_width - 20 * mm) / 2
    centre = label_width + half
    biggest = max(abs(v) for _, v in rows) or 1
    d = Drawing(WIDTH, row_h * len(rows))
    for i, (label, v) in enumerate(rows):
        y = row_h * (len(rows) - i - 1) + 1.5 * mm
        w = half * abs(v) / biggest
        d.add(String(0, y + 1, clean(label)[:48], fontName="Helvetica", fontSize=9))
        d.add(Rect(centre if v > 0 else centre - w, y, w, 4 * mm, fillColor=RED if v > 0 else GREEN, strokeColor=None))
        d.add(String(centre + (w + 2 * mm if v > 0 else -w - 14 * mm), y + 1, f"{v:+.1f}", fontName="Helvetica", fontSize=9))
    d.add(Rect(centre, 0, 0.3, row_h * len(rows), fillColor=GREY, strokeColor=None))
    return d


# ---------- facts shared by both reports, taken from the saved metrics files ----------
# ----- facts about the models and the data, shown in the reports -----
def model_facts(bundle, metrics):
    test = metrics["test_2025"][bundle["model_name"]]
    return dict(name=bundle["model_name"], trained_on=bundle["trained_on"].split(",")[0],
                n_models=sum("baseline" not in k for k in metrics["test_2025"]), macro_f1=test["macro_f1"],
                recall_serious=test["recall_serious"], recall_fatal=test["recall_fatal"])


def forecast_facts(metrics):
    return dict(trained_on="2021-2023", improvement=metrics["improvement_poisson_deviance_2025"])


def fatal_share(counts):
    """counts = [slight, serious, fatal]"""
    return counts[2] / sum(counts)


def scenario_context(s, dash):
    """How often collisions like this one were fatal in the real data (dashboard.json), as table rows."""
    rows = [("Collisions recorded", f"{dash['total']:,}"),
            ("Fatal, all collisions", f"{fatal_share(dash['severity']):.1%}")]
    speed = dash["speed_limit"].get(str(s["speed_limit"]))
    if speed:
        rows.append((f"Fatal, roads with a {s['speed_limit']} mph limit", f"{fatal_share(speed):.1%}"))
    area = "Urban" if s["urban_or_rural_area"] == 1 else "Rural"
    rows.append((f"Fatal, {area.lower()} roads", f"{fatal_share(dash['area'][area]):.1%}"))
    light = {1: "Daylight", 4: "Dark, lit", 5: "Dark, unlit or none", 6: "Dark, unlit or none"}.get(s["light_conditions"])
    if light:
        words = {"Daylight": "in daylight", "Dark, lit": "in the dark, street lights on",
                 "Dark, unlit or none": "in the dark, no street lights"}[light]
        rows.append((f"Fatal, {words}", f"{fatal_share(dash['lighting'][light]):.1%}"))
    weather = {1: "Fine", 2: "Rain", 5: "Rain", 3: "Snow", 7: "Fog or mist"}.get(s["weather_conditions"])
    if weather:
        rows.append((f"Fatal, in {weather.lower().replace('fine', 'fine weather')}", f"{fatal_share(dash['weather'][weather]):.1%}"))
    return rows


# ----- page layout: document, header, model section, limitations -----
def _document(story, title):
    buf = BytesIO()
    doc = SimpleDocTemplate(buf, pagesize=A4, leftMargin=20 * mm, rightMargin=20 * mm, topMargin=18 * mm,
                            bottomMargin=18 * mm, title=title, author="UK Road Safety Intelligence")

    def footer(canvas, doc_):
        canvas.saveState()
        canvas.setFont("Helvetica", 8)
        canvas.setFillColor(GREY)
        canvas.drawString(20 * mm, 10 * mm, "UK Road Safety Intelligence - research prototype. Patterns in past collisions, "
                                            "not a prediction that any person will crash.")
        canvas.drawRightString(190 * mm, 10 * mm, f"Page {doc_.page}")
        canvas.restoreState()

    doc.build(story, onFirstPage=footer, onLaterPages=footer)
    return buf.getvalue()


def _header(title, user_name):
    made = datetime.now().strftime("%d %B %Y, %H:%M")
    return [p(title, "title"), p(f"Generated {made}" + (f" for {user_name}" if user_name else ""), "sub")]


def _model_section(model):
    return [p("About the model", "h2"),
            p(f"{model['name']}, trained on police-reported collisions from {model['trained_on']} (DfT STATS19), "
              f"chosen from {model['n_models']} models compared on 2024 data and tested once on 2025. On 2025: macro-F1 "
              f"{model['macro_f1']:.3f}, {model['recall_serious']:.0%} of serious and {model['recall_fatal']:.0%} of fatal "
              f"collisions identified. The factors are SHAP values: they show what the model relies on, not what causes crashes.")]


def _limits(extra=""):
    return [p("Limitations", "h2"),
            p("Based on police-reported collisions in Great Britain only. Severity depends on things the data doesn't record, such as speed "
              "at impact and seatbelt use, so predictions describe typical patterns for similar situations, not this "
              "exact event. " + extra, "small")]


# Build the Scenario Lab report
def scenario_report(inputs, result, up, down, crash_rows, chosen_other, context, model, user_name=None):
    """inputs: [(question, answer)]; result: the dict from core.predict;
    up / down: [(plain-language factor, points)]; crash_rows: [(option, ksi, fatal)];
    context: [(label, value text)]; model: dict of model facts."""
    pr = result["proba"]
    story = _header("Scenario report", user_name)
    story += [p("The scenario", "h2"), table([["Question", "Answer"]] + [[q, a] for q, a in inputs], [65 * mm, 105 * mm])]

    story += [p("Prediction: if a crash happened in this scenario", "h2"),
              p(f"Chance it would be <b>fatal: {pr[2]:.2%}</b> ({result['fatal_x_avg']:.1f} times the national average). "
                f"Chance someone would be <b>killed or seriously injured: {result['ksi']:.1%}</b> "
                f"({result['ksi_x_avg']:.1f} times the average). The model's decision rule classes it as "
                f"<b>{result['rule_class']}</b>.", "big"), Spacer(1, 3 * mm),
              bars([("Slight", pr[0] * 100), ("Serious", pr[1] * 100), ("Fatal", pr[2] * 100)], 100,
                   lambda v: f"{v:.1f}%", lambda i, v: SEV_COLOURS[i])]

    factors = list(up) + list(down)
    words = ("Raised the fatal risk most: " + ", ".join(t for t, _ in up) + ". ") if up else ""
    words += ("Lowered it: " + ", ".join(t for t, _ in down) + ".") if down else ""
    story += [KeepTogether([p("Main contributing factors", "h2"), p(words),
                            Spacer(1, 2 * mm), signed_bars(factors),
                            p("Points = how much each factor pushed the model's fatal score up (red) or down (green).", "small")])]

    rows = sorted(crash_rows, key=lambda r: -r[1])
    story += [KeepTogether([p("What if the crash involved something else?", "h2"),
                            table([["If you crashed with", "Killed or seriously injured", "Fatal"]]
                                  + [[("» " if o == chosen_other else "") + o, f"{k:.0%}", f"{f:.1%}"] for o, k, f in rows],
                                  [80 * mm, 50 * mm, 40 * mm]),
                            p("» marks the option chosen. Everything else about the scenario is unchanged.", "small")])]

    story += [p("Analytical context (Great Britain, 2021-2025)", "h2"),
              table([["Measure", "Value"]] + [[a, b] for a, b in context], [110 * mm, 60 * mm])]
    story += _model_section(model) + _limits()
    return _document(story, "Scenario report")


# Build the Journey Risk report
def journey_report(trip, stretches, care, model, forecast, user_name=None):
    """trip: dict of journey facts; stretches: [(times, place, crashes text, seriousness text)];
    care: dict(place, time, fatal_pct, fatal_x, avg_pct, up, down); forecast: dict of forecast-model facts."""
    story = _header(f"Journey report: {trip['start']} to {trip['end']}", user_name)
    story += [table([["Journey", ""], ["From / to", f"{trip['start']} to {trip['end']}"],
                     ["Leaving", trip["leaving"]], ["Day type", trip["day_type"]],
                     ["Vehicle, weather, road surface", f"{trip['vehicle']}, {trip['weather'].lower()}, {trip['surface'].lower()}"],
                     ["Distance and driving time", f"{trip['distance']}, {trip['duration']}"]], [65 * mm, 105 * mm])]
    story += [p("Summary", "h2"), p(trip["summary"], "big")]
    story += [p("Your route", "h2"),
              table([["When", "Where", "Crashes expected", "If a crash happens"]] + [list(r) for r in stretches],
                    [25 * mm, 60 * mm, 42 * mm, 43 * mm])]
    why = ("Mainly because of " + ", ".join(care["up"]) + ". ") if care["up"] else ""
    why += ("Lowering the risk: " + ", ".join(care["down"]) + ".") if care["down"] else ""
    story += [KeepTogether([p("Where to take most care", "h2"),
                            p(f"<b>{care['place']}, around {care['time']}.</b> If a crash happens here, the chance it is fatal "
                              f"is {care['fatal_pct']:.1%}, {care['fatal_x']:.1f} times the average of {care['avg_pct']:.1%}."),
                            p(why)])]
    story += [p("How the forecast works", "h2"),
              p(f"Britain is split into squares of about 20 km. A gradient-boosting model trained on {forecast['trained_on']} "
                f"predicts collisions in each square for every 4-hour slot, using the time, day, month and bank holidays, and "
                f"compares your trip with a normal weekday at the same times. On 2025 it was "
                f"{forecast['improvement']:.1%} better than simply using the historical average.")]
    story += _model_section(model) + _limits(
        "Speed limits are assumed from the road type (motorway 70 mph, A and B roads 60 mph, local roads 30 mph), and the "
        "crash is assumed to be with a car, away from a junction. No live traffic, roadworks or weather are used.")
    return _document(story, "Journey report")


# Build the Area Report (one town or city compared with Great Britain)
def area_report(facts, findings, years, conditions, spots, user_name=None):
    """facts: dict(town, radius, years, total, per_year, ksi, ksi_gb, fatal); findings: sentences (may contain **bold**);
    years: [(year, slight, serious, fatal)]; conditions: [(name, ksi here, ksi GB)]; spots: [(where, collisions, ksi, share)]."""
    bold = lambda t: t.replace("**", "<b>", 1).replace("**", "</b>", 1) if t.count("**") >= 2 else t
    story = _header(f"Area report: {facts['town']} ({facts['radius']} km)", user_name)
    story += [table([["Area", ""], ["Town or city", facts["town"]], ["Distance from the centre", f"{facts['radius']} km"],
                     ["Years", facts["years"]], ["Collisions", f"{facts['total']:,} (about {facts['per_year']:,.0f} a year)"],
                     ["Fatal collisions", f"{facts['fatal']:,}"],
                     ["Killed or seriously injured", f"{facts['ksi']:.1%} (Great Britain: {facts['ksi_gb']:.1%})"]],
                    [65 * mm, 105 * mm])]
    story += [p("Key findings", "h2")] + [p("- " + bold(bold(f))) for f in findings]
    story += [p("Collisions per year", "h2"),
              table([["Year", "Slight", "Serious", "Fatal", "Total"]]
                    + [[y, f"{a:,}", f"{b:,}", f"{c:,}", f"{a + b + c:,}"] for y, a, b, c in years],
                    [30 * mm, 35 * mm, 35 * mm, 35 * mm, 35 * mm])]
    if conditions:
        story += [KeepTogether([p("Share killed or seriously injured, by condition", "h2"),
                                bars([(f"{name} (GB {gb:.0%})", here * 100) for name, here, gb in conditions],
                                     max(100 * max(c[1] for c in conditions), 1), lambda v: f"{v:.1f}%",
                                     lambda i, v: RED if v >= 100 * conditions[i][2] else GREEN),
                                p("Red: more serious than the Great Britain figure for the same condition. Green: less serious.",
                                  "small")])]
    story += [p("Busiest spots", "h2"),
              table([["Where", "Collisions", "Killed or seriously injured", "Share"]]
                    + [[w, f"{n:,}", f"{k:,}", f"{s:.0%}"] for w, n, k, s in spots], [70 * mm, 30 * mm, 45 * mm, 25 * mm])]
    story += _limits("Collisions are counted in squares about 3 km across whose centre lies within the chosen distance of the "
                     "town centre. Busy areas have more collisions mainly because more people travel there.")
    return _document(story, "Area report")
