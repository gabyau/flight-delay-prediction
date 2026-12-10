"""Build the webpage (docs/index.html) from the saved results.

Usage (from the repository root, after src/evaluate.py and src/data_summary.py):
    python src/build_site.py

Every number on the page is read from results/*.json, so rerunning the
pipeline and this script regenerates the page.
"""

import json
import math
import sys

import pandas as pd
import plotly.graph_objects as go
from plotly.offline import get_plotlyjs_version

from features import ROOT

RESULTS_DIR = ROOT / "results"
SITE_DIR = ROOT / "docs"
REPO_URL = "https://github.com/gabyau/flight-delay-prediction"
DATA_URL = "https://www.transtats.bts.gov/DatabaseInfo.asp?DB_URL=&QO_VQ=EFD"
CHART_CONFIG = {"displayModeBar": False, "responsive": True}

# Chart style, matching the HW3 site.
INK, INK_2, MUTED = "#0b0b0b", "#52514e", "#898781"
GRID, AXIS, SURFACE = "#e1e0d9", "#c3c2b7", "#fcfcfb"
# Categorical slots 1-3 of the validated reference palette (colorblind-checked).
# The model used in the flight tool (logistic regression) gets slot 1.
COLORS = {"logreg": "#257de0", "lightgbm": "#f47230", "baseline": "#00b894"}
NAMES = {"lightgbm": "LightGBM", "logreg": "Logistic regression",
         "baseline": "Historical averages (no AI)"}
MODELS = ["logreg", "lightgbm", "baseline"]
# Flights pre-filled in the tool, so a visitor sees it working before typing.
TOOL_EXAMPLES = [{"origin": "BOS", "dest": "ORD", "airline": "UA", "time": "06:00"},
                 {"origin": "BOS", "dest": "ORD", "airline": "UA", "time": "18:00"},
                 {"origin": "BOS", "dest": "ORD", "airline": "AA", "time": "20:00"}]
# Risk band colors, the same as the flight tool's cards.
BAND_COLORS = {"low": "#00b894", "medium": "#e8a317", "high": "#d63b2f"}
MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep"]


def load(name):
    """Read one results file.

    Args:
        name (str): File name inside results/, without ".json".

    Returns:
        dict: Parsed contents.
    """
    path = RESULTS_DIR / f"{name}.json"
    if not path.exists():
        raise FileNotFoundError(f"{path} is missing; run the pipeline in the README first.")
    return json.loads(path.read_text())


def pct(v, digits=0):
    """Format a fraction as a percentage.

    Args:
        v (float): Fraction, e.g. 0.253.
        digits (int): Decimal places to show.

    Returns:
        str: E.g. "25%".
    """
    return f"{100 * v:.{digits}f}%"


def millions(n):
    """Format a count in millions.

    Args:
        n (int): Count.

    Returns:
        str: E.g. "5.3 million".
    """
    return f"{n / 1e6:.1f} million"


def style(fig, title, x_title, y_title, height=440):
    """Apply the shared chart style to a Plotly figure.

    Args:
        fig (plotly.graph_objects.Figure): Chart to style, changed in place.
        title (str): Chart title.
        x_title (str): X-axis title.
        y_title (str): Y-axis title.
        height (int): Chart height in pixels.

    Returns:
        plotly.graph_objects.Figure: The same figure.
    """
    fig.update_layout(
        title={"text": title, "x": 0, "xanchor": "left", "pad": {"t": 12},
               "font": {"size": 16, "color": INK}},
        font={"family": "system-ui, -apple-system, Segoe UI, sans-serif",
              "size": 13, "color": INK_2},
        paper_bgcolor=SURFACE, plot_bgcolor=SURFACE, height=height,
        margin={"l": 70, "r": 150, "t": 100, "b": 60},
        legend={"orientation": "h", "x": 0, "y": 1.12, "xanchor": "left",
                "font": {"color": INK_2}},
        hoverlabel={"bgcolor": "#ffffff", "font": {"color": INK}},
    )
    axis = {"gridcolor": GRID, "linecolor": AXIS, "zeroline": False,
            "tickfont": {"color": MUTED}, "title_font": {"color": INK_2}}
    fig.update_xaxes(title_text=x_title, **axis)
    fig.update_yaxes(title_text=y_title, **axis)
    return fig


def chart(fig):
    """Render a chart as an HTML fragment that fills its container.

    Args:
        fig (plotly.graph_objects.Figure): Chart to render.

    Returns:
        str: HTML <div>; plotly.js is loaded once by the page.
    """
    fig.update_layout(width=None, autosize=True)
    return fig.to_html(full_html=False, include_plotlyjs=False,
                       config=CHART_CONFIG, default_width="100%")


def bands_figure(ev):
    """Bar chart: how 2026 flights with each risk label actually turned out.

    Uses logistic regression, the model whose labels the flight tool shows.

    Args:
        ev (dict): Contents of results/evaluation.json.

    Returns:
        plotly.graph_objects.Figure: The chart.
    """
    rows = ev["risk_bands"]["logreg"]["bands"]
    bands = ["low", "medium", "high"]
    fig = go.Figure()
    fig.add_bar(
        x=[f"{b.capitalize()} risk<br><span style='font-size:12px'>"
           f"{pct(rows[b]['share_of_flights'])} of 2026 flights</span>" for b in bands],
        y=[rows[b]["not_on_time"] for b in bands],
        marker_color=[BAND_COLORS[b] for b in bands],
        text=[pct(rows[b]["not_on_time"]) for b in bands],
        textposition="outside", textfont={"color": INK, "size": 15},
        hovertemplate="%{x}<br>Actually not on time: %{y:.1%}<extra></extra>",
        showlegend=False)
    overall = ev["overall"]["not_on_time"]["test"]
    fig.add_hline(y=overall, line={"color": INK, "width": 1.5, "dash": "dot"},
                  annotation_text=f"All 2026 flights: {pct(overall)}",
                  annotation_position="top left", annotation_font_color=INK)
    fig.update_layout(bargap=0.45, margin={"r": 40})
    fig.update_yaxes(tickformat=".0%", range=[0, 0.55])
    return style(fig, "How flights with each risk label actually turned out in 2026",
                 "Risk label given by the model before the flight",
                 "Actually late 15+ min, cancelled or diverted", height=420)


def decile_figure(ev, outcome, title, y_title, y_max):
    """Line chart: actual outcome rate in each tenth of predicted risk, per method.

    Args:
        ev (dict): Contents of results/evaluation.json.
        outcome (str): "not_on_time" or "disrupted".
        title (str): Chart title.
        y_title (str): Y-axis title.
        y_max (float): Top of the y-axis.

    Returns:
        plotly.graph_objects.Figure: The chart.
    """
    fig = go.Figure()
    # Stagger end labels that would overlap (values closer than 4% of the axis).
    ends = sorted(MODELS, key=lambda m: ev["deciles"][f"{m}_{outcome}"][-1]["actual"])
    shift, prev = {}, None
    for m in ends:
        y_end = ev["deciles"][f"{m}_{outcome}"][-1]["actual"]
        close = prev is not None and y_end - prev[1] < 0.04 * y_max
        shift[m] = shift[prev[0]] + 16 if close else 0
        prev = (m, y_end)
    for m in MODELS:
        rows = ev["deciles"][f"{m}_{outcome}"]
        x = [r["decile"] for r in rows]
        y = [r["actual"] for r in rows]
        fig.add_scatter(
            name=NAMES[m], x=x, y=y, mode="lines+markers",
            line={"color": COLORS[m], "width": 2},
            marker={"size": 8, "color": COLORS[m], "line": {"color": SURFACE, "width": 2}},
            customdata=[r["predicted"] for r in rows],
            hovertemplate=(f"<b>{NAMES[m]}</b><br>Risk decile %{{x}}<br>Actual: "
                           "%{y:.1%}<br>Predicted: %{customdata:.1%}<extra></extra>"))
        fig.add_annotation(x=10, y=y[-1], text=f"{NAMES[m].split(' (')[0]}: {pct(y[-1])}",
                           xanchor="left", xshift=10, yshift=shift[m], showarrow=False,
                           font={"color": INK, "size": 12})
    overall = ev["overall"][outcome]["test"]
    fig.add_hline(y=overall, line={"color": INK, "width": 1.5, "dash": "dot"},
                  annotation_text=f"All flights: {pct(overall, 1)}",
                  annotation_position="top left", annotation_font_color=INK)
    fig.update_xaxes(tickvals=list(range(1, 11)),
                     ticktext=["1<br>safest"] + [str(i) for i in range(2, 10)]
                     + ["10<br>riskiest"])
    fig.update_yaxes(tickformat=".0%", range=[0, y_max])
    fig.update_layout(hovermode="x unified")
    return style(fig, title, "Each method's 2026 flights, sorted from safest to riskiest "
                 "and split into ten equal groups", y_title)


def monthly_figure(ev, outcome, title, y_title, storms=False):
    """Line chart: actual vs average predicted share of an outcome, by month of 2026.

    Args:
        ev (dict): Contents of results/evaluation.json.
        outcome (str): "not_on_time" or "disrupted".
        title (str): Chart title.
        y_title (str): Y-axis title.
        storms (bool): Whether to mark the January and February storms.

    Returns:
        plotly.graph_objects.Figure: The chart.
    """
    rows = ev["monthly"][outcome]
    x = [MONTHS[r["month"] - 1] for r in rows]
    fig = go.Figure()
    fig.add_scatter(name="Actual", x=x, y=[r["actual"] for r in rows],
                    mode="lines+markers", line={"color": INK, "width": 2},
                    marker={"size": 8, "color": INK},
                    hovertemplate="<b>Actual</b> %{x}: %{y:.1%}<extra></extra>")
    for m in ["logreg", "baseline"]:
        fig.add_scatter(name=f"Predicted: {NAMES[m]}", x=x, y=[r[m] for r in rows],
                        mode="lines+markers", line={"color": COLORS[m], "width": 2},
                        marker={"size": 8, "color": COLORS[m]},
                        hovertemplate=(f"<b>{NAMES[m]}</b> %{{x}}: average predicted "
                                       "%{y:.1%}<extra></extra>"))
    if not storms:
        fig.update_yaxes(tickformat=".0%", rangemode="tozero")
        fig.update_layout(hovermode="x unified")
        return style(fig, title, "", y_title, height=400)
    jan = rows[0]
    fig.add_annotation(x="Jan", y=jan["actual"], text="Winter storm, Jan 24 to 27",
                       showarrow=True, arrowhead=0, ax=90, ay=10, xanchor="left",
                       font={"color": INK, "size": 12}, arrowcolor=MUTED)
    feb = rows[1]
    fig.add_annotation(x="Feb", y=feb["actual"], text="Northeast blizzard, Feb 22 to 24",
                       showarrow=True, arrowhead=0, ax=170, ay=-45, xanchor="left",
                       font={"color": INK, "size": 12}, arrowcolor=MUTED)
    fig.update_yaxes(tickformat=".0%", rangemode="tozero")
    fig.update_layout(hovermode="x unified")
    return style(fig, title, "", y_title, height=400)


def date_range(start, end):
    """Format a date window for reading, e.g. "Nov 7 to 15, 2025".

    Args:
        start (str): First day, "YYYY-MM-DD".
        end (str): Last day, "YYYY-MM-DD".

    Returns:
        str: Readable date range.
    """
    a, b = pd.Timestamp(start), pd.Timestamp(end)
    if a == b:
        return f"{a:%b} {a.day}, {a.year}"
    if a.month == b.month:
        return f"{a:%b} {a.day} to {b.day}, {a.year}"
    return f"{a:%b} {a.day} to {b:%b} {b.day}, {a.year}"


def table(headers, rows):
    """Build a simple HTML table.

    Args:
        headers (list[str]): Column headings.
        rows (list[list[str]]): Cell contents, already formatted as HTML.

    Returns:
        str: HTML <table>.
    """
    head = "".join(f"<th>{h}</th>" for h in headers)
    body = "".join("<tr>" + "".join(f"<td>{c}</td>" for c in r) + "</tr>" for r in rows)
    return f'<div class="table-wrap"><table><thead><tr>{head}</tr></thead>' \
           f"<tbody>{body}</tbody></table></div>"


def measures_table(val, test, rows):
    """Table of every measure, grouped by data slice, with the best value in bold.

    Args:
        val (dict): Validation metrics per model, from model_metrics.json.
        test (dict): 2026 test metrics per model, from model_metrics.json.
        rows (list): (label, measure name, metric key, higher_is_better) tuples.

    Returns:
        str: HTML table.
    """
    short = {"logreg": "Logistic", "lightgbm": "LightGBM",
             "baseline": "Averages<br><span class='sub'>no AI</span>"}
    head2 = "".join(
        f"<th class='num{' group-start' if k == 0 else ''}'>"
        f"<span style='white-space:nowrap'><span class='dot' style='background:{COLORS[m]}'>"
        f"</span>{short[m]}</span></th>"
        for _ in range(2) for k, m in enumerate(MODELS))
    body = []
    for label, measure, key, higher in rows:
        cells = []
        for part in (val, test):
            values = [part[m][key] for m in MODELS]
            best = max(values) if higher else min(values)
            for k, v in enumerate(values):
                cls = "num" + (" group-start" if k == 0 else "") + (" best" if v == best else "")
                cells.append(f"<td class='{cls}'>{v:.3f}</td>")
        hint = "higher is better" if higher else "lower is better"
        body.append(f"<tr><td>{label}<br><span class='sub'>{measure}, {hint}</span></td>"
                    + "".join(cells) + "</tr>")
    n = len(MODELS)
    return f"""<div class="table-wrap"><table class="measures">
<thead><tr><th></th><th colspan="{n}" class="group-start">Validation weeks (2024 and 2025)</th>
<th colspan="{n}" class="group-start">Test: January to September 2026</th></tr>
<tr><th>What it measures</th>{head2}</tr></thead>
<tbody>{"".join(body)}</tbody></table>
<p class="table-legend"><span class="swatch"></span>Best value in the row, compared
within each set of flights (validation weeks, or 2026)</p></div>"""


def page(mm, ev, ds, yc, cc, tn, jc):
    """Assemble the full webpage.

    Args:
        mm (dict): results/model_metrics.json.
        ev (dict): results/evaluation.json.
        ds (dict): results/data_summary.json.
        yc (dict): results/year_check.json.
        cc (dict): results/congestion_check.json.
        tn (dict): results/tuning.json.
        jc (dict): results/js_check.json (browser vs. Python predictions).

    Returns:
        str: Complete HTML document.
    """
    full_month = ["January", "February", "March", "April", "May", "June", "July",
                  "August", "September"]
    missed = [r for r in ev["monthly"]["not_on_time"] if r["actual"] - r["logreg"] > 0.03]
    missed_parts = [f"{full_month[r['month'] - 1]} ({pct(r['actual'], 1)} actual vs. "
                    f"{pct(r['logreg'], 1)} predicted)" for r in missed]
    missed_text = (", ".join(missed_parts[:-1]) + " and " + missed_parts[-1]
                   if len(missed_parts) > 1 else "".join(missed_parts))
    tool_stats = json.dumps({b: ev["risk_bands"]["logreg"]["bands"][b]
                             for b in ("low", "medium", "high")})
    test, nostorm, val = mm["test"], mm["test_no_storms"], mm["validation"]
    band = {m: ev["risk_bands"][m]["bands"] for m in MODELS}
    lr, bl = band["logreg"], band["baseline"]
    not_on_time = ev["overall"]["not_on_time"]["test"]
    disrupted = ev["overall"]["disrupted"]["test"]
    dec = {m: ev["deciles"][f"{m}_disrupted"] for m in MODELS}
    n = ds["flights_by_split"]
    auc = {m: {k: test[m][f"{k}_roc_auc"] for k in ("on_time", "delayed", "disrupted")}
           for m in MODELS}

    metrics_table = measures_table(val, test, [
        ("Accuracy of the probabilities", "Log loss", "log_loss", False),
        ("Ranking flights by not-on-time risk", "ROC-AUC", "on_time_roc_auc", True),
        (f"Finding delayed flights ({pct(test['logreg']['delayed_share'], 1)} of 2026 flights)",
         "PR-AUC", "delayed_pr_auc", True),
        (f"Finding cancelled or diverted flights ({pct(disrupted, 1)} of 2026 flights)",
         "PR-AUC", "disrupted_pr_auc", True),
        ("Ranking flights by cancellation risk", "ROC-AUC", "disrupted_roc_auc", True),
    ])

    events_table = table(
        ["Dates", "Airline", "Flights removed", "Why"],
        [[date_range(e["start"], e["end"]),
          e["carrier"] or "All", f"{e['flights']:,}", e["reason"]]
         for e in ds["excluded_events"]])

    tried_table = table(
        ["What we tried", "Result on validation weeks", "Kept?"],
        [["Add 2023 to the training data",
          f"Log loss on 2025 weeks {yc['2023-2025']['validation_weeks_2025']['log_loss']:.4f} "
          f"vs. {yc['2024-2025']['validation_weeks_2025']['log_loss']:.4f} without it", "No"],
         ["Add schedule congestion (scheduled flights per airport-hour, airport-day, "
          "airline-day)",
          f"LightGBM log loss {cc['validation']['lightgbm']['log_loss']:.4f} vs. "
          f"{val['lightgbm']['log_loss']:.4f} without it; test results unchanged", "No"],
         ["Stronger regularization, cap holiday distance, drop route",
          "All five LightGBM variants within "
          f"{min(v['log_loss'] for v in tn.values()):.4f} to "
          f"{max(v['log_loss'] for v in tn.values()):.4f}", "No"]])

    return f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Will My Flight Be On Time?</title>
<meta name="description" content="Predicting, at booking time, which US domestic
flights are likely to be late or cancelled, and whether machine learning beats
historical averages.">
<script src="https://cdn.plot.ly/plotly-{get_plotlyjs_version()}.min.js"
  charset="utf-8"></script>
<style>
:root {{
  color-scheme: light;
  --page: #f9f9f7; --surface: #fcfcfb; --ink: #0b0b0b; --ink-2: #52514e;
  --muted: #898781; --line: #e1e0d9; --accent: #2a78d6; --warm: #eb6834;
}}
* {{ box-sizing: border-box; }}
body {{ margin: 0; background: var(--page); color: var(--ink);
  font: 17px/1.6 system-ui, -apple-system, "Segoe UI", sans-serif; }}
main {{ max-width: 960px; margin: 0 auto; padding: 0 16px 64px; }}
header {{ padding: 56px 0 24px; }}
h1 {{ font-size: clamp(28px, 5vw, 40px); line-height: 1.15; margin: 0 0 12px; }}
.lede {{ color: var(--ink-2); font-size: 19px; margin: 0; max-width: 68ch; }}
.meta {{ color: var(--muted); font-size: 14px; margin-top: 16px; }}
header.site-header {{ padding-bottom: 0; }}
.tabs {{ display: flex; gap: 4px; margin-top: 28px; border-bottom: 1px solid var(--line); }}
.tabs a {{ padding: 10px 18px; text-decoration: none; color: var(--ink-2);
  font-weight: 600; border-bottom: 3px solid transparent; margin-bottom: -1px; }}
.tabs a[aria-selected=true] {{ color: var(--ink); border-bottom-color: var(--accent); }}
.tab-panel[hidden] {{ display: none; }}
.tool, .report-intro {{ padding-top: 32px; }}
.question {{ border-top: 1px solid var(--line); margin-top: 48px; padding-top: 32px; }}
.eyebrow {{ color: var(--accent); font-weight: 600; font-size: 14px;
  letter-spacing: .04em; text-transform: uppercase; margin: 0; }}
h2 {{ font-size: clamp(22px, 3.5vw, 28px); line-height: 1.25; margin: 6px 0 20px; }}
h3 {{ font-size: 15px; text-transform: uppercase; letter-spacing: .04em;
  color: var(--ink-2); margin: 0 0 6px; }}
p {{ margin: 0 0 12px; }}
ul {{ margin: 0 0 12px; padding-left: 20px; }}
.grid {{ display: grid; gap: 24px;
  grid-template-columns: repeat(auto-fit, minmax(280px, 1fr)); }}
.chart {{ background: var(--surface); border: 1px solid var(--line);
  border-radius: 10px; margin: 24px 0; padding: 8px; overflow-x: auto; }}
.chart > div {{ min-width: 600px; }}
.finding, .implication {{ background: var(--surface);
  border: 1px solid var(--line); border-radius: 10px; padding: 16px 18px; }}
.finding {{ border-left: 4px solid var(--accent); }}
.implication {{ border-left: 4px solid var(--warm); }}
section > .finding, section > .implication {{ margin-bottom: 20px; }}
.grid + h3 {{ margin-top: 28px; }}
.stack h3 {{ margin-top: 24px; }}
.stack > div:first-child > h3:first-child {{ margin-top: 0; }}
.stack + h3 {{ margin-top: 24px; }}
p + h3, .table-wrap + h3 {{ margin-top: 24px; }}
.table-wrap {{ overflow-x: auto; margin: 16px 0 24px; }}
table {{ border-collapse: collapse; width: 100%; font-size: 15px;
  background: var(--surface); }}
th, td {{ border-bottom: 1px solid var(--line); padding: 8px 10px;
  text-align: left; vertical-align: top; }}
th {{ color: var(--ink-2); font-weight: 600; font-size: 14px; }}
.sub {{ color: var(--muted); font-size: 13px; }}
.methods {{ color: var(--ink-2); font-size: 15px; }}
table.measures th, table.measures td {{ vertical-align: middle; }}
table.measures .num {{ text-align: right; font-variant-numeric: tabular-nums; }}
table.measures td:first-child {{ min-width: 250px; }}
table.measures th.num {{ font-size: 13px; }}
table.measures .group-start {{ border-left: 2px solid var(--line); }}
table.measures thead tr:first-child th {{ text-align: center; color: var(--ink);
  border-bottom: none; }}
table.measures td.best {{ font-weight: 700; color: var(--ink); background: #dce9f8; }}
.table-legend {{ color: var(--ink-2); font-size: 13px; margin: 8px 0 0; }}
.table-legend .swatch {{ display: inline-block; width: 14px; height: 14px;
  background: #dce9f8; border: 1px solid #b7cfee; vertical-align: -2px; margin-right: 6px; }}
table.measures .dot {{ display: inline-block; width: 9px; height: 9px; border-radius: 50%;
  margin-right: 5px; }}
.methods li {{ margin-bottom: 6px; }}
a {{ color: var(--accent); }}
footer {{ color: var(--muted); font-size: 14px; margin-top: 48px; }}
.tool-row {{ display: flex; flex-wrap: wrap; gap: 10px; align-items: flex-end;
  background: var(--surface); border: 1px solid var(--line); border-radius: 10px;
  padding: 12px 14px; margin-bottom: 10px; }}
.tool-label {{ font-weight: 600; font-size: 14px; width: 100%; color: var(--ink-2); }}
.tool-row label {{ display: flex; flex-direction: column; font-size: 13px;
  color: var(--ink-2); gap: 4px; }}
.tool-row input, .tool-row select {{ font: inherit; font-size: 15px; padding: 6px 8px;
  border: 1px solid var(--line); border-radius: 6px; background: #fff; color: var(--ink); }}
.tool-row input[name=origin], .tool-row input[name=dest] {{ width: 6.5em;
  text-transform: uppercase; }}
.tool-row select {{ max-width: 22em; }}
.tool-remove {{ margin-left: auto; border: none; background: none; font-size: 22px;
  color: var(--muted); cursor: pointer; }}
.tool-actions {{ display: flex; gap: 10px; margin: 6px 0 18px; }}
.tool-actions button {{ font: inherit; font-size: 15px; padding: 8px 16px;
  border-radius: 6px; border: 1px solid var(--line); background: var(--surface);
  cursor: pointer; }}
.tool-actions .tool-primary {{ background: var(--accent); color: #fff; border-color: var(--accent); }}
.tool-actions button:disabled {{ opacity: .5; cursor: default; }}
#tool-results {{ display: grid; gap: 12px;
  grid-template-columns: repeat(auto-fit, minmax(260px, 1fr)); margin-bottom: 12px; }}
.tool-card {{ background: var(--surface); border: 1px solid var(--line);
  border-left: 6px solid var(--muted); border-radius: 10px; padding: 14px 16px;
  font-size: 15px; }}
.tool-card.band-low {{ border-left-color: #00b894; }}
.tool-card.band-medium {{ border-left-color: #e8a317; }}
.tool-card.band-high {{ border-left-color: #d63b2f; }}
.tool-card.tool-error {{ border-left-color: var(--muted); color: var(--ink-2); }}
.tool-card-head {{ color: var(--ink-2); font-size: 14px; }}
.tool-band {{ font-size: 22px; font-weight: 700; margin: 6px 0 2px; }}
.tool-prob b {{ font-size: 20px; }}
.tool-split, .tool-context {{ color: var(--ink-2); font-size: 14px; margin-top: 4px; }}
.tool-pill {{ display: inline-block; background: var(--accent); color: #fff;
  border-radius: 999px; font-size: 12px; padding: 1px 8px; margin-left: 4px; }}
.tool-note {{ grid-column: 1 / -1; color: var(--ink-2); font-size: 14px; margin: 0; }}
</style>
</head>
<body>
<main>
<header class="site-header">
  <h1>Will my flight be on time?</h1>
  <p class="lede">Compare the risk of US domestic flights before you book: the chance
  each one arrives late or is cancelled, from a model trained on two years of flights.</p>
  <nav class="tabs" role="tablist" aria-label="Page sections">
    <a href="#check" role="tab" id="tab-check" aria-controls="panel-check">Check your flights</a>
    <a href="#report" role="tab" id="tab-report" aria-controls="panel-report">How the model works</a>
  </nav>
</header>

<div class="tab-panel" id="panel-check" role="tabpanel" aria-labelledby="tab-check">
<section class="tool" id="tool" data-examples='{json.dumps(TOOL_EXAMPLES)}'>
  <h2>Compare your flight options</h2>
  <p>Enter up to four nonstop US domestic flights you are choosing between. The model
  estimates each one's chance of arriving 15+ minutes late, being cancelled or being
  diverted, and places it in a risk band. It runs in your browser; nothing you enter is
  sent anywhere.</p>
  <datalist id="tool-airports"></datalist>
  <div id="tool-rows"></div>
  <div class="tool-actions">
    <button type="button" id="tool-run" class="tool-primary">Show risk</button>
    <button type="button" id="tool-add">Add another option</button>
  </div>
  <div id="tool-results" aria-live="polite"><p class="sub">Loading the model…</p></div>
  <p class="sub">Risk bands: low is the safest 30% of flights, high the riskiest 10%.
  Cutoffs were set on 2024 and 2025 validation weeks. Airlines and routes offered are
  those flown in the last 12 months of data (October 2025 to September 2026).
  The browser version gives the same probabilities as the Python model on
  {jc['flights_checked']:,} test flights, to {int(-math.log10(jc['max_probability_difference']))}
  decimal places. The model behind this tool is a logistic regression trained on 2024
  and 2025 flights; <a href="#report">How the model works</a> explains why it was
  chosen.</p>
  <script id="band-stats" type="application/json">{tool_stats}</script>
</section>
</div>

<div class="tab-panel" id="panel-report" role="tabpanel" aria-labelledby="tab-report">
<div class="report-intro">
  <p class="lede">A model trained on 2024 and 2025 flights sorts 2026 US domestic
  flights into low, medium and high risk of arriving late or being cancelled,
  using only what a traveler knows when booking. It beats historical averages
  for delays. Neither it nor the averages can predict cancellations.</p>
  <p class="meta">Tested on {millions(n['test'])} flights, January to September 2026.
  Data: US Bureau of Transportation Statistics.</p>
</div>


<section class="question" id="problem">
  <p class="eyebrow">1 · The problem</p>
  <h2>Can a traveler tell, when booking, which flights are likely to go wrong?</h2>
  <div class="grid">
    <div><h3>Why it matters</h3>
      <p>From January to September 2026, {pct(not_on_time)} of US domestic flights
      arrived 15 or more minutes late, were cancelled or were diverted. Booking sites
      show price and times, not reliability. Two flights on the same route can carry
      very different risk depending on the airline, the hour and the season.</p></div>
    <div><h3>Why machine learning</h3>
      <p>Without AI, the natural approach is to look up how similar past flights did:
      same airline, route, month and departure hour. That is the comparison used
      throughout this page. Its limit is that every extra factor splits the history
      into smaller groups, so a lookup can only use a few factors at a time. A model
      can weigh many factors together and learn how they combine. The question is
      whether that helps on flights it has never seen.</p></div>
  </div>
</section>

<section class="question" id="data">
  <p class="eyebrow">2 · Data</p>
  <h2>Every domestic flight by the major US airlines, 2024 to September 2026</h2>
  <div class="stack">
    <div><h3>Source</h3>
      <p>The <a href="{DATA_URL}">BTS Reporting Carrier On-Time Performance</a>
      database: one row per scheduled flight, for the {ds['carriers']} airlines with at
      least 0.5% of domestic passenger revenue. It covers {ds['airports']} airports and
      {ds['routes']:,} routes. International flights are not included.</p>
      <h3>What the model predicts</h3>
      <p>For each flight, the model predicts the probability of three outcomes
      separately: on time (arrived less than 15 minutes late), delayed 15+ minutes, or
      cancelled or diverted. The site then adds the last two together and reports one
      number per flight: the chance it doesn't arrive on time. Cancellations are
      combined with delays because, on their own, they are too rare ({pct(disrupted, 1)} of flights)
      and too tied to events on the day to predict at booking time. Section 5 tests
      this. The tool also shows the split between delay and cancellation.</p></div>
    <div><h3>What the model is allowed to know</h3>
      <p>Only what is known at booking: airline, origin, destination, route, month,
      day of week, scheduled departure and arrival hour, scheduled duration, distance,
      and days to the nearest federal holiday. Anything measured on the day (departure
      delay, taxi times, delay causes, the aircraft's tail number) is left out, since
      it would leak the answer.</p>
      <h3>Training, validation and test</h3>
      <p>Models learn from 2024 and 2025 ({millions(n['train'])} flights). A random
      {ds['validation_weeks']} whole weeks ({millions(n['validation'])} flights) are held
      out for tuning and for setting the risk bands; whole weeks, so that a storm is
      never split between learning and checking. To test the models, they predicted
      every flight from January to September 2026 ({millions(n['test'])} flights), and
      the predictions were compared with what happened. No model saw these flights
      during training.</p></div>
  </div>
  <h3>One-off events removed from training</h3>
  <p>Storms are kept: they are how seasonal risk shows up, and a model should learn
  it. Three non-weather events were removed from training only, since nothing at
  booking time could anticipate them. Each window starts and ends where that day's
  disruption rate left and returned to its normal level. The 2026 test set keeps every
  day.</p>
  {events_table}
</section>

<section class="question" id="models">
  <p class="eyebrow">3 · Models</p>
  <h2>Three ways to estimate a flight's risk</h2>
  {table(["Method", "How it works", "Tradeoff"], [
      ["<b>Historical averages</b> (no AI)",
       "Share of past flights on time, delayed or cancelled for the same airline, "
       "route, month and departure hour. Small groups are blended with broader ones "
       "(same route any month, then same airline from that airport) in proportion to "
       "how many past flights they have.",
       "Transparent and needs no training. Uses at most four factors at once, and "
       "memorizes how specific routes behaved in the years it has seen."],
      ["<b>Logistic regression</b>",
       "Gives each factor (airline, airport, hour, month and so on) a weight that "
       "raises or lowers the chance of a flight being on time, delayed, or cancelled "
       "or diverted.",
       "Simple, fast (about a minute to train) and each weight can be read. Cannot "
       "learn combinations unless they are built in by hand."],
      ["<b>LightGBM</b> (gradient-boosted trees)",
       "Builds a sequence of decision trees, each correcting the errors of the ones "
       "before. Learns combinations such as \"evening flights out of this airport in "
       "summer\" on its own.",
       "A common choice for tables of mixed data like this one. Harder to explain, "
       "and prone to memorizing noise if not stopped early."]])}
  <p>Logistic regression is the model used in the flight tool; section 4 explains the
  choice.</p>
  <h3>Settings</h3>
    <p>LightGBM is trained on 6 million randomly drawn training flights and stops
    when validation results stop improving, which happened after
    {mm['lightgbm_rounds']} rounds. Logistic regression is trained on 2 million.
    Neither model was set to give rare outcomes extra weight, so its percentages
    match how often things happen: of flights given a 10% chance of a problem, about
    10% have one.</p>
</section>

<section class="question" id="results">
  <p class="eyebrow">4 · Results</p>
  <h2>Do the models beat historical averages?</h2>
  <p>Before 2026 began, each method gave every 2026 flight a probability of not
  arriving on time. The two charts below check those predictions against what
  actually happened.</p>

  <h3>What the risk labels mean</h3>
  <p>The flight tool labels each flight low, medium or high risk. The cutoffs were set
  on 2024 and 2025 validation weeks: low is the safest 30% of flights, high the
  riskiest 10%. Each bar shows how flights with that label actually turned out in
  2026.</p>
  <figure class="chart">{chart(bands_figure(ev))}</figure>
  <div class="implication"><h3>What it means for a traveler</h3>
    <p>{pct(lr['low']['not_on_time'])} of low-risk flights arrived late or were
    cancelled, against {pct(lr['high']['not_on_time'])} of high-risk flights. Picking a
    low-risk flight over a high-risk one on the same trip cuts the chance of a problem
    to about a third. Even in the high band more than half of flights arrive on time,
    so the label is a guide for choosing between options. It cannot say that a given
    flight will be late.</p></div>
  <p class="sub">Why three labels instead of a yes/no warning: a yes/no cutoff chosen
  the standard way, to catch as many late flights as possible without too many false
  alarms, would warn about
  {pct(ev['test_at_threshold']['logreg_not_on_time']['flagged_share'])} of all flights.
  A warning on half your options doesn't help you choose between them.</p>

  <h3>Comparing the methods</h3>
  <p>To compare methods fairly, each one's 2026 flights are sorted from the safest it
  predicted to the riskiest, and split into ten equal groups. Each point is the share
  of a group that actually arrived late or was cancelled. A better method has a
  steeper line: its safest groups really were safe (low on the left) and its riskiest
  really were risky (high on the right).</p>
  <figure class="chart">{chart(decile_figure(ev, 'not_on_time',
      'Share of each group that was actually late, cancelled or diverted (2026)',
      'Actually not on time', 0.55))}</figure>
  <div class="finding"><h3>Main finding</h3>
    <p><strong>Both models separate risky flights from safe ones more sharply than
    historical averages.</strong> Of the flights logistic regression ranked safest,
    {pct(ev['deciles']['logreg_not_on_time'][0]['actual'])} were not on time; of those it ranked riskiest,
    {pct(ev['deciles']['logreg_not_on_time'][-1]['actual'])}. For LightGBM the figures are {pct(ev['deciles']['lightgbm_not_on_time'][0]['actual'])}
    and {pct(ev['deciles']['lightgbm_not_on_time'][-1]['actual'])}; for historical averages,
    {pct(ev['deciles']['baseline_not_on_time'][0]['actual'])} and {pct(ev['deciles']['baseline_not_on_time'][-1]['actual'])}. The two models are close,
    with LightGBM slightly sharper at both ends.</p></div>

  <h3>All measures</h3>
  <p>The flight tool shows travelers one combined number: the chance of being late,
  cancelled or diverted. This table keeps delays and cancellations apart to show why
  they were combined: the models find delayed flights better than chance, but
  cancelled flights stay rare even among the flights they rank riskiest (see
  section 5).</p>
  <p>ROC-AUC
  measures how well a method ranks flights (0.5 is random, 1.0 is perfect). PR-AUC
  measures how concentrated the actual problems are among the flights ranked riskiest;
  compare it with how common the outcome is. Log loss scores the probabilities
  themselves.</p>
  {metrics_table}
  <div class="finding"><h3>What the table shows</h3>
    <p><strong>The models beat historical averages only on 2026.</strong> In the
    validation columns (held-out weeks of 2024 and 2025), the three methods are nearly
    tied: log loss {val['logreg']['log_loss']:.3f} for logistic regression,
    {val['lightgbm']['log_loss']:.3f} for LightGBM and {val['baseline']['log_loss']:.3f}
    for the averages. In the 2026 columns the averages fall behind: log loss
    {test['baseline']['log_loss']:.3f} against {test['logreg']['log_loss']:.3f} and
    {test['lightgbm']['log_loss']:.3f}, and ROC-AUC for not-on-time risk
    {test['baseline']['on_time_roc_auc']:.3f} against {test['logreg']['on_time_roc_auc']:.3f}
    and {test['lightgbm']['on_time_roc_auc']:.3f}. A likely reason: the validation weeks
    come from the same years the methods learned from, so the averages benefit from
    knowing how each route behaved in those years. On a new year that knowledge goes
    stale. This is an interpretation, not something tested here.</p></div>
  <h3>Which model the flight tool uses</h3>
    <p>The two models tied on validation weeks (log loss
    {val['logreg']['log_loss']:.3f} for logistic regression, {val['lightgbm']['log_loss']:.3f}
    for LightGBM). On 2026 neither is ahead across the board: LightGBM is slightly
    better at ranking the chance of not arriving on time, logistic regression at
    ranking cancellations. LightGBM's edge is
    learning combinations of factors, such as evening flights from a given airport in
    summer. It stopped improving after {mm['lightgbm_rounds']} rounds, which suggests
    there were few such combinations to find beyond what logistic regression's one
    weight per factor already captures. Logistic regression is the model used in the flight tool,
    because it is as accurate and simpler: you can see how much each factor raises or
    lowers the risk, and your browser can compute it as a simple sum. LightGBM is shown
    alongside it for comparison.</p>
</section>

<section class="question" id="cancellations">
  <p class="eyebrow">5 · Cancellations</p>
  <h2>Can the models predict cancellations?</h2>
  <p>The same comparison as above, for cancellations and diversions alone: each
  method's 2026 flights sorted from safest to riskiest and split into ten equal
  groups. A method that could predict cancellations would show a steep rise on the
  right.</p>
  <figure class="chart">{chart(decile_figure(ev, 'disrupted',
      'Share of 2026 flights cancelled or diverted, by tenth of predicted risk',
      'Cancelled or diverted', 0.08))}</figure>
  <div class="grid">
    <div class="finding"><h3>Main finding</h3>
      <p><strong>No method predicts cancellations well at booking time.</strong>
      {pct(disrupted, 1)} of 2026 flights were cancelled or diverted. Of the tenth of
      flights each method ranked riskiest, {pct(dec['logreg'][-1]['actual'], 1)}
      (logistic regression), {pct(dec['lightgbm'][-1]['actual'], 1)} (LightGBM) and
      {pct(dec['baseline'][-1]['actual'], 1)} (averages) were. Logistic regression does
      a little better, mostly on the two big storms: without them its edge shrinks to
      a PR-AUC of {nostorm['logreg']['disrupted_pr_auc']:.3f} vs.
      {nostorm['baseline']['disrupted_pr_auc']:.3f}.</p></div>
    <div class="implication"><h3>Why</h3>
      <p>Cancellations come from specific events on the day: a storm, a crew shortage,
      an IT failure. A booking-time model can learn that winter in the Northeast is
      riskier, but not which week the storm hits. No threshold was worth setting for
      this outcome: the best one on validation flags {pct(ev['test_at_threshold']['logreg_disrupted']['flagged_share'])}
      of flights, and only {pct(ev['test_at_threshold']['logreg_disrupted']['precision'])}
      of those were cancelled or diverted.</p></div>
  </div>
</section>

<section class="question" id="failures">
  <p class="eyebrow">6 · Where it fails</p>
  <h2>2026 was rougher than the years the models learned from</h2>
  <h3>Months the model underestimated</h3>
  <p>The flight tool's number, the chance of not arriving on time, was close to what
  happened in most months of 2026. Across the nine months, logistic regression
  predicted {pct(1 - test['logreg']['on_time_mean_predicted'], 1)} and the actual share
  was {pct(not_on_time, 1)}. It underestimated {len(missed)} months by more than
  3 percentage points: {missed_text}. Historical averages missed the same months,
  which points to a change in 2026 itself. The data does not show why these months
  were worse than in 2024 and 2025.</p>
  <figure class="chart">{chart(monthly_figure(ev, 'not_on_time',
      'Not on time (late 15+ min, cancelled or diverted), 2026: actual vs. predicted',
      'Share of flights not on time'))}</figure>
  <h3>Cancellations during two storms</h3>
  <p>All three methods expected {pct(min(test[m]['disrupted_mean_predicted'] for m in MODELS), 1)}
  to {pct(max(test[m]['disrupted_mean_predicted'] for m in MODELS), 1)} of 2026 flights to be
  cancelled or diverted; {pct(disrupted, 1)} were. Most of the gap is two storms
  (January 24 to 27 and February 22 to 24). Without those {ds['storm_day_test_flights']:,}
  flights the actual share is {pct(nostorm['logreg']['disrupted_share'], 1)}, close
  to the predictions.</p>
  <figure class="chart">{chart(monthly_figure(ev, 'disrupted',
      'Cancelled or diverted, 2026: actual vs. predicted',
      'Share of flights cancelled or diverted', storms=True))}</figure>
  <div class="stack">
    <div><h3>Inputs it cannot use</h3>
      <p>The model does not know the weather forecast, whether the aircraft is
      arriving late from another flight, or how the airline is staffed that day. These
      drive most delays and cancellations, and none is known at booking.</p>
      <h3>Unexpected inputs</h3>
      <p>34 flights in the source data have a negative or missing scheduled duration
      (as low as minus 272 minutes). The code treats any duration under 10 minutes as
      missing. Airports, airlines or routes not seen in training fall back to broader
      groups (averages), are pooled with rare categories (logistic regression), or are
      treated as unknown (LightGBM). Months BTS has not yet published are reported and skipped.</p></div>
  </div>
  <h3>What else was tried, and did not help</h3>
  {tried_table}
  <p>Every attempt to give the model more to work with left the results where they
  were. That points to a ceiling on what can be known at booking time.</p>
</section>

<section class="question" id="conclusion">
  <p class="eyebrow">7 · Conclusions</p>
  <h2>Useful for choosing between flights; cancellations stay unpredictable</h2>
  <div class="grid">
    <div class="finding"><h3>Conclusion</h3>
      <p>A machine learning model gives a better read on delay risk than historical
      averages, and the gain held up on a year it had never seen. For cancellations,
      neither the models nor the averages add much. A booking site could show the
      risk band next to each flight, labeled as risk of delay.</p></div>
    <div class="implication"><h3>Limitations</h3>
      <ul>
        <li>Trained on two years; a new year can behave differently, as 2026 did.</li>
        <li>Domestic flights by large US airlines only.</li>
        <li>Schedules can change between booking and departure.</li>
        <li>The band cutoffs were set on 2024 and 2025 and drift in 2026; they
        would need to be reset periodically.</li>
      </ul></div>
  </div>
</section>

<section class="question methods" id="how">
  <h2>How this was done</h2>
  <ul>
    <li><b>Data:</b> BTS on-time files for January 2023 to September 2026, downloaded
    by script. 2023 was tested as extra training data and left out.</li>
    <li><b>Outcome:</b> arrival delay of 15 minutes or more is the BTS definition of
    late. Cancelled and diverted flights are grouped, since neither arrives as
    scheduled.</li>
    <li><b>Evaluation:</b> every choice (features, settings, band cutoffs) was made on
    validation weeks. The 2026 test flights were used only to report results.</li>
    <li>All numbers and charts on this page are generated by Python code that anyone
    can rerun from the raw data: <a href="{REPO_URL}">GitHub repository</a>.</li>
  </ul>
</section>
</div>

<footer>15.561 · HW4 · Charts are interactive: hover for details. Built with the help
of Claude Code, an AI coding agent; see the README.</footer>
</main>
<script src="predict.js"></script>
<script src="tool.js"></script>
<script src="tabs.js"></script>
</body>
</html>
"""


def main():
    """Build docs/index.html from the results files.

    Returns:
        int: Process exit code.
    """
    html = page(load("model_metrics"), load("evaluation"), load("data_summary"),
                load("year_check"), load("congestion_check"), load("tuning"),
                load("js_check"))
    SITE_DIR.mkdir(exist_ok=True)
    out = SITE_DIR / "index.html"
    out.write_text(html, encoding="utf-8")
    (SITE_DIR / ".nojekyll").touch()
    print(f"Wrote {out.relative_to(ROOT)} ({len(html) / 1024:.0f} KB).")
    return 0


if __name__ == "__main__":
    sys.exit(main())
