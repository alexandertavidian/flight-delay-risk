"""Build a self-contained interactive dashboard (docs/index.html, ready for GitHub Pages)."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.io as pio

import style

ROOT = Path(__file__).resolve().parents[1]
TABLES = ROOT / "reports" / "tables"
OUT = ROOT / "docs" / "index.html"
AIRPORT_COLORS = {"EWR": style.BLUE, "JFK": style.ORANGE, "LGA": style.AQUA}

LAYOUT = dict(
    template="plotly_white", font=dict(family="Inter, system-ui, sans-serif", size=13, color=style.INK),
    margin=dict(l=56, r=24, t=16, b=48), height=340, hovermode="x unified",
    xaxis=dict(showgrid=False, linecolor=style.GRID), yaxis=dict(gridcolor=style.GRID, zeroline=False),
    legend=dict(orientation="h", y=1.08, x=0),
)


def _html(fig) -> str:
    fig.update_layout(**LAYOUT)
    return pio.to_html(fig, include_plotlyjs=False, full_html=False, config={"displaylogo": False, "responsive": True})


def daily_chart(con_daily: pd.DataFrame) -> str:
    d = con_daily.copy()
    d["flight_date"] = pd.to_datetime(d.flight_date)
    d["avg7"] = d.disruption_rate.rolling(7, center=True, min_periods=1).mean()
    fig = go.Figure()
    fig.add_bar(x=d.flight_date, y=d.disruption_rate, name="Daily", marker_color=style.BLUE_LIGHT,
                hovertemplate="%{y:.0%} disrupted<extra>Daily</extra>")
    fig.add_scatter(x=d.flight_date, y=d.avg7, name="7-day average", line=dict(color=style.BLUE, width=2),
                    hovertemplate="%{y:.0%}<extra>7-day avg</extra>")
    fig.update_yaxes(tickformat=".0%")
    fig.update_xaxes(rangeslider=dict(visible=True, thickness=0.06), rangeselector=dict(buttons=[
        dict(count=1, label="1M", step="month", stepmode="backward"),
        dict(count=3, label="3M", step="month", stepmode="backward"),
        dict(step="all", label="All")]))
    fig.update_layout(bargap=0.15)
    return _html(fig)


def hour_chart(fct: pd.DataFrame) -> str:
    h = fct[(fct.sched_hour >= 5) & (fct.sched_hour <= 22)]
    t = h.groupby(["origin", "sched_hour"]).disrupted.agg(["mean", "size"]).reset_index()
    fig = go.Figure()
    for o, g in t.groupby("origin"):
        fig.add_scatter(x=g.sched_hour, y=g["mean"], name=o, mode="lines+markers",
                        line=dict(color=AIRPORT_COLORS[o], width=2), marker=dict(size=7),
                        customdata=g["size"], hovertemplate="%{y:.0%} (%{customdata:,} flights)<extra>" + o + "</extra>")
    fig.update_yaxes(tickformat=".0%", rangemode="tozero")
    fig.update_xaxes(tickvals=list(range(5, 23, 2)),
                     ticktext=[f"{x % 12 or 12}{'am' if x < 12 else 'pm'}" for x in range(5, 23, 2)])
    return _html(fig)


def carrier_chart(adj: pd.DataFrame) -> str:
    a = adj.sort_values("adjusted_rate")
    names = a.carrier_name.str.replace(r" (Inc\.|Co\.|Corporation|Airways|Air Lines|Airlines)+.*$", "", regex=True)
    fig = go.Figure()
    fig.add_scatter(x=a.raw_rate, y=names, mode="markers", name="Raw rate",
                    marker=dict(color=style.BLUE_LIGHT, size=11), hovertemplate="%{x:.1%}<extra>Raw</extra>")
    fig.add_scatter(x=a.adjusted_rate, y=names, mode="markers", name="Adjusted for schedule",
                    marker=dict(color=style.BLUE, size=11), customdata=a.flights,
                    hovertemplate="%{x:.1%} (%{customdata:,} flights)<extra>Adjusted</extra>")
    fig.update_xaxes(tickformat=".0%", showgrid=True, gridcolor=style.GRID)
    fig.update_yaxes(showgrid=False)
    fig.update_layout(hovermode="y unified", height=380)
    return _html(fig)


def capture_chart(scores: pd.DataFrame) -> str:
    y = scores.disrupted.astype(int).to_numpy()
    fig = go.Figure()
    frac = np.linspace(0, 1, 101)
    for col, name, color in [("risk_schedule", "Schedule-time model", style.BLUE_LIGHT),
                             ("risk", "Day-of ops model", style.BLUE)]:
        cum = np.cumsum(y[np.argsort(-scores[col].to_numpy())]) / y.sum()
        cap = np.interp(frac * len(y), np.arange(1, len(y) + 1), cum)
        fig.add_scatter(x=frac, y=cap, name=name, line=dict(color=color, width=2),
                        hovertemplate="Flag %{x:.0%} → catch %{y:.0%}<extra>" + name + "</extra>")
    fig.add_scatter(x=[0, 1], y=[0, 1], name="Random", line=dict(color="#bdbdbd", width=1.5, dash="dot"),
                    hoverinfo="skip")
    fig.update_xaxes(tickformat=".0%", title="Share of departures flagged")
    fig.update_yaxes(tickformat=".0%", title="Share of disruptions caught")
    return _html(fig)


def importance_chart(top: dict) -> str:
    s = pd.Series(top).sort_values()
    fig = go.Figure(go.Bar(x=s.values, y=s.index, orientation="h", marker_color=style.BLUE,
                           hovertemplate="%{x:.3f}<extra></extra>"))
    fig.update_xaxes(title="Mean |SHAP| (log-odds)", showgrid=True, gridcolor=style.GRID)
    fig.update_layout(hovermode="closest", height=380)
    return _html(fig)


def main() -> None:
    from warehouse import connect
    con = connect()
    fct = con.execute("SELECT origin, sched_hour, disrupted FROM fct_flights").df()
    con.close()
    overall = pd.read_csv(TABLES / "kpi_overall.csv").iloc[0]
    daily = pd.read_csv(TABLES / "kpi_daily.csv")
    adj = pd.read_csv(TABLES / "carrier_adjusted.csv")
    scores = pd.read_parquet(ROOT / "reports" / "test_scores.parquet")
    metrics = json.loads((ROOT / "reports" / "model_metrics.json").read_text())
    best = metrics["models"]["Day-of ops model"]
    base = metrics["models"]["Historical rates (baseline)"]

    tiles = [
        (f"{int(overall.flights):,}", "departures analyzed"),
        (f"{overall.disruption_rate:.1%}", "delayed 15+ min or cancelled"),
        (f"{best['roc_auc']:.2f}", f"test ROC AUC (baseline {base['roc_auc']:.2f})"),
        (f"{best['top10_lift']:.1f}×", "lift in the riskiest 10% of flights"),
    ]
    tiles_html = "".join(f'<div class="tile"><div class="v">{v}</div><div class="l">{l}</div></div>' for v, l in tiles)

    cards = [
        ("Disruption rate by day", "Click 1M or 3M, or drag the slider, to zoom. Storm days stand out.", daily_chart(daily)),
        ("Delays snowball through the day", "Disruption rate by scheduled hour and airport. Newark is worst at every hour.", hour_chart(fct)),
        ("Airlines, raw vs. adjusted for schedule", "Adjusted = same mix of routes, hours, months and weekdays for every airline.", carrier_chart(adj)),
        ("Model: how many disruptions can we catch?", "Out-of-time test set (Oct-Dec 2013). Hover to read any point.", capture_chart(scores)),
        ("What drives the risk score", "Average absolute SHAP contribution, day-of ops model.", importance_chart(metrics["top_features"])),
    ]
    cards_html = "".join(f'<section class="card"><h2>{t}</h2><p>{d}</p>{c}</section>' for t, d, c in cards)

    html = f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>NYC Flight Disruption Risk · Dashboard</title>
<script src="https://cdn.plot.ly/plotly-2.35.2.min.js" charset="utf-8"></script>
<style>
:root {{ --ink:#191919; --ink2:#666; --line:#e6e6e6; --bg:#f7f7f5; --card:#fff; --accent:{style.BLUE}; }}
* {{ box-sizing:border-box }}
body {{ margin:0; font-family:Inter,system-ui,-apple-system,Segoe UI,sans-serif; background:var(--bg); color:var(--ink); }}
header {{ max-width:1180px; margin:0 auto; padding:40px 24px 8px }}
h1 {{ font-size:28px; margin:0 0 6px; letter-spacing:-.01em }}
header p {{ color:var(--ink2); margin:0; max-width:760px; line-height:1.5 }}
.tiles {{ max-width:1180px; margin:20px auto 0; padding:0 24px; display:grid; grid-template-columns:repeat(4,1fr); gap:14px }}
.tile {{ background:var(--card); border:1px solid var(--line); border-radius:12px; padding:16px 18px }}
.tile .v {{ font-size:28px; font-weight:700 }} .tile .l {{ color:var(--ink2); font-size:13px; margin-top:4px }}
main {{ max-width:1180px; margin:0 auto; padding:16px 24px 48px; display:grid; grid-template-columns:1fr 1fr; gap:16px }}
.card {{ background:var(--card); border:1px solid var(--line); border-radius:12px; padding:18px 18px 6px }}
.card:first-child {{ grid-column:1 / -1 }}
.card h2 {{ font-size:16px; margin:0 0 4px }} .card p {{ font-size:13px; color:var(--ink2); margin:0 0 6px }}
footer {{ max-width:1180px; margin:0 auto; padding:0 24px 40px; color:var(--ink2); font-size:13px }}
a {{ color:var(--accent) }}
@media (max-width:860px) {{ .tiles {{ grid-template-columns:1fr 1fr }} main {{ grid-template-columns:1fr }} }}
</style></head><body>
<header><h1>NYC Flight Disruption Risk</h1>
<p>336,776 departures from JFK, LaGuardia and Newark in 2013, joined to hourly weather and aircraft data in a DuckDB warehouse.
A LightGBM model, tested on months it never saw, ranks which flights are most likely to leave 15+ minutes late or be cancelled.</p></header>
<div class="tiles">{tiles_html}</div>
<main>{cards_html}</main>
<footer>Data: nycflights13 (US Bureau of Transportation Statistics and NOAA via Hadley Wickham, CC0). Built by Alexander Tavidian.</footer>
</body></html>"""
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(html)
    print(f"wrote {OUT} ({OUT.stat().st_size/1024:.0f} KB)")


if __name__ == "__main__":
    main()
