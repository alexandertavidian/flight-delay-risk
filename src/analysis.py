"""Descriptive and inferential analysis: where and when do NYC departures go wrong?

Outputs figures to reports/figures and summary numbers to reports/analysis.json.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp
from matplotlib import pyplot as plt
from matplotlib.ticker import PercentFormatter
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import OneHotEncoder

import style
from warehouse import connect

ROOT = Path(__file__).resolve().parents[1]
FIG = ROOT / "reports" / "figures"
RNG = np.random.default_rng(13)


def load() -> pd.DataFrame:
    con = connect()
    df = con.execute("SELECT * FROM fct_flights").df()
    names = con.execute("SELECT * FROM dim_carrier").df()
    con.close()
    return df.merge(names, on="carrier", how="left")


def day_cluster_bootstrap(df: pd.DataFrame, group: str, b: int = 2000) -> pd.DataFrame:
    """Rate per group with a 95% CI that resamples whole days.

    Disruptions cluster by day (one storm hits every flight), so a plain binomial
    interval would be far too narrow. Resampling days keeps that correlation.
    """
    agg = df.groupby(["flight_date", group], observed=True)["disrupted"].agg(["sum", "count"]).unstack(fill_value=0)
    hits, n = agg["sum"].to_numpy(float), agg["count"].to_numpy(float)
    days = len(agg)
    w = RNG.multinomial(days, np.full(days, 1 / days), size=b)  # b x days resample weights
    boot = (w @ hits) / np.maximum(w @ n, 1)
    out = pd.DataFrame({
        group: agg["sum"].columns,
        "flights": n.sum(0).astype(int),
        "rate": hits.sum(0) / n.sum(0),
        "lo": np.percentile(boot, 2.5, axis=0),
        "hi": np.percentile(boot, 97.5, axis=0),
    })
    return out


def fig_hour(df: pd.DataFrame) -> dict:
    h = df[(df.sched_hour >= 5) & (df.sched_hour <= 22)]
    t = day_cluster_bootstrap(h, "sched_hour")
    fig, ax = plt.subplots(figsize=(8, 4.2))
    ax.fill_between(t.sched_hour, t.lo, t.hi, color=style.BLUE_LIGHT, alpha=0.45, linewidth=0)
    ax.plot(t.sched_hour, t.rate, color=style.BLUE, marker="o", markersize=4)
    first, last = t.iloc[0], t[t.sched_hour == 21].iloc[0]
    ax.annotate(f"{first.rate:.0%} at 5 AM", (first.sched_hour, first.rate), xytext=(8, -4),
                textcoords="offset points", color=style.INK, fontsize=9.5)
    ax.annotate(f"{last.rate:.0%} at 9 PM", (last.sched_hour, last.rate), xytext=(-70, 8),
                textcoords="offset points", color=style.INK, fontsize=9.5)
    ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    ax.set_xticks(range(5, 23, 2), [f"{x % 12 or 12}{'a' if x < 12 else 'p'}" for x in range(5, 23, 2)])
    ax.set_ylim(0, None)
    ax.set_title("Delays snowball through the day", pad=22)
    style.subtitle(ax, "Share of departures delayed 15+ min or cancelled, by scheduled hour. Band = 95% CI (day-level bootstrap)")
    fig.savefig(FIG / "01_disruption_by_hour.png"); plt.close(fig)
    return {"rate_5am": float(first.rate), "rate_9pm": float(last.rate)}


def fig_daily(df: pd.DataFrame) -> dict:
    d = df.groupby("flight_date")["disrupted"].mean()
    roll = d.rolling(7, center=True).mean()
    fig, ax = plt.subplots(figsize=(9, 3.8))
    ax.plot(d.index, d.values, color=style.BLUE_LIGHT, linewidth=1)
    ax.plot(roll.index, roll.values, color=style.BLUE, linewidth=2)
    worst = d.nlargest(3)
    day, v = worst.index[0], worst.iloc[0]
    ax.annotate(f"{day:%b %-d}: {v:.0%} disrupted", (day, v), xytext=(6, -2), textcoords="offset points",
                fontsize=9, color=style.INK)
    import matplotlib.dates as mdates
    ax.xaxis.set_major_locator(mdates.MonthLocator())
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b"))
    ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    ax.set_title("A few bad days drive the year", pad=22)
    style.subtitle(ax, "Daily disruption rate (light) and 7-day average (dark)")
    fig.savefig(FIG / "02_daily_disruption.png"); plt.close(fig)
    top_decile_days = d.nlargest(int(len(d) * 0.1)).index
    share = df[df.flight_date.isin(top_decile_days)].disrupted.sum() / df.disrupted.sum()
    return {"worst_days": {k.strftime("%Y-%m-%d"): float(v) for k, v in worst.items()},
            "share_of_disruptions_on_worst_10pct_days": float(share)}


def fig_weather(df: pd.DataFrame) -> dict:
    w = df.dropna(subset=["visib"]).copy()
    w["visibility"] = pd.cut(w.visib, [-0.1, 1, 3, 6, 9.99, 10], labels=["< 1 mi", "1-3 mi", "3-6 mi", "6-10 mi", "10 mi (clear)"])
    t = day_cluster_bootstrap(w, "visibility")
    fig, ax = plt.subplots(figsize=(7.5, 3.6))
    y = np.arange(len(t))[::-1]
    ax.hlines(y, t.lo, t.hi, color=style.BLUE_LIGHT, linewidth=6, alpha=0.8)
    ax.plot(t.rate, y, "o", color=style.BLUE, markersize=8)
    for yi, r, hi, n in zip(y, t.rate, t.hi, t.flights):
        ax.text(hi + 0.012, yi, f"{r:.0%}  (n={n:,})", va="center", fontsize=9, color=style.INK)
    ax.set_yticks(y, t.visibility.astype(str))
    ax.xaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    ax.set_xlim(0, 0.62); ax.grid(axis="y", visible=False)
    ax.set_title("Low visibility roughly doubles the risk", pad=22)
    style.subtitle(ax, "Disruption rate by visibility at the origin airport, scheduled hour. Bars = 95% CI")
    fig.savefig(FIG / "03_visibility.png"); plt.close(fig)
    return {"visibility": t.assign(visibility=t.visibility.astype(str)).to_dict("records")}


def adjusted_carrier_rates(df: pd.DataFrame) -> pd.DataFrame:
    """Carrier rates after controlling for route, airport, hour, month and weekday.

    Raw rankings punish carriers that fly harder schedules (late evening, Newark,
    congested routes). We fit a logistic model with those controls and standardize:
    predict every flight as if each carrier had flown it, then average.
    """
    big = df[df.carrier.map(df.carrier.value_counts()) >= 3000].copy()
    big["route"] = big.origin + "-" + big.dest
    cols = ["carrier", "route", "sched_hour", "month", "dow"]
    enc = OneHotEncoder(handle_unknown="ignore", min_frequency=50)
    X = enc.fit_transform(big[cols].astype(str))
    model = LogisticRegression(max_iter=2000)
    model.fit(X, big.disrupted.astype(int))
    rows = []
    for c in sorted(big.carrier.unique()):
        cf = big[cols].astype(str).assign(carrier=c)
        p = model.predict_proba(enc.transform(cf))[:, 1].mean()
        rows.append({"carrier": c, "adjusted_rate": p})
    out = pd.DataFrame(rows)
    raw = big.groupby(["carrier", "carrier_name"]).agg(flights=("disrupted", "size"), raw_rate=("disrupted", "mean")).reset_index()
    return raw.merge(out, on="carrier").sort_values("adjusted_rate")


def fig_carrier(df: pd.DataFrame) -> dict:
    t = adjusted_carrier_rates(df)
    fig, ax = plt.subplots(figsize=(8, 4.6))
    y = np.arange(len(t))
    ax.hlines(y, t.raw_rate, t.adjusted_rate, color=style.GRID, linewidth=2.5)
    ax.plot(t.raw_rate, y, "o", color=style.BLUE_LIGHT, markersize=8, label="Raw rate")
    ax.plot(t.adjusted_rate, y, "o", color=style.BLUE, markersize=8, label="Adjusted for schedule")
    names = t.carrier_name.str.replace(r" (Inc\.|Co\.|Corporation|Airways|Air Lines|Airlines)+.*$", "", regex=True)
    ax.set_yticks(y, names)
    from matplotlib.ticker import MultipleLocator
    ax.xaxis.set_major_locator(MultipleLocator(0.05))
    ax.xaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    ax.grid(axis="y", visible=False)
    ax.legend(loc="lower right", ncols=2)
    ax.set_title("Part of the gap between airlines is their schedule", pad=22)
    style.subtitle(ax, "Disruption rate, raw vs. standardized to the same mix of routes, hours, months and weekdays")
    fig.savefig(FIG / "04_carrier_adjusted.png"); plt.close(fig)
    t.to_csv(ROOT / "reports" / "tables" / "carrier_adjusted.csv", index=False)
    return {"carriers": t.to_dict("records")}


def main() -> None:
    style.apply()
    FIG.mkdir(parents=True, exist_ok=True)
    df = load()
    results = {
        "flights": int(len(df)),
        "disruption_rate": float(df.disrupted.mean()),
        "cancellation_rate": float(df.cancelled.mean()),
    }
    results |= fig_hour(df)
    results |= fig_daily(df)
    results |= fig_weather(df)
    results |= fig_carrier(df)
    (ROOT / "reports" / "analysis.json").write_text(json.dumps(results, indent=2, default=float))
    print(json.dumps({k: v for k, v in results.items() if k != "carriers"}, indent=2, default=float)[:2500])
    print(pd.DataFrame(results["carriers"]).round(3).to_string())


if __name__ == "__main__":
    main()
