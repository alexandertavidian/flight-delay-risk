"""Predict which departures will be disrupted (15+ min late or cancelled).

Two models answer two business questions:
  * schedule-time model: risk known the day before (schedule, aircraft, weather forecast)
  * day-of ops model: adds what the airport looks like 1 hour before departure

Evaluation is strictly out-of-time: train Jan-Aug, tune on Sep, test on Oct-Dec.
"""
from __future__ import annotations

import json
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from matplotlib import pyplot as plt
from matplotlib.ticker import PercentFormatter
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, log_loss, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

import style
from warehouse import connect

ROOT = Path(__file__).resolve().parents[1]
FIG = ROOT / "reports" / "figures"

CAT = ["carrier", "origin", "dest"]
SCHEDULE = ["sched_minute", "dow", "distance", "plane_age", "seats",
            "origin_hour_sched", "origin_day_sched", "carrier_origin_day_sched"]
WEATHER = ["temp", "dewp", "humid", "wind_speed", "wind_gust", "precip", "pressure", "visib"]
DAY_OF = ["origin_recent_mean_delay", "origin_recent_late_share", "origin_recent_departed",
          "carrier_origin_recent_mean_delay", "origin_today_mean_delay", "origin_today_departed"]

FEATURE_LABELS = {
    "origin_recent_mean_delay": "Avg delay at airport, last 1-3 h",
    "origin_recent_late_share": "Share late at airport, last 1-3 h",
    "origin_recent_departed": "Departures at airport, last 1-3 h",
    "carrier_origin_recent_mean_delay": "Airline's avg delay here, last 1-3 h",
    "origin_today_mean_delay": "Avg delay at airport so far today",
    "origin_today_departed": "Departures so far today",
    "sched_minute": "Scheduled time of day",
    "origin_hour_sched": "Departures scheduled that hour",
    "origin_day_sched": "Departures scheduled that day",
    "carrier_origin_day_sched": "Airline's departures that day",
    "visib": "Visibility", "precip": "Precipitation", "humid": "Humidity", "dewp": "Dew point",
    "temp": "Temperature", "wind_speed": "Wind speed", "wind_gust": "Wind gust",
    "pressure": "Air pressure", "dow": "Day of week", "distance": "Distance",
    "plane_age": "Aircraft age", "seats": "Seats", "carrier": "Airline", "origin": "Origin airport",
    "dest": "Destination",
}


# --------------------------------------------------------------------------- features
def load() -> pd.DataFrame:
    con = connect()
    df = con.execute("SELECT * FROM fct_flights ORDER BY sched_dep_ts").df()
    con.close()
    df["sched_dep_ts"] = pd.to_datetime(df.sched_dep_ts)
    df["sched_minute"] = df.sched_dep_ts.dt.hour * 60 + df.sched_dep_ts.dt.minute
    df["origin_hour_sched"] = df.groupby(["origin", "flight_date", "sched_hour"]).flight_id.transform("size")
    df["origin_day_sched"] = df.groupby(["origin", "flight_date"]).flight_id.transform("size")
    df["carrier_origin_day_sched"] = df.groupby(["carrier", "origin", "flight_date"]).flight_id.transform("size")
    return add_day_of_features(df)


def _window_stats(events_t, events_delay, query_t, lo_min, hi_min):
    """Sum/count of delays for events with time in [query - lo, query - hi)."""
    order = np.argsort(events_t)
    t, d = events_t[order], events_delay[order]
    csum = np.concatenate([[0.0], np.cumsum(d)])
    clate = np.concatenate([[0.0], np.cumsum(d >= 15)])
    a = np.searchsorted(t, query_t - lo_min, side="left")
    b = np.searchsorted(t, query_t - hi_min, side="left")
    n = b - a
    return n, csum[b] - csum[a], clate[b] - clate[a]


def add_day_of_features(df: pd.DataFrame) -> pd.DataFrame:
    """What an ops desk can see 60 minutes before a departure.

    Only flights that have *actually departed* more than 60 minutes before the
    target's scheduled time are used, so nothing from the future leaks in.
    """
    minutes = (df.sched_dep_ts - pd.Timestamp("2013-01-01")).dt.total_seconds().to_numpy() / 60
    actual = minutes + df.dep_delay.fillna(np.nan).to_numpy()
    departed = ~np.isnan(actual)
    day_start = (df.sched_dep_ts.dt.normalize() - pd.Timestamp("2013-01-01")).dt.total_seconds().to_numpy() / 60

    new = {c: np.full(len(df), np.nan) for c in DAY_OF}
    for keys, idx in df.groupby("origin").indices.items():
        ev = idx[departed[idx]]
        n, s, late = _window_stats(actual[ev], df.dep_delay.to_numpy()[ev], minutes[idx], 180, 60)
        with np.errstate(invalid="ignore", divide="ignore"):
            new["origin_recent_mean_delay"][idx] = np.where(n > 0, s / n, np.nan)
            new["origin_recent_late_share"][idx] = np.where(n > 0, late / n, np.nan)
        new["origin_recent_departed"][idx] = n
        # since local midnight, up to 60 min before departure
        order = np.argsort(actual[ev]); t = actual[ev][order]; d = df.dep_delay.to_numpy()[ev][order]
        csum = np.concatenate([[0.0], np.cumsum(d)])
        a = np.searchsorted(t, day_start[idx], side="left")
        b = np.searchsorted(t, minutes[idx] - 60, side="left")
        b = np.maximum(a, b)
        cnt = b - a
        with np.errstate(invalid="ignore", divide="ignore"):
            new["origin_today_mean_delay"][idx] = np.where(cnt > 0, (csum[b] - csum[a]) / cnt, np.nan)
        new["origin_today_departed"][idx] = cnt
    for keys, idx in df.groupby(["carrier", "origin"]).indices.items():
        ev = idx[departed[idx]]
        n, s, _ = _window_stats(actual[ev], df.dep_delay.to_numpy()[ev], minutes[idx], 180, 60)
        with np.errstate(invalid="ignore", divide="ignore"):
            new["carrier_origin_recent_mean_delay"][idx] = np.where(n > 0, s / n, np.nan)
    for c, v in new.items():
        df[c] = v
    return df


# --------------------------------------------------------------------------- models
def split(df):
    tr = df[df.month <= 8]
    va = df[df.month == 9]
    te = df[df.month >= 10]
    return tr, va, te


def fit_lgbm(tr, va, features):
    params = dict(objective="binary", learning_rate=0.03, num_leaves=63, min_child_samples=200,
                  feature_fraction=0.8, bagging_fraction=0.8, bagging_freq=1, lambda_l2=5.0,
                  verbose=-1, seed=7)
    def ds(d):
        x = d[features].copy()
        for c in CAT:
            if c in x:
                cats = sorted(tr[c].unique())
                x[c] = x[c].where(x[c].isin(cats)).astype(pd.CategoricalDtype(cats))
        return x
    dtr = lgb.Dataset(ds(tr), tr.disrupted.astype(int), categorical_feature=[c for c in CAT if c in features])
    dva = lgb.Dataset(ds(va), va.disrupted.astype(int), reference=dtr)
    m = lgb.train(params, dtr, num_boost_round=3000, valid_sets=[dva],
                  callbacks=[lgb.early_stopping(100, verbose=False)])
    return m, ds


def fit_logistic(tr, features):
    num = [f for f in features if f not in CAT]
    pre = ColumnTransformer([
        ("cat", OneHotEncoder(handle_unknown="ignore", min_frequency=100), [c for c in CAT if c in features]),
        ("num", make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), num),
    ])
    pipe = make_pipeline(pre, LogisticRegression(max_iter=3000))
    pipe.fit(tr[features], tr.disrupted.astype(int))
    return pipe


def historical_baseline(tr, te):
    """What a spreadsheet would do: last period's rate for the same airline, airport and hour."""
    prior = tr.disrupted.mean()
    g = tr.groupby(["carrier", "origin", "sched_hour"]).disrupted.agg(["sum", "count"])
    k = 50  # shrink small cells toward the overall rate
    rate = (g["sum"] + k * prior) / (g["count"] + k)
    key = pd.MultiIndex.from_frame(te[["carrier", "origin", "sched_hour"]])
    return rate.reindex(key).fillna(prior).to_numpy()


def metrics(y, p) -> dict:
    order = np.argsort(-p)
    top = order[: int(len(p) * 0.10)]
    capture = y[top].sum() / y.sum()
    return {
        "roc_auc": roc_auc_score(y, p), "pr_auc": average_precision_score(y, p),
        "brier": brier_score_loss(y, p), "log_loss": log_loss(y, p),
        "top10_precision": y[top].mean(), "top10_capture": capture, "top10_lift": capture / 0.10,
    }


# --------------------------------------------------------------------------- figures
def fig_capture(y, preds: dict):
    fig, ax = plt.subplots(figsize=(7.2, 4.6))
    colors = {"Historical rates (baseline)": style.INK_2, "Schedule-time model": style.BLUE_LIGHT,
              "Day-of ops model": style.BLUE}
    frac = np.linspace(0, 1, 201)
    for name, p in preds.items():
        cum = np.cumsum(y[np.argsort(-p)]) / y.sum()
        cap = np.interp(frac * len(y), np.arange(1, len(y) + 1), cum)
        ax.plot(frac, cap, color=colors[name], linewidth=2, label=name,
                linestyle="--" if "baseline" in name else "-")
    ax.plot([0, 1], [0, 1], color=style.GRID, linewidth=1.5)
    ax.text(0.62, 0.55, "random", color=style.INK_2, fontsize=9, rotation=33)
    ax.axvline(0.10, color=style.GRID, linewidth=1)
    best = preds["Day-of ops model"]
    c10 = y[np.argsort(-best)][: int(len(y) * 0.1)].sum() / y.sum()
    ax.annotate(f"Top 10% of flights flagged\ncatch {c10:.0%} of disruptions", (0.10, c10),
                xytext=(0.18, c10 - 0.12), fontsize=9.5, color=style.INK,
                arrowprops=dict(arrowstyle="-", color=style.INK_2, lw=1))
    ax.xaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    ax.set_xlabel("Share of departures flagged (riskiest first)")
    ax.set_ylabel("Share of disruptions caught")
    ax.legend(loc="lower right")
    ax.set_xlim(0, 1); ax.set_ylim(0, 1.01)
    ax.set_title("Who to watch: risk ranking on unseen months", pad=22)
    style.subtitle(ax, "Cumulative capture curve, test set Oct-Dec 2013")
    fig.savefig(FIG / "05_capture_curve.png"); plt.close(fig)


def fig_calibration(y, p):
    bins = pd.qcut(p, 10, duplicates="drop")
    t = pd.DataFrame({"y": y, "p": p, "b": bins}).groupby("b", observed=True).mean()
    fig, ax = plt.subplots(figsize=(6.2, 4.6))
    ax.plot([0, 1], [0, 1], color=style.GRID, linewidth=1.5)
    ax.plot(t.p, t.y, "o-", color=style.BLUE, markersize=7)
    ax.xaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    ax.set_xlabel("Predicted risk (decile average)"); ax.set_ylabel("Actual disruption rate")
    ax.set_xlim(0, 1); ax.set_ylim(0, 1)
    ax.set_title("Risk scores mean what they say", pad=22)
    style.subtitle(ax, "Calibration by decile, test set")
    fig.savefig(FIG / "06_calibration.png"); plt.close(fig)
    return t.reset_index(drop=True).to_dict("records")


def fig_importance(model, ds, te, features):
    sample = te.sample(min(20000, len(te)), random_state=1)
    contrib = model.predict(ds(sample), pred_contrib=True)[:, :-1]
    imp = pd.Series(np.abs(contrib).mean(0), index=features).sort_values().tail(12)
    fig, ax = plt.subplots(figsize=(7.2, 4.8))
    y = np.arange(len(imp))
    ax.barh(y, imp.values, color=style.BLUE, height=0.62)
    ax.set_yticks(y, [FEATURE_LABELS.get(f, f) for f in imp.index])
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("Mean |SHAP value| (log-odds)")
    ax.set_title("What drives the day-of risk score", pad=22)
    style.subtitle(ax, "Top 12 features by average contribution, 20k test flights")
    fig.savefig(FIG / "07_feature_importance.png"); plt.close(fig)
    return {FEATURE_LABELS.get(k, k): float(v) for k, v in imp.sort_values(ascending=False).items()}


# --------------------------------------------------------------------------- main
def main() -> None:
    style.apply()
    df = load()
    df = df.dropna(subset=["disrupted"])
    tr, va, te = split(df)
    y = te.disrupted.astype(int).to_numpy()

    feats_sched = CAT + SCHEDULE + WEATHER
    feats_dayof = feats_sched + DAY_OF

    results, preds = {}, {}
    preds["Historical rates (baseline)"] = historical_baseline(pd.concat([tr, va]), te)

    lr = fit_logistic(tr, feats_dayof)
    p_lr = lr.predict_proba(te[feats_dayof])[:, 1]

    m_s, ds_s = fit_lgbm(tr, va, feats_sched)
    preds["Schedule-time model"] = m_s.predict(ds_s(te), num_iteration=m_s.best_iteration)
    m_d, ds_d = fit_lgbm(tr, va, feats_dayof)
    preds["Day-of ops model"] = m_d.predict(ds_d(te), num_iteration=m_d.best_iteration)

    for name, p in preds.items():
        results[name] = metrics(y, p)
    results["Logistic regression (day-of features)"] = metrics(y, p_lr)
    table = pd.DataFrame(results).T
    print(table.round(3).to_string())

    fig_capture(y, preds)
    calib = fig_calibration(y, preds["Day-of ops model"])
    importance = fig_importance(m_d, ds_d, te, feats_dayof)

    out = {
        "split": {"train": "Jan-Aug 2013", "validation": "Sep 2013", "test": "Oct-Dec 2013",
                  "n_train": len(tr), "n_valid": len(va), "n_test": len(te),
                  "test_base_rate": float(y.mean())},
        "models": {k: {m: float(v) for m, v in d.items()} for k, d in results.items()},
        "best_iterations": {"schedule": m_s.best_iteration, "day_of": m_d.best_iteration},
        "calibration_deciles": calib,
        "top_features": importance,
    }
    (ROOT / "reports" / "model_metrics.json").write_text(json.dumps(out, indent=2, default=float))
    table.to_csv(ROOT / "reports" / "tables" / "model_comparison.csv")
    # Scored test set for the dashboard
    te[["flight_id", "flight_date", "sched_hour", "carrier", "origin", "dest", "disrupted"]].assign(
        risk=preds["Day-of ops model"], risk_schedule=preds["Schedule-time model"]
    ).to_parquet(ROOT / "reports" / "test_scores.parquet", index=False)
    print(json.dumps(importance, indent=1))


if __name__ == "__main__":
    main()
