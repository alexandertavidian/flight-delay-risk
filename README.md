# NYC Flight Disruption Risk

**Which departures are going to go wrong, and why?** An end-to-end analytics project on all
336,776 flights that left JFK, LaGuardia and Newark in 2013: a SQL warehouse, statistical
analysis with honest uncertainty, and a calibrated machine-learning model that ranks flights
by their risk of leaving 15+ minutes late or being cancelled.

**[Open the interactive dashboard →](https://alexandertavidian.github.io/flight-delay-risk/)** *(served by GitHub Pages from `/docs`)*

![Capture curve](reports/figures/05_capture_curve.png)

## Results at a glance

| | |
|---|---|
| Flights analyzed | **336,776** departures, 3 airports, 16 airlines, full year 2013 |
| Disruption rate | **24.1%** left 15+ min late or were cancelled (2.5% cancelled) |
| Best model, out-of-time test (Oct-Dec) | **ROC AUC 0.76**, PR AUC 0.54 vs. 0.67 / 0.33 for a historical-rates baseline |
| Business value | Flagging the riskiest **10%** of flights catches **32%** of all disruptions, a **3.2× lift** over random |
| Calibration | A flight scored at 35% risk is disrupted about 36% of the time; every decile sits on the diagonal |

## The questions and what the data says

**1. When do things go wrong?** Delays snowball. A 5 AM departure is disrupted 7% of the time;
a 9 PM departure, 40%. Confidence bands come from a day-level bootstrap, because one storm
hits every flight that day and a plain binomial interval would be far too narrow.

![By hour](reports/figures/01_disruption_by_hour.png)

**2. Is it every day, or a few bad ones?** A few bad days do a lot of the damage: the worst 10%
of days hold 22% of all disruptions. On March 8, 75% of departures were disrupted; during the
February 8-9 blizzard, more than half of flights were cancelled.

![Daily](reports/figures/02_daily_disruption.png)

**3. How much does weather matter?** With visibility under 1 mile, 42% of departures are disrupted,
almost twice the 22% rate on clear days.

![Visibility](reports/figures/03_visibility.png)

**4. Are some airlines really worse, or do they just fly harder schedules?** Raw on-time tables
punish carriers that fly late evenings out of Newark. I fit a logistic model with route, hour,
month and weekday controls and standardized every carrier to the same flight mix. US Airways
looks best on raw numbers (15.5%) but falls behind Delta once schedule is accounted for (17.5%
vs. 16.9%); Endeavor improves from 30.4% to 27.5%; Southwest gets worse (28.9% → 31.8%).

![Carriers](reports/figures/04_carrier_adjusted.png)

## The model

Two models answer two different business questions:

| Model | When it's used | Features |
|---|---|---|
| **Schedule-time** | Day before | airline, route, time of day, weekday, aircraft age and size, airport congestion from the schedule, hourly weather |
| **Day-of ops** | 1 hour before departure | everything above, plus how the airport is running right now: share of departures late and average delay in the last 1-3 hours, for the airport and for the airline |

**Out-of-time evaluation:** trained on Jan-Aug, early-stopped on September, scored once on
Oct-Dec (84,292 flights it never saw). Random splits would leak the same storm into train and test.

| Model (test set) | ROC AUC | PR AUC | Brier | Top-10% precision | Top-10% lift |
|---|---|---|---|---|---|
| Historical rates by airline × airport × hour (baseline) | 0.669 | 0.330 | 0.158 | 40.0% | 1.9× |
| Schedule-time LightGBM | 0.723 | 0.432 | 0.147 | 53.3% | 2.5× |
| Logistic regression, day-of features | 0.743 | 0.510 | 0.138 | 63.7% | 3.0× |
| **Day-of ops LightGBM** | **0.763** | **0.539** | **0.133** | **66.3%** | **3.2×** |

Test base rate: 21.0%.

<p float="left">
<img src="reports/figures/06_calibration.png" width="45%"/>
<img src="reports/figures/07_feature_importance.png" width="52%"/>
</p>

**What drives the score (SHAP):** the strongest signal is how the airport is running right now
(share of departures late in the last 1-3 hours), followed by time of day and airline. Weather
matters mostly through the airport: a storm shows up first as delays on earlier flights.

### No peeking at the future
The day-of features only use flights that had **actually departed** more than 60 minutes before
the target flight's scheduled time (`src/model.py`, `add_day_of_features`), computed with sorted
cumulative sums so they stay fast on 336k rows.

### How an ops team would use it
An airline ops desk can't watch 900 departures a day. Ranking by risk lets them focus: the top
10% of flights by score are disrupted two-thirds of the time. That's where to pre-position a spare
crew, warn connecting passengers early, or open rebooking before the queue forms.

## Limitations
- Weather is the hourly observation at the origin, standing in for a forecast. A real
  day-before model would use forecast data, so the schedule-time results are an upper bound.
- One year, three airports. Seasonality across years and other hubs is untested.
- The carrier adjustment controls for observed schedule mix only; it isn't a causal estimate
  of airline quality (fleet, hub operations and staffing are not in the data).

## Project structure
```
sql/01_staging.sql      star schema: fct_flights + carrier, airport and plane dimensions
sql/02_kpis.sql         reporting views (daily, hourly, carrier, airport, route KPIs)
src/warehouse.py        loads raw CSVs into DuckDB, builds the schema, exports KPI tables
src/analysis.py         charts, day-level bootstrap CIs, schedule-adjusted carrier rates
src/model.py            features, baseline, logistic, LightGBM, evaluation, SHAP
src/dashboard.py        interactive Plotly dashboard -> docs/index.html
src/run_all.py          runs everything end to end
reports/                figures, KPI tables, model metrics (JSON), scored test set
```

## Reproduce
```bash
pip install -r requirements.txt
python src/run_all.py        # about 90 seconds on a laptop
```

## Data
[nycflights13](https://github.com/tidyverse/nycflights13): on-time data from the US Bureau of
Transportation Statistics, hourly weather from NOAA, and FAA aircraft registry data,
released under CC0. The raw files are included in `data/raw` (flights as two Parquet files, the rest as CSV).

## Tools
Python (pandas, NumPy, scikit-learn, LightGBM, Matplotlib, Plotly), SQL (DuckDB).

---
Alexander Tavidian · [LinkedIn](https://www.linkedin.com/in/alexander-tavidian-9415a0211/)
