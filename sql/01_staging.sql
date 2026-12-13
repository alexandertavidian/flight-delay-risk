-- 01_staging.sql
-- Builds a small star schema from the raw nycflights13 tables.
-- Grain of fct_flights: one scheduled departure from JFK, LGA or EWR in 2013.

-- Weather has a handful of duplicate station-hours around the DST change; keep one.
CREATE OR REPLACE TABLE stg_weather AS
SELECT *
FROM raw_weather
QUALIFY row_number() OVER (PARTITION BY origin, year, month, day, hour ORDER BY time_hour) = 1;

CREATE OR REPLACE TABLE dim_carrier AS
SELECT carrier, name AS carrier_name FROM raw_airlines;

CREATE OR REPLACE TABLE dim_airport AS
SELECT faa AS airport, name AS airport_name, lat, lon, alt, tzone FROM raw_airports;

CREATE OR REPLACE TABLE dim_plane AS
SELECT tailnum,
       TRY_CAST(year AS INTEGER)        AS year_built,
       2013 - TRY_CAST(year AS INTEGER) AS plane_age,
       manufacturer, model, engines, TRY_CAST(seats AS INTEGER) AS seats, engine
FROM raw_planes;

CREATE OR REPLACE TABLE fct_flights AS
SELECT
    row_number() OVER (ORDER BY f.year, f.month, f.day, f.sched_dep_time, f.carrier, f.flight) AS flight_id,
    make_date(f.year, f.month, f.day)                                   AS flight_date,
    make_timestamp(f.year, f.month, f.day,
                   f.sched_dep_time // 100, f.sched_dep_time % 100, 0)  AS sched_dep_ts,
    f.month,
    isodow(make_date(f.year, f.month, f.day))                           AS dow,          -- 1 = Monday
    f.hour                                                              AS sched_hour,
    f.carrier, f.flight, f.tailnum, f.origin, f.dest, f.distance,
    f.dep_delay, f.arr_delay,
    f.dep_time IS NULL                                                  AS cancelled,
    (f.dep_time IS NULL OR f.dep_delay >= 15)                           AS disrupted,    -- target
    w.temp, w.dewp, w.humid, w.wind_speed, w.wind_gust, w.precip, w.pressure, w.visib,
    p.plane_age, p.seats
FROM raw_flights f
LEFT JOIN stg_weather w
       ON w.origin = f.origin AND w.year = f.year AND w.month = f.month
      AND w.day = f.day AND w.hour = f.hour
LEFT JOIN dim_plane p ON p.tailnum = f.tailnum;
