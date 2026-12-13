-- 02_kpis.sql
-- Reporting views that feed the README tables and the dashboard.
-- "On-time" follows the US DOT convention: departed less than 15 minutes late.

CREATE OR REPLACE VIEW kpi_overall AS
SELECT count(*)                                   AS flights,
       avg(disrupted::INT)                        AS disruption_rate,
       avg(cancelled::INT)                        AS cancellation_rate,
       avg(dep_delay) FILTER (WHERE NOT cancelled) AS avg_dep_delay_min,
       quantile_cont(dep_delay, 0.9) FILTER (WHERE NOT cancelled) AS p90_dep_delay_min
FROM fct_flights;

CREATE OR REPLACE VIEW kpi_daily AS
SELECT flight_date,
       count(*)                       AS flights,
       avg(disrupted::INT)            AS disruption_rate,
       avg(cancelled::INT)            AS cancellation_rate,
       avg(dep_delay)                 AS avg_dep_delay_min
FROM fct_flights
GROUP BY 1 ORDER BY 1;

CREATE OR REPLACE VIEW kpi_monthly AS
SELECT month, count(*) AS flights, avg(disrupted::INT) AS disruption_rate,
       avg(cancelled::INT) AS cancellation_rate
FROM fct_flights GROUP BY 1 ORDER BY 1;

CREATE OR REPLACE VIEW kpi_hour AS
SELECT sched_hour, count(*) AS flights, avg(disrupted::INT) AS disruption_rate,
       avg(dep_delay) AS avg_dep_delay_min
FROM fct_flights GROUP BY 1 ORDER BY 1;

CREATE OR REPLACE VIEW kpi_origin AS
SELECT f.origin, a.airport_name, count(*) AS flights,
       avg(disrupted::INT) AS disruption_rate, avg(cancelled::INT) AS cancellation_rate
FROM fct_flights f LEFT JOIN dim_airport a ON a.airport = f.origin
GROUP BY 1, 2 ORDER BY 3 DESC;

CREATE OR REPLACE VIEW kpi_carrier AS
SELECT f.carrier, c.carrier_name, count(*) AS flights,
       avg(disrupted::INT) AS disruption_rate,
       avg(cancelled::INT) AS cancellation_rate,
       avg(dep_delay)      AS avg_dep_delay_min
FROM fct_flights f LEFT JOIN dim_carrier c USING (carrier)
GROUP BY 1, 2 ORDER BY 3 DESC;

-- Worst routes with real volume (at least 1,000 departures in the year).
CREATE OR REPLACE VIEW kpi_route AS
SELECT origin, dest, a.airport_name AS dest_name, count(*) AS flights,
       avg(disrupted::INT) AS disruption_rate
FROM fct_flights f LEFT JOIN dim_airport a ON a.airport = f.dest
GROUP BY 1, 2, 3
HAVING count(*) >= 1000
ORDER BY disruption_rate DESC;
