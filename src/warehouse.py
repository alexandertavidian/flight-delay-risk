"""Load the raw CSVs into a local DuckDB warehouse and build the reporting layer."""
from __future__ import annotations

from pathlib import Path

import duckdb
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
DB = ROOT / "data" / "warehouse.duckdb"
TABLES = ROOT / "reports" / "tables"


def load_raw(con: duckdb.DuckDBPyConnection) -> None:
    # Flights are stored as two Parquet halves (Jan-Jun, Jul-Dec) to keep each file small.
    flights = pd.concat([pd.read_parquet(f) for f in sorted(RAW.glob("flights_2013_*.parquet"))],
                        ignore_index=True)
    con.register("flights_df", flights)
    con.execute("CREATE OR REPLACE TABLE raw_flights AS SELECT * FROM flights_df")
    for t in ["weather", "planes", "airports", "airlines"]:
        con.execute(
            f"CREATE OR REPLACE TABLE raw_{t} AS SELECT * FROM read_csv_auto(?, header=true, nullstr=['NA', ''])",
            [str(RAW / f"{t}.csv")],
        )


def build(con: duckdb.DuckDBPyConnection) -> None:
    for sql_file in sorted((ROOT / "sql").glob("*.sql")):
        con.execute(sql_file.read_text())


def export_kpis(con: duckdb.DuckDBPyConnection) -> None:
    TABLES.mkdir(parents=True, exist_ok=True)
    for view in ["kpi_overall", "kpi_daily", "kpi_monthly", "kpi_hour",
                 "kpi_origin", "kpi_carrier", "kpi_route"]:
        con.execute(f"SELECT * FROM {view}").df().to_csv(TABLES / f"{view}.csv", index=False)


def connect() -> duckdb.DuckDBPyConnection:
    return duckdb.connect(str(DB))


def main() -> None:
    con = connect()
    load_raw(con)
    build(con)
    export_kpis(con)
    n = con.execute("SELECT count(*) FROM fct_flights").fetchone()[0]
    missing_wx = con.execute("SELECT avg((visib IS NULL)::INT) FROM fct_flights").fetchone()[0]
    print(f"fct_flights: {n:,} rows; weather missing for {missing_wx:.1%} of flights")
    con.close()


if __name__ == "__main__":
    main()
