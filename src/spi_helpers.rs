use pgrx::prelude::*;
use std::collections::HashSet;

/// Finds a duplicate (symbol, date) pair regardless of input order.
pub(crate) fn find_duplicate_symbol_date<'a>(
    rows: impl IntoIterator<Item = (&'a str, &'a pgrx::datum::Date)>,
) -> Option<(&'a str, &'a pgrx::datum::Date)> {
    let mut seen = HashSet::new();

    for (symbol, date) in rows {
        if !seen.insert((symbol, date.to_pg_epoch_days())) {
            return Some((symbol, date));
        }
    }

    None
}

/// Rejects duplicate (symbol, date) pairs in panel inputs.
pub(crate) fn validate_unique_symbol_dates<'a>(
    rows: impl IntoIterator<Item = (&'a str, &'a pgrx::datum::Date)>,
    function: &str,
) {
    if let Some((symbol, date)) = find_duplicate_symbol_date(rows) {
        pgrx::error!(
            "{}: duplicate symbol/date pair for {} on {}",
            function,
            symbol,
            date
        );
    }
}

/// Returns whether a selected column has the `numeric` type.
///
/// The type is resolved once from the result-set descriptor instead of
/// probing each datum, so a `numeric` column does not pay pgrx's per-cell
/// type-mismatch error path (which formats the type name for every value).
fn is_numeric_column(
    table: &pgrx::spi::SpiTupleTable<'_>,
    ordinal: usize,
) -> Result<bool, pgrx::spi::Error> {
    let oid = table.column_type_oid(ordinal)?.value();
    let base_oid = unsafe { pgrx::pg_sys::getBaseType(oid) };
    Ok(base_oid == pgrx::pg_sys::NUMERICOID)
}

/// Reads a `numeric` column as `f64`.
///
/// `numeric` is the natural type for prices, returns and weights in many
/// schemas, and pgrx does not convert it to `f64` implicitly. Non-numeric
/// columns take the regular `row.get::<f64>` path so pgrx still reports the
/// original type-mismatch error for genuinely wrong column types.
fn read_numeric(
    row: &pgrx::spi::SpiHeapTupleData<'_>,
    ordinal: usize,
) -> Result<Option<f64>, pgrx::spi::Error> {
    let numeric: Option<pgrx::AnyNumeric> = row.get(ordinal)?;
    match numeric {
        Some(numeric) => {
            let value = f64::try_from(numeric).unwrap_or_else(|_| {
                pgrx::error!("numeric value is out of range for double precision")
            });
            Ok(Some(value))
        }
        None => Ok(None),
    }
}

/// Executes a SQL query that returns columns (symbol text, date date, value double precision or numeric).
/// Returns a vector of tuples.
pub fn fetch_timeseries(
    query: &str,
) -> Result<Vec<(String, pgrx::datum::Date, f64)>, pgrx::spi::Error> {
    Spi::connect(|client| {
        let mut results = Vec::new();
        let table = client.select(query, None, &[])?;
        let value_is_numeric = is_numeric_column(&table, 3)?;
        for row in table {
            // pgrx SPI tuples are 1-indexed. We expect:
            // 1: symbol (text)
            // 2: date (date)
            // 3: value (double precision or numeric)
            let symbol: String = row
                .get(1)?
                .unwrap_or_else(|| pgrx::error!("symbol column cannot be null"));
            let date: pgrx::datum::Date = row
                .get(2)?
                .unwrap_or_else(|| pgrx::error!("date column cannot be null"));
            let value = if value_is_numeric {
                read_numeric(&row, 3)?
            } else {
                row.get::<f64>(3)?
            }
            .unwrap_or_else(|| pgrx::error!("value column cannot be null"));

            results.push((symbol, date, value));
        }
        Ok(results)
    })
}

/// Represents a single row in a factor panel: (symbol, date, return, bucket1, bucket2, weight).
pub type FactorPanelRow = (String, pgrx::datum::Date, f64, i32, i32, f64);

/// Executes a SQL query that returns columns (symbol text, date date, ret double precision or numeric, bucket1 integer, bucket2 integer, weight double precision or numeric).
/// Returns a vector of tuples.
pub fn fetch_factor_panel(query: &str) -> Result<Vec<FactorPanelRow>, pgrx::spi::Error> {
    Spi::connect(|client| {
        let mut results = Vec::new();
        let table = client.select(query, None, &[])?;
        let ret_is_numeric = is_numeric_column(&table, 3)?;
        let weight_is_numeric = is_numeric_column(&table, 6)?;
        for row in table {
            let symbol: String = row
                .get(1)?
                .unwrap_or_else(|| pgrx::error!("symbol column cannot be null"));
            let date: pgrx::datum::Date = row
                .get(2)?
                .unwrap_or_else(|| pgrx::error!("date column cannot be null"));
            let ret = if ret_is_numeric {
                read_numeric(&row, 3)?
            } else {
                row.get::<f64>(3)?
            }
            .unwrap_or_else(|| pgrx::error!("return column cannot be null"));
            let b1: i32 = row
                .get(4)?
                .unwrap_or_else(|| pgrx::error!("bucket1 column cannot be null"));
            let b2: i32 = row
                .get(5)?
                .unwrap_or_else(|| pgrx::error!("bucket2 column cannot be null"));
            let weight = if weight_is_numeric {
                read_numeric(&row, 6)?
            } else {
                row.get::<f64>(6)?
            }
            .unwrap_or_else(|| pgrx::error!("weight column cannot be null"));

            results.push((symbol, date, ret, b1, b2, weight));
        }
        Ok(results)
    })
}

#[cfg(feature = "pg_test")]
#[pg_schema]
mod tests {
    use super::{fetch_factor_panel, fetch_timeseries};
    use pgrx::prelude::*;

    #[pg_test]
    fn test_fetch_timeseries_numeric_domain() {
        Spi::run("CREATE DOMAIN pg_temp.test_px AS numeric(20,6);").unwrap();

        Spi::run(
            "CREATE TEMP TABLE test_prices_domain
             (symbol text, date date, price pg_temp.test_px);",
        )
        .unwrap();

        Spi::run(
            "INSERT INTO test_prices_domain VALUES
                ('AAPL', '2026-01-01', 150.50),
                ('MSFT', '2026-01-01', 300.00);",
        )
        .unwrap();

        let query = "SELECT symbol, date, price FROM test_prices_domain ORDER BY symbol";
        let results = fetch_timeseries(query).expect("Failed to fetch numeric domain timeseries");

        assert_eq!(results.len(), 2);
        assert_eq!(results[0].0, "AAPL");
        assert_eq!(results[0].2, 150.5);
        assert_eq!(results[1].0, "MSFT");
        assert_eq!(results[1].2, 300.0);
    }

    #[pg_test]
    fn test_fetch_factor_panel_numeric_domain() {
        Spi::run("CREATE DOMAIN pg_temp.test_panel_value AS numeric(20,6);").unwrap();

        Spi::run(
            "CREATE TEMP TABLE test_panel_domain
             (symbol text, date date,
              ret pg_temp.test_panel_value,
              bucket1 int, bucket2 int,
              weight pg_temp.test_panel_value);",
        )
        .unwrap();

        Spi::run(
            "INSERT INTO test_panel_domain VALUES
                ('A', '2026-01-01', 0.125, 1, 2, 2.5);",
        )
        .unwrap();

        let query = "SELECT symbol, date, ret, bucket1, bucket2, weight FROM test_panel_domain";
        let results =
            fetch_factor_panel(query).expect("Failed to fetch numeric domain factor panel");

        assert_eq!(results.len(), 1);
        assert_eq!(results[0].0, "A");
        assert_eq!(results[0].2, 0.125);
        assert_eq!(results[0].3, 1);
        assert_eq!(results[0].4, 2);
        assert_eq!(results[0].5, 2.5);
    }

    #[pg_test]
    fn test_fetch_timeseries() {
        // Create a temporary table for testing
        Spi::run("CREATE TEMP TABLE test_prices (symbol text, date date, price double precision);")
            .unwrap();
        Spi::run("INSERT INTO test_prices VALUES ('AAPL', '2026-10-01', 150.5), ('MSFT', '2026-10-01', 300.0);").unwrap();

        let query = "SELECT symbol, date, price FROM test_prices ORDER BY symbol;";
        let results = fetch_timeseries(query).expect("Failed to fetch timeseries");

        assert_eq!(results.len(), 2);
        assert_eq!(results[0].0, "AAPL");
        assert_eq!(results[0].2, 150.5);
        assert_eq!(results[1].0, "MSFT");
        assert_eq!(results[1].2, 300.0);
    }

    #[pg_test]
    fn test_fetch_timeseries_numeric() {
        Spi::run("CREATE TEMP TABLE test_prices_numeric (symbol text, date date, price numeric);")
            .unwrap();
        Spi::run(
            "INSERT INTO test_prices_numeric VALUES
                ('AAPL', '2026-10-01', 150.50),
                ('MSFT', '2026-10-01', 300.00);",
        )
        .unwrap();

        let query = "SELECT symbol, date, price FROM test_prices_numeric ORDER BY symbol;";
        let results = fetch_timeseries(query).expect("Failed to fetch numeric timeseries");

        assert_eq!(results.len(), 2);
        assert_eq!(results[0].2, 150.5);
        assert_eq!(results[1].2, 300.0);
    }

    #[pg_test]
    fn test_fetch_factor_panel_numeric() {
        Spi::run(
            "CREATE TEMP TABLE test_panel_numeric
                 (symbol text, date date, ret numeric, bucket1 int, bucket2 int, weight numeric);",
        )
        .unwrap();
        Spi::run(
            "INSERT INTO test_panel_numeric VALUES
                ('A', '2026-01-01', 0.125, 1, 2, 2.5);",
        )
        .unwrap();

        let query = "SELECT symbol, date, ret, bucket1, bucket2, weight FROM test_panel_numeric";
        let results = fetch_factor_panel(query).expect("Failed to fetch numeric factor panel");

        assert_eq!(results.len(), 1);
        assert_eq!(results[0].0, "A");
        assert_eq!(results[0].2, 0.125);
        assert_eq!(results[0].3, 1);
        assert_eq!(results[0].4, 2);
        assert_eq!(results[0].5, 2.5);
    }

    #[pg_test(error = "weight column cannot be null")]
    fn test_fetch_factor_panel_numeric_ret_null_weight() {
        Spi::run(
            "CREATE TEMP TABLE test_panel_mixed
             (symbol text, date date, ret numeric,
              bucket1 int, bucket2 int, weight double precision);",
        )
        .unwrap();

        Spi::run(
            "INSERT INTO test_panel_mixed VALUES
            ('A', '2026-01-01', 0.25, 1, 2, NULL);",
        )
        .unwrap();

        let query = "SELECT symbol, date, ret, bucket1, bucket2, weight FROM test_panel_mixed";
        let _ = fetch_factor_panel(query);
    }

    #[pg_test(error = "weight column cannot be null")]
    fn test_fetch_factor_panel_null_numeric_weight() {
        Spi::run(
            "CREATE TEMP TABLE test_panel_null_numeric
                 (symbol text, date date, ret double precision,
                  bucket1 int, bucket2 int, weight numeric);",
        )
        .unwrap();

        Spi::run(
            "INSERT INTO test_panel_null_numeric VALUES
                ('A', '2026-01-01', 0.25, 1, 2, NULL);",
        )
        .unwrap();

        let query =
            "SELECT symbol, date, ret, bucket1, bucket2, weight FROM test_panel_null_numeric";
        let _ = fetch_factor_panel(query);
    }

    #[pg_test]
    fn test_fetch_timeseries_wrong_type_names_f64() {
        // A genuinely wrong column type should keep pgrx's original error
        // naming f64, not the numeric fallback.
        Spi::run("CREATE TEMP TABLE test_prices_text (symbol text, date date, price text);")
            .unwrap();
        Spi::run("INSERT INTO test_prices_text VALUES ('AAPL', '2026-10-01', '150.5');").unwrap();

        let query = "SELECT symbol, date, price FROM test_prices_text";
        let err = fetch_timeseries(query).expect_err("text price column must be rejected");
        let msg = format!("{}", err);
        assert!(
            msg.contains("f64") && !msg.contains("AnyNumeric"),
            "unexpected error: {}",
            msg
        );
    }
}
