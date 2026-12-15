use pgrx::prelude::*;

/// Reads a `double precision` or `numeric` column as `f64`.
///
/// `numeric` is the natural type for prices, returns and weights in many
/// schemas, and pgrx does not convert it to `f64` implicitly. Try the `f64`
/// path first and fall back to `AnyNumeric` when the column has another type.
fn read_f64(
    row: &pgrx::spi::SpiHeapTupleData<'_>,
    ordinal: usize,
) -> Result<Option<f64>, pgrx::spi::Error> {
    match row.get::<f64>(ordinal) {
        Ok(value) => Ok(value),
        Err(_) => {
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
    }
}

/// Executes a SQL query that returns columns (symbol text, date date, value double precision or numeric).
/// Returns a vector of tuples.
pub fn fetch_timeseries(
    query: &str,
) -> Result<Vec<(String, pgrx::datum::Date, f64)>, pgrx::spi::Error> {
    Spi::connect(|client| {
        let mut results = Vec::new();
        let table = client.select(query, None, None)?;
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
            let value =
                read_f64(&row, 3)?.unwrap_or_else(|| pgrx::error!("value column cannot be null"));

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
        let table = client.select(query, None, None)?;
        for row in table {
            let symbol: String = row
                .get(1)?
                .unwrap_or_else(|| pgrx::error!("symbol column cannot be null"));
            let date: pgrx::datum::Date = row
                .get(2)?
                .unwrap_or_else(|| pgrx::error!("date column cannot be null"));
            let ret =
                read_f64(&row, 3)?.unwrap_or_else(|| pgrx::error!("return column cannot be null"));
            let b1: i32 = row
                .get(4)?
                .unwrap_or_else(|| pgrx::error!("bucket1 column cannot be null"));
            let b2: i32 = row
                .get(5)?
                .unwrap_or_else(|| pgrx::error!("bucket2 column cannot be null"));
            let weight = read_f64(&row, 6)?.unwrap_or(1.0); // Default to 1.0 if null for equal-weighting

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
}
