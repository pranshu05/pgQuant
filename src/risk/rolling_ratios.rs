use crate::risk::ratios::compute_sharpe;
use crate::spi_helpers::fetch_timeseries;
use pgrx::prelude::*;

type RollingSharpeRow = (String, pgrx::datum::Date, f64);

fn validate_rolling_sharpe_inputs(
    window: usize,
    risk_free: f64,
    periods_per_year: i32,
) -> Result<(), &'static str> {
    if window <= 1 {
        return Err("Window size must be greater than 1");
    }

    if !risk_free.is_finite() {
        return Err("Risk-free rate must be a finite value");
    }

    if periods_per_year <= 0 {
        return Err("Periods per year must be a positive integer");
    }

    Ok(())
}

/// Computes rolling Sharpe ratios using the scalar Sharpe implementation.
/// Each result corresponds to a complete window ending at its last observation.
pub fn compute_rolling_sharpe_series(
    values: &[f64],
    window: usize,
    risk_free: f64,
    periods_per_year: i32,
) -> Result<Vec<f64>, &'static str> {
    validate_rolling_sharpe_inputs(window, risk_free, periods_per_year)?;

    if values.iter().any(|value| !value.is_finite()) {
        return Err("Returns array cannot contain NaN or infinite values");
    }

    values
        .windows(window)
        .map(|slice| compute_sharpe(slice, risk_free, periods_per_year))
        .collect()
}

fn push_symbol_rows(
    symbol: &str,
    rows: &[(pgrx::datum::Date, f64)],
    window: usize,
    risk_free: f64,
    periods_per_year: i32,
    out: &mut Vec<RollingSharpeRow>,
) -> Result<(), &'static str> {
    let values: Vec<f64> = rows.iter().map(|&(_, value)| value).collect();

    for (offset, sharpe) in
        compute_rolling_sharpe_series(&values, window, risk_free, periods_per_year)?
            .into_iter()
            .enumerate()
    {
        out.push((symbol.to_string(), rows[offset + window - 1].0, sharpe));
    }

    Ok(())
}

/// Computes rolling annualized Sharpe ratios from a query returning
/// (symbol, date, return).
///
/// Each result exactly matches the scalar Sharpe ratio applied to the
/// corresponding window. Windows end at the output date, inclusive.
/// Symbols with fewer than `window` observations produce no rows.
///
/// A window with zero standard deviation aborts the entire query,
/// matching the scalar Sharpe ratio's error behavior.
#[pg_extern]
pub fn pgquant_rolling_sharpe(
    query: &str,
    window: default!(i32, 250),
    risk_free: default!(f64, 0.0),
    periods_per_year: default!(i32, 252),
) -> Result<
    pgrx::iter::TableIterator<
        'static,
        (
            name!(symbol, String),
            name!(date, pgrx::datum::Date),
            name!(sharpe, f64),
        ),
    >,
    pgrx::spi::Error,
> {
    if window <= 1 {
        pgrx::error!("Window size must be greater than 1");
    }

    validate_rolling_sharpe_inputs(window as usize, risk_free, periods_per_year)
        .unwrap_or_else(|e| pgrx::error!("{}", e));

    let mut timeseries = fetch_timeseries(query)?;

    crate::spi_helpers::validate_unique_symbol_dates(
        timeseries.iter().map(|row| (row.0.as_str(), &row.1)),
        "pgquant_rolling_sharpe",
    );

    if timeseries.iter().any(|row| !row.2.is_finite()) {
        pgrx::error!("Returns array cannot contain NaN or infinite values");
    }

    timeseries.sort_by(|a, b| a.0.cmp(&b.0).then(a.1.cmp(&b.1)));

    let mut results: Vec<RollingSharpeRow> = Vec::new();
    let mut current_symbol: Option<String> = None;
    let mut rows: Vec<(pgrx::datum::Date, f64)> = Vec::new();

    for (symbol, date, value) in timeseries {
        pgrx::check_for_interrupts!();

        if current_symbol.as_deref() != Some(symbol.as_str()) {
            if let Some(previous) = current_symbol.take() {
                push_symbol_rows(
                    &previous,
                    &rows,
                    window as usize,
                    risk_free,
                    periods_per_year,
                    &mut results,
                )
                .unwrap_or_else(|e| pgrx::error!("{}", e));
            }

            current_symbol = Some(symbol);
            rows.clear();
        }

        rows.push((date, value));
    }

    if let Some(previous) = current_symbol {
        push_symbol_rows(
            &previous,
            &rows,
            window as usize,
            risk_free,
            periods_per_year,
            &mut results,
        )
        .unwrap_or_else(|e| pgrx::error!("{}", e));
    }

    Ok(pgrx::iter::TableIterator::new(results))
}

#[cfg(test)]
mod unit_tests {
    use super::*;

    #[test]
    fn test_rolling_sharpe_exact_scalar_equality() {
        let values = [0.02, -0.01, 0.03, 0.0, 0.04];
        let results = compute_rolling_sharpe_series(&values, 3, 0.005, 252).unwrap();

        assert_eq!(results.len(), 3);

        for (i, actual) in results.iter().enumerate() {
            assert_eq!(
                *actual,
                compute_sharpe(&values[i..i + 3], 0.005, 252).unwrap()
            );
        }
    }

    #[test]
    fn test_rolling_sharpe_short_series() {
        assert!(compute_rolling_sharpe_series(&[0.01, -0.02], 3, 0.0, 252)
            .unwrap()
            .is_empty());

        assert!(compute_rolling_sharpe_series(&[], 3, 0.0, 252)
            .unwrap()
            .is_empty());
    }

    #[test]
    fn test_rolling_sharpe_exact_boundary() {
        let values = [0.01, -0.02, 0.03];
        let results = compute_rolling_sharpe_series(&values, 3, 0.0, 252).unwrap();

        assert_eq!(results.len(), 1);
        assert_eq!(results[0], compute_sharpe(&values, 0.0, 252).unwrap());
    }

    #[test]
    fn test_rolling_sharpe_constant_window() {
        for values in [vec![0.01, 0.01, 0.01], vec![0.02, 0.01, 0.01, 0.01]] {
            assert_eq!(
                compute_rolling_sharpe_series(&values, 3, 0.0, 252).unwrap_err(),
                "Sharpe ratio is undefined: the returns have zero standard deviation"
            );
        }
    }

    #[test]
    fn test_rolling_sharpe_invalid_window() {
        for window in [0, 1] {
            assert!(compute_rolling_sharpe_series(&[0.01, -0.02], window, 0.0, 252).is_err());
        }
    }

    #[test]
    fn test_rolling_sharpe_invalid_periods() {
        for periods in [0, -1] {
            let values = [0.01, -0.02];

            assert_eq!(
                compute_rolling_sharpe_series(&values, 2, 0.0, periods).unwrap_err(),
                compute_sharpe(&values, 0.0, periods).unwrap_err()
            );
        }
    }

    #[test]
    fn test_rolling_sharpe_nonfinite_returns() {
        for value in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            for window in [2, 5] {
                assert!(compute_rolling_sharpe_series(&[0.01, value], window, 0.0, 252).is_err());
            }
        }
    }

    #[test]
    fn test_rolling_sharpe_negative_risk_free() {
        let values = [0.01, -0.02, 0.03];

        let results = compute_rolling_sharpe_series(&values, 3, -0.005, 252).unwrap();

        assert_eq!(results[0], compute_sharpe(&values, -0.005, 252).unwrap());
    }

    #[test]
    fn test_rolling_sharpe_nonfinite_risk_free() {
        for rate in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            assert!(compute_rolling_sharpe_series(&[0.01, -0.02], 2, rate, 252).is_err());
        }
    }
}

#[cfg(feature = "pg_test")]
#[pg_schema]
mod tests {
    use super::*;

    #[pg_test]
    fn test_pgquant_rolling_sharpe_multiple_symbols() {
        Spi::run(
            "CREATE TEMP TABLE test_sharpe_rets (
                symbol text,
                date date,
                ret double precision
            );

            INSERT INTO test_sharpe_rets VALUES
                ('A', '2026-01-04', 0.04),
                ('B', '2026-01-02', -0.01),
                ('A', '2026-01-01', 0.01),
                ('C', '2026-01-01', 0.02),
                ('A', '2026-01-03', -0.02),
                ('B', '2026-01-01', 0.03),
                ('A', '2026-01-02', 0.03),
                ('C', '2026-01-02', -0.01),
                ('B', '2026-01-03', 0.02);",
        )
        .unwrap();

        let query = "SELECT symbol, date, ret FROM test_sharpe_rets";

        let count = Spi::get_one::<i64>(&format!(
            "SELECT count(*) FROM pgquant_rolling_sharpe('{query}', 3, 0.005, 252)"
        ))
        .unwrap()
        .unwrap();

        assert_eq!(count, 3);

        let correct_dates = Spi::get_one::<bool>(&format!(
            "SELECT array_agg(symbol || ':' || date::text ORDER BY symbol, date)
                = ARRAY['A:2026-01-03', 'A:2026-01-04', 'B:2026-01-03']
             FROM pgquant_rolling_sharpe('{query}', 3, 0.005, 252)"
        ))
        .unwrap()
        .unwrap();

        assert!(correct_dates);

        let exact = Spi::get_one::<bool>(&format!(
            "SELECT bool_and(
                sharpe = pgquant_sharpe(
                    ARRAY(
                        SELECT ret FROM (
                            SELECT ret, date
                            FROM test_sharpe_rets t
                            WHERE t.symbol = r.symbol
                              AND t.date <= r.date
                            ORDER BY t.date DESC
                            LIMIT 3
                        ) w ORDER BY date
                    ),
                    0.005, 252
                )
            )
            FROM pgquant_rolling_sharpe('{query}', 3, 0.005, 252) r"
        ))
        .unwrap()
        .unwrap();

        assert!(exact, "Rolling Sharpe must exactly equal scalar Sharpe");

        let alias_matches = Spi::get_one::<bool>(&format!(
            "SELECT NOT EXISTS (
                (SELECT * FROM pgq_rolling_sharpe('{query}', 3, 0.005, 252)
                 EXCEPT ALL
                 SELECT * FROM pgquant_rolling_sharpe('{query}', 3, 0.005, 252))
                UNION ALL
                (SELECT * FROM pgquant_rolling_sharpe('{query}', 3, 0.005, 252)
                 EXCEPT ALL
                 SELECT * FROM pgq_rolling_sharpe('{query}', 3, 0.005, 252))
            )"
        ))
        .unwrap()
        .unwrap();

        assert!(alias_matches);
    }

    #[pg_test(error = "Window size must be greater than 1")]
    fn test_pgquant_rolling_sharpe_invalid_window() {
        let _ = pgquant_rolling_sharpe("SELECT 1", 1, 0.0, 252);
    }

    #[pg_test(error = "Periods per year must be a positive integer")]
    fn test_pgquant_rolling_sharpe_invalid_periods() {
        let _ = pgquant_rolling_sharpe("SELECT 1", 3, 0.0, 0);
    }

    #[pg_test(error = "Sharpe ratio is undefined: the returns have zero standard deviation")]
    fn test_pgquant_rolling_sharpe_constant_window() {
        let _ = pgquant_rolling_sharpe(
            "SELECT 'A'::text, DATE '2026-01-01' + i, 0.01::float8
             FROM generate_series(0, 2) AS i",
            3,
            0.0,
            252,
        );
    }

    #[pg_test(error = "Returns array cannot contain NaN or infinite values")]
    fn test_pgquant_rolling_sharpe_nonfinite_returns() {
        let _ = pgquant_rolling_sharpe(
            "SELECT 'A'::text, DATE '2026-01-01' + i,
                CASE WHEN i = 1 THEN 'NaN'::float8 ELSE 0.01::float8 END
             FROM generate_series(0, 2) AS i",
            3,
            0.0,
            252,
        );
    }

    #[pg_test(error = "pgquant_rolling_sharpe: duplicate symbol/date pair for A on 2026-01-01")]
    fn test_pgquant_rolling_sharpe_duplicate_dates() {
        let _ = pgquant_rolling_sharpe(
            "SELECT 'A'::text, DATE '2026-01-01', r::float8
             FROM (VALUES (0.01), (0.02), (0.03)) AS v(r)",
            3,
            0.0,
            252,
        );
    }
}
