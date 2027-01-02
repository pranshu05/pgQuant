use crate::risk::ratios::compute_sharpe;
use crate::spi_helpers::fetch_timeseries;
use crate::volatility::rolling::RollingVolatility;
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

/// Computes rolling Sharpe ratios in O(T) time.
/// Small windows use the scalar implementation; larger windows use
/// incremental centered moments with O(window) working storage.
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

    if values.len() < window {
        return Ok(Vec::new());
    }

    // Preserve scalar rounding for small windows while keeping
    // the total computation O(T) for a fixed cutoff.
    const SCALAR_WINDOW_LIMIT: usize = 32;

    if window <= SCALAR_WINDOW_LIMIT {
        return values
            .windows(window)
            .map(|slice| compute_sharpe(slice, risk_free, periods_per_year))
            .collect();
    }

    let mut rolling = RollingVolatility::new(window);
    let mut results = Vec::with_capacity(values.len() - window + 1);
    let annualization = (periods_per_year as f64).sqrt();

    for &value in values {
        if let Some(stddev) = rolling.push(value) {
            if stddev <= 0.0 {
                return Err("Sharpe ratio is undefined: the returns have zero standard deviation");
            }

            results.push((rolling.mean() - risk_free) / stddev * annualization);
        }
    }

    Ok(results)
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
/// Each result uses the scalar Sharpe definition. Larger windows may
/// differ due to floating-point rounding.
/// Windows end at the output date, inclusive.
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

type MomentPair = (Option<f64>, Option<f64>);

type RollingMomentsRow = (String, pgrx::datum::Date, Option<f64>, Option<f64>);

/// Computes population skewness and excess kurtosis
/// for each complete rolling window.
pub fn compute_rolling_moments_series(
    values: &[f64],
    window: usize,
) -> Result<Vec<MomentPair>, &'static str> {
    if window < 4 {
        return Err("Window size must be at least 4");
    }

    if values.iter().any(|v| !v.is_finite()) {
        return Err("Returns array cannot contain NaN or infinite values");
    }

    values
        .windows(window)
        .map(|slice| {
            if slice.iter().all(|&v| v == slice[0]) {
                return Ok((None, None));
            }

            let (_, _, skew, excess) = crate::risk::statistics::compute_jarque_bera(slice)?;

            Ok((Some(skew), Some(excess)))
        })
        .collect()
}

fn push_moments_rows(
    symbol: &str,
    rows: &[(pgrx::datum::Date, f64)],
    window: usize,
    out: &mut Vec<RollingMomentsRow>,
) -> Result<(), &'static str> {
    let values: Vec<f64> = rows.iter().map(|row| row.1).collect();

    for (offset, (skew, excess)) in compute_rolling_moments_series(&values, window)?
        .into_iter()
        .enumerate()
    {
        out.push((
            symbol.to_string(),
            rows[offset + window - 1].0,
            skew,
            excess,
        ));
    }

    Ok(())
}

/// Computes rolling population skewness and excess kurtosis.
/// Constant windows return NULL for both moments.
#[allow(clippy::type_complexity)]
#[pg_extern]
pub fn pgquant_rolling_moments(
    query: &str,
    window: default!(i32, 250),
) -> Result<
    pgrx::iter::TableIterator<
        'static,
        (
            name!(symbol, String),
            name!(date, pgrx::datum::Date),
            name!(skew, Option<f64>),
            name!(excess_kurtosis, Option<f64>),
        ),
    >,
    pgrx::spi::Error,
> {
    if window < 4 {
        pgrx::error!("Window size must be at least 4");
    }

    let mut timeseries = fetch_timeseries(query)?;

    crate::spi_helpers::validate_unique_symbol_dates(
        timeseries.iter().map(|row| (row.0.as_str(), &row.1)),
        "pgquant_rolling_moments",
    );

    if timeseries.iter().any(|row| !row.2.is_finite()) {
        pgrx::error!("Returns array cannot contain NaN or infinite values");
    }

    timeseries.sort_by(|a, b| a.0.cmp(&b.0).then(a.1.cmp(&b.1)));

    let mut results = Vec::new();
    let mut current_symbol: Option<String> = None;
    let mut rows = Vec::new();

    for (symbol, date, value) in timeseries {
        pgrx::check_for_interrupts!();

        if current_symbol.as_deref() != Some(symbol.as_str()) {
            if let Some(previous) = current_symbol.take() {
                push_moments_rows(&previous, &rows, window as usize, &mut results)
                    .unwrap_or_else(|e| pgrx::error!("{}", e));
            }

            current_symbol = Some(symbol);
            rows.clear();
        }

        rows.push((date, value));
    }

    if let Some(previous) = current_symbol {
        push_moments_rows(&previous, &rows, window as usize, &mut results)
            .unwrap_or_else(|e| pgrx::error!("{}", e));
    }

    Ok(pgrx::iter::TableIterator::new(results))
}

#[cfg(test)]
mod unit_tests {
    use super::*;

    #[test]
    fn test_rolling_moments_scalar_equality() {
        let values = [0.01, -0.02, 0.03, 0.04, -0.01, 0.05];

        for window in 4..=values.len() {
            let actual = compute_rolling_moments_series(&values, window).unwrap();

            assert_eq!(actual.len(), values.len() - window + 1);

            for (i, slice) in values.windows(window).enumerate() {
                let (_, _, skew, excess) =
                    crate::risk::statistics::compute_jarque_bera(slice).unwrap();

                assert!((actual[i].0.unwrap() - skew).abs() <= 1e-12);
                assert!((actual[i].1.unwrap() - excess).abs() <= 1e-12);
            }
        }
    }

    #[test]
    fn test_rolling_moments_symmetric() {
        let values = [-1.0, 1.0, -1.0, 1.0];
        let result = compute_rolling_moments_series(&values, 4).unwrap();

        assert!(result[0].0.unwrap().abs() <= 1e-12);
        assert!((result[0].1.unwrap() + 2.0).abs() <= 1e-12);
    }

    #[test]
    fn test_rolling_moments_outlier() {
        let values = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 10.0];
        let result = compute_rolling_moments_series(&values, 8).unwrap();

        assert!(result[0].0.unwrap() > 0.0);
        assert!(result[0].1.unwrap() > 0.0);
    }

    #[test]
    fn test_rolling_moments_constant() {
        let result = compute_rolling_moments_series(&[0.01; 5], 4).unwrap();

        assert_eq!(result, vec![(None, None); 2]);
    }

    #[test]
    fn test_rolling_moments_short_series() {
        assert!(compute_rolling_moments_series(&[0.01, 0.02], 4)
            .unwrap()
            .is_empty());
    }

    #[test]
    fn test_rolling_moments_invalid_window() {
        for window in 0..4 {
            assert!(compute_rolling_moments_series(&[0.01; 5], window).is_err());
        }
    }

    #[test]
    fn test_rolling_moments_nonfinite() {
        for invalid in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            assert!(compute_rolling_moments_series(&[0.01, 0.02, 0.03, invalid], 4).is_err());
        }
    }

    #[test]
    fn test_rolling_sharpe_large_windows() {
        let values: Vec<f64> = (0..2500)
            .map(|i| 0.01 + (i as f64 * 0.13).sin() * 0.02)
            .collect();

        for window in [33, 50, 250, 500, 1000] {
            let actual = compute_rolling_sharpe_series(&values, window, 0.001, 252).unwrap();

            assert_eq!(actual.len(), values.len() - window + 1);

            for (i, slice) in values.windows(window).enumerate() {
                let expected = compute_sharpe(slice, 0.001, 252).unwrap();

                assert!(
                    (actual[i] - expected).abs() <= 1e-12 * expected.abs().max(1.0),
                    "window={}, index={}, actual={}, expected={}",
                    window,
                    i,
                    actual[i],
                    expected
                );
            }
        }
    }

    #[test]
    fn test_rolling_sharpe_large_constant_window() {
        let mut values = vec![0.01; 250];
        values.insert(0, 0.02);

        assert_eq!(
            compute_rolling_sharpe_series(&values, 250, 0.0, 252).unwrap_err(),
            "Sharpe ratio is undefined: the returns have zero standard deviation"
        );
    }

    #[test]
    fn test_rolling_sharpe_large_nonfinite_returns() {
        for invalid in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            let mut values = vec![0.01; 500];
            values[300] = invalid;

            assert_eq!(
                compute_rolling_sharpe_series(&values, 250, 0.0, 252).unwrap_err(),
                "Returns array cannot contain NaN or infinite values"
            );
        }
    }

    #[test]
    #[ignore]
    fn benchmark_rolling_sharpe_performance() {
        use std::hint::black_box;
        use std::time::Instant;

        for n in [2500, 10000, 50000] {
            let values: Vec<f64> = (0..n)
                .map(|i| 0.01 + (i as f64 * 0.13).sin() * 0.02)
                .collect();

            for window in [250, 1000] {
                let start = Instant::now();

                let scalar: Vec<f64> = values
                    .windows(window)
                    .map(|slice| compute_sharpe(slice, 0.001, 252).unwrap())
                    .collect();

                black_box(&scalar);
                let scalar_time = start.elapsed();

                let start = Instant::now();

                let rolling = compute_rolling_sharpe_series(&values, window, 0.001, 252).unwrap();

                black_box(&rolling);
                let rolling_time = start.elapsed();

                assert_eq!(scalar.len(), rolling.len());

                println!(
                    "T={}, window={}: scalar={:?}, rolling={:?}, speedup={:.2}x",
                    n,
                    window,
                    scalar_time,
                    rolling_time,
                    scalar_time.as_secs_f64() / rolling_time.as_secs_f64()
                );
            }
        }
    }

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
    fn test_pgquant_rolling_moments_sql() {
        let query = "SELECT 'A'::text, DATE '2026-01-01' + i,
            i::float8 FROM generate_series(0, 4) AS i";

        let count = Spi::get_one::<i64>(&format!(
            "SELECT count(*) FROM pgquant_rolling_moments($${query}$$, 4)"
        ))
        .unwrap()
        .unwrap();

        assert_eq!(count, 2);

        let correct = Spi::get_one::<bool>(&format!(
            "SELECT bool_and(abs(skew) <= 1e-12
                AND abs(excess_kurtosis + 1.36) <= 1e-12)
             FROM pgquant_rolling_moments($${query}$$, 4)"
        ))
        .unwrap()
        .unwrap();

        assert!(correct);

        let alias_count = Spi::get_one::<i64>(&format!(
            "SELECT count(*) FROM pgq_rolling_moments($${query}$$, 4)"
        ))
        .unwrap()
        .unwrap();

        assert_eq!(alias_count, count);
    }

    #[pg_test]
    fn test_pgquant_rolling_moments_constant() {
        let result = Spi::get_one::<bool>(
            "SELECT skew IS NULL AND excess_kurtosis IS NULL
             FROM pgquant_rolling_moments(
                $$SELECT 'A'::text, DATE '2026-01-01' + i,
                  0.01::float8 FROM generate_series(0, 3) AS i$$,
                4
             )",
        )
        .unwrap()
        .unwrap();

        assert!(result);
    }

    #[pg_test(error = "Window size must be at least 4")]
    fn test_pgquant_rolling_moments_invalid_window() {
        let _ = pgquant_rolling_moments("SELECT 1", 3);
    }

    #[pg_test(error = "Returns array cannot contain NaN or infinite values")]
    fn test_pgquant_rolling_moments_nonfinite() {
        let _ = pgquant_rolling_moments(
            "SELECT 'A'::text, DATE '2026-01-01' + i,
             CASE WHEN i = 1 THEN 'NaN'::float8 ELSE 0.01::float8 END
             FROM generate_series(0, 3) AS i",
            4,
        );
    }

    #[pg_test(error = "pgquant_rolling_moments: duplicate symbol/date pair for A on 2026-01-01")]
    fn test_pgquant_rolling_moments_duplicate_dates() {
        let _ = pgquant_rolling_moments(
            "SELECT 'A'::text, DATE '2026-01-01', i::float8
             FROM generate_series(0, 3) AS i",
            4,
        );
    }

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
