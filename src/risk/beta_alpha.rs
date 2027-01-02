use crate::covariance::core::fetch_and_align_returns_with_dates;
use pgrx::prelude::*;
/// Validates two return arrays and computes the shared statistics used by
/// beta and alpha: the two means, the numerator of the covariance between
/// asset and benchmark, and the numerator of the benchmark variance.
///
/// Both numerators use the same deviations, so the sample-size factors
/// cancel when beta is computed — the result is the standard ordinary
/// least-squares slope.
fn compute_beta_alpha_stats(
    asset: &[f64],
    benchmark: &[f64],
) -> Result<(f64, f64, f64), &'static str> {
    if asset.is_empty() {
        return Err("Asset returns array cannot be empty");
    }
    if benchmark.is_empty() {
        return Err("Benchmark returns array cannot be empty");
    }
    if asset.len() != benchmark.len() {
        return Err("Asset and benchmark return arrays must have the same length");
    }
    if asset.iter().any(|&r| r.is_nan() || r.is_infinite()) {
        return Err("Asset returns array cannot contain NaN or infinite values");
    }
    if benchmark.iter().any(|&r| r.is_nan() || r.is_infinite()) {
        return Err("Benchmark returns array cannot contain NaN or infinite values");
    }

    if benchmark.iter().all(|&r| r == benchmark[0]) {
        return Err("Benchmark variance must be non-zero to compute beta");
    }
    let mean_asset = asset.iter().sum::<f64>() / asset.len() as f64;
    let mean_benchmark = benchmark.iter().sum::<f64>() / benchmark.len() as f64;

    let mut cov_num = 0.0;
    let mut var_b_num = 0.0;
    for (&a, &b) in asset.iter().zip(benchmark.iter()) {
        let da = a - mean_asset;
        let db = b - mean_benchmark;
        cov_num += da * db;
        var_b_num += db * db;
    }

    if var_b_num == 0.0 {
        return Err("Benchmark variance must be non-zero to compute beta");
    }

    let beta = cov_num / var_b_num;
    Ok((mean_asset, mean_benchmark, beta))
}

/// Standalone mathematical computation for beta vs a benchmark.
/// `beta = cov(asset, benchmark) / var(benchmark)`.
pub fn compute_beta(asset: &[f64], benchmark: &[f64]) -> Result<f64, &'static str> {
    compute_beta_alpha_stats(asset, benchmark).map(|(_, _, beta)| beta)
}

/// Standalone mathematical computation for the per-period regression
/// intercept against a benchmark.
/// `alpha = mean(asset) - beta * mean(benchmark)`. This equals Jensen's alpha
/// only when both series are excess returns over the risk-free rate.
pub fn compute_alpha(asset: &[f64], benchmark: &[f64]) -> Result<f64, &'static str> {
    compute_beta_alpha_stats(asset, benchmark)
        .map(|(mean_asset, mean_benchmark, beta)| mean_asset - beta * mean_benchmark)
}

/// Computes the beta of an asset's return series against a benchmark's
/// return series: `beta = cov(asset, benchmark) / var(benchmark)`.
/// The two arrays must have the same length and be aligned one-to-one by
/// date, and the benchmark must have non-zero variance.
#[pg_extern]
pub fn pgquant_beta(asset_returns: Vec<f64>, benchmark_returns: Vec<f64>) -> f64 {
    compute_beta(&asset_returns, &benchmark_returns).unwrap_or_else(|e| pgrx::error!("{}", e))
}

/// Computes the per-period regression intercept of an asset's return series
/// on a benchmark's return series:
/// `alpha = mean(asset) - beta * mean(benchmark)`.
/// The two arrays must have the same length and be aligned one-to-one by
/// date, and the benchmark must have non-zero variance. This equals Jensen's
/// alpha only when both series are excess returns over the risk-free rate.
#[pg_extern]
pub fn pgquant_alpha(asset_returns: Vec<f64>, benchmark_returns: Vec<f64>) -> f64 {
    compute_alpha(&asset_returns, &benchmark_returns).unwrap_or_else(|e| pgrx::error!("{}", e))
}

#[pg_extern]
pub fn pgquant_rolling_beta(
    query: &str,
    benchmark: &str,
    window: i32,
) -> Result<
    TableIterator<
        'static,
        (
            name!(symbol, String),
            name!(date, pgrx::datum::Date),
            name!(beta, f64),
        ),
    >,
    pgrx::spi::Error,
> {
    if query.trim().is_empty() {
        pgrx::error!("pgquant_rolling_beta: Query cannot be empty");
    }
    if benchmark.trim().is_empty() {
        pgrx::error!("pgquant_rolling_beta: Benchmark symbol cannot be empty");
    }
    if window < 2 {
        pgrx::error!("pgquant_rolling_beta: Window size must be greater than 1");
    }

    let Some((symbols, dates, data)) =
        fetch_and_align_returns_with_dates(query, 0, "pgquant_rolling_beta")?
    else {
        return Ok(TableIterator::new(std::iter::empty()));
    };

    let benchmark_index = symbols
        .iter()
        .position(|s| s == benchmark)
        .unwrap_or_else(|| {
            pgrx::error!("pgquant_rolling_beta: Benchmark symbol not found");
        });

    let window = window as usize;
    let num_dates = dates.len();

    if num_dates < window {
        return Ok(TableIterator::new(std::iter::empty()));
    }

    let mut rows = Vec::new();
    for (asset_index, _) in symbols.iter().enumerate() {
        if asset_index == benchmark_index {
            continue;
        }

        for start in 0..=(num_dates - window) {
            let mut asset_returns = Vec::new();
            let mut benchmark_returns = Vec::new();

            for row in start..(start + window) {
                asset_returns.push(data[(row, asset_index)]);
                benchmark_returns.push(data[(row, benchmark_index)]);
            }

            let beta = compute_beta(&asset_returns, &benchmark_returns)
                .unwrap_or_else(|e| pgrx::error!("pgquant_rolling_beta: {}", e));
            let date = dates[start + window - 1];

            rows.push((symbols[asset_index].clone(), date, beta));
        }
    }

    Ok(TableIterator::new(rows))
}

#[cfg(test)]
mod unit_tests {
    use super::*;

    #[test]
    fn test_constant_decimal_benchmark() {
        let asset = [0.01, 0.02, 0.03];
        let benchmark = [0.1, 0.1, 0.1];

        assert!(compute_beta(&asset, &benchmark).is_err());
        assert!(compute_alpha(&asset, &benchmark).is_err());
    }

    #[test]
    fn test_beta_alpha_twice_benchmark() {
        // Asset is exactly 2x the benchmark: beta must be 2.0 and alpha 0.0.
        let benchmark = vec![0.01, -0.02, 0.03];
        let asset = benchmark.iter().map(|&r| 2.0 * r).collect::<Vec<_>>();

        let beta = compute_beta(&asset, &benchmark).unwrap();
        assert!((beta - 2.0).abs() < 1e-9);

        let alpha = compute_alpha(&asset, &benchmark).unwrap();
        assert!((alpha - 0.0).abs() < 1e-9);
    }

    #[test]
    fn test_beta_alpha_hand_computed() {
        // benchmark = [0.0, 0.1], asset = [0.1, 0.3]
        // mean_benchmark = 0.05, mean_asset = 0.2
        // deviations benchmark: [-0.05, 0.05]; asset: [-0.1, 0.1]
        // cov numerator = (-0.1)(-0.05) + (0.1)(0.05) = 0.01
        // var numerator = 0.0025 + 0.0025 = 0.005
        // beta = 0.01 / 0.005 = 2.0
        // alpha = 0.2 - 2.0 * 0.05 = 0.1
        let benchmark = vec![0.0, 0.1];
        let asset = vec![0.1, 0.3];

        let beta = compute_beta(&asset, &benchmark).unwrap();
        assert!((beta - 2.0).abs() < 1e-12);

        let alpha = compute_alpha(&asset, &benchmark).unwrap();
        assert!((alpha - 0.1).abs() < 1e-12);
    }

    #[test]
    fn test_beta_alpha_validation() {
        assert!(compute_beta(&[], &[0.01]).is_err());
        assert!(compute_beta(&[0.01], &[]).is_err());
        assert!(compute_beta(&[0.01, 0.02], &[0.01]).is_err()); // length mismatch
        assert!(compute_beta(&[f64::NAN, 0.02], &[0.01, 0.02]).is_err());
        assert!(compute_beta(&[0.01, 0.02], &[f64::INFINITY, 0.02]).is_err());
        // Constant benchmark has zero variance.
        assert!(compute_beta(&[0.01, 0.02], &[0.01, 0.01]).is_err());
        assert!(compute_alpha(&[0.01, 0.02], &[0.01, 0.01]).is_err());
        // Single observation: variance is undefined.
        assert!(compute_beta(&[0.01], &[0.01]).is_err());
    }
}

#[cfg(feature = "pg_test")]
#[pg_schema]
mod tests {
    use super::*;

    #[pg_test(error = "Benchmark variance must be non-zero to compute beta")]
    fn test_pg_beta_constant_benchmark() {
        pgquant_beta(vec![0.01, 0.02, 0.03], vec![0.1, 0.1, 0.1]);
    }

    #[pg_test(error = "Benchmark variance must be non-zero to compute beta")]
    fn test_pg_alpha_constant_benchmark() {
        pgquant_alpha(vec![0.01, 0.02, 0.03], vec![0.1, 0.1, 0.1]);
    }

    #[pg_test]
    fn test_pg_beta_alpha() {
        let benchmark = vec![0.01, -0.02, 0.03];
        let asset = benchmark.iter().map(|&r| 2.0 * r).collect::<Vec<_>>();

        let beta = pgquant_beta(asset.clone(), benchmark.clone());
        assert!((beta - 2.0).abs() < 1e-9);

        let alpha = pgquant_alpha(asset, benchmark);
        assert!((alpha - 0.0).abs() < 1e-9);
    }

    #[pg_test]
    fn test_pg_rolling_beta_last_window_matches_beta() {
        Spi::run(
            r#"
        CREATE TEMP TABLE rolling_beta_test (
            symbol TEXT,
            date DATE,
            return DOUBLE PRECISION
        );

        INSERT INTO rolling_beta_test VALUES
            ('AAPL', '2026-01-01', 0.01),
            ('SPY',  '2026-01-01', 0.02),
            ('AAPL', '2026-01-02', 0.03),
            ('SPY',  '2026-01-02', 0.04),
            ('AAPL', '2026-01-03', 0.02),
            ('SPY',  '2026-01-03', 0.01),
            ('AAPL', '2026-01-04', 0.04),
            ('SPY',  '2026-01-04', 0.03)
        "#,
        )
        .unwrap();

        let query = "
        SELECT symbol, date, return
        FROM rolling_beta_test
        ORDER BY date
    ";

        let rolling_results: Vec<_> = pgquant_rolling_beta(query, "SPY", 3).unwrap().collect();

        let rolling_last_beta = rolling_results
            .iter()
            .filter(|(symbol, _, _)| symbol == "AAPL")
            .last()
            .unwrap()
            .2;

        let (symbols, dates, data) =
            fetch_and_align_returns_with_dates(query, 0, "pgquant_rolling_beta")
                .unwrap()
                .unwrap();

        let num_dates = dates.len();
        let window = 3;

        // Determine the last window.
        let start = num_dates - window;
        let end = num_dates;

        let asset_index = symbols.iter().position(|s| s == "AAPL").unwrap();
        let benchmark_index = symbols.iter().position(|s| s == "SPY").unwrap();

        let asset_returns: Vec<f64> = (start..end).map(|row| data[(row, asset_index)]).collect();

        let benchmark_returns: Vec<f64> = (start..end)
            .map(|row| data[(row, benchmark_index)])
            .collect();

        let normal_beta = pgquant_beta(asset_returns, benchmark_returns);

        assert!((rolling_last_beta - normal_beta).abs() < 1e-10);
    }

    #[pg_test]
    fn test_pg_rolling_beta_returns_empty_when_dates_less_than_window() {
        Spi::run(
            r#"
        CREATE TEMP TABLE rolling_beta_insufficient_test (
            symbol TEXT,
            date DATE,
            return DOUBLE PRECISION
        );

        INSERT INTO rolling_beta_insufficient_test VALUES
            ('AAPL', '2026-01-01', 0.01),
            ('SPY',  '2026-01-01', 0.02),
            ('AAPL', '2026-01-02', 0.03),
            ('SPY',  '2026-01-02', 0.04)
        "#,
        )
        .unwrap();

        let query = "
        SELECT symbol, date, return
        FROM rolling_beta_insufficient_test
        ORDER BY date
    ";

        let results: Vec<_> = pgquant_rolling_beta(query, "SPY", 3).unwrap().collect();

        assert!(results.is_empty());
    }

    #[pg_test(error = "pgquant_rolling_beta: Benchmark variance must be non-zero to compute beta")]
    fn test_pg_rolling_beta_zero_variance_benchmark() {
        Spi::run(
            r#"
        CREATE TEMP TABLE rolling_beta_zero_variance_test (
            symbol TEXT,
            date DATE,
            return DOUBLE PRECISION
        );

        INSERT INTO rolling_beta_zero_variance_test VALUES
            ('AAPL', '2026-01-01', 0.01),
            ('SPY',  '2026-01-01', 0.02),
            ('AAPL', '2026-01-02', 0.03),
            ('SPY',  '2026-01-02', 0.02),
            ('AAPL', '2026-01-03', 0.04),
            ('SPY',  '2026-01-03', 0.02)
        "#,
        )
        .unwrap();

        let query = "
        SELECT symbol, date, return
        FROM rolling_beta_zero_variance_test
        ORDER BY date
    ";

        let _ = pgquant_rolling_beta(query, "SPY", 3);
    }

    #[pg_test(error = "pgquant_rolling_beta: Query cannot be empty")]
    fn test_pg_rolling_beta_empty_query() {
        let _ = pgquant_rolling_beta("", "SPY", 2);
    }
    #[pg_test(error = "pgquant_rolling_beta: Benchmark symbol cannot be empty")]
    fn test_pg_rolling_beta_empty_benchmark() {
        let query =
            "SELECT 'AAPL'::TEXT AS symbol, CURRENT_DATE AS date, 0.01::DOUBLE PRECISION AS return";
        let _ = pgquant_rolling_beta(query, "", 2);
    }

    #[pg_test(error = "pgquant_rolling_beta: Window size must be greater than 1")]
    fn test_pg_rolling_beta_invalid_window() {
        let query =
            "SELECT 'AAPL'::TEXT AS symbol, CURRENT_DATE AS date, 0.01::DOUBLE PRECISION AS return";
        let _ = pgquant_rolling_beta(query, "SPY", 1);
    }

    //test alies name of function
    #[pg_test(error = "pgquant_rolling_beta: Window size must be greater than 1")]
    fn test_pgq_rolling_beta_invalid_window() {
        let query =
            "SELECT 'AAPL'::TEXT AS symbol, CURRENT_DATE AS date, 0.01::DOUBLE PRECISION AS return";
        let _ = crate::aliases::pgq_rolling_beta(query, "SPY", 1);
    }
}
