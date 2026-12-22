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
}
