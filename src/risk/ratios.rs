use pgrx::prelude::*;
use statrs::distribution::{ContinuousCDF, Normal};

/// Shared validation for the performance ratios: at least two finite
/// observations, a finite per-period risk-free rate, and a positive
/// annualization factor.
pub(crate) fn validate_ratio_inputs(
    returns: &[f64],
    risk_free: f64,
    periods_per_year: i32,
) -> Result<(), &'static str> {
    if returns.is_empty() {
        return Err("Returns array cannot be empty");
    }
    if returns.len() < 2 {
        return Err("Returns array must contain at least 2 observations");
    }
    if returns.iter().any(|&r| r.is_nan() || r.is_infinite()) {
        return Err("Returns array cannot contain NaN or infinite values");
    }
    if risk_free.is_nan() || risk_free.is_infinite() {
        return Err("Risk-free rate must be a finite value");
    }
    if periods_per_year <= 0 {
        return Err("Periods per year must be a positive integer");
    }
    Ok(())
}

/// Mean and sum of squared deviations, accumulated with Welford's algorithm.
///
/// A naive `sum / n` leaves rounding dust in the mean of a long constant
/// series (for example 0.001 repeated 1,000 times gives a mean of
/// 0.0010000000000000007), which turns its "zero" standard deviation into a
/// tiny positive number. Welford's update keeps `m2` at exactly zero for any
/// constant series.
pub(crate) fn mean_and_m2(returns: &[f64]) -> (f64, f64) {
    let mut mean = 0.0;
    let mut m2 = 0.0;
    for (index, &value) in returns.iter().enumerate() {
        let count = (index + 1) as f64;
        let delta = value - mean;
        mean += delta / count;
        let delta_after = value - mean;
        m2 += delta * delta_after;
    }
    (mean, m2)
}

/// Shared validation for the benchmark-relative ratios: nonempty, equal-length
/// finite arrays of at least two observations, and a positive annualization
/// factor.
fn validate_tracking_inputs(
    asset: &[f64],
    benchmark: &[f64],
    periods_per_year: i32,
) -> Result<(), &'static str> {
    if asset.is_empty() {
        return Err("Asset returns array cannot be empty");
    }
    if benchmark.is_empty() {
        return Err("Benchmark returns array cannot be empty");
    }
    if asset.len() != benchmark.len() {
        return Err("Asset and benchmark return arrays must have the same length");
    }
    if asset.len() < 2 {
        return Err("Asset and benchmark return arrays must contain at least 2 observations");
    }
    if asset.iter().any(|&r| r.is_nan() || r.is_infinite()) {
        return Err("Asset returns array cannot contain NaN or infinite values");
    }
    if benchmark.iter().any(|&r| r.is_nan() || r.is_infinite()) {
        return Err("Benchmark returns array cannot contain NaN or infinite values");
    }
    if periods_per_year <= 0 {
        return Err("Periods per year must be a positive integer");
    }
    Ok(())
}

/// Mean and Welford sum of squared deviations of the paired excess returns
/// `asset - benchmark`.
fn excess_mean_and_m2(asset: &[f64], benchmark: &[f64]) -> (f64, f64) {
    let mut mean = 0.0;
    let mut m2 = 0.0;
    for (index, (&a, &b)) in asset.iter().zip(benchmark.iter()).enumerate() {
        let value = a - b;
        let count = (index + 1) as f64;
        let delta = value - mean;
        mean += delta / count;
        let delta_after = value - mean;
        m2 += delta * delta_after;
    }
    (mean, m2)
}

/// Detects a constant excess series even when subtracting independently
/// rounded inputs leaves a few ulps of variation (for example, `0.03 - 0.02`
/// and `0.04 - 0.03` differ by one ulp in binary floating point). The
/// tolerance is bounded by the rounding error of the input subtraction.
fn excess_is_constant(asset: &[f64], benchmark: &[f64]) -> bool {
    let Some((&first_a, &first_b)) = asset.iter().zip(benchmark.iter()).next() else {
        return true;
    };
    let first = first_a - first_b;
    asset.iter().zip(benchmark.iter()).all(|(&a, &b)| {
        let excess = a - b;
        let tolerance = 4.0 * f64::EPSILON * (a.abs() + b.abs() + excess.abs());
        (excess - first).abs() <= tolerance
    })
}

/// Standalone mathematical computation for the annualized Sharpe ratio.
/// `(mean(r) - risk_free) / stddev_samp(r) * sqrt(periods_per_year)`.
///
/// The standard deviation is the sample one (`n - 1`), the same definition as
/// PostgreSQL's `stddev_samp`; Welford's algorithm accumulates it independently
/// so the two agree up to floating-point rounding. A constant series has
/// exactly zero dispersion.
pub fn compute_sharpe(
    returns: &[f64],
    risk_free: f64,
    periods_per_year: i32,
) -> Result<f64, &'static str> {
    validate_ratio_inputs(returns, risk_free, periods_per_year)?;

    let (mean_return, sum_squared_dev) = mean_and_m2(returns);
    let n = returns.len() as f64;
    let stddev = (sum_squared_dev / (n - 1.0)).sqrt();

    if stddev <= 0.0 {
        return Err("Sharpe ratio is undefined: the returns have zero standard deviation");
    }

    Ok((mean_return - risk_free) / stddev * (periods_per_year as f64).sqrt())
}

/// Computes the probability that the true per-period Sharpe ratio
/// exceeds the supplied per-period benchmark, assuming zero risk-free rate.
///
/// Uses sample standard deviation for Sharpe and standardized central
/// moments for skewness and raw (non-excess) kurtosis.
pub fn compute_probabilistic_sharpe(
    returns: &[f64],
    benchmark_sharpe: f64,
) -> Result<f64, &'static str> {
    validate_ratio_inputs(returns, 0.0, 1)?;

    if !benchmark_sharpe.is_finite() {
        return Err("Benchmark Sharpe ratio must be finite");
    }

    let n = returns.len() as f64;
    let (mean, m2) = mean_and_m2(returns);

    if m2 <= 0.0 {
        return Err(
            "Probabilistic Sharpe ratio is undefined: the returns have zero standard deviation",
        );
    }

    if !mean.is_finite() || !m2.is_finite() {
        return Err("Probabilistic Sharpe ratio is undefined: non-finite return moments");
    }

    let sample_stddev = (m2 / (n - 1.0)).sqrt();
    let population_stddev = (m2 / n).sqrt();
    let sharpe = mean / sample_stddev;

    let mut skewness = 0.0;
    let mut kurtosis = 0.0;

    for &value in returns {
        let z = (value - mean) / population_stddev;
        skewness += z.powi(3);
        kurtosis += z.powi(4);
    }

    skewness /= n;
    kurtosis /= n;

    let denominator_squared = 1.0 - skewness * sharpe + (kurtosis - 1.0) * sharpe.powi(2) / 4.0;

    // Account for cancellation when the denominator is numerically zero.
    let tolerance = 16.0
        * f64::EPSILON
        * (1.0 + (skewness * sharpe).abs() + ((kurtosis - 1.0) * sharpe.powi(2) / 4.0).abs());

    if !denominator_squared.is_finite() || denominator_squared <= tolerance {
        return Err(
            "Probabilistic Sharpe ratio is undefined: denominator must be finite and positive",
        );
    }

    let statistic = (sharpe - benchmark_sharpe) * (n - 1.0).sqrt() / denominator_squared.sqrt();

    if statistic.is_nan() {
        return Err("Probabilistic Sharpe ratio is undefined: invalid test statistic");
    }

    let normal = Normal::new(0.0, 1.0).expect("standard normal parameters are valid");

    Ok(normal.cdf(statistic))
}

/// Returns the probabilistic Sharpe ratio as a probability in [0, 1].
/// Both Sharpe ratios are per-period, without annualization.
#[pg_extern]
pub fn pgquant_probabilistic_sharpe(
    returns: Vec<f64>,
    benchmark_sharpe: default!(f64, 0.0),
) -> f64 {
    compute_probabilistic_sharpe(&returns, benchmark_sharpe)
        .unwrap_or_else(|e| pgrx::error!("{}", e))
}

/// Standalone mathematical computation for the annualized Sortino ratio.
/// `(mean(r) - risk_free) / downside_dev * sqrt(periods_per_year)`, where
/// `downside_dev = sqrt(mean(min(r - risk_free, 0)^2))`.
///
/// The downside deviation averages over *all* observations (divide by `n`)
/// and only counts shortfalls below the per-period risk-free rate, so it is
/// not the same dispersion measure as the Sharpe denominator.
pub fn compute_sortino(
    returns: &[f64],
    risk_free: f64,
    periods_per_year: i32,
) -> Result<f64, &'static str> {
    validate_ratio_inputs(returns, risk_free, periods_per_year)?;

    let (mean_return, _) = mean_and_m2(returns);
    let n = returns.len() as f64;
    let sum_squared_shortfall = returns
        .iter()
        .map(|&r| (r - risk_free).min(0.0).powi(2))
        .sum::<f64>();
    let downside_dev = (sum_squared_shortfall / n).sqrt();

    if downside_dev <= 0.0 {
        return Err("Sortino ratio is undefined: no return falls below the risk-free rate");
    }

    Ok((mean_return - risk_free) / downside_dev * (periods_per_year as f64).sqrt())
}

/// Computes the annualized Sharpe ratio of a return series:
/// `(mean(returns) - risk_free) / stddev_samp(returns) * sqrt(periods_per_year)`.
/// `risk_free` is a per-period rate on the same scale as the returns (daily,
/// for daily data). `periods_per_year` annualizes the ratio (252 for daily
/// equity data).
#[pg_extern]
pub fn pgquant_sharpe(returns: Vec<f64>, risk_free: f64, periods_per_year: i32) -> f64 {
    compute_sharpe(&returns, risk_free, periods_per_year).unwrap_or_else(|e| pgrx::error!("{}", e))
}

/// Computes the annualized Sortino ratio of a return series:
/// `(mean(returns) - risk_free) / downside_dev * sqrt(periods_per_year)`, where
/// `downside_dev = sqrt(mean(min(returns - risk_free, 0)^2))` over all
/// observations. `risk_free` is a per-period rate on the same scale as the
/// returns, and `periods_per_year` annualizes the ratio.
#[pg_extern]
pub fn pgquant_sortino(returns: Vec<f64>, risk_free: f64, periods_per_year: i32) -> f64 {
    compute_sortino(&returns, risk_free, periods_per_year).unwrap_or_else(|e| pgrx::error!("{}", e))
}

/// Validates a return series for the Calmar ratio: at least two finite
/// observations, no return below `-1.0` (the wealth index would go negative),
/// and a positive annualization factor.
fn validate_calmar_inputs(returns: &[f64], periods_per_year: i32) -> Result<(), &'static str> {
    if returns.is_empty() {
        return Err("Returns array cannot be empty");
    }
    if returns.len() < 2 {
        return Err("Returns array must contain at least 2 observations");
    }
    if returns.iter().any(|&r| r.is_nan() || r.is_infinite()) {
        return Err("Returns array cannot contain NaN or infinite values");
    }
    if returns.iter().any(|&r| r < -1.0) {
        return Err("Returns must be >= -1.0 (a loss of more than 100% is not possible)");
    }
    if periods_per_year <= 0 {
        return Err("Periods per year must be a positive integer");
    }
    Ok(())
}

/// Standalone mathematical computation for the Calmar ratio: the annualized
/// return divided by the maximum drawdown of the same wealth index.
/// `annualized = W_n^(periods_per_year / n) - 1` with `W_i = W_{i-1}(1 + r_i)`,
/// and the denominator is the same `max_i (1 - W_i / peak_i)` that
/// `pgquant_max_drawdown` returns.
pub fn compute_calmar(returns: &[f64], periods_per_year: i32) -> Result<f64, &'static str> {
    validate_calmar_inputs(returns, periods_per_year)?;

    let mut wealth = 1.0_f64;
    for &r in returns {
        wealth *= 1.0 + r;
    }
    if !wealth.is_finite() {
        return Err("Wealth index overflowed while annualizing the return");
    }

    let periods = returns.len() as f64;
    let annualized_return = wealth.powf(periods_per_year as f64 / periods) - 1.0;
    if !annualized_return.is_finite() {
        return Err(
            "Annualized return overflowed: the wealth index or periods_per_year is too large \
             for this series",
        );
    }

    let max_drawdown = crate::risk::drawdown::compute_max_drawdown(returns)?;
    if max_drawdown <= 0.0 {
        return Err("Calmar ratio is undefined: the return series has no drawdown");
    }

    Ok(annualized_return / max_drawdown)
}

/// Computes the Calmar ratio of a return series: the annualized (geometric)
/// return divided by the maximum drawdown of the same wealth index.
/// `periods_per_year` annualizes the return (252 for daily equity data).
/// There is no risk-free-rate parameter; the ratio uses total return, as in
/// the classic definition.
#[pg_extern]
pub fn pgquant_calmar(returns: Vec<f64>, periods_per_year: i32) -> f64 {
    compute_calmar(&returns, periods_per_year).unwrap_or_else(|e| pgrx::error!("{}", e))
}

/// Standalone mathematical computation for annualized tracking error:
/// `stddev_samp(asset - benchmark) * sqrt(periods_per_year)`.
pub fn compute_tracking_error(
    asset: &[f64],
    benchmark: &[f64],
    periods_per_year: i32,
) -> Result<f64, &'static str> {
    validate_tracking_inputs(asset, benchmark, periods_per_year)?;

    let (_, sum_squared_dev) = excess_mean_and_m2(asset, benchmark);
    let n = asset.len() as f64;
    let stddev = (sum_squared_dev / (n - 1.0)).sqrt();

    if excess_is_constant(asset, benchmark) || stddev <= 0.0 {
        return Err("Tracking error is undefined: the excess returns have zero standard deviation");
    }

    Ok(stddev * (periods_per_year as f64).sqrt())
}

/// Standalone mathematical computation for the annualized information ratio:
/// `mean(asset - benchmark) / stddev_samp(asset - benchmark) * sqrt(periods_per_year)`.
pub fn compute_information_ratio(
    asset: &[f64],
    benchmark: &[f64],
    periods_per_year: i32,
) -> Result<f64, &'static str> {
    validate_tracking_inputs(asset, benchmark, periods_per_year)?;

    let (mean_excess, sum_squared_dev) = excess_mean_and_m2(asset, benchmark);
    let n = asset.len() as f64;
    let stddev = (sum_squared_dev / (n - 1.0)).sqrt();

    if excess_is_constant(asset, benchmark) || stddev <= 0.0 {
        return Err(
            "Information ratio is undefined: the excess returns have zero standard deviation",
        );
    }

    Ok(mean_excess / stddev * (periods_per_year as f64).sqrt())
}

/// Computes the annualized tracking error of an asset's return series against
/// a benchmark: `stddev_samp(asset - benchmark) * sqrt(periods_per_year)`.
/// The arrays must be aligned one-to-one by date, have the same length and
/// contain at least two finite observations.
#[pg_extern]
pub fn pgquant_tracking_error(
    asset_returns: Vec<f64>,
    benchmark_returns: Vec<f64>,
    periods_per_year: default!(i32, 252),
) -> f64 {
    compute_tracking_error(&asset_returns, &benchmark_returns, periods_per_year)
        .unwrap_or_else(|e| pgrx::error!("{}", e))
}

/// Computes the annualized information ratio of an asset's return series
/// against a benchmark:
/// `mean(asset - benchmark) / stddev_samp(asset - benchmark) * sqrt(periods_per_year)`.
/// The arrays must be aligned one-to-one by date, have the same length and
/// contain at least two finite observations.
#[pg_extern]
pub fn pgquant_information_ratio(
    asset_returns: Vec<f64>,
    benchmark_returns: Vec<f64>,
    periods_per_year: default!(i32, 252),
) -> f64 {
    compute_information_ratio(&asset_returns, &benchmark_returns, periods_per_year)
        .unwrap_or_else(|e| pgrx::error!("{}", e))
}

#[cfg(test)]
mod unit_tests {
    use super::*;

    // Worked example used by every hand-computed test below.
    //   returns = [0.02, -0.01, 0.03, 0.00], risk_free = 0.005
    //   mean = 0.01, so the excess return is 0.005
    //   deviations from the mean: 0.01, -0.02, 0.02, -0.01
    //   sum of squares = 1e-4 + 4e-4 + 4e-4 + 1e-4 = 1.0e-3
    //   sample variance = 1.0e-3 / 3, sample stddev = 0.018257418583505537
    //   Sharpe (252 periods) = 0.005 / 0.018257418583505537 * sqrt(252)
    //                        = 4.3474130238568325
    fn worked_example() -> Vec<f64> {
        vec![0.02, -0.01, 0.03, 0.0]
    }

    #[test]
    fn test_probabilistic_sharpe_degenerate_denominator() {
        // A negatively skewed two-point distribution whose
        // theoretical denominator is zero.
        let shift = -4.0 * 5.0_f64.sqrt() / 3.0;
        let returns = [
            shift - 4.0,
            shift + 1.0,
            shift + 1.0,
            shift + 1.0,
            shift + 1.0,
        ];

        assert_eq!(
            compute_probabilistic_sharpe(&returns, 0.0).unwrap_err(),
            "Probabilistic Sharpe ratio is undefined: denominator must be finite and positive"
        );
    }

    #[test]
    fn test_probabilistic_sharpe_hand_computed() {
        // Mean = 0.01, sample variance = 0.001 / 3.
        // Sharpe = sqrt(0.3), skewness = 0,
        // raw kurtosis = 1.36.
        let result = compute_probabilistic_sharpe(&[0.02, -0.01, 0.03, 0.0], 0.0).unwrap();

        assert!((result - 0.8253967984076991).abs() < 1e-10);
    }

    #[test]
    fn test_probabilistic_sharpe_benchmark_monotonicity() {
        let returns = worked_example();

        let low = compute_probabilistic_sharpe(&returns, -0.5).unwrap();
        let middle = compute_probabilistic_sharpe(&returns, 0.0).unwrap();
        let high = compute_probabilistic_sharpe(&returns, 0.5).unwrap();
        let extreme = compute_probabilistic_sharpe(&returns, 100.0).unwrap();

        assert!(low > middle);
        assert!(middle > high);
        assert!(extreme < 1e-10);
    }

    #[test]
    fn test_probabilistic_sharpe_equal_benchmark() {
        let returns = worked_example();
        let sharpe = compute_sharpe(&returns, 0.0, 1).unwrap();
        let probability = compute_probabilistic_sharpe(&returns, sharpe).unwrap();

        assert!((probability - 0.5).abs() < 1e-12);
    }

    #[test]
    fn test_probabilistic_sharpe_sample_size() {
        let short = vec![0.02, -0.01, 0.03, 0.0];
        let mut long = short.repeat(20);

        // Adjust the mean to preserve the sample Sharpe.
        let target = compute_sharpe(&short, 0.0, 1).unwrap();
        let (mean, m2) = mean_and_m2(&long);
        let stddev = (m2 / (long.len() as f64 - 1.0)).sqrt();
        let shift = target * stddev - mean;

        for value in &mut long {
            *value += shift;
        }

        let long_sharpe = compute_sharpe(&long, 0.0, 1).unwrap();
        assert!((target - long_sharpe).abs() < 1e-12);

        let p_short = compute_probabilistic_sharpe(&short, 0.0).unwrap();
        let p_long = compute_probabilistic_sharpe(&long, 0.0).unwrap();

        assert!(p_long > p_short);
    }

    #[test]
    fn test_probabilistic_sharpe_invalid_inputs() {
        assert!(compute_probabilistic_sharpe(&[], 0.0).is_err());
        assert!(compute_probabilistic_sharpe(&[0.01], 0.0).is_err());
        assert!(compute_probabilistic_sharpe(&[0.01; 10], 0.0).is_err());
        assert!(compute_probabilistic_sharpe(&[0.01, f64::NAN], 0.0).is_err());
        assert!(compute_probabilistic_sharpe(&[0.01, f64::INFINITY], 0.0).is_err());
        assert!(compute_probabilistic_sharpe(&[0.01, 0.02], f64::NAN).is_err());
        assert!(compute_probabilistic_sharpe(&[0.01, 0.02], f64::INFINITY).is_err());
    }

    #[test]
    fn test_sharpe_hand_computed() {
        let sharpe = compute_sharpe(&worked_example(), 0.005, 252).unwrap();
        assert!((sharpe - 4.3474130238568325).abs() < 1e-12);
    }

    #[test]
    fn test_sharpe_uses_sample_stddev() {
        // With periods_per_year = 1 there is no annualization, so the ratio is
        // (mean - risk_free) / stddev_samp = 0.005 / 0.018257418583505537
        //                                   = 0.2738612787525831,
        // exactly (mean - risk_free) / stddev_samp in plain SQL.
        let sharpe = compute_sharpe(&worked_example(), 0.005, 1).unwrap();
        assert!((sharpe - 0.2738612787525831).abs() < 1e-12);
    }

    #[test]
    fn test_sortino_hand_computed() {
        // Same data. Shortfalls below risk_free = 0.005:
        //   r - risk_free = [0.015, -0.015, 0.025, -0.005]
        //   min(r - risk_free, 0)^2 = [0, 2.25e-4, 0, 2.5e-5], sum = 2.5e-4
        //   downside_dev = sqrt(2.5e-4 / 4) = 0.007905694150420948
        //   Sortino (252) = 0.005 / 0.007905694150420948 * sqrt(252)
        //                 = 10.039920318408907
        let sortino = compute_sortino(&worked_example(), 0.005, 252).unwrap();
        assert!((sortino - 10.039920318408907).abs() < 1e-12);
    }

    #[test]
    fn test_annualization_factor_scales_by_sqrt() {
        for ppy in [1, 12, 52, 252] {
            let sharpe = compute_sharpe(&worked_example(), 0.005, ppy).unwrap();
            let expected = 0.2738612787525831 * (ppy as f64).sqrt();
            assert!((sharpe - expected).abs() < 1e-12);

            let sortino = compute_sortino(&worked_example(), 0.005, ppy).unwrap();
            let expected = 0.6324555320336759 * (ppy as f64).sqrt();
            assert!((sortino - expected).abs() < 1e-12);
        }
    }

    #[test]
    fn test_zero_dispersion_errors() {
        // A constant series has zero sample standard deviation.
        assert!(compute_sharpe(&[0.01, 0.01, 0.01], 0.0, 252).is_err());
        // Every return above the risk-free rate means no downside deviation.
        assert!(compute_sortino(&[0.01, 0.02, 0.03], 0.005, 252).is_err());
        // Returns equal to the risk-free rate are degenerate for both ratios.
        assert!(compute_sharpe(&[0.01, 0.01], 0.01, 252).is_err());
        assert!(compute_sortino(&[0.01, 0.01], 0.01, 252).is_err());
    }

    #[test]
    fn test_sharpe_constant_series_errors_even_with_rounding_dust() {
        // 0.001 repeated 1,000 times: a naive sum leaves 0.0010000000000000007
        // in the mean, so every deviation is about 6.5e-19 and the "zero"
        // stddev slips past an exact-zero guard. Welford keeps M2 at exactly 0.
        assert_eq!(
            compute_sharpe(&[0.001; 1000], 0.0, 252).unwrap_err(),
            "Sharpe ratio is undefined: the returns have zero standard deviation"
        );
        // 0.1 is not exactly representable in binary either.
        assert_eq!(
            compute_sharpe(&[0.1; 1000], 0.0, 252).unwrap_err(),
            "Sharpe ratio is undefined: the returns have zero standard deviation"
        );
    }

    #[test]
    fn test_ratio_validation() {
        assert!(compute_sharpe(&[], 0.0, 252).is_err());
        assert!(compute_sortino(&[], 0.0, 252).is_err());
        // A single observation has no sample variance.
        assert!(compute_sharpe(&[0.01], 0.0, 252).is_err());
        assert!(compute_sortino(&[0.01], 0.0, 252).is_err());
        // Non-finite returns or risk-free rate.
        assert!(compute_sharpe(&[f64::NAN, 0.01], 0.0, 252).is_err());
        assert!(compute_sharpe(&[0.01, f64::INFINITY], 0.0, 252).is_err());
        assert!(compute_sortino(&[0.01, f64::NEG_INFINITY], 0.0, 252).is_err());
        assert!(compute_sharpe(&[0.01, 0.02], f64::NAN, 252).is_err());
        assert!(compute_sharpe(&[0.01, 0.02], f64::INFINITY, 252).is_err());
        assert!(compute_sortino(&[0.01, -0.02], f64::NEG_INFINITY, 252).is_err());
        // The annualization factor must be a positive number of periods.
        assert!(compute_sharpe(&[0.01, 0.02], 0.0, 0).is_err());
        assert!(compute_sharpe(&[0.01, 0.02], 0.0, -252).is_err());
        assert!(compute_sortino(&[0.01, -0.02], 0.0, 0).is_err());
        assert!(compute_sortino(&[0.01, -0.02], 0.0, -1).is_err());
    }

    // Calmar worked example: returns = [0.10, -0.10, 0.20, 0.05]
    //   wealth: 1.10 -> 0.99 -> 1.188 -> 1.2474
    //   worst drawdown: the path falls from 1.10 to 0.99, so 1 - 0.99/1.10 = 0.10
    //   with periods_per_year = 4 (the series is one year of quarterly data)
    //   annualized return = 1.2474 - 1 = 0.2474
    //   Calmar = 0.2474 / 0.10 = 2.474
    fn calmar_example() -> Vec<f64> {
        vec![0.10, -0.10, 0.20, 0.05]
    }

    #[test]
    fn test_calmar_hand_computed() {
        let calmar = compute_calmar(&calmar_example(), 4).unwrap();
        assert!((calmar - 2.4740000000000033).abs() < 1e-12);
    }

    #[test]
    fn test_calmar_annualizes_geometrically() {
        // Two periods per year instead of four: 1.2474^(2/4) - 1
        // = 0.11687062813917715, over the same 0.10 drawdown.
        let calmar = compute_calmar(&calmar_example(), 2).unwrap();
        assert!((calmar - 1.1687062813917717).abs() < 1e-12);
    }

    #[test]
    fn test_calmar_total_loss() {
        // A -100% return wipes out the wealth index: drawdown 1, annualized
        // return -100%, so the ratio is -1 whatever the annualization.
        let calmar = compute_calmar(&[0.10, -1.0], 252).unwrap();
        assert!((calmar + 1.0).abs() < 1e-12);
    }

    #[test]
    fn test_calmar_zero_drawdown_errors() {
        // A monotonically rising path never falls below a peak.
        assert!(compute_calmar(&[0.01, 0.02, 0.03], 252).is_err());
    }

    #[test]
    fn test_calmar_annualized_overflow_errors() {
        // Four returns of 20.0 (a units bug: 20.0 stored instead of 0.20) give
        // a finite wealth of 21^4 = 194,481, but 194,481^(252/4) = 194,481^63
        // is about 10^333, beyond the f64 range. The guard on the annualized
        // value must catch it before the zero-drawdown check.
        let err = compute_calmar(&[20.0, 20.0, 20.0, 20.0], 252).unwrap_err();
        assert_eq!(
            err,
            "Annualized return overflowed: the wealth index or periods_per_year is too large \
             for this series"
        );
    }

    #[test]
    fn test_calmar_validation() {
        assert!(compute_calmar(&[], 252).is_err());
        assert!(compute_calmar(&[0.01], 252).is_err());
        assert!(compute_calmar(&[f64::NAN, 0.01], 252).is_err());
        assert!(compute_calmar(&[0.01, f64::NEG_INFINITY], 252).is_err());
        // A loss of more than 100% would make the wealth index negative.
        assert!(compute_calmar(&[0.01, -1.5], 252).is_err());
        assert!(compute_calmar(&[0.01, 0.02], 0).is_err());
        assert!(compute_calmar(&[0.01, 0.02], -12).is_err());
    }

    // Tracking error / information ratio worked example:
    //   asset     = [0.03, 0.01, 0.04, 0.02]
    //   benchmark = [0.02, 0.02, 0.01, 0.00]
    //   excess    = [0.01, -0.01, 0.03, 0.02], mean = 0.0125
    //   sum of squared deviations = 8.75e-4
    //   sample stddev = sqrt(8.75e-4 / 3) = 0.01707825127659933
    //   tracking error (252) = 0.01707825127659933 * sqrt(252)
    //                        = 0.2711088342345192
    //   information ratio (252) = 0.0125 / 0.01707825127659933 * sqrt(252)
    //                           = 11.618950038622254
    fn tracking_example() -> (Vec<f64>, Vec<f64>) {
        (vec![0.03, 0.01, 0.04, 0.02], vec![0.02, 0.02, 0.01, 0.0])
    }

    #[test]
    fn test_tracking_error_hand_computed() {
        let (asset, benchmark) = tracking_example();
        let te = compute_tracking_error(&asset, &benchmark, 252).unwrap();
        assert!((te - 0.2711088342345192).abs() < 1e-12);
    }

    #[test]
    fn test_information_ratio_hand_computed() {
        let (asset, benchmark) = tracking_example();
        let ir = compute_information_ratio(&asset, &benchmark, 252).unwrap();
        assert!((ir - 11.618950038622254).abs() < 1e-12);
    }

    #[test]
    fn test_relative_ratios_annualization_and_consistency() {
        let (asset, benchmark) = tracking_example();
        let sample_stddev = 0.01707825127659933;
        let mean_excess = 0.0125;

        for ppy in [1, 12, 252] {
            let te = compute_tracking_error(&asset, &benchmark, ppy).unwrap();
            assert!((te - sample_stddev * (ppy as f64).sqrt()).abs() < 1e-12);

            let ir = compute_information_ratio(&asset, &benchmark, ppy).unwrap();
            assert!((ir - mean_excess / sample_stddev * (ppy as f64).sqrt()).abs() < 1e-12);
            // information_ratio = mean(excess) * periods_per_year / tracking_error
            assert!((ir - mean_excess * ppy as f64 / te).abs() < 1e-12);
        }
    }

    #[test]
    fn test_relative_ratios_constant_excess_errors() {
        let asset = [0.02, 0.02, 0.02];
        let benchmark = [0.01, 0.01, 0.01];

        assert_eq!(
            compute_tracking_error(&asset, &benchmark, 252).unwrap_err(),
            "Tracking error is undefined: the excess returns have zero standard deviation"
        );
        assert_eq!(
            compute_information_ratio(&asset, &benchmark, 252).unwrap_err(),
            "Information ratio is undefined: the excess returns have zero standard deviation"
        );
        // Identical series also have zero tracking error.
        assert!(compute_tracking_error(&asset, &asset, 252).is_err());
        assert!(compute_information_ratio(&asset, &asset, 252).is_err());

        // Mathematically constant excess built from rounded decimals still
        // has zero dispersion despite ulp-level subtraction noise.
        let varying_asset = [0.02, 0.03, 0.04];
        let varying_benchmark = [0.01, 0.02, 0.03];
        assert!(compute_tracking_error(&varying_asset, &varying_benchmark, 252).is_err());
        assert!(compute_information_ratio(&varying_asset, &varying_benchmark, 252).is_err());
    }

    #[test]
    fn test_relative_ratios_validation() {
        let asset = [0.03, 0.01, 0.04, 0.02];
        let benchmark = [0.02, 0.02, 0.01, 0.0];

        assert_eq!(
            compute_tracking_error(&[], &benchmark, 252).unwrap_err(),
            "Asset returns array cannot be empty"
        );
        assert_eq!(
            compute_tracking_error(&asset, &[], 252).unwrap_err(),
            "Benchmark returns array cannot be empty"
        );
        assert_eq!(
            compute_information_ratio(&asset, &benchmark[..3], 252).unwrap_err(),
            "Asset and benchmark return arrays must have the same length"
        );
        assert_eq!(
            compute_tracking_error(&[0.01], &[0.01], 252).unwrap_err(),
            "Asset and benchmark return arrays must contain at least 2 observations"
        );
        assert_eq!(
            compute_tracking_error(&[f64::NAN, 0.01, 0.02, 0.03], &benchmark, 252).unwrap_err(),
            "Asset returns array cannot contain NaN or infinite values"
        );
        assert_eq!(
            compute_information_ratio(&asset, &[0.01, f64::INFINITY, 0.0, 0.0], 252).unwrap_err(),
            "Benchmark returns array cannot contain NaN or infinite values"
        );
        assert_eq!(
            compute_tracking_error(&asset, &benchmark, 0).unwrap_err(),
            "Periods per year must be a positive integer"
        );
        assert_eq!(
            compute_information_ratio(&asset, &benchmark, -12).unwrap_err(),
            "Periods per year must be a positive integer"
        );
    }
}

#[cfg(feature = "pg_test")]
#[pg_schema]
mod tests {
    use super::*;

    #[pg_test]
    fn test_pg_probabilistic_sharpe_sql() {
        let probability = Spi::get_one::<f64>(
            "SELECT pgquant_probabilistic_sharpe(
                ARRAY[0.02, -0.01, 0.03, 0.0]::DOUBLE PRECISION[])",
        )
        .unwrap()
        .unwrap();

        let alias = Spi::get_one::<f64>(
            "SELECT pgq_probabilistic_sharpe(
                ARRAY[0.02, -0.01, 0.03, 0.0]::DOUBLE PRECISION[], 0.0)",
        )
        .unwrap()
        .unwrap();

        assert!((0.0..=1.0).contains(&probability));
        assert!((probability - 0.8253967984076991).abs() < 1e-10);
        assert_eq!(probability, alias);
    }

    #[pg_test]
    fn test_pg_quant_sharpe_sortino() {
        let returns = vec![0.02, -0.01, 0.03, 0.0];

        let sharpe = pgquant_sharpe(returns.clone(), 0.005, 252);
        assert!((sharpe - 4.3474130238568325).abs() < 1e-12);

        let sortino = pgquant_sortino(returns, 0.005, 252);
        assert!((sortino - 10.039920318408907).abs() < 1e-12);
    }

    #[pg_test]
    fn test_pg_quant_sharpe_unannualized() {
        // periods_per_year = 1 exposes the raw (mean - risk_free) / stddev.
        let sharpe = pgquant_sharpe(vec![0.02, -0.01, 0.03, 0.0], 0.005, 1);
        assert!((sharpe - 0.2738612787525831).abs() < 1e-12);
    }

    #[pg_test(error = "Sharpe ratio is undefined: the returns have zero standard deviation")]
    fn test_pg_quant_sharpe_zero_variance_errors() {
        pgquant_sharpe(vec![0.01, 0.01, 0.01], 0.0, 252);
    }

    #[pg_test(error = "Sharpe ratio is undefined: the returns have zero standard deviation")]
    fn test_pg_quant_sharpe_constant_series_with_rounding_dust_errors() {
        pgquant_sharpe(vec![0.001; 1000], 0.0, 252);
    }

    #[pg_test(error = "Sortino ratio is undefined: no return falls below the risk-free rate")]
    fn test_pg_quant_sortino_zero_downside_errors() {
        pgquant_sortino(vec![0.01, 0.02, 0.03], 0.005, 252);
    }

    #[pg_test(error = "Periods per year must be a positive integer")]
    fn test_pg_quant_sortino_bad_periods_errors() {
        pgquant_sortino(vec![0.01, -0.02], 0.0, 0);
    }

    #[pg_test]
    fn test_pg_quant_calmar() {
        let calmar = pgquant_calmar(vec![0.10, -0.10, 0.20, 0.05], 4);
        assert!((calmar - 2.4740000000000033).abs() < 1e-12);
    }

    #[pg_test(error = "Calmar ratio is undefined: the return series has no drawdown")]
    fn test_pg_quant_calmar_zero_drawdown_errors() {
        pgquant_calmar(vec![0.01, 0.02, 0.03], 252);
    }

    #[pg_test(error = "Returns must be >= -1.0 (a loss of more than 100% is not possible)")]
    fn test_pg_quant_calmar_invalid_return_errors() {
        pgquant_calmar(vec![0.01, -1.5], 252);
    }

    #[pg_test(
        error = "Annualized return overflowed: the wealth index or periods_per_year is too large for this series"
    )]
    fn test_pg_quant_calmar_overflow_errors() {
        pgquant_calmar(vec![20.0, 20.0, 20.0, 20.0], 252);
    }

    #[pg_test]
    fn test_pg_tracking_error_and_information_ratio() {
        let asset = vec![0.03, 0.01, 0.04, 0.02];
        let benchmark = vec![0.02, 0.02, 0.01, 0.0];

        let te = pgquant_tracking_error(asset.clone(), benchmark.clone(), 252);
        assert!((te - 0.2711088342345192).abs() < 1e-12);

        let ir = pgquant_information_ratio(asset, benchmark, 252);
        assert!((ir - 11.618950038622254).abs() < 1e-12);
    }

    #[pg_test]
    fn test_pg_tracking_error_information_ratio_defaults() {
        let te_default: f64 = Spi::get_one::<f64>(
            "SELECT pgquant_tracking_error(
                ARRAY[0.03, 0.01, 0.04, 0.02]::DOUBLE PRECISION[],
                ARRAY[0.02, 0.02, 0.01, 0.00]::DOUBLE PRECISION[])",
        )
        .unwrap()
        .unwrap();
        let te_explicit: f64 = Spi::get_one::<f64>(
            "SELECT pgquant_tracking_error(
                ARRAY[0.03, 0.01, 0.04, 0.02]::DOUBLE PRECISION[],
                ARRAY[0.02, 0.02, 0.01, 0.00]::DOUBLE PRECISION[],
                252)",
        )
        .unwrap()
        .unwrap();
        assert_eq!(te_default, te_explicit);

        let ir_default: f64 = Spi::get_one::<f64>(
            "SELECT pgquant_information_ratio(
                ARRAY[0.03, 0.01, 0.04, 0.02]::DOUBLE PRECISION[],
                ARRAY[0.02, 0.02, 0.01, 0.00]::DOUBLE PRECISION[])",
        )
        .unwrap()
        .unwrap();
        let ir_explicit: f64 = Spi::get_one::<f64>(
            "SELECT pgquant_information_ratio(
                ARRAY[0.03, 0.01, 0.04, 0.02]::DOUBLE PRECISION[],
                ARRAY[0.02, 0.02, 0.01, 0.00]::DOUBLE PRECISION[],
                252)",
        )
        .unwrap()
        .unwrap();
        assert_eq!(ir_default, ir_explicit);
    }

    #[pg_test(
        error = "Tracking error is undefined: the excess returns have zero standard deviation"
    )]
    fn test_pg_tracking_error_constant_excess_errors() {
        pgquant_tracking_error(vec![0.02, 0.02, 0.02], vec![0.01, 0.01, 0.01], 252);
    }

    #[pg_test(
        error = "Information ratio is undefined: the excess returns have zero standard deviation"
    )]
    fn test_pg_information_ratio_constant_excess_errors() {
        pgquant_information_ratio(vec![0.02, 0.02, 0.02], vec![0.01, 0.01, 0.01], 252);
    }

    #[pg_test(error = "Asset and benchmark return arrays must have the same length")]
    fn test_pg_tracking_error_length_mismatch_errors() {
        pgquant_tracking_error(vec![0.03, 0.01, 0.04], vec![0.02, 0.02], 252);
    }
}
