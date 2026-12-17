use pgrx::prelude::*;

/// Shared validation for the performance ratios: at least two finite
/// observations, a finite per-period risk-free rate, and a positive
/// annualization factor.
fn validate_ratio_inputs(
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
fn mean_and_m2(returns: &[f64]) -> (f64, f64) {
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
}

#[cfg(feature = "pg_test")]
#[pg_schema]
mod tests {
    use super::*;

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
}
