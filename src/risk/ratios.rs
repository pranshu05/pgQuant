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

fn mean(returns: &[f64]) -> f64 {
    returns.iter().sum::<f64>() / returns.len() as f64
}

/// Standalone mathematical computation for the annualized Sharpe ratio.
/// `(mean(r) - risk_free) / stddev_samp(r) * sqrt(periods_per_year)`.
///
/// The standard deviation is the sample one (`n - 1`), matching PostgreSQL's
/// `stddev_samp`, so the result can be reproduced in plain SQL.
pub fn compute_sharpe(
    returns: &[f64],
    risk_free: f64,
    periods_per_year: i32,
) -> Result<f64, &'static str> {
    validate_ratio_inputs(returns, risk_free, periods_per_year)?;

    let mean_return = mean(returns);
    let n = returns.len() as f64;
    let sum_squared_dev = returns
        .iter()
        .map(|&r| (r - mean_return).powi(2))
        .sum::<f64>();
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

    let mean_return = mean(returns);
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

    #[pg_test(error = "Sortino ratio is undefined: no return falls below the risk-free rate")]
    fn test_pg_quant_sortino_zero_downside_errors() {
        pgquant_sortino(vec![0.01, 0.02, 0.03], 0.005, 252);
    }

    #[pg_test(error = "Periods per year must be a positive integer")]
    fn test_pg_quant_sortino_bad_periods_errors() {
        pgquant_sortino(vec![0.01, -0.02], 0.0, 0);
    }
}
