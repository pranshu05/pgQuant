use pgrx::prelude::*;
use statrs::distribution::{ChiSquared, ContinuousCDF};

/// Result of a VaR coverage backtest.
///
/// The likelihood-ratio statistics are `None` when their null distribution is
/// undefined; see [`compute_var_backtest`] for the exact cases.
#[derive(Debug, Clone, PartialEq)]
pub struct VarBacktestResult {
    pub n_obs: i32,
    pub n_exceptions: i32,
    pub exception_rate: f64,
    pub expected_rate: f64,
    pub lr_uc: Option<f64>,
    pub p_uc: Option<f64>,
    pub lr_ind: Option<f64>,
    pub p_ind: Option<f64>,
    pub lr_cc: Option<f64>,
    pub p_cc: Option<f64>,
}

/// Upper-tail p-value of a chi-squared statistic.
fn chi_squared_p_value(lr: f64, degrees_of_freedom: f64) -> f64 {
    match ChiSquared::new(degrees_of_freedom) {
        Ok(distribution) => distribution.sf(lr),
        Err(_) => f64::NAN,
    }
}

/// Contribution of `count` observations to a log-likelihood.
///
/// A zero count contributes zero even when the probability is zero, avoiding
/// `0 * ln(0)` and the resulting NaN.
fn count_log_probability(count: usize, probability: f64) -> f64 {
    if count == 0 {
        0.0
    } else {
        count as f64 * probability.ln()
    }
}

/// Standalone mathematical computation for VaR coverage backtesting.
///
/// `returns[i]` and `var_forecast[i]` describe the same period, and
/// `var_forecast` is a positive loss magnitude, so an exception is
/// `returns[i] < -var_forecast[i]`.
///
/// Returns Kupiec's unconditional coverage test, Christoffersen's independence
/// test and their sum, conditional coverage, with chi-squared p-values.
///
/// A statistic is `None` when it is undefined:
/// - `LR_uc` needs `0 < x < n`, otherwise a logarithm of zero appears.
/// - `LR_ind` additionally needs at least one transition out of an exception
///   state (`n10 + n11 > 0`), otherwise `pi11` is `0 / 0`.
/// - `LR_cc` is `None` whenever either component is.
pub fn compute_var_backtest(
    returns: &[f64],
    var_forecast: &[f64],
    confidence: f64,
) -> Result<VarBacktestResult, &'static str> {
    if confidence.is_nan() || confidence <= 0.0 || confidence >= 1.0 {
        return Err("Confidence must be strictly between 0.0 and 1.0 (e.g., 0.95)");
    }
    if returns.is_empty() {
        return Err("Returns array cannot be empty");
    }
    if returns.len() != var_forecast.len() {
        return Err("Returns and VaR forecast arrays must have the same length");
    }
    if returns.iter().any(|r| r.is_nan() || r.is_infinite()) {
        return Err("Returns array cannot contain NaN or infinite values");
    }
    if var_forecast.iter().any(|v| v.is_nan() || v.is_infinite()) {
        return Err("VaR forecast array cannot contain NaN or infinite values");
    }
    if var_forecast.iter().any(|v| *v <= 0.0) {
        return Err("VaR forecast values must be positive");
    }

    let n = returns.len();
    let exceptions: Vec<bool> = returns
        .iter()
        .zip(var_forecast)
        .map(|(r, v)| *r < -*v)
        .collect();
    let x = exceptions.iter().filter(|&&exception| exception).count();

    let n_f = n as f64;
    let x_f = x as f64;
    let p = 1.0 - confidence;

    // Kupiec's unconditional coverage: is the exception rate x/n close to p?
    let lr_uc = if x == 0 || x == n {
        None
    } else {
        Some(
            -2.0 * ((n_f - x_f) * (1.0 - p).ln() + x_f * p.ln()
                - (n_f - x_f) * (1.0 - x_f / n_f).ln()
                - x_f * (x_f / n_f).ln()),
        )
    };

    // Transition counts of the exception sequence: n_ij is the number of times
    // state i is followed by state j, with 1 meaning an exception.
    let mut n00 = 0usize;
    let mut n01 = 0usize;
    let mut n10 = 0usize;
    let mut n11 = 0usize;
    for pair in exceptions.windows(2) {
        match (pair[0], pair[1]) {
            (false, false) => n00 += 1,
            (false, true) => n01 += 1,
            (true, false) => n10 += 1,
            (true, true) => n11 += 1,
        }
    }

    // Christoffersen's independence test: are exceptions clustered?
    let lr_ind = if x == 0 || x == n || n10 + n11 == 0 {
        None
    } else {
        let pi01 = n01 as f64 / (n00 + n01) as f64;
        let pi11 = n11 as f64 / (n10 + n11) as f64;
        // Under independence the pooled probability applies to the n - 1
        // transitions. The first observation is never a transition target.
        let pi = (n01 + n11) as f64 / (n - 1) as f64;

        let ll_null =
            count_log_probability(n00 + n10, 1.0 - pi) + count_log_probability(n01 + n11, pi);
        let ll_alt = count_log_probability(n00, 1.0 - pi01)
            + count_log_probability(n01, pi01)
            + count_log_probability(n10, 1.0 - pi11)
            + count_log_probability(n11, pi11);

        Some(-2.0 * (ll_null - ll_alt))
    };

    // Conditional coverage is the sum of the two tests, chi-squared with 2 df.
    let (lr_cc, p_cc) = match (lr_uc, lr_ind) {
        (Some(uc), Some(ind)) => {
            let cc = uc + ind;
            (Some(cc), Some(chi_squared_p_value(cc, 2.0)))
        }
        _ => (None, None),
    };

    Ok(VarBacktestResult {
        n_obs: n as i32,
        n_exceptions: x as i32,
        exception_rate: x_f / n_f,
        expected_rate: p,
        lr_uc,
        p_uc: lr_uc.map(|lr| chi_squared_p_value(lr, 1.0)),
        lr_ind,
        p_ind: lr_ind.map(|lr| chi_squared_p_value(lr, 1.0)),
        lr_cc,
        p_cc,
    })
}

/// Backtests a VaR forecast series with Kupiec's unconditional coverage test,
/// Christoffersen's independence test and conditional coverage.
///
/// `returns[i]` and `var_forecast[i]` describe the same period. `var_forecast`
/// is a positive loss magnitude, matching the VaR functions, and an exception
/// is `returns[i] < -var_forecast[i]`.
///
/// Each test reports a likelihood-ratio statistic and its chi-squared p-value.
/// A small p-value rejects the model: `p_uc` for a wrong exception rate,
/// `p_ind` for clustered exceptions and `p_cc` for either or both. Statistics
/// that are undefined (no exceptions, all exceptions, or no transition out of
/// an exception) are returned as NULL instead of raising an error.
#[allow(clippy::type_complexity)]
#[pg_extern]
pub fn pgquant_var_backtest(
    returns: Vec<f64>,
    var_forecast: Vec<f64>,
    confidence: f64,
) -> Result<
    pgrx::iter::TableIterator<
        'static,
        (
            name!(n_obs, i32),
            name!(n_exceptions, i32),
            name!(exception_rate, f64),
            name!(expected_rate, f64),
            name!(lr_uc, Option<f64>),
            name!(p_uc, Option<f64>),
            name!(lr_ind, Option<f64>),
            name!(p_ind, Option<f64>),
            name!(lr_cc, Option<f64>),
            name!(p_cc, Option<f64>),
        ),
    >,
    pgrx::spi::Error,
> {
    let result = compute_var_backtest(&returns, &var_forecast, confidence)
        .unwrap_or_else(|e| pgrx::error!("{}", e));

    Ok(pgrx::iter::TableIterator::once((
        result.n_obs,
        result.n_exceptions,
        result.exception_rate,
        result.expected_rate,
        result.lr_uc,
        result.p_uc,
        result.lr_ind,
        result.p_ind,
        result.lr_cc,
        result.p_cc,
    )))
}

#[cfg(test)]
mod unit_tests {
    use super::*;

    /// 250 observations with a constant 2% VaR forecast and 10 exceptions in
    /// five consecutive pairs at 1-based positions 10-11, 50-51, 90-91,
    /// 130-131 and 170-171. A return of -0.03 breaches the forecast; 0.0 does
    /// not.
    fn worked_example() -> (Vec<f64>, Vec<f64>) {
        let mut returns = vec![0.0; 250];
        for position in [10usize, 11, 50, 51, 90, 91, 130, 131, 170, 171] {
            returns[position - 1] = -0.03;
        }
        (returns, vec![0.02; 250])
    }

    #[test]
    fn test_var_backtest_hand_computed() {
        let (returns, var_forecast) = worked_example();
        let result = compute_var_backtest(&returns, &var_forecast, 0.95).unwrap();

        assert_eq!(result.n_obs, 250);
        assert_eq!(result.n_exceptions, 10);
        assert!((result.exception_rate - 0.04).abs() < 1e-12);
        assert!((result.expected_rate - 0.05).abs() < 1e-12);

        // n = 250, x = 10, p = 1 - 0.95 = 0.05:
        // LR_uc = -2[(240)ln(0.95) + 10ln(0.05) - 240ln(0.96) - 10ln(0.04)]
        let lr_uc = result.lr_uc.unwrap();
        assert!((lr_uc - 0.5633529100175991).abs() < 1e-12);
        assert!((result.p_uc.unwrap() - 0.4529124499351953).abs() < 1e-12);

        // Transitions: n00 = 234, n01 = 5, n10 = 5, n11 = 5, so
        // pi01 = 5/239, pi11 = 5/10 = 0.5 and pi = 10/249:
        // LR_ind = -2[239ln(1 - 10/249) + 10ln(10/249)
        //             - 234ln(1 - 5/239) - 5ln(5/239) - 5ln(0.5) - 5ln(0.5)]
        let lr_ind = result.lr_ind.unwrap();
        assert!((lr_ind - 21.46240243356567).abs() < 1e-12);
        assert!((result.p_ind.unwrap() - 3.6083456372574054e-6).abs() < 1e-12);

        // LR_cc = LR_uc + LR_ind with 2 df, so p_cc = exp(-LR_cc / 2).
        let lr_cc = result.lr_cc.unwrap();
        assert!((lr_cc - (lr_uc + lr_ind)).abs() < 1e-12);
        assert!((lr_cc - 22.02575534358327).abs() < 1e-12);
        assert!((result.p_cc.unwrap() - 1.6488000702132937e-5).abs() < 1e-12);
    }

    #[test]
    fn test_var_backtest_independence_uses_transition_exception_rate() {
        // Exceptions at 1-based positions 1, 11, 12 and 13.
        // The first observation is not a transition target, so
        // pi = (n01 + n11) / (n - 1) = 3 / 19 rather than x / n = 4 / 20.
        let mut returns = vec![0.0; 20];
        for position in [1usize, 11, 12, 13] {
            returns[position - 1] = -0.03;
        }
        let result = compute_var_backtest(&returns, &[0.02; 20], 0.95).unwrap();

        assert!((result.lr_ind.unwrap() - 3.68109011632446).abs() < 1e-12);
        assert!((result.p_ind.unwrap() - 0.0550328580657308).abs() < 1e-12);
    }

    #[test]
    fn test_var_backtest_independence_single_first_period_exception() {
        // With only the first observation breaching, there are no exception
        // transitions, so there is no evidence of clustering.
        let result = compute_var_backtest(&[-0.05, 0.01, 0.01, 0.01], &[0.02; 4], 0.95).unwrap();

        assert_eq!(result.n_exceptions, 1);
        assert!(result.lr_ind.unwrap().abs() < 1e-12);
        assert!((result.p_ind.unwrap() - 1.0).abs() < 1e-12);
    }

    #[test]
    fn test_var_backtest_independence_handles_pi_one() {
        // Every period after the first breaches, so the pooled transition
        // probability is 1. Both models fit the transitions equally well.
        let result = compute_var_backtest(&[0.01, -0.05, -0.05, -0.05], &[0.02; 4], 0.95).unwrap();

        assert_eq!(result.n_exceptions, 3);
        assert!(result.lr_ind.unwrap().abs() < 1e-12);
        assert!((result.p_ind.unwrap() - 1.0).abs() < 1e-12);
    }

    #[test]
    fn test_var_backtest_all_pass_returns_nulls() {
        // No exceptions: LR_uc is undefined and pi11 is 0 / 0, so every
        // statistic is NULL.
        let result = compute_var_backtest(&[0.01; 20], &[0.02; 20], 0.95).unwrap();

        assert_eq!(result.n_obs, 20);
        assert_eq!(result.n_exceptions, 0);
        assert_eq!(result.exception_rate, 0.0);
        assert!((result.expected_rate - 0.05).abs() < 1e-12);
        assert!(result.lr_uc.is_none());
        assert!(result.p_uc.is_none());
        assert!(result.lr_ind.is_none());
        assert!(result.p_ind.is_none());
        assert!(result.lr_cc.is_none());
        assert!(result.p_cc.is_none());
    }

    #[test]
    fn test_var_backtest_all_exceptions_returns_nulls() {
        // Every observation breaches: x = n, so LR_uc and pi01 are undefined.
        let result = compute_var_backtest(&[-0.05; 20], &[0.02; 20], 0.95).unwrap();

        assert_eq!(result.n_exceptions, 20);
        assert_eq!(result.exception_rate, 1.0);
        assert!(result.lr_uc.is_none());
        assert!(result.p_uc.is_none());
        assert!(result.lr_ind.is_none());
        assert!(result.p_ind.is_none());
        assert!(result.lr_cc.is_none());
        assert!(result.p_cc.is_none());
    }

    #[test]
    fn test_var_backtest_independence_needs_a_transition_out_of_exception() {
        // A single exception on the last observation has n10 + n11 = 0, so
        // pi11 is undefined while LR_uc remains defined.
        let result = compute_var_backtest(&[0.01, 0.01, 0.01, -0.05], &[0.02; 4], 0.95).unwrap();

        assert_eq!(result.n_exceptions, 1);
        assert!(result.lr_uc.is_some());
        assert!(result.p_uc.is_some());
        assert!(result.lr_ind.is_none());
        assert!(result.p_ind.is_none());
        assert!(result.lr_cc.is_none());
        assert!(result.p_cc.is_none());
    }

    #[test]
    fn test_var_backtest_exception_is_strict() {
        // A return exactly equal to -forecast is not an exception.
        let result = compute_var_backtest(&[-0.02, -0.03], &[0.02, 0.02], 0.95).unwrap();
        assert_eq!(result.n_exceptions, 1);
        assert_eq!(result.exception_rate, 0.5);
    }

    #[test]
    fn test_var_backtest_validation() {
        assert_eq!(
            compute_var_backtest(&[], &[], 0.95).unwrap_err(),
            "Returns array cannot be empty"
        );
        assert_eq!(
            compute_var_backtest(&[0.01], &[0.02, 0.02], 0.95).unwrap_err(),
            "Returns and VaR forecast arrays must have the same length"
        );
        assert_eq!(
            compute_var_backtest(&[0.01, 0.02], &[0.02], 0.95).unwrap_err(),
            "Returns and VaR forecast arrays must have the same length"
        );
        assert_eq!(
            compute_var_backtest(&[f64::NAN], &[0.02], 0.95).unwrap_err(),
            "Returns array cannot contain NaN or infinite values"
        );
        assert_eq!(
            compute_var_backtest(&[0.01], &[f64::INFINITY], 0.95).unwrap_err(),
            "VaR forecast array cannot contain NaN or infinite values"
        );
        assert_eq!(
            compute_var_backtest(&[0.01], &[0.02], 1.0).unwrap_err(),
            "Confidence must be strictly between 0.0 and 1.0 (e.g., 0.95)"
        );
        assert!(compute_var_backtest(&[0.01], &[0.02], 0.0).is_err());
        assert!(compute_var_backtest(&[0.01], &[0.02], f64::NAN).is_err());

        assert_eq!(
            compute_var_backtest(&[0.01], &[-0.05], 0.95).unwrap_err(),
            "VaR forecast values must be positive"
        );

        assert_eq!(
            compute_var_backtest(&[0.01], &[0.0], 0.95).unwrap_err(),
            "VaR forecast values must be positive"
        );
    }
}

#[cfg(feature = "pg_test")]
#[pg_schema]
mod tests {
    use super::*;

    #[pg_test]
    fn test_pg_quant_var_backtest_hand_computed() {
        let results = Spi::connect(|client| {
            let table = client.select(
                "WITH data AS (
                     SELECT array_agg(
                                (CASE WHEN i IN (10,11,50,51,90,91,130,131,170,171)
                                      THEN -0.03 ELSE 0.0 END)::DOUBLE PRECISION
                                ORDER BY i) AS rets,
                            array_agg(0.02::DOUBLE PRECISION ORDER BY i) AS forecasts
                     FROM generate_series(1, 250) AS i
                 )
                 SELECT b.*
                 FROM data, LATERAL pgquant_var_backtest(rets, forecasts, 0.95) b",
                None,
                &[],
            )?;

            let mut rows = Vec::new();
            for row in table {
                let n_obs: i32 = row.get(1)?.unwrap();
                let n_exceptions: i32 = row.get(2)?.unwrap();
                let exception_rate: f64 = row.get(3)?.unwrap();
                let expected_rate: f64 = row.get(4)?.unwrap();
                let lr_uc: f64 = row.get(5)?.unwrap();
                let p_uc: f64 = row.get(6)?.unwrap();
                let lr_ind: f64 = row.get(7)?.unwrap();
                let p_ind: f64 = row.get(8)?.unwrap();
                let lr_cc: f64 = row.get(9)?.unwrap();
                let p_cc: f64 = row.get(10)?.unwrap();
                rows.push((
                    n_obs,
                    n_exceptions,
                    exception_rate,
                    expected_rate,
                    lr_uc,
                    p_uc,
                    lr_ind,
                    p_ind,
                    lr_cc,
                    p_cc,
                ));
            }
            Ok::<_, pgrx::spi::Error>(rows)
        })
        .unwrap();

        assert_eq!(results.len(), 1);
        let row = &results[0];
        assert_eq!(row.0, 250);
        assert_eq!(row.1, 10);
        assert!((row.2 - 0.04).abs() < 1e-12);
        assert!((row.3 - 0.05).abs() < 1e-12);
        assert!((row.4 - 0.5633529100175991).abs() < 1e-12);
        assert!((row.5 - 0.4529124499351953).abs() < 1e-12);
        assert!((row.6 - 21.46240243356567).abs() < 1e-12);
        assert!((row.7 - 3.6083456372574054e-6).abs() < 1e-12);
        assert!((row.8 - 22.02575534358327).abs() < 1e-12);
        assert!((row.9 - 1.6488000702132937e-5).abs() < 1e-12);
    }

    #[pg_test]
    fn test_pg_quant_var_backtest_single_first_period_exception() {
        let results = Spi::connect(|client| {
            let table = client.select(
                "SELECT b.lr_ind, b.p_ind
                 FROM pgquant_var_backtest(
                     ARRAY[-0.05, 0.01, 0.01, 0.01]::DOUBLE PRECISION[],
                     ARRAY[0.02, 0.02, 0.02, 0.02]::DOUBLE PRECISION[],
                     0.95) b",
                None,
                &[],
            )?;

            let mut rows = Vec::new();
            for row in table {
                let lr_ind: f64 = row.get(1)?.unwrap();
                let p_ind: f64 = row.get(2)?.unwrap();
                rows.push((lr_ind, p_ind));
            }
            Ok::<_, pgrx::spi::Error>(rows)
        })
        .unwrap();

        assert_eq!(results.len(), 1);
        assert!(results[0].0.abs() < 1e-12);
        assert!((results[0].1 - 1.0).abs() < 1e-12);
    }

    #[pg_test]
    fn test_pg_quant_var_backtest_all_pass_returns_null() {
        let results = Spi::connect(|client| {
            let table = client.select(
                "SELECT * FROM pgquant_var_backtest(
                     ARRAY[0.01, 0.02, 0.03]::DOUBLE PRECISION[],
                     ARRAY[0.02, 0.02, 0.02]::DOUBLE PRECISION[],
                     0.95)",
                None,
                &[],
            )?;

            let mut rows = Vec::new();
            for row in table {
                let n_exceptions: i32 = row.get(2)?.unwrap();
                let lr_uc_is_null = row.get::<f64>(5)?.is_none();
                let lr_ind_is_null = row.get::<f64>(7)?.is_none();
                let lr_cc_is_null = row.get::<f64>(9)?.is_none();
                rows.push((n_exceptions, lr_uc_is_null, lr_ind_is_null, lr_cc_is_null));
            }
            Ok::<_, pgrx::spi::Error>(rows)
        })
        .unwrap();

        assert_eq!(results, vec![(0, true, true, true)]);
    }

    #[pg_test(error = "Returns and VaR forecast arrays must have the same length")]
    fn test_pg_quant_var_backtest_length_mismatch_errors() {
        let _ = pgquant_var_backtest(vec![0.01, 0.02], vec![0.02], 0.95);
    }

    #[pg_test(error = "Confidence must be strictly between 0.0 and 1.0 (e.g., 0.95)")]
    fn test_pg_quant_var_backtest_bad_confidence_errors() {
        let _ = pgquant_var_backtest(vec![0.01], vec![0.02], 1.5);
    }
}
