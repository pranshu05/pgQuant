use pgrx::prelude::*;
use statrs::distribution::{ContinuousCDF, Normal};

#[derive(Debug, PartialEq)]
pub struct EsBacktestResult {
    pub z1: Option<f64>,
    pub z2: f64,
    pub p_value_z2: Option<f64>,
    pub n_exceptions: i32,
}

/// Acerbi and Szekely (2014), equations (4) and (6).
/// Each signed return is paired with positive loss forecasts for that period.
pub fn compute_es_backtest(
    returns: &[f64],
    var_forecast: &[f64],
    es_forecast: &[f64],
    confidence: f64,
) -> Result<EsBacktestResult, &'static str> {
    if !(0.0 < confidence && confidence < 1.0) {
        return Err("Confidence must be strictly between 0.0 and 1.0 (e.g., 0.95)");
    }
    if returns.is_empty() {
        return Err("Returns array cannot be empty");
    }
    if returns.len() != var_forecast.len() || returns.len() != es_forecast.len() {
        return Err("Returns, VaR and ES forecast arrays must have the same length");
    }

    let mut n_exceptions = 0;
    let mut mean = 0.0;
    let mut m2 = 0.0;
    for (i, ((&r, &var), &es)) in returns
        .iter()
        .zip(var_forecast)
        .zip(es_forecast)
        .enumerate()
    {
        if !r.is_finite() || !var.is_finite() || !es.is_finite() {
            return Err("Returns and forecasts must be finite");
        }
        if var <= 0.0 || es <= 0.0 {
            return Err("VaR and ES forecasts must be positive");
        }
        if es < var {
            return Err("ES forecast must be at least the VaR forecast");
        }

        // Welford moments include zero contributions on non-exception days.
        let loss = if r < -var {
            n_exceptions += 1;
            -r / es
        } else {
            0.0
        };
        let delta = loss - mean;
        mean += delta / (i + 1) as f64;
        m2 += delta * (loss - mean);
    }

    let n = returns.len() as f64;
    let alpha = 1.0 - confidence;
    let z1 = (n_exceptions > 0).then(|| 1.0 - mean * n / f64::from(n_exceptions));
    let z2 = 1.0 - mean / alpha;
    if !z2.is_finite() || z1.is_some_and(|z| !z.is_finite()) {
        return Err("ES backtest statistic exceeds floating-point range");
    }

    // Under the null E[loss] = alpha. Larger losses give a smaller left-tail p.
    let p_value_z2 = if n > 1.0 && m2 > 0.0 && m2.is_finite() {
        let se = (m2 / (n - 1.0) / n).sqrt();
        Some(Normal::standard().cdf((alpha - mean) / se))
    } else {
        None
    };

    Ok(EsBacktestResult {
        z1,
        z2,
        p_value_z2,
        n_exceptions,
    })
}

/// Backtest Expected Shortfall with conditional Z1 and unconditional Z2.
/// Z1 is NULL without exceptions. The one-sided normal approximation for
/// Z2 is NULL when the sample standard error cannot be estimated or is zero.
#[allow(clippy::type_complexity)]
#[pg_extern]
pub fn pgquant_es_backtest(
    returns: Vec<f64>,
    var_forecast: Vec<f64>,
    es_forecast: Vec<f64>,
    confidence: f64,
) -> Result<
    pgrx::iter::TableIterator<
        'static,
        (
            name!(z1, Option<f64>),
            name!(z2, f64),
            name!(p_value_z2, Option<f64>),
            name!(n_exceptions, i32),
        ),
    >,
    pgrx::spi::Error,
> {
    let result = compute_es_backtest(&returns, &var_forecast, &es_forecast, confidence)
        .unwrap_or_else(|e| pgrx::error!("{}", e));

    Ok(pgrx::iter::TableIterator::once((
        result.z1,
        result.z2,
        result.p_value_z2,
        result.n_exceptions,
    )))
}

#[cfg(test)]
mod unit_tests {
    use super::*;

    #[test]
    fn hand_computed_with_varying_forecasts() {
        // Loss ratios = [4/2, 0, 6/4]. The middle return equals -VaR.
        // Z1 = 1 - 3.5/2, Z2 = 1 - 3.5/(3*0.5).
        let returns = [-4.0, -2.0, -6.0];
        let var = [1.0, 2.0, 3.0];
        let es = [2.0, 2.0, 4.0];
        let result = compute_es_backtest(&returns, &var, &es, 0.5).unwrap();
        assert!((result.p_value_z2.unwrap() - 0.13362874657719392).abs() < 1e-9);
        assert_eq!(result.n_exceptions, 2);
        assert!((result.z1.unwrap() + 0.75).abs() < 1e-12);
        assert!((result.z2 + 4.0 / 3.0).abs() < 1e-12);
    }

    #[test]
    fn calibrated_and_scaled_forecasts() {
        let run = |es: f64, blocks: usize| {
            let returns = [-5.0, 0.0, 0.0, 0.0].repeat(blocks);
            let var = vec![3.0; returns.len()];
            compute_es_backtest(&returns, &var, &vec![es; returns.len()], 0.75).unwrap()
        };
        let calibrated = run(5.0, 1);
        assert!(calibrated.z2.abs() < 1e-12);
        assert!((calibrated.p_value_z2.unwrap() - 0.5).abs() < 1e-12);
        let low = run(4.0, 1);
        let repeated = run(4.0, 100);
        assert!((low.z2 + 0.25).abs() < 1e-12);
        assert!((repeated.z2 - low.z2).abs() < 1e-12);
        assert!(repeated.p_value_z2.unwrap() < low.p_value_z2.unwrap());
        assert!((run(6.0, 1).z2 - 1.0 / 6.0).abs() < 1e-12);
    }

    #[test]
    fn no_exceptions() {
        let result = compute_es_backtest(&[-1.0, 2.0], &[1.0; 2], &[2.0; 2], 0.95).unwrap();
        assert_eq!(result.n_exceptions, 0);
        assert_eq!(result.z1, None);
        assert_eq!(result.z2, 1.0);
        assert_eq!(result.p_value_z2, None);
    }

    #[test]
    fn all_exceptions_and_single_observation() {
        for n in [1, 3] {
            let returns = vec![-2.0; n];
            let var = vec![1.0; n];
            let es = vec![2.0; n];
            let result = compute_es_backtest(&returns, &var, &es, 0.5).unwrap();
            assert_eq!(result.n_exceptions, n as i32);
            assert_eq!(result.z1, Some(0.0));
            assert_eq!(result.z2, -1.0);
            assert_eq!(result.p_value_z2, None);
        }
    }

    #[test]
    fn invalid_inputs() {
        assert!(compute_es_backtest(&[], &[], &[], 0.95).is_err());
        assert!(compute_es_backtest(&[0.0], &[], &[2.0], 0.95).is_err());
        assert!(compute_es_backtest(&[0.0], &[1.0], &[], 0.95).is_err());
        for c in [0.0, 1.0, f64::NAN] {
            assert!(compute_es_backtest(&[0.0], &[1.0], &[2.0], c).is_err());
        }
        for x in [0.0, -1.0, f64::INFINITY, f64::NAN] {
            assert!(compute_es_backtest(&[0.0], &[x], &[2.0], 0.95).is_err());
            assert!(compute_es_backtest(&[0.0], &[1.0], &[x], 0.95).is_err());
        }
        assert!(compute_es_backtest(&[f64::NAN], &[1.0], &[2.0], 0.95).is_err());
        assert!(compute_es_backtest(&[0.0], &[2.0], &[1.0], 0.95).is_err());
    }
}

#[cfg(feature = "pg_test")]
#[pg_schema]
mod tests {
    use super::*;

    #[pg_test]
    fn test_es_backtest_sql() {
        let ok = Spi::get_one::<bool>(
            "SELECT z1 = 0 AND z2 = 0 AND p_value_z2 = 0.5 AND n_exceptions = 1
             FROM pgquant_es_backtest(ARRAY[-2,0]::float8[], ARRAY[1,1]::float8[],
                                      ARRAY[2,2]::float8[], 0.5)",
        )
        .unwrap();
        assert_eq!(ok, Some(true));
    }

    #[pg_test]
    fn test_es_backtest_sql_no_exceptions() {
        let ok = Spi::get_one::<bool>(
            "SELECT z1 IS NULL AND z2 = 1 AND p_value_z2 IS NULL AND n_exceptions = 0
             FROM pgquant_es_backtest(ARRAY[-1]::float8[], ARRAY[1]::float8[],
                                      ARRAY[2]::float8[], 0.95)",
        )
        .unwrap();
        assert_eq!(ok, Some(true));
    }

    #[pg_test(error = "ES forecast must be at least the VaR forecast")]
    fn test_es_backtest_incoherent_forecasts() {
        let _ = pgquant_es_backtest(vec![0.0], vec![2.0], vec![1.0], 0.95);
    }
}
