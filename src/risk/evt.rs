use pgrx::prelude::*;

#[derive(Debug, Clone, Copy)]
pub struct EvtTail {
    pub threshold: f64,
    pub n_exceedances: i32,
    pub sigma: f64,
    pub xi: f64,
    pub var: f64,
    pub es: Option<f64>,
}

/// Fits a generalized Pareto distribution using the
/// Hosking-Wallis probability-weighted moments estimator.
fn fit_gpd_pwm(exceedances: &mut [f64]) -> Result<(f64, f64), String> {
    if exceedances.len() < 10 {
        return Err("GPD fitting requires at least 10 exceedances".into());
    }

    if exceedances.iter().any(|x| !x.is_finite() || *x <= 0.0) {
        return Err("GPD exceedances must be positive and finite".into());
    }

    exceedances.sort_by(f64::total_cmp);

    let n = exceedances.len() as f64;
    let scale = exceedances[exceedances.len() - 1];

    // Normalize before accumulating the moments to reduce
    // the risk of overflow.
    let a0 = exceedances.iter().map(|y| y / scale).sum::<f64>() / n;

    let a1 = exceedances
        .iter()
        .enumerate()
        .map(|(i, y)| {
            let weight = (n - 1.0 - i as f64) / (n - 1.0);
            weight * (y / scale)
        })
        .sum::<f64>()
        / n;

    let denominator = a0 - 2.0 * a1;

    if !denominator.is_finite() || denominator <= 32.0 * f64::EPSILON * a0 {
        return Err("GPD probability-weighted moments are degenerate".into());
    }

    let ratio = 2.0 * a1 / denominator;
    let xi = 1.0 - ratio;
    let sigma = scale * (a0 * ratio);

    if !sigma.is_finite() || sigma <= 0.0 || !xi.is_finite() {
        return Err("GPD fit produced invalid parameters".into());
    }

    Ok((sigma, xi))
}

/// Extrapolates VaR and ES from a fitted GPD tail.
///
/// Expected shortfall is undefined when xi >= 1.
fn extrapolate_tail(
    threshold: f64,
    sigma: f64,
    xi: f64,
    tail_probability: f64,
    confidence: f64,
) -> Result<(f64, Option<f64>), String> {
    if !threshold.is_finite()
        || threshold <= 0.0
        || !sigma.is_finite()
        || sigma <= 0.0
        || !xi.is_finite()
    {
        return Err("Invalid GPD tail parameters".into());
    }

    if !(confidence > 0.0 && confidence < 1.0) {
        return Err("Confidence must be strictly between 0.0 and 1.0".into());
    }

    if !(tail_probability > 0.0 && tail_probability <= 1.0) {
        return Err("Invalid exceedance probability".into());
    }

    if confidence <= 1.0 - tail_probability {
        return Err("Requested confidence lies inside the body of the distribution".into());
    }

    let log_ratio = tail_probability.ln() - (1.0 - confidence).ln();

    // exp_m1 avoids cancellation when xi is close to zero.
    let excess = if xi == 0.0 {
        sigma * log_ratio
    } else {
        sigma * ((xi * log_ratio).exp_m1() / xi)
    };

    let var = threshold + excess;

    if !var.is_finite() {
        return Err("EVT VaR must be finite".into());
    }

    let es = if xi >= 1.0 {
        None
    } else {
        let adjusted_scale = sigma * (xi * log_ratio).exp();
        let value = var + adjusted_scale / (1.0 - xi);

        if !value.is_finite() {
            return Err("EVT expected shortfall must be finite".into());
        }

        Some(value)
    };

    Ok((var, es))
}

/// Computes peaks-over-threshold VaR and ES using a GPD
/// fitted by probability-weighted moments.
pub fn compute_evt_tail(
    returns: &[f64],
    threshold: f64,
    confidence: f64,
) -> Result<EvtTail, String> {
    if returns.len() < 20 {
        return Err("EVT requires at least 20 returns".into());
    }

    if returns.iter().any(|r| !r.is_finite()) {
        return Err("Returns array cannot contain NaN or infinite values".into());
    }

    if !threshold.is_finite() || threshold <= 0.0 {
        return Err("EVT threshold must be positive and finite".into());
    }

    if !(confidence > 0.0 && confidence < 1.0) {
        return Err("Confidence must be strictly between 0.0 and 1.0".into());
    }

    let mut exceedances: Vec<f64> = returns
        .iter()
        .map(|r| -r)
        .filter(|loss| *loss > threshold)
        .map(|loss| loss - threshold)
        .collect();

    let count = exceedances.len();

    if count < 10 {
        return Err(format!(
            "EVT requires at least 10 exceedances: got {} at threshold {}",
            count, threshold
        ));
    }

    let tail_probability = count as f64 / returns.len() as f64;

    if confidence <= 1.0 - tail_probability {
        return Err("Requested confidence lies inside the body of the distribution".into());
    }

    let n_exceedances =
        i32::try_from(count).map_err(|_| "EVT exceedance count exceeds INTEGER range")?;

    let (sigma, xi) = fit_gpd_pwm(&mut exceedances)?;

    let (var, es) = extrapolate_tail(threshold, sigma, xi, tail_probability, confidence)?;

    Ok(EvtTail {
        threshold,
        n_exceedances,
        sigma,
        xi,
        var,
        es,
    })
}

/// Estimates tail VaR and ES using peaks over threshold
/// and a probability-weighted moments GPD fit.
///
/// ES is returned as NULL when the fitted shape xi >= 1.
/// Standard PWM on positive non-degenerate exceedances gives xi < 1
/// in exact arithmetic. A shape near one indicates the boundary of
/// the estimator's reliable range; the NULL branch is defensive.
#[allow(clippy::type_complexity)]
#[pg_extern]
pub fn pgquant_evt_tail(
    returns: Vec<f64>,
    threshold: f64,
    confidence: default!(f64, 0.99),
) -> TableIterator<
    'static,
    (
        name!(threshold, f64),
        name!(n_exceedances, i32),
        name!(sigma, f64),
        name!(xi, f64),
        name!(var, f64),
        name!(es, Option<f64>),
    ),
> {
    let result =
        compute_evt_tail(&returns, threshold, confidence).unwrap_or_else(|e| pgrx::error!("{}", e));

    TableIterator::once((
        result.threshold,
        result.n_exceedances,
        result.sigma,
        result.xi,
        result.var,
        result.es,
    ))
}

#[cfg(test)]
mod unit_tests {
    use super::*;

    // Fixed-seed inverse-CDF sampling without adding a dependency.
    fn sample_gpd(n: usize, sigma: f64, xi: f64) -> Vec<f64> {
        let mut state = 0x0123456789abcdef_u64;

        (0..n)
            .map(|_| {
                state = state
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);

                let u = ((state >> 12) as f64 + 0.5) / 4503599627370496.0;

                let t = -(-u).ln_1p();

                if xi == 0.0 {
                    sigma * t
                } else {
                    sigma * (xi * t).exp_m1() / xi
                }
            })
            .collect()
    }

    #[test]
    fn evt_recovers_gpd_parameters() {
        for xi in [-0.25, 0.0, 0.25, 0.5] {
            let sigma = 0.02;
            let mut sample = sample_gpd(50_000, sigma, xi);

            let (fitted_sigma, fitted_xi) = fit_gpd_pwm(&mut sample).unwrap();

            assert!((fitted_sigma - sigma).abs() / sigma < 0.05);
            assert!((fitted_xi - xi).abs() < 0.04);
        }
    }

    #[test]
    fn evt_exponential_tail() {
        let threshold = 0.02;
        let sigma = 0.01;

        let (var, es) = extrapolate_tail(threshold, sigma, 0.0, 0.2, 0.99).unwrap();

        let expected_var = threshold + sigma * 20.0_f64.ln();

        assert!((var - expected_var).abs() < 1e-12);
        assert!((es.unwrap() - expected_var - sigma).abs() < 1e-12);
    }

    #[test]
    fn evt_near_zero_shape_is_stable() {
        let reference = extrapolate_tail(0.02, 0.01, 0.0, 0.2, 0.99).unwrap();

        for xi in [-1e-10, 1e-10] {
            let result = extrapolate_tail(0.02, 0.01, xi, 0.2, 0.99).unwrap();

            assert!((result.0 - reference.0).abs() < 1e-10);
            assert!((result.1.unwrap() - reference.1.unwrap()).abs() < 1e-10);
        }
    }

    #[test]
    fn evt_hand_computed_tail() {
        // Tail probability ratio = 4, xi = 0.5.
        // VaR = 0.02 + (0.02 / 0.5) * (sqrt(4) - 1)
        //     = 0.06.
        // ES = 0.14.
        let (var, es) = extrapolate_tail(0.02, 0.02, 0.5, 0.2, 0.95).unwrap();

        assert!((var - 0.06).abs() < 1e-12);
        assert!((es.unwrap() - 0.14).abs() < 1e-12);
    }

    #[test]
    fn evt_infinite_mean_returns_none() {
        // Test extrapolation directly, as agreed in issue #189.
        for xi in [1.0, 1.2, 2.0] {
            let (var, es) = extrapolate_tail(0.02, 0.01, xi, 0.2, 0.99).unwrap();

            assert!(var.is_finite());
            assert!(var > 0.02);
            assert_eq!(es, None);
        }
    }

    #[test]
    fn evt_pwm_heavy_tail_limitation() {
        let mut sample = sample_gpd(10_000, 0.02, 1.2);

        let (sigma, xi) = fit_gpd_pwm(&mut sample).unwrap();

        // Standard PWM does not consistently recover a shape
        // parameter above one.
        assert!(sigma.is_finite() && sigma > 0.0);
        assert!(xi.is_finite() && xi < 1.0);
    }

    #[test]
    fn evt_rejects_confidence_inside_body() {
        let mut returns = vec![0.0; 20];
        returns.extend((1..=20).map(|i| -0.02 - i as f64 * 0.001));

        for confidence in [0.4, 0.5] {
            assert!(compute_evt_tail(&returns, 0.02, confidence)
                .unwrap_err()
                .contains("inside the body"));
        }
    }

    #[test]
    fn evt_rejects_insufficient_returns() {
        assert!(compute_evt_tail(&[], 0.02, 0.99).is_err());
        assert!(compute_evt_tail(&[-0.03; 19], 0.02, 0.99).is_err());
    }

    #[test]
    fn evt_rejects_insufficient_exceedances() {
        let mut returns = vec![0.0; 20];
        returns.extend([-0.03; 9]);

        let error = compute_evt_tail(&returns, 0.02, 0.99).unwrap_err();

        assert!(error.contains("got 9"));
        assert!(error.contains("0.02"));

        assert!(compute_evt_tail(&returns, 1.0, 0.99)
            .unwrap_err()
            .contains("got 0"));
    }

    #[test]
    fn evt_rejects_invalid_thresholds() {
        for threshold in [0.0, -0.01, f64::NAN, f64::INFINITY] {
            assert!(compute_evt_tail(&[-0.03; 30], threshold, 0.99).is_err());
        }
    }

    #[test]
    fn evt_rejects_invalid_confidence() {
        for confidence in [-0.1, 0.0, 1.0, 1.1, f64::NAN, f64::INFINITY] {
            assert!(compute_evt_tail(&[-0.03; 30], 0.02, confidence).is_err());
        }
    }

    #[test]
    fn evt_rejects_nonfinite_returns() {
        for invalid in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            let mut returns = vec![-0.03; 30];
            returns[0] = invalid;

            assert!(compute_evt_tail(&returns, 0.02, 0.99)
                .unwrap_err()
                .contains("NaN or infinite"));
        }
    }

    #[test]
    fn evt_rejects_constant_exceedances() {
        assert!(compute_evt_tail(&[-0.03; 30], 0.02, 0.99)
            .unwrap_err()
            .contains("degenerate"));
    }

    #[test]
    fn evt_comparison_with_historical() {
        let mut returns = vec![0.0; 8_000];

        returns.extend(
            sample_gpd(2_000, 0.02, 0.5)
                .into_iter()
                .map(|y| -(0.02 + y)),
        );

        let evt = compute_evt_tail(&returns, 0.02, 0.99).unwrap();

        let (historical_var, historical_es) =
            crate::risk::var_es::compute_var_es_historical(returns, 0.99).unwrap();

        assert_eq!(evt.n_exceedances, 2_000);

        assert!((evt.var - 0.14795394003982215).abs() < 1e-10);
        assert!((evt.es.unwrap() - 0.29168399503553705).abs() < 1e-10);

        assert!((historical_var - 0.14974809633317562).abs() < 1e-10);
        assert!((historical_es - 0.2833196334367425).abs() < 1e-10);
    }
}

#[cfg(any(test, feature = "pg_test"))]
#[pg_schema]
mod tests {
    use super::*;

    #[pg_test]
    fn pg_evt_sql_columns_and_values() {
        let valid = Spi::get_one::<bool>(
            "WITH r AS (
                SELECT array_agg(
                    -i::float8 / 1000.0 ORDER BY i
                ) AS returns
                FROM generate_series(1, 40) AS g(i)
             )
             SELECT count(*) = 1
                AND bool_and(
                    e.threshold = 0.02::float8
                    AND e.n_exceedances = 20
                    AND e.sigma > 0
                    AND e.var > e.threshold
                    AND e.es >= e.var
                    AND pg_typeof(e.threshold) = 'float8'::regtype
                    AND pg_typeof(e.n_exceedances) = 'integer'::regtype
                    AND pg_typeof(e.sigma) = 'float8'::regtype
                    AND pg_typeof(e.xi) = 'float8'::regtype
                    AND pg_typeof(e.var) = 'float8'::regtype
                    AND pg_typeof(e.es) = 'float8'::regtype
                )
             FROM r
             CROSS JOIN LATERAL
                pgquant_evt_tail(r.returns, 0.02, 0.99) AS e",
        )
        .unwrap();

        assert_eq!(valid, Some(true));
    }

    #[pg_test]
    fn pg_evt_sql_default_confidence() {
        let valid = Spi::get_one::<bool>(
            "WITH r AS (
                SELECT array_agg(
                    -i::float8 / 1000.0 ORDER BY i
                ) AS returns
                FROM generate_series(1, 40) AS g(i)
             )
             SELECT to_jsonb(a) = to_jsonb(b)
             FROM r
             CROSS JOIN LATERAL
                pgquant_evt_tail(r.returns, 0.02) AS a
             CROSS JOIN LATERAL
                pgquant_evt_tail(r.returns, 0.02, 0.99) AS b",
        )
        .unwrap();

        assert_eq!(valid, Some(true));
    }

    #[pg_test]
    fn pg_evt_alias_equivalence() {
        let valid = Spi::get_one::<bool>(
            "WITH r AS (
                SELECT array_agg(
                    -i::float8 / 1000.0 ORDER BY i
                ) AS returns
                FROM generate_series(1, 40) AS g(i)
             )
             SELECT to_jsonb(a) = to_jsonb(b)
                AND to_jsonb(a) = to_jsonb(c)
             FROM r
             CROSS JOIN LATERAL
                pgquant_evt_tail(r.returns, 0.02, 0.99) AS a
             CROSS JOIN LATERAL
                pgq_evt_tail(r.returns, 0.02, 0.99) AS b
             CROSS JOIN LATERAL
                pgq_evt_tail(r.returns, 0.02) AS c",
        )
        .unwrap();

        assert_eq!(valid, Some(true));
    }

    #[pg_test(error = "EVT requires at least 20 returns")]
    fn pg_evt_insufficient_returns() {
        let _ = pgquant_evt_tail(vec![-0.03; 19], 0.02, 0.99);
    }

    #[pg_test(error = "EVT threshold must be positive and finite")]
    fn pg_evt_invalid_threshold() {
        let _ = pgquant_evt_tail(vec![-0.03; 30], 0.0, 0.99);
    }

    #[pg_test(error = "EVT requires at least 10 exceedances: got 0 at threshold 1")]
    fn pg_evt_insufficient_exceedances() {
        let _ = pgquant_evt_tail(vec![-0.03; 30], 1.0, 0.99);
    }

    #[pg_test(error = "Returns array cannot contain NaN or infinite values")]
    fn pg_evt_nonfinite_returns() {
        let mut returns = vec![-0.03; 30];
        returns[0] = f64::NAN;

        let _ = pgquant_evt_tail(returns, 0.02, 0.99);
    }

    #[pg_test(error = "Requested confidence lies inside the body of the distribution")]
    fn pg_evt_confidence_inside_body() {
        let mut returns = vec![0.0; 20];
        returns.extend((1..=20).map(|i| -0.02 - i as f64 * 0.001));

        let _ = pgquant_evt_tail(returns, 0.02, 0.5);
    }
}
