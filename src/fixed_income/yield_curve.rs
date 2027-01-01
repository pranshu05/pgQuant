use pgrx::prelude::*;

const LAMBDA_GRID_POINTS: usize = 320;
const LAMBDA_REFINE_STEPS: usize = 80;

/// Fitted (beta0, beta1, beta2, lambda, rmse).
type NsFit = (f64, f64, f64, f64, f64);

/// Nelson-Siegel factor loadings for the slope and curvature terms.
fn loadings(tau: f64, lambda: f64) -> (f64, f64) {
    if tau == 0.0 {
        return (1.0, 0.0);
    }
    let x = tau / lambda;
    // exp_m1 keeps the slope loading accurate for very small tau / lambda.
    let slope = -(-x).exp_m1() / x;
    (slope, slope - (-x).exp())
}

fn ns_yield_value(
    tau: f64,
    beta0: f64,
    beta1: f64,
    beta2: f64,
    lambda: f64,
) -> Result<f64, String> {
    if !tau.is_finite() || tau < 0.0 {
        return Err("tau must be finite and non-negative".to_string());
    }
    if !beta0.is_finite() || !beta1.is_finite() || !beta2.is_finite() {
        return Err("beta0, beta1 and beta2 must be finite".to_string());
    }
    if !lambda.is_finite() || lambda <= 0.0 {
        return Err("lambda must be finite and positive".to_string());
    }
    let (slope, curvature) = loadings(tau, lambda);
    let value = beta0 + beta1 * slope + beta2 * curvature;
    if !value.is_finite() {
        return Err("Nelson-Siegel yield is not finite".to_string());
    }
    Ok(value)
}

/// Ordinary least squares for the betas at a fixed lambda.
///
/// Returns the betas and the sum of squared residuals, or `None` when the
/// design is (numerically) singular at this lambda.
fn ols_betas(maturities: &[f64], yields: &[f64], lambda: f64) -> Option<([f64; 3], f64)> {
    let mut xtx = [[0.0; 3]; 3];
    let mut xty = [0.0; 3];
    for (&tau, &y) in maturities.iter().zip(yields) {
        let (slope, curvature) = loadings(tau, lambda);
        let row = [1.0, slope, curvature];
        for i in 0..3 {
            xty[i] += row[i] * y;
            for j in 0..3 {
                xtx[i][j] += row[i] * row[j];
            }
        }
    }

    // Solve the 3x3 normal equations by Gauss-Jordan with partial pivoting.
    let scale = (0..3).map(|i| xtx[i][i].abs()).fold(0.0, f64::max);
    if scale == 0.0 || !scale.is_finite() {
        return None;
    }
    let mut a = [[0.0; 4]; 3];
    for i in 0..3 {
        a[i][..3].copy_from_slice(&xtx[i]);
        a[i][3] = xty[i];
    }
    for col in 0..3 {
        let pivot = (col..3).max_by(|&r1, &r2| a[r1][col].abs().total_cmp(&a[r2][col].abs()))?;
        if a[pivot][col].abs() <= scale * 1e-12 {
            return None;
        }
        a.swap(col, pivot);
        let divisor = a[col][col];
        for value in &mut a[col][col..] {
            *value /= divisor;
        }
        for row in 0..3 {
            if row != col {
                let factor = a[row][col];
                for j in col..4 {
                    a[row][j] -= factor * a[col][j];
                }
            }
        }
    }
    let betas = [a[0][3], a[1][3], a[2][3]];
    if betas.iter().any(|b| !b.is_finite()) {
        return None;
    }

    let mut sse = 0.0;
    for (&tau, &y) in maturities.iter().zip(yields) {
        let (slope, curvature) = loadings(tau, lambda);
        let fitted = betas[0] + betas[1] * slope + betas[2] * curvature;
        sse += (y - fitted).powi(2);
    }
    if !sse.is_finite() {
        return None;
    }
    Some((betas, sse))
}

fn ns_fit_value(maturities: &[f64], yields: &[f64]) -> Result<NsFit, String> {
    if maturities.len() != yields.len() {
        return Err("maturities and yields must have the same length".to_string());
    }
    if maturities.len() < 4 {
        return Err(
            "at least 4 observations are required to fit a Nelson-Siegel curve".to_string(),
        );
    }
    if maturities.iter().any(|t| !t.is_finite() || *t < 0.0) {
        return Err("maturities must be finite and non-negative".to_string());
    }
    if yields.iter().any(|y| !y.is_finite()) {
        return Err("yields must be finite".to_string());
    }
    let mut sorted = maturities.to_vec();
    sorted.sort_by(|a, b| a.total_cmp(b));
    let distinct = 1 + sorted.windows(2).filter(|w| w[0] != w[1]).count();
    if distinct < 4 {
        return Err("at least 4 distinct maturities are required".to_string());
    }

    // Grid search over log(lambda); the betas are linear given lambda, so each
    // grid point is solved exactly by OLS. A golden-section refinement around
    // the best grid point then sharpens lambda beyond the grid resolution.
    let min_positive = sorted.iter().copied().find(|t| *t > 0.0).unwrap_or(1.0);
    let max_maturity = sorted[sorted.len() - 1];
    let log_lo = (min_positive * 0.01).ln();
    let log_hi = (max_maturity * 10.0).ln();
    let step = (log_hi - log_lo) / (LAMBDA_GRID_POINTS - 1) as f64;

    let mut best: Option<([f64; 3], f64, f64)> = None;
    for i in 0..LAMBDA_GRID_POINTS {
        let lambda = (log_lo + step * i as f64).exp();
        if let Some((betas, sse)) = ols_betas(maturities, yields, lambda) {
            if best.as_ref().is_none_or(|(_, best_sse, _)| sse < *best_sse) {
                best = Some((betas, sse, lambda));
            }
        }
    }
    let (mut betas, mut sse, mut lambda) = best
        .ok_or_else(|| "could not fit a Nelson-Siegel curve: the design is singular".to_string())?;

    let sse_at = |log_lambda: f64| -> f64 {
        ols_betas(maturities, yields, log_lambda.exp())
            .map(|(_, s)| s)
            .unwrap_or(f64::INFINITY)
    };
    let inv_phi = (5.0_f64.sqrt() - 1.0) / 2.0;
    let (mut lo, mut hi) = (lambda.ln() - step, lambda.ln() + step);
    let mut c = hi - inv_phi * (hi - lo);
    let mut d = lo + inv_phi * (hi - lo);
    let (mut fc, mut fd) = (sse_at(c), sse_at(d));
    for _ in 0..LAMBDA_REFINE_STEPS {
        if fc < fd {
            hi = d;
            d = c;
            fd = fc;
            c = hi - inv_phi * (hi - lo);
            fc = sse_at(c);
        } else {
            lo = c;
            c = d;
            fc = fd;
            d = lo + inv_phi * (hi - lo);
            fd = sse_at(d);
        }
    }
    let refined_lambda = ((lo + hi) / 2.0).exp();
    if let Some((refined_betas, refined_sse)) = ols_betas(maturities, yields, refined_lambda) {
        if refined_sse < sse {
            betas = refined_betas;
            sse = refined_sse;
            lambda = refined_lambda;
        }
    }

    let rmse = (sse / maturities.len() as f64).sqrt();
    if !rmse.is_finite() {
        return Err("Nelson-Siegel fit is not finite".to_string());
    }
    Ok((betas[0], betas[1], betas[2], lambda, rmse))
}

/// Nelson-Siegel yield at maturity `tau` (years) for the given parameters.
/// Yields are decimals (0.04 = 4%). At `tau = 0` this is `beta0 + beta1`;
/// as `tau` grows it tends to `beta0`.
#[pg_extern]
pub fn pgquant_ns_yield(tau: f64, beta0: f64, beta1: f64, beta2: f64, lambda: f64) -> f64 {
    ns_yield_value(tau, beta0, beta1, beta2, lambda).unwrap_or_else(|e| panic!("{e}"))
}

/// Fit a Nelson-Siegel curve to observed (maturity, yield) pairs.
/// Maturities are in years and yields are decimals (0.04 = 4%).
#[pg_extern]
pub fn pgquant_ns_fit(
    maturities: Vec<f64>,
    yields: Vec<f64>,
) -> TableIterator<
    'static,
    (
        name!(beta0, f64),
        name!(beta1, f64),
        name!(beta2, f64),
        name!(lambda, f64),
        name!(rmse, f64),
    ),
> {
    let (beta0, beta1, beta2, lambda, rmse) =
        ns_fit_value(&maturities, &yields).unwrap_or_else(|e| panic!("{e}"));
    TableIterator::once((beta0, beta1, beta2, lambda, rmse))
}

#[cfg(test)]
mod unit_tests {
    use super::*;

    fn assert_close(actual: f64, expected: f64, tolerance: f64) {
        assert!(
            (actual - expected).abs() < tolerance,
            "expected {expected}, got {actual}"
        );
    }

    #[test]
    fn yield_limits_and_known_point() {
        // tau = 0 gives beta0 + beta1, and a very long maturity tends to beta0.
        assert_close(
            ns_yield_value(0.0, 0.04, 0.01, -0.02, 1.5).unwrap(),
            0.05,
            1e-12,
        );
        assert_close(
            ns_yield_value(1e9, 0.04, 0.01, -0.02, 1.5).unwrap(),
            0.04,
            1e-9,
        );
        // At tau = lambda the loadings are 1 - 1/e and 1 - 2/e.
        assert_close(
            ns_yield_value(1.5, 0.04, 0.01, -0.02, 1.5).unwrap(),
            0.04103638323514327,
            1e-12,
        );
    }

    #[test]
    fn fit_recovers_exact_curve() {
        let maturities = [0.25, 0.5, 1.0, 2.0, 3.0, 5.0, 7.0, 10.0, 20.0, 30.0];
        let yields: Vec<f64> = maturities
            .iter()
            .map(|&tau| ns_yield_value(tau, 0.04, 0.01, -0.02, 1.5).unwrap())
            .collect();
        let (beta0, beta1, beta2, lambda, rmse) = ns_fit_value(&maturities, &yields).unwrap();
        assert_close(beta0, 0.04, 1e-6);
        assert_close(beta1, 0.01, 1e-6);
        assert_close(beta2, -0.02, 1e-6);
        assert_close(lambda, 1.5, 1e-3);
        assert!(rmse < 1e-9, "rmse should be ~0, got {rmse}");
    }

    #[test]
    fn fit_flat_curve() {
        let maturities = [0.25, 1.0, 2.0, 5.0, 10.0, 30.0];
        let yields = [0.03; 6];
        let (beta0, beta1, beta2, lambda, rmse) = ns_fit_value(&maturities, &yields).unwrap();
        assert!(rmse < 1e-9, "rmse should be ~0, got {rmse}");
        let fitted = ns_yield_value(5.0, beta0, beta1, beta2, lambda).unwrap();
        assert_close(fitted, 0.03, 1e-9);
    }

    #[test]
    fn fit_rejects_invalid_input() {
        assert!(ns_fit_value(&[1.0, 2.0, 3.0, 5.0], &[0.03, 0.03, 0.03]).is_err());
        assert!(ns_fit_value(&[1.0, 2.0, 3.0], &[0.03, 0.03, 0.03]).is_err());
        assert!(ns_fit_value(&[1.0, 1.0, 2.0, 3.0], &[0.03; 4]).is_err());
        assert!(ns_fit_value(&[-1.0, 2.0, 3.0, 5.0], &[0.03; 4]).is_err());
        assert!(ns_fit_value(&[1.0, 2.0, 3.0, 5.0], &[0.03, f64::NAN, 0.03, 0.03]).is_err());
        assert!(ns_fit_value(&[1.0, 2.0, 3.0, f64::INFINITY], &[0.03; 4]).is_err());
    }

    #[test]
    fn yield_rejects_invalid_input() {
        assert!(ns_yield_value(-1.0, 0.04, 0.01, -0.02, 1.5).is_err());
        assert!(ns_yield_value(1.0, 0.04, 0.01, -0.02, 0.0).is_err());
        assert!(ns_yield_value(1.0, 0.04, 0.01, -0.02, -1.5).is_err());
        assert!(ns_yield_value(1.0, f64::NAN, 0.01, -0.02, 1.5).is_err());
        assert!(ns_yield_value(f64::INFINITY, 0.04, 0.01, -0.02, 1.5).is_err());
    }
}

#[cfg(feature = "pg_test")]
#[pg_schema]
mod tests {
    use pgrx::prelude::*;

    fn assert_close(actual: f64, expected: f64, tolerance: f64) {
        assert!(
            (actual - expected).abs() < tolerance,
            "expected {expected}, got {actual}"
        );
    }

    #[pg_test]
    fn test_pgquant_ns_yield_and_fit() {
        let short = Spi::get_one::<f64>("SELECT pgquant_ns_yield(0, 0.04, 0.01, -0.02, 1.5)")
            .expect("query should succeed")
            .expect("value should not be null");
        assert_close(short, 0.05, 1e-12);

        let query = concat!(
            "SELECT beta0 FROM pgquant_ns_fit(",
            "ARRAY[0.25, 0.5, 1.0, 2.0, 5.0, 10.0, 30.0], ",
            "ARRAY(SELECT pgquant_ns_yield(t, 0.04, 0.01, -0.02, 1.5) ",
            "FROM unnest(ARRAY[0.25, 0.5, 1.0, 2.0, 5.0, 10.0, 30.0]) ",
            "WITH ORDINALITY AS u(t, ord) ORDER BY ord))"
        );
        let beta0 = Spi::get_one::<f64>(query)
            .expect("query should succeed")
            .expect("value should not be null");
        assert_close(beta0, 0.04, 1e-6);
    }
}
