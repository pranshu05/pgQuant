use pgrx::prelude::*;
use statrs::distribution::{Continuous, ContinuousCDF, Normal, StudentsT};

/// Return loss VaR and ES using the same Cornish-Fisher quantile curve.
fn cornish_fisher(returns: &[f64], confidence: f64) -> Result<(f64, f64), &'static str> {
    if !(confidence > 0.0 && confidence < 1.0) {
        return Err("Confidence must be strictly between 0.0 and 1.0 (e.g., 0.95)");
    }
    if returns.len() < 4 {
        return Err("Cornish-Fisher requires at least four returns");
    }
    if returns.iter().any(|r| !r.is_finite()) {
        return Err("Returns array cannot contain NaN or infinite values");
    }
    let n = returns.len() as f64;
    let mean = returns.iter().sum::<f64>() / n;
    let ss = returns.iter().map(|x| (x - mean).powi(2)).sum::<f64>();
    let scale = (ss / n).sqrt();
    if scale <= 0.0 || !scale.is_finite() {
        return Err("Standard deviation must be strictly positive and finite");
    }
    let stddev = (ss / (n - 1.0)).sqrt();
    let mut third = 0.0;
    let mut fourth = 0.0;
    for x in returns {
        let u = (x - mean) / scale;
        third += u.powi(3);
        fourth += u.powi(4);
    }
    // Roundoff near the Gaussian limit can otherwise turn a zero
    // cubic coefficient slightly negative and fail the derivative test.
    let clean = |x: f64| {
        if x.abs() < 32.0 * f64::EPSILON {
            0.0
        } else {
            x
        }
    };
    let skew = clean(third / n);
    let excess = clean(fourth / n - 3.0);
    // q(z) = a z³ + b (z² - 1) + c z is a quantile curve only where its
    // derivative q'(z) = 3a z² + 2b z + c stays nonnegative. The function reads
    // the curve between the median (z = 0) and the requested quantile, so that
    // stretch is the one that has to be monotone: a curve that turns over inside
    // it returns a number no distribution has. Beyond the requested quantile the
    // curve enters only through the ES integral below, which is the exact
    // integral of the same polynomial, so the extra requirement there is that
    // the ES still sits at or above the VaR.
    let a = excess / 24.0 - skew * skew / 18.0;
    let b = skew / 6.0;
    let c = 1.0 - excess / 8.0 + 5.0 * skew * skew / 36.0;
    let normal =
        Normal::new(0.0, 1.0).map_err(|_| "Failed to initialize standard Normal distribution")?;
    let z = -normal.inverse_cdf(confidence);
    let derivative = |x: f64| 3.0 * a * x * x + 2.0 * b * x + c;
    let (lo, hi) = if z < 0.0 { (z, 0.0) } else { (0.0, z) };
    let mut min_derivative = derivative(lo).min(derivative(hi));
    if a != 0.0 {
        // The derivative is a parabola, so its turning point is the minimum on
        // the stretch whenever it lies inside.
        let vertex = -b / (3.0 * a);
        if vertex > lo && vertex < hi {
            min_derivative = min_derivative.min(derivative(vertex));
        }
    }
    let q = a * z.powi(3) + b * (z * z - 1.0) + c * z;
    // Integrating q(u) φ(u) up to z gives -φ(z)[a(z²+2) + bz + c].
    let tail = normal.pdf(z) / (1.0 - confidence) * (a * (z * z + 2.0) + b * z + c);
    let var = -mean - stddev * q;
    let es = -mean + stddev * tail;
    if min_derivative < 0.0 {
        return Err(
        "Cornish-Fisher curve is not monotone between the median and the requested quantile for this skewness and excess kurtosis"
    );
    }

    if !(es >= var) {
        return Err(
        "Cornish-Fisher expected shortfall falls below its VaR for this skewness and excess kurtosis; the curve is not a quantile over the tail the ES integrates"
    );
    }
    Ok((var, es))
}

#[pg_extern]
pub fn pgquant_var_cf(returns: Vec<f64>, confidence: f64) -> f64 {
    cornish_fisher(&returns, confidence)
        .unwrap_or_else(|e| pgrx::error!("{}", e))
        .0
}

#[pg_extern]
pub fn pgquant_es_cf(returns: Vec<f64>, confidence: f64) -> f64 {
    cornish_fisher(&returns, confidence)
        .unwrap_or_else(|e| pgrx::error!("{}", e))
        .1
}

/// Standalone mathematical computation for the historical VaR and ES of a
/// return series in a single pass.
///
/// Quantile convention: with `alpha = 1 - confidence`, the threshold is the
/// `k`-th smallest return where `k = max(1, round(alpha·n))` (nearest rank,
/// clamped to at least one observation); the ES averages the `k` smallest
/// returns, the VaR threshold included. This is not the same as SQL's
/// `percentile_disc`/`percentile_cont`.
///
/// One quickselect finds the k-th smallest return (the VaR threshold) and
/// partitions everything below it to the left, so the ES — the average of
/// the `k` smallest returns — needs only the left-hand sum plus the
/// threshold itself. `compute_var_historical` and `compute_es_historical`
/// are thin wrappers over this so both the scalar functions and the rolling
/// windows share exactly one implementation and one convention.
pub fn compute_var_es_historical(
    mut returns: Vec<f64>,
    confidence: f64,
) -> Result<(f64, f64), &'static str> {
    if confidence.is_nan() || confidence <= 0.0 || confidence >= 1.0 {
        return Err("Confidence must be strictly between 0.0 and 1.0 (e.g., 0.95)");
    }
    if returns.is_empty() {
        return Err("Returns array cannot be empty");
    }
    if returns.iter().any(|&r| r.is_nan() || r.is_infinite()) {
        return Err("Returns array cannot contain NaN or infinite values");
    }

    let alpha = 1.0 - confidence;
    let mut index = (alpha * returns.len() as f64).round() as usize;
    if index == 0 {
        index = 1;
    }
    let index = index.min(returns.len()) - 1;

    let (left, &mut var_threshold, _) = returns.select_nth_unstable_by(index, |a, b| {
        a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal)
    });

    let var = -var_threshold;
    let es = {
        let tail_len = index + 1;
        let left_sum: f64 = left.iter().sum();
        -(left_sum + var_threshold) / (tail_len as f64)
    };

    Ok((var, es))
}

/// Standalone mathematical computation for historical VaR.
pub fn compute_var_historical(returns: Vec<f64>, confidence: f64) -> Result<f64, &'static str> {
    compute_var_es_historical(returns, confidence).map(|(var, _)| var)
}

/// Standalone mathematical computation for historical Expected Shortfall.
pub fn compute_es_historical(returns: Vec<f64>, confidence: f64) -> Result<f64, &'static str> {
    compute_var_es_historical(returns, confidence).map(|(_, es)| es)
}

/// Computes age-weighted historical VaR and ES.
/// Returns must be ordered from oldest to newest.
/// The weighted tail includes the entire boundary observation.
pub fn compute_var_es_age_weighted(
    returns: &[f64],
    confidence: f64,
    decay: f64,
) -> Result<(f64, f64), &'static str> {
    if !(confidence > 0.0 && confidence < 1.0) {
        return Err("Confidence must be strictly between 0.0 and 1.0 (e.g., 0.95)");
    }

    if returns.is_empty() {
        return Err("Returns array cannot be empty");
    }

    if returns.iter().any(|r| !r.is_finite()) {
        return Err("Returns array cannot contain NaN or infinite values");
    }

    if !(decay > 0.0 && decay <= 1.0) {
        return Err("Decay must be strictly positive and at most 1.0");
    }

    if decay == 1.0 {
        return compute_var_es_historical(returns.to_vec(), confidence);
    }

    // Generate relative weights from newest to oldest.
    // Normalizing their sum is equivalent to the BRW formula.
    let mut weight = 1.0;
    let mut observations = Vec::with_capacity(returns.len());
    let mut total_weight = 0.0;

    for &value in returns.iter().rev() {
        if weight > 0.0 {
            observations.push((value, weight));
            total_weight += weight;
        }
        weight *= decay;
    }

    observations.sort_by(|a, b| a.0.total_cmp(&b.0));

    let target = (1.0 - confidence) * total_weight;
    let mut cumulative = 0.0;
    let mut mean = 0.0;
    let mut threshold = observations[0].0;

    for (value, weight) in observations {
        let next = cumulative + weight;

        if cumulative == 0.0 {
            mean = value;
        } else {
            mean = mean * (cumulative / next) + value * (weight / next);
        }

        cumulative = next;
        threshold = value;

        if cumulative >= target {
            break;
        }
    }

    let var = -threshold;
    let es = (-mean).max(var);

    Ok((var, es))
}

/// Computes age-weighted historical loss VaR and ES.
#[pg_extern]
pub fn pgquant_var_es_age_weighted(
    returns: Vec<f64>,
    confidence: f64,
    decay: default!(f64, 0.99),
) -> TableIterator<'static, (name!(var, f64), name!(es, f64))> {
    let result = compute_var_es_age_weighted(&returns, confidence, decay)
        .unwrap_or_else(|e| pgrx::error!("{}", e));

    TableIterator::once(result)
}

/// Computes deterministic filtered historical VaR and ES using EWMA.
///
/// Returns are standardized using one-step-ahead volatility forecasts
/// and rescaled using the forecast after the final observation.
/// Uses the same quantile and tail convention as historical VaR and ES.
pub fn compute_var_es_fhs(
    returns: &[f64],
    confidence: f64,
    lambda: f64,
) -> Result<(f64, f64), &'static str> {
    if !(confidence > 0.0 && confidence < 1.0) {
        return Err("Confidence must be strictly between 0.0 and 1.0 (e.g., 0.95)");
    }

    if returns.len() < 2 {
        return Err("FHS requires at least two returns");
    }

    if !lambda.is_finite() || lambda <= 0.0 || lambda >= 1.0 {
        return Err("Lambda must be between 0 and 1 (exclusive).");
    }

    if returns.iter().any(|r| !r.is_finite()) {
        return Err("Returns array cannot contain NaN or infinite values");
    }

    if returns.iter().all(|&r| r == returns[0]) {
        return Err("FHS requires a non-constant return series");
    }

    // Match pgquant_ewma_vol's initial variance.
    let mut variance = returns[0] * returns[0];
    let mut residuals = Vec::with_capacity(returns.len() - 1);

    for (index, &r) in returns.iter().enumerate() {
        if !variance.is_finite() {
            return Err("EWMA variance must be finite");
        }

        // The first standardized residual is an initialization artifact.
        // Skip it, and any later observation with zero forecast volatility.
        if index > 0 && variance > 0.0 {
            let residual = r / variance.sqrt();
            if !residual.is_finite() {
                return Err("Standardized returns must be finite");
            }
            residuals.push(residual);
        }

        variance = lambda * variance + (1.0 - lambda) * (r * r);
    }

    if residuals.is_empty() {
        return Err("FHS requires at least one usable standardized return");
    }

    if variance <= 0.0 || !variance.is_finite() {
        return Err("EWMA variance must be strictly positive and finite");
    }

    let forecast = variance.sqrt();
    let (var, es) = compute_var_es_historical(residuals, confidence)?;

    let filtered_var = var * forecast;
    let filtered_es = es * forecast;

    if !filtered_var.is_finite() || !filtered_es.is_finite() {
        return Err("Filtered VaR and ES must be finite");
    }

    Ok((filtered_var, filtered_es))
}

/// Standalone mathematical computation for Gaussian VaR.
pub fn compute_var_gaussian(mean: f64, stddev: f64, confidence: f64) -> Result<f64, &'static str> {
    if confidence.is_nan() || confidence <= 0.0 || confidence >= 1.0 {
        return Err("Confidence must be strictly between 0.0 and 1.0 (e.g., 0.95)");
    }
    if mean.is_nan() || mean.is_infinite() {
        return Err("Mean cannot be NaN or infinite");
    }
    if stddev <= 0.0 || stddev.is_nan() || stddev.is_infinite() {
        return Err("Standard deviation must be strictly positive and finite");
    }
    let n = Normal::new(mean, stddev).map_err(|_| "Failed to initialize Normal distribution")?;
    let alpha = 1.0 - confidence;
    Ok(-n.inverse_cdf(alpha))
}

/// Standalone mathematical computation for Gaussian Expected Shortfall.
pub fn compute_es_gaussian(mean: f64, stddev: f64, confidence: f64) -> Result<f64, &'static str> {
    if confidence.is_nan() || confidence <= 0.0 || confidence >= 1.0 {
        return Err("Confidence must be strictly between 0.0 and 1.0 (e.g., 0.95)");
    }
    if mean.is_nan() || mean.is_infinite() {
        return Err("Mean cannot be NaN or infinite");
    }
    if stddev <= 0.0 || stddev.is_nan() || stddev.is_infinite() {
        return Err("Standard deviation must be strictly positive and finite");
    }
    let alpha = 1.0 - confidence;
    let standard_normal =
        Normal::new(0.0, 1.0).map_err(|_| "Failed to initialize standard Normal distribution")?;
    let z_alpha = standard_normal.inverse_cdf(alpha);
    let phi_z = standard_normal.pdf(z_alpha);
    Ok(-mean + stddev * (phi_z / alpha))
}

/// Standalone mathematical computation for Student-t VaR.
pub fn compute_var_t(
    mean: f64,
    stddev: f64,
    dof: f64,
    confidence: f64,
) -> Result<f64, &'static str> {
    if confidence.is_nan() || confidence <= 0.0 || confidence >= 1.0 {
        return Err("Confidence must be strictly between 0.0 and 1.0 (e.g., 0.95)");
    }
    if mean.is_nan() || mean.is_infinite() {
        return Err("Mean cannot be NaN or infinite");
    }
    if stddev <= 0.0 || stddev.is_nan() || stddev.is_infinite() {
        return Err("Standard deviation must be strictly positive and finite");
    }
    if dof <= 0.0 || dof.is_nan() || dof.is_infinite() {
        return Err("Degrees of freedom must be strictly positive and finite");
    }
    let t_dist = StudentsT::new(mean, stddev, dof)
        .map_err(|_| "Failed to initialize Student-t distribution")?;
    let alpha = 1.0 - confidence;
    Ok(-t_dist.inverse_cdf(alpha))
}

/// Standalone mathematical computation for Student-t Expected Shortfall.
pub fn compute_es_t(
    mean: f64,
    stddev: f64,
    dof: f64,
    confidence: f64,
) -> Result<f64, &'static str> {
    if confidence.is_nan() || confidence <= 0.0 || confidence >= 1.0 {
        return Err("Confidence must be strictly between 0.0 and 1.0 (e.g., 0.95)");
    }
    if mean.is_nan() || mean.is_infinite() {
        return Err("Mean cannot be NaN or infinite");
    }
    if stddev <= 0.0 || stddev.is_nan() || stddev.is_infinite() {
        return Err("Standard deviation must be strictly positive and finite");
    }
    if dof <= 1.0 || dof.is_nan() || dof.is_infinite() {
        return Err("Degrees of freedom must be > 1 for Expected Shortfall to be defined");
    }
    let alpha = 1.0 - confidence;
    let standard_t = StudentsT::new(0.0, 1.0, dof)
        .map_err(|_| "Failed to initialize standard Student-t distribution")?;
    let t_alpha = standard_t.inverse_cdf(alpha);
    let f_t_alpha = standard_t.pdf(t_alpha);
    let es_standard = (f_t_alpha / alpha) * ((dof + t_alpha.powi(2)) / (dof - 1.0));
    Ok(-mean + stddev * es_standard)
}

/// Computes the historical Value at Risk (VaR) for a given array of returns.
/// `confidence` is typically 0.95 or 0.99.
/// Returns a positive number representing the loss amount (e.g. 0.05 for 5% loss).
#[pg_extern]
pub fn pgquant_var_historical(returns: Vec<f64>, confidence: f64) -> f64 {
    compute_var_historical(returns, confidence).unwrap_or_else(|e| pgrx::error!("{}", e))
}

/// Computes the historical Expected Shortfall (ES) / CVaR.
/// Averages all returns that are worse than or equal to the VaR.
/// Returns a positive number representing the expected loss magnitude.
#[pg_extern]
pub fn pgquant_es_historical(returns: Vec<f64>, confidence: f64) -> f64 {
    compute_es_historical(returns, confidence).unwrap_or_else(|e| pgrx::error!("{}", e))
}

/// Computes deterministic filtered historical Value at Risk using EWMA.
/// Returns the loss quantile rescaled by the next volatility forecast.
#[pg_extern]
pub fn pgquant_var_fhs(
    returns: Vec<f64>,
    confidence: default!(f64, 0.95),
    lambda: default!(f64, 0.94),
) -> f64 {
    compute_var_es_fhs(&returns, confidence, lambda)
        .unwrap_or_else(|e| pgrx::error!("{}", e))
        .0
}

/// Computes deterministic filtered historical Expected Shortfall using EWMA.
/// Uses the same tail convention as historical Expected Shortfall.
#[pg_extern]
pub fn pgquant_es_fhs(
    returns: Vec<f64>,
    confidence: default!(f64, 0.95),
    lambda: default!(f64, 0.94),
) -> f64 {
    compute_var_es_fhs(&returns, confidence, lambda)
        .unwrap_or_else(|e| pgrx::error!("{}", e))
        .1
}

/// Computes parametric Value at Risk (VaR) assuming a normal distribution.
/// `mean` and `stddev` are the distribution parameters (e.g. daily mean and stddev).
/// Returns a positive number representing the expected loss magnitude.
#[pg_extern]
pub fn pgquant_var_gaussian(mean: f64, stddev: f64, confidence: f64) -> f64 {
    compute_var_gaussian(mean, stddev, confidence).unwrap_or_else(|e| pgrx::error!("{}", e))
}

/// Computes parametric Expected Shortfall (ES) assuming a normal distribution.
/// Returns a positive number representing the conditional expected loss magnitude.
#[pg_extern]
pub fn pgquant_es_gaussian(mean: f64, stddev: f64, confidence: f64) -> f64 {
    compute_es_gaussian(mean, stddev, confidence).unwrap_or_else(|e| pgrx::error!("{}", e))
}

/// Computes parametric Value at Risk (VaR) assuming a Student-t distribution.
/// `mean`, `stddev` (scale), and `dof` (degrees of freedom) are the distribution parameters.
#[pg_extern]
pub fn pgquant_var_t(mean: f64, stddev: f64, dof: f64, confidence: f64) -> f64 {
    compute_var_t(mean, stddev, dof, confidence).unwrap_or_else(|e| pgrx::error!("{}", e))
}

/// Computes parametric Expected Shortfall (ES) assuming a Student-t distribution.
/// Note: dof must be > 1 for the mean (and thus ES) to exist.
#[pg_extern]
pub fn pgquant_es_t(mean: f64, stddev: f64, dof: f64, confidence: f64) -> f64 {
    compute_es_t(mean, stddev, dof, confidence).unwrap_or_else(|e| pgrx::error!("{}", e))
}

#[cfg(test)]
mod unit_tests {
    use super::*;

    #[test]
    fn test_age_weighted_hand_computed() {
        let returns = [-0.04, -0.01, -0.02];
        let (var, es) = compute_var_es_age_weighted(&returns, 0.5, 0.5).unwrap();

        assert!((var - 0.02).abs() < 1e-12);
        assert!((es - 0.024).abs() < 1e-12);
    }

    #[test]
    fn test_age_weighted_equal_weight_exact() {
        let returns = vec![-0.05, 0.02, -0.01, 0.03, -0.02];

        for confidence in [0.5, 0.75, 0.90, 0.95, 0.99] {
            assert_eq!(
                compute_var_es_age_weighted(&returns, confidence, 1.0),
                compute_var_es_historical(returns.clone(), confidence)
            );
        }
    }

    #[test]
    fn test_age_weighted_old_crash() {
        let mut returns = vec![-0.01; 100];
        returns[0] = -0.50;

        let historical = compute_var_es_historical(returns.clone(), 0.99).unwrap();

        let weighted = compute_var_es_age_weighted(&returns, 0.99, 0.99).unwrap();

        assert!(weighted.0 < historical.0);
        assert!(weighted.1 < historical.1);
    }

    #[test]
    fn test_age_weighted_recent_crash() {
        let mut returns = vec![-0.01; 100];
        returns[99] = -0.50;

        let historical = compute_var_es_historical(returns.clone(), 0.95).unwrap();

        let weighted = compute_var_es_age_weighted(&returns, 0.95, 0.01).unwrap();

        assert!(weighted.0 > historical.0);
        assert!(weighted.1 > historical.1);
    }

    #[test]
    fn test_age_weighted_monotonicity() {
        let returns = [-0.08, 0.01, -0.04, 0.02, -0.03, -0.01];

        for decay in [0.01, 0.5, 0.99, 1.0] {
            let mut previous_var = f64::NEG_INFINITY;
            let mut previous_es = f64::NEG_INFINITY;

            for confidence in [0.1, 0.5, 0.75, 0.90, 0.95, 0.99] {
                let (var, es) = compute_var_es_age_weighted(&returns, confidence, decay).unwrap();

                assert!(var >= previous_var - 1e-12);
                assert!(es >= previous_es - 1e-12);
                assert!(es >= var - 1e-12);

                previous_var = var;
                previous_es = es;
            }
        }
    }

    #[test]
    fn test_age_weighted_invalid_inputs() {
        let returns = [-0.01, 0.02];

        for decay in [-0.1, 0.0, 1.1, f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            assert!(compute_var_es_age_weighted(&returns, 0.95, decay).is_err());
        }

        for confidence in [
            -0.1,
            0.0,
            1.0,
            1.1,
            f64::NAN,
            f64::INFINITY,
            f64::NEG_INFINITY,
        ] {
            assert!(compute_var_es_age_weighted(&returns, confidence, 0.99).is_err());
        }

        assert!(compute_var_es_age_weighted(&[], 0.95, 0.99).is_err());

        for value in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            assert!(compute_var_es_age_weighted(&[0.01, value], 0.95, 0.99).is_err());
        }
    }

    #[test]
    fn test_age_weighted_single_and_constant_returns() {
        assert_eq!(
            compute_var_es_age_weighted(&[-0.02], 0.95, 0.99).unwrap(),
            (0.02, 0.02)
        );

        let (var, es) = compute_var_es_age_weighted(&[-0.02; 100], 0.95, 0.99).unwrap();

        assert!((var - 0.02).abs() < 1e-12);
        assert!((es - 0.02).abs() < 1e-12);
    }

    #[test]
    fn test_fhs_hand_computed_example() {
        // Returns: [0.02, -0.04, -0.01], lambda = 0.5.
        // Forecast variances: 0.0004, 0.0004, 0.001.
        // Usable residuals: -2, -0.01/sqrt(0.001).
        // Next forecast variance: 0.00055.
        let returns = [0.02, -0.04, -0.01];
        let (var, es) = compute_var_es_fhs(&returns, 0.5, 0.5).unwrap();

        let forecast = 0.00055_f64.sqrt();

        let expected_var = 2.0 * forecast;
        let expected_es = 2.0 * forecast;

        assert!((var - expected_var).abs() < 1e-12);
        assert!((es - expected_es).abs() < 1e-12);
    }

    #[test]
    fn test_fhs_converges_to_historical() {
        let returns = vec![0.01, -0.02, 0.03, -0.04, 0.005, -0.01];

        for confidence in [0.5, 0.90, 0.95, 0.99] {
            let historical = compute_var_es_historical(returns[1..].to_vec(), confidence).unwrap();

            let filtered = compute_var_es_fhs(&returns, confidence, 0.9999).unwrap();

            assert!((filtered.0 - historical.0).abs() < 1e-4);
            assert!((filtered.1 - historical.1).abs() < 1e-4);
        }
    }

    #[test]
    fn test_fhs_reacts_to_recent_volatility_spike() {
        let mut returns: Vec<f64> = (0..100)
            .map(|i| if i % 2 == 0 { 0.01 } else { -0.01 })
            .collect();

        returns.extend_from_slice(&[-0.08, 0.08, -0.08, 0.08]);

        let historical = compute_var_es_historical(returns.clone(), 0.95).unwrap();

        let filtered = compute_var_es_fhs(&returns, 0.95, 0.94).unwrap();

        assert!(filtered.0 > historical.0 * 1.5);
        assert!(filtered.1 > historical.1);
    }

    #[test]
    fn test_fhs_reacts_to_recent_calm_period() {
        let mut returns: Vec<f64> = (0..100)
            .map(|i| if i % 2 == 0 { 0.08 } else { -0.08 })
            .collect();

        returns.extend((0..200).map(|i| if i % 2 == 0 { 0.01 } else { -0.01 }));

        let historical = compute_var_es_historical(returns.clone(), 0.95).unwrap();

        let filtered = compute_var_es_fhs(&returns, 0.95, 0.94).unwrap();

        assert!(filtered.0 < historical.0);
        assert!(filtered.1 < historical.1);
    }

    #[test]
    fn test_fhs_invalid_return_series() {
        for returns in [
            vec![],
            vec![0.01],
            vec![0.01; 5],
            vec![0.0; 5],
            vec![0.01, f64::NAN],
            vec![0.01, f64::INFINITY],
            vec![0.01, f64::NEG_INFINITY],
            vec![0.0, 0.0, -0.02],
            vec![f64::MAX, -0.01],
        ] {
            assert!(
                compute_var_es_fhs(&returns, 0.95, 0.94).is_err(),
                "Expected error for {:?}",
                returns
            );
        }
    }

    #[test]
    fn test_fhs_accepts_zero_initial_return() {
        let returns = [0.0, -0.02, -0.01];

        let (var, es) = compute_var_es_fhs(&returns, 0.95, 0.5).unwrap();

        let expected = 0.01 / 0.0002_f64.sqrt() * 0.00015_f64.sqrt();

        assert!((var - expected).abs() < 1e-12);
        assert!((es - expected).abs() < 1e-12);
    }

    #[test]
    fn test_fhs_skips_multiple_initial_zeros() {
        let a = [0.0, -0.02, -0.01];
        let b = [0.0, 0.0, 0.0, -0.02, -0.01];

        assert_eq!(
            compute_var_es_fhs(&a, 0.95, 0.5).unwrap(),
            compute_var_es_fhs(&b, 0.95, 0.5).unwrap()
        );
    }

    #[test]
    fn test_fhs_rejects_no_usable_residuals() {
        assert_eq!(
            compute_var_es_fhs(&[0.0, 0.0, -0.02], 0.95, 0.5),
            Err("FHS requires at least one usable standardized return")
        );
    }

    #[test]
    fn test_fhs_excludes_seed_residual() {
        let (var, es) = compute_var_es_fhs(&[-0.02, 0.01], 0.95, 0.5).unwrap();

        let expected = -0.5 * 0.00025_f64.sqrt();

        assert!((var - expected).abs() < 1e-12);
        assert!((es - expected).abs() < 1e-12);
    }

    #[test]
    fn test_fhs_fixed_count_tail_with_ties() {
        let (var, es) = compute_var_es_fhs(&[1.0, -1.0, -1.0, -2.0], 0.4, 0.5).unwrap();

        let forecast = 2.5_f64.sqrt();

        assert!((var - forecast).abs() < 1e-12);
        assert!((es - 1.5 * forecast).abs() < 1e-12);
    }

    #[test]
    fn test_fhs_invalid_lambda() {
        let returns = [0.01, -0.02, 0.03];

        for lambda in [
            -0.1,
            0.0,
            1.0,
            1.1,
            f64::NAN,
            f64::INFINITY,
            f64::NEG_INFINITY,
        ] {
            assert!(compute_var_es_fhs(&returns, 0.95, lambda).is_err());
        }
    }

    #[test]
    fn test_fhs_invalid_confidence() {
        let returns = [0.01, -0.02, 0.03];

        for confidence in [
            -0.1,
            0.0,
            1.0,
            1.1,
            f64::NAN,
            f64::INFINITY,
            f64::NEG_INFINITY,
        ] {
            assert!(compute_var_es_fhs(&returns, confidence, 0.94).is_err());
        }
    }

    #[test]
    fn cf_gaussian_limit() {
        // m4/m2²=3 and m3=0.
        let x = [-1., 1., 0., 0., 0., 0.];
        let sigma = (2.0_f64 / 5.0).sqrt();
        let (var, es) = cornish_fisher(&x, 0.95).unwrap();
        assert!((var - compute_var_gaussian(0., sigma, 0.95).unwrap()).abs() < 1e-10);
        assert!((es - compute_es_gaussian(0., sigma, 0.95).unwrap()).abs() < 1e-10);
    }

    #[test]
    fn cf_skewed_median_and_tail() {
        // Sum of squares 42, third moment -7.5, excess 1. At z=0
        // VaR = sigma*S/6, ES = sigma*sqrt(2/pi)*(1-K/24+S²/36).
        let (var, es) = cornish_fisher(&[-5., 4., 1., 0., 0., 0., 0., 0.], 0.5).unwrap();
        assert!((var + 0.25453451610707084).abs() < 1e-12);
        assert!((es - 1.8940799566537931).abs() < 1e-12);
    }

    #[test]
    fn cf_rejects_invalid_inputs() {
        assert!(cornish_fisher(&[1.; 4], 0.95).is_err());
        assert!(cornish_fisher(&[0., 1., 2., f64::NAN], 0.95).is_err());
        assert!(cornish_fisher(&[0.; 3], 0.95).is_err());
        assert!(cornish_fisher(&[-1., 1., 0., 0., 0., 0.], 1.).is_err());
        assert_eq!(
            cornish_fisher(&[-1., 1., -1., 1.], 0.99).unwrap_err(),
            "Cornish-Fisher curve is not monotone between the median and the requested quantile for this skewness and excess kurtosis"
        );
    }

    #[test]
    fn cf_accepts_the_documented_example() {
        // docs/risk.md prints this series. Its excess kurtosis is negative, so
        // the cubic coefficient is negative and the old all-real-line test
        // rejected the example the documentation shipped.
        let x = [0.01, -0.02, 0.03, -0.05, 0.0, 0.02];
        let (var, es) = cornish_fisher(&x, 0.95).unwrap();
        assert!((var - 0.055_518_376_194_423_03).abs() < 1e-9);
        assert!((es - 0.066_433_097_614_639_96).abs() < 1e-9);
        assert!(es > var);
    }

    #[test]
    fn cf_accepts_near_normal_samples() {
        // Two iid normal draws. Each has a negative cubic coefficient, which the
        // old test rejected, and each is monotone from the median to the 95%
        // quantile, which is all the quantile needs.
        let n12 = [
            0.466221, -0.106427, -3.285256, -0.874536, -1.077864, 0.279081, 0.652317, 1.627132,
            0.762742, 0.413813, -0.686495, -0.094399,
        ];
        let n16 = [
            -0.978421, 0.183302, 0.105071, 0.964672, 0.647194, 1.016419, 1.971182, 0.416231,
            -0.894374, -2.046348, -0.337298, -0.241240, -0.625407, -1.261893, 0.645567, 0.824889,
        ];
        let (var, es) = cornish_fisher(&n12, 0.95).unwrap();
        assert!((var - 2.558_954_501_674_995_3).abs() < 1e-9);
        assert!((es - 3.386_991_818_261_694_9).abs() < 1e-9);
        let (var, es) = cornish_fisher(&n16, 0.95).unwrap();
        assert!((var - 1.718_710_741_718_578_7).abs() < 1e-9);
        assert!((es - 2.122_569_442_868_955_2).abs() < 1e-9);
    }

    #[test]
    fn cf_rejects_expected_shortfall_below_var() {
        let returns = [
            -0.7878, -1.4897, 0.7260, 0.6308, 0.4556, -0.5748, 1.1377, 3.3335, 0.1001, 0.4642,
            -0.8655, -0.8570, 1.6702, 2.1790, -0.3089, -0.7133, -0.9774, -0.6712, -0.0173, -1.3043,
        ];

        assert_eq!(
            cornish_fisher(&returns, 0.95).unwrap_err(),
            "Cornish-Fisher expected shortfall falls below its VaR for this skewness and excess kurtosis; the curve is not a quantile over the tail the ES integrates"
        );
    }

    #[test]
    fn cf_rejects_a_curve_that_turns_over_before_the_quantile() {
        // Skew 1.75 with excess kurtosis 2.75 bends the curve back on itself
        // between the median and the 95% quantile, so there is no quantile to
        // report at that confidence.
        let x = [
            -0.218865, 0.334945, 1.574843, -0.676603, -1.357144, 0.154185, 2.005492, 0.861165,
            0.227959, 0.466278, -0.927044, 2.199942, 5.189079, 0.590511, -1.054319, -0.081799,
            0.196597, 1.392844, 0.738373, 7.024627,
        ];
        assert_eq!(
            cornish_fisher(&x, 0.95).unwrap_err(),
            "Cornish-Fisher curve is not monotone between the median and the requested quantile for this skewness and excess kurtosis"
        );
    }

    #[test]
    fn test_combined_var_es_matches_sorted_reference() {
        // The single-pass quickselect must agree with a fully sorted
        // reference computation across window sizes and confidences.
        let windows = [
            vec![0.01, -0.02, 0.03, -0.04, 0.005, -0.001],
            vec![0.02; 100],
            vec![0.02, -0.01, 0.03, 0.0],
        ];
        for returns in windows {
            for confidence in [0.90, 0.95, 0.99] {
                let (var, es) = compute_var_es_historical(returns.clone(), confidence).unwrap();

                let mut sorted = returns.clone();
                sorted.sort_by(|a, b| a.partial_cmp(b).unwrap());
                let alpha = 1.0 - confidence;
                let mut index = (alpha * sorted.len() as f64).round() as usize;
                if index == 0 {
                    index = 1;
                }
                let index = index.min(sorted.len()) - 1;

                let expected_var = -sorted[index];
                let expected_es = -(sorted[..=index].iter().sum::<f64>() / ((index + 1) as f64));

                assert_eq!(var, expected_var);
                // The quickselect partition sums in a different order than
                // the sorted slice, so allow float dust on the ES average.
                assert!(
                    (es - expected_es).abs() < 1e-12,
                    "es = {}, expected = {}",
                    es,
                    expected_es
                );
            }
        }
    }

    #[test]
    fn test_historical_var_es() {
        let mut returns = vec![0.01; 95];
        returns.extend_from_slice(&[-0.01, -0.02, -0.03, -0.04, -0.05]);

        let var = compute_var_historical(returns.clone(), 0.95).unwrap();
        assert!((var - 0.01).abs() < 1e-6);

        let es = compute_es_historical(returns.clone(), 0.95).unwrap();
        assert!((es - 0.03).abs() < 1e-6);
    }

    #[test]
    fn test_historical_validation() {
        assert!(compute_var_historical(vec![], 0.95).is_err());
        assert!(compute_var_historical(vec![0.01, f64::NAN], 0.95).is_err());
        assert!(compute_var_historical(vec![0.01], 1.5).is_err());
        assert!(compute_var_historical(vec![0.01], -0.1).is_err());
    }

    #[test]
    fn test_gaussian_var_es() {
        let mean = 0.0;
        let stddev = 1.0;

        let var = compute_var_gaussian(mean, stddev, 0.95).unwrap();
        assert!((var - 1.64485).abs() < 1e-4);

        let es = compute_es_gaussian(mean, stddev, 0.95).unwrap();
        assert!((es - 2.0627).abs() < 1e-3);
    }

    #[test]
    fn test_gaussian_validation() {
        assert!(compute_var_gaussian(0.0, -1.0, 0.95).is_err());
        assert!(compute_var_gaussian(f64::NAN, 1.0, 0.95).is_err());
        assert!(compute_var_gaussian(0.0, 1.0, 0.0).is_err());
    }

    #[test]
    fn test_t_var_es() {
        let mean = 0.0;
        let stddev = 1.0;
        let dof = 5.0;

        let var = compute_var_t(mean, stddev, dof, 0.95).unwrap();
        assert!((var - 2.01504).abs() < 1e-4);

        let es = compute_es_t(mean, stddev, dof, 0.95).unwrap();
        assert!((es - 2.8901).abs() < 1e-3);
    }

    #[test]
    fn test_t_validation() {
        assert!(compute_var_t(0.0, 1.0, 0.0, 0.95).is_err());
        assert!(compute_var_t(0.0, 1.0, 1.0, 0.95).is_ok());
        assert!(compute_var_t(0.0, 1.0, 2.0, 0.95).is_ok());
        assert!(compute_es_t(0.0, 1.0, 1.0, 0.95).is_err());
        assert!(compute_es_t(0.0, 1.0, 1.5, 0.95).is_ok());
        assert!(compute_es_t(0.0, 1.0, 2.0, 0.95).is_ok());
    }

    #[test]
    fn test_t_dof_boundary_errors_documented_messages() {
        for dof in [f64::NEG_INFINITY, -1.0, 0.0, f64::NAN, f64::INFINITY] {
            assert_eq!(
                compute_var_t(0.0, 1.0, dof, 0.95).unwrap_err(),
                "Degrees of freedom must be strictly positive and finite"
            );
        }
        for dof in [f64::NEG_INFINITY, -1.0, 0.0, 1.0, f64::NAN, f64::INFINITY] {
            assert_eq!(
                compute_es_t(0.0, 1.0, dof, 0.95).unwrap_err(),
                "Degrees of freedom must be > 1 for Expected Shortfall to be defined"
            );
        }
    }

    #[test]
    fn test_t_large_dof_approaches_gaussian() {
        let mean = 0.001;
        let stddev = 0.015;
        for confidence in [0.90, 0.95, 0.99] {
            let t_var = compute_var_t(mean, stddev, 1_000_000.0, confidence).unwrap();
            let gaussian_var = compute_var_gaussian(mean, stddev, confidence).unwrap();
            assert!((t_var - gaussian_var).abs() < 1e-5);

            let t_es = compute_es_t(mean, stddev, 1_000_000.0, confidence).unwrap();
            let gaussian_es = compute_es_gaussian(mean, stddev, confidence).unwrap();
            assert!((t_es - gaussian_es).abs() < 2e-5);
        }
    }

    #[test]
    fn test_t_confidence_near_zero_and_one_is_finite() {
        for confidence in [1e-12, 1.0 - 1e-12] {
            let var = compute_var_t(0.0, 1.0, 5.0, confidence).unwrap();
            let es = compute_es_t(0.0, 1.0, 5.0, confidence).unwrap();
            assert!(var.is_finite());
            assert!(es.is_finite());
        }
    }

    #[test]
    fn test_t_confidence_validation() {
        for confidence in [
            f64::NEG_INFINITY,
            -0.1,
            0.0,
            1.0,
            1.1,
            f64::INFINITY,
            f64::NAN,
        ] {
            assert!(compute_var_t(0.0, 1.0, 5.0, confidence).is_err());
            assert!(compute_es_t(0.0, 1.0, 5.0, confidence).is_err());
        }
    }

    #[test]
    fn test_t_var_es_monotonic_in_confidence() {
        let confidences = [0.01, 0.50, 0.90, 0.95, 0.99];
        let mut previous_var = f64::NEG_INFINITY;
        let mut previous_es = f64::NEG_INFINITY;
        for confidence in confidences {
            let var = compute_var_t(0.0, 1.0, 5.0, confidence).unwrap();
            let es = compute_es_t(0.0, 1.0, 5.0, confidence).unwrap();
            assert!(var > previous_var);
            assert!(es > previous_es);
            previous_var = var;
            previous_es = es;
        }
    }

    #[test]
    fn test_historical_empty_single_and_constant_series() {
        assert!(compute_var_historical(Vec::new(), 0.95).is_err());

        let single = compute_var_es_historical(vec![0.0125], 0.95).unwrap();
        assert_eq!(single, (-0.0125, -0.0125));

        let constant = compute_var_es_historical(vec![0.02; 5], 0.95).unwrap();
        assert_eq!(constant, (-0.02, -0.02));
    }

    #[test]
    fn test_historical_confidence_monotonic() {
        let returns = vec![-0.05, -0.02, -0.01, 0.01, 0.02, 0.03];
        let mut previous = f64::NEG_INFINITY;
        for confidence in [0.50, 0.90, 0.95, 0.99] {
            let (var, _) = compute_var_es_historical(returns.clone(), confidence).unwrap();
            assert!(var >= previous);
            previous = var;
        }
    }
}

#[cfg(feature = "pg_test")]
#[pg_schema]
mod tests {
    use super::*;

    #[pg_test]
    fn test_pg_age_weighted_values() {
        let matches = Spi::get_one::<bool>(
            "SELECT abs(var - 0.02) < 1e-12
                 AND abs(es - 0.024) < 1e-12
             FROM pgquant_var_es_age_weighted(
                 ARRAY[-0.04,-0.01,-0.02]::float8[],
                 0.5, 0.5
             )",
        )
        .unwrap();

        assert_eq!(matches, Some(true));
    }

    #[pg_test]
    fn test_pg_age_weighted_alias_and_default() {
        let matches = Spi::get_one::<bool>(
            "SELECT a.var = b.var AND a.es = b.es
             FROM pgquant_var_es_age_weighted(
                 ARRAY[-0.04,-0.01,-0.02]::float8[], 0.95
             ) a
             CROSS JOIN pgq_var_es_age_weighted(
                 ARRAY[-0.04,-0.01,-0.02]::float8[], 0.95, 0.99
             ) b",
        )
        .unwrap();

        assert_eq!(matches, Some(true));
    }

    #[pg_test]
    fn test_pg_age_weighted_equal_weight() {
        let matches = Spi::get_one::<bool>(
            "SELECT var = pgquant_var_historical(
                 ARRAY[-0.04,-0.01,-0.02]::float8[], 0.5
             )
             AND es = pgquant_es_historical(
                 ARRAY[-0.04,-0.01,-0.02]::float8[], 0.5
             )
             FROM pgquant_var_es_age_weighted(
                 ARRAY[-0.04,-0.01,-0.02]::float8[], 0.5, 1.0
             )",
        )
        .unwrap();

        assert_eq!(matches, Some(true));
    }

    #[pg_test]
    fn test_pg_fhs_values() {
        let returns = vec![0.02, -0.04, -0.01];
        let forecast = 0.00055_f64.sqrt();

        let var = pgquant_var_fhs(returns.clone(), 0.5, 0.5);
        let es = pgquant_es_fhs(returns, 0.5, 0.5);

        assert!((var - 2.0 * forecast).abs() < 1e-12);
        assert!((es - 2.0 * forecast).abs() < 1e-12);
    }

    #[pg_test]
    fn test_pg_fhs_sql_defaults() {
        let matches = Spi::get_one::<bool>(
            "SELECT
                pgquant_var_fhs(ARRAY[0.02,-0.04,-0.01]::float8[])
                = pgquant_var_fhs(
                    ARRAY[0.02,-0.04,-0.01]::float8[], 0.95, 0.94
                )
                AND
                pgquant_es_fhs(ARRAY[0.02,-0.04,-0.01]::float8[])
                = pgquant_es_fhs(
                    ARRAY[0.02,-0.04,-0.01]::float8[], 0.95, 0.94
                )",
        )
        .unwrap();

        assert_eq!(matches, Some(true));
    }

    #[pg_test(error = "Lambda must be between 0 and 1 (exclusive).")]
    fn test_pg_fhs_invalid_lambda() {
        pgquant_var_fhs(vec![0.01, -0.02], 0.95, 1.0);
    }

    #[pg_test(error = "FHS requires at least two returns")]
    fn test_pg_fhs_empty_returns() {
        pgquant_es_fhs(vec![], 0.95, 0.94);
    }

    #[pg_test(error = "FHS requires a non-constant return series")]
    fn test_pg_fhs_constant_returns() {
        pgquant_var_fhs(vec![0.01; 5], 0.95, 0.94);
    }

    #[pg_test(error = "Returns array cannot contain NaN or infinite values")]
    fn test_pg_fhs_nonfinite_returns() {
        pgquant_es_fhs(vec![0.01, f64::NAN], 0.95, 0.94);
    }

    #[pg_test(
        error = "Cornish-Fisher expected shortfall falls below its VaR for this skewness and excess kurtosis; the curve is not a quantile over the tail the ES integrates"
    )]
    fn test_pg_cf_expected_shortfall_below_var() {
        Spi::get_one::<f64>(
            "SELECT pgquant_es_cf(
                ARRAY[
                    -0.7878, -1.4897, 0.7260, 0.6308, 0.4556,
                    -0.5748, 1.1377, 3.3335, 0.1001, 0.4642,
                    -0.8655, -0.8570, 1.6702, 2.1790, -0.3089,
                    -0.7133, -0.9774, -0.6712, -0.0173, -1.3043
                ]::double precision[],
                0.95
            )",
        )
        .unwrap();
    }

    #[pg_test]
    fn test_pg_cf() {
        let x = vec![-5., 4., 1., 0., 0., 0., 0., 0.];
        assert!(pgquant_es_cf(x.clone(), 0.95) > pgquant_var_cf(x, 0.95));
    }

    #[pg_test]
    fn test_pg_var_es() {
        let mut returns = vec![0.01; 95];
        returns.extend_from_slice(&[-0.01, -0.02, -0.03, -0.04, -0.05]);
        let var = pgquant_var_historical(returns.clone(), 0.95);
        assert!((var - 0.01).abs() < 1e-6);
    }

    #[pg_test]
    fn test_pg_t_large_dof_and_confidence() {
        let var_t = pgquant_var_t(0.0, 1.0, 1_000_000.0, 0.95);
        let var_normal = pgquant_var_gaussian(0.0, 1.0, 0.95);
        assert!((var_t - var_normal).abs() < 1e-5);

        let low = pgquant_var_t(0.0, 1.0, 5.0, 1e-12);
        let high = pgquant_var_t(0.0, 1.0, 5.0, 1.0 - 1e-12);
        assert!(low.is_finite());
        assert!(high.is_finite());
        assert!(high > low);
    }

    #[pg_test(error = "Degrees of freedom must be strictly positive and finite")]
    fn test_pg_t_var_dof_boundary() {
        pgquant_var_t(0.0, 1.0, 0.0, 0.95);
    }

    #[pg_test(error = "Degrees of freedom must be > 1 for Expected Shortfall to be defined")]
    fn test_pg_t_es_dof_boundary() {
        pgquant_es_t(0.0, 1.0, 1.0, 0.95);
    }

    #[pg_test(error = "Confidence must be strictly between 0.0 and 1.0 (e.g., 0.95)")]
    fn test_pg_t_confidence_boundary() {
        pgquant_var_t(0.0, 1.0, 5.0, 1.0);
    }

    #[pg_test]
    fn test_pg_historical_single_and_constant() {
        assert_eq!(pgquant_var_historical(vec![0.0125], 0.95), -0.0125);
        assert_eq!(pgquant_var_historical(vec![0.02; 5], 0.95), -0.02);
        assert_eq!(pgquant_es_historical(vec![0.02; 5], 0.95), -0.02);
    }
}
