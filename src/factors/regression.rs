use nalgebra::{DMatrix, DVector};
use pgrx::prelude::*;
use statrs::distribution::{ContinuousCDF, StudentsT};

/// Per-term coefficient and inference result from an OLS factor regression.
#[derive(Debug, Clone, PartialEq)]
pub struct FactorRegressionTerm {
    pub term: String,
    pub estimate: f64,
    pub std_error: f64,
    pub t_stat: f64,
    pub p_value: f64,
}

/// Complete output of an OLS factor regression with intercept, shared by
/// [`pgquant_factor_regression`] and [`pgquant_factor_regression_stats`].
#[derive(Debug, Clone, PartialEq)]
pub struct FactorRegressionResult {
    pub terms: Vec<FactorRegressionTerm>,
    pub n_obs: i32,
    pub r_squared: f64,
    pub adj_r_squared: f64,
    pub residual_std_error: f64,
}

// Determine a binary exponent without squaring the input.
fn binary_exponent(value: f64) -> i32 {
    let bits = value.abs().to_bits();
    let exponent = ((bits >> 52) & 0x7ff) as i32;

    if exponent != 0 {
        exponent - 1023
    } else if bits == 0 {
        0
    } else {
        63 - bits.leading_zeros() as i32 - 1074
    }
}

// Apply binary scaling in bounded steps.
fn scale_pow2(mut value: f64, mut exponent: i32) -> f64 {
    if (-512..=512).contains(&exponent) {
        return value * f64::from_bits(((exponent + 1023) as u64) << 52);
    }

    while exponent > 512 {
        value *= 2.0_f64.powi(512);
        exponent -= 512;
    }

    while exponent < -512 {
        value *= 2.0_f64.powi(-512);
        exponent += 512;
    }

    value * 2.0_f64.powi(exponent)
}

// Represent a finite binary64 value exactly as an integer
// significand multiplied by an integral power of two.
fn exact_dyadic(value: f64) -> (i128, i32) {
    if value == 0.0 {
        return (0, 0);
    }

    let bits = value.to_bits();
    let raw_exp = ((bits >> 52) & 0x7ff) as i32;
    let fraction = bits & ((1_u64 << 52) - 1);

    let (mut significand, mut exponent) = if raw_exp == 0 {
        (fraction, -1074)
    } else {
        (fraction | (1_u64 << 52), raw_exp - 1075)
    };

    let trailing = significand.trailing_zeros();

    significand >>= trailing;
    exponent += trailing as i32;

    let signed = if value.is_sign_negative() {
        -(significand as i128)
    } else {
        significand as i128
    };

    (signed, exponent)
}

// Refuse certification whenever the bounded integer arithmetic
// cannot represent an exact product or aligned sum.
fn exact_zero_sum(terms: &[(i128, i32)]) -> Option<bool> {
    let minimum = terms
        .iter()
        .filter(|(m, _)| *m != 0)
        .map(|(_, e)| *e)
        .min()
        .unwrap_or(0);

    let mut total = 0_i128;

    for &(m, e) in terms {
        if m == 0 {
            continue;
        }

        let shift = u32::try_from(e - minimum).ok()?;

        if shift >= 127 {
            return None;
        }

        let aligned = m.checked_mul(1_i128 << shift)?;
        total = total.checked_add(aligned)?;
    }

    Some(total == 0)
}

fn exact_fit_certificate(response: &[f64], factors: &[f64], coefficients: &[f64]) -> Option<bool> {
    if coefficients.iter().any(|v| !v.is_finite()) {
        return Some(false);
    }

    let k = coefficients.len() - 1;
    let intercept = exact_dyadic(coefficients[0]);

    for (row, &target) in response.iter().enumerate() {
        let mut terms = Vec::with_capacity(k + 2);

        terms.push(intercept);

        for j in 0..k {
            let (a, ae) = exact_dyadic(factors[row * k + j]);
            let (b, be) = exact_dyadic(coefficients[j + 1]);

            terms.push((a.checked_mul(b)?, ae + be));
        }

        let (m, e) = exact_dyadic(target);
        terms.push((-m, e));

        if !exact_zero_sum(&terms)? {
            return Some(false);
        }
    }

    Some(true)
}

fn certified_result(estimates: Vec<f64>, n_obs: i32) -> FactorRegressionResult {
    let terms = estimates
        .into_iter()
        .enumerate()
        .map(|(j, estimate)| {
            let (t_stat, p_value) = if estimate == 0.0 {
                (f64::NAN, f64::NAN)
            } else if estimate > 0.0 {
                (f64::INFINITY, 0.0)
            } else {
                (f64::NEG_INFINITY, 0.0)
            };

            FactorRegressionTerm {
                term: if j == 0 {
                    "intercept".to_string()
                } else {
                    format!("factor_{j}")
                },
                estimate,
                std_error: 0.0,
                t_stat,
                p_value,
            }
        })
        .collect();

    FactorRegressionResult {
        terms,
        n_obs,
        r_squared: 1.0,
        adj_r_squared: 1.0,
        residual_std_error: 0.0,
    }
}

/// Standalone mathematical computation for OLS factor regression with an
/// intercept: `y = alpha + X * beta + eps`.
///
/// `factor_returns` is a row-major `T x K` matrix flattened into a 1D slice,
/// with row `t` aligned to `asset_returns[t]`, where `K = n_factors >= 1` and
/// `T > K + 1`.
pub fn compute_factor_regression(
    asset_returns: &[f64],
    factor_returns: &[f64],
    n_factors: i32,
) -> Result<FactorRegressionResult, &'static str> {
    compute_factor_regression_impl(asset_returns, factor_returns, n_factors, None)
}

/// OLS factor regression with Newey-West HAC inference.
pub fn compute_factor_regression_hac(
    asset_returns: &[f64],
    factor_returns: &[f64],
    n_factors: i32,
    max_lag: i32,
) -> Result<FactorRegressionResult, &'static str> {
    compute_factor_regression_impl(asset_returns, factor_returns, n_factors, Some(max_lag))
}

/// HAC factor regression with observations sorted by date.
pub fn compute_factor_regression_hac_dated(
    asset_returns: &[f64],
    factor_returns: &[f64],
    n_factors: i32,
    max_lag: i32,
    dates: &[pgrx::datum::Date],
) -> Result<FactorRegressionResult, &'static str> {
    let t = asset_returns.len();

    if dates.len() != t {
        return Err("Dates length must equal asset_returns length");
    }

    if n_factors < 1 {
        return Err("Number of factors must be at least 1");
    }

    let k = n_factors as usize;
    let expected_len = t
        .checked_mul(k)
        .ok_or("Factor matrix dimensions overflow")?;

    if factor_returns.len() != expected_len {
        return Err("Factor returns length must equal asset_returns.len() * n_factors");
    }

    let mut order: Vec<usize> = (0..t).collect();
    order.sort_unstable_by_key(|&i| i32::from(dates[i]));

    if order
        .windows(2)
        .any(|w| i32::from(dates[w[0]]) == i32::from(dates[w[1]]))
    {
        return Err("Duplicate dates are not allowed");
    }

    let mut sorted_assets = Vec::with_capacity(t);
    let mut sorted_factors = Vec::with_capacity(expected_len);

    for i in order {
        sorted_assets.push(asset_returns[i]);
        sorted_factors.extend_from_slice(&factor_returns[i * k..(i + 1) * k]);
    }

    compute_factor_regression_hac(&sorted_assets, &sorted_factors, n_factors, max_lag)
}

/// Bartlett-weighted HAC standard errors in normalized QR coordinates.
///
/// Summing squared overlapping windows of the coefficient influence
/// scores gives the diagonal of the Bartlett sandwich covariance
/// without subtracting potentially large covariance terms.
fn hac_standard_errors(
    q: &DMatrix<f64>,
    r_inv: &DMatrix<f64>,
    residuals: &DVector<f64>,
    lag: usize,
) -> Vec<f64> {
    let n = residuals.len();
    let p = r_inv.nrows();
    let width = lag + 1;
    let influence = r_inv * q.transpose();
    let correction = (n as f64 / (n - p) as f64).sqrt();
    let denominator = (width as f64).sqrt();

    (0..p)
        .map(|j| {
            let scores: Vec<f64> = (0..n).map(|i| influence[(j, i)] * residuals[i]).collect();

            let mut sum = 0.0_f64;
            let mut compensation = 0.0_f64;
            let mut norm = 0.0_f64;

            for i in 0..(n + lag) {
                let incoming = scores.get(i).copied().unwrap_or(0.0);
                let outgoing = if i >= width { scores[i - width] } else { 0.0 };

                for value in [incoming, -outgoing] {
                    let next = sum + value;
                    compensation += if sum.abs() >= value.abs() {
                        (sum - next) + value
                    } else {
                        (value - next) + sum
                    };
                    sum = next;
                }

                norm = norm.hypot((sum + compensation) / denominator);
            }

            norm * correction
        })
        .collect()
}

fn compute_factor_regression_impl(
    asset_returns: &[f64],
    factor_returns: &[f64],
    n_factors: i32,
    max_lag: Option<i32>,
) -> Result<FactorRegressionResult, &'static str> {
    if n_factors < 1 {
        return Err("Number of factors must be at least 1");
    }
    let k = n_factors as usize;
    let t = asset_returns.len();

    let expected_len = t
        .checked_mul(k)
        .ok_or("Factor matrix dimensions overflow")?;
    if factor_returns.len() != expected_len {
        return Err("Factor returns length must equal asset_returns.len() * n_factors");
    }
    if t <= k + 1 {
        return Err("Number of observations must be greater than n_factors + 1");
    }
    let n_obs = i32::try_from(t).map_err(|_| "Number of observations exceeds i32::MAX")?;

    if let Some(lag) = max_lag {
        if lag < 0 || lag as usize >= t {
            return Err("Maximum lag must be between 0 and n_obs - 1");
        }
    }

    if asset_returns.iter().any(|r| !r.is_finite()) {
        return Err("Asset returns array cannot contain NaN or infinite values");
    }
    if factor_returns.iter().any(|f| !f.is_finite()) {
        return Err("Factor returns array cannot contain NaN or infinite values");
    }

    let p = k + 1;

    let mut x = DMatrix::<f64>::zeros(t, p);
    let mut exponents = vec![0; p];

    x.column_mut(0).fill(1.0);

    let mut column_maxima = vec![0.0_f64; k];

    for row in factor_returns.chunks_exact(k) {
        for (maximum, &value) in column_maxima.iter_mut().zip(row) {
            *maximum = maximum.max(value.abs());
        }
    }

    for (j, column_exp) in exponents.iter_mut().enumerate().skip(1) {
        let offset = j - 1;

        let maximum = column_maxima[offset];

        let exponent = binary_exponent(maximum);
        *column_exp = exponent;

        let shift = -exponent;
        let mut column = x.column_mut(j);

        // Cache an exactly representable power of two.
        if (-1022..=1023).contains(&shift) {
            let multiplier = f64::from_bits(((shift + 1023) as u64) << 52);

            for (dst, &value) in column
                .iter_mut()
                .zip(factor_returns.iter().skip(offset).step_by(k))
            {
                *dst = value * multiplier;
            }
        } else {
            // Preserve the bounded-step path for extreme
            // binary exponents, including subnormal inputs.
            for (dst, &value) in column
                .iter_mut()
                .zip(factor_returns.iter().skip(offset).step_by(k))
            {
                *dst = scale_pow2(value, shift);
            }
        }
    }

    let response_max = asset_returns.iter().fold(0.0_f64, |a, &v| a.max(v.abs()));

    let response_exp = binary_exponent(response_max);
    let shift = -response_exp;

    let y = if (-1022..=1023).contains(&shift) {
        let multiplier = f64::from_bits(((shift + 1023) as u64) << 52);

        DVector::from_iterator(t, asset_returns.iter().map(|&v| v * multiplier))
    } else {
        DVector::from_iterator(t, asset_returns.iter().map(|&v| scale_pow2(v, shift)))
    };

    // Solve via thin QR decomposition to avoid squaring the condition number
    // of X while obtaining (X'X)^-1 = R^-1 (R^-1)^T.
    let qr = x.clone().qr();
    let q = qr.q();
    let r = qr.r();

    for j in 0..p {
        let col_norm = x.column(j).norm();
        if col_norm == 0.0 || r[(j, j)].abs() <= 1e-12 * col_norm {
            return Err("Factor matrix is singular or collinear; regression is not identified");
        }
    }

    // An exactly constant response has a unique constant
    // fitted value once full column rank has been established.
    if asset_returns.iter().all(|&v| v == asset_returns[0]) {
        let mut terms = Vec::with_capacity(p);

        for j in 0..p {
            let estimate = if j == 0 { asset_returns[0] } else { 0.0 };

            let (t_stat, p_value) = if estimate == 0.0 {
                (f64::NAN, f64::NAN)
            } else if estimate > 0.0 {
                (f64::INFINITY, 0.0)
            } else {
                (f64::NEG_INFINITY, 0.0)
            };

            terms.push(FactorRegressionTerm {
                term: if j == 0 {
                    "intercept".to_string()
                } else {
                    format!("factor_{}", j)
                },
                estimate,
                std_error: 0.0,
                t_stat,
                p_value,
            });
        }

        return Ok(FactorRegressionResult {
            terms,
            n_obs,
            r_squared: 1.0,
            adj_r_squared: 1.0,
            residual_std_error: 0.0,
        });
    }

    let qty = q.tr_mul(&y);

    let beta = r
        .solve_upper_triangular(&qty)
        .ok_or("Factor matrix is singular or collinear; regression is not identified")?;

    // Near the minimum normal exponent, even ordinary rounding
    // errors can become subnormal after restoring the response scale.
    // Attempt recovery only when the original observations admit
    // an exactly certified fit.
    if response_exp <= -970 {
        let estimates: Vec<f64> = (0..p)
            .map(|j| scale_pow2(beta[j], response_exp - exponents[j]))
            .collect();

        if exact_fit_certificate(asset_returns, factor_returns, &estimates) == Some(true) {
            return Ok(certified_result(estimates, n_obs));
        }

        // For a single factor, obtain a second candidate
        // from the two most separated normalized observations.
        if k == 1 {
            let lo = (0..t)
                .min_by(|&a, &b| x[(a, 1)].total_cmp(&x[(b, 1)]))
                .unwrap();

            let hi = (0..t)
                .max_by(|&a, &b| x[(a, 1)].total_cmp(&x[(b, 1)]))
                .unwrap();

            let dx = x[(hi, 1)] - x[(lo, 1)];

            if dx > 0.0 {
                let slope = (y[hi] - y[lo]) / dx;

                let intercept = (-slope).mul_add(x[(lo, 1)], y[lo]);

                let estimates = vec![
                    scale_pow2(intercept, response_exp),
                    scale_pow2(slope, response_exp - exponents[1]),
                ];

                if exact_fit_certificate(asset_returns, factor_returns, &estimates) == Some(true) {
                    return Ok(certified_result(estimates, n_obs));
                }
            }
        }
    }

    let r_inv = r
        .solve_upper_triangular(&DMatrix::identity(p, p))
        .ok_or("Factor matrix is singular or collinear; regression is not identified")?;

    let residuals = &y - (&x * &beta);

    let hac_errors = max_lag.map(|lag| hac_standard_errors(&q, &r_inv, &residuals, lag as usize));

    let rss = residuals.dot(&residuals);

    let y_mean = y.sum() / (t as f64);
    let tss: f64 = y
        .iter()
        .map(|&yi| {
            let d = yi - y_mean;
            d * d
        })
        .sum();

    let dof = (t - p) as f64;
    let sigma2 = (rss / dof).max(0.0);

    let residual_std_error = sigma2.sqrt();

    let scaled_residual_std_error = scale_pow2(residual_std_error, response_exp);

    if !scaled_residual_std_error.is_finite()
        || (residual_std_error != 0.0 && scaled_residual_std_error == 0.0)
    {
        return Err("Regression result exceeds representable range");
    }

    let (r_squared, adj_r_squared) = if tss == 0.0 {
        if rss <= 1e-24 {
            (1.0, 1.0)
        } else {
            (0.0, 0.0)
        }
    } else {
        let r2 = 1.0 - rss / tss;
        let adj = 1.0 - (1.0 - r2) * ((t - 1) as f64 / dof);
        (r2, adj)
    };

    let t_dist =
        StudentsT::new(0.0, 1.0, dof).map_err(|_| "Failed to initialize Student-t distribution")?;

    let mut terms = Vec::with_capacity(p);
    for j in 0..p {
        let term = if j == 0 {
            "intercept".to_string()
        } else {
            format!("factor_{}", j)
        };
        let estimate = beta[j];

        let std_error = match &hac_errors {
            Some(errors) => errors[j],
            None => residual_std_error * r_inv.row(j).norm(),
        };

        if !estimate.is_finite() || !std_error.is_finite() {
            return Err("Regression inference exceeds representable range");
        }

        let (t_stat, p_value) = if std_error == 0.0 {
            if estimate == 0.0 {
                (f64::NAN, f64::NAN)
            } else if estimate > 0.0 {
                (f64::INFINITY, 0.0)
            } else {
                (f64::NEG_INFINITY, 0.0)
            }
        } else {
            let t_val = estimate / std_error;

            let p_val = if t_val.is_infinite() {
                0.0
            } else {
                (2.0 * t_dist.sf(t_val.abs())).clamp(0.0, 1.0)
            };

            (t_val, p_val)
        };

        let exponent = response_exp - exponents[j];

        let scaled_estimate = scale_pow2(estimate, exponent);
        let scaled_error = scale_pow2(std_error, exponent);

        if !scaled_estimate.is_finite()
            || !scaled_error.is_finite()
            || (estimate != 0.0 && scaled_estimate == 0.0)
            || (std_error != 0.0 && scaled_error == 0.0)
        {
            return Err("Regression result exceeds representable range");
        }

        let estimate = scaled_estimate;
        let std_error = scaled_error;

        terms.push(FactorRegressionTerm {
            term,
            estimate,
            std_error,
            t_stat,
            p_value,
        });
    }

    Ok(FactorRegressionResult {
        terms,
        n_obs,
        r_squared,
        adj_r_squared,
        residual_std_error: scaled_residual_std_error,
    })
}

/// Runs an OLS factor regression with an intercept on `asset_returns` against
/// a flattened row-major `T x K` matrix `factor_returns` (`K = n_factors`),
/// returning per-term estimates, standard errors, t-statistics, and two-sided
/// p-values for `intercept` followed by `factor_1` .. `factor_K`.
#[allow(clippy::type_complexity)]
#[pg_extern]
pub fn pgquant_factor_regression(
    asset_returns: Vec<f64>,
    factor_returns: Vec<f64>,
    n_factors: i32,
) -> Result<
    TableIterator<
        'static,
        (
            name!(term, String),
            name!(estimate, f64),
            name!(std_error, f64),
            name!(t_stat, f64),
            name!(p_value, f64),
        ),
    >,
    pgrx::spi::Error,
> {
    let result = compute_factor_regression(&asset_returns, &factor_returns, n_factors)
        .unwrap_or_else(|e| pgrx::error!("{}", e));

    Ok(TableIterator::new(result.terms.into_iter().map(|row| {
        (
            row.term,
            row.estimate,
            row.std_error,
            row.t_stat,
            row.p_value,
        )
    })))
}

/// Factor regression with Newey-West HAC inference.
#[allow(clippy::type_complexity)]
#[pg_extern]
pub fn pgquant_factor_regression_hac(
    asset_returns: Vec<f64>,
    factor_returns: Vec<f64>,
    n_factors: i32,
    max_lag: i32,
) -> Result<
    TableIterator<
        'static,
        (
            name!(term, String),
            name!(estimate, f64),
            name!(std_error, f64),
            name!(t_stat, f64),
            name!(p_value, f64),
        ),
    >,
    pgrx::spi::Error,
> {
    let result = compute_factor_regression_hac(&asset_returns, &factor_returns, n_factors, max_lag)
        .unwrap_or_else(|e| pgrx::error!("{}", e));

    Ok(TableIterator::new(result.terms.into_iter().map(|row| {
        (
            row.term,
            row.estimate,
            row.std_error,
            row.t_stat,
            row.p_value,
        )
    })))
}

/// Date-aware HAC regression overload.
#[allow(clippy::type_complexity)]
#[pg_extern(name = "pgquant_factor_regression_hac")]
pub fn pgquant_factor_regression_hac_dated(
    asset_returns: Vec<f64>,
    factor_returns: Vec<f64>,
    n_factors: i32,
    max_lag: i32,
    dates: Vec<Option<pgrx::datum::Date>>,
) -> Result<
    TableIterator<
        'static,
        (
            name!(term, String),
            name!(estimate, f64),
            name!(std_error, f64),
            name!(t_stat, f64),
            name!(p_value, f64),
        ),
    >,
    pgrx::spi::Error,
> {
    let dates: Vec<pgrx::datum::Date> = dates
        .into_iter()
        .map(|date| date.unwrap_or_else(|| pgrx::error!("Dates array cannot contain NULL values")))
        .collect();

    let result = compute_factor_regression_hac_dated(
        &asset_returns,
        &factor_returns,
        n_factors,
        max_lag,
        &dates,
    )
    .unwrap_or_else(|e| pgrx::error!("{}", e));

    Ok(TableIterator::new(result.terms.into_iter().map(|row| {
        (
            row.term,
            row.estimate,
            row.std_error,
            row.t_stat,
            row.p_value,
        )
    })))
}

/// Returns goodness-of-fit summary statistics (`n_obs`, `r_squared`,
/// `adj_r_squared`, `residual_std_error`) for the same OLS factor regression
/// specification as [`pgquant_factor_regression`].
#[allow(clippy::type_complexity)]
#[pg_extern]
pub fn pgquant_factor_regression_stats(
    asset_returns: Vec<f64>,
    factor_returns: Vec<f64>,
    n_factors: i32,
) -> Result<
    TableIterator<
        'static,
        (
            name!(n_obs, i32),
            name!(r_squared, f64),
            name!(adj_r_squared, f64),
            name!(residual_std_error, f64),
        ),
    >,
    pgrx::spi::Error,
> {
    let result = compute_factor_regression(&asset_returns, &factor_returns, n_factors)
        .unwrap_or_else(|e| pgrx::error!("{}", e));

    Ok(TableIterator::once((
        result.n_obs,
        result.r_squared,
        result.adj_r_squared,
        result.residual_std_error,
    )))
}

#[cfg(test)]
mod unit_tests {
    use super::*;

    #[test]
    fn test_hac_scale_invariance() {
        let x = [-3., -2., -1., 0., 1., 2., 3.];
        let y = [-6., -6., 0., 2., 6., 6., 12.];

        let base = compute_factor_regression_hac(&y, &x, 1, 2).unwrap();

        for scale in [1e-200, 1e200] {
            let scaled: Vec<f64> = y.iter().map(|v| v * scale).collect();

            let result = compute_factor_regression_hac(&scaled, &x, 1, 2).unwrap();

            for j in 0..2 {
                issue201_assert_close(result.terms[j].std_error / scale, base.terms[j].std_error);
            }
        }
    }

    #[test]
    #[ignore = "Performance benchmark"]
    fn benchmark_newey_west_hac() {
        use std::hint::black_box;
        use std::time::Instant;

        for n in [4096, 100000] {
            let x: Vec<f64> = (0..n)
                .map(|i| ((i * 17 % 101) as f64 - 50.0) / 50.0)
                .collect();

            let y: Vec<f64> = x
                .iter()
                .enumerate()
                .map(|(i, v)| 0.5 + 2.0 * v + (i as f64 * 0.17).sin() * 0.1)
                .collect();

            for lag in [0, 32, 256, 1024] {
                let mut timings = Vec::new();

                for _ in 0..3 {
                    let start = Instant::now();

                    let result = compute_factor_regression_hac(&y, &x, 1, lag).unwrap();

                    black_box(result);
                    timings.push(start.elapsed().as_secs_f64() * 1000.0);
                }

                timings.sort_by(f64::total_cmp);

                println!("n={n}, lag={lag}, median={:.3} ms", timings[1]);
            }
        }
    }

    #[test]
    fn test_hac_reference_values() {
        let y = [1., 4., 2., 8., 5., 10., 4., 9.];
        let x = [
            -3., 1., -2., 0., -1., 2., 0., -1., 1., 3., 2., 1., 3., -2., 4., 2.,
        ];

        let references = [
            (
                0,
                [1.3327657593549822, 0.34602884745452744, 0.7554056979211581],
            ),
            (
                2,
                [1.1041297740950196, 0.19311630345470415, 0.8651151321673579],
            ),
            (
                7,
                [0.6028884957721993, 0.1550656681547394, 0.5788221893091576],
            ),
        ];

        for (lag, expected) in references {
            let r = compute_factor_regression_hac(&y, &x, 2, lag).unwrap();
            let ols = compute_factor_regression(&y, &x, 2).unwrap();

            for j in 0..3 {
                issue201_assert_close(r.terms[j].estimate, ols.terms[j].estimate);
                issue201_assert_close(r.terms[j].std_error, expected[j]);
            }
        }
    }

    #[test]
    fn test_hac_invalid_lags() {
        let y = [1., 4., 2., 8., 5.];
        let x = [1., 2., 3., 4., 5.];
        assert!(compute_factor_regression_hac(&y, &x, 1, -1).is_err());
        assert!(compute_factor_regression_hac(&y, &x, 1, 5).is_err());
    }

    #[test]
    fn test_hac_constant_response() {
        let r = compute_factor_regression_hac(&[2.; 5], &[1., 2., 3., 4., 5.], 1, 2).unwrap();
        assert_eq!(r.terms[0].estimate, 2.0);
        assert!(r.terms.iter().all(|t| t.std_error == 0.0));
    }

    fn issue201_assert_close(actual: f64, expected: f64) {
        assert!(actual.is_finite(), "Nonfinite result: {actual}");
        assert!(
            (actual - expected).abs() <= 1e-10 * expected.abs().max(1.0),
            "Actual: {actual}, expected: {expected}"
        );
    }

    fn issue201_scaled_reference(x_scale: f64, y_scale: f64) {
        let x = [-3.0, -2.0, -1.0, 0.0, 1.0, 2.0, 3.0];
        let e = [1.0, -2.0, 1.0, 0.0, 1.0, -2.0, 1.0];

        let factors: Vec<f64> = x.iter().map(|&v| v * x_scale).collect();

        let response: Vec<f64> = x
            .iter()
            .zip(e.iter())
            .map(|(&v, &r)| (2.0 + 3.0 * v + r) * y_scale)
            .collect();

        let result = compute_factor_regression(&response, &factors, 1).unwrap();

        let residual_se = (12.0_f64 / 5.0).sqrt();
        let intercept_se = residual_se / 7.0_f64.sqrt();
        let slope_se = residual_se / 28.0_f64.sqrt();
        let r_squared = 252.0 / 264.0;

        assert_eq!(result.n_obs, 7);
        assert_eq!(result.terms.len(), 2);

        issue201_assert_close(result.terms[0].estimate / y_scale, 2.0);

        issue201_assert_close(result.terms[1].estimate * x_scale / y_scale, 3.0);

        issue201_assert_close(result.terms[0].std_error / y_scale, intercept_se);

        issue201_assert_close(result.terms[1].std_error * x_scale / y_scale, slope_se);

        issue201_assert_close(result.terms[0].t_stat, 2.0 / intercept_se);

        issue201_assert_close(result.terms[1].t_stat, 3.0 / slope_se);

        issue201_assert_close(result.r_squared, r_squared);

        issue201_assert_close(result.adj_r_squared, 1.0 - (1.0 - r_squared) * 6.0 / 5.0);

        issue201_assert_close(result.residual_std_error / y_scale, residual_se);
    }

    #[test]
    fn issue201_constant_decimal_response() {
        let factors: Vec<f64> = (0..10).map(|i| i as f64 - 4.5).collect();

        let result = compute_factor_regression(&[0.1; 10], &factors, 1).unwrap();

        assert_eq!(result.terms[0].estimate, 0.1);
        assert_eq!(result.terms[1].estimate, 0.0);
        assert_eq!(result.r_squared, 1.0);
        assert_eq!(result.adj_r_squared, 1.0);
        assert_eq!(result.residual_std_error, 0.0);
        assert_eq!(result.terms[0].std_error, 0.0);
        assert_eq!(result.terms[1].std_error, 0.0);
    }

    #[test]
    fn issue201_ordinary_reference_control() {
        issue201_scaled_reference(1.0, 1.0);
    }

    #[test]
    fn issue201_large_response_scale() {
        issue201_scaled_reference(1.0, 1e200);
    }

    #[test]
    fn issue201_small_response_scale() {
        issue201_scaled_reference(1.0, 1e-200);
    }

    #[test]
    fn issue201_large_factor_scale() {
        issue201_scaled_reference(1e200, 1.0);
    }

    #[test]
    fn issue201_small_factor_scale() {
        issue201_scaled_reference(1e-200, 1.0);
    }

    #[test]
    fn issue201_unrepresentable_residual_error() {
        let m = f64::MAX;

        let result = compute_factor_regression(&[m, -m, m, -m], &[-1.0, -1.0, 1.0, 1.0], 1);

        assert!(
            result.is_err(),
            "Unrepresentable residual standard error must return an error"
        );
    }

    #[test]
    fn issue201_constant_response_preserves_rank_validation() {
        let result = compute_factor_regression(&[0.1; 10], &[0.5; 10], 1);

        assert_eq!(
            result.unwrap_err(),
            "Factor matrix is singular or collinear; regression is not identified"
        );
    }

    #[test]
    fn issue201_multifactor_extreme_mixed_scales() {
        let expected_p = [
            0.006566271827563007,
            0.001114437541507422,
            0.00029114225193906064,
        ];

        for (sx, sz) in [
            (1.0, 1.0),
            (1e-300, 1e300),
            (1e300, 1e-300),
            (1e-200, 1e200),
            (1e200, 1e-200),
        ] {
            let mut factors = Vec::new();
            let mut response = Vec::new();

            for i in 0..8 {
                let x = if i & 1 == 0 { 1.0 } else { -1.0 };
                let z = if i & 2 == 0 { 1.0 } else { -1.0 };
                let e = if i & 4 == 0 { 1.0 } else { -1.0 };

                factors.push(x * sx);
                factors.push(z * sz);
                response.push(2.0 + 3.0 * x - 4.0 * z + e);
            }

            let r = compute_factor_regression(&response, &factors, 2).unwrap();

            let se = 0.2_f64.sqrt();

            assert_eq!(r.n_obs, 8);
            assert_eq!(r.terms.len(), 3);

            for j in 0..3 {
                let scale = [1.0, sx, sz][j];
                let coefficient = [2.0, 3.0, -4.0][j];

                issue201_assert_close(r.terms[j].estimate * scale, coefficient);

                issue201_assert_close(r.terms[j].std_error * scale, se);

                issue201_assert_close(r.terms[j].t_stat, coefficient / se);

                assert!(
                    (r.terms[j].p_value - expected_p[j]).abs() <= 1e-9 * expected_p[j],
                    "Unexpected p-value: {}",
                    r.terms[j].p_value
                );
            }

            issue201_assert_close(r.r_squared, 25.0 / 26.0);

            issue201_assert_close(r.adj_r_squared, 1.0 - (1.0 / 26.0) * 7.0 / 5.0);

            issue201_assert_close(r.residual_std_error, (8.0_f64 / 5.0).sqrt());
        }
    }

    #[test]
    fn issue201_scaled_collinearity_is_rejected() {
        let x = [-3.0, -2.0, -1.0, 1.0, 2.0, 3.0];

        let mut factors = Vec::new();

        for &v in &x {
            factors.push(v * 1e-200);
            factors.push(v * 1e200);
        }

        let r = compute_factor_regression(&x, &factors, 2);

        assert_eq!(
            r.unwrap_err(),
            "Factor matrix is singular or collinear; regression is not identified"
        );
    }

    #[test]
    fn issue201_constant_response_extreme_values() {
        let x = [-2.0, -1.0, 0.0, 1.0, 2.0];

        for value in [
            0.0,
            0.1,
            -0.1,
            f64::MAX,
            -f64::MAX,
            f64::from_bits(1),
            -f64::from_bits(1),
        ] {
            let r = compute_factor_regression(&[value; 5], &x, 1).unwrap();

            assert_eq!(r.terms[0].estimate, value);
            assert_eq!(r.terms[1].estimate, 0.0);
            assert_eq!(r.terms[0].std_error, 0.0);
            assert_eq!(r.terms[1].std_error, 0.0);
            assert_eq!(r.residual_std_error, 0.0);
            assert_eq!(r.r_squared, 1.0);
            assert_eq!(r.adj_r_squared, 1.0);

            assert!(r.terms[1].t_stat.is_nan());
            assert!(r.terms[1].p_value.is_nan());

            if value == 0.0 {
                assert!(r.terms[0].t_stat.is_nan());
                assert!(r.terms[0].p_value.is_nan());
            } else {
                assert_eq!(
                    r.terms[0].t_stat,
                    if value > 0.0 {
                        f64::INFINITY
                    } else {
                        f64::NEG_INFINITY
                    }
                );

                assert_eq!(r.terms[0].p_value, 0.0);
            }
        }
    }

    #[test]
    fn issue201_certified_subnormal_exact_fits() {
        let x = [-3.0, -2.0, -1.0, 1.0, 2.0, 3.0];

        for bits in [1_u64, 2, 16, 1024, 1 << 40, 1 << 52] {
            let scale = f64::from_bits(bits);

            for (a, b) in [(0.0, 1.0), (2.0, -1.0)] {
                let y: Vec<f64> = x.iter().map(|&v| (a + b * v) * scale).collect();

                let r = compute_factor_regression(&y, &x, 1).unwrap();

                assert_eq!(r.terms[0].estimate, a * scale);
                assert_eq!(r.terms[1].estimate, b * scale);
                assert_eq!(r.residual_std_error, 0.0);
                assert_eq!(r.r_squared, 1.0);
                assert_eq!(r.adj_r_squared, 1.0);

                for term in &r.terms {
                    assert_eq!(term.std_error, 0.0);

                    if term.estimate == 0.0 {
                        assert!(term.t_stat.is_nan());
                        assert!(term.p_value.is_nan());
                    } else {
                        let expected = if term.estimate > 0.0 {
                            f64::INFINITY
                        } else {
                            f64::NEG_INFINITY
                        };

                        assert_eq!(term.t_stat, expected);
                        assert_eq!(term.p_value, 0.0);
                    }
                }
            }
        }
    }

    #[test]
    fn issue201_noisy_subnormal_is_not_certified() {
        let x = [-3.0, -2.0, -1.0, 1.0, 2.0, 3.0];

        for bits in [1_u64, 2, 16, 1024, 1 << 40, 1 << 52] {
            let scale = f64::from_bits(bits);

            let y: Vec<f64> = [-2.0, -3.0, -1.0, 1.0, 1.0, 4.0]
                .iter()
                .map(|&v| v * scale)
                .collect();

            match compute_factor_regression(&y, &x, 1) {
                Ok(r) => {
                    issue201_assert_close(r.r_squared, 0.875);
                    assert!(r.residual_std_error > 0.0);
                }
                Err(e) => {
                    assert_eq!(e, "Regression result exceeds representable range");
                }
            }
        }
    }

    #[test]
    fn issue201_certificate_rejects_rounded_products() {
        let v = 1.0 + f64::EPSILON;
        let rounded_product = v * v;

        assert_eq!(
            exact_fit_certificate(&[rounded_product], &[v], &[0.0, v],),
            Some(false),
        );

        assert_eq!(exact_zero_sum(&[(i128::MAX, 0), (1, 0)]), None,);

        assert_eq!(exact_zero_sum(&[(1, 127), (-1, 0)]), None,);
    }

    #[test]
    fn test_exact_fit_two_factors() {
        // y = 2 + 3*x1 - x2
        let x1 = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0];
        let x2 = [2.0, 0.5, -1.0, 3.0, 1.5, -2.0];
        let mut factor_returns = Vec::with_capacity(x1.len() * 2);
        let mut asset_returns = Vec::with_capacity(x1.len());
        for (&a, &b) in x1.iter().zip(x2.iter()) {
            factor_returns.push(a);
            factor_returns.push(b);
            asset_returns.push(2.0 + 3.0 * a - b);
        }

        let res = compute_factor_regression(&asset_returns, &factor_returns, 2).unwrap();
        assert_eq!(res.n_obs, 6);
        assert_eq!(res.terms.len(), 3);
        assert_eq!(res.terms[0].term, "intercept");
        assert_eq!(res.terms[1].term, "factor_1");
        assert_eq!(res.terms[2].term, "factor_2");

        assert!((res.terms[0].estimate - 2.0).abs() < 1e-10);
        assert!((res.terms[1].estimate - 3.0).abs() < 1e-10);
        assert!((res.terms[2].estimate - (-1.0)).abs() < 1e-10);
        assert!((res.r_squared - 1.0).abs() < 1e-10);
        assert!((res.adj_r_squared - 1.0).abs() < 1e-10);
        assert!(res.residual_std_error < 1e-10);
    }

    #[test]
    fn test_noisy_dataset_matches_statsmodels() {
        // Reference output from Python statsmodels.api.OLS (0.14.6):
        //                             OLS Regression Results
        // ==============================================================================
        // Dep. Variable:                      y   R-squared:                       0.985
        // Model:                            OLS   Adj. R-squared:                  0.977
        // Method:                 Least Squares   F-statistic:                     127.6
        // No. Observations:                  10   AIC:                            -82.42
        // Df Residuals:                       6   BIC:                            -81.20
        // Df Model:                           3
        // ==============================================================================
        //                  coef    std err          t      P>|t|      [0.025      0.975]
        // ------------------------------------------------------------------------------
        // const          0.0003      0.001      0.231      0.825      -0.003       0.003
        // x1             1.0756      0.076     14.073      0.000       0.889       1.263
        // x2             0.4189      0.137      3.065      0.022       0.084       0.753
        // x3             0.2827      0.123      2.304      0.061      -0.017       0.583
        // ==============================================================================
        // Exact values printed by statsmodels:
        // intercept: est=0.0002653138564378, se=0.0011477932493744, t=0.2311512605448464, p=0.8248781025702849
        // factor_1:  est=1.0755628587730628, se=0.0764290949055617, t=14.0726886809540748, p=0.0000080353050465
        // factor_2:  est=0.4188660380979746, se=0.1366589234798852, t=3.0650471072942960, p=0.0220817038708538
        // factor_3:  est=0.2827224192547939, se=0.1226914922120898, t=2.3043359743809106, p=0.0607384141789713
        // r_squared=0.9845689331681347, adj_r_squared=0.9768533997522020, residual_std_error=0.0033989678657749

        let asset_returns = vec![
            0.021, -0.028, 0.035, -0.001, -0.008, 0.031, 0.014, -0.015, 0.030, -0.012,
        ];
        #[rustfmt::skip]
        let factor_returns = vec![
             0.015,  0.008, -0.004,
            -0.022, -0.011,  0.013,
             0.031,  0.005,  0.009,
             0.004, -0.014, -0.007,
            -0.018,  0.009,  0.016,
             0.027,  0.012, -0.010,
             0.009, -0.003,  0.005,
            -0.011, -0.007, -0.002,
             0.020,  0.016,  0.008,
            -0.006,  0.002, -0.012,
        ];

        let res = compute_factor_regression(&asset_returns, &factor_returns, 3).unwrap();
        assert_eq!(res.n_obs, 10);
        assert_eq!(res.terms.len(), 4);

        let expected = [
            (
                "intercept",
                0.0002653138564378,
                0.0011477932493744,
                0.2311512605448464,
                0.8248781025702849,
            ),
            (
                "factor_1",
                1.0755628587730628,
                0.0764290949055617,
                14.072_688_680_954_075,
                0.0000080353050465,
            ),
            (
                "factor_2",
                0.4188660380979746,
                0.1366589234798852,
                3.065_047_107_294_296,
                0.0220817038708538,
            ),
            (
                "factor_3",
                0.2827224192547939,
                0.1226914922120898,
                2.3043359743809106,
                0.0607384141789713,
            ),
        ];

        for (got, &(name, est, se, t, p)) in res.terms.iter().zip(expected.iter()) {
            assert_eq!(got.term, name);
            assert!((got.estimate - est).abs() < 1e-6, "{name} est");
            assert!((got.std_error - se).abs() < 1e-6, "{name} se");
            assert!((got.t_stat - t).abs() < 1e-6, "{name} t");
            assert!((got.p_value - p).abs() < 1e-6, "{name} p");
        }

        assert!((res.r_squared - 0.9845689331681347).abs() < 1e-6);
        assert!((res.adj_r_squared - 0.976_853_399_752_202).abs() < 1e-6);
        assert!((res.residual_std_error - 0.0033989678657749).abs() < 1e-6);
    }

    #[test]
    fn test_validation_errors() {
        assert_eq!(
            compute_factor_regression(&[0.01, 0.02, 0.03], &[0.01, 0.02, 0.03], 0).unwrap_err(),
            "Number of factors must be at least 1"
        );
        assert_eq!(
            compute_factor_regression(&[0.01, 0.02, 0.03], &[0.01, 0.02], 1).unwrap_err(),
            "Factor returns length must equal asset_returns.len() * n_factors"
        );
        // T == K + 1 (3 observations, 2 factors) is not identified.
        assert_eq!(
            compute_factor_regression(
                &[0.01, 0.02, 0.03],
                &[0.01, 0.02, 0.03, 0.04, 0.05, 0.06],
                2
            )
            .unwrap_err(),
            "Number of observations must be greater than n_factors + 1"
        );
        // Empty returns (T == 0 <= K + 1).
        assert_eq!(
            compute_factor_regression(&[], &[], 1).unwrap_err(),
            "Number of observations must be greater than n_factors + 1"
        );
        // NaN and Inf checks.
        assert_eq!(
            compute_factor_regression(&[0.01, f64::NAN, 0.03], &[0.01, 0.02, 0.03], 1).unwrap_err(),
            "Asset returns array cannot contain NaN or infinite values"
        );
        assert_eq!(
            compute_factor_regression(&[0.01, 0.02, 0.03], &[0.01, f64::INFINITY, 0.03], 1)
                .unwrap_err(),
            "Factor returns array cannot contain NaN or infinite values"
        );
        // Collinear / constant factor.
        assert_eq!(
            compute_factor_regression(&[0.01, 0.02, 0.03], &[0.05, 0.05, 0.05], 1).unwrap_err(),
            "Factor matrix is singular or collinear; regression is not identified"
        );
    }

    #[test]
    fn test_constant_asset_returns() {
        let res =
            compute_factor_regression(&[0.02; 5], &[0.01, -0.02, 0.03, 0.0, -0.01], 1).unwrap();
        assert!((res.terms[0].estimate - 0.02).abs() < 1e-12);
        assert!(res.terms[1].estimate.abs() < 1e-12);
        assert_eq!(res.r_squared, 1.0);
        assert_eq!(res.adj_r_squared, 1.0);
        assert!(res.residual_std_error < 1e-12);
    }
}

#[cfg(feature = "pg_test")]
#[pg_schema]
mod tests {
    use super::*;

    #[pg_test]
    fn pg_hac_dated_reverse() {
        let valid = Spi::get_one::<bool>(
            "SELECT abs(std_error - 1.1041297740950196) < 1e-10
             FROM pgquant_factor_regression_hac(
                 ARRAY[9,4,10,5,8,2,4,1]::double precision[],
                 ARRAY[4,2,3,-2,2,1,1,3,0,-1,-1,2,-2,0,-3,1]::double precision[],
                 2, 2,
                 ARRAY(
                     SELECT DATE '2026-01-01' + i
                     FROM generate_series(7,0,-1) AS g(i)
                 )
             ) WHERE term = 'intercept'",
        )
        .unwrap()
        .unwrap();

        assert!(valid);
    }

    #[pg_test]
    fn pg_hac_dated_alias() {
        let valid = Spi::get_one::<bool>(
            "SELECT abs(std_error - 1.1041297740950196) < 1e-10
             FROM pgq_factor_regression_hac(
                 ARRAY[1,4,2,8,5,10,4,9]::double precision[],
                 ARRAY[-3,1,-2,0,-1,2,0,-1,1,3,2,1,3,-2,4,2]::double precision[],
                 2, 2,
                 ARRAY(
                     SELECT DATE '2026-01-01' + i
                     FROM generate_series(0,7) AS g(i)
                 )
             ) WHERE term = 'intercept'",
        )
        .unwrap()
        .unwrap();

        assert!(valid);
    }

    #[pg_test(error = "Duplicate dates are not allowed")]
    fn pg_hac_dated_duplicate() {
        Spi::run(
            "SELECT * FROM pgquant_factor_regression_hac(
                ARRAY[1,2,3,4]::double precision[],
                ARRAY[2,1,4,3]::double precision[],
                1, 1,
                ARRAY[
                    DATE '2026-01-01',
                    DATE '2026-01-02',
                    DATE '2026-01-03',
                    DATE '2026-01-01'
                ]
            )",
        )
        .unwrap();
    }

    #[pg_test(error = "Dates array cannot contain NULL values")]
    fn pg_hac_dated_null() {
        Spi::run(
            "SELECT * FROM pgquant_factor_regression_hac(
                ARRAY[1,2,3,4]::double precision[],
                ARRAY[2,1,4,3]::double precision[],
                1, 1,
                ARRAY[
                    DATE '2026-01-01',
                    NULL::date,
                    DATE '2026-01-03',
                    DATE '2026-01-04'
                ]
            )",
        )
        .unwrap();
    }

    #[pg_test(error = "Dates length must equal asset_returns length")]
    fn pg_hac_dated_length() {
        Spi::run(
            "SELECT * FROM pgquant_factor_regression_hac(
                ARRAY[1,2,3,4]::double precision[],
                ARRAY[2,1,4,3]::double precision[],
                1, 1,
                ARRAY[DATE '2026-01-01']
            )",
        )
        .unwrap();
    }

    #[pg_test]
    fn pg_hac_reference() {
        let valid = Spi::get_one::<bool>(
            "SELECT abs(std_error - 1.1041297740950196) < 1e-10
             FROM pgq_factor_regression_hac(
                 ARRAY[1,4,2,8,5,10,4,9]::double precision[],
                 ARRAY[-3,1,-2,0,-1,2,0,-1,1,3,2,1,3,-2,4,2]::double precision[],
                 2, 2
             ) WHERE term = 'intercept'",
        )
        .unwrap()
        .unwrap();
        assert!(valid);
    }

    #[pg_test]
    fn pg_issue201_constant_response_statistics() {
        let valid = Spi::get_one::<bool>(
            "SELECT n_obs = 10
                AND r_squared = 1.0
                AND adj_r_squared = 1.0
                AND residual_std_error = 0.0
             FROM pgquant_factor_regression_stats(
                array_fill(0.1::double precision, ARRAY[10]),
                ARRAY(
                    SELECT i::double precision - 4.5
                    FROM generate_series(0, 9) AS g(i)
                    ORDER BY i
                ),
                1
             )",
        )
        .unwrap()
        .unwrap();

        assert!(valid);
    }

    #[pg_test]
    fn pg_issue201_large_response_statistics() {
        let valid = Spi::get_one::<bool>(
            "SELECT abs(r_squared - 252.0 / 264.0) < 1e-12
                AND abs(
                    residual_std_error / 1e200
                    - sqrt(12.0::double precision / 5.0)
                ) < 1e-10
             FROM pgquant_factor_regression_stats(
                 ARRAY[
                     -6e200, -6e200, 0, 2e200,
                     6e200, 6e200, 12e200
                 ]::double precision[],
                 ARRAY[-3,-2,-1,0,1,2,3]::double precision[],
                 1
             )",
        )
        .unwrap()
        .unwrap();

        assert!(valid);
    }

    #[pg_test]
    fn test_pg_factor_regression_temp_table() {
        Spi::run(
            "CREATE TEMP TABLE portfolio_returns (date date, r double precision);
             CREATE TEMP TABLE factor_returns (date date, k int, factor_value double precision);",
        )
        .unwrap();

        Spi::run(
            "INSERT INTO portfolio_returns VALUES
                ('2026-01-01',  0.021), ('2026-01-02', -0.028),
                ('2026-01-03',  0.035), ('2026-01-04', -0.001),
                ('2026-01-05', -0.008), ('2026-01-06',  0.031),
                ('2026-01-07',  0.014), ('2026-01-08', -0.015),
                ('2026-01-09',  0.030), ('2026-01-10', -0.012);
             INSERT INTO factor_returns VALUES
                ('2026-01-01', 1,  0.015), ('2026-01-01', 2,  0.008), ('2026-01-01', 3, -0.004),
                ('2026-01-02', 1, -0.022), ('2026-01-02', 2, -0.011), ('2026-01-02', 3,  0.013),
                ('2026-01-03', 1,  0.031), ('2026-01-03', 2,  0.005), ('2026-01-03', 3,  0.009),
                ('2026-01-04', 1,  0.004), ('2026-01-04', 2, -0.014), ('2026-01-04', 3, -0.007),
                ('2026-01-05', 1, -0.018), ('2026-01-05', 2,  0.009), ('2026-01-05', 3,  0.016),
                ('2026-01-06', 1,  0.027), ('2026-01-06', 2,  0.012), ('2026-01-06', 3, -0.010),
                ('2026-01-07', 1,  0.009), ('2026-01-07', 2, -0.003), ('2026-01-07', 3,  0.005),
                ('2026-01-08', 1, -0.011), ('2026-01-08', 2, -0.007), ('2026-01-08', 3, -0.002),
                ('2026-01-09', 1,  0.020), ('2026-01-09', 2,  0.016), ('2026-01-09', 3,  0.008),
                ('2026-01-10', 1, -0.006), ('2026-01-10', 2,  0.002), ('2026-01-10', 3, -0.012);",
        )
        .unwrap();
        let reg_rows = Spi::connect(|client| {
            let table = client.select(
                "SELECT * FROM pgquant_factor_regression(
                    (SELECT array_agg(r ORDER BY date) FROM portfolio_returns),
                    (SELECT array_agg(f ORDER BY date, k)
                     FROM (SELECT date, k, factor_value AS f FROM factor_returns) t),
                    3
                 )",
                None,
                &[],
            )?;
            let mut rows = Vec::new();
            for row in table {
                rows.push((
                    row.get::<String>(1)?.unwrap(),
                    row.get::<f64>(2)?.unwrap(),
                    row.get::<f64>(3)?.unwrap(),
                    row.get::<f64>(4)?.unwrap(),
                    row.get::<f64>(5)?.unwrap(),
                ));
            }
            Ok::<_, pgrx::spi::Error>(rows)
        })
        .unwrap();

        assert_eq!(reg_rows.len(), 4);
        assert_eq!(reg_rows[0].0, "intercept");
        assert!((reg_rows[0].1 - 0.0002653138564378).abs() < 1e-6);
        assert!((reg_rows[1].1 - 1.0755628587730628).abs() < 1e-6);
        assert!((reg_rows[1].2 - 0.0764290949055617).abs() < 1e-6);
        assert!((reg_rows[1].3 - 14.0726886809540748).abs() < 1e-6);
        assert!((reg_rows[1].4 - 0.0000080353050465).abs() < 1e-6);

        let stats_rows = Spi::connect(|client| {
            let table = client.select(
                "SELECT * FROM pgquant_factor_regression_stats(
                    (SELECT array_agg(r ORDER BY date) FROM portfolio_returns),
                    (SELECT array_agg(f ORDER BY date, k)
                     FROM (SELECT date, k, factor_value AS f FROM factor_returns) t),
                    3
                 )",
                None,
                &[],
            )?;
            let mut rows = Vec::new();
            for row in table {
                rows.push((
                    row.get::<i32>(1)?.unwrap(),
                    row.get::<f64>(2)?.unwrap(),
                    row.get::<f64>(3)?.unwrap(),
                    row.get::<f64>(4)?.unwrap(),
                ));
            }
            Ok::<_, pgrx::spi::Error>(rows)
        })
        .unwrap();

        assert_eq!(stats_rows.len(), 1);
        assert_eq!(stats_rows[0].0, 10);
        assert!((stats_rows[0].1 - 0.9845689331681347).abs() < 1e-6);
        assert!((stats_rows[0].2 - 0.9768533997522020).abs() < 1e-6);
        assert!((stats_rows[0].3 - 0.0033989678657749).abs() < 1e-6);
    }

    #[pg_test]
    fn test_pg_factor_regression_on_construct_ff_factors() {
        let rows = Spi::connect(|client| {
            let table = client.select(
                "WITH ff AS (
                   SELECT date, smb_return, hml_return
                   FROM pgquant_construct_ff_factors($$
                     SELECT symbol, date::date, ret, size_bucket, btm_bucket, 1.0::double precision
                     FROM (VALUES
                       ('A', '2026-01-01',  0.02::double precision, 1, 1), ('B', '2026-01-01',  0.05, 1, 2),
                       ('C', '2026-01-01',  0.10, 1, 3), ('D', '2026-01-01',  0.01, 2, 1),
                       ('E', '2026-01-01',  0.04, 2, 2), ('F', '2026-01-01',  0.08, 2, 3),
                       ('A', '2026-01-02', -0.01, 1, 1), ('B', '2026-01-02',  0.01, 1, 2),
                       ('C', '2026-01-02',  0.03, 1, 3), ('D', '2026-01-02',  0.02, 2, 1),
                       ('E', '2026-01-02',  0.03, 2, 2), ('F', '2026-01-02',  0.04, 2, 3),
                       ('A', '2026-01-03',  0.03, 1, 1), ('B', '2026-01-03',  0.05, 1, 2),
                       ('C', '2026-01-03',  0.01, 1, 3), ('D', '2026-01-03', -0.02, 2, 1),
                       ('E', '2026-01-03',  0.00, 2, 2), ('F', '2026-01-03', -0.04, 2, 3),
                       ('A', '2026-01-04',  0.00, 1, 1), ('B', '2026-01-04',  0.02, 1, 2),
                       ('C', '2026-01-04',  0.04, 1, 3), ('D', '2026-01-04',  0.01, 2, 1),
                       ('E', '2026-01-04',  0.02, 2, 2), ('F', '2026-01-04',  0.06, 2, 3),
                       ('A', '2026-01-05', -0.03, 1, 1), ('B', '2026-01-05',  0.00, 1, 2),
                       ('C', '2026-01-05',  0.00, 1, 3), ('D', '2026-01-05', -0.01, 2, 1),
                       ('E', '2026-01-05', -0.02, 2, 2), ('F', '2026-01-05', -0.03, 2, 3)
                     ) AS panel(symbol, date, ret, size_bucket, btm_bucket)
                   $$)
                 ),
                 portfolio_returns(date, ret) AS (
                   VALUES
                     (DATE '2026-01-01', 0.045::double precision),
                     (DATE '2026-01-02', -0.002),
                     (DATE '2026-01-03', 0.038),
                     (DATE '2026-01-04', 0.018),
                     (DATE '2026-01-05', 0.009)
                 ),
                 aligned AS (
                   SELECT p.date, p.ret, ff.smb_return, ff.hml_return
                   FROM portfolio_returns p
                   JOIN ff ON ff.date = p.date
                 ),
                 asset_vec AS (
                   SELECT array_agg(ret ORDER BY date) AS asset_rets FROM aligned
                 ),
                 factor_vec AS (
                   SELECT array_agg(f.val ORDER BY a.date, f.k) AS factor_rets
                   FROM aligned a,
                   LATERAL (VALUES (1, a.smb_return), (2, a.hml_return)) AS f(k, val)
                 )
                 SELECT r.*
                 FROM asset_vec, factor_vec,
                 LATERAL pgquant_factor_regression(asset_vec.asset_rets, factor_vec.factor_rets, 2) r",
                None,
                &[],
            )?;
            let mut out = Vec::new();
            for row in table {
                out.push((
                    row.get::<String>(1)?.unwrap(),
                    row.get::<f64>(2)?.unwrap(),
                    row.get::<f64>(3)?.unwrap(),
                    row.get::<f64>(4)?.unwrap(),
                    row.get::<f64>(5)?.unwrap(),
                ));
            }
            Ok::<_, pgrx::spi::Error>(out)
        })
        .unwrap();

        assert_eq!(rows.len(), 3);
        assert_eq!(rows[0].0, "intercept");
        assert!((rows[0].1 - 0.0023952287).abs() < 1e-6);
        assert!((rows[1].1 - 0.8495954624).abs() < 1e-6);
        assert!((rows[2].1 - 0.4385782716).abs() < 1e-6);
    }

    #[pg_test(error = "Factor returns length must equal asset_returns.len() * n_factors")]
    fn test_pg_factor_regression_length_mismatch_errors() {
        let _ = pgquant_factor_regression(vec![0.01, 0.02, 0.03], vec![0.01, 0.02], 1);
    }

    #[pg_test(error = "Number of observations must be greater than n_factors + 1")]
    fn test_pg_factor_regression_underidentified_errors() {
        let _ = pgquant_factor_regression_stats(
            vec![0.01, 0.02, 0.03],
            vec![0.01, 0.02, 0.03, 0.04, 0.05, 0.06],
            2,
        );
    }

    #[pg_test(error = "Asset returns array cannot contain NaN or infinite values")]
    fn test_pg_factor_regression_nan_errors() {
        let _ = pgquant_factor_regression(vec![0.01, f64::NAN, 0.03], vec![0.01, 0.02, 0.03], 1);
    }
}

#[cfg(test)]
mod hac_date_order_tests {
    use super::*;
    use pgrx::datum::Date;

    const ASSETS: [f64; 8] = [1., 4., 2., 8., 5., 10., 4., 9.];

    const FACTORS: [f64; 16] = [
        -3., 1., -2., 0., -1., 2., 0., -1., 1., 3., 2., 1., 3., -2., 4., 2.,
    ];

    fn dates() -> Vec<Date> {
        (0..8).map(|i| Date::try_from(i).unwrap()).collect()
    }

    fn reorder(order: &[usize]) -> (Vec<f64>, Vec<f64>, Vec<Date>) {
        let original_dates = dates();
        let mut assets = Vec::new();
        let mut factors = Vec::new();
        let mut reordered_dates = Vec::new();

        for &i in order {
            assets.push(ASSETS[i]);
            factors.extend_from_slice(&FACTORS[i * 2..i * 2 + 2]);
            reordered_dates.push(original_dates[i]);
        }

        (assets, factors, reordered_dates)
    }

    #[test]
    fn hac_positional_reference() {
        let original = compute_factor_regression_hac(&ASSETS, &FACTORS, 2, 2).unwrap();

        let (a, f, _) = reorder(&[6, 5, 7, 2, 3, 4, 0, 1]);
        let shuffled = compute_factor_regression_hac(&a, &f, 2, 2).unwrap();

        for (term, expected) in original.terms.iter().zip([1.1041, 0.1931, 0.8651]) {
            assert!((term.std_error - expected).abs() < 5.1e-5);
        }

        for (term, expected) in shuffled.terms.iter().zip([0.8690, 0.2406, 0.8843]) {
            assert!((term.std_error - expected).abs() < 5.1e-5);
        }
    }

    #[test]
    fn hac_dated_reverse_and_shuffle() {
        let expected = compute_factor_regression_hac(&ASSETS, &FACTORS, 2, 2).unwrap();

        for order in [[7, 6, 5, 4, 3, 2, 1, 0], [6, 5, 7, 2, 3, 4, 0, 1]] {
            let (a, f, d) = reorder(&order);

            let actual = compute_factor_regression_hac_dated(&a, &f, 2, 2, &d).unwrap();

            assert_eq!(actual, expected);
        }
    }

    #[test]
    fn hac_dated_duplicate_dates() {
        let mut d = dates();
        d[7] = d[0];

        assert_eq!(
            compute_factor_regression_hac_dated(&ASSETS, &FACTORS, 2, 2, &d).unwrap_err(),
            "Duplicate dates are not allowed"
        );
    }

    #[test]
    fn hac_dated_invalid_dimensions() {
        let d = dates();

        assert!(compute_factor_regression_hac_dated(&ASSETS, &FACTORS, 2, 2, &d[..7]).is_err());

        assert!(compute_factor_regression_hac_dated(&ASSETS, &FACTORS[..15], 2, 2, &d).is_err());

        assert!(compute_factor_regression_hac_dated(&ASSETS, &FACTORS, 0, 2, &d).is_err());
    }
}
