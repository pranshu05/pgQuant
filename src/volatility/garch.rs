use crate::mle::optimize_mle_nd;
use pgrx::prelude::*;

/// Estimates GARCH(1,1) parameters (omega, alpha, beta) and the final log-likelihood
/// using MLE with normal innovations.
#[pg_extern]
pub fn pgquant_garch11_normal(
    returns: Vec<f64>,
) -> Result<
    TableIterator<
        'static,
        (
            name!(omega, f64),
            name!(alpha, f64),
            name!(beta, f64),
            name!(loglik, f64),
        ),
    >,
    pgrx::spi::Error,
> {
    if returns.len() < 10 {
        pgrx::error!("Need at least 10 observations for GARCH(1,1) estimation");
    }
    if returns.iter().any(|r| !r.is_finite()) {
        pgrx::error!("Returns must contain only finite values.");
    }
    let mut mean = 0.0;
    let mut m2 = 0.0;
    for (i, &r) in returns.iter().enumerate() {
        let n_f = i as f64 + 1.0;
        let delta = r - mean;
        mean += delta / n_f;
        m2 += delta * (r - mean);
    }
    let sample_var = m2 / (returns.len() as f64 - 1.0);

    let init_state = |p: &[f64]| {
        let omega = p[0];
        let alpha = p[1];
        let beta = p[2];
        if omega <= 0.0 || alpha < 0.0 || beta < 0.0 || (alpha + beta) >= 1.0 {
            None
        } else {
            Some(sample_var)
        }
    };

    let ll_obs = |current_var: &mut f64, r: f64, p: &[f64]| {
        let omega = p[0];
        let alpha = p[1];
        let beta = p[2];

        if *current_var <= 0.0 {
            *current_var = 1e-12;
        }
        let ll = -0.5 * (std::f64::consts::TAU.ln() + current_var.ln() + (r * r) / *current_var);
        *current_var = omega + alpha * (r * r) + beta * *current_var;
        ll
    };

    let init_param = vec![sample_var * 0.05, 0.05, 0.85];
    let initial_simplex = vec![
        init_param.clone(),
        vec![sample_var * 0.1, 0.05, 0.85],
        vec![sample_var * 0.05, 0.1, 0.85],
        vec![sample_var * 0.05, 0.05, 0.90],
    ];

    let result = optimize_mle_nd(&returns, ll_obs, init_state, initial_simplex, 1000, 1e-6)
        .unwrap_or_else(|e| pgrx::error!("Optimization failed: {}", e));

    let best_param = result.0;
    let loglik = result.1;

    let omega = best_param[0];
    let alpha = best_param[1];
    let beta = best_param[2];

    Ok(TableIterator::new(vec![(omega, alpha, beta, loglik)]))
}

/// Estimates GARCH(1,1) parameters (omega, alpha, beta, nu) and the final log-likelihood
/// using MLE with Student-t innovations.
#[pg_extern]
#[allow(clippy::type_complexity)]
pub fn pgquant_garch11_t(
    returns: Vec<f64>,
) -> Result<
    TableIterator<
        'static,
        (
            name!(omega, f64),
            name!(alpha, f64),
            name!(beta, f64),
            name!(nu, f64),
            name!(loglik, f64),
        ),
    >,
    pgrx::spi::Error,
> {
    if returns.len() < 10 {
        pgrx::error!("Need at least 10 observations for GARCH(1,1) estimation");
    }
    if returns.iter().any(|r| !r.is_finite()) {
        pgrx::error!("Returns must contain only finite values.");
    }
    let mut mean = 0.0;
    let mut m2 = 0.0;
    for (i, &r) in returns.iter().enumerate() {
        let n_f = i as f64 + 1.0;
        let delta = r - mean;
        mean += delta / n_f;
        m2 += delta * (r - mean);
    }
    let sample_var = m2 / (returns.len() as f64 - 1.0);

    let init_state = |p: &[f64]| {
        let omega = p[0];
        let alpha = p[1];
        let beta = p[2];
        let nu = p[3];
        if omega <= 0.0 || alpha < 0.0 || beta < 0.0 || (alpha + beta) >= 1.0 || nu <= 2.01 {
            None
        } else {
            // Also return the precomputed constant term for the state so we don't recalculate it
            let half_nu = nu * 0.5;
            let log_gamma_diff = statrs::function::gamma::ln_gamma(half_nu + 0.5)
                - statrs::function::gamma::ln_gamma(half_nu);
            let const_term = log_gamma_diff - 0.5 * (std::f64::consts::PI * (nu - 2.0)).ln();
            Some((sample_var, const_term))
        }
    };

    let ll_obs = |state: &mut (f64, f64), r: f64, p: &[f64]| {
        let omega = p[0];
        let alpha = p[1];
        let beta = p[2];
        let nu = p[3];

        let current_var = &mut state.0;
        let const_term = state.1;

        if *current_var <= 0.0 {
            *current_var = 1e-12;
        }

        let half_nu = nu * 0.5;
        let term1 = -0.5 * current_var.ln();
        let term2 = -(half_nu + 0.5) * (1.0 + (r * r) / (*current_var * (nu - 2.0))).ln();

        let ll_t = const_term + term1 + term2;

        *current_var = omega + alpha * (r * r) + beta * *current_var;
        ll_t
    };

    let init_param = vec![sample_var * 0.05, 0.05, 0.85, 5.0];
    let initial_simplex = vec![
        init_param.clone(),
        vec![sample_var * 0.1, 0.05, 0.85, 5.0],
        vec![sample_var * 0.05, 0.1, 0.85, 5.0],
        vec![sample_var * 0.05, 0.05, 0.90, 5.0],
        vec![sample_var * 0.05, 0.05, 0.85, 8.0],
    ];

    let result = optimize_mle_nd(&returns, ll_obs, init_state, initial_simplex, 2000, 1e-6)
        .unwrap_or_else(|e| pgrx::error!("Optimization failed: {}", e));

    let best_param = result.0;
    let loglik = result.1;

    let omega = best_param[0];
    let alpha = best_param[1];
    let beta = best_param[2];
    let nu = best_param[3];

    Ok(TableIterator::new(vec![(omega, alpha, beta, nu, loglik)]))
}
fn garch11_forecast_path(
    omega: f64,
    alpha: f64,
    beta: f64,
    returns: &[f64],
    horizon: i32,
) -> Vec<(i32, f64, f64)> {
    if horizon < 1 {
        pgrx::error!("pgquant_garch11_forecast: Horizon must be at least 1.");
    }
    if returns.len() < 10 {
        pgrx::error!("Need at least 10 observations for GARCH(1,1) estimation");
    }
    if returns.iter().any(|r| !r.is_finite()) {
        pgrx::error!("pgquant_garch11_forecast: Returns must contain only finite values.");
    }
    if ![omega, alpha, beta].iter().all(|p| p.is_finite())
        || omega <= 0.0
        || alpha < 0.0
        || beta < 0.0
        || alpha + beta >= 1.0
    {
        pgrx::error!(
            "pgquant_garch11_forecast: Need omega > 0, alpha >= 0, beta >= 0, alpha + beta < 1."
        );
    }

    let n = returns.len() as f64;
    let mean = returns.iter().sum::<f64>() / n;
    let mut next = returns.iter().map(|r| (r - mean).powi(2)).sum::<f64>() / (n - 1.0);
    let mut current = next;
    for &r in returns {
        current = next;
        next = omega + alpha * r * r + beta * current;
    }

    let mut path = vec![(0, current, current.sqrt())];
    for step in 1..=horizon {
        path.push((step, next, next.sqrt()));
        next = omega + (alpha + beta) * next;
    }
    path
}

/// Fits GARCH(1,1) with normal innovations and forecasts the conditional variance.
#[pg_extern]
pub fn pgquant_garch11_forecast(
    returns: Vec<f64>,
    horizon: default!(i32, 1),
) -> TableIterator<
    'static,
    (
        name!(step, i32),
        name!(variance, f64),
        name!(volatility, f64),
    ),
> {
    if horizon < 1 {
        pgrx::error!("pgquant_garch11_forecast: Horizon must be at least 1.");
    }
    let (omega, alpha, beta, _) = pgquant_garch11_normal(returns.clone())
        .unwrap_or_else(|e| pgrx::error!("{}", e))
        .next()
        .unwrap_or_else(|| pgrx::error!("GARCH(1,1) estimation returned no result"));
    TableIterator::new(garch11_forecast_path(omega, alpha, beta, &returns, horizon))
}

/// Forecasts from explicit GARCH(1,1) parameters without refitting.
#[pg_extern(name = "pgquant_garch11_forecast")]
pub fn pgquant_garch11_forecast_params(
    omega: f64,
    alpha: f64,
    beta: f64,
    returns: Vec<f64>,
    horizon: default!(i32, 1),
) -> TableIterator<
    'static,
    (
        name!(step, i32),
        name!(variance, f64),
        name!(volatility, f64),
    ),
> {
    TableIterator::new(garch11_forecast_path(omega, alpha, beta, &returns, horizon))
}

#[cfg(feature = "pg_test")]
#[pg_schema]
mod tests {
    use super::*;

    #[pg_test]
    fn test_garch11_forecast_recursion_and_convergence() {
        let returns = [1.0, -1.0].repeat(5);
        let path: Vec<_> = pgquant_garch11_forecast_params(0.1, 0.2, 0.5, returns, 100).collect();
        let gap: f64 = 10.0 / 9.0 - 0.6;
        assert!((path[0].1 - (0.6 + gap * 0.5_f64.powi(9))).abs() < 1e-12);
        assert!((path[1].1 - (0.6 + gap * 0.5_f64.powi(10))).abs() < 1e-12);
        assert!((path[100].1 - 0.1 / 0.3).abs() < 1e-12);
    }
    #[pg_test(error = "pgquant_garch11_normal: Returns must contain only finite values.")]
    fn test_garch11_normal_nan_return() {
        pgquant_garch11_normal(vec![
            0.01,
            -0.02,
            0.015,
            -0.005,
            0.02,
            -0.01,
            0.03,
            -0.02,
            0.01,
            f64::NAN,
        ])
        .unwrap();
    }

    #[pg_test(error = "Returns must contain only finite values.")]
    fn test_garch11_t_infinite_return() {
        pgquant_garch11_t(vec![
            0.01,
            -0.02,
            0.015,
            -0.005,
            0.02,
            -0.01,
            0.03,
            -0.02,
            0.01,
            f64::INFINITY,
        ])
        .unwrap();
    }
    #[pg_test]
    fn test_pgquant_garch11_normal() {
        // Generate synthetic GARCH(1,1) returns
        let true_omega = 0.00001;
        let true_alpha = 0.1;
        let true_beta = 0.8;

        let mut seed: u64 = 54321;
        let mut next_uniform = || -> f64 {
            seed = seed
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (seed >> 11) as f64 / (1u64 << 53) as f64
        };
        let mut next_normal = || -> f64 {
            let u1 = next_uniform().max(1e-15);
            let u2 = next_uniform();
            (-2.0 * u1.ln()).sqrt() * (2.0 * std::f64::consts::PI * u2).cos()
        };

        let mut returns = Vec::with_capacity(1000);
        let mut var: f64 = true_omega / (1.0 - true_alpha - true_beta);
        for _ in 0..1000 {
            let z = next_normal();
            let r = var.sqrt() * z;
            returns.push(r);
            var = true_omega + true_alpha * (r * r) + true_beta * var;
        }

        let result = pgquant_garch11_normal(returns).unwrap();
        let res_vec: Vec<_> = result.collect();
        assert_eq!(res_vec.len(), 1);

        let (omega, alpha, beta, _loglik) = res_vec[0];

        assert!(omega > 0.0);
        assert!(alpha >= 0.0);
        assert!(beta >= 0.0);
        assert!(alpha + beta < 1.0);
        // Shouldn't assert too strictly on exactly matching true parameters for Nelder-Mead with 1000 samples,
        // but it should successfully converge without error.
    }

    #[pg_test]
    fn test_garch11_normal_loglik_includes_ln_two_pi() {
        use statrs::distribution::{Continuous, Normal};

        let returns: Vec<f64> = vec![
            0.01, -0.02, 0.015, -0.005, 0.02, -0.01, 0.03, -0.02, 0.01, -0.015, 0.005, -0.025,
            0.018, -0.012, 0.008, -0.009, 0.022, -0.017, 0.013, -0.006,
        ];

        let result = pgquant_garch11_normal(returns.clone()).unwrap();
        let rows: Vec<_> = result.collect();

        assert_eq!(rows.len(), 1);

        let (omega, alpha, beta, loglik) = rows[0];

        assert!(loglik.is_finite());

        let n = returns.len() as f64;
        let mean = returns.iter().sum::<f64>() / n;

        let mut variance = returns.iter().map(|&r| (r - mean).powi(2)).sum::<f64>() / (n - 1.0);

        let mut expected_loglik = 0.0;

        for &r in &returns {
            let distribution = Normal::new(0.0, variance.sqrt()).unwrap();

            expected_loglik += distribution.ln_pdf(r);

            variance = omega + alpha * r.powi(2) + beta * variance;
        }

        assert!(
            (loglik - expected_loglik).abs() < 1e-8,
            "Expected Gaussian log-likelihood {}, got {}",
            expected_loglik,
            loglik
        );
    }
    #[pg_test]
    fn test_pgquant_garch11_t() {
        // Generate synthetic GARCH(1,1)-t returns
        let true_omega = 0.00001;
        let true_alpha = 0.1;
        let true_beta = 0.8;
        let true_nu = 6.0;

        let mut seed: u64 = 12345;
        let mut next_uniform = || -> f64 {
            seed = seed
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (seed >> 11) as f64 / (1u64 << 53) as f64
        };
        let mut next_normal = || -> f64 {
            let u1 = next_uniform().max(1e-15);
            let u2 = next_uniform();
            (-2.0 * u1.ln()).sqrt() * (2.0 * std::f64::consts::PI * u2).cos()
        };

        let mut next_t = || -> f64 {
            let z = next_normal();
            let mut v = 0.0;
            for _ in 0..(true_nu as usize) {
                let n = next_normal();
                v += n * n;
            }
            z / (v / true_nu).sqrt()
        };

        let mut returns = Vec::with_capacity(1000);
        let mut var: f64 = true_omega / (1.0 - true_alpha - true_beta);
        for _ in 0..1000 {
            // Standardized t has variance nu/(nu-2). To make variance exactly 1, we scale it.
            let z = next_t() * ((true_nu - 2.0) / true_nu).sqrt();
            let r = var.sqrt() * z;
            returns.push(r);
            var = true_omega + true_alpha * (r * r) + true_beta * var;
        }

        let result = super::pgquant_garch11_t(returns).unwrap();
        let res_vec: Vec<_> = result.collect();
        assert_eq!(res_vec.len(), 1);

        let (omega, alpha, beta, nu, _loglik) = res_vec[0];

        assert!(omega > 0.0);
        assert!(alpha >= 0.0);
        assert!(beta >= 0.0);
        assert!(alpha + beta < 1.0);
        assert!(nu > 2.0);
    }
}

#[cfg(test)]
mod unit_tests {
    #[test]
    fn test_garch11_initial_simplex_stationarity() {
        let sample_var = 0.0004;

        // Normal GARCH initial simplex
        let init_param = vec![sample_var * 0.05, 0.05, 0.85];
        let simplex_normal = vec![
            init_param.clone(),
            vec![sample_var * 0.1, 0.05, 0.85],
            vec![sample_var * 0.05, 0.1, 0.85],
            vec![sample_var * 0.05, 0.05, 0.90],
        ];

        for (idx, vertex) in simplex_normal.iter().enumerate() {
            let omega = vertex[0];
            let alpha = vertex[1];
            let beta = vertex[2];
            assert!(omega > 0.0, "Vertex {idx}: omega must be > 0");
            assert!(alpha > 0.0, "Vertex {idx}: alpha must be > 0");
            assert!(beta > 0.0, "Vertex {idx}: beta must be > 0");
            assert!(
                alpha + beta < 1.0,
                "Vertex {idx}: alpha + beta must be < 1.0 for stationarity, got {}",
                alpha + beta
            );
        }

        // Student-t GARCH initial simplex
        let init_param_t = vec![sample_var * 0.05, 0.05, 0.85, 5.0];
        let simplex_t = vec![
            init_param_t.clone(),
            vec![sample_var * 0.1, 0.05, 0.85, 5.0],
            vec![sample_var * 0.05, 0.1, 0.85, 5.0],
            vec![sample_var * 0.05, 0.05, 0.90, 5.0],
            vec![sample_var * 0.05, 0.05, 0.85, 8.0],
        ];

        for (idx, vertex) in simplex_t.iter().enumerate() {
            let omega = vertex[0];
            let alpha = vertex[1];
            let beta = vertex[2];
            let nu = vertex[3];
            assert!(omega > 0.0, "Vertex {idx}: omega must be > 0");
            assert!(alpha > 0.0, "Vertex {idx}: alpha must be > 0");
            assert!(beta > 0.0, "Vertex {idx}: beta must be > 0");
            assert!(
                alpha + beta < 1.0,
                "Vertex {idx}: alpha + beta must be < 1.0 for stationarity, got {}",
                alpha + beta
            );
            assert!(nu > 2.0, "Vertex {idx}: nu must be > 2.0, got {}", nu);
        }
    }
}
