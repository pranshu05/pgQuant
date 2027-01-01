use crate::mle::optimize_mle_1d;
use pgrx::prelude::*;

fn ewma_initial_variance(returns: &[f64]) -> f64 {
    returns[0] * returns[0]
}

/// Computes the Exponentially Weighted Moving Average (EWMA) volatility series.
/// Given an array of returns and a decay factor lambda (e.g., 0.94 for RiskMetrics).
/// Returns an array of volatilities of the same length.
/// Index t is the one-step-ahead volatility forecast for return r[t],
/// emitted before incorporating r[t] into the variance update.
/// The first element is the absolute value of the first return.
/// Initial variance is the first squared return, so the series
/// is prefix-stable for a fixed lambda.
#[pg_extern]
pub fn pgquant_ewma_vol(returns: Vec<f64>, lambda: f64) -> Vec<f64> {
    if returns.is_empty() {
        return Vec::new();
    }

    if !lambda.is_finite() || lambda <= 0.0 || lambda >= 1.0 {
        pgrx::error!("Lambda must be between 0 and 1 (exclusive).");
    }

    if returns.iter().any(|r| !r.is_finite()) {
        pgrx::error!("Returns must contain only finite values.");
    }

    // Seed with the first squared return to avoid look-ahead bias.
    let initial_var = ewma_initial_variance(&returns);

    let mut vol_series = Vec::with_capacity(returns.len());
    let mut current_var = initial_var;

    for r in returns {
        vol_series.push(current_var.sqrt());
        current_var = lambda * current_var + (1.0 - lambda) * (r * r);
    }

    vol_series
}

/// Estimates the optimal EWMA lambda via MLE using Brent's method.
/// Returns the lambda that maximizes the Gaussian log-likelihood
/// of the EWMA variance model given observed returns.
/// Uses the first squared return as the initial variance.
/// The first observation is scored against this initial variance.
/// Each observation is scored before its variance update, matching
/// the forecast timing of pgquant_ewma_vol.
/// Non-positive variance is floored at 1e-12 for likelihood evaluation.
#[pg_extern]
pub fn pgquant_ewma_lambda_mle(returns: Vec<f64>) -> f64 {
    if returns.len() < 3 {
        pgrx::error!("Need at least 3 observations for lambda estimation");
    }
    if returns.iter().any(|r| !r.is_finite()) {
        pgrx::error!("Returns must contain only finite values.");
    }

    // Use the same initial variance as pgquant_ewma_vol.
    let initial_var = ewma_initial_variance(&returns);

    let init_state = |_lambda| Some(initial_var);

    let ll_obs = |current_var: &mut f64, r: f64, lambda: f64| -> f64 {
        if *current_var <= 0.0 {
            *current_var = 1e-12;
        }
        let ll = -0.5 * (current_var.ln() + (r * r) / *current_var);
        *current_var = lambda * *current_var + (1.0 - lambda) * (r * r);
        ll
    };

    let lo = 0.01_f64;
    let hi = 0.9999_f64;

    let result = optimize_mle_1d(&returns, ll_obs, init_state, lo, hi, 200)
        .unwrap_or_else(|e| pgrx::error!("Optimization failed: {}", e));

    result.0
}
#[cfg(feature = "pg_test")]
#[pg_schema]
mod tests {
    use super::*;

    #[pg_test(error = "Returns must contain only finite values.")]
    fn test_pgq_ewma_vol_nan_return() {
        Spi::run("SELECT pgq_ewma_vol(ARRAY[0.01, 'NaN'::float8, 0.03]::float8[], 0.94::float8)")
            .unwrap();
    }

    #[pg_test]
    fn test_ewma_forecast_timing() {
        let returns = vec![0.01_f64, -0.02, 0.03, -0.04];
        let lambda = 0.94_f64;
        let vols = pgquant_ewma_vol(returns.clone(), lambda);

        assert_eq!(vols.len(), returns.len());

        for i in 1..vols.len() {
            let expected = lambda * vols[i - 1].powi(2) + (1.0 - lambda) * returns[i - 1].powi(2);

            assert!(
                (vols[i].powi(2) - expected).abs() < 1e-14,
                "Incorrect forecast variance at index {}",
                i
            );
        }
    }
    #[pg_test(error = "Returns must contain only finite values.")]
    fn test_ewma_lambda_mle_nan_return() {
        pgquant_ewma_lambda_mle(vec![0.01, f64::NAN, 0.03]);
    }
    #[pg_test(error = "Lambda must be between 0 and 1 (exclusive).")]
    fn test_ewma_vol_nan_lambda() {
        pgquant_ewma_vol(vec![0.01, 0.02, 0.03], f64::NAN);
    }

    #[pg_test(error = "Lambda must be between 0 and 1 (exclusive).")]
    fn test_ewma_vol_positive_infinite_lambda() {
        pgquant_ewma_vol(vec![0.01, 0.02, 0.03], f64::INFINITY);
    }

    #[pg_test(error = "Lambda must be between 0 and 1 (exclusive).")]
    fn test_ewma_vol_negative_infinite_lambda() {
        pgquant_ewma_vol(vec![0.01, 0.02, 0.03], f64::NEG_INFINITY);
    }

    #[pg_test(error = "Returns must contain only finite values.")]
    fn test_ewma_vol_nan_return() {
        pgquant_ewma_vol(vec![0.01, f64::NAN, 0.03], 0.94);
    }

    #[pg_test(error = "Returns must contain only finite values.")]
    fn test_ewma_vol_positive_infinite_return() {
        pgquant_ewma_vol(vec![0.01, f64::INFINITY, 0.03], 0.94);
    }

    #[pg_test(error = "Returns must contain only finite values.")]
    fn test_ewma_vol_negative_infinite_return() {
        pgquant_ewma_vol(vec![0.01, f64::NEG_INFINITY, 0.03], 0.94);
    }
    #[pg_test]
    fn test_ewma_vol() {
        let returns = vec![0.01, -0.02, 0.015];
        let lambda = 0.94;

        let vols = pgquant_ewma_vol(returns.clone(), lambda);

        // Initial variance = 0.01^2 = 0.0001.
        // Subsequent forecast variances = 0.0001 and 0.000118.
        assert_eq!(vols.len(), 3);
        assert!((vols[0] - 0.01).abs() < 1e-12);
        assert!((vols[1] - 0.01).abs() < 1e-12);
        assert!((vols[2] - 0.000118_f64.sqrt()).abs() < 1e-12);
    }

    #[pg_test]
    fn test_ewma_vol_prefix_stability() {
        let returns = vec![0.01, -0.02, 0.03, 0.005];

        for lambda in [0.5, 0.94, 0.99] {
            let full = pgquant_ewma_vol(returns.clone(), lambda);

            for k in 0..=returns.len() {
                let prefix = pgquant_ewma_vol(returns[..k].to_vec(), lambda);

                assert_eq!(prefix.as_slice(), &full[..k]);
            }
        }
    }

    #[pg_test]
    fn test_ewma_vol_first_observation() {
        for first in [-0.02_f64, 0.0, 0.02] {
            for lambda in [0.5, 0.94, 0.99] {
                let vols = pgquant_ewma_vol(vec![first, 0.03, -0.01], lambda);

                assert!((vols[0] - first.abs()).abs() < 1e-12);
            }
        }
    }

    #[pg_test]
    fn test_ewma_lambda_mle_recovers_known_lambda() {
        // Generate synthetic returns from an EWMA process with known lambda.
        // We use a deterministic pseudo-random sequence (simple LCG) to
        // create realistic-looking returns without depending on rand.
        let true_lambda = 0.94;
        let n = 1000;

        // Simple LCG for deterministic pseudo-random normals (Box-Muller)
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

        // Simulate: r_t = sigma_t * z_t, where z_t ~ N(0,1)
        // sigma_t^2 = lambda * sigma_{t-1}^2 + (1-lambda) * r_{t-1}^2
        let mut var: f64 = 0.0002; // initial daily variance (~1.4% vol)
        let mut returns = Vec::with_capacity(n);
        for _ in 0..n {
            let z = next_normal();
            let r = var.sqrt() * z;
            returns.push(r);
            var = true_lambda * var + (1.0 - true_lambda) * r * r;
        }

        let estimated = pgquant_ewma_lambda_mle(returns);

        // With 1000 observations generated from lambda=0.94,
        // the MLE should recover something close (within ±0.05).
        assert!(
            (estimated - true_lambda).abs() < 0.05,
            "Expected lambda near {}, got {}",
            true_lambda,
            estimated
        );
    }

    #[pg_test]
    fn test_ewma_nll_is_minimised_interior() {
        // Verify the NLL function actually has an interior minimum
        // (not at the boundary) for the synthetic data, by checking
        // that the estimated lambda gives a lower NLL than the boundaries.
        let mut seed: u64 = 67890;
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

        let mut var: f64 = 0.0001;
        let mut returns = Vec::with_capacity(500);
        for _ in 0..500 {
            let z = next_normal();
            let r = var.sqrt() * z;
            returns.push(r);
            var = 0.92 * var + 0.08 * r * r;
        }

        let est = pgquant_ewma_lambda_mle(returns.clone());
        let ll_obs = |current_var: &mut f64, r: f64, lambda: f64| -> f64 {
            if *current_var <= 0.0 {
                *current_var = 1e-12;
            }
            let ll = -0.5 * (current_var.ln() + (r * r) / *current_var);
            *current_var = lambda * *current_var + (1.0 - lambda) * (r * r);
            ll
        };
        let initial_var = returns[0] * returns[0];
        let mut nll_est = 0.0;
        let mut state_est = initial_var;
        for &r in &returns {
            nll_est -= ll_obs(&mut state_est, r, est);
        }
        let mut nll_low = 0.0;
        let mut state_low = initial_var;
        for &r in &returns {
            nll_low -= ll_obs(&mut state_low, r, 0.05);
        }
        let mut nll_high = 0.0;
        let mut state_high = initial_var;
        for &r in &returns {
            nll_high -= ll_obs(&mut state_high, r, 0.999);
        }

        assert!(
            nll_est <= nll_low,
            "NLL at estimated lambda ({} at {}) should be <= NLL at boundary ({} at 0.05)",
            nll_est,
            est,
            nll_low
        );
        assert!(
            nll_est <= nll_high,
            "NLL at estimated lambda ({} at {}) should be <= NLL at boundary ({} at 0.999)",
            nll_est,
            est,
            nll_high
        );
    }
}

#[cfg(test)]
mod unit_tests {
    use super::*;

    #[test]
    fn test_ewma_initial_variance() {
        let expected = 0.02_f64 * 0.02;

        assert_eq!(ewma_initial_variance(&[-0.02]), expected);
        assert_eq!(ewma_initial_variance(&[-0.02, 0.5, -0.7]), expected);
        assert_eq!(ewma_initial_variance(&[0.0, 0.1]), 0.0);
    }
}
