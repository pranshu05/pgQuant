use super::validation::is_symmetric;
use nalgebra::{DMatrix, DVector};
use pgrx::prelude::*;

/// Calculates the unconstrained mean-variance optimal portfolio weights.
///
/// Formula: w = (1 / risk_aversion) * Sigma^{-1} * (mu - r_f * 1)
///
/// # Arguments
/// * `returns` - An array of expected returns (length N).
/// * `cov_matrix` - A flattened 1D array of the covariance matrix (length N * N, row-major).
/// * `risk_free_rate` - The risk-free rate.
/// * `risk_aversion` - The risk aversion parameter (lambda).
///
/// # Returns
/// An array of optimal weights for the risky assets.
#[pg_extern]
pub fn pgquant_mv_optimize_unconstrained(
    returns: Vec<f64>,
    cov_matrix: Vec<f64>,
    risk_free_rate: f64,
    risk_aversion: f64,
) -> Result<Vec<f64>, pgrx::spi::Error> {
    let n = returns.len();
    if n == 0 {
        pgrx::error!("Returns array cannot be empty.");
    }
    if returns.iter().any(|r| r.is_nan() || r.is_infinite()) {
        pgrx::error!("Returns array cannot contain NaN or infinite values.");
    }
    if cov_matrix.len() != n * n {
        pgrx::error!("Covariance matrix length must be N^2 where N is the length of returns.");
    }
    if cov_matrix.iter().any(|c| c.is_nan() || c.is_infinite()) {
        pgrx::error!("Covariance matrix cannot contain NaN or infinite values.");
    }
    if risk_free_rate.is_nan() || risk_free_rate.is_infinite() {
        pgrx::error!("Risk-free rate cannot be NaN or infinite.");
    }
    if risk_aversion <= 0.0 || risk_aversion.is_nan() || risk_aversion.is_infinite() {
        pgrx::error!("Risk aversion must be > 0 and finite.");
    }

    if !is_symmetric(&cov_matrix, n) {
        pgrx::error!("Covariance matrix must be symmetric.");
    }

    let mu = DVector::from_vec(returns);
    let cov = DMatrix::from_row_slice(n, n, &cov_matrix);

    let mut excess_returns = mu;
    for i in 0..n {
        excess_returns[i] -= risk_free_rate;
    }

    // We want to solve: cov * w_unscaled = excess_returns
    // Try Cholesky first, fallback to pseudo-inverse if not positive definite
    let w_unscaled = match cov.clone().cholesky() {
        Some(chol) => chol.solve(&excess_returns),
        None => {
            let pinv = cov.pseudo_inverse(1e-9).unwrap_or_else(|_| {
                pgrx::error!("Failed to compute pseudo-inverse of covariance matrix.")
            });
            pinv * excess_returns
        }
    };

    let mut w = w_unscaled;
    for i in 0..n {
        w[i] /= risk_aversion;
    }

    Ok(w.as_slice().to_vec())
}

#[cfg(feature = "pg_test")]
#[pg_schema]
mod tests {
    use super::*;

    #[pg_test(error = "Covariance matrix must be symmetric.")]
    fn test_unconstrained_rejects_asymmetric_covariance() {
        let _ = pgquant_mv_optimize_unconstrained(
            vec![0.10, 0.12],
            vec![0.04, 0.01, 0.03, 0.05],
            0.02,
            2.0,
        );
    }

    #[pg_test]
    fn test_pgquant_mv_optimize_unconstrained() {
        let returns = vec![0.10, 0.12];
        let cov = vec![0.04, 0.01, 0.01, 0.05];
        let rf = 0.02;
        let lambda = 2.0;

        let w = pgquant_mv_optimize_unconstrained(returns, cov, rf, lambda).unwrap();

        assert!((w[0] - 0.7894736842105263).abs() < 1e-6);
        assert!((w[1] - 0.8421052631578947).abs() < 1e-6);
    }
}
