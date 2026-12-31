use super::validation::is_symmetric;
use nalgebra::{DMatrix, DVector};
use pgrx::prelude::*;

/// Calculates the Black-Litterman posterior expected returns and covariance matrix.
///
/// Covariance-form conditioning:
/// Pi = risk_aversion * Cov * market_weights
/// A = tau * Cov
/// S = P * A * P^T + Omega
/// E[R] = Pi + A * P^T * S^-1 * (Q - P * Pi)
/// Sigma_p = Cov + A - A * P^T * S^-1 * P * A
///
/// Supports singular prior covariance when S is positive definite.
/// With no views, returns Pi and Cov + A.
///
/// # Arguments
/// * `market_weights` - Array of market capitalization weights (length N).
/// * `cov_matrix` - Flattened covariance matrix (length N * N).
/// * `risk_aversion` - The risk aversion parameter (delta).
/// * `tau` - Weight-on-views scalar (typically 0.05).
/// * `p_matrix` - Flattened views matrix P (length K * N).
/// * `q_vector` - Array of view expected returns Q (length K).
/// * `omega_matrix` - Flattened uncertainty matrix of views Omega (length K * K).
///
/// # Returns
/// A composite type containing `(expected_returns, posterior_cov_matrix)`.
/// We will implement this as returning `(Vec<f64>, Vec<f64>)` directly via pgrx.
///
pub fn compute_black_litterman(
    market_weights: &[f64],
    cov_matrix: &[f64],
    risk_aversion: f64,
    tau: f64,
    p_matrix: &[f64],
    q_vector: &[f64],
    omega_matrix: &[f64],
) -> Result<(Vec<f64>, Vec<f64>), &'static str> {
    let n = market_weights.len();
    let k = q_vector.len();

    if n == 0 {
        return Err("Market weights array cannot be empty.");
    }
    if cov_matrix.len() != n * n {
        return Err("Covariance matrix length must be N^2.");
    }
    if p_matrix.len() != k * n {
        return Err("P matrix length must be K*N.");
    }
    if omega_matrix.len() != k * k {
        return Err("Omega matrix length must be K^2.");
    }
    if risk_aversion <= 0.0 || risk_aversion.is_nan() || risk_aversion.is_infinite() {
        return Err("Risk aversion must be > 0 and finite.");
    }
    if tau <= 0.0 || tau.is_nan() || tau.is_infinite() {
        return Err("Tau must be > 0 and finite.");
    }
    if market_weights.iter().any(|w| w.is_nan() || w.is_infinite()) {
        return Err("Market weights cannot contain NaN or infinite values.");
    }
    if cov_matrix.iter().any(|c| c.is_nan() || c.is_infinite()) {
        return Err("Covariance matrix cannot contain NaN or infinite values.");
    }
    if p_matrix.iter().any(|p| p.is_nan() || p.is_infinite()) {
        return Err("P matrix cannot contain NaN or infinite values.");
    }
    if q_vector.iter().any(|q| q.is_nan() || q.is_infinite()) {
        return Err("Q vector cannot contain NaN or infinite values.");
    }
    if omega_matrix.iter().any(|o| o.is_nan() || o.is_infinite()) {
        return Err("Omega matrix cannot contain NaN or infinite values.");
    }

    if !is_symmetric(cov_matrix, n) {
        return Err("Covariance matrix must be symmetric.");
    }
    if !is_symmetric(omega_matrix, k) {
        return Err("Omega matrix must be symmetric.");
    }

    let w_mkt = DVector::from_row_slice(market_weights);
    let cov = DMatrix::from_row_slice(n, n, cov_matrix);
    let p = DMatrix::from_row_slice(k, n, p_matrix);
    let q = DVector::from_row_slice(q_vector);
    let omega = DMatrix::from_row_slice(k, k, omega_matrix);

    // Pi = delta * Cov * w_mkt
    let pi = risk_aversion * &cov * w_mkt;

    // tau_cov = tau * Cov
    let tau_cov = tau * &cov;

    // With no views, retain the prior mean and predictive covariance.
    let (expected_returns, posterior_covariance) = if k == 0 {
        (pi, &cov + &tau_cov)
    } else {
        // A = tau * Cov
        // S = P * A * P^T + Omega
        let cross_cov = &tau_cov * p.transpose();
        let innovation_cov = &p * &cross_cov + omega;

        let cholesky = innovation_cov
            .cholesky()
            .ok_or("Innovation covariance must be positive definite.")?;

        // Solve S * X = P * A instead of forming S^-1.
        let gain = cholesky.solve(&cross_cov.transpose()).transpose();
        let innovation = q - &p * &pi;

        let expected_returns = pi + &gain * innovation;
        let posterior_covariance = &cov + &tau_cov - &gain * cross_cov.transpose();

        (expected_returns, posterior_covariance)
    };

    Ok((
        expected_returns.as_slice().to_vec(),
        posterior_covariance.as_slice().to_vec(),
    ))
}

#[pg_extern]
#[allow(clippy::type_complexity)]
pub fn pgquant_black_litterman(
    market_weights: Vec<f64>,
    cov_matrix: Vec<f64>,
    risk_aversion: f64,
    tau: f64,
    p_matrix: Vec<f64>,
    q_vector: Vec<f64>,
    omega_matrix: Vec<f64>,
) -> Result<
    TableIterator<
        'static,
        (
            name!(expected_returns, Vec<f64>),
            name!(posterior_covariance, Vec<f64>),
        ),
    >,
    pgrx::spi::Error,
> {
    let (er, cov_p) = compute_black_litterman(
        &market_weights,
        &cov_matrix,
        risk_aversion,
        tau,
        &p_matrix,
        &q_vector,
        &omega_matrix,
    )
    .unwrap_or_else(|e| pgrx::error!("{}", e));

    Ok(TableIterator::new(std::iter::once((er, cov_p))))
}

#[cfg(test)]
mod unit_tests {
    use super::*;

    #[test]
    fn test_black_litterman_singular_prior() {
        let (returns, covariance) = compute_black_litterman(
            &[0.5, 0.5],
            &[0.0625, 0.0625, 0.0625, 0.0625],
            2.0,
            1.0,
            &[1.0, -1.0],
            &[0.125],
            &[0.0625],
        )
        .unwrap();

        for value in returns {
            assert!((value - 0.125).abs() < 1e-12);
        }

        let spread_variance = covariance[0] - covariance[1] - covariance[2] + covariance[3];

        assert!(spread_variance.abs() < 1e-12);

        for value in covariance {
            assert!((value - 0.125).abs() < 1e-12);
        }
    }

    #[test]
    fn test_black_litterman_singular_prior_without_views() {
        let (returns, covariance) =
            compute_black_litterman(&[0.5, 0.5], &[0.0625; 4], 2.0, 1.0, &[], &[], &[]).unwrap();

        assert_eq!(returns, vec![0.125; 2]);
        assert_eq!(covariance, vec![0.125; 4]);
    }

    #[test]
    fn test_black_litterman_exact_informative_view() {
        let (returns, covariance) = compute_black_litterman(
            &[0.5, 0.5],
            &[0.0625; 4],
            2.0,
            1.0,
            &[1.0, 1.0],
            &[0.5],
            &[0.0],
        )
        .unwrap();

        for value in returns {
            assert!((value - 0.25).abs() < 1e-12);
        }

        for value in covariance {
            assert!((value - 0.0625).abs() < 1e-12);
        }
    }

    #[test]
    fn test_black_litterman_rejects_singular_innovation() {
        let result = compute_black_litterman(
            &[0.5, 0.5],
            &[0.0625; 4],
            2.0,
            1.0,
            &[1.0, -1.0],
            &[0.125],
            &[0.0],
        );

        assert_eq!(
            result.unwrap_err(),
            "Innovation covariance must be positive definite."
        );
    }

    #[test]
    fn test_black_litterman_analytical() {
        let market_weights = vec![0.5, 0.5];
        let cov_matrix = vec![0.04, 0.01, 0.01, 0.05];
        let risk_aversion = 2.0;
        let tau = 0.05;
        let p_matrix = vec![1.0, -1.0];
        let q_vector = vec![0.05];
        let omega_matrix = vec![0.01];

        let (er, cov_p) = compute_black_litterman(
            &market_weights,
            &cov_matrix,
            risk_aversion,
            tau,
            &p_matrix,
            &q_vector,
            &omega_matrix,
        )
        .unwrap();

        assert!((er[0] - 0.05666667).abs() < 1e-6);
        assert!((er[1] - 0.05111111).abs() < 1e-6);

        assert!((cov_p[0] - 0.04183333).abs() < 1e-6);
        assert!((cov_p[1] - 0.01072222).abs() < 1e-6);
        assert!((cov_p[2] - 0.01072222).abs() < 1e-6);
        assert!((cov_p[3] - 0.05220370).abs() < 1e-6);
    }

    #[test]
    fn test_black_litterman_rejects_asymmetric_covariance() {
        let result = compute_black_litterman(
            &[0.5, 0.5],
            &[0.04, 0.01, 0.03, 0.05],
            2.0,
            0.05,
            &[1.0, -1.0],
            &[0.05],
            &[0.01],
        );

        assert_eq!(result.unwrap_err(), "Covariance matrix must be symmetric.");
    }

    #[test]
    fn test_black_litterman_rejects_asymmetric_omega() {
        let result = compute_black_litterman(
            &[0.5, 0.5],
            &[0.04, 0.01, 0.01, 0.05],
            2.0,
            0.05,
            &[1.0, 0.0, 0.0, 1.0],
            &[0.05, 0.06],
            &[0.04, 0.01, 0.03, 0.05],
        );

        assert_eq!(result.unwrap_err(), "Omega matrix must be symmetric.");
    }

    #[test]
    fn test_black_litterman_validation() {
        assert!(compute_black_litterman(&[], &[], 2.0, 0.05, &[], &[], &[]).is_err());
        assert!(
            compute_black_litterman(&[0.5, 0.5], &[0.04], 2.0, 0.05, &[1.0], &[0.05], &[0.01])
                .is_err()
        );
        assert!(compute_black_litterman(
            &[0.5, 0.5],
            &[0.04, 0.0, 0.0, 0.04],
            -1.0,
            0.05,
            &[1.0, -1.0],
            &[0.05],
            &[0.01]
        )
        .is_err());
    }
}

#[cfg(feature = "pg_test")]
#[pg_schema]
mod tests {
    use super::*;

    #[pg_test(error = "Covariance matrix must be symmetric.")]
    fn test_pgquant_black_litterman_asymmetric_covariance() {
        let _ = pgquant_black_litterman(
            vec![0.5, 0.5],
            vec![0.04, 0.01, 0.03, 0.05],
            2.0,
            0.05,
            vec![1.0, -1.0],
            vec![0.05],
            vec![0.01],
        );
    }

    #[pg_test(error = "Omega matrix must be symmetric.")]
    fn test_pgquant_black_litterman_asymmetric_omega() {
        let _ = pgquant_black_litterman(
            vec![0.5, 0.5],
            vec![0.04, 0.01, 0.01, 0.05],
            2.0,
            0.05,
            vec![1.0, 0.0, 0.0, 1.0],
            vec![0.05, 0.06],
            vec![0.04, 0.01, 0.03, 0.05],
        );
    }

    #[pg_test]
    fn test_pgquant_black_litterman_singular_prior() {
        Spi::connect(|client| {
            let table = client.select(
                "SELECT * FROM pgquant_black_litterman(
                    ARRAY[0.5, 0.5]::float8[],
                    ARRAY[0.0625, 0.0625, 0.0625, 0.0625]::float8[],
                    2.0,
                    1.0,
                    ARRAY[1.0, -1.0]::float8[],
                    ARRAY[0.125]::float8[],
                    ARRAY[0.0625]::float8[]
                )",
                None,
                &[],
            )?;

            assert_eq!(table.len(), 1);

            for row in table {
                let returns = row.get::<Vec<f64>>(1)?.unwrap();
                let covariance = row.get::<Vec<f64>>(2)?.unwrap();

                assert_eq!(returns.len(), 2);
                assert_eq!(covariance.len(), 4);

                for value in returns {
                    assert!((value - 0.125).abs() < 1e-12);
                }

                for value in covariance {
                    assert!((value - 0.125).abs() < 1e-12);
                }
            }

            Ok::<_, pgrx::spi::Error>(())
        })
        .unwrap();
    }

    #[pg_test]
    fn test_pgquant_black_litterman() {
        let market_weights = vec![0.5, 0.5];
        let cov_matrix = vec![0.04, 0.01, 0.01, 0.05];
        let risk_aversion = 2.0;
        let tau = 0.05;
        let p_matrix = vec![1.0, -1.0];
        let q_vector = vec![0.05];
        let omega_matrix = vec![0.01];

        let mut iter = pgquant_black_litterman(
            market_weights,
            cov_matrix,
            risk_aversion,
            tau,
            p_matrix,
            q_vector,
            omega_matrix,
        )
        .unwrap();
        let (er, cov_p) = iter.next().unwrap();

        assert!((er[0] - 0.05666667).abs() < 1e-6);
        assert!((er[1] - 0.05111111).abs() < 1e-6);

        assert!((cov_p[0] - 0.04183333).abs() < 1e-6);
        assert!((cov_p[1] - 0.01072222).abs() < 1e-6);
        assert!((cov_p[2] - 0.01072222).abs() < 1e-6);
        assert!((cov_p[3] - 0.05220370).abs() < 1e-6);
    }
}
