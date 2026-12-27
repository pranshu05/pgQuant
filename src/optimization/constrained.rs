use super::validation::is_symmetric;
use clarabel::algebra::*;
use clarabel::solver::*;
use pgrx::prelude::*;

fn build_objective(
    returns: &[f64],
    cov_matrix: &[f64],
    risk_free_rate: f64,
    risk_aversion: f64,
) -> (CscMatrix<f64>, Vec<f64>) {
    let n = returns.len();
    // Build upper triangular P matrix in CSC format
    let mut p_colptr = vec![0; n + 1];
    let mut p_rowval = Vec::new();
    let mut p_nzval = Vec::new();

    let mut nnz = 0;
    for j in 0..n {
        p_colptr[j] = nnz;
        for i in 0..=j {
            let val = cov_matrix[i * n + j];
            if val != 0.0 {
                p_rowval.push(i);
                p_nzval.push(val);
                nnz += 1;
            }
        }
    }
    p_colptr[n] = nnz;
    // Build q vector: - (mu - r_f) / lambda
    let mut q = vec![0.0; n];
    for i in 0..n {
        q[i] = -(returns[i] - risk_free_rate) / risk_aversion;
    }

    // A common linear offset is constant because weights sum to one.
    // Remove it before scaling so it cannot overwhelm small risk terms.
    if q.iter().all(|value| value.is_finite()) {
        let min = q.iter().copied().fold(f64::INFINITY, f64::min);
        let max = q.iter().copied().fold(f64::NEG_INFINITY, f64::max);

        let center = if min == max {
            min
        } else {
            min * 0.5 + max * 0.5
        };

        for value in &mut q {
            *value -= center;
        }
    }

    // Scale both objective terms together to improve numerical
    // precision without changing the mathematical minimizer.
    let scale = p_nzval
        .iter()
        .chain(q.iter())
        .fold(0.0_f64, |max, &value| max.max(value.abs()));

    // Leave an all-zero objective and larger objectives unchanged.
    if scale > 0.0 && scale < 1.0 {
        for value in &mut p_nzval {
            *value /= scale;
        }
        for value in &mut q {
            *value /= scale;
        }
    }

    let p_mat = CscMatrix::new(n, n, p_colptr, p_rowval, p_nzval);

    (p_mat, q)
}

/// Calculates the long-only constrained mean-variance optimal portfolio weights.
///
/// Formulation:
/// Minimize 1/2 w^T \Sigma w - 1/\lambda (\mu - r_f 1)^T w
/// Subject to:
///     w^T 1 = 1   (sum of weights is 1)
///     w >= 0      (no short selling)
///
/// # Arguments
/// * `returns` - An array of expected returns (length N).
/// * `cov_matrix` - A flattened 1D array of the covariance matrix (length N * N, row-major).
/// * `risk_free_rate` - The risk-free rate.
/// * `risk_aversion` - The finite, strictly positive risk aversion parameter (lambda).
///
/// # Returns
/// An array of optimal weights for the risky assets.
#[pg_extern]
pub fn pgquant_mv_optimize_constrained(
    returns: Vec<f64>,
    cov_matrix: Vec<f64>,
    risk_free_rate: f64,
    risk_aversion: f64,
) -> Result<Vec<f64>, pgrx::spi::Error> {
    let n = returns.len();
    if n == 0 {
        pgrx::error!("Returns array cannot be empty.");
    }
    if cov_matrix.len() != n * n {
        pgrx::error!("Covariance matrix length must be N^2 where N is the length of returns.");
    }
    if !risk_aversion.is_finite() || risk_aversion <= 0.0 {
        pgrx::error!("Risk aversion must be finite and > 0.");
    }
    if !risk_free_rate.is_finite()
        || returns.iter().any(|r| !r.is_finite())
        || cov_matrix.iter().any(|v| !v.is_finite())
    {
        pgrx::error!("Objective inputs must be finite.");
    }

    if !is_symmetric(&cov_matrix, n) {
        pgrx::error!("Covariance matrix must be symmetric.");
    }

    let (p_mat, q) = build_objective(&returns, &cov_matrix, risk_free_rate, risk_aversion);

    if q.iter().any(|v| !v.is_finite()) {
        pgrx::error!("Objective coefficients must be finite.");
    }

    // Build constraint matrix A
    // Row 0: sum(w) = 1
    // Rows 1..=N: -w <= 0 (i.e. w >= 0)
    let mut a_colptr = vec![0; n + 1];
    let mut a_rowval = Vec::new();
    let mut a_nzval = Vec::new();

    let mut a_nnz = 0;
    for (j, colptr) in a_colptr.iter_mut().enumerate().take(n) {
        *colptr = a_nnz;

        // Sum to 1 constraint
        a_rowval.push(0);
        a_nzval.push(1.0);
        a_nnz += 1;

        // Non-negativity constraint
        a_rowval.push(j + 1);
        a_nzval.push(-1.0);
        a_nnz += 1;
    }
    a_colptr[n] = a_nnz;
    let a_mat = CscMatrix::new(1 + n, n, a_colptr, a_rowval, a_nzval);

    // b vector
    let mut b = vec![0.0; n + 1];
    b[0] = 1.0;

    // Cones definition
    let cones = vec![
        ZeroConeT(1),        // For sum(w) = 1
        NonnegativeConeT(n), // For w >= 0
    ];

    let settings = DefaultSettings {
        verbose: false,
        ..Default::default()
    };

    let mut solver = DefaultSolver::new(&p_mat, &q, &a_mat, &b, &cones, settings);

    solver.solve();

    if solver.solution.status == SolverStatus::Solved
        || solver.solution.status == SolverStatus::AlmostSolved
    {
        Ok(solver.solution.x.clone())
    } else {
        pgrx::error!("QP solver failed to converge: {:?}", solver.solution.status);
    }
}

#[cfg(test)]
mod unit_tests {
    use super::*;

    #[test]
    fn test_objective_preserves_small_nonzero_entries() {
        let (p, q) = build_objective(&[0.0, 0.0], &[2.0, 1e-13, 1e-13, 3.0], 0.0, 2.0);

        assert_eq!(p.colptr, vec![0, 1, 3]);
        assert_eq!(p.rowval, vec![0, 0, 1]);
        assert_eq!(p.nzval, vec![2.0, 1e-13, 3.0]);
        assert_eq!(q, vec![0.0, 0.0]);
    }

    #[test]
    fn test_small_objective_uses_common_scale() {
        let (p, q) = build_objective(&[5e-13, 3e-13], &[4e-13, 1e-13, 1e-13, 9e-13], 0.0, 2.0);

        assert_eq!(p.nzval.len(), 3);
        assert!((p.nzval[0] - 4.0 / 9.0).abs() < 1e-12);
        assert!((p.nzval[1] - 1.0 / 9.0).abs() < 1e-12);
        assert!((p.nzval[2] - 1.0).abs() < 1e-12);
        // Centering preserves the difference between coefficients.
        assert!((q[0] - q[1] + 1.0 / 9.0).abs() < 1e-12);
        assert!((q[0] + q[1]).abs() < 1e-12);
    }

    #[test]
    fn test_centering_extreme_finite_coefficients() {
        let (_, q) = build_objective(&[-f64::MAX, f64::MAX], &[0.0, 0.0, 0.0, 0.0], 0.0, 1.0);

        assert_eq!(q, vec![f64::MAX, -f64::MAX]);
    }

    #[test]
    fn test_zero_objective_remains_zero() {
        let (p, q) = build_objective(&[0.0, 0.0], &[0.0, 0.0, 0.0, 0.0], 0.0, 2.0);

        assert!(p.nzval.is_empty());
        assert_eq!(q, vec![0.0, 0.0]);
    }
}

#[cfg(feature = "pg_test")]
#[pg_schema]
mod tests {
    use super::*;

    #[pg_test(error = "Covariance matrix must be symmetric.")]
    fn test_constrained_rejects_asymmetric_covariance() {
        let _ = pgquant_mv_optimize_constrained(
            vec![0.10, 0.12],
            vec![0.04, 0.01, 0.03, 0.05],
            0.02,
            2.0,
        );
    }

    #[pg_test]
    fn test_pgquant_mv_optimize_constrained() {
        let returns = vec![0.10, 0.12];
        let cov = vec![0.04, 0.01, 0.01, 0.05];
        let rf = 0.02;
        let lambda = 2.0;

        let w = pgquant_mv_optimize_constrained(returns, cov, rf, lambda).unwrap();

        assert!((w[0] - 0.4285714).abs() < 1e-4);
        assert!((w[1] - 0.5714285).abs() < 1e-4);
    }

    #[pg_test]
    fn test_constrained_scaled_objective() {
        let weights = pgquant_mv_optimize_constrained(
            vec![5e-13, 3e-13],
            vec![4e-13, 1e-13, 1e-13, 9e-13],
            0.0,
            2.0,
        )
        .unwrap();

        assert_eq!(weights.len(), 2);
        assert!((weights[0] - 9.0 / 11.0).abs() < 1e-6);
        assert!((weights[1] - 2.0 / 11.0).abs() < 1e-6);
    }

    #[pg_test]
    fn test_constrained_scaled_minimum_variance() {
        let weights = pgquant_mv_optimize_constrained(
            vec![0.0, 0.0],
            vec![4e-13, 1e-13, 1e-13, 9e-13],
            0.0,
            2.0,
        )
        .unwrap();

        assert_eq!(weights.len(), 2);
        assert!((weights[0] - 8.0 / 11.0).abs() < 1e-6);
        assert!((weights[1] - 3.0 / 11.0).abs() < 1e-6);
    }

    #[pg_test]
    #[should_panic(expected = "Risk aversion must be finite and > 0.")]
    fn test_constrained_nan_risk_aversion() {
        let _ = pgquant_mv_optimize_constrained(
            vec![0.05, 0.03],
            vec![0.04, 0.01, 0.01, 0.09],
            0.0,
            f64::NAN,
        );
    }

    #[pg_test]
    #[should_panic(expected = "Risk aversion must be finite and > 0.")]
    fn test_constrained_infinite_risk_aversion() {
        let _ = pgquant_mv_optimize_constrained(
            vec![0.05, 0.03],
            vec![0.04, 0.01, 0.01, 0.09],
            0.0,
            f64::INFINITY,
        );
    }

    #[pg_test]
    fn test_constrained_equal_returns_tiny_covariance() {
        let weights = pgquant_mv_optimize_constrained(
            vec![0.05, 0.05],
            vec![4e-13, 1e-13, 1e-13, 9e-13],
            0.0,
            2.0,
        )
        .unwrap();

        assert_eq!(weights.len(), 2);
        assert!((weights[0] - 8.0 / 11.0).abs() < 1e-6);
        assert!((weights[1] - 3.0 / 11.0).abs() < 1e-6);
    }

    #[pg_test]
    fn test_constrained_common_return_offset() {
        let h = 2.0_f64.powi(-44);
        let offset = 0.0625;

        let weights = pgquant_mv_optimize_constrained(
            vec![offset + 5.0 * h, offset + 3.0 * h],
            vec![4.0 * h, h, h, 9.0 * h],
            0.0,
            2.0,
        )
        .unwrap();

        assert_eq!(weights.len(), 2);
        assert!((weights[0] - 9.0 / 11.0).abs() < 1e-6);
        assert!((weights[1] - 2.0 / 11.0).abs() < 1e-6);
    }

    #[pg_test]
    #[should_panic(expected = "Objective inputs must be finite.")]
    fn test_constrained_nan_covariance() {
        let _ = pgquant_mv_optimize_constrained(
            vec![0.05, 0.03],
            vec![0.04, f64::NAN, f64::NAN, 0.09],
            0.0,
            2.0,
        );
    }

    #[pg_test]
    #[should_panic(expected = "Objective inputs must be finite.")]
    fn test_constrained_infinite_return() {
        let _ = pgquant_mv_optimize_constrained(
            vec![f64::INFINITY, 0.03],
            vec![0.04, 0.01, 0.01, 0.09],
            0.0,
            2.0,
        );
    }

    #[pg_test]
    #[should_panic(expected = "Objective inputs must be finite.")]
    fn test_constrained_infinite_risk_free_rate() {
        let _ = pgquant_mv_optimize_constrained(
            vec![0.05, 0.03],
            vec![0.04, 0.01, 0.01, 0.09],
            f64::INFINITY,
            2.0,
        );
    }

    #[pg_test]
    #[should_panic(expected = "Objective coefficients must be finite.")]
    fn test_constrained_objective_overflow() {
        let _ = pgquant_mv_optimize_constrained(
            vec![f64::MAX, 0.0],
            vec![0.04, 0.01, 0.01, 0.09],
            -f64::MAX,
            1.0,
        );
    }
}
