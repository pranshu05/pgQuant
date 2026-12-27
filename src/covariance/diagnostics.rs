use nalgebra::{DMatrix, SymmetricEigen};

const TOLERANCE_FACTOR: f64 = 8.0;
const SYMMETRY_TOLERANCE: f64 = 1e-8;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CovarianceStatus {
    PositiveDefinite,
    NumericallySingular,
    NonPsd,
}

impl CovarianceStatus {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::PositiveDefinite => "positive_definite",
            Self::NumericallySingular => "numerically_singular",
            Self::NonPsd => "non_psd",
        }
    }

    pub fn is_psd(self) -> bool {
        self != Self::NonPsd
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CovarianceDiagnostics {
    pub dimension: i32,
    pub status: CovarianceStatus,
    pub numerical_rank: i32,
    pub min_eigenvalue: f64,
    pub max_eigenvalue: f64,
    pub condition_number: Option<f64>,
    pub relative_tolerance: f64,
}

fn restore_eigenvalue(value: f64, scale: f64) -> Result<f64, String> {
    let restored = value * scale;

    if !restored.is_finite() || (value != 0.0 && restored == 0.0) {
        return Err("Covariance eigenvalue is outside the representable range.".into());
    }

    Ok(restored)
}

/// Computes spectral diagnostics for a flattened row-major covariance matrix.
pub fn compute_covariance_diagnostics(cov_matrix: &[f64]) -> Result<CovarianceDiagnostics, String> {
    if cov_matrix.is_empty() {
        return Err("Covariance matrix cannot be empty.".into());
    }

    let n = (cov_matrix.len() as f64).sqrt() as usize;

    if n.checked_mul(n) != Some(cov_matrix.len()) {
        return Err("Covariance matrix length must be a perfect square.".into());
    }

    let dimension = i32::try_from(n).map_err(|_| "Covariance matrix dimension is too large.")?;

    if cov_matrix.iter().any(|value| !value.is_finite()) {
        return Err("Covariance matrix must contain only finite values.".into());
    }

    let relative_tolerance = TOLERANCE_FACTOR * n as f64 * f64::EPSILON;

    let scale = cov_matrix
        .iter()
        .map(|value| value.abs())
        .fold(0.0_f64, f64::max);

    if scale == 0.0 {
        return Ok(CovarianceDiagnostics {
            dimension,
            status: CovarianceStatus::NumericallySingular,
            numerical_rank: 0,
            min_eigenvalue: 0.0,
            max_eigenvalue: 0.0,
            condition_number: None,
            relative_tolerance,
        });
    }

    for i in 0..n {
        for j in (i + 1)..n {
            let a = cov_matrix[i * n + j];
            let b = cov_matrix[j * n + i];

            if a == b {
                continue;
            }

            let gap = (a - b).abs();
            let diagonal_scale =
                cov_matrix[i * n + i].abs().sqrt() * cov_matrix[j * n + j].abs().sqrt();

            if gap > SYMMETRY_TOLERANCE * diagonal_scale {
                return Err("Covariance matrix must be symmetric.".into());
            }
        }
    }

    let mut matrix = DMatrix::zeros(n, n);

    for i in 0..n {
        for j in i..n {
            let a = cov_matrix[i * n + j];
            let b = cov_matrix[j * n + i];

            let normalized_a = a / scale;
            let normalized_b = b / scale;

            if (a != 0.0 && normalized_a == 0.0) || (b != 0.0 && normalized_b == 0.0) {
                return Err(
                    "Covariance matrix scale exceeds the supported numerical range.".into(),
                );
            }

            let value = if normalized_a == normalized_b {
                normalized_a
            } else {
                normalized_a + (normalized_b - normalized_a) * 0.5
            };

            matrix[(i, j)] = value;
            matrix[(j, i)] = value;
        }
    }

    let max_iterations = n.saturating_mul(100);

    let decomposition = SymmetricEigen::try_new(matrix, f64::EPSILON, max_iterations)
        .ok_or_else(|| "Covariance eigendecomposition failed to converge.".to_string())?;

    let eigenvalues = decomposition.eigenvalues;

    if eigenvalues.iter().any(|value| !value.is_finite()) {
        return Err("Covariance eigendecomposition produced nonfinite values.".into());
    }

    let min = eigenvalues.iter().copied().fold(f64::INFINITY, f64::min);

    let max = eigenvalues
        .iter()
        .copied()
        .fold(f64::NEG_INFINITY, f64::max);

    let radius = min.abs().max(max.abs());
    let tolerance = relative_tolerance * radius;

    let status = if min < -tolerance {
        CovarianceStatus::NonPsd
    } else if min > tolerance {
        CovarianceStatus::PositiveDefinite
    } else {
        CovarianceStatus::NumericallySingular
    };

    let numerical_rank = eigenvalues
        .iter()
        .filter(|value| value.abs() > tolerance)
        .count() as i32;

    let condition_number = match status {
        CovarianceStatus::PositiveDefinite => Some(max / min),
        _ => None,
    };

    Ok(CovarianceDiagnostics {
        dimension,
        status,
        numerical_rank,
        min_eigenvalue: restore_eigenvalue(min, scale)?,
        max_eigenvalue: restore_eigenvalue(max, scale)?,
        condition_number,
        relative_tolerance,
    })
}

#[cfg(test)]
mod unit_tests {
    use super::*;

    fn diagnose(matrix: &[f64]) -> CovarianceDiagnostics {
        compute_covariance_diagnostics(matrix).unwrap()
    }

    fn assert_close(actual: f64, expected: f64) {
        let error = (actual - expected).abs();

        assert!(
            error <= 1e-12 * expected.abs().max(1.0),
            "actual={actual}, expected={expected}"
        );
    }

    #[test]
    fn identity() {
        let result = diagnose(&[1.0, 0.0, 0.0, 1.0]);

        assert_eq!(result.dimension, 2);
        assert_eq!(result.status, CovarianceStatus::PositiveDefinite);
        assert_eq!(result.numerical_rank, 2);
        assert_eq!(result.condition_number, Some(1.0));
        assert_eq!(result.min_eigenvalue, 1.0);
        assert_eq!(result.max_eigenvalue, 1.0);
    }

    #[test]
    fn perfect_correlation() {
        let result = diagnose(&[1.0, 1.0, 1.0, 1.0]);

        assert_eq!(result.status, CovarianceStatus::NumericallySingular);
        assert_eq!(result.numerical_rank, 1);
        assert_eq!(result.condition_number, None);
        assert!(result.status.is_psd());
        assert_close(result.min_eigenvalue, 0.0);
        assert_close(result.max_eigenvalue, 2.0);
    }

    #[test]
    fn zero_matrix() {
        let result = diagnose(&[0.0; 9]);

        assert_eq!(result.dimension, 3);
        assert_eq!(result.status, CovarianceStatus::NumericallySingular);
        assert_eq!(result.numerical_rank, 0);
        assert_eq!(result.condition_number, None);
        assert_eq!(result.min_eigenvalue, 0.0);
        assert_eq!(result.max_eigenvalue, 0.0);
    }

    #[test]
    fn indefinite_counterexample() {
        let result = diagnose(&[1.0, 0.9, 0.9, 0.9, 1.0, -0.9, 0.9, -0.9, 1.0]);

        assert_eq!(result.status, CovarianceStatus::NonPsd);
        assert_eq!(result.numerical_rank, 3);
        assert!(!result.status.is_psd());
        assert_eq!(result.condition_number, None);
        assert_close(result.min_eigenvalue, -0.8);
        assert_close(result.max_eigenvalue, 1.9);
    }

    #[test]
    fn negative_definite() {
        let result = diagnose(&[-1.0, 0.0, 0.0, -2.0]);

        assert_eq!(result.status, CovarianceStatus::NonPsd);
        assert_eq!(result.numerical_rank, 2);
        assert_close(result.min_eigenvalue, -2.0);
        assert_close(result.max_eigenvalue, -1.0);
    }

    #[test]
    fn condition_number() {
        let result = diagnose(&[1.0, 0.0, 0.0, 1e-6]);

        assert_eq!(result.status, CovarianceStatus::PositiveDefinite);
        assert_close(result.condition_number.unwrap(), 1e6);
    }

    #[test]
    fn numerically_singular_positive_matrix() {
        let result = diagnose(&[1.0, 0.0, 0.0, 1e-20]);

        assert_eq!(result.status, CovarianceStatus::NumericallySingular);
        assert_eq!(result.numerical_rank, 1);
        assert_eq!(result.condition_number, None);
    }

    #[test]
    fn near_singular_cases() {
        for (sign, expected) in [
            (-1.0, CovarianceStatus::PositiveDefinite),
            (1.0, CovarianceStatus::NonPsd),
        ] {
            let correlation = 1.0 + sign * 1e-12;

            let result = diagnose(&[1.0, correlation, correlation, 1.0]);

            assert_eq!(result.status, expected);
        }
    }

    #[test]
    fn uniform_scale_invariance() {
        for scale in [1e-300, 1.0, 1e300] {
            let result = diagnose(&[scale, 0.0, 0.0, 2.0 * scale]);

            assert_eq!(result.status, CovarianceStatus::PositiveDefinite);
            assert_eq!(result.numerical_rank, 2);
            assert_close(result.min_eigenvalue / scale, 1.0);
            assert_close(result.max_eigenvalue / scale, 2.0);
            assert_close(result.condition_number.unwrap(), 2.0);
        }
    }

    #[test]
    fn mixed_scales() {
        let result = diagnose(&[1e30, 0.0, 0.0, 1e-30]);

        assert_eq!(result.status, CovarianceStatus::NumericallySingular);
        assert_eq!(result.numerical_rank, 1);
        assert_close(result.min_eigenvalue / 1e-30, 1.0);
        assert_close(result.max_eigenvalue / 1e30, 1.0);
    }

    #[test]
    fn single_asset() {
        let result = diagnose(&[0.04]);

        assert_eq!(result.dimension, 1);
        assert_eq!(result.numerical_rank, 1);
        assert_eq!(result.status, CovarianceStatus::PositiveDefinite);
        assert_eq!(result.condition_number, Some(1.0));
    }

    #[test]
    fn invalid_inputs() {
        for matrix in [
            vec![],
            vec![1.0, 2.0],
            vec![f64::NAN],
            vec![f64::INFINITY],
            vec![f64::NEG_INFINITY],
            vec![1.0, 0.5, 0.7, 1.0],
        ] {
            assert!(compute_covariance_diagnostics(&matrix).is_err());
        }
    }

    #[test]
    fn symmetry_review_accepts_portfolio_roundoff() {
        for scale in [1e-300, 1.0, 1e300] {
            for gap in [1e-13, 5e-9] {
                let result = diagnose(&[scale, 0.5 * scale, (0.5 + gap) * scale, scale]);

                assert_eq!(result.status, CovarianceStatus::PositiveDefinite);
                assert_eq!(result.numerical_rank, 2);
                assert_close(result.min_eigenvalue / scale, 0.5 - gap * 0.5);
                assert_close(result.max_eigenvalue / scale, 1.5 + gap * 0.5);
            }
        }
    }

    #[test]
    fn symmetry_review_rejects_excessive_asymmetry() {
        for scale in [1e-300, 1.0, 1e300] {
            let matrix = [scale, 0.5 * scale, (0.5 + 2e-8) * scale, scale];

            assert_eq!(
                compute_covariance_diagnostics(&matrix).unwrap_err(),
                "Covariance matrix must be symmetric."
            );
        }
    }

    #[test]
    fn symmetry_review_rejects_zero_variance_asymmetry() {
        let matrix = [0.0, 0.5, 0.5 + f64::EPSILON, 1.0];

        assert_eq!(
            compute_covariance_diagnostics(&matrix).unwrap_err(),
            "Covariance matrix must be symmetric."
        );
    }

    #[test]
    fn symmetry_roundoff() {
        let result = diagnose(&[1.0, 0.5, 0.5 + f64::EPSILON, 1.0]);

        assert_eq!(result.status, CovarianceStatus::PositiveDefinite);
    }

    #[test]
    fn eigenvalue_overflow() {
        assert!(compute_covariance_diagnostics(&[f64::MAX; 4]).is_err());
    }

    #[test]
    fn spectral_tolerance_boundaries() {
        let tau = 16.0 * f64::EPSILON;

        for scale in [2.0_f64.powi(-900), 1.0, 2.0_f64.powi(900)] {
            for (factor, status, rank) in [
                (-2.0, CovarianceStatus::NonPsd, 2),
                (-1.0, CovarianceStatus::NumericallySingular, 1),
                (-0.5, CovarianceStatus::NumericallySingular, 1),
                (0.0, CovarianceStatus::NumericallySingular, 1),
                (0.5, CovarianceStatus::NumericallySingular, 1),
                (1.0, CovarianceStatus::NumericallySingular, 1),
                (2.0, CovarianceStatus::PositiveDefinite, 2),
            ] {
                let result = diagnose(&[scale, 0.0, 0.0, factor * tau * scale]);

                assert_eq!(result.status, status);
                assert_eq!(result.numerical_rank, rank);
                assert_eq!(
                    result.condition_number.is_some(),
                    status == CovarianceStatus::PositiveDefinite
                );
            }
        }
    }

    #[test]
    fn subnormal_and_maximum_finite_scales() {
        let tiny = f64::from_bits(1);

        let result = diagnose(&[tiny, 0.0, 0.0, 2.0 * tiny]);

        assert_eq!(result.status, CovarianceStatus::PositiveDefinite);
        assert_eq!(result.numerical_rank, 2);
        assert_eq!(result.min_eigenvalue, tiny);
        assert_eq!(result.max_eigenvalue, 2.0 * tiny);
        assert_eq!(result.condition_number, Some(2.0));

        let large = diagnose(&[f64::MAX]);

        assert_eq!(large.status, CovarianceStatus::PositiveDefinite);
        assert_eq!(large.min_eigenvalue, f64::MAX);
        assert_eq!(large.max_eigenvalue, f64::MAX);
        assert_eq!(large.condition_number, Some(1.0));

        let negative = diagnose(&[-tiny]);

        assert_eq!(negative.status, CovarianceStatus::NonPsd);
        assert_eq!(negative.min_eigenvalue, -tiny);
    }

    #[test]
    fn extreme_symmetry_and_zero_variance() {
        for matrix in [
            [1e300, 1e300, -1e300, 1e300],
            [1e-300, 1e-300, 2e-300, 1e-300],
        ] {
            assert!(compute_covariance_diagnostics(&matrix).is_err());
        }

        let result = diagnose(&[0.0, 1.0, 1.0, 1.0]);

        assert_eq!(result.status, CovarianceStatus::NonPsd);
        assert_eq!(result.numerical_rank, 2);
        assert_eq!(result.condition_number, None);
    }

    #[test]
    fn normalization_underflow() {
        assert!(compute_covariance_diagnostics(&[1e300, 0.0, 0.0, 1e-300,]).is_err());
    }
}
