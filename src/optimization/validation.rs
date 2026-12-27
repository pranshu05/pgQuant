/// Relative tolerance for covariance symmetry, measured against
/// the product of the corresponding asset volatilities.
const SYMMETRY_TOLERANCE: f64 = 1e-8;

/// Checks symmetry of a flattened row-major square matrix.
///
/// Callers must validate matrix dimensions and finite values first.
pub(super) fn is_symmetric(matrix: &[f64], n: usize) -> bool {
    for i in 0..n {
        for j in (i + 1)..n {
            let gap = (matrix[i * n + j] - matrix[j * n + i]).abs();

            let scale = matrix[i * n + i].abs().sqrt() * matrix[j * n + j].abs().sqrt();

            if gap > SYMMETRY_TOLERANCE * scale {
                return false;
            }
        }
    }

    true
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_symmetric_matrix() {
        assert!(is_symmetric(&[0.04, 0.01, 0.01, 0.05], 2));
    }

    #[test]
    fn test_asymmetric_matrix() {
        assert!(!is_symmetric(&[0.04, 0.01, 0.03, 0.05], 2));
    }

    #[test]
    fn test_symmetry_tolerance_is_relative() {
        for scale in [1e-12, 1.0, 1e12] {
            let small_gap = [0.04, 1e-17, -1e-17, 0.09].map(|v| v * scale);

            let large_gap = [0.04, 1e-6, -1e-6, 0.09].map(|v| v * scale);

            assert!(is_symmetric(&small_gap, 2));
            assert!(!is_symmetric(&large_gap, 2));
        }
    }

    #[test]
    fn test_single_element_matrix() {
        assert!(is_symmetric(&[0.04], 1));
    }

    #[test]
    fn test_zero_matrix() {
        assert!(is_symmetric(&[0.0; 4], 2));
    }

    #[test]
    fn test_empty_matrix() {
        assert!(is_symmetric(&[], 0));
    }
}
