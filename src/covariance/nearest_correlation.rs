use nalgebra::{DMatrix, SymmetricEigen};

#[derive(Debug, Clone, PartialEq)]
pub struct NearestCorrelation {
    pub corr_matrix: Vec<f64>,
    pub iterations: i32,
    pub frobenius_distance: f64,
}

fn checked_norm(matrix: &DMatrix<f64>) -> Result<f64, String> {
    if matrix.iter().any(|value| !value.is_finite()) {
        return Err("Correlation arithmetic produced nonfinite values.".into());
    }

    let norm = matrix.norm();

    if norm.is_finite() && norm > 0.0 {
        return Ok(norm);
    }

    let stable = matrix.iter().fold(0.0_f64, |acc, &value| acc.hypot(value));

    if !stable.is_finite() {
        return Err("Correlation norm is outside the representable range.".into());
    }

    Ok(stable)
}

fn project_psd(matrix: &DMatrix<f64>) -> Result<DMatrix<f64>, String> {
    let n = matrix.nrows();

    if matrix.iter().any(|v| !v.is_finite()) {
        return Err("Correlation projection contains nonfinite values.".into());
    }

    let eigen = SymmetricEigen::try_new(matrix.clone(), f64::EPSILON, n.saturating_mul(100))
        .ok_or_else(|| "Correlation eigendecomposition failed to converge.".to_string())?;

    if eigen.eigenvalues.iter().any(|v| !v.is_finite()) {
        return Err("Correlation eigendecomposition produced nonfinite values.".into());
    }

    let positive: Vec<usize> = (0..n).filter(|&i| eigen.eigenvalues[i] > 0.0).collect();

    if positive.is_empty() {
        return Ok(DMatrix::zeros(n, n));
    }

    let b = DMatrix::from_fn(n, positive.len(), |i, k| {
        let j = positive[k];
        eigen.eigenvectors[(i, j)] * eigen.eigenvalues[j].sqrt()
    });

    let psd = &b * b.transpose();

    Ok((&psd + psd.transpose()) * 0.5)
}

fn finalize_correlation(matrix: &DMatrix<f64>) -> Result<DMatrix<f64>, String> {
    let psd = project_psd(matrix)?;
    let n = matrix.nrows();

    let scales: Vec<f64> = (0..n).map(|i| psd[(i, i)].sqrt()).collect();

    if scales.iter().any(|&s| !s.is_finite() || s <= 0.0) {
        return Err("Correlation normalization failed.".into());
    }

    let mut result = DMatrix::from_fn(n, n, |i, j| psd[(i, j)] / scales[i] / scales[j]);

    result = (&result + result.transpose()) * 0.5;

    for i in 0..n {
        result[(i, i)] = 1.0;
    }

    Ok(result)
}

/// Repairs a row-major matrix using Higham's alternating projections.
pub fn compute_nearest_correlation(
    input_matrix: &[f64],
    tolerance: f64,
    max_iterations: i32,
) -> Result<NearestCorrelation, String> {
    if input_matrix.is_empty() {
        return Err("Correlation matrix cannot be empty.".into());
    }

    let n = (input_matrix.len() as f64).sqrt() as usize;

    if n.checked_mul(n) != Some(input_matrix.len()) {
        return Err("Correlation matrix length must be a perfect square.".into());
    }

    if input_matrix.iter().any(|v| !v.is_finite()) {
        return Err("Correlation matrix must contain only finite values.".into());
    }

    if !tolerance.is_finite() || tolerance <= 0.0 || tolerance >= 1.0 {
        return Err("Tolerance must be finite and strictly between zero and one.".into());
    }

    if max_iterations <= 0 {
        return Err("Maximum iterations must be positive.".into());
    }

    let input = DMatrix::from_row_slice(n, n, input_matrix);

    let mut symmetric = input.clone();

    for i in 0..n {
        for j in (i + 1)..n {
            let a = input[(i, j)];
            let b = input[(j, i)];

            if (a - b).abs() > 1e-8 {
                return Err("Correlation matrix must be symmetric.".into());
            }

            let average = if a == b { a } else { a + (b - a) * 0.5 };

            symmetric[(i, j)] = average;
            symmetric[(j, i)] = average;
        }
    }

    if input == symmetric
        && (0..n).all(|i| input[(i, i)] == 1.0)
        && super::diagnostics::compute_covariance_diagnostics(input_matrix)
            .is_ok_and(|diagnostics| diagnostics.status.is_psd())
    {
        return Ok(NearestCorrelation {
            corr_matrix: input_matrix.to_vec(),
            iterations: 0,
            frobenius_distance: 0.0,
        });
    }

    for i in 0..n {
        symmetric[(i, i)] = 1.0;
    }

    let mut x = symmetric.clone();
    let mut y = symmetric;
    let mut correction = DMatrix::zeros(n, n);

    for iteration in 1..=max_iterations {
        #[cfg(not(test))]
        pgrx::check_for_interrupts!();

        let x_old = x.clone();
        let y_old = y.clone();

        let r = &y - &correction;

        x = project_psd(&r)?;
        correction = &x - &r;

        y = x.clone();

        for i in 0..n {
            y[(i, i)] = 1.0;
        }

        let x_norm = checked_norm(&x)?.max(f64::MIN_POSITIVE);
        let y_norm = checked_norm(&y)?;

        let dx = checked_norm(&(&x - &x_old))? / x_norm;
        let dy = checked_norm(&(&y - &y_old))? / y_norm;
        let dxy = checked_norm(&(&y - &x))? / y_norm;

        if !dx.is_finite() || !dy.is_finite() || !dxy.is_finite() {
            return Err("Correlation convergence residual is nonfinite.".into());
        }

        let residual = dx.max(dy).max(dxy);

        if residual <= tolerance {
            let result = finalize_correlation(&y)?;

            let distance = (&result - &input)
                .iter()
                .fold(0.0_f64, |norm, &value| norm.hypot(value));

            if !distance.is_finite() {
                return Err(
                    "Correlation repair distance is outside the representable range.".into(),
                );
            }

            let mut corr_matrix = Vec::with_capacity(input_matrix.len());

            for i in 0..n {
                for j in 0..n {
                    corr_matrix.push(result[(i, j)]);
                }
            }

            let diagnostics = super::diagnostics::compute_covariance_diagnostics(&corr_matrix)?;

            if !diagnostics.status.is_psd() {
                return Err("Repaired correlation matrix failed PSD verification.".into());
            }

            return Ok(NearestCorrelation {
                corr_matrix,
                iterations: iteration,
                frobenius_distance: distance,
            });
        }
    }

    Err("Nearest correlation repair failed to converge.".into())
}

#[cfg(test)]
mod unit_tests {
    use super::*;

    #[test]
    fn rejects_material_asymmetry() {
        let error = compute_nearest_correlation(&[1.0, 0.2, 0.8, 1.0], 1e-12, 4000)
            .expect_err("Material asymmetry must be rejected");

        assert_eq!(error, "Correlation matrix must be symmetric.");
    }

    #[test]
    fn preserves_valid_correlation_matrix() {
        let input = [1.0, 0.3, -0.2, 0.3, 1.0, 0.4, -0.2, 0.4, 1.0];

        let result = compute_nearest_correlation(&input, 1e-12, 4000).unwrap();

        assert_eq!(result.corr_matrix, input.to_vec());
        assert_eq!(result.iterations, 0);
        assert_eq!(result.frobenius_distance, 0.0);
    }

    #[test]
    fn representable_distance_at_extreme_scale() {
        let result = compute_nearest_correlation(&[1e200], 1e-12, 4000).unwrap();

        assert_eq!(result.corr_matrix, vec![1.0]);
        assert!(result.frobenius_distance.is_finite());

        assert!((result.frobenius_distance / 1e200 - 1.0).abs() <= 1e-15);
    }

    #[test]
    fn rejects_invalid_tolerances() {
        for tolerance in [
            1.0,
            2.0,
            1e100,
            0.0,
            -1.0,
            f64::NAN,
            f64::INFINITY,
            f64::NEG_INFINITY,
        ] {
            assert!(
                compute_nearest_correlation(&[1.0, 1.2, 1.2, 1.0], tolerance, 4000,).is_err(),
                "Invalid tolerance accepted: {tolerance}"
            );
        }
    }

    #[test]
    fn repairs_negative_correlation() {
        let result = compute_nearest_correlation(&[1.0, -1.2, -1.2, 1.0], 1e-12, 4000).unwrap();

        let expected = [1.0, -1.0, -1.0, 1.0];

        for (actual, target) in result.corr_matrix.iter().zip(expected) {
            assert!((actual - target).abs() <= 1e-12);
        }

        assert!((result.frobenius_distance - 0.08_f64.sqrt()).abs() <= 1e-12);
    }

    #[test]
    fn repairs_indefinite_three_asset_matrix() {
        let input = [1.0, 0.9, 0.9, 0.9, 1.0, -0.9, 0.9, -0.9, 1.0];

        let expected = [1.0, 0.5, 0.5, 0.5, 1.0, -0.5, 0.5, -0.5, 1.0];

        let result = compute_nearest_correlation(&input, 1e-12, 4000).unwrap();

        for (actual, target) in result.corr_matrix.iter().zip(expected) {
            assert!((actual - target).abs() <= 1e-10);
        }

        assert!((result.frobenius_distance - 0.96_f64.sqrt()).abs() <= 1e-10);

        let diagnostics =
            super::super::diagnostics::compute_covariance_diagnostics(&result.corr_matrix).unwrap();

        assert!(diagnostics.status.is_psd());
        assert_eq!(diagnostics.numerical_rank, 2);
    }

    #[test]
    fn preserves_valid_singular_matrix() {
        let input = [1.0, 1.0, 1.0, 1.0];

        let result = compute_nearest_correlation(&input, 1e-12, 4000).unwrap();

        assert_eq!(result.corr_matrix, input.to_vec());
        assert_eq!(result.iterations, 0);
        assert_eq!(result.frobenius_distance, 0.0);
    }

    #[test]
    fn accepts_small_symmetry_roundoff() {
        let result =
            compute_nearest_correlation(&[1.0, 0.3, 0.300000005, 1.0], 1e-12, 4000).unwrap();

        assert_eq!(result.corr_matrix[1], result.corr_matrix[2]);

        assert!((result.corr_matrix[1] - 0.3000000025).abs() <= 1e-12);

        assert!((result.frobenius_distance - 5e-9 / 2.0_f64.sqrt()).abs() <= 1e-12);
    }

    #[test]
    fn repairs_nonunit_diagonal() {
        let result = compute_nearest_correlation(&[2.0, 0.3, 0.3, 3.0], 1e-12, 4000).unwrap();

        assert_eq!(result.corr_matrix[0], 1.0);
        assert_eq!(result.corr_matrix[3], 1.0);
        assert!((result.corr_matrix[1] - 0.3).abs() <= 1e-12);
        assert!((result.corr_matrix[2] - 0.3).abs() <= 1e-12);

        assert!((result.frobenius_distance - 5.0_f64.sqrt()).abs() <= 1e-12);
    }

    #[test]
    fn reports_iteration_limit() {
        let error = compute_nearest_correlation(&[1.0, 1.2, 1.2, 1.0], 1e-12, 1).unwrap_err();

        assert_eq!(error, "Nearest correlation repair failed to converge.");
    }

    #[test]
    fn rejects_invalid_matrix_inputs() {
        for input in [
            vec![],
            vec![1.0, 2.0, 3.0],
            vec![f64::NAN],
            vec![f64::INFINITY],
            vec![f64::NEG_INFINITY],
        ] {
            assert!(compute_nearest_correlation(&input, 1e-12, 4000).is_err());
        }

        for limit in [0, -1] {
            assert!(compute_nearest_correlation(&[1.0], 1e-12, limit).is_err());
        }
    }

    #[test]
    fn rejects_unrepresentable_distance() {
        let result = compute_nearest_correlation(&[f64::MAX, 0.0, 0.0, f64::MAX], 1e-12, 4000);

        assert!(result.is_err());
    }

    #[test]
    fn extreme_offdiagonal_does_not_report_false_convergence() {
        for magnitude in [1e200, f64::MAX] {
            let result = compute_nearest_correlation(&[1.0, magnitude, magnitude, 1.0], 1e-12, 8);

            assert!(
                result.is_err(),
                "Unexpected convergence for magnitude {magnitude}"
            );
        }
    }

    #[test]
    fn repairs_nonuniform_matrix_with_known_optimum() {
        let input = [1.0, 1.2, -0.48, 1.2, 1.0, 1.6, -0.48, 1.6, 1.0];

        let expected = [1.0, 0.6, 0.0, 0.6, 1.0, 0.8, 0.0, 0.8, 1.0];

        let result = compute_nearest_correlation(&input, 1e-12, 4000).unwrap();

        for (actual, target) in result.corr_matrix.iter().zip(expected) {
            assert!((actual - target).abs() <= 1e-10);
        }

        assert!((result.frobenius_distance - 2.4608_f64.sqrt()).abs() <= 1e-10);

        let diagnostics =
            super::super::diagnostics::compute_covariance_diagnostics(&result.corr_matrix).unwrap();

        assert!(diagnostics.status.is_psd());
        assert_eq!(diagnostics.numerical_rank, 2);
    }

    #[test]
    fn repairs_two_asset_matrix() {
        let result = compute_nearest_correlation(&[1.0, 1.2, 1.2, 1.0], 1e-12, 4000)
            .expect("Expected a repaired correlation matrix");

        assert_eq!(result.corr_matrix.len(), 4);

        for value in &result.corr_matrix {
            assert!((value - 1.0).abs() <= 1e-12);
        }

        assert!((result.frobenius_distance - 0.08_f64.sqrt()).abs() <= 1e-12);

        assert!(result.iterations > 0);
        assert!(result.iterations <= 4000);
    }
}
