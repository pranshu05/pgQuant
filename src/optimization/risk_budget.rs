use nalgebra::DMatrix;

fn normalize_positive(mut values: Vec<f64>) -> Result<Vec<f64>, String> {
    if values.iter().any(|v| !v.is_finite() || *v <= 0.0) {
        return Err("Risk budget weights exceed supported numerical range.".into());
    }

    let scale = values.iter().copied().fold(0.0_f64, f64::max);

    for value in &mut values {
        *value /= scale;
    }

    let total: f64 = values.iter().sum();

    for value in &mut values {
        *value /= total;
    }

    if values.iter().any(|v| !v.is_finite() || *v <= 0.0) {
        return Err("Risk budget weights exceed supported numerical range.".into());
    }

    Ok(values)
}

fn matvec(matrix: &DMatrix<f64>, x: &[f64]) -> Vec<f64> {
    (0..x.len())
        .map(|i| (0..x.len()).map(|j| matrix[(i, j)] * x[j]).sum())
        .collect()
}

fn residual(x: &[f64], y: &[f64], budgets: &[f64]) -> (f64, f64) {
    let contributions: Vec<_> = x.iter().zip(y).map(|(a, b)| a * b).collect();

    let total: f64 = contributions.iter().sum();

    if !total.is_finite() || total <= 0.0 || contributions.iter().any(|v| !v.is_finite()) {
        return (total, f64::INFINITY);
    }

    let error = contributions
        .iter()
        .zip(budgets)
        .map(|(v, b)| (v / total - b).abs() / b)
        .fold(0.0_f64, f64::max);

    (total, error)
}

const CERTIFICATION_TOLERANCE: f64 = 1e-8;

fn compensated_dot(row: &[f64], weights: &[f64]) -> Option<f64> {
    let mut sum = 0.0_f64;
    let mut correction = 0.0_f64;

    for (&a, &b) in row.iter().zip(weights) {
        let product = a * b;

        if !product.is_finite() || (a != 0.0 && b != 0.0 && product.abs() < f64::MIN_POSITIVE) {
            return None;
        }

        let product_error = a.mul_add(b, -product);
        let next = sum + product;

        if !next.is_finite() {
            return None;
        }

        let addition_error = if sum.abs() >= product.abs() {
            (sum - next) + product
        } else {
            (product - next) + sum
        };

        correction += addition_error + product_error;

        if !correction.is_finite() {
            return None;
        }

        sum = next;
    }

    let result = sum + correction;

    result.is_finite().then_some(result)
}

fn certify_candidate(
    covariance: &[f64],
    budgets: &[f64],
    x: &[f64],
    scales: &[f64],
) -> Result<Vec<f64>, String> {
    let weights = normalize_positive(
        x.iter()
            .zip(scales)
            .map(|(&value, &scale)| value / scale)
            .collect(),
    )?;

    let failure = || String::from("Risk budget weights failed original covariance certification.");

    let n = weights.len();
    let weight_sum: f64 = weights.iter().sum();

    if !weight_sum.is_finite() || (weight_sum - 1.0).abs() > 1e-12 {
        return Err(failure());
    }

    let mut contributions = Vec::with_capacity(n);

    for i in 0..n {
        #[cfg(not(test))]
        pgrx::check_for_interrupts!();

        let row = &covariance[i * n..(i + 1) * n];

        let marginal = compensated_dot(row, &weights).ok_or_else(failure)?;

        let contribution = weights[i] * marginal;

        if !contribution.is_finite() || contribution < f64::MIN_POSITIVE {
            return Err(failure());
        }

        contributions.push(contribution);
    }

    let scale = contributions.iter().copied().fold(0.0_f64, f64::max);

    for contribution in &mut contributions {
        *contribution /= scale;
    }

    let total: f64 = contributions.iter().sum();

    if !total.is_finite() || total <= 0.0 {
        return Err(failure());
    }

    for (&contribution, &budget) in contributions.iter().zip(budgets) {
        let actual = contribution / total;
        let error = (actual - budget).abs() / budget;

        if !error.is_finite() || error > CERTIFICATION_TOLERANCE {
            return Err(failure());
        }
    }

    Ok(weights)
}

pub fn compute_risk_budget(cov_matrix: &[f64], risk_budgets: &[f64]) -> Result<Vec<f64>, String> {
    let n = risk_budgets.len();

    if n == 0 || n.checked_mul(n) != Some(cov_matrix.len()) {
        return Err("Covariance dimensions must match risk budgets.".into());
    }

    if risk_budgets.iter().any(|b| !b.is_finite() || *b <= 0.0) {
        return Err("Risk budgets must be finite and strictly positive.".into());
    }

    let budget_sum: f64 = risk_budgets.iter().sum();

    if (budget_sum - 1.0).abs() > 1e-12 {
        return Err("Risk budgets must sum to one.".into());
    }

    if cov_matrix.iter().any(|v| !v.is_finite()) {
        return Err("Covariance matrix must contain only finite values.".into());
    }

    let budgets: Vec<_> = risk_budgets.iter().map(|b| b / budget_sum).collect();

    let mut scales = Vec::with_capacity(n);

    for i in 0..n {
        let variance = cov_matrix[i * n + i];

        if variance <= 0.0 {
            return Err("Covariance matrix diagonal must be positive.".into());
        }

        scales.push(variance.sqrt());
    }

    let mut corr = DMatrix::identity(n, n);

    for i in 0..n {
        for j in (i + 1)..n {
            let small = scales[i].min(scales[j]);
            let large = scales[i].max(scales[j]);

            let a = cov_matrix[i * n + j] / small / large;
            let b = cov_matrix[j * n + i] / small / large;

            if !a.is_finite()
                || !b.is_finite()
                || (cov_matrix[i * n + j] != 0.0 && a == 0.0)
                || (cov_matrix[j * n + i] != 0.0 && b == 0.0)
            {
                return Err("Covariance normalization failed.".into());
            }

            if (a - b).abs() > 1e-8 {
                return Err("Covariance matrix must be symmetric.".into());
            }

            let value = 0.5 * a + 0.5 * b;
            corr[(i, j)] = value;
            corr[(j, i)] = value;
        }
    }

    if corr.clone().cholesky().is_none() {
        return Err("Covariance matrix must be positive definite.".into());
    }

    let mut x: Vec<_> = budgets.iter().map(|b| b.sqrt()).collect();

    for _ in 0..32 {
        #[cfg(not(test))]
        pgrx::check_for_interrupts!();

        let mut y = matvec(&corr, &x);

        for i in 0..n {
            let beta = y[i] - x[i];
            let root = beta.hypot(2.0 * budgets[i].sqrt());

            let new = if beta >= 0.0 {
                2.0 * budgets[i] / (root + beta)
            } else {
                0.5 * root - 0.5 * beta
            };

            if !new.is_finite() || new <= 0.0 {
                return Err("Risk budget coordinate update failed.".into());
            }

            let delta = new - x[i];
            x[i] = new;

            for j in 0..n {
                y[j] += corr[(j, i)] * delta;
            }
        }

        let (total, error) = residual(&x, &matvec(&corr, &x), &budgets);

        if error <= 1e-9 {
            return certify_candidate(cov_matrix, &budgets, &x, &scales);
        }

        if !total.is_finite() || total <= 0.0 {
            return Err("Risk budget normalization failed.".into());
        }

        let factor = 1.0 / total.sqrt();

        for value in &mut x {
            *value *= factor;
        }
    }

    for iteration in 0..=80 {
        #[cfg(not(test))]
        pgrx::check_for_interrupts!();

        let y = matvec(&corr, &x);
        let (total, error) = residual(&x, &y, &budgets);

        if total.is_finite() && total > 0.0 && error <= 1e-9 {
            return certify_candidate(cov_matrix, &budgets, &x, &scales);
        }

        if iteration == 80 || !total.is_finite() || total <= 0.0 {
            break;
        }

        let contributions: Vec<f64> = x.iter().zip(&y).map(|(&a, &b)| a * b).collect();

        let preconditioner: Vec<f64> = (0..n).map(|i| (x[i] * x[i] + budgets[i]).sqrt()).collect();

        if preconditioner.iter().any(|&v| !v.is_finite() || v <= 0.0) {
            break;
        }

        let hessian = DMatrix::from_fn(n, n, |i, j| {
            if i == j {
                1.0
            } else {
                (x[i] / preconditioner[i]) * corr[(i, j)] * (x[j] / preconditioner[j])
            }
        });

        let rhs = nalgebra::DVector::from_iterator(
            n,
            (0..n).map(|i| (budgets[i] - contributions[i]) / preconditioner[i]),
        );

        if rhs.iter().any(|v| !v.is_finite()) {
            break;
        }

        let Some(factor) = hessian.cholesky() else {
            break;
        };

        let solution = factor.solve(&rhs);

        let relative: Vec<f64> = (0..n).map(|i| solution[i] / preconditioner[i]).collect();

        if relative.iter().any(|v| !v.is_finite()) {
            break;
        }

        let direction: Vec<f64> = (0..n).map(|i| x[i] * relative[i]).collect();

        let slope: f64 = (0..n)
            .map(|i| (contributions[i] - budgets[i]) * relative[i])
            .sum();

        let rd = matvec(&corr, &direction);

        let curvature: f64 = direction.iter().zip(&rd).map(|(&a, &b)| a * b).sum();

        if !slope.is_finite() || slope >= 0.0 || !curvature.is_finite() || curvature < 0.0 {
            break;
        }

        let mut step = 1.0_f64;

        for &value in &relative {
            if value < 0.0 {
                step = step.min(-0.99 / value);
            }
        }

        let mut accepted = false;

        for _ in 0..64 {
            let candidate: Vec<f64> = (0..n).map(|i| x[i] * (1.0 + step * relative[i])).collect();

            if candidate.iter().all(|&v| v.is_finite() && v > 0.0) {
                let barrier: f64 = (0..n)
                    .map(|i| {
                        let t = step * relative[i];
                        budgets[i] * (t - t.ln_1p())
                    })
                    .sum();

                let change = step * slope + 0.5 * step * step * curvature + barrier;

                if change.is_finite() && change <= 1e-4 * step * slope {
                    x = candidate;
                    accepted = true;
                    break;
                }
            }

            step *= 0.5;
        }

        if !accepted {
            break;
        }
    }

    certify_candidate(cov_matrix, &budgets, &x, &scales)
        .map_err(|_| "Risk budgeting failed to converge within the numerical tolerance.".into())
}

#[cfg(test)]
mod unit_tests {

    #[test]
    fn rejects_invalid_dimensions() {
        assert!(compute_risk_budget(&[], &[]).is_err());
        assert!(compute_risk_budget(&[1.0], &[0.5, 0.5]).is_err());
        assert!(compute_risk_budget(&[1.0, 0.0, 1.0], &[1.0]).is_err());
    }

    #[test]
    fn rejects_invalid_risk_budgets() {
        let cov = [1.0, 0.0, 0.0, 1.0];

        for budgets in [
            [0.0, 1.0],
            [-0.1, 1.1],
            [0.4, 0.4],
            [0.6, 0.6],
            [f64::NAN, 0.5],
            [f64::INFINITY, 0.5],
            [f64::NEG_INFINITY, 0.5],
        ] {
            assert!(
                compute_risk_budget(&cov, &budgets).is_err(),
                "Accepted invalid budgets: {budgets:?}"
            );
        }
    }

    #[test]
    fn rejects_nonfinite_covariance() {
        for value in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            let cov = [1.0, value, value, 1.0];

            assert!(compute_risk_budget(&cov, &[0.5, 0.5]).is_err());
        }
    }

    #[test]
    fn rejects_nonpositive_covariance_diagonal() {
        for value in [0.0, -1.0] {
            let cov = [value, 0.0, 0.0, 1.0];

            assert!(compute_risk_budget(&cov, &[0.5, 0.5]).is_err());
        }
    }

    #[test]
    fn rejects_singular_and_indefinite_covariance() {
        for rho in [-2.0, -1.0, 1.0, 2.0] {
            let cov = [1.0, rho, rho, 1.0];

            let error = compute_risk_budget(&cov, &[0.5, 0.5]).unwrap_err();

            assert!(error.contains("positive definite"));
        }
    }

    #[test]
    fn rejects_excessive_asymmetry() {
        let cov = [1.0, 0.25, 0.35, 1.0];

        let error = compute_risk_budget(&cov, &[0.5, 0.5]).unwrap_err();

        assert!(error.contains("symmetric"));
    }

    #[test]
    fn accepts_certifiable_symmetry_roundoff() {
        let cov = [1.0, 0.25, 0.25 + 1e-10, 1.0];

        let weights = compute_risk_budget(&cov, &[0.5, 0.5]).unwrap();

        assert!((weights[0] - 0.5).abs() < 1e-8);
        assert!((weights[1] - 0.5).abs() < 1e-8);
    }

    #[test]
    fn single_asset_receives_full_weight() {
        for variance in [1e-300, 1.0, 1e300] {
            let weights = compute_risk_budget(&[variance], &[1.0]).unwrap();

            assert_eq!(weights, vec![1.0]);
        }
    }

    #[test]
    fn common_covariance_scale_invariance() {
        let budgets = [0.9, 0.1];

        for scale in [1e-300, 1e-100, 1.0, 1e100, 1e300] {
            let cov = [4.0 * scale, 0.0, 0.0, scale];

            let weights = compute_risk_budget(&cov, &budgets).unwrap();

            assert!((weights[0] - 0.6).abs() < 1e-8);
            assert!((weights[1] - 0.4).abs() < 1e-8);
        }
    }

    #[test]
    fn mixed_covariance_scales() {
        for exponent in [50, 100, 200, 300] {
            let small = 10.0_f64.powi(-exponent);
            let large = 10.0_f64.powi(exponent);

            let cov = [small, 0.0, 0.0, large];

            let weights = compute_risk_budget(&cov, &[0.5, 0.5]).unwrap();

            let expected = 1.0 / (1.0 + small);

            assert!((weights[0] - expected).abs() < 1e-12);
            assert!((weights[1] / small - expected).abs() < 1e-8);
        }
    }

    #[test]
    fn preserves_asset_permutation() {
        let cov = [4.0, 1.0, 1.0, 1.0];
        let budgets = [21.0 / 26.0, 5.0 / 26.0];

        let original = compute_risk_budget(&cov, &budgets).unwrap();

        let permuted =
            compute_risk_budget(&[1.0, 1.0, 1.0, 4.0], &[budgets[1], budgets[0]]).unwrap();

        assert!((original[0] - permuted[1]).abs() < 1e-8);
        assert!((original[1] - permuted[0]).abs() < 1e-8);
    }

    #[test]
    fn compensated_dot_preserves_cancellation_terms() {
        let result = compensated_dot(&[1e16, 1.0, -1e16], &[1.0, 1.0, 1.0]).unwrap();

        assert_eq!(result, 1.0);
    }

    #[test]
    fn compensated_dot_recovers_product_roundoff() {
        let eps = f64::EPSILON;

        let result = compensated_dot(&[1.0 + eps, -1.0], &[1.0 - eps, 1.0]).unwrap();

        assert_eq!(result, -eps * eps);
    }

    #[test]
    fn rejects_uncertified_original_covariance_weights() {
        let covariance = [1.0, -0.9999, -0.999899995, 1.0];

        let budgets = [0.5, 0.5];

        let result = compute_risk_budget(&covariance, &budgets);

        assert!(
            result.is_err(),
            "Returned weights without original covariance certification: {:?}",
            result
        );
    }

    use super::*;

    #[test]
    fn unequal_budgets_on_correlated_covariance() {
        let covariance = [4.0, 1.0, 1.0, 1.0];
        let budgets = [21.0 / 26.0, 5.0 / 26.0];

        let weights = compute_risk_budget(&covariance, &budgets).unwrap();

        assert_eq!(weights.len(), 2);
        assert!((weights[0] - 0.6).abs() < 1e-8);
        assert!((weights[1] - 0.4).abs() < 1e-8);
    }

    #[test]
    fn multiple_nearly_offsetting_asset_pairs() {
        let covariance = [
            1601.6, -1600.0, 0.0, 0.0, -1600.0, 1603.2, 0.0, 0.0, 0.0, 0.0, 1604.8, -1600.0, 0.0,
            0.0, -1600.0, 1606.4,
        ];

        let budgets = [0.1, 0.2, 0.3, 0.4];

        let weights = compute_risk_budget(&covariance, &budgets).unwrap();

        assert_eq!(weights.len(), 4);

        for weight in weights {
            assert!((weight - 0.25).abs() < 1e-8);
        }
    }

    #[test]
    fn unequal_budgets_on_diagonal_covariance() {
        let covariance = [4.0, 0.0, 0.0, 1.0];
        let budgets = [0.9, 0.1];

        let weights = compute_risk_budget(&covariance, &budgets).unwrap();

        assert_eq!(weights.len(), 2);
        assert!((weights[0] - 0.6).abs() < 1e-10);
        assert!((weights[1] - 0.4).abs() < 1e-10);
    }
}
