use clarabel::algebra::*;
use clarabel::solver::*;

fn solve_with(
    settings: DefaultSettings<f64>,
    c: &[f64],
    n: usize,
) -> Result<Vec<f64>, SolverStatus> {
    let mut p_col = vec![0];
    let mut p_row = Vec::new();
    let mut p_val = Vec::new();

    for j in 0..n {
        for i in 0..=j {
            let v = c[i * n + j];
            if v != 0.0 {
                p_row.push(i);
                p_val.push(v);
            }
        }
        p_col.push(p_val.len());
    }

    let p = CscMatrix::new(n, n, p_col, p_row, p_val);

    let mut a_col = vec![0];
    let mut a_row = Vec::new();
    let mut a_val = Vec::new();

    for j in 0..n {
        a_row.extend([0, j + 1]);
        a_val.extend([1.0, -1.0]);
        a_col.push(a_val.len());
    }

    let a = CscMatrix::new(n + 1, n, a_col, a_row, a_val);

    let mut b = vec![0.0; n + 1];
    b[0] = 1.0;

    let cones = vec![ZeroConeT(1), NonnegativeConeT(n)];

    let mut solver = DefaultSolver::new(&p, &vec![0.0; n], &a, &b, &cones, settings);

    check_interrupt();
    solver.solve();
    check_interrupt();

    let status = solver.solution.status;

    if status == SolverStatus::Solved {
        Ok(solver.solution.x.clone())
    } else {
        Err(status)
    }
}

fn polish_original(c: &[f64], candidate: &[f64]) -> Option<Vec<f64>> {
    use nalgebra::{DMatrix, DVector};
    use std::collections::HashSet;

    let n = candidate.len();

    let mut support: Vec<usize> = (0..n).collect();
    let mut visited = HashSet::new();

    for _ in 0..(4 * n + 8) {
        check_interrupt();
        if support.is_empty() || !visited.insert(support.clone()) {
            return None;
        }

        let k = support.len();

        let matrix = DMatrix::from_fn(k, k, |i, j| c[support[i] * n + support[j]]);

        let factor = matrix.cholesky()?;

        let values = factor.solve(&DVector::from_element(k, 1.0));

        if values.iter().any(|v| !v.is_finite()) {
            return None;
        }

        if let Some((index, _)) = values
            .iter()
            .enumerate()
            .filter(|(_, v)| **v <= 0.0)
            .min_by(|a, b| a.1.total_cmp(b.1))
        {
            support.remove(index);
            continue;
        }

        let total: f64 = values.iter().sum();

        if !total.is_finite() || total <= 0.0 {
            return None;
        }

        let lambda = 1.0 / total;
        let mut result = vec![0.0; n];

        for (i, &asset) in support.iter().enumerate() {
            result[asset] = values[i] / total;
        }

        let mut violating = None;
        let mut largest_violation = 0.0;

        for i in 0..n {
            if support.contains(&i) {
                continue;
            }

            let gradient: f64 = (0..n).map(|j| c[i * n + j] * result[j]).sum();

            let scale = gradient.abs().max(lambda.abs());
            let tolerance = 32.0 * f64::EPSILON * scale;

            let violation = lambda - gradient;

            if violation > tolerance && violation > largest_violation {
                violating = Some(i);
                largest_violation = violation;
            }
        }

        if let Some(asset) = violating {
            support.push(asset);
            support.sort_unstable();
            continue;
        }

        return Some(result);
    }

    None
}

fn normalize(mut y: Vec<f64>) -> Option<Vec<f64>> {
    if y.iter().any(|v| !v.is_finite() || *v < 0.0) {
        return None;
    }

    let total: f64 = y.iter().sum();

    if !total.is_finite() || total <= 0.0 {
        return None;
    }

    for v in &mut y {
        *v /= total;
    }

    Some(y)
}

#[derive(Clone, Copy)]
struct Bound {
    lo: f64,
    hi: f64,
}

fn point(x: f64) -> Bound {
    Bound { lo: x, hi: x }
}

fn badd(a: Bound, b: Bound) -> Bound {
    Bound {
        lo: (a.lo + b.lo).next_down(),
        hi: (a.hi + b.hi).next_up(),
    }
}

fn bmul(a: Bound, b: Bound) -> Bound {
    let p = [a.lo * b.lo, a.lo * b.hi, a.hi * b.lo, a.hi * b.hi];

    Bound {
        lo: p.iter().copied().fold(f64::INFINITY, f64::min).next_down(),
        hi: p
            .iter()
            .copied()
            .fold(f64::NEG_INFINITY, f64::max)
            .next_up(),
    }
}

fn two_sum(a: f64, b: f64) -> (f64, f64) {
    let s = a + b;
    let z = s - a;
    let e = (a - (s - z)) + (b - z);
    (s, e)
}

fn dot_bounds(a: &[f64], b: &[f64]) -> Bound {
    let mut high = 0.0;
    let mut residual = point(0.0);

    for (&x, &y) in a.iter().zip(b) {
        let product = x * y;

        let error = x.mul_add(y, -product);

        let (sum, addition_error) = two_sum(high, product);

        high = sum;

        residual = badd(
            residual,
            Bound {
                lo: error.next_down(),
                hi: error.next_up(),
            },
        );

        residual = badd(residual, point(addition_error));
    }

    badd(point(high), residual)
}

fn certificate(c: &[f64], y: &[f64]) -> bool {
    let n = y.len();

    if n == 0
        || c.len() != n * n
        || c.iter().any(|v| !v.is_finite())
        || y.iter().any(|v| !v.is_finite() || *v < 0.0)
    {
        return false;
    }

    let g: Vec<Bound> = (0..n)
        .map(|i| dot_bounds(&c[i * n..(i + 1) * n], y))
        .collect();

    let mut q = point(0.0);

    for i in 0..n {
        q = badd(q, bmul(point(y[i]), g[i]));
    }

    let total = dot_bounds(y, &vec![1.0; n]);

    if total.lo <= 0.0 {
        return false;
    }

    let minimum = Bound {
        lo: g.iter().map(|v| v.lo).fold(f64::INFINITY, f64::min),
        hi: g.iter().map(|v| v.hi).fold(f64::INFINITY, f64::min),
    };

    let scaled = bmul(total, minimum);

    let gap = (2.0 * (q.hi - scaled.lo).next_up().max(0.0)).next_up();

    let lower = (q.lo - gap).next_down();

    (lower.is_finite() && lower > 0.0 && (gap / lower).next_up() <= 1e-8)
        || strong_certificate(c, y)
}

fn exact_zero_sum(values: &[f64]) -> bool {
    let mut expansion: Vec<f64> = Vec::new();

    for &value in values {
        if !value.is_finite() {
            return false;
        }

        let mut q = value;
        let mut next = Vec::new();

        for &component in &expansion {
            let (sum, error) = two_sum(q, component);

            if !sum.is_finite() || !error.is_finite() {
                return false;
            }

            if error != 0.0 {
                next.push(error);
            }

            q = sum;
        }

        if q != 0.0 {
            next.push(q);
        }

        expansion = next;
    }

    expansion.is_empty()
}
struct HybridOutcome {
    candidate: Option<(&'static str, Vec<f64>)>,
    solver_failure: Option<SolverStatus>,
}

fn hybrid_base(c: &[f64], n: usize, settings: DefaultSettings<f64>) -> HybridOutcome {
    let found = |method: &'static str, weights| HybridOutcome {
        candidate: Some((method, weights)),
        solver_failure: None,
    };

    // Exact antipodal pair in a known PSD correlation matrix.
    for i in 0..n {
        for j in i + 1..n {
            if c[i * n + j] == -1.0 {
                let mut y = vec![0.0; n];
                y[i] = 0.5;
                y[j] = 0.5;

                return found("zero_witness", y);
            }
        }
    }

    // Candidate zero-risk witness; checked independently later.
    if (0..n).all(|i| exact_zero_sum(&c[i * n..(i + 1) * n])) {
        return found("zero_candidate", vec![1.0 / n as f64; n]);
    }

    let mut representatives: Vec<usize> = Vec::new();

    for i in 0..n {
        let duplicate = representatives
            .iter()
            .any(|&r| (0..n).all(|j| c[i * n + j] == c[r * n + j]));

        if !duplicate {
            representatives.push(i);
        }
    }

    let k = representatives.len();

    let mut reduced = vec![0.0; k * k];

    for i in 0..k {
        for j in 0..k {
            reduced[i * k + j] = c[representatives[i] * n + representatives[j]];
        }
    }

    if let Some(y) = polish_original(&reduced, &vec![0.0; k]) {
        let mut full = vec![0.0; n];

        for (i, &asset) in representatives.iter().enumerate() {
            full[asset] = y[i];
        }

        if let Some(full) = normalize(full) {
            if certificate(c, &full) {
                return found("refinement", full);
            }
        }
    }

    let solver_failure = match solve_with(settings, c, n) {
        Ok(candidate) => {
            if let Some(y) = normalize(candidate) {
                if certificate(c, &y) {
                    return found("certified_fallback", y);
                }
            }
            None
        }
        Err(status) => Some(status),
    };

    let uniform = vec![1.0 / n as f64; n];

    let candidate = if certificate(c, &uniform) {
        Some(("certified_uniform", uniform))
    } else {
        None
    };

    HybridOutcome {
        candidate,
        solver_failure,
    }
}

fn strong_certificate(c: &[f64], y: &[f64]) -> bool {
    let n = y.len();

    // C + shift * 11^T has identical curvature to C
    // on directions whose coordinates sum to zero.
    let shift = 0.5;

    let mut curvature = f64::INFINITY;

    for i in 0..n {
        let mut radius = 0.0_f64;

        for j in 0..n {
            if i == j {
                continue;
            }

            let entry = badd(point(c[i * n + j]), point(shift));

            let magnitude = entry.lo.abs().max(entry.hi.abs());

            radius = (radius + magnitude).next_up();
        }

        let diagonal = badd(point(c[i * n + i]), point(shift));

        curvature = curvature.min((diagonal.lo - radius).next_down());
    }

    if !curvature.is_finite() || curvature <= 0.0 {
        return false;
    }

    let g: Vec<Bound> = (0..n)
        .map(|i| dot_bounds(&c[i * n..(i + 1) * n], y))
        .collect();

    let mut q = point(0.0);

    for i in 0..n {
        q = badd(q, bmul(point(y[i]), g[i]));
    }

    let center = g[0];
    let mut residual = 0.0_f64;

    for value in &g {
        let difference = (value.hi - center.lo)
            .next_up()
            .max((center.hi - value.lo).next_up());

        residual = (residual + (difference * difference).next_up()).next_up();
    }

    let gap = (residual / curvature).next_up();
    let lower = (q.lo - gap).next_down();

    lower.is_finite() && lower > 0.0 && (gap / lower).next_up() <= 1e-8
}

fn project_simplex(v: &[f64]) -> Option<Vec<f64>> {
    if v.is_empty() || v.iter().any(|x| !x.is_finite()) {
        return None;
    }

    let mut sorted = v.to_vec();
    sorted.sort_by(|a, b| b.total_cmp(a));

    let mut sum = 0.0;
    let mut threshold = None;

    for (i, &x) in sorted.iter().enumerate() {
        sum += x;

        let t = (sum - 1.0) / (i + 1) as f64;

        if x > t {
            threshold = Some(t);
        }
    }

    let threshold = threshold?;

    normalize(v.iter().map(|x| (x - threshold).max(0.0)).collect())
}

use super::validation::is_symmetric;
use nalgebra::{DMatrix, SymmetricEigen};

const WEIGHT_TOLERANCE: f64 = 1e-10;
const MAX_ITERATIONS: usize = 20_000;

fn check_interrupt() {
    #[cfg(not(test))]
    pgrx::check_for_interrupts!();
}

// Represent a positive finite f64 exactly as an integer
// significand multiplied by a power of two.
fn normalized_significand(value: f64) -> (u64, i32) {
    let bits = value.to_bits();

    let encoded_exponent = ((bits >> 52) & 0x7ff) as i32;
    let fraction = bits & ((1_u64 << 52) - 1);

    let (significand, exponent) = if encoded_exponent == 0 {
        (fraction, -1074)
    } else {
        (fraction | (1_u64 << 52), encoded_exponent - 1023 - 52)
    };

    let shift = significand.leading_zeros() - 11;

    (significand << shift, exponent - shift as i32)
}

// Recover the relative determinant of a two-asset covariance
// when its correlation is close to negative one.
//
// Products of two 53-bit significands fit exactly into u128.
fn positive_relative_determinant(variance_a: f64, variance_b: f64, cross: f64) -> Option<f64> {
    let (a, ea) = normalized_significand(variance_a);
    let (b, eb) = normalized_significand(variance_b);
    let (c, ec) = normalized_significand(cross.abs());

    let product_exponent = ea + eb;
    let cross_exponent = 2 * ec;

    let common = product_exponent.min(cross_exponent);

    let product_shift = (product_exponent - common) as u32;
    let cross_shift = (cross_exponent - common) as u32;

    // Near unit correlation, exponent alignment requires
    // only a few bits. Bound the shifts explicitly.
    if product_shift > 3 || cross_shift > 3 {
        return None;
    }

    let product = (u128::from(a) * u128::from(b)) << product_shift;
    let squared = (u128::from(c) * u128::from(c)) << cross_shift;

    if product <= squared {
        return None;
    }

    Some((product - squared) as f64 / product as f64)
}

fn resolve_near_antipodal(
    correlation: f64,
    variance_a: f64,
    variance_b: f64,
    cross: f64,
) -> Result<f64, String> {
    if (correlation + 1.0).abs() > 8.0 * f64::EPSILON {
        return Ok(correlation);
    }

    if let Some(determinant) = positive_relative_determinant(variance_a, variance_b, cross) {
        // 1 - |rho| = (1 - rho^2) / (1 + |rho|).
        let gap = determinant / (1.0 + correlation.abs());

        let corrected = -1.0 + gap;

        if corrected == -1.0 {
            return Err(
                "Correlation normalization cannot resolve positive risk at working precision."
                    .into(),
            );
        }

        return Ok(corrected);
    }

    Ok(correlation)
}

fn prepare_correlation(covariance: &[f64]) -> Result<(Vec<f64>, Vec<f64>), String> {
    let length = covariance.len();
    let n = (length as f64).sqrt() as usize;

    if n == 0 || n.checked_mul(n) != Some(length) {
        return Err(format!(
            "Covariance matrix length {length} must be a nonzero perfect square."
        ));
    }

    if covariance.iter().any(|v| !v.is_finite()) {
        return Err("Covariance matrix must contain only finite values.".into());
    }

    let mut volatility = Vec::with_capacity(n);

    for i in 0..n {
        let variance = covariance[i * n + i];

        if variance <= 0.0 {
            return Err("Every asset variance must be strictly positive.".into());
        }

        volatility.push(variance.sqrt());
    }

    if !is_symmetric(covariance, n) {
        return Err("Covariance matrix must be symmetric.".into());
    }

    let mut correlation = vec![0.0; length];

    for i in 0..n {
        correlation[i * n + i] = 1.0;

        for j in (i + 1)..n {
            let large = volatility[i].max(volatility[j]);
            let small = volatility[i].min(volatility[j]);

            let a = covariance[i * n + j] / large / small;
            let b = covariance[j * n + i] / large / small;

            if !a.is_finite() || !b.is_finite() {
                return Err("Correlation normalization overflowed.".into());
            }

            if (covariance[i * n + j] != 0.0 && a == 0.0)
                || (covariance[j * n + i] != 0.0 && b == 0.0)
            {
                return Err("Correlation normalization underflowed.".into());
            }

            let a = resolve_near_antipodal(
                a,
                covariance[i * n + i],
                covariance[j * n + j],
                covariance[i * n + j],
            )?;

            let b = resolve_near_antipodal(
                b,
                covariance[i * n + i],
                covariance[j * n + j],
                covariance[j * n + i],
            )?;

            let value = if a == b { a } else { a + (b - a) * 0.5 };

            if value == -1.0 && a >= -1.0 && b >= -1.0 && (a > -1.0 || b > -1.0) {
                return Err(
                    "Correlation averaging cannot resolve positive risk at working precision."
                        .into(),
                );
            }

            if a.abs().max(b.abs()) > 1.0 + 8.0 * f64::EPSILON {
                return Err("Covariance implies an invalid correlation.".into());
            }

            let value = value.clamp(-1.0, 1.0);

            correlation[i * n + j] = value;
            correlation[j * n + i] = value;
        }
    }

    check_interrupt();

    let eigen = SymmetricEigen::try_new(
        DMatrix::from_row_slice(n, n, &correlation),
        f64::EPSILON,
        n.saturating_mul(100),
    )
    .ok_or("Covariance eigendecomposition failed to converge.")?;

    check_interrupt();

    if eigen.eigenvalues.iter().any(|v| !v.is_finite()) {
        return Err("Covariance eigendecomposition produced nonfinite values.".into());
    }

    let scale = eigen.eigenvalues.amax();
    let minimum = eigen.eigenvalues.min();
    let tolerance = 8.0 * n as f64 * f64::EPSILON * scale;

    if minimum < -tolerance {
        return Err("Covariance matrix must be positive semidefinite.".into());
    }

    Ok((correlation, volatility))
}

fn portfolio_weights(y: &[f64], volatility: &[f64]) -> Option<Vec<f64>> {
    let scale = volatility.iter().copied().fold(f64::INFINITY, f64::min);

    let raw: Vec<f64> = y
        .iter()
        .zip(volatility)
        .map(|(&value, &sigma)| value * (scale / sigma))
        .collect();

    if raw.iter().zip(y).any(|(&w, &v)| v > 0.0 && w == 0.0) {
        return None;
    }

    normalize(raw)
}

fn gradient_step(c: &[f64], y: &[f64], lipschitz: f64) -> Option<Vec<f64>> {
    let n = y.len();

    let trial: Vec<f64> = (0..n)
        .map(|i| {
            let gradient: f64 = (0..n).map(|j| c[i * n + j] * y[j]).sum();

            y[i] - gradient / lipschitz
        })
        .collect();

    project_simplex(&trial)
}

fn weight_change(before: &[f64], after: &[f64], volatility: &[f64]) -> Option<f64> {
    let a = portfolio_weights(before, volatility)?;
    let b = portfolio_weights(after, volatility)?;

    Some(
        a.iter()
            .zip(b)
            .map(|(&x, y)| (x - y).abs())
            .fold(0.0_f64, f64::max),
    )
}

fn certified_weights(c: &[f64], y: &[f64], volatility: &[f64], lipschitz: f64) -> Option<Vec<f64>> {
    let y = normalize(y.to_vec())?;

    let next = gradient_step(c, &y, lipschitz)?;

    if weight_change(&y, &next, volatility)? > WEIGHT_TOLERANCE {
        return None;
    }

    if !certificate(c, &y) {
        return None;
    }

    let weights = portfolio_weights(&y, volatility)?;

    if weights.iter().any(|v| !v.is_finite() || *v < 0.0)
        || (weights.iter().sum::<f64>() - 1.0).abs() > WEIGHT_TOLERANCE
    {
        return None;
    }

    // Reconstruct the simplex coordinates from the returned weights.
    let scale = volatility.iter().copied().fold(0.0_f64, f64::max);

    let reconstructed = normalize(
        weights
            .iter()
            .zip(volatility)
            .map(|(&w, &sigma)| w * (sigma / scale))
            .collect(),
    )?;

    if !certificate(c, &reconstructed) {
        return None;
    }

    Some(weights)
}

fn recover_projected(
    c: &[f64],
    volatility: &[f64],
    lipschitz: f64,
    initial: Vec<f64>,
    max_iterations: usize,
) -> Option<Vec<f64>> {
    let n = volatility.len();

    let mut y = normalize(initial)?;
    let mut z = y.clone();
    let mut t = 1.0_f64;

    for iteration in 0..max_iterations {
        if iteration % 32 == 0 {
            check_interrupt();
        }

        let x = gradient_step(c, &z, lipschitz)?;

        if weight_change(&y, &x, volatility)? <= WEIGHT_TOLERANCE {
            if let Some(weights) = certified_weights(c, &x, volatility, lipschitz) {
                return Some(weights);
            }
        }

        let restart: f64 = (0..n).map(|i| (z[i] - x[i]) * (x[i] - y[i])).sum();

        if restart > 0.0 {
            z = x.clone();
            t = 1.0;
        } else {
            let next_t = (1.0 + (1.0 + 4.0 * t * t).sqrt()) * 0.5;
            let momentum = (t - 1.0) / next_t;

            z = (0..n).map(|i| x[i] + momentum * (x[i] - y[i])).collect();

            t = next_t;
        }

        y = x;
    }

    None
}

/// Computes long-only maximum diversification portfolio weights.
pub fn compute_mdp(cov_matrix: &[f64]) -> Result<Vec<f64>, String> {
    compute_mdp_with_settings(
        cov_matrix,
        DefaultSettings {
            verbose: false,
            ..Default::default()
        },
        MAX_ITERATIONS,
    )
}

fn compute_mdp_with_settings(
    cov_matrix: &[f64],
    settings: DefaultSettings<f64>,
    recovery_iterations: usize,
) -> Result<Vec<f64>, String> {
    let (correlation, volatility) = prepare_correlation(cov_matrix)?;
    let n = volatility.len();

    if n == 1 {
        return Ok(vec![1.0]);
    }

    let lipschitz = (0..n)
        .map(|i| {
            correlation[i * n..(i + 1) * n]
                .iter()
                .fold(0.0_f64, |sum, value| (sum + value.abs()).next_up())
        })
        .fold(0.0_f64, f64::max);

    if !lipschitz.is_finite() || lipschitz <= 0.0 {
        return Err("Unable to establish a finite optimization step.".into());
    }

    let mut initial = vec![1.0 / n as f64; n];

    let HybridOutcome {
        candidate,
        solver_failure,
    } = hybrid_base(&correlation, n, settings);

    if let Some((method, candidate)) = candidate {
        if method == "zero_witness" || method == "zero_candidate" {
            return Err(
                "Normalized covariance admits a zero-risk portfolio; diversification ratio is unbounded at working precision."
                    .into(),
            );
        }

        if let Some(weights) = certified_weights(&correlation, &candidate, &volatility, lipschitz) {
            return Ok(weights);
        }

        initial = candidate;
    }

    recover_projected(
        &correlation,
        &volatility,
        lipschitz,
        initial,
        recovery_iterations,
    ).ok_or_else(|| {
        match solver_failure {
            Some(status) => format!(
                "Maximum diversification failed to converge: Clarabel terminated with {status:?} and projected recovery did not produce a verified positive-risk solution."
            ),
            None => "Maximum diversification projected recovery failed to converge to a verified positive-risk solution.".into(),
        }
    })
}

#[cfg(test)]
mod unit_tests {
    use super::*;

    fn assert_weights(weights: &[f64], expected: &[f64]) {
        assert_eq!(weights.len(), expected.len());

        for (&actual, &reference) in weights.iter().zip(expected) {
            assert!(
                (actual - reference).abs() <= 1e-8,
                "actual={actual}, expected={reference}"
            );
        }
    }

    fn assert_feasible(weights: &[f64]) {
        assert!(weights.iter().all(|v| v.is_finite() && *v >= 0.0));
        assert!((weights.iter().sum::<f64>() - 1.0).abs() <= 1e-10);
    }

    fn diversification_ratio(cov: &[f64], weights: &[f64]) -> f64 {
        let n = weights.len();

        let numerator: f64 = (0..n).map(|i| weights[i] * cov[i * n + i].sqrt()).sum();

        let mut variance = 0.0;

        for i in 0..n {
            for j in 0..n {
                variance += weights[i] * cov[i * n + j] * weights[j];
            }
        }

        numerator / variance.sqrt()
    }

    #[test]
    fn diagonal_inverse_volatility() {
        let weights = compute_mdp(&[0.04, 0.0, 0.0, 0.01]).unwrap();
        assert_weights(&weights, &[1.0 / 3.0, 2.0 / 3.0]);
        assert_feasible(&weights);
    }

    #[test]
    fn identity_equal_weights() {
        let weights = compute_mdp(&[1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0]).unwrap();

        assert_weights(&weights, &[1.0 / 3.0; 3]);
        assert_feasible(&weights);
    }

    #[test]
    fn single_asset() {
        assert_eq!(compute_mdp(&[0.04]).unwrap(), vec![1.0]);
    }

    #[test]
    fn correlated_portfolio_optimality() {
        let cov = [0.04, 0.006, 0.002, 0.006, 0.09, 0.009, 0.002, 0.009, 0.01];

        let weights = compute_mdp(&cov).unwrap();

        assert_feasible(&weights);

        // Closed form: z is proportional to C^-1 1 on the simplex and
        // w_i is proportional to z_i / sigma_i, so the optimum is
        // (11, 6, 18) / 35.
        for (weight, expected) in weights.iter().zip([11.0 / 35.0, 6.0 / 35.0, 18.0 / 35.0]) {
            assert!(
                (weight - expected).abs() <= 1e-7,
                "weight={weight}, expected={expected}"
            );
        }

        let optimum = diversification_ratio(&cov, &weights);

        assert!((optimum - 1.505_199_322_3).abs() <= 1e-6);
        assert!(optimum >= diversification_ratio(&cov, &[1.0 / 3.0; 3]));

        for i in 0..3 {
            for j in 0..3 {
                if i == j {
                    continue;
                }

                let mut perturbed = weights.clone();
                perturbed[i] += 1e-4;
                perturbed[j] -= 1e-4;

                assert!(optimum > diversification_ratio(&cov, &perturbed));
            }
        }
    }

    #[test]
    fn rejects_nonsquare_length() {
        let err = compute_mdp(&[1.0, 2.0, 3.0]).unwrap_err();
        assert!(err.to_lowercase().contains("length"));
    }

    #[test]
    fn rejects_asymmetric_covariance() {
        assert_eq!(
            compute_mdp(&[1.0, 0.1, 0.5, 1.0]).unwrap_err(),
            "Covariance matrix must be symmetric."
        );
    }

    #[test]
    fn rejects_zero_variance() {
        let err = compute_mdp(&[0.0]).unwrap_err();
        assert!(err.to_lowercase().contains("variance"));
    }

    #[test]
    fn rejects_negative_variance() {
        let err = compute_mdp(&[-1.0]).unwrap_err();
        assert!(err.to_lowercase().contains("variance"));
    }

    #[test]
    fn rejects_nonfinite_covariance() {
        let err = compute_mdp(&[f64::NAN]).unwrap_err();
        assert!(err.to_lowercase().contains("finite"));
    }

    #[test]
    fn singular_positive_risk_portfolio() {
        let cov = [1.0, 1.0, 1.0, 1.0];
        let weights = compute_mdp(&cov).unwrap();

        assert_feasible(&weights);
        assert!((diversification_ratio(&cov, &weights) - 1.0).abs() <= 1e-8);
    }

    #[test]
    fn adversarial_indefinite_matrix() {
        let cov = [1.0, 0.9, 0.9, 0.9, 1.0, -0.9, 0.9, -0.9, 1.0];

        let error = compute_mdp(&cov).unwrap_err();
        assert!(error.contains("positive semidefinite"));
    }

    #[test]
    fn rejects_unbounded_antipodal_pair() {
        let error = compute_mdp(&[1.0, -1.0, -1.0, 1.0]).unwrap_err();
        assert!(error.contains("zero-risk"));
    }

    #[test]
    fn rejects_unbounded_three_asset_portfolio() {
        let error = compute_mdp(&[1.0, -0.5, -0.5, -0.5, 1.0, -0.5, -0.5, -0.5, 1.0]).unwrap_err();

        assert!(error.contains("zero-risk"));
    }

    #[test]
    fn active_constraint_excludes_asset() {
        let weights = compute_mdp(&[1.0, 0.0, 0.7, 0.0, 1.0, 0.7, 0.7, 0.7, 1.0]).unwrap();

        assert_weights(&weights, &[0.5, 0.5, 0.0]);
    }

    #[test]
    fn singular_rank_two_active_constraint() {
        let weights = compute_mdp(&[1.0, 0.0, 0.6, 0.0, 1.0, 0.8, 0.6, 0.8, 1.0]).unwrap();

        assert_weights(&weights, &[0.5, 0.5, 0.0]);
    }

    #[test]
    fn global_covariance_scale_invariance() {
        let original = [0.04, 0.006, 0.002, 0.006, 0.09, 0.009, 0.002, 0.009, 0.01];

        let reference = compute_mdp(&original).unwrap();

        for scale in [1e-300, 1e-150, 1e150, 1e300] {
            let scaled = original.map(|v| v * scale);
            let actual = compute_mdp(&scaled).unwrap();

            assert_weights(&actual, &reference);
        }
    }

    #[test]
    fn extreme_relative_variances() {
        let weights = compute_mdp(&[1e-300, 0.0, 0.0, 1e300]).unwrap();

        assert_feasible(&weights);
        assert!(weights[1] > 0.0);
        assert!((weights[1] / 1e-300 - 1.0).abs() < 1e-8);
    }

    #[test]
    fn nearly_antipodal_positive_risk() {
        let rho = -1.0 + 2.0_f64.powi(-40);

        let weights = compute_mdp(&[1.0, rho, rho, 1.0]).unwrap();

        assert_weights(&weights, &[0.5, 0.5]);
        assert_feasible(&weights);
    }

    #[test]
    fn symmetric_roundoff_is_accepted() {
        let approximate = [1.0, 0.2, 0.2 + 1e-10, 1.0];
        let reference = [1.0, 0.2 + 0.5e-10, 0.2 + 0.5e-10, 1.0];

        assert_weights(
            &compute_mdp(&approximate).unwrap(),
            &compute_mdp(&reference).unwrap(),
        );
    }

    #[test]
    fn rejects_empty_covariance() {
        assert!(compute_mdp(&[]).unwrap_err().contains("length"));
    }

    #[test]
    fn rejects_impossible_pairwise_correlation() {
        assert!(compute_mdp(&[1.0, 1.01, 1.01, 1.0]).is_err());
    }

    #[test]
    fn rejects_infinite_covariance() {
        assert!(compute_mdp(&[f64::INFINITY]).is_err());
    }

    #[test]
    fn review_near_antipodal_one_ulp() {
        for variance in [0.2_f64, 0.3, 0.9, 3.0, 6.0] {
            let cross = -variance.next_down();

            let covariance = [variance, cross, cross, variance];

            assert!(variance + cross > 0.0);

            let weights = compute_mdp(&covariance)
                .unwrap_or_else(|error| panic!("variance={variance}, cross={cross}: {error}"));

            assert_weights(&weights, &[0.5, 0.5]);
            assert_feasible(&weights);
        }
    }

    #[test]
    fn review_near_antipodal_unequal_variances() {
        for variance in [0.2_f64, 0.3] {
            let cross = -(2.0 * variance).next_down();

            let covariance = [variance, cross, cross, 4.0 * variance];

            let weights = compute_mdp(&covariance).unwrap();

            assert_weights(&weights, &[2.0 / 3.0, 1.0 / 3.0]);
            assert_feasible(&weights);
        }
    }

    #[test]
    fn review_unrepresentable_antipodal_gap() {
        let covariance = [0.2, -0.2449489742783178, -0.2449489742783178, 0.3];

        let error = compute_mdp(&covariance).unwrap_err();

        assert!(error.contains("working precision"));
        assert!(!error.contains("zero-risk"));
    }
}

#[cfg(test)]
mod termination_audit {
    use super::*;

    fn limited_settings() -> DefaultSettings<f64> {
        DefaultSettings {
            max_iter: 1,
            verbose: false,
            ..Default::default()
        }
    }

    #[test]
    fn failed_solver_candidate_is_not_accepted() {
        let c = [
            1.0, 0.5, 0.5, 0.0, 0.5, 1.0, 0.0, 0.5, 0.5, 0.0, 1.0, 0.5, 0.0, 0.5, 0.5, 1.0,
        ];

        assert_eq!(
            solve_with(limited_settings(), &c, 4).unwrap_err(),
            SolverStatus::MaxIterations
        );

        let outcome = hybrid_base(&c, 4, limited_settings());

        assert_eq!(outcome.solver_failure, Some(SolverStatus::MaxIterations));

        assert_ne!(
            outcome.candidate.as_ref().map(|(method, _)| *method),
            Some("certified_fallback")
        );

        let weights = compute_mdp_with_settings(&c, limited_settings(), MAX_ITERATIONS).unwrap();

        assert!(certificate(&c, &weights));
    }

    #[test]
    fn distinguishes_solver_and_recovery_failures() {
        let c = [
            1.0, 0.5, 0.5, 0.0, 0.5, 0.5, 1.0, 0.0, 0.5, 0.0, 0.5, 0.0, 1.0, 0.5, 0.0, 0.0, 0.5,
            0.5, 1.0, -0.5, 0.5, 0.0, 0.0, -0.5, 1.0,
        ];

        let normal = compute_mdp_with_settings(
            &c,
            DefaultSettings {
                verbose: false,
                ..Default::default()
            },
            0,
        )
        .unwrap_err();

        let forced = compute_mdp_with_settings(&c, limited_settings(), 0).unwrap_err();

        assert!(normal.contains("projected recovery"));
        assert!(!normal.contains("Clarabel"));

        assert!(forced.contains("MaxIterations"));
        assert!(forced.contains("projected recovery"));

        assert_ne!(normal, forced);
    }
}
