use pgrx::prelude::*;

const LAMBDA_GRID_POINTS: usize = 320;
const LAMBDA_REFINE_STEPS: usize = 80;
const NSS_GRID_POINTS: usize = 48;
const NSS_TOP_STARTS: usize = 4;
const NSS_NELDER_MEAD_ITERS: usize = 160;
const MIN_LAMBDA_REL_GAP: f64 = 1e-6;
const MIN_LOG_LAMBDA_GAP: f64 = 1e-5;
const NSS_IMPROVEMENT_REL_TOL: f64 = 1e-12;

/// Fitted (beta0, beta1, beta2, lambda, rmse).
type NsFit = (f64, f64, f64, f64, f64);

/// Fitted (beta0, beta1, beta2, beta3, lambda1, lambda2, rmse).
type NssFit = (f64, f64, f64, f64, f64, f64, f64);

/// Nelson-Siegel factor loadings for the slope and curvature terms.
fn loadings(tau: f64, lambda: f64) -> (f64, f64) {
    if tau == 0.0 {
        return (1.0, 0.0);
    }
    let x = tau / lambda;
    // exp_m1 keeps the slope loading accurate for very small tau / lambda.
    let slope = -(-x).exp_m1() / x;
    (slope, slope - (-x).exp())
}

/// Validates (maturity, yield) inputs and returns sorted maturities.
fn validate_curve_inputs(
    maturities: &[f64],
    yields: &[f64],
    min_points: usize,
    model_name: &str,
) -> Result<Vec<f64>, String> {
    if maturities.len() != yields.len() {
        return Err("maturities and yields must have the same length".to_string());
    }
    if maturities.len() < min_points {
        return Err(format!(
            "at least {min_points} observations are required to fit a {model_name} curve"
        ));
    }
    if maturities.iter().any(|t| !t.is_finite() || *t < 0.0) {
        return Err("maturities must be finite and non-negative".to_string());
    }
    if yields.iter().any(|y| !y.is_finite()) {
        return Err("yields must be finite".to_string());
    }
    let mut sorted = maturities.to_vec();
    sorted.sort_by(|a, b| a.total_cmp(b));
    let distinct = 1 + sorted.windows(2).filter(|w| w[0] != w[1]).count();
    if distinct < min_points {
        return Err(format!(
            "at least {min_points} distinct maturities are required"
        ));
    }
    if sorted[sorted.len() - 1] <= 0.0 {
        return Err("at least one positive maturity is required".to_string());
    }
    Ok(sorted)
}

/// Solves an `N x N` linear system `xtx * beta = xty` via Gauss-Jordan elimination
/// with partial pivoting, returning `None` when the system is numerically singular.
fn solve_normal_equations<const N: usize>(xtx: [[f64; N]; N], xty: [f64; N]) -> Option<[f64; N]> {
    let scale = (0..N).map(|i| xtx[i][i].abs()).fold(0.0, f64::max);
    if scale == 0.0 || !scale.is_finite() {
        return None;
    }
    let mut a = xtx;
    let mut rhs = xty;
    for col in 0..N {
        let pivot = (col..N).max_by(|&r1, &r2| a[r1][col].abs().total_cmp(&a[r2][col].abs()))?;
        if a[pivot][col].abs() <= scale * 1e-12 {
            return None;
        }
        a.swap(col, pivot);
        rhs.swap(col, pivot);
        let divisor = a[col][col];
        for value in &mut a[col][col..] {
            *value /= divisor;
        }
        rhs[col] /= divisor;
        let pivot_row = a[col];
        for row in 0..N {
            if row != col {
                let factor = a[row][col];
                for (val, &piv) in a[row][col..].iter_mut().zip(&pivot_row[col..]) {
                    *val -= factor * piv;
                }
                rhs[row] -= factor * rhs[col];
            }
        }
    }
    if rhs.iter().any(|b| !b.is_finite()) {
        return None;
    }
    Some(rhs)
}

fn ns_yield_value(
    tau: f64,
    beta0: f64,
    beta1: f64,
    beta2: f64,
    lambda: f64,
) -> Result<f64, String> {
    if !tau.is_finite() || tau < 0.0 {
        return Err("tau must be finite and non-negative".to_string());
    }
    if !beta0.is_finite() || !beta1.is_finite() || !beta2.is_finite() {
        return Err("beta0, beta1 and beta2 must be finite".to_string());
    }
    if !lambda.is_finite() || lambda <= 0.0 {
        return Err("lambda must be finite and positive".to_string());
    }
    let (slope, curvature) = loadings(tau, lambda);
    let value = beta0 + beta1 * slope + beta2 * curvature;
    if !value.is_finite() {
        return Err("Nelson-Siegel yield is not finite".to_string());
    }
    Ok(value)
}

fn nss_yield_value(
    tau: f64,
    beta0: f64,
    beta1: f64,
    beta2: f64,
    beta3: f64,
    lambda1: f64,
    lambda2: f64,
) -> Result<f64, String> {
    if !tau.is_finite() || tau < 0.0 {
        return Err("tau must be finite and non-negative".to_string());
    }
    if !beta0.is_finite() || !beta1.is_finite() || !beta2.is_finite() || !beta3.is_finite() {
        return Err("beta0, beta1, beta2 and beta3 must be finite".to_string());
    }
    if !lambda1.is_finite() || lambda1 <= 0.0 || !lambda2.is_finite() || lambda2 <= 0.0 {
        return Err("lambda1 and lambda2 must be finite and positive".to_string());
    }
    let (slope1, curvature1) = loadings(tau, lambda1);
    let (_, curvature2) = loadings(tau, lambda2);
    let value = beta0 + beta1 * slope1 + beta2 * curvature1 + beta3 * curvature2;
    if !value.is_finite() {
        return Err("Nelson-Siegel-Svensson yield is not finite".to_string());
    }
    Ok(value)
}

/// Ordinary least squares for the 3 Nelson-Siegel betas at a fixed lambda.
///
/// Returns the betas and the sum of squared residuals, or `None` when the
/// design is (numerically) singular at this lambda.
fn ols_betas(maturities: &[f64], yields: &[f64], lambda: f64) -> Option<([f64; 3], f64)> {
    let mut xtx = [[0.0; 3]; 3];
    let mut xty = [0.0; 3];
    for (&tau, &y) in maturities.iter().zip(yields) {
        let (slope, curvature) = loadings(tau, lambda);
        let row = [1.0, slope, curvature];
        for i in 0..3 {
            xty[i] += row[i] * y;
            for j in 0..3 {
                xtx[i][j] += row[i] * row[j];
            }
        }
    }

    let betas = solve_normal_equations::<3>(xtx, xty)?;

    let mut sse = 0.0;
    for (&tau, &y) in maturities.iter().zip(yields) {
        let (slope, curvature) = loadings(tau, lambda);
        let fitted = betas[0] + betas[1] * slope + betas[2] * curvature;
        sse += (y - fitted).powi(2);
    }
    if !sse.is_finite() {
        return None;
    }
    Some((betas, sse))
}

/// Ordinary least squares for the 4 Nelson-Siegel-Svensson betas at fixed `(lambda1, lambda2)`.
///
/// Rejects equal or near-equal decay constants (`|lambda1 - lambda2|` within relative
/// tolerance) where the two curvature loadings collapse and the design becomes singular.
fn ols_betas_nss(
    maturities: &[f64],
    yields: &[f64],
    lambda1: f64,
    lambda2: f64,
) -> Option<([f64; 4], f64)> {
    if !lambda1.is_finite() || !lambda2.is_finite() || lambda1 <= 0.0 || lambda2 <= 0.0 {
        return None;
    }
    if (lambda1 - lambda2).abs() <= lambda1.max(lambda2) * MIN_LAMBDA_REL_GAP {
        return None;
    }

    let mut xtx = [[0.0; 4]; 4];
    let mut xty = [0.0; 4];
    for (&tau, &y) in maturities.iter().zip(yields) {
        let (slope1, curvature1) = loadings(tau, lambda1);
        let (_, curvature2) = loadings(tau, lambda2);
        let row = [1.0, slope1, curvature1, curvature2];
        for i in 0..4 {
            xty[i] += row[i] * y;
            for j in 0..4 {
                xtx[i][j] += row[i] * row[j];
            }
        }
    }

    let betas = solve_normal_equations::<4>(xtx, xty)?;

    let mut sse = 0.0;
    for (&tau, &y) in maturities.iter().zip(yields) {
        let (slope1, curvature1) = loadings(tau, lambda1);
        let (_, curvature2) = loadings(tau, lambda2);
        let fitted = betas[0] + betas[1] * slope1 + betas[2] * curvature1 + betas[3] * curvature2;
        sse += (y - fitted).powi(2);
    }
    if !sse.is_finite() {
        return None;
    }
    Some((betas, sse))
}

fn ns_fit_value(maturities: &[f64], yields: &[f64]) -> Result<NsFit, String> {
    let sorted = validate_curve_inputs(maturities, yields, 4, "Nelson-Siegel")?;

    // Grid search over log(lambda); the betas are linear given lambda, so each
    // grid point is solved exactly by OLS. A golden-section refinement around
    // the best grid point then sharpens lambda beyond the grid resolution.
    let min_positive = sorted.iter().copied().find(|t| *t > 0.0).unwrap_or(1.0);
    let max_maturity = sorted[sorted.len() - 1];
    let log_lo = (min_positive * 0.01).ln();
    let log_hi = (max_maturity * 10.0).ln();
    let step = (log_hi - log_lo) / (LAMBDA_GRID_POINTS - 1) as f64;

    let mut best: Option<([f64; 3], f64, f64)> = None;
    for i in 0..LAMBDA_GRID_POINTS {
        let lambda = (log_lo + step * i as f64).exp();
        if let Some((betas, sse)) = ols_betas(maturities, yields, lambda) {
            if best.as_ref().is_none_or(|(_, best_sse, _)| sse < *best_sse) {
                best = Some((betas, sse, lambda));
            }
        }
    }
    let (mut betas, mut sse, mut lambda) = best
        .ok_or_else(|| "could not fit a Nelson-Siegel curve: the design is singular".to_string())?;

    let sse_at = |log_lambda: f64| -> f64 {
        ols_betas(maturities, yields, log_lambda.exp())
            .map(|(_, s)| s)
            .unwrap_or(f64::INFINITY)
    };
    let inv_phi = (5.0_f64.sqrt() - 1.0) / 2.0;
    let (mut lo, mut hi) = (lambda.ln() - step, lambda.ln() + step);
    let mut c = hi - inv_phi * (hi - lo);
    let mut d = lo + inv_phi * (hi - lo);
    let (mut fc, mut fd) = (sse_at(c), sse_at(d));
    for _ in 0..LAMBDA_REFINE_STEPS {
        if fc < fd {
            hi = d;
            d = c;
            fd = fc;
            c = hi - inv_phi * (hi - lo);
            fc = sse_at(c);
        } else {
            lo = c;
            c = d;
            fc = fd;
            d = lo + inv_phi * (hi - lo);
            fd = sse_at(d);
        }
    }
    let refined_lambda = ((lo + hi) / 2.0).exp();
    if let Some((refined_betas, refined_sse)) = ols_betas(maturities, yields, refined_lambda) {
        if refined_sse < sse {
            betas = refined_betas;
            sse = refined_sse;
            lambda = refined_lambda;
        }
    }

    let rmse = (sse / maturities.len() as f64).sqrt();
    if !rmse.is_finite() {
        return Err("Nelson-Siegel fit is not finite".to_string());
    }
    Ok((betas[0], betas[1], betas[2], lambda, rmse))
}

/// 2D Nelder-Mead simplex refinement over `(log_lambda1, log_lambda2)` enforcing
/// `log_lambda1 + MIN_LOG_LAMBDA_GAP < log_lambda2`.
fn nelder_mead_2d<F: Fn(f64, f64) -> f64>(
    start: [f64; 2],
    init_step: f64,
    objective: &F,
) -> ([f64; 2], f64) {
    let mut simplex = [
        start,
        [start[0] - init_step * 0.5, start[1] + init_step * 0.5],
        [start[0] + init_step * 0.25, start[1] + init_step],
    ];
    let mut values = [
        objective(simplex[0][0], simplex[0][1]),
        objective(simplex[1][0], simplex[1][1]),
        objective(simplex[2][0], simplex[2][1]),
    ];

    for _ in 0..NSS_NELDER_MEAD_ITERS {
        // Sort vertices so values[0] <= values[1] <= values[2].
        if values[0] > values[1] {
            simplex.swap(0, 1);
            values.swap(0, 1);
        }
        if values[1] > values[2] {
            simplex.swap(1, 2);
            values.swap(1, 2);
        }
        if values[0] > values[1] {
            simplex.swap(0, 1);
            values.swap(0, 1);
        }

        let diameter = ((simplex[2][0] - simplex[0][0]).hypot(simplex[2][1] - simplex[0][1]))
            .max((simplex[1][0] - simplex[0][0]).hypot(simplex[1][1] - simplex[0][1]));
        if diameter < 1e-11 {
            break;
        }

        let centroid = [
            0.5 * (simplex[0][0] + simplex[1][0]),
            0.5 * (simplex[0][1] + simplex[1][1]),
        ];
        // Reflection
        let reflected = [
            centroid[0] + (centroid[0] - simplex[2][0]),
            centroid[1] + (centroid[1] - simplex[2][1]),
        ];
        let f_ref = objective(reflected[0], reflected[1]);

        if f_ref < values[0] {
            // Expansion
            let expanded = [
                centroid[0] + 2.0 * (reflected[0] - centroid[0]),
                centroid[1] + 2.0 * (reflected[1] - centroid[1]),
            ];
            let f_exp = objective(expanded[0], expanded[1]);
            if f_exp < f_ref {
                simplex[2] = expanded;
                values[2] = f_exp;
            } else {
                simplex[2] = reflected;
                values[2] = f_ref;
            }
        } else if f_ref < values[1] {
            simplex[2] = reflected;
            values[2] = f_ref;
        } else {
            // Contraction
            let contracted = if f_ref < values[2] {
                [
                    centroid[0] + 0.5 * (reflected[0] - centroid[0]),
                    centroid[1] + 0.5 * (reflected[1] - centroid[1]),
                ]
            } else {
                [
                    centroid[0] + 0.5 * (simplex[2][0] - centroid[0]),
                    centroid[1] + 0.5 * (simplex[2][1] - centroid[1]),
                ]
            };
            let f_con = objective(contracted[0], contracted[1]);
            if f_con < values[2].min(f_ref) {
                simplex[2] = contracted;
                values[2] = f_con;
            } else {
                // Shrink toward best vertex
                for i in 1..3 {
                    simplex[i] = [
                        simplex[0][0] + 0.5 * (simplex[i][0] - simplex[0][0]),
                        simplex[0][1] + 0.5 * (simplex[i][1] - simplex[0][1]),
                    ];
                    values[i] = objective(simplex[i][0], simplex[i][1]);
                }
            }
        }
    }

    let mut best_idx = 0;
    for i in 1..3 {
        if values[i] < values[best_idx] {
            best_idx = i;
        }
    }
    (simplex[best_idx], values[best_idx])
}

fn nss_fit_value(maturities: &[f64], yields: &[f64]) -> Result<NssFit, String> {
    let sorted = validate_curve_inputs(maturities, yields, 6, "Nelson-Siegel-Svensson")?;

    // Fit the nested 3-factor Nelson-Siegel baseline first.
    let (ns_b0, ns_b1, ns_b2, ns_lambda, ns_rmse) = ns_fit_value(maturities, yields)?;
    let n = maturities.len() as f64;
    let ns_sse = ns_rmse * ns_rmse * n;

    // Coarse 2D log-grid over (log lambda1, log lambda2) with strict ordering lambda1 < lambda2.
    // The bounds are a heuristic taken from the data, not a guarantee: a curve whose decay
    // sits outside [min maturity * 0.02, max maturity * 10] is reachable only through the
    // Nelder-Mead simplex, which is allowed two log units past either end.
    let min_positive = sorted.iter().copied().find(|t| *t > 0.0).unwrap_or(1.0);
    let max_maturity = sorted[sorted.len() - 1];
    let log_lo = (min_positive * 0.02).ln();
    let log_hi = (max_maturity * 10.0).ln();
    let step = (log_hi - log_lo) / (NSS_GRID_POINTS - 1) as f64;

    let mut top_starts: Vec<(f64, f64, f64)> = Vec::with_capacity(NSS_TOP_STARTS + 1);
    for i in 0..NSS_GRID_POINTS {
        let log_l1 = log_lo + step * i as f64;
        let l1 = log_l1.exp();
        for j in (i + 1)..NSS_GRID_POINTS {
            let log_l2 = log_lo + step * j as f64;
            let l2 = log_l2.exp();
            if let Some((_, sse)) = ols_betas_nss(maturities, yields, l1, l2) {
                if top_starts.len() < NSS_TOP_STARTS
                    || sse < top_starts.last().map(|x| x.2).unwrap_or(f64::INFINITY)
                {
                    top_starts.push((log_l1, log_l2, sse));
                    top_starts.sort_by(|a, b| a.2.total_cmp(&b.2));
                    top_starts.truncate(NSS_TOP_STARTS);
                }
            }
        }
    }

    let objective = |log_l1: f64, log_l2: f64| -> f64 {
        if !log_l1.is_finite()
            || !log_l2.is_finite()
            || log_l2 - log_l1 < MIN_LOG_LAMBDA_GAP
            || log_l1 < log_lo - 2.0
            || log_l2 > log_hi + 2.0
        {
            return f64::INFINITY;
        }
        ols_betas_nss(maturities, yields, log_l1.exp(), log_l2.exp())
            .map(|(_, sse)| sse)
            .unwrap_or(f64::INFINITY)
    };

    let mut best: Option<([f64; 4], f64, f64, f64)> = None;
    for &(log_l1, log_l2, _) in &top_starts {
        let (refined, _) = nelder_mead_2d([log_l1, log_l2], step, &objective);
        if refined[1] - refined[0] >= MIN_LOG_LAMBDA_GAP {
            let l1 = refined[0].exp();
            let l2 = refined[1].exp();
            if let Some((betas, sse)) = ols_betas_nss(maturities, yields, l1, l2) {
                if best
                    .as_ref()
                    .is_none_or(|(_, best_sse, _, _)| sse < *best_sse)
                {
                    best = Some((betas, sse, l1, l2));
                }
            }
        }
    }

    // Fall back to the nested Nelson-Siegel fit (beta3 = 0) when the 4th factor
    // does not meaningfully improve SSE beyond numerical noise.
    let fallback_l2 = ns_lambda * 2.0;
    let Some((betas, nss_sse, lambda1, lambda2)) = best else {
        return Ok((ns_b0, ns_b1, ns_b2, 0.0, ns_lambda, fallback_l2, ns_rmse));
    };

    let improvement = ns_sse - nss_sse;
    let tol = NSS_IMPROVEMENT_REL_TOL * ns_sse.max(1e-24);
    if improvement <= tol || ns_rmse < 1e-12 {
        return Ok((ns_b0, ns_b1, ns_b2, 0.0, ns_lambda, fallback_l2, ns_rmse));
    }

    let rmse = (nss_sse / n).sqrt();
    if !rmse.is_finite() {
        return Err("Nelson-Siegel-Svensson fit is not finite".to_string());
    }
    Ok((
        betas[0], betas[1], betas[2], betas[3], lambda1, lambda2, rmse,
    ))
}

/// Nelson-Siegel yield at maturity `tau` (years) for the given parameters.
/// Yields are decimals (0.04 = 4%). At `tau = 0` this is `beta0 + beta1`;
/// as `tau` grows it tends to `beta0`.
#[pg_extern]
pub fn pgquant_ns_yield(tau: f64, beta0: f64, beta1: f64, beta2: f64, lambda: f64) -> f64 {
    ns_yield_value(tau, beta0, beta1, beta2, lambda).unwrap_or_else(|e| panic!("{e}"))
}

/// Fit a Nelson-Siegel curve to observed (maturity, yield) pairs.
/// Maturities are in years and yields are decimals (0.04 = 4%).
#[pg_extern]
pub fn pgquant_ns_fit(
    maturities: Vec<f64>,
    yields: Vec<f64>,
) -> TableIterator<
    'static,
    (
        name!(beta0, f64),
        name!(beta1, f64),
        name!(beta2, f64),
        name!(lambda, f64),
        name!(rmse, f64),
    ),
> {
    let (beta0, beta1, beta2, lambda, rmse) =
        ns_fit_value(&maturities, &yields).unwrap_or_else(|e| panic!("{e}"));
    TableIterator::once((beta0, beta1, beta2, lambda, rmse))
}

/// Nelson-Siegel-Svensson yield at maturity `tau` (years) for the given parameters.
/// Yields are decimals (0.04 = 4%). At `tau = 0` this is `beta0 + beta1`;
/// as `tau` grows it tends to `beta0`.
#[pg_extern]
pub fn pgquant_nss_yield(
    tau: f64,
    beta0: f64,
    beta1: f64,
    beta2: f64,
    beta3: f64,
    lambda1: f64,
    lambda2: f64,
) -> f64 {
    nss_yield_value(tau, beta0, beta1, beta2, beta3, lambda1, lambda2)
        .unwrap_or_else(|e| panic!("{e}"))
}

/// Fit a Nelson-Siegel-Svensson curve to observed (maturity, yield) pairs.
/// Enforces `lambda1 < lambda2` internally and falls back to the nested
/// Nelson-Siegel fit (`beta3 = 0`) when the fourth term does not improve SSE
/// beyond numerical tolerance.
#[pg_extern]
pub fn pgquant_nss_fit(
    maturities: Vec<f64>,
    yields: Vec<f64>,
) -> TableIterator<
    'static,
    (
        name!(beta0, f64),
        name!(beta1, f64),
        name!(beta2, f64),
        name!(beta3, f64),
        name!(lambda1, f64),
        name!(lambda2, f64),
        name!(rmse, f64),
    ),
> {
    let (beta0, beta1, beta2, beta3, lambda1, lambda2, rmse) =
        nss_fit_value(&maturities, &yields).unwrap_or_else(|e| panic!("{e}"));
    TableIterator::once((beta0, beta1, beta2, beta3, lambda1, lambda2, rmse))
}

/// One-sided derivative at an endpoint of a monotone cubic interpolant.
fn pchip_endpoint(h0: f64, h1: f64, d0: f64, d1: f64) -> f64 {
    if d0 == 0.0 {
        return 0.0;
    }
    // Normalize widths before computing the weight, avoiding overflow in h0+h1.
    let scale = h0.max(h1);
    let w = (h0 / scale) / (h0 / scale + h1 / scale);
    let derivative = d0 + w * (d0 - d1);
    if derivative.signum() != d0.signum() {
        0.0
    } else if d0.signum() != d1.signum() && derivative.abs() > 3.0 * d0.abs() {
        3.0 * d0
    } else {
        derivative
    }
}

/// Shape-preserving piecewise cubic Hermite (PCHIP) slopes. The weighted harmonic
/// mean handles unequal tenors; zero slopes at sign changes or plateaus avoid
/// overshoot. The one-sided endpoint slopes use the same shape constraint.
fn pchip_slopes(nodes: &[(f64, f64)]) -> Result<Vec<f64>, String> {
    let widths: Vec<_> = nodes.windows(2).map(|w| w[1].0 - w[0].0).collect();
    let secants: Vec<_> = nodes
        .windows(2)
        .zip(&widths)
        .map(|(w, h)| (w[1].1 - w[0].1) / h)
        .collect();
    if secants.iter().any(|d| !d.is_finite()) {
        return Err("rates and maturities produce non-finite cubic slopes".into());
    }
    let n = nodes.len();
    let mut slopes = vec![0.0; n];
    slopes[0] = pchip_endpoint(widths[0], widths[1], secants[0], secants[1]);
    slopes[n - 1] = pchip_endpoint(widths[n - 2], widths[n - 3], secants[n - 2], secants[n - 3]);
    for i in 1..n - 1 {
        let (left, right) = (secants[i - 1], secants[i]);
        if left == 0.0 || right == 0.0 || left.signum() != right.signum() {
            continue;
        }
        let (h_left, h_right) = (widths[i - 1], widths[i]);
        let scale = h_left.max(h_right);
        let (h_left, h_right) = (h_left / scale, h_right / scale);
        let w1 = (2.0 * h_right + h_left) / (3.0 * (h_left + h_right));
        let w2 = 1.0 - w1;
        // Scale by the smaller slope to avoid overflowing reciprocal slopes.
        let min = left.abs().min(right.abs());
        slopes[i] = left.signum() * (min / (w1 * (min / left.abs()) + w2 * (min / right.abs())));
    }
    if slopes.iter().any(|s| !s.is_finite()) {
        return Err("rates and maturities produce non-finite cubic slopes".into());
    }
    Ok(slopes)
}

fn lerp_rate(left: f64, right: f64, fraction: f64) -> f64 {
    (1.0 - fraction) * left + fraction * right
}

fn curve_interp_value(
    maturities: &[f64],
    rates: &[f64],
    targets: &[f64],
    method: &str,
) -> Result<Vec<(f64, f64)>, String> {
    if maturities.len() != rates.len() {
        return Err("maturities and rates must have the same length".into());
    }
    if maturities.len() < 2 {
        return Err("maturities and rates must have at least two points".into());
    }
    if maturities.iter().any(|t| !t.is_finite() || *t < 0.0) {
        return Err("maturities must be finite and non-negative".into());
    }
    if rates.iter().any(|r| !r.is_finite()) {
        return Err("rates must be finite".into());
    }
    if targets.iter().any(|t| !t.is_finite() || *t < 0.0) {
        return Err("targets must be finite and non-negative".into());
    }
    if !matches!(method, "linear" | "monotone_cubic") {
        return Err("method must be 'linear' or 'monotone_cubic'".into());
    }

    // Sort pairs, not maturities alone, so each yield stays with its tenor.
    let mut nodes: Vec<_> = maturities
        .iter()
        .copied()
        .zip(rates.iter().copied())
        .collect();
    nodes.sort_by(|a, b| a.0.total_cmp(&b.0));
    if nodes.windows(2).any(|w| w[0].0 == w[1].0) {
        return Err("maturities must be distinct".into());
    }

    // Two points have no interior slope: both methods are then the same line.
    let slopes = if method == "monotone_cubic" && nodes.len() > 2 {
        Some(pchip_slopes(&nodes)?)
    } else {
        None
    };
    let last = nodes.len() - 1;

    targets
        .iter()
        .copied()
        .map(|target| {
            // Flat extrapolation and exact node reproduction (without rounding).
            if target <= nodes[0].0 {
                return Ok((target, nodes[0].1));
            }
            if target >= nodes[last].0 {
                return Ok((target, nodes[last].1));
            }
            let right = nodes.partition_point(|&(t, _)| t < target);
            let left = right - 1;
            let (x0, y0) = nodes[left];
            let (x1, y1) = nodes[right];
            if target == x1 {
                return Ok((target, y1));
            }

            let h = x1 - x0;
            let t = (target - x0) / h;
            let rate = if let Some(m) = &slopes {
                // A Hermite segment in its cubic Bézier form. De Casteljau evaluation
                // is stable and has the same endpoint derivatives as PCHIP.
                let control0 = y0 + (h / 3.0) * m[left];
                let control1 = y1 - (h / 3.0) * m[right];
                let a = lerp_rate(y0, control0, t);
                let b = lerp_rate(control0, control1, t);
                let c = lerp_rate(control1, y1, t);
                lerp_rate(lerp_rate(a, b, t), lerp_rate(b, c, t), t)
            } else {
                lerp_rate(y0, y1, t)
            };
            if !rate.is_finite() {
                return Err("rates and maturities produce a non-finite interpolated rate".into());
            }
            Ok((target, rate))
        })
        .collect()
}

/// Interpolate observed rates at arbitrary tenors, preserving the target order.
/// Maturities are in years and rates are decimals. Outside the nodes, hold the
/// end rate flat; choose linear or shape-preserving monotone cubic interpolation.
#[pg_extern(immutable, parallel_safe)]
pub fn pgquant_curve_interp(
    maturities: Vec<f64>,
    rates: Vec<f64>,
    targets: Vec<f64>,
    method: default!(&str, "'linear'"),
) -> TableIterator<'static, (name!(target, f64), name!(rate, f64))> {
    TableIterator::new(
        curve_interp_value(&maturities, &rates, &targets, method)
            .unwrap_or_else(|message| error!("{message}")),
    )
}

#[cfg(test)]
mod unit_tests {
    use super::*;

    fn assert_close(actual: f64, expected: f64, tolerance: f64) {
        assert!(
            (actual - expected).abs() < tolerance,
            "expected {expected}, got {actual}"
        );
    }

    #[test]
    fn yield_limits_and_known_point() {
        // tau = 0 gives beta0 + beta1, and a very long maturity tends to beta0.
        assert_close(
            ns_yield_value(0.0, 0.04, 0.01, -0.02, 1.5).unwrap(),
            0.05,
            1e-12,
        );
        assert_close(
            ns_yield_value(1e9, 0.04, 0.01, -0.02, 1.5).unwrap(),
            0.04,
            1e-9,
        );
        // At tau = lambda the loadings are 1 - 1/e and 1 - 2/e.
        assert_close(
            ns_yield_value(1.5, 0.04, 0.01, -0.02, 1.5).unwrap(),
            0.04103638323514327,
            1e-12,
        );
    }

    #[test]
    fn fit_recovers_exact_curve() {
        let maturities = [0.25, 0.5, 1.0, 2.0, 3.0, 5.0, 7.0, 10.0, 20.0, 30.0];
        let yields: Vec<f64> = maturities
            .iter()
            .map(|&tau| ns_yield_value(tau, 0.04, 0.01, -0.02, 1.5).unwrap())
            .collect();
        let (beta0, beta1, beta2, lambda, rmse) = ns_fit_value(&maturities, &yields).unwrap();
        assert_close(beta0, 0.04, 1e-6);
        assert_close(beta1, 0.01, 1e-6);
        assert_close(beta2, -0.02, 1e-6);
        assert_close(lambda, 1.5, 1e-3);
        assert!(rmse < 1e-9, "rmse should be ~0, got {rmse}");
    }

    #[test]
    fn fit_flat_curve() {
        let maturities = [0.25, 1.0, 2.0, 5.0, 10.0, 30.0];
        let yields = [0.03; 6];
        let (beta0, beta1, beta2, lambda, rmse) = ns_fit_value(&maturities, &yields).unwrap();
        assert!(rmse < 1e-9, "rmse should be ~0, got {rmse}");
        let fitted = ns_yield_value(5.0, beta0, beta1, beta2, lambda).unwrap();
        assert_close(fitted, 0.03, 1e-9);
    }

    #[test]
    fn fit_rejects_invalid_input() {
        assert!(ns_fit_value(&[1.0, 2.0, 3.0, 5.0], &[0.03, 0.03, 0.03]).is_err());
        assert!(ns_fit_value(&[1.0, 2.0, 3.0], &[0.03, 0.03, 0.03]).is_err());
        assert!(ns_fit_value(&[1.0, 1.0, 2.0, 3.0], &[0.03; 4]).is_err());
        assert!(ns_fit_value(&[-1.0, 2.0, 3.0, 5.0], &[0.03; 4]).is_err());
        assert!(ns_fit_value(&[1.0, 2.0, 3.0, 5.0], &[0.03, f64::NAN, 0.03, 0.03]).is_err());
        assert!(ns_fit_value(&[1.0, 2.0, 3.0, f64::INFINITY], &[0.03; 4]).is_err());
    }

    #[test]
    fn yield_rejects_invalid_input() {
        assert!(ns_yield_value(-1.0, 0.04, 0.01, -0.02, 1.5).is_err());
        assert!(ns_yield_value(1.0, 0.04, 0.01, -0.02, 0.0).is_err());
        assert!(ns_yield_value(1.0, 0.04, 0.01, -0.02, -1.5).is_err());
        assert!(ns_yield_value(1.0, f64::NAN, 0.01, -0.02, 1.5).is_err());
        assert!(ns_yield_value(f64::INFINITY, 0.04, 0.01, -0.02, 1.5).is_err());
    }

    #[test]
    fn nss_yield_limits_and_beta3_zero_matches_ns() {
        assert_close(
            nss_yield_value(0.0, 0.04, 0.01, -0.02, 0.015, 1.5, 8.0).unwrap(),
            0.05,
            1e-12,
        );
        assert_close(
            nss_yield_value(1e9, 0.04, 0.01, -0.02, 0.015, 1.5, 8.0).unwrap(),
            0.04,
            1e-9,
        );
        // When beta3 = 0, Svensson reduces exactly to Nelson-Siegel.
        for tau in [0.25, 1.0, 5.0, 15.0, 30.0] {
            let nss = nss_yield_value(tau, 0.04, 0.01, -0.02, 0.0, 1.5, 8.0).unwrap();
            let ns = ns_yield_value(tau, 0.04, 0.01, -0.02, 1.5).unwrap();
            assert_close(nss, ns, 1e-15);
        }
    }

    #[test]
    fn nss_fit_recovers_exact_four_factor_curve() {
        let maturities = [0.25, 0.5, 1.0, 2.0, 3.0, 5.0, 7.0, 10.0, 15.0, 20.0, 30.0];
        let yields: Vec<f64> = maturities
            .iter()
            .map(|&tau| nss_yield_value(tau, 0.04, 0.01, -0.02, 0.015, 1.5, 8.0).unwrap())
            .collect();

        let (b0, b1, b2, b3, l1, l2, rmse) = nss_fit_value(&maturities, &yields).unwrap();
        assert_close(b0, 0.04, 1e-6);
        assert_close(b1, 0.01, 1e-6);
        assert_close(b2, -0.02, 1e-6);
        assert_close(b3, 0.015, 1e-6);
        assert!(l1 < l2, "expected lambda1 < lambda2, got {l1} and {l2}");
        // The tolerances are deliberately asymmetric: the SSE surface is far flatter in the
        // long decay, so lambda2 is identified much less sharply than lambda1. Tightening
        // this to 1e-3 turns the test into an occasional failure that looks like a flake.
        assert_close(l1, 1.5, 1e-3);
        assert_close(l2, 8.0, 1e-2);
        assert!(rmse < 1e-9, "rmse should be ~0, got {rmse}");

        // NSS strictly beats 3-factor NS on a genuine two-hump curve.
        let (_, _, _, _, ns_rmse) = ns_fit_value(&maturities, &yields).unwrap();
        assert!(
            rmse < ns_rmse,
            "expected NSS rmse ({rmse}) < NS rmse ({ns_rmse})"
        );
    }

    #[test]
    fn nss_fit_on_pure_ns_curve_returns_beta3_zero() {
        let maturities = [0.25, 0.5, 1.0, 2.0, 3.0, 5.0, 7.0, 10.0, 20.0, 30.0];
        let yields: Vec<f64> = maturities
            .iter()
            .map(|&tau| ns_yield_value(tau, 0.04, 0.01, -0.02, 1.5).unwrap())
            .collect();

        let (b0, b1, b2, b3, l1, l2, rmse) = nss_fit_value(&maturities, &yields).unwrap();
        assert_close(b0, 0.04, 1e-6);
        assert_close(b1, 0.01, 1e-6);
        assert_close(b2, -0.02, 1e-6);
        assert_close(b3, 0.0, 1e-6);
        assert!(l1 < l2, "expected lambda1 < lambda2, got {l1} and {l2}");
        assert!(rmse < 1e-9, "rmse should be ~0, got {rmse}");
    }

    #[test]
    fn nss_ols_skips_equal_lambdas_without_nan() {
        let maturities = [0.25, 0.5, 1.0, 2.0, 5.0, 10.0, 20.0, 30.0];
        let yields = [0.045, 0.043, 0.041, 0.039, 0.038, 0.039, 0.040, 0.041];
        assert!(ols_betas_nss(&maturities, &yields, 2.0, 2.0).is_none());
        assert!(ols_betas_nss(&maturities, &yields, 2.0, 2.0 + 1e-12).is_none());
        let fit = nss_fit_value(&maturities, &yields).unwrap();
        assert!(fit.0.is_finite() && fit.6.is_finite());
        assert!(fit.4 < fit.5);
    }

    #[test]
    fn nss_rejects_invalid_inputs() {
        // Fewer than 6 observations.
        assert!(nss_fit_value(&[0.5, 1.0, 2.0, 5.0, 10.0], &[0.03; 5]).is_err());
        // Fewer than 6 distinct maturities.
        assert!(nss_fit_value(&[1.0, 1.0, 2.0, 3.0, 5.0, 10.0], &[0.03; 6]).is_err());
        // Mismatched lengths.
        assert!(nss_fit_value(&[0.5, 1.0, 2.0, 3.0, 5.0, 10.0], &[0.03; 5]).is_err());
        // Negative maturity.
        assert!(nss_fit_value(&[-0.5, 1.0, 2.0, 3.0, 5.0, 10.0], &[0.03; 6]).is_err());
        // Non-finite yield / maturity.
        assert!(nss_fit_value(
            &[0.5, 1.0, 2.0, 3.0, 5.0, 10.0],
            &[0.03, f64::NAN, 0.03, 0.03, 0.03, 0.03]
        )
        .is_err());
        assert!(nss_fit_value(&[0.5, 1.0, 2.0, 3.0, 5.0, f64::INFINITY], &[0.03; 6]).is_err());
        // Yield evaluator invalid inputs.
        assert!(nss_yield_value(-1.0, 0.04, 0.01, -0.02, 0.01, 1.5, 8.0).is_err());
        assert!(nss_yield_value(1.0, 0.04, 0.01, -0.02, 0.01, 0.0, 8.0).is_err());
        assert!(nss_yield_value(1.0, 0.04, 0.01, -0.02, 0.01, 1.5, -8.0).is_err());
        assert!(nss_yield_value(1.0, 0.04, 0.01, -0.02, f64::NAN, 1.5, 8.0).is_err());
    }

    #[test]
    fn curve_interp_exact_nodes_midpoints_and_order() {
        let maturities = [5.0, 1.0, 2.0];
        let rates = [0.04, 0.02, 0.03];
        let targets = [2.0, 0.5, 1.5, 5.0, 3.5, 1.0, 20.0, 2.0];
        let expected = [0.03, 0.02, 0.025, 0.04, 0.035, 0.02, 0.04, 0.03];
        let rows = curve_interp_value(&maturities, &rates, &targets, "linear").unwrap();
        for ((target, actual), (expected_target, expected_rate)) in
            rows.into_iter().zip(targets.into_iter().zip(expected))
        {
            assert_eq!(target, expected_target);
            assert_close(actual, expected_rate, 1e-12);
        }
        for method in ["linear", "monotone_cubic"] {
            let exact =
                curve_interp_value(&maturities, &rates, &[2.0, 5.0, 1.0, 0.0, 100.0], method)
                    .unwrap();
            assert_eq!(
                exact,
                vec![
                    (2.0, 0.03),
                    (5.0, 0.04),
                    (1.0, 0.02),
                    (0.0, 0.02),
                    (100.0, 0.04)
                ]
            );
            let pair = curve_interp_value(&[1.0, 3.0], &[-0.01, 0.01], &[2.0], method).unwrap();
            assert_eq!(pair, vec![(2.0, 0.0)]);
            assert!(curve_interp_value(&maturities, &rates, &[], method)
                .unwrap()
                .is_empty());
        }
    }

    #[test]
    fn curve_interp_monotone_cubic_preserves_shape() {
        let maturities = [0.25, 1.0, 2.0, 5.0, 30.0];
        let targets: Vec<_> = (0..=4000).map(|i| 30.0 * i as f64 / 4000.0).collect();
        for (rates, rising) in [
            ([0.01, 0.01, 0.018, 0.022, 0.04], true),
            ([0.04, 0.022, 0.018, 0.018, -0.01], false),
        ] {
            let rows = curve_interp_value(&maturities, &rates, &targets, "monotone_cubic").unwrap();
            assert!(rows.windows(2).all(|w| if rising {
                w[0].1 <= w[1].1 + 1e-12
            } else {
                w[0].1 >= w[1].1 - 1e-12
            }));
        }
        // A non-monotone curve still must not overshoot inside any segment.
        let rates = [0.02, 0.05, 0.01, 0.01, 0.04];
        let rows = curve_interp_value(&maturities, &rates, &targets, "monotone_cubic").unwrap();
        for (t, rate) in rows {
            let right = maturities
                .partition_point(|&x| x < t)
                .clamp(1, maturities.len() - 1);
            let a = rates[right - 1];
            let b = rates[right];
            assert!(rate >= a.min(b) - 1e-12 && rate <= a.max(b) + 1e-12);
        }
        // Independent PCHIP benchmark for an uneven grid, computed from Hermite
        // slopes [7/6, 9/13, 1/6] at nodes [0, 1, 3], values [0, 1, 2].
        let rows = curve_interp_value(
            &[0.0, 1.0, 3.0],
            &[0.0, 1.0, 2.0],
            &[0.5, 2.0],
            "monotone_cubic",
        )
        .unwrap();
        assert_close(rows[0].1, 0.5 + (7.0 / 6.0 - 9.0 / 13.0) / 8.0, 1e-12);
        assert_close(rows[1].1, 1.5 + (9.0 / 13.0 - 1.0 / 6.0) / 4.0, 1e-12);
    }

    #[test]
    fn curve_interp_rejects_invalid_inputs() {
        let valid_t = [1.0, 2.0];
        let valid_rates = [0.02, 0.03];
        let target = [1.5];
        let err = |m: &[f64], r: &[f64], t: &[f64], method| {
            curve_interp_value(m, r, t, method).unwrap_err()
        };
        assert!(err(&valid_t, &valid_rates[..1], &target, "linear").contains("length"));
        assert!(err(&valid_t[..1], &valid_rates[..1], &target, "linear").contains("two points"));
        for invalid in [[-1.0, 2.0], [f64::NAN, 2.0], [1.0, f64::INFINITY]] {
            assert!(err(&invalid, &valid_rates, &target, "linear").contains("maturities"));
        }
        for invalid in [[1.0, 1.0], [-0.0, 0.0]] {
            assert!(err(&invalid, &valid_rates, &target, "linear").contains("distinct"));
        }
        for invalid in [[f64::NAN, 0.03], [0.02, f64::INFINITY]] {
            assert!(err(&valid_t, &invalid, &target, "linear").contains("rates"));
        }
        for invalid in [-1.0, f64::NAN, f64::INFINITY] {
            assert!(err(&valid_t, &valid_rates, &[invalid], "linear").contains("targets"));
        }
        assert!(err(&valid_t, &valid_rates, &target, "spline").contains("monotone_cubic"));
        assert!(err(
            &[1.0, 2.0, 3.0],
            &[-f64::MAX, f64::MAX, 0.0],
            &target,
            "monotone_cubic",
        )
        .contains("non-finite cubic slopes"));
    }
}

#[cfg(feature = "pg_test")]
#[pg_schema]
mod tests {
    use pgrx::prelude::*;

    fn assert_close(actual: f64, expected: f64, tolerance: f64) {
        assert!(
            (actual - expected).abs() < tolerance,
            "expected {expected}, got {actual}"
        );
    }

    #[pg_test]
    fn test_pgquant_ns_yield_and_fit() {
        let short = Spi::get_one::<f64>("SELECT pgquant_ns_yield(0, 0.04, 0.01, -0.02, 1.5)")
            .expect("query should succeed")
            .expect("value should not be null");
        assert_close(short, 0.05, 1e-12);

        let query = concat!(
            "SELECT beta0 FROM pgquant_ns_fit(",
            "ARRAY[0.25, 0.5, 1.0, 2.0, 5.0, 10.0, 30.0], ",
            "ARRAY(SELECT pgquant_ns_yield(t, 0.04, 0.01, -0.02, 1.5) ",
            "FROM unnest(ARRAY[0.25, 0.5, 1.0, 2.0, 5.0, 10.0, 30.0]) ",
            "WITH ORDINALITY AS u(t, ord) ORDER BY ord))"
        );
        let beta0 = Spi::get_one::<f64>(query)
            .expect("query should succeed")
            .expect("value should not be null");
        assert_close(beta0, 0.04, 1e-6);
    }

    #[pg_test]
    fn test_pgquant_nss_yield_and_fit() {
        let short =
            Spi::get_one::<f64>("SELECT pgquant_nss_yield(0, 0.04, 0.01, -0.02, 0.01, 1.5, 8.0)")
                .expect("query should succeed")
                .expect("value should not be null");
        assert_close(short, 0.05, 1e-12);

        let nss_rmse = Spi::get_one::<f64>(concat!(
            "SELECT rmse FROM pgquant_nss_fit(",
            "ARRAY[0.25, 0.5, 1.0, 2.0, 3.0, 5.0, 7.0, 10.0, 15.0, 20.0, 30.0], ",
            "ARRAY(SELECT pgquant_nss_yield(t, 0.04, 0.01, -0.02, 0.015, 1.5, 8.0) ",
            "FROM unnest(ARRAY[0.25, 0.5, 1.0, 2.0, 3.0, 5.0, 7.0, 10.0, 15.0, 20.0, 30.0]) ",
            "WITH ORDINALITY AS u(t, ord) ORDER BY ord))"
        ))
        .expect("query should succeed")
        .expect("value should not be null");

        let ns_rmse = Spi::get_one::<f64>(concat!(
            "SELECT rmse FROM pgquant_ns_fit(",
            "ARRAY[0.25, 0.5, 1.0, 2.0, 3.0, 5.0, 7.0, 10.0, 15.0, 20.0, 30.0], ",
            "ARRAY(SELECT pgquant_nss_yield(t, 0.04, 0.01, -0.02, 0.015, 1.5, 8.0) ",
            "FROM unnest(ARRAY[0.25, 0.5, 1.0, 2.0, 3.0, 5.0, 7.0, 10.0, 15.0, 20.0, 30.0]) ",
            "WITH ORDINALITY AS u(t, ord) ORDER BY ord))"
        ))
        .expect("query should succeed")
        .expect("value should not be null");

        assert!(
            nss_rmse < ns_rmse,
            "expected NSS rmse ({nss_rmse}) < NS rmse ({ns_rmse})"
        );
        assert!(
            nss_rmse < 1e-8,
            "expected near-zero NSS rmse, got {nss_rmse}"
        );
    }

    #[pg_test]
    fn test_curve_interp_sql_and_alias() {
        for function in ["pgquant_curve_interp", "pgq_curve_interp"] {
            let args = "ARRAY[5,1,2], ARRAY[0.04,0.02,0.03], ARRAY[3.5,2,0,20]";
            let query = format!(
                "SELECT array_agg(rate ORDER BY ord) FROM {function}({args}) WITH ORDINALITY AS x(target, rate, ord)"
            );
            let rates = Spi::get_one::<Vec<f64>>(&query).unwrap().unwrap();
            assert_eq!(rates.len(), 4);
            for (actual, expected) in rates.into_iter().zip([0.035, 0.03, 0.02, 0.04]) {
                assert_close(actual, expected, 1e-12);
            }
            let query = format!(
                "SELECT array_agg(target ORDER BY ord) FROM {function}({args}, 'monotone_cubic') WITH ORDINALITY AS x(target, rate, ord)"
            );
            assert_eq!(
                Spi::get_one::<Vec<f64>>(&query).unwrap(),
                Some(vec![3.5, 2.0, 0.0, 20.0])
            );
            let query = format!(
                "SELECT count(*) FROM {function}(ARRAY[1,2,5], ARRAY[0.02,0.03,0.04], ARRAY[5,1,2], 'monotone_cubic') WHERE (target = 1 AND rate = 0.02::float8) OR (target = 2 AND rate = 0.03::float8) OR (target = 5 AND rate = 0.04::float8)"
            );
            assert_eq!(Spi::get_one::<i64>(&query).unwrap(), Some(3));
        }
    }

    #[pg_test(error = "maturities and rates must have the same length")]
    fn test_curve_interp_sql_mismatched_lengths() {
        Spi::run("SELECT * FROM pgquant_curve_interp(ARRAY[1,2], ARRAY[0.02], ARRAY[1.5])")
            .unwrap();
    }

    #[pg_test(error = "maturities and rates must have at least two points")]
    fn test_curve_interp_sql_too_few_points() {
        Spi::run("SELECT * FROM pgquant_curve_interp(ARRAY[1], ARRAY[0.02], ARRAY[1.5])").unwrap();
    }

    #[pg_test(error = "maturities must be finite and non-negative")]
    fn test_curve_interp_sql_negative_maturity() {
        Spi::run("SELECT * FROM pgquant_curve_interp(ARRAY[-1,2], ARRAY[0.02,0.03], ARRAY[1.5])")
            .unwrap();
    }

    #[pg_test(error = "maturities must be finite and non-negative")]
    fn test_curve_interp_sql_nonfinite_maturity() {
        Spi::run("SELECT * FROM pgquant_curve_interp(ARRAY[1.0,'Infinity'::float8], ARRAY[0.02,0.03], ARRAY[1.5])").unwrap();
    }

    #[pg_test(error = "rates must be finite")]
    fn test_curve_interp_sql_nonfinite_rate() {
        Spi::run(
            "SELECT * FROM pgquant_curve_interp(ARRAY[1,2], ARRAY[0.02,'NaN'::float8], ARRAY[1.5])",
        )
        .unwrap();
    }

    #[pg_test(error = "targets must be finite and non-negative")]
    fn test_curve_interp_sql_negative_target() {
        Spi::run("SELECT * FROM pgquant_curve_interp(ARRAY[1,2], ARRAY[0.02,0.03], ARRAY[-1.5])")
            .unwrap();
    }

    #[pg_test(error = "targets must be finite and non-negative")]
    fn test_curve_interp_sql_nonfinite_target() {
        Spi::run("SELECT * FROM pgquant_curve_interp(ARRAY[1,2], ARRAY[0.02,0.03], ARRAY['Infinity'::float8])").unwrap();
    }

    #[pg_test(error = "maturities must be distinct")]
    fn test_curve_interp_sql_duplicate_maturity() {
        Spi::run("SELECT * FROM pgquant_curve_interp(ARRAY[1,1], ARRAY[0.02,0.03], ARRAY[1.5])")
            .unwrap();
    }

    #[pg_test(error = "rates and maturities produce non-finite cubic slopes")]
    fn test_curve_interp_sql_nonfinite_cubic_slope() {
        Spi::run("SELECT * FROM pgquant_curve_interp(ARRAY[1,2,3], ARRAY[-1.7e308::float8,1.7e308::float8,0], ARRAY[1.5], 'monotone_cubic')").unwrap();
    }

    #[pg_test(error = "method must be 'linear' or 'monotone_cubic'")]
    fn test_curve_interp_sql_unknown_method() {
        Spi::run("SELECT * FROM pgquant_curve_interp(ARRAY[1,2], ARRAY[0.02,0.03], ARRAY[1.5], 'spline')").unwrap();
    }
}
