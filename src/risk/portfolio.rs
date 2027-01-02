use super::var_es::{compute_es_gaussian, compute_var_gaussian};
use pgrx::prelude::*;

/// Parametric risk of a portfolio, as returned by `pgquant_portfolio_var_es`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PortfolioRisk {
    pub mean: f64,
    pub volatility: f64,
    pub var: f64,
    pub es: f64,
}

fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

/// Largest difference between the two halves of the covariance matrix that counts as rounding,
/// relative to the product of the two volatilities (a difference in correlation).
const SYMMETRY_TOLERANCE: f64 = 1e-8;

fn validate_portfolio(weights: &[f64], cov_matrix: &[f64]) -> Result<(), String> {
    let n = weights.len();
    if n == 0 {
        return Err("Weights array cannot be empty.".to_string());
    }
    if cov_matrix.len() != n * n {
        return Err(format!(
            "Covariance matrix length must be N^2 ({}), got {}.",
            n * n,
            cov_matrix.len()
        ));
    }
    if weights.iter().any(|w| !w.is_finite()) {
        return Err("Weights must contain only finite values.".to_string());
    }
    if cov_matrix.iter().any(|v| !v.is_finite()) {
        return Err("Covariance matrix must contain only finite values.".to_string());
    }
    for i in 0..n {
        for j in (i + 1)..n {
            let gap = (cov_matrix[i * n + j] - cov_matrix[j * n + i]).abs();
            let scale = cov_matrix[i * n + i].abs().sqrt() * cov_matrix[j * n + j].abs().sqrt();
            if gap > SYMMETRY_TOLERANCE * scale {
                return Err("Covariance matrix must be symmetric.".to_string());
            }
        }
    }
    Ok(())
}

/// Pure-Rust core of `pgquant_portfolio_var_es`, free of Postgres calls so it can be unit tested.
///
/// `mean_returns` of `None` is a zero mean for every asset.
pub fn compute_portfolio_var_es(
    weights: &[f64],
    cov_matrix: &[f64],
    confidence: f64,
    mean_returns: Option<&[f64]>,
) -> Result<PortfolioRisk, String> {
    validate_portfolio(weights, cov_matrix)?;
    let n = weights.len();
    let mean = match mean_returns {
        None => 0.0,
        Some(means) => {
            if means.len() != n {
                return Err(format!(
                    "Mean returns length must match the weights ({}), got {}.",
                    n,
                    means.len()
                ));
            }
            if means.iter().any(|m| !m.is_finite()) {
                return Err("Mean returns must contain only finite values.".to_string());
            }
            dot(weights, means)
        }
    };

    let variance: f64 = weights
        .iter()
        .zip(cov_matrix.chunks_exact(n))
        .map(|(w, row)| w * dot(row, weights))
        .sum();
    if variance <= 0.0 {
        return Err(format!(
            "Portfolio variance is non-positive ({variance:.2e}). Check covariance matrix is valid PSD."
        ));
    }

    let volatility = variance.sqrt();
    Ok(PortfolioRisk {
        mean,
        volatility,
        var: compute_var_gaussian(mean, volatility, confidence)?,
        es: compute_es_gaussian(mean, volatility, confidence)?,
    })
}

/// Computes the parametric (Gaussian) VaR and ES of a portfolio from its weights and a
/// covariance matrix.
///
/// With `μ_p = w'μ` and `σ_p = sqrt(w'Σw)`, the VaR and ES are exactly those of
/// [`pgquant_var_gaussian`](super::var_es::pgquant_var_gaussian) and
/// [`pgquant_es_gaussian`](super::var_es::pgquant_es_gaussian) for that mean and standard
/// deviation: loss magnitudes, positive for a loss.
///
/// - `weights`: one weight per asset. They do not have to sum to 1, so long-short and partly
///   invested portfolios work, and amounts of money give a VaR and ES in money.
/// - `cov_matrix`: flattened N×N covariance matrix, in the asset order of `weights`.
/// - `mean_returns`: one mean per asset. NULL, the default, is a zero mean.
///
/// Raises an error for empty, non-finite or mismatched inputs, a matrix that is
/// asymmetric beyond rounding, a non-positive portfolio variance, and a `confidence` outside of (0, 1).
#[pg_extern]
#[allow(clippy::type_complexity)]
pub fn pgquant_portfolio_var_es(
    weights: Option<Vec<f64>>,
    cov_matrix: Option<Vec<f64>>,
    confidence: default!(f64, 0.95),
    mean_returns: default!(Option<Vec<f64>>, "NULL"),
) -> TableIterator<
    'static,
    (
        name!(portfolio_mean, f64),
        name!(portfolio_volatility, f64),
        name!(var, f64),
        name!(es, f64),
    ),
> {
    let weights = weights.unwrap_or_else(|| pgrx::error!("Weights array cannot be NULL."));
    let cov_matrix =
        cov_matrix.unwrap_or_else(|| pgrx::error!("Covariance matrix cannot be NULL."));
    let risk = compute_portfolio_var_es(&weights, &cov_matrix, confidence, mean_returns.as_deref())
        .unwrap_or_else(|e| pgrx::error!("{}", e));
    TableIterator::once((risk.mean, risk.volatility, risk.var, risk.es))
}

const MAX_MC_PATHS: i32 = 1_000_000;

fn compute_mc_portfolio_var_es(
    weights: &[f64],
    cov_matrix: &[f64],
    confidence: f64,
    dof: f64,
    paths: i32,
    seed: i64,
    mut check_interrupts: impl FnMut(),
) -> Result<(f64, f64), String> {
    use nalgebra::{DMatrix, DVector};
    use rand::{distributions::Distribution, rngs::StdRng, SeedableRng};
    use statrs::distribution::StudentsT;

    validate_portfolio(weights, cov_matrix)?;
    if !(confidence > 0.0 && confidence < 1.0) {
        return Err("Confidence must be strictly between 0 and 1.".into());
    }
    if !dof.is_finite() || dof <= 2.0 {
        return Err("dof must be finite and greater than 2.".into());
    }
    if paths < 1000 {
        return Err("paths must be at least 1000.".into());
    }
    if paths > MAX_MC_PATHS {
        return Err(format!("paths must be at most {MAX_MC_PATHS}."));
    }
    let n = weights.len();
    let factor = DMatrix::from_row_slice(n, n, cov_matrix)
        .cholesky()
        .ok_or("Covariance matrix must be positive definite (Cholesky failed).")?;
    // w' L z = (L' w)' z. Project once to keep each path linear in the asset count.
    let exposure = factor.l().tr_mul(&DVector::from_column_slice(weights));
    // A standard Student-t has variance dof / (dof - 2).
    let innovation =
        StudentsT::new(0.0, ((dof - 2.0) / dof).sqrt(), dof).map_err(|e| e.to_string())?;
    let mut rng = StdRng::seed_from_u64(seed as u64);
    let mut returns = Vec::new();
    returns
        .try_reserve_exact(paths as usize)
        .map_err(|e| e.to_string())?;
    for path in 0..paths {
        if path % 1024 == 0 {
            check_interrupts();
        }
        returns.push(
            exposure
                .iter()
                .map(|w| w * innovation.sample(&mut rng))
                .sum(),
        );
    }
    super::var_es::compute_var_es_historical(returns, confidence).map_err(String::from)
}

/// Seeded Monte Carlo loss VaR and ES with independent unit-variance Student-t
/// innovations correlated by the Cholesky factor of the asset covariance.
///
/// `paths` must be between 1,000 and 1,000,000, inclusive.
#[pg_extern]
pub fn pgquant_mc_portfolio_var_es(
    weights: Vec<f64>,
    cov_matrix: Vec<f64>,
    confidence: default!(f64, 0.95),
    dof: default!(f64, 5.0),
    paths: default!(i32, 10000),
    seed: default!(i64, 42),
) -> TableIterator<'static, (name!(var, f64), name!(es, f64), name!(paths_used, i32))> {
    let (var, es) =
        compute_mc_portfolio_var_es(&weights, &cov_matrix, confidence, dof, paths, seed, || {
            pgrx::check_for_interrupts!();
        })
        .unwrap_or_else(|message| error!("{message}"));
    TableIterator::once((var, es, paths))
}

#[cfg(test)]
mod unit_tests {
    use super::*;

    const WEIGHTS: [f64; 2] = [0.6, 0.4];
    const COV: [f64; 4] = [0.04, 0.015, 0.015, 0.09];

    #[test]
    fn mc_portfolio_gaussian_limit_and_seed() {
        let diagonal = [0.04, 0.0, 0.0, 0.09];
        let paths = 100_000;
        let simulate = |seed| {
            compute_mc_portfolio_var_es(&WEIGHTS, &diagonal, 0.95, 1e6, paths, seed, || {}).unwrap()
        };
        let first = simulate(42);
        let repeat = simulate(42);
        let second = simulate(43);
        assert_eq!(first.0.to_bits(), repeat.0.to_bits());
        assert_eq!(first.1.to_bits(), repeat.1.to_bits());
        assert_ne!(first, second);
        let risk = compute_portfolio_var_es(&WEIGHTS, &diagonal, 0.95, None).unwrap();
        // Normal quantile SE and ES influence-function SE, using
        // E[(Z-z)_+^2] = (1+z^2) p - z phi(z) for upper tail probability p.
        let p = 0.05;
        let z = risk.var / risk.volatility;
        let phi = (-0.5 * z * z).exp() / (2.0 * std::f64::consts::PI).sqrt();
        let scale = risk.volatility / (paths as f64).sqrt();
        let var_se = scale * (p * (1.0_f64 - p)).sqrt() / phi;
        let es_se = scale * ((1.0 + z * z) * p - z * phi - (phi - z * p).powi(2)).sqrt() / p;
        for (var, es) in [first, second] {
            assert!(es >= var);
            assert!((var - risk.var).abs() < 3.0 * var_se);
            assert!((es - risk.es).abs() < 3.0 * es_se);
        }
        assert!((first.0 - second.0).abs() < 3.0 * var_se);
        assert!((first.1 - second.1).abs() < 3.0 * es_se);
    }

    #[test]
    fn mc_portfolio_student_tail_and_correlation() {
        // For t(5) scaled to unit variance, the 99% quantile is 2.60646.
        let (var, es) =
            compute_mc_portfolio_var_es(&[1.0], &[1.0], 0.99, 5.0, 100_000, -1, || {}).unwrap();
        assert!((var - 2.60646).abs() < 0.12);
        assert!(es >= var);
        let hedge = [1.0, -1.0];
        let analytic = compute_portfolio_var_es(&hedge, &COV, 0.95, None).unwrap();
        let (var, es) =
            compute_mc_portfolio_var_es(&hedge, &COV, 0.95, 1e6, 100_000, 42, || {}).unwrap();
        assert!((var - analytic.var).abs() < 0.01);
        assert!((es - analytic.es).abs() < 0.01);
    }

    #[test]
    fn mc_portfolio_accepts_max_paths() {
        let (var, es) =
            compute_mc_portfolio_var_es(&[1.0], &[0.04], 0.95, 5.0, 1_000_000, 42, || {}).unwrap();

        assert!(var.is_finite() && es.is_finite());
        assert!(es >= var);
    }

    #[test]
    fn mc_portfolio_rejects_paths_above_limit() {
        let result = compute_mc_portfolio_var_es(&[1.0], &[0.04], 0.95, 5.0, 1_000_001, 42, || {
            panic!("Over-limit paths reached sampling")
        });

        assert_eq!(result.unwrap_err(), "paths must be at most 1000000.");
    }

    #[test]
    fn mc_portfolio_validation() {
        let error = |w: &[f64], c: &[f64], conf, dof, paths| {
            compute_mc_portfolio_var_es(w, c, conf, dof, paths, 42, || {}).unwrap_err()
        };
        for (w, c, message) in [
            (&[][..], &[][..], "empty"),
            (&WEIGHTS, &[1.0], "length"),
            (&[f64::NAN, 1.0], &COV, "finite"),
            (&[1.0], &[f64::INFINITY], "finite"),
            (&WEIGHTS, &[1.0, 0.0, 0.5, 1.0], "symmetric"),
            (&WEIGHTS, &[1.0; 4], "positive definite"),
            (&WEIGHTS, &[1.0, 2.0, 2.0, 1.0], "positive definite"),
        ] {
            assert!(error(w, c, 0.95, 5.0, 1000).contains(message));
        }
        for conf in [0.0, 1.0, f64::NAN] {
            assert!(error(&WEIGHTS, &COV, conf, 5.0, 1000).contains("Confidence"));
        }
        for dof in [1.0, 2.0, f64::NAN, f64::INFINITY] {
            assert!(error(&WEIGHTS, &COV, 0.95, dof, 1000).contains("dof"));
        }
        for paths in [-1, 0, 999] {
            assert_eq!(
                error(&WEIGHTS, &COV, 0.95, 5.0, paths),
                "paths must be at least 1000."
            );
        }
    }

    #[test]
    fn test_portfolio_var_es_two_assets_by_hand() {
        // w'Σw = 0.36 * 0.04 + 2 * 0.24 * 0.015 + 0.16 * 0.09 = 0.036
        let risk = compute_portfolio_var_es(&WEIGHTS, &COV, 0.95, None).unwrap();
        let vol = 0.036_f64.sqrt();
        assert_eq!(risk.mean, 0.0);
        assert!((risk.volatility - vol).abs() < 1e-15);
        // z(0.95) = 1.6448536269514722, φ(z) / 0.05 = 2.0627128075074257
        assert!((risk.var - 1.644_853_626_951_472_2 * vol).abs() < 1e-9);
        assert!((risk.es - 2.062_712_807_507_425_7 * vol).abs() < 1e-9);
    }

    #[test]
    fn test_portfolio_var_es_with_means() {
        // w'μ = 0.6 * 0.01 + 0.4 * 0.02 = 0.014, which lowers both losses.
        let zero = compute_portfolio_var_es(&WEIGHTS, &COV, 0.99, None).unwrap();
        let risk = compute_portfolio_var_es(&WEIGHTS, &COV, 0.99, Some(&[0.01, 0.02])).unwrap();
        assert!((risk.mean - 0.014).abs() < 1e-15);
        assert_eq!(risk.volatility, zero.volatility);
        assert!((risk.var - (zero.var - 0.014)).abs() < 1e-9);
        assert!((risk.es - (zero.es - 0.014)).abs() < 1e-9);
    }

    #[test]
    fn test_portfolio_var_es_scales_with_the_weights() {
        let unit = compute_portfolio_var_es(&WEIGHTS, &COV, 0.95, None).unwrap();
        let money = compute_portfolio_var_es(&[600.0, 400.0], &COV, 0.95, None).unwrap();
        assert!((money.var / unit.var - 1000.0).abs() < 1e-6);
        assert!((money.es / unit.es - 1000.0).abs() < 1e-6);
    }

    #[test]
    fn test_portfolio_var_es_long_short_hedge() {
        // Equal and opposite weights: w'Σw = 0.04 - 2 * 0.015 + 0.09 = 0.1
        let risk = compute_portfolio_var_es(&[1.0, -1.0], &COV, 0.95, None).unwrap();
        assert!((risk.volatility - 0.1_f64.sqrt()).abs() < 1e-15);
    }

    #[test]
    fn test_portfolio_var_es_symmetry_tolerance_is_relative() {
        // Rounding around a zero covariance passes and a real gap fails, at any scale.
        for scale in [1e-12, 1.0, 1e12] {
            let with_gap = |gap: f64| [0.04, gap, -gap, 0.09].map(|v| v * scale);
            assert!(compute_portfolio_var_es(&WEIGHTS, &with_gap(1e-17), 0.95, None).is_ok());
            let err = compute_portfolio_var_es(&WEIGHTS, &with_gap(1e-6), 0.95, None).unwrap_err();
            assert!(err.contains("symmetric"));
        }
    }

    #[test]
    fn test_portfolio_var_es_validation() {
        let err = |w: &[f64], c: &[f64], conf: f64, m: Option<&[f64]>| {
            compute_portfolio_var_es(w, c, conf, m).unwrap_err()
        };
        assert!(err(&[], &[], 0.95, None).contains("empty"));
        assert!(err(&WEIGHTS, &COV[..3], 0.95, None).contains("N^2 (4), got 3"));
        assert!(err(&[f64::NAN, 1.0], &COV, 0.95, None).contains("Weights must"));
        let inf = [0.04, 0.0, 0.0, f64::INFINITY];
        assert!(err(&WEIGHTS, &inf, 0.95, None).contains("finite"));
        let skew = [0.04, 0.015, 0.016, 0.09];
        assert!(err(&WEIGHTS, &skew, 0.95, None).contains("symmetric"));
        assert!(err(&WEIGHTS, &[0.0; 4], 0.95, None).contains("non-positive"));
        assert!(err(&WEIGHTS, &[-0.04, 0.0, 0.0, 0.01], 0.95, None).contains("non-positive"));
        assert!(err(&WEIGHTS, &COV, 0.95, Some(&[0.01])).contains("(2), got 1"));
        assert!(err(&WEIGHTS, &COV, 0.95, Some(&[0.01, f64::NAN])).contains("Mean returns"));
        for confidence in [0.0, 1.0, -0.5, f64::NAN] {
            assert!(err(&WEIGHTS, &COV, confidence, None).contains("Confidence"));
        }
    }
}

#[cfg(feature = "pg_test")]
#[pg_schema]
mod tests {
    use super::*;

    #[pg_test]
    fn test_mc_portfolio_sql_defaults_and_alias() {
        let query = "SELECT a.paths_used = 10000 AND a.es >= a.var AND
                     a.var = b.var AND a.es = b.es AND a.paths_used = b.paths_used
                     FROM pgquant_mc_portfolio_var_es(ARRAY[1.0], ARRAY[0.04]) a
                     CROSS JOIN pgq_mc_portfolio_var_es(ARRAY[1.0], ARRAY[0.04], 0.95, 5, 10000, 42) b";
        assert_eq!(Spi::get_one::<bool>(query).unwrap(), Some(true));
    }

    #[pg_test(error = "paths must be at most 1000000.")]
    fn test_mc_portfolio_sql_paths_above_limit() {
        let _ = Spi::get_one::<i32>(
            "SELECT paths_used FROM pgquant_mc_portfolio_var_es(
                ARRAY[1.0], ARRAY[0.04], 0.95, 5.0, 1000001, 42
            )",
        );
    }

    #[pg_test(error = "Covariance matrix must be positive definite (Cholesky failed).")]
    fn test_mc_portfolio_singular_covariance() {
        let _ = pgquant_mc_portfolio_var_es(vec![0.5, 0.5], vec![1.0; 4], 0.95, 5.0, 1000, 42);
    }

    #[pg_test]
    fn test_pg_portfolio_var_es_matches_gaussian_functions() {
        for f in ["pgquant_portfolio_var_es", "pgq_portfolio_var_es"] {
            let ok = Spi::get_one::<bool>(&format!(
                "SELECT portfolio_mean = 0
                    AND abs(portfolio_volatility - sqrt(0.036)) < 1e-15
                    AND var = pgquant_var_gaussian(0, portfolio_volatility, 0.95)
                    AND es = pgquant_es_gaussian(0, portfolio_volatility, 0.95)
                 FROM {f}(ARRAY[0.6, 0.4], ARRAY[0.04, 0.015, 0.015, 0.09])"
            ));
            assert_eq!(ok, Ok(Some(true)));
        }
    }

    #[pg_test]
    fn test_pg_portfolio_var_es_named_arguments() {
        let ok = Spi::get_one::<bool>(
            "SELECT abs(portfolio_mean - 0.014) < 1e-15
                AND var = pgquant_var_gaussian(portfolio_mean, portfolio_volatility, 0.99)
                AND es = pgquant_es_gaussian(portfolio_mean, portfolio_volatility, 0.99)
             FROM pgquant_portfolio_var_es(
                 weights => ARRAY[0.6, 0.4],
                 cov_matrix => ARRAY[0.04, 0.015, 0.015, 0.09],
                 confidence => 0.99,
                 mean_returns => ARRAY[0.01, 0.02])",
        );
        assert_eq!(ok, Ok(Some(true)));
    }

    #[pg_test(error = "Covariance matrix length must be N^2 (4), got 3.")]
    fn test_pg_portfolio_var_es_dimension_error() {
        let _ = pgquant_portfolio_var_es(
            Some(vec![0.6, 0.4]),
            Some(vec![0.04, 0.015, 0.09]),
            0.95,
            None,
        );
    }

    #[pg_test(error = "Weights array cannot be NULL.")]
    fn test_pg_portfolio_var_es_null_weights() {
        let _ = pgquant_portfolio_var_es(None, Some(vec![0.04]), 0.95, None);
    }

    #[pg_test(error = "Covariance matrix cannot be NULL.")]
    fn test_pg_portfolio_var_es_null_covariance() {
        let _ = pgquant_portfolio_var_es(Some(vec![1.0]), None, 0.95, None);
    }

    #[pg_test(error = "Weights array cannot be NULL.")]
    fn test_pg_portfolio_var_es_null_weights_through_sql() {
        let _ = Spi::get_one::<bool>(
            "SELECT count(*) > 0
             FROM pgquant_portfolio_var_es(NULL::float8[], ARRAY[0.04]::float8[], 0.95)",
        );
    }

    #[pg_test(error = "Covariance matrix cannot be NULL.")]
    fn test_pg_portfolio_var_es_null_covariance_through_sql() {
        let _ = Spi::get_one::<bool>(
            "SELECT count(*) > 0
             FROM pgquant_portfolio_var_es(ARRAY[1.0]::float8[], NULL::float8[], 0.95)",
        );
    }
}
