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

/// Pure-Rust core of `pgquant_portfolio_var_es`, free of Postgres calls so it can be unit tested.
///
/// `mean_returns` of `None` is a zero mean for every asset.
pub fn compute_portfolio_var_es(
    weights: &[f64],
    cov_matrix: &[f64],
    confidence: f64,
    mean_returns: Option<&[f64]>,
) -> Result<PortfolioRisk, String> {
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

#[cfg(test)]
mod unit_tests {
    use super::*;

    const WEIGHTS: [f64; 2] = [0.6, 0.4];
    const COV: [f64; 4] = [0.04, 0.015, 0.015, 0.09];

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
