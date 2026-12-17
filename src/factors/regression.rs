use nalgebra::{DMatrix, DVector};
use pgrx::prelude::*;
use statrs::distribution::{ContinuousCDF, StudentsT};

/// Per-term coefficient and inference result from an OLS factor regression.
#[derive(Debug, Clone, PartialEq)]
pub struct FactorRegressionTerm {
    pub term: String,
    pub estimate: f64,
    pub std_error: f64,
    pub t_stat: f64,
    pub p_value: f64,
}

/// Complete output of an OLS factor regression with intercept, shared by
/// [`pgquant_factor_regression`] and [`pgquant_factor_regression_stats`].
#[derive(Debug, Clone, PartialEq)]
pub struct FactorRegressionResult {
    pub terms: Vec<FactorRegressionTerm>,
    pub n_obs: i32,
    pub r_squared: f64,
    pub adj_r_squared: f64,
    pub residual_std_error: f64,
}

/// Standalone mathematical computation for OLS factor regression with an
/// intercept: `y = alpha + X * beta + eps`.
///
/// `factor_returns` is a row-major `T x K` matrix flattened into a 1D slice,
/// with row `t` aligned to `asset_returns[t]`, where `K = n_factors >= 1` and
/// `T > K + 1`.
pub fn compute_factor_regression(
    asset_returns: &[f64],
    factor_returns: &[f64],
    n_factors: i32,
) -> Result<FactorRegressionResult, &'static str> {
    if n_factors < 1 {
        return Err("Number of factors must be at least 1");
    }
    let k = n_factors as usize;
    let t = asset_returns.len();

    let expected_len = t
        .checked_mul(k)
        .ok_or("Factor matrix dimensions overflow")?;
    if factor_returns.len() != expected_len {
        return Err("Factor returns length must equal asset_returns.len() * n_factors");
    }
    if t <= k + 1 {
        return Err("Number of observations must be greater than n_factors + 1");
    }
    let n_obs = i32::try_from(t).map_err(|_| "Number of observations exceeds i32::MAX")?;

    if asset_returns.iter().any(|r| !r.is_finite()) {
        return Err("Asset returns array cannot contain NaN or infinite values");
    }
    if factor_returns.iter().any(|f| !f.is_finite()) {
        return Err("Factor returns array cannot contain NaN or infinite values");
    }

    let p = k + 1;
    let mut x = DMatrix::<f64>::zeros(t, p);
    for row in 0..t {
        x[(row, 0)] = 1.0;
        let row_offset = row * k;
        for col in 0..k {
            x[(row, col + 1)] = factor_returns[row_offset + col];
        }
    }
    let y = DVector::from_column_slice(asset_returns);

    // Solve via thin QR decomposition to avoid squaring the condition number
    // of X while obtaining (X'X)^-1 = R^-1 (R^-1)^T.
    let qr = x.clone().qr();
    let q = qr.q();
    let r = qr.r();

    for j in 0..p {
        let col_norm = x.column(j).norm();
        if col_norm == 0.0 || r[(j, j)].abs() <= 1e-12 * col_norm {
            return Err("Factor matrix is singular or collinear; regression is not identified");
        }
    }

    let qty = q.tr_mul(&y);
    let beta = r
        .solve_upper_triangular(&qty)
        .ok_or("Factor matrix is singular or collinear; regression is not identified")?;
    let r_inv = r
        .solve_upper_triangular(&DMatrix::identity(p, p))
        .ok_or("Factor matrix is singular or collinear; regression is not identified")?;
    let xtx_inv = &r_inv * r_inv.transpose();

    let residuals = &y - (&x * &beta);
    let rss = residuals.dot(&residuals);

    let y_mean = y.sum() / (t as f64);
    let tss: f64 = y
        .iter()
        .map(|&yi| {
            let d = yi - y_mean;
            d * d
        })
        .sum();

    let dof = (t - p) as f64;
    let sigma2 = (rss / dof).max(0.0);
    let residual_std_error = sigma2.sqrt();

    let (r_squared, adj_r_squared) = if tss == 0.0 {
        if rss <= 1e-24 {
            (1.0, 1.0)
        } else {
            (0.0, 0.0)
        }
    } else {
        let r2 = 1.0 - rss / tss;
        let adj = 1.0 - (1.0 - r2) * ((t - 1) as f64 / dof);
        (r2, adj)
    };

    let t_dist =
        StudentsT::new(0.0, 1.0, dof).map_err(|_| "Failed to initialize Student-t distribution")?;

    let mut terms = Vec::with_capacity(p);
    for j in 0..p {
        let term = if j == 0 {
            "intercept".to_string()
        } else {
            format!("factor_{}", j)
        };
        let estimate = beta[j];
        let std_error = (sigma2 * xtx_inv[(j, j)]).max(0.0).sqrt();
        let (t_stat, p_value) = if std_error == 0.0 {
            if estimate == 0.0 {
                (f64::NAN, f64::NAN)
            } else if estimate > 0.0 {
                (f64::INFINITY, 0.0)
            } else {
                (f64::NEG_INFINITY, 0.0)
            }
        } else {
            let t_val = estimate / std_error;
            let p_val = (2.0 * t_dist.sf(t_val.abs())).clamp(0.0, 1.0);
            (t_val, p_val)
        };

        terms.push(FactorRegressionTerm {
            term,
            estimate,
            std_error,
            t_stat,
            p_value,
        });
    }

    Ok(FactorRegressionResult {
        terms,
        n_obs,
        r_squared,
        adj_r_squared,
        residual_std_error,
    })
}

/// Runs an OLS factor regression with an intercept on `asset_returns` against
/// a flattened row-major `T x K` matrix `factor_returns` (`K = n_factors`),
/// returning per-term estimates, standard errors, t-statistics, and two-sided
/// p-values for `intercept` followed by `factor_1` .. `factor_K`.
#[allow(clippy::type_complexity)]
#[pg_extern]
pub fn pgquant_factor_regression(
    asset_returns: Vec<f64>,
    factor_returns: Vec<f64>,
    n_factors: i32,
) -> Result<
    TableIterator<
        'static,
        (
            name!(term, String),
            name!(estimate, f64),
            name!(std_error, f64),
            name!(t_stat, f64),
            name!(p_value, f64),
        ),
    >,
    pgrx::spi::Error,
> {
    let result = compute_factor_regression(&asset_returns, &factor_returns, n_factors)
        .unwrap_or_else(|e| pgrx::error!("{}", e));

    Ok(TableIterator::new(result.terms.into_iter().map(|row| {
        (
            row.term,
            row.estimate,
            row.std_error,
            row.t_stat,
            row.p_value,
        )
    })))
}

/// Returns goodness-of-fit summary statistics (`n_obs`, `r_squared`,
/// `adj_r_squared`, `residual_std_error`) for the same OLS factor regression
/// specification as [`pgquant_factor_regression`].
#[allow(clippy::type_complexity)]
#[pg_extern]
pub fn pgquant_factor_regression_stats(
    asset_returns: Vec<f64>,
    factor_returns: Vec<f64>,
    n_factors: i32,
) -> Result<
    TableIterator<
        'static,
        (
            name!(n_obs, i32),
            name!(r_squared, f64),
            name!(adj_r_squared, f64),
            name!(residual_std_error, f64),
        ),
    >,
    pgrx::spi::Error,
> {
    let result = compute_factor_regression(&asset_returns, &factor_returns, n_factors)
        .unwrap_or_else(|e| pgrx::error!("{}", e));

    Ok(TableIterator::once((
        result.n_obs,
        result.r_squared,
        result.adj_r_squared,
        result.residual_std_error,
    )))
}

#[cfg(test)]
mod unit_tests {
    use super::*;

    #[test]
    fn test_exact_fit_two_factors() {
        // y = 2 + 3*x1 - x2
        let x1 = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0];
        let x2 = [2.0, 0.5, -1.0, 3.0, 1.5, -2.0];
        let mut factor_returns = Vec::with_capacity(x1.len() * 2);
        let mut asset_returns = Vec::with_capacity(x1.len());
        for (&a, &b) in x1.iter().zip(x2.iter()) {
            factor_returns.push(a);
            factor_returns.push(b);
            asset_returns.push(2.0 + 3.0 * a - b);
        }

        let res = compute_factor_regression(&asset_returns, &factor_returns, 2).unwrap();
        assert_eq!(res.n_obs, 6);
        assert_eq!(res.terms.len(), 3);
        assert_eq!(res.terms[0].term, "intercept");
        assert_eq!(res.terms[1].term, "factor_1");
        assert_eq!(res.terms[2].term, "factor_2");

        assert!((res.terms[0].estimate - 2.0).abs() < 1e-10);
        assert!((res.terms[1].estimate - 3.0).abs() < 1e-10);
        assert!((res.terms[2].estimate - (-1.0)).abs() < 1e-10);
        assert!((res.r_squared - 1.0).abs() < 1e-10);
        assert!((res.adj_r_squared - 1.0).abs() < 1e-10);
        assert!(res.residual_std_error < 1e-10);
    }

    #[test]
    fn test_noisy_dataset_matches_statsmodels() {
        // Reference output from Python statsmodels.api.OLS (0.14.6):
        //                             OLS Regression Results
        // ==============================================================================
        // Dep. Variable:                      y   R-squared:                       0.985
        // Model:                            OLS   Adj. R-squared:                  0.977
        // Method:                 Least Squares   F-statistic:                     127.6
        // No. Observations:                  10   AIC:                            -82.42
        // Df Residuals:                       6   BIC:                            -81.20
        // Df Model:                           3
        // ==============================================================================
        //                  coef    std err          t      P>|t|      [0.025      0.975]
        // ------------------------------------------------------------------------------
        // const          0.0003      0.001      0.231      0.825      -0.003       0.003
        // x1             1.0756      0.076     14.073      0.000       0.889       1.263
        // x2             0.4189      0.137      3.065      0.022       0.084       0.753
        // x3             0.2827      0.123      2.304      0.061      -0.017       0.583
        // ==============================================================================
        // Exact values printed by statsmodels:
        // intercept: est=0.0002653138564378, se=0.0011477932493744, t=0.2311512605448464, p=0.8248781025702849
        // factor_1:  est=1.0755628587730628, se=0.0764290949055617, t=14.0726886809540748, p=0.0000080353050465
        // factor_2:  est=0.4188660380979746, se=0.1366589234798852, t=3.0650471072942960, p=0.0220817038708538
        // factor_3:  est=0.2827224192547939, se=0.1226914922120898, t=2.3043359743809106, p=0.0607384141789713
        // r_squared=0.9845689331681347, adj_r_squared=0.9768533997522020, residual_std_error=0.0033989678657749

        let asset_returns = vec![
            0.021, -0.028, 0.035, -0.001, -0.008, 0.031, 0.014, -0.015, 0.030, -0.012,
        ];
        #[rustfmt::skip]
        let factor_returns = vec![
             0.015,  0.008, -0.004,
            -0.022, -0.011,  0.013,
             0.031,  0.005,  0.009,
             0.004, -0.014, -0.007,
            -0.018,  0.009,  0.016,
             0.027,  0.012, -0.010,
             0.009, -0.003,  0.005,
            -0.011, -0.007, -0.002,
             0.020,  0.016,  0.008,
            -0.006,  0.002, -0.012,
        ];

        let res = compute_factor_regression(&asset_returns, &factor_returns, 3).unwrap();
        assert_eq!(res.n_obs, 10);
        assert_eq!(res.terms.len(), 4);

        let expected = [
            (
                "intercept",
                0.0002653138564378,
                0.0011477932493744,
                0.2311512605448464,
                0.8248781025702849,
            ),
            (
                "factor_1",
                1.0755628587730628,
                0.0764290949055617,
                14.072_688_680_954_075,
                0.0000080353050465,
            ),
            (
                "factor_2",
                0.4188660380979746,
                0.1366589234798852,
                3.065_047_107_294_296,
                0.0220817038708538,
            ),
            (
                "factor_3",
                0.2827224192547939,
                0.1226914922120898,
                2.3043359743809106,
                0.0607384141789713,
            ),
        ];

        for (got, &(name, est, se, t, p)) in res.terms.iter().zip(expected.iter()) {
            assert_eq!(got.term, name);
            assert!((got.estimate - est).abs() < 1e-6, "{name} est");
            assert!((got.std_error - se).abs() < 1e-6, "{name} se");
            assert!((got.t_stat - t).abs() < 1e-6, "{name} t");
            assert!((got.p_value - p).abs() < 1e-6, "{name} p");
        }

        assert!((res.r_squared - 0.9845689331681347).abs() < 1e-6);
        assert!((res.adj_r_squared - 0.976_853_399_752_202).abs() < 1e-6);
        assert!((res.residual_std_error - 0.0033989678657749).abs() < 1e-6);
    }

    #[test]
    fn test_validation_errors() {
        assert_eq!(
            compute_factor_regression(&[0.01, 0.02, 0.03], &[0.01, 0.02, 0.03], 0).unwrap_err(),
            "Number of factors must be at least 1"
        );
        assert_eq!(
            compute_factor_regression(&[0.01, 0.02, 0.03], &[0.01, 0.02], 1).unwrap_err(),
            "Factor returns length must equal asset_returns.len() * n_factors"
        );
        // T == K + 1 (3 observations, 2 factors) is not identified.
        assert_eq!(
            compute_factor_regression(
                &[0.01, 0.02, 0.03],
                &[0.01, 0.02, 0.03, 0.04, 0.05, 0.06],
                2
            )
            .unwrap_err(),
            "Number of observations must be greater than n_factors + 1"
        );
        // Empty returns (T == 0 <= K + 1).
        assert_eq!(
            compute_factor_regression(&[], &[], 1).unwrap_err(),
            "Number of observations must be greater than n_factors + 1"
        );
        // NaN and Inf checks.
        assert_eq!(
            compute_factor_regression(&[0.01, f64::NAN, 0.03], &[0.01, 0.02, 0.03], 1).unwrap_err(),
            "Asset returns array cannot contain NaN or infinite values"
        );
        assert_eq!(
            compute_factor_regression(&[0.01, 0.02, 0.03], &[0.01, f64::INFINITY, 0.03], 1)
                .unwrap_err(),
            "Factor returns array cannot contain NaN or infinite values"
        );
        // Collinear / constant factor.
        assert_eq!(
            compute_factor_regression(&[0.01, 0.02, 0.03], &[0.05, 0.05, 0.05], 1).unwrap_err(),
            "Factor matrix is singular or collinear; regression is not identified"
        );
    }

    #[test]
    fn test_constant_asset_returns() {
        let res =
            compute_factor_regression(&[0.02; 5], &[0.01, -0.02, 0.03, 0.0, -0.01], 1).unwrap();
        assert!((res.terms[0].estimate - 0.02).abs() < 1e-12);
        assert!(res.terms[1].estimate.abs() < 1e-12);
        assert_eq!(res.r_squared, 1.0);
        assert_eq!(res.adj_r_squared, 1.0);
        assert!(res.residual_std_error < 1e-12);
    }
}

#[cfg(feature = "pg_test")]
#[pg_schema]
mod tests {
    use super::*;

    #[pg_test]
    fn test_pg_factor_regression_temp_table() {
        Spi::run(
            "CREATE TEMP TABLE portfolio_returns (date date, r double precision);
             CREATE TEMP TABLE factor_returns (date date, k int, factor_value double precision);",
        )
        .unwrap();

        Spi::run(
            "INSERT INTO portfolio_returns VALUES
                ('2026-01-01',  0.021), ('2026-01-02', -0.028),
                ('2026-01-03',  0.035), ('2026-01-04', -0.001),
                ('2026-01-05', -0.008), ('2026-01-06',  0.031),
                ('2026-01-07',  0.014), ('2026-01-08', -0.015),
                ('2026-01-09',  0.030), ('2026-01-10', -0.012);
             INSERT INTO factor_returns VALUES
                ('2026-01-01', 1,  0.015), ('2026-01-01', 2,  0.008), ('2026-01-01', 3, -0.004),
                ('2026-01-02', 1, -0.022), ('2026-01-02', 2, -0.011), ('2026-01-02', 3,  0.013),
                ('2026-01-03', 1,  0.031), ('2026-01-03', 2,  0.005), ('2026-01-03', 3,  0.009),
                ('2026-01-04', 1,  0.004), ('2026-01-04', 2, -0.014), ('2026-01-04', 3, -0.007),
                ('2026-01-05', 1, -0.018), ('2026-01-05', 2,  0.009), ('2026-01-05', 3,  0.016),
                ('2026-01-06', 1,  0.027), ('2026-01-06', 2,  0.012), ('2026-01-06', 3, -0.010),
                ('2026-01-07', 1,  0.009), ('2026-01-07', 2, -0.003), ('2026-01-07', 3,  0.005),
                ('2026-01-08', 1, -0.011), ('2026-01-08', 2, -0.007), ('2026-01-08', 3, -0.002),
                ('2026-01-09', 1,  0.020), ('2026-01-09', 2,  0.016), ('2026-01-09', 3,  0.008),
                ('2026-01-10', 1, -0.006), ('2026-01-10', 2,  0.002), ('2026-01-10', 3, -0.012);",
        )
        .unwrap();

        let reg_rows = Spi::connect(|client| {
            let table = client.select(
                "SELECT * FROM pgquant_factor_regression(
                    (SELECT array_agg(r ORDER BY date) FROM portfolio_returns),
                    (SELECT array_agg(f ORDER BY date, k)
                     FROM (SELECT date, k, factor_value AS f FROM factor_returns) t),
                    3
                 )",
                None,
                None,
            )?;
            let mut rows = Vec::new();
            for row in table {
                rows.push((
                    row.get::<String>(1)?.unwrap(),
                    row.get::<f64>(2)?.unwrap(),
                    row.get::<f64>(3)?.unwrap(),
                    row.get::<f64>(4)?.unwrap(),
                    row.get::<f64>(5)?.unwrap(),
                ));
            }
            Ok::<_, pgrx::spi::Error>(rows)
        })
        .unwrap();

        assert_eq!(reg_rows.len(), 4);
        assert_eq!(reg_rows[0].0, "intercept");
        assert!((reg_rows[0].1 - 0.0002653138564378).abs() < 1e-6);
        assert!((reg_rows[1].1 - 1.0755628587730628).abs() < 1e-6);
        assert!((reg_rows[1].2 - 0.0764290949055617).abs() < 1e-6);
        assert!((reg_rows[1].3 - 14.0726886809540748).abs() < 1e-6);
        assert!((reg_rows[1].4 - 0.0000080353050465).abs() < 1e-6);

        let stats_rows = Spi::connect(|client| {
            let table = client.select(
                "SELECT * FROM pgquant_factor_regression_stats(
                    (SELECT array_agg(r ORDER BY date) FROM portfolio_returns),
                    (SELECT array_agg(f ORDER BY date, k)
                     FROM (SELECT date, k, factor_value AS f FROM factor_returns) t),
                    3
                 )",
                None,
                None,
            )?;
            let mut rows = Vec::new();
            for row in table {
                rows.push((
                    row.get::<i32>(1)?.unwrap(),
                    row.get::<f64>(2)?.unwrap(),
                    row.get::<f64>(3)?.unwrap(),
                    row.get::<f64>(4)?.unwrap(),
                ));
            }
            Ok::<_, pgrx::spi::Error>(rows)
        })
        .unwrap();

        assert_eq!(stats_rows.len(), 1);
        assert_eq!(stats_rows[0].0, 10);
        assert!((stats_rows[0].1 - 0.9845689331681347).abs() < 1e-6);
        assert!((stats_rows[0].2 - 0.9768533997522020).abs() < 1e-6);
        assert!((stats_rows[0].3 - 0.0033989678657749).abs() < 1e-6);
    }

    #[pg_test]
    fn test_pg_factor_regression_on_construct_ff_factors() {
        let rows = Spi::connect(|client| {
            let table = client.select(
                "WITH ff AS (
                   SELECT date, smb_return, hml_return
                   FROM pgquant_construct_ff_factors($$
                     SELECT symbol, date::date, ret, size_bucket, btm_bucket, 1.0::double precision
                     FROM (VALUES
                       ('A', '2026-01-01',  0.02::double precision, 1, 1), ('B', '2026-01-01',  0.05, 1, 2),
                       ('C', '2026-01-01',  0.10, 1, 3), ('D', '2026-01-01',  0.01, 2, 1),
                       ('E', '2026-01-01',  0.04, 2, 2), ('F', '2026-01-01',  0.08, 2, 3),
                       ('A', '2026-01-02', -0.01, 1, 1), ('B', '2026-01-02',  0.01, 1, 2),
                       ('C', '2026-01-02',  0.03, 1, 3), ('D', '2026-01-02',  0.02, 2, 1),
                       ('E', '2026-01-02',  0.03, 2, 2), ('F', '2026-01-02',  0.04, 2, 3),
                       ('A', '2026-01-03',  0.03, 1, 1), ('B', '2026-01-03',  0.05, 1, 2),
                       ('C', '2026-01-03',  0.01, 1, 3), ('D', '2026-01-03', -0.02, 2, 1),
                       ('E', '2026-01-03',  0.00, 2, 2), ('F', '2026-01-03', -0.04, 2, 3),
                       ('A', '2026-01-04',  0.00, 1, 1), ('B', '2026-01-04',  0.02, 1, 2),
                       ('C', '2026-01-04',  0.04, 1, 3), ('D', '2026-01-04',  0.01, 2, 1),
                       ('E', '2026-01-04',  0.02, 2, 2), ('F', '2026-01-04',  0.06, 2, 3),
                       ('A', '2026-01-05', -0.03, 1, 1), ('B', '2026-01-05',  0.00, 1, 2),
                       ('C', '2026-01-05',  0.00, 1, 3), ('D', '2026-01-05', -0.01, 2, 1),
                       ('E', '2026-01-05', -0.02, 2, 2), ('F', '2026-01-05', -0.03, 2, 3)
                     ) AS panel(symbol, date, ret, size_bucket, btm_bucket)
                   $$)
                 ),
                 portfolio_returns(date, ret) AS (
                   VALUES
                     (DATE '2026-01-01', 0.045::double precision),
                     (DATE '2026-01-02', -0.002),
                     (DATE '2026-01-03', 0.038),
                     (DATE '2026-01-04', 0.018),
                     (DATE '2026-01-05', 0.009)
                 ),
                 aligned AS (
                   SELECT p.date, p.ret, ff.smb_return, ff.hml_return
                   FROM portfolio_returns p
                   JOIN ff ON ff.date = p.date
                 ),
                 asset_vec AS (
                   SELECT array_agg(ret ORDER BY date) AS asset_rets FROM aligned
                 ),
                 factor_vec AS (
                   SELECT array_agg(f.val ORDER BY a.date, f.k) AS factor_rets
                   FROM aligned a,
                   LATERAL (VALUES (1, a.smb_return), (2, a.hml_return)) AS f(k, val)
                 )
                 SELECT r.*
                 FROM asset_vec, factor_vec,
                 LATERAL pgquant_factor_regression(asset_vec.asset_rets, factor_vec.factor_rets, 2) r",
                None,
                None,
            )?;
            let mut out = Vec::new();
            for row in table {
                out.push((
                    row.get::<String>(1)?.unwrap(),
                    row.get::<f64>(2)?.unwrap(),
                    row.get::<f64>(3)?.unwrap(),
                    row.get::<f64>(4)?.unwrap(),
                    row.get::<f64>(5)?.unwrap(),
                ));
            }
            Ok::<_, pgrx::spi::Error>(out)
        })
        .unwrap();

        assert_eq!(rows.len(), 3);
        assert_eq!(rows[0].0, "intercept");
        assert!((rows[0].1 - 0.0023952287).abs() < 1e-6);
        assert!((rows[1].1 - 0.8495954624).abs() < 1e-6);
        assert!((rows[2].1 - 0.4385782716).abs() < 1e-6);
    }

    #[pg_test(error = "Factor returns length must equal asset_returns.len() * n_factors")]
    fn test_pg_factor_regression_length_mismatch_errors() {
        let _ = pgquant_factor_regression(vec![0.01, 0.02, 0.03], vec![0.01, 0.02], 1);
    }

    #[pg_test(error = "Number of observations must be greater than n_factors + 1")]
    fn test_pg_factor_regression_underidentified_errors() {
        let _ = pgquant_factor_regression_stats(
            vec![0.01, 0.02, 0.03],
            vec![0.01, 0.02, 0.03, 0.04, 0.05, 0.06],
            2,
        );
    }

    #[pg_test(error = "Asset returns array cannot contain NaN or infinite values")]
    fn test_pg_factor_regression_nan_errors() {
        let _ = pgquant_factor_regression(vec![0.01, f64::NAN, 0.03], vec![0.01, 0.02, 0.03], 1);
    }
}
