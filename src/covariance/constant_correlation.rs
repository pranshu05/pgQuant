use super::core::{fetch_and_align_returns, flatten_cov_matrix};
use nalgebra::DMatrix;
use pgrx::prelude::*;

/// Ledoit & Wolf (2004), Appendix B. Estimate intensity with divisor T,
/// then return the same T-1 covariance scale as pgquant_sample_cov.
/// Unlike the scaled-identity estimator, this follows Appendix B on the T
/// scale. The two normalization conventions agree asymptotically.
fn shrink_cc(mut x: DMatrix<f64>) -> Result<DMatrix<f64>, &'static str> {
    let (rows, n) = x.shape();
    if rows < 3 || n < 2 {
        return Err("Need at least 2 symbols and 3 overlapping dates");
    }
    let t = rows as f64;
    for mut col in x.column_iter_mut() {
        // Shift first so repeated decimals center to exactly zero.
        let origin = col[0];
        col.add_scalar_mut(-origin);
        let mean = col.sum() / t;
        col.add_scalar_mut(-mean);
    }
    let mut s = x.tr_mul(&x) / t;
    let sd = s.diagonal().map(f64::sqrt);
    if sd.iter().any(|v| !v.is_finite() || *v <= 0.0) {
        return Err("Constant correlation requires positive finite variance for every symbol");
    }
    let mut r = 0.0;
    for i in 0..n {
        for j in 0..i {
            r += s[(i, j)] / (sd[i] * sd[j]);
        }
    }
    r /= (n * (n - 1) / 2) as f64;

    // Diagonal contributions cancel in pi - rho. Count each pair once
    // in both numerator and denominator. rho accounts for estimated scales.
    let mut noise = 0.0;
    let mut distance = 0.0;
    for i in 0..n {
        #[cfg(not(test))]
        pgrx::check_for_interrupts!();
        for j in 0..i {
            distance += (s[(i, j)] - r * sd[i] * sd[j]).powi(2);
            for k in 0..rows {
                let a = x[(k, i)];
                let b = x[(k, j)];
                let residual = a * b - s[(i, j)];
                let target_change = 0.5
                    * r
                    * ((a * a - s[(i, i)]) * sd[j] / sd[i] + (b * b - s[(j, j)]) * sd[i] / sd[j]);
                noise += residual * (residual - target_change);
            }
        }
    }
    if distance > 0.0 && n > 2 {
        let weight = (noise / (t * t * distance)).clamp(0.0, 1.0);
        for i in 0..n {
            for j in 0..i {
                let value = (1.0 - weight) * s[(i, j)] + weight * r * sd[i] * sd[j];
                s[(i, j)] = value;
                s[(j, i)] = value;
            }
        }
    }
    Ok(s * (t / (t - 1.0)))
}

/// Shrink pairwise sample correlations toward their mean.
#[pg_extern]
pub fn pgquant_shrinkage_cov_cc(
    query: &str,
) -> Result<
    TableIterator<
        'static,
        (
            name!(symbol1, String),
            name!(symbol2, String),
            name!(covariance, f64),
        ),
    >,
    pgrx::spi::Error,
> {
    let Some((symbols, x)) = fetch_and_align_returns(query, 3, "pgquant_shrinkage_cov_cc")? else {
        return Ok(TableIterator::new(std::iter::empty()));
    };
    let cov = shrink_cc(x).unwrap_or_else(|e| pgrx::error!("{}", e));
    Ok(TableIterator::new(flatten_cov_matrix(symbols, cov)))
}

#[cfg(test)]
mod unit_tests {
    use super::*;

    #[test]
    fn unequal_variances_include_target_covariance() {
        // Appendix B, one triangle: pi=65/36, rho=161/432,
        // gamma=29/60. This gives an interior weight of 0.49409323116.
        let x = DMatrix::from_column_slice(
            6,
            3,
            &[
                1., -1., 1., -1., 0., 0., 2., -2., 1., -1., 0., 0., 1., 0., -1., 0., 1., -1.,
            ],
        );
        let cov = shrink_cc(x).unwrap();
        assert!((cov[(0, 1)] - 0.8376649638143892).abs() < 1e-12);
        assert!((cov[(0, 2)] - 0.14582959878149837).abs() < 1e-12);
        assert!((cov[(1, 2)] - 0.33175819497658576).abs() < 1e-12);
    }

    #[test]
    fn three_asset_reference() {
        // A=B, C orthogonal. Correlations (1,0,0), mean 1/3.
        // Per triangle pi-rho=2, gamma=2/3, weight=3/4.
        // Resulting correlations (1/2,1/4,1/4), sample variances 4/3.
        let x = DMatrix::from_row_slice(
            4,
            3,
            &[1., 1., 1., -1., -1., 1., 1., 1., -1., -1., -1., -1.],
        );
        let expected = DMatrix::from_row_slice(3, 3, &[4., 2., 1., 2., 4., 1., 1., 1., 4.]) / 3.0;
        assert!((shrink_cc(x).unwrap() - expected).norm() < 1e-12);
    }

    #[test]
    fn constant_decimal_column_is_rejected() {
        let x = DMatrix::from_fn(100, 2, |i, j| if j == 0 { i as f64 } else { 0.1 });
        assert_eq!(
            shrink_cc(x).unwrap_err(),
            "Constant correlation requires positive finite variance for every symbol"
        );
    }

    #[test]
    fn small_nonzero_variance_is_preserved() {
        let x =
            DMatrix::from_column_slice(3, 2, &[0.001, 0.001 - 1e-12, 0.001 + 1e-12, 0., -1., 1.]);
        let cov = shrink_cc(x).unwrap();
        assert!((cov[(0, 0)] / 1e-24 - 1.0).abs() < 1e-6);
    }

    #[test]
    fn two_assets_keep_sample_covariance() {
        let x = DMatrix::from_row_slice(3, 2, &[1., 4., 2., 2., 3., 0.]);
        assert_eq!(shrink_cc(x).unwrap()[(0, 1)], -2.0);
        assert!(shrink_cc(DMatrix::zeros(3, 2)).is_err());
    }
}

#[cfg(feature = "pg_test")]
#[pg_schema]
mod tests {

    #[pg_test(error = "pgquant_shrinkage_cov_cc: Returns must contain only finite values")]
    fn test_pgquant_shrinkage_cov_cc_rejects_negative_infinity() {
        let query = "
            SELECT s::text, DATE '2026-01-01' + i,
                CASE WHEN s = 'A' AND i = 1
                    THEN '-Infinity'::float8
                    ELSE (i * factor)::float8
                END
            FROM (VALUES ('A', 1), ('B', 2), ('C', -1))
                AS assets(s, factor)
            CROSS JOIN generate_series(0, 2) AS dates(i)
        ";
        let _ = super::pgquant_shrinkage_cov_cc(query).unwrap();
    }

    #[pg_test(error = "pgquant_shrinkage_cov_cc: Returns must contain only finite values")]
    fn test_pgquant_shrinkage_cov_cc_rejects_nan() {
        let query = "
            SELECT s::text, DATE '2026-01-01' + i,
                CASE WHEN s = 'A' AND i = 1
                    THEN 'NaN'::float8
                    ELSE (i * factor)::float8
                END
            FROM (VALUES ('A', 1), ('B', 2), ('C', -1))
                AS assets(s, factor)
            CROSS JOIN generate_series(0, 2) AS dates(i)
        ";

        let _ = super::pgquant_shrinkage_cov_cc(query).unwrap();
    }

    #[pg_test(error = "pgquant_shrinkage_cov_cc: duplicate symbol/date pair for A on 2026-01-01")]
    fn test_pgquant_shrinkage_cov_cc_rejects_duplicate_symbol_date() {
        let query = "SELECT s::text, DATE '2026-01-01' + i, r::float8
            FROM (VALUES
                (1, 'A', 0, 0.01),
                (2, 'B', 0, 0.02),
                (3, 'A', 1, 0.03),
                (4, 'B', 1, 0.04),
                (5, 'A', 2, 0.02),
                (6, 'B', 2, 0.01),
                (7, 'A', 0, 0.05)
            ) AS v(ord, s, i, r)
            ORDER BY ord";

        let _ = super::pgquant_shrinkage_cov_cc(query).unwrap();
    }

    use super::*;

    #[pg_test(error = "Constant correlation requires positive finite variance for every symbol")]
    fn cc_rejects_constant_decimal_returns() {
        let _ = pgquant_shrinkage_cov_cc(
            "SELECT s AS symbol, DATE '2026-01-01' + i AS date,
             CASE WHEN s = 'A' THEN 0.1::float8 ELSE i::float8 END AS ret
             FROM generate_series(1,100) AS g(i)
             CROSS JOIN (VALUES ('A'), ('B')) AS assets(s)
             ORDER BY date, symbol",
        )
        .unwrap();
    }

    #[pg_test]
    fn cc_returns_all_pairs() {
        let rows: Vec<_> = pgquant_shrinkage_cov_cc(
            "SELECT s AS symbol, DATE '2026-01-01' + i AS date,
             (i * factor)::float8 AS ret FROM generate_series(1,3) AS g(i)
             CROSS JOIN (VALUES ('A',1),('B',-2)) AS assets(s,factor)
             ORDER BY date, symbol",
        )
        .unwrap()
        .collect();
        assert_eq!(rows.len(), 4);
        assert_eq!(rows[1], ("A".to_string(), "B".to_string(), -2.0));
    }
}
