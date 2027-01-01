use nalgebra::DMatrix;

use pgrx::prelude::*;

use super::core::{
    fetch_and_align_returns_with_validation, flatten_cov_matrix, flatten_cov_matrix_1d,
    sample_covariance, CovInternalResult,
};

/// Oracle Approximating Shrinkage towards a scaled identity target.
///
/// For centered observations, the effective sample size is T - 1.
/// Retains the finite-dimensional correction terms from Chen et al.
pub fn compute_shrinkage_cov_oas_from_matrix(
    mut returns: DMatrix<f64>,
) -> Result<DMatrix<f64>, &'static str> {
    let t = returns.nrows();
    let p = returns.ncols();

    if p < 2 {
        return Err("Need at least 2 symbols to compute covariance");
    }

    if t < 3 {
        return Err("Need at least 3 overlapping dates to compute OAS shrinkage covariance");
    }

    let mut scale = 0.0_f64;
    let mut column_scales = Vec::with_capacity(p);

    for mut column in returns.column_iter_mut() {
        #[cfg(not(test))]
        pgrx::check_for_interrupts!();

        let origin = column[0];
        let mut column_scale = 0.0_f64;

        for value in column.iter_mut() {
            if !value.is_finite() {
                return Err("Returns must contain only finite values");
            }

            *value -= origin;

            if !value.is_finite() {
                return Err("OAS covariance exceeds the representable range");
            }

            column_scale = column_scale.max(value.abs());
        }

        scale = scale.max(column_scale);
        column_scales.push(column_scale);
    }

    if scale == 0.0 {
        return Ok(DMatrix::zeros(p, p));
    }

    // Use separate column scales when global normalization risks
    // underflow in the Gram matrix.
    let needs_local_scaling = column_scales
        .iter()
        .any(|&s| s > 0.0 && s / scale < f64::MIN_POSITIVE.sqrt());

    let (sample, local_sample) = if needs_local_scaling {
        for (mut column, &column_scale) in returns.column_iter_mut().zip(&column_scales) {
            if column_scale > 0.0 {
                for value in column.iter_mut() {
                    *value /= column_scale;
                }
            }
        }

        let local = sample_covariance(returns);

        let normalized = DMatrix::from_fn(p, p, |i, j| {
            local[(i, j)] * (column_scales[i] / scale) * (column_scales[j] / scale)
        });

        (normalized, Some(local))
    } else {
        returns /= scale;
        (sample_covariance(returns), None)
    };
    let assets = p as f64;
    let observations = (t - 1) as f64;

    let trace: f64 = (0..p).map(|i| sample[(i, i)]).sum();
    let mu = trace / assets;

    let mut trace_squared = 0.0;
    let mut distance_squared = 0.0;

    for i in 0..p {
        #[cfg(not(test))]
        pgrx::check_for_interrupts!();

        for j in i..p {
            let value = sample[(i, j)];
            let target = if i == j { mu } else { 0.0 };
            let multiplicity = if i == j { 1.0 } else { 2.0 };
            let difference = value - target;

            trace_squared += multiplicity * value * value;
            distance_squared += multiplicity * difference * difference;
        }
    }

    let correction = 2.0 / assets;

    let numerator = (1.0 - correction) * trace_squared + trace * trace;

    let denominator = (observations + 1.0 - correction) * distance_squared;

    let alpha = if denominator > 0.0 {
        (numerator / denominator).clamp(0.0, 1.0)
    } else {
        1.0
    };

    let mut covariance = DMatrix::zeros(p, p);

    for i in 0..p {
        #[cfg(not(test))]
        pgrx::check_for_interrupts!();

        for j in i..p {
            let target = if i == j { mu } else { 0.0 };

            let normalized = (1.0 - alpha) * sample[(i, j)] + alpha * target;

            let value = if let Some(local) = &local_sample {
                let large = column_scales[i].max(column_scales[j]);
                let small = column_scales[i].min(column_scales[j]);

                let sample_value = ((local[(i, j)] * large) * (1.0 - alpha)) * small;

                if i == j {
                    sample_value + ((alpha * mu) * scale) * scale
                } else {
                    sample_value
                }
            } else {
                (normalized * scale) * scale
            };

            if !value.is_finite() {
                return Err("OAS covariance exceeds the representable range");
            }

            covariance[(i, j)] = value;
            covariance[(j, i)] = value;
        }
    }

    Ok(covariance)
}

pub fn compute_shrinkage_cov_oas_internal(query: &str, function_name: &str) -> CovInternalResult {
    let (symbols, _, returns) =
        match fetch_and_align_returns_with_validation(query, 3, function_name)? {
            Some(result) => result,
            None => return Ok(None),
        };

    let covariance =
        compute_shrinkage_cov_oas_from_matrix(returns).unwrap_or_else(|e| pgrx::error!("{}", e));

    Ok(Some((symbols, covariance)))
}

/// Computes the Oracle Approximating Shrinkage covariance matrix.
#[pg_extern]
pub fn pgquant_shrinkage_cov_oas(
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
    match compute_shrinkage_cov_oas_internal(query, "pgquant_shrinkage_cov_oas")? {
        Some((symbols, covariance)) => {
            Ok(TableIterator::new(flatten_cov_matrix(symbols, covariance)))
        }
        None => Ok(TableIterator::new(vec![])),
    }
}

/// Computes OAS covariance as a compact row-major matrix.
#[pg_extern]
#[allow(clippy::type_complexity)]
pub fn pgquant_shrinkage_cov_oas_matrix(
    query: &str,
) -> Result<
    TableIterator<'static, (name!(symbols, Vec<String>), name!(cov_matrix, Vec<f64>))>,
    pgrx::spi::Error,
> {
    match compute_shrinkage_cov_oas_internal(query, "pgquant_shrinkage_cov_oas_matrix")? {
        Some((symbols, covariance)) => {
            let (symbols, flat) = flatten_cov_matrix_1d(symbols, covariance);
            Ok(TableIterator::new(std::iter::once((symbols, flat))))
        }
        None => Ok(TableIterator::new(std::iter::empty())),
    }
}

#[cfg(test)]
mod unit_tests {
    use super::*;

    fn rank_one() -> DMatrix<f64> {
        DMatrix::from_row_slice(5, 2, &[-2., -4., -1., -2., 0., 0., 1., 2., 2., 4.])
    }

    fn assert_relative(actual: f64, expected: f64) {
        if expected == 0.0 {
            assert_eq!(actual, 0.0);
        } else {
            assert!(
                ((actual - expected) / expected).abs() < 1e-12,
                "actual={actual}, expected={expected}"
            );
        }
    }

    #[test]
    fn oas_exact_partial_shrinkage() {
        let cov = compute_shrinkage_cov_oas_from_matrix(rank_one()).unwrap();

        assert_relative(cov[(0, 0)], 4.375);
        assert_relative(cov[(0, 1)], 2.5);
        assert_relative(cov[(1, 0)], 2.5);
        assert_relative(cov[(1, 1)], 8.125);
        assert_relative(cov.trace(), 12.5);
    }

    #[test]
    fn oas_exact_full_shrinkage() {
        let returns = DMatrix::from_row_slice(3, 2, &[-1., -2., 0., 0., 1., 2.]);

        let cov = compute_shrinkage_cov_oas_from_matrix(returns).unwrap();

        assert_relative(cov[(0, 0)], 2.5);
        assert_relative(cov[(1, 1)], 2.5);
        assert_eq!(cov[(0, 1)], 0.0);
    }

    #[test]
    fn oas_constant_decimal_returns() {
        let returns = DMatrix::from_fn(10, 2, |_, j| if j == 0 { 0.1 } else { 0.3 });

        assert_eq!(
            compute_shrinkage_cov_oas_from_matrix(returns).unwrap(),
            DMatrix::zeros(2, 2)
        );
    }

    #[test]
    fn oas_scaled_identity() {
        let returns = DMatrix::from_row_slice(4, 2, &[1., 1., 1., -1., -1., 1., -1., -1.]);

        let cov = compute_shrinkage_cov_oas_from_matrix(returns).unwrap();

        assert_relative(cov[(0, 0)], 4.0 / 3.0);
        assert_relative(cov[(1, 1)], 4.0 / 3.0);
        assert_eq!(cov[(0, 1)], 0.0);
    }

    #[test]
    fn oas_translation_invariance() {
        let x = rank_one();
        let mut translated = x.clone();

        translated.column_mut(0).add_scalar_mut(1e12);
        translated.column_mut(1).add_scalar_mut(-1e12);

        assert_eq!(
            compute_shrinkage_cov_oas_from_matrix(x).unwrap(),
            compute_shrinkage_cov_oas_from_matrix(translated).unwrap()
        );
    }

    #[test]
    fn oas_extreme_scales() {
        let baseline = compute_shrinkage_cov_oas_from_matrix(rank_one()).unwrap();

        for scale in [1e-100_f64, 1e100] {
            let cov = compute_shrinkage_cov_oas_from_matrix(rank_one() * scale).unwrap();

            for i in 0..2 {
                for j in 0..2 {
                    assert_relative(cov[(i, j)], baseline[(i, j)] * scale * scale);
                }
            }
        }
    }

    #[test]
    fn oas_extreme_mixed_scales_preserve_covariance() {
        let returns = DMatrix::from_fn(5, 2, |i, j| {
            let value = i as f64 - 2.0;

            if j == 0 {
                value * 1e150
            } else {
                value * 1e-180
            }
        });

        let covariance = compute_shrinkage_cov_oas_from_matrix(returns).unwrap();

        assert_relative(covariance[(0, 0)], 1.875e300);
        assert_relative(covariance[(1, 1)], 6.25e299);
        assert_relative(covariance[(0, 1)], 1.25e-30);
        assert_relative(covariance[(1, 0)], 1.25e-30);
    }

    #[test]
    fn oas_invalid_dimensions() {
        assert!(compute_shrinkage_cov_oas_from_matrix(DMatrix::zeros(2, 2)).is_err());

        assert!(compute_shrinkage_cov_oas_from_matrix(DMatrix::zeros(3, 1)).is_err());
    }

    #[test]
    fn oas_nonfinite_returns() {
        for invalid in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            let mut x = rank_one();
            x[(0, 0)] = invalid;

            assert!(compute_shrinkage_cov_oas_from_matrix(x).is_err());
        }
    }

    #[test]
    fn oas_unrepresentable_covariance() {
        assert!(compute_shrinkage_cov_oas_from_matrix(rank_one() * 1e200).is_err());
    }
}

#[cfg(feature = "pg_test")]
#[pg_schema]
mod tests {
    use super::*;

    const PANEL: &str = "
        SELECT s, DATE '2026-01-01' + i, r::float8
        FROM (VALUES
            ('B',4,4), ('A',0,-2),
            ('B',0,-4), ('A',3,1),
            ('B',2,0), ('A',1,-1),
            ('B',1,-2), ('A',4,2),
            ('B',3,2), ('A',2,0)
        ) AS v(s,i,r)";

    #[pg_test]
    fn pg_oas_public_functions_and_aliases() {
        let sql = format!(
            "WITH l AS (
                SELECT * FROM pgquant_shrinkage_cov_oas($panel${PANEL}$panel$)
             ), a AS (
                SELECT * FROM pgq_shrinkage_cov_oas($panel${PANEL}$panel$)
             ), m AS (
                SELECT * FROM pgquant_shrinkage_cov_oas_matrix($panel${PANEL}$panel$)
             ), am AS (
                SELECT * FROM pgq_shrinkage_cov_oas_matrix($panel${PANEL}$panel$)
             )
             SELECT
                (SELECT count(*) FROM l) = 4
                AND
                (SELECT array_agg(covariance ORDER BY symbol1,symbol2) FROM l)
                    = (SELECT cov_matrix FROM m)
                AND
                (SELECT array_agg(covariance ORDER BY symbol1,symbol2) FROM a)
                    = (SELECT cov_matrix FROM m)
                AND
                (SELECT cov_matrix FROM am) = (SELECT cov_matrix FROM m)
                AND
                (SELECT symbols FROM am) = (SELECT symbols FROM m)
                AND
                (SELECT symbols = ARRAY['A','B']::text[]
                    AND cardinality(cov_matrix) = 4
                    AND abs(cov_matrix[1] - 4.375) < 1e-12
                    AND abs(cov_matrix[2] - 2.5) < 1e-12
                    AND abs(cov_matrix[3] - 2.5) < 1e-12
                    AND abs(cov_matrix[4] - 8.125) < 1e-12
                 FROM m)"
        );

        assert_eq!(Spi::get_one::<bool>(&sql).unwrap(), Some(true));
    }

    #[pg_test]
    fn pg_oas_numeric_and_incomplete_panel() {
        let query = "
            SELECT s, DATE '2026-01-01' + i, r::numeric
            FROM (VALUES
                ('A',0,-2), ('B',0,-4),
                ('A',1,-1), ('B',1,-2),
                ('A',2,0), ('B',2,0),
                ('A',3,1), ('B',3,2),
                ('A',4,2), ('B',4,4),
                ('B',5,9999)
            ) AS v(s,i,r)";

        let expected = pgquant_shrinkage_cov_oas_matrix(PANEL)
            .unwrap()
            .next()
            .unwrap();

        let actual = pgquant_shrinkage_cov_oas_matrix(query)
            .unwrap()
            .next()
            .unwrap();

        assert_eq!(actual, expected);
    }

    #[pg_test]
    fn pg_oas_empty_input() {
        let query = "SELECT ''::text, CURRENT_DATE, 0::float8 WHERE false";

        assert_eq!(pgquant_shrinkage_cov_oas(query).unwrap().count(), 0);

        assert_eq!(pgquant_shrinkage_cov_oas_matrix(query).unwrap().count(), 0);
    }

    #[pg_test]
    fn pg_oas_constant_input() {
        let query = "
            SELECT s, DATE '2026-01-01' + i, 0.1::float8
            FROM unnest(ARRAY['A','B']) AS u(s)
            CROSS JOIN generate_series(0,4) AS g(i)";

        let (_, cov) = pgquant_shrinkage_cov_oas_matrix(query)
            .unwrap()
            .next()
            .unwrap();

        assert_eq!(cov, vec![0.0; 4]);
    }

    #[pg_test(
        error = "pgquant_shrinkage_cov_oas_matrix: duplicate symbol/date pair for A on 2026-01-01"
    )]
    fn pg_oas_duplicate_input() {
        let query = format!("{PANEL} UNION ALL SELECT 'A', DATE '2026-01-01', 1::float8");

        let _ = pgquant_shrinkage_cov_oas_matrix(&query);
    }

    #[pg_test(error = "pgquant_shrinkage_cov_oas_matrix: Returns must contain only finite values")]
    fn pg_oas_nonfinite_unaligned_input() {
        let query = format!("{PANEL} UNION ALL SELECT 'A', DATE '2026-02-01', 'NaN'::float8");

        let _ = pgquant_shrinkage_cov_oas_matrix(&query);
    }

    #[pg_test(error = "pgquant_shrinkage_cov_oas: Returns must contain only finite values")]
    fn pg_oas_scalar_nonfinite_input() {
        let query = format!("{PANEL} UNION ALL SELECT 'A', DATE '2026-02-01', 'NaN'::float8");

        let _ = pgquant_shrinkage_cov_oas(&query);
    }

    #[pg_test(error = "Need at least 2 symbols to compute covariance")]
    fn pg_oas_single_asset() {
        let _ = pgquant_shrinkage_cov_oas_matrix(
            "SELECT 'A'::text, DATE '2026-01-01' + i, i::float8
             FROM generate_series(0,4) AS g(i)",
        );
    }

    #[pg_test(error = "Need at least 3 overlapping dates across all symbols to compute covariance")]
    fn pg_oas_insufficient_observations() {
        let _ = pgquant_shrinkage_cov_oas_matrix(
            "SELECT s, DATE '2026-01-01' + i, i::float8
             FROM unnest(ARRAY['A','B']) AS u(s)
             CROSS JOIN generate_series(0,1) AS g(i)",
        );
    }

    #[pg_test(error = "value column cannot be null")]
    fn pg_oas_null_input() {
        let query = format!("{PANEL} UNION ALL SELECT 'B', DATE '2026-02-01', NULL::float8");

        let _ = pgquant_shrinkage_cov_oas_matrix(&query);
    }
}
