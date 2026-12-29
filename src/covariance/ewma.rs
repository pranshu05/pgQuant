use nalgebra::{DMatrix, DVector};
use pgrx::prelude::*;

use super::core::{
    fetch_and_align_returns, flatten_cov_matrix, flatten_cov_matrix_1d, CovInternalResult,
};

/// Computes the exponentially weighted (EWMA) covariance matrix from an
/// already-aligned `T x N` return matrix (rows = dates, columns = symbols).
///
/// The weight of the `t`-th date (0-indexed, newest last) is
/// `lambda^(T-1-t) / sum_s lambda^(T-1-s)`, so the newest observation carries
/// the most weight and the weights sum to 1. The weighted covariance
/// `sum_t w_t (r_ti - mu_i)(r_tj - mu_j)` with weighted means `mu_i` is then
/// multiplied by the bias correction `1 / (1 - sum_t w_t^2)` so the estimator
/// matches the `1 / (T - 1)` convention of the sample covariance when
/// `lambda -> 1`.
///
/// The calculation accumulates pairwise weight products in linear time
/// and cancels the common lambda factor before division, avoiding
/// cancellation in the bias correction for small positive lambda values.
pub fn compute_ewma_cov_from_matrix(
    returns_matrix: DMatrix<f64>,
    lambda: f64,
) -> Result<DMatrix<f64>, &'static str> {
    if !(lambda > 0.0 && lambda < 1.0) {
        return Err("Lambda must be between 0 and 1 (exclusive).");
    }

    let num_dates = returns_matrix.nrows();
    let num_symbols = returns_matrix.ncols();

    if num_symbols < 2 {
        return Err("Need at least 2 symbols to compute covariance");
    }
    if num_dates < 2 {
        return Err("Need at least 2 overlapping dates across all symbols to compute covariance");
    }

    // Factor lambda out of the weights of all dates except the newest.
    // The common factor cancels from the covariance and bias correction.
    let mut older_weights = vec![0.0_f64; num_dates - 1];
    let mut weight = 1.0_f64;
    let mut older_sum = 0.0_f64;
    let mut scaled_pair_sum = 0.0_f64;

    for t in (0..num_dates - 1).rev() {
        older_weights[t] = weight;

        // Sum pairwise weight products after factoring out lambda.
        // Accumulating against the running sum avoids a quadratic loop.
        scaled_pair_sum += weight * (1.0 + lambda * older_sum);
        older_sum += weight;
        weight *= lambda;
    }

    let weight_sum = 1.0 + lambda * older_sum;

    // Center relative to the newest observation before computing the mean.
    // Store the mean offset with its common lambda factor removed.
    let mut centered = returns_matrix;
    let mut scaled_means: DVector<f64> = DVector::zeros(num_symbols);

    for (t, &weight) in older_weights.iter().enumerate() {
        #[cfg(not(test))]
        pgrx::check_for_interrupts!();

        for j in 0..num_symbols {
            let origin = centered[(num_dates - 1, j)];
            centered[(t, j)] -= origin;
            scaled_means[j] += (weight / weight_sum) * centered[(t, j)];
        }
    }

    // Center the older observations around the weighted mean.
    for t in 0..num_dates - 1 {
        for j in 0..num_symbols {
            centered[(t, j)] -= lambda * scaled_means[j];
        }
    }

    // Both the weighted scatter and the bias correction contain lambda.
    // Cancel it analytically, avoiding cancellation and tiny reciprocals.
    let denominator = 2.0 * scaled_pair_sum / weight_sum;

    let mut cov = DMatrix::zeros(num_symbols, num_symbols);

    for i in 0..num_symbols {
        for j in i..num_symbols {
            // Contribution from the newest observation after scaling.
            let mut acc = lambda * scaled_means[i] * scaled_means[j];

            for (t, &weight) in older_weights.iter().enumerate() {
                acc += weight * centered[(t, i)] * centered[(t, j)];
            }

            let value = acc / denominator;
            cov[(i, j)] = value;
            cov[(j, i)] = value;
        }
    }

    Ok(cov)
}

/// Shared pipeline for the EWMA covariance SQL functions.
pub(crate) fn compute_ewma_cov_internal(
    query: &str,
    lambda: f64,
    function_name: &str,
) -> CovInternalResult {
    let (symbols, returns_matrix) = match fetch_and_align_returns(query, 2, function_name)? {
        Some(res) => res,
        None => return Ok(None),
    };

    let cov = compute_ewma_cov_from_matrix(returns_matrix, lambda)
        .unwrap_or_else(|e| pgrx::error!("{}", e));

    Ok(Some((symbols, cov)))
}

/// Computes the exponentially weighted (EWMA) covariance matrix of a panel of
/// returns. The input query must return (symbol TEXT, date DATE, return
/// DOUBLE PRECISION or NUMERIC) and uses the same list-wise date alignment as
/// `pgquant_sample_cov`: only dates where every symbol has a return are used.
///
/// `lambda` is the decay factor: closer to 1 keeps more history, closer to 0
/// concentrates weight on the most recent observation. RiskMetrics uses 0.94
/// for daily data.
#[pg_extern]
pub fn pgquant_ewma_cov(
    query: &str,
    lambda: default!(f64, 0.94),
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
    match compute_ewma_cov_internal(query, lambda, "pgquant_ewma_cov")? {
        Some((symbols, cov_matrix)) => {
            Ok(TableIterator::new(flatten_cov_matrix(symbols, cov_matrix)))
        }
        None => Ok(TableIterator::new(vec![])),
    }
}

/// Computes the EWMA covariance matrix as a compact 1D row-major array, the
/// same layout as `pgquant_sample_cov_matrix`, so the result feeds directly
/// into `pgquant_risk_parity_optimize` and the other array-based functions.
#[pg_extern]
#[allow(clippy::type_complexity)]
pub fn pgquant_ewma_cov_matrix(
    query: &str,
    lambda: default!(f64, 0.94),
) -> Result<
    TableIterator<'static, (name!(symbols, Vec<String>), name!(cov_matrix, Vec<f64>))>,
    pgrx::spi::Error,
> {
    match compute_ewma_cov_internal(query, lambda, "pgquant_ewma_cov_matrix")? {
        Some((symbols, cov_matrix)) => {
            let (syms, flat_cov) = flatten_cov_matrix_1d(symbols, cov_matrix);
            Ok(TableIterator::new(std::iter::once((syms, flat_cov))))
        }
        None => Ok(TableIterator::new(std::iter::empty())),
    }
}

#[cfg(test)]
mod unit_tests {
    use super::*;

    #[test]
    fn test_ewma_cov_small_lambda() {
        let returns = DMatrix::from_row_slice(2, 2, &[0.0, 1.0, 2.0, 5.0]);
        let expected = DMatrix::from_row_slice(2, 2, &[2.0, 4.0, 4.0, 8.0]);

        for lambda in [1e-12, 1e-20, 1e-100, 1e-300] {
            let cov = compute_ewma_cov_from_matrix(returns.clone(), lambda).unwrap();

            for (actual, want) in cov.iter().zip(expected.iter()) {
                assert!(
                    actual.is_finite() && (actual - want).abs() < 1e-12,
                    "lambda = {lambda}: expected {want}, got {actual}"
                );
            }
        }
    }

    #[test]
    fn test_ewma_cov_subnormal_lambda() {
        let returns = DMatrix::from_row_slice(2, 2, &[0.0, 1.0, 2.0, 5.0]);
        let expected = DMatrix::from_row_slice(2, 2, &[2.0, 4.0, 4.0, 8.0]);

        let lambda = f64::from_bits(1);
        let cov = compute_ewma_cov_from_matrix(returns, lambda).unwrap();

        for (actual, want) in cov.iter().zip(expected.iter()) {
            assert!(
                actual.is_finite() && (actual - want).abs() < 1e-12,
                "expected {want}, got {actual}"
            );
        }
    }

    #[test]
    fn test_ewma_cov_small_lambda_three_dates() {
        let returns = DMatrix::from_row_slice(3, 2, &[-3.0, 8.0, 0.0, 5.0, 2.0, 1.0]);

        let lambda = 1e-12;
        let l2 = lambda * lambda;
        let denominator = 2.0 * (1.0 + lambda + l2);

        let aa = (4.0 + 25.0 * lambda + 9.0 * l2) / denominator;
        let ab = (-8.0 - 35.0 * lambda - 9.0 * l2) / denominator;
        let bb = (16.0 + 49.0 * lambda + 9.0 * l2) / denominator;

        let expected = DMatrix::from_row_slice(2, 2, &[aa, ab, ab, bb]);
        let cov = compute_ewma_cov_from_matrix(returns, lambda).unwrap();

        for (actual, want) in cov.iter().zip(expected.iter()) {
            assert!(
                actual.is_finite() && (actual - want).abs() < 1e-12,
                "expected {want}, got {actual}"
            );
        }
    }

    #[test]
    fn test_lambda_validation() {
        // Two symbols, two dates: enough data, wrong lambda.
        let returns = DMatrix::from_row_slice(2, 2, &[0.01, 0.02, 0.02, 0.01]);
        for bad in [0.0, 1.0, -0.5, 1.5, f64::NAN] {
            let err = compute_ewma_cov_from_matrix(returns.clone(), bad).unwrap_err();
            assert_eq!(err, "Lambda must be between 0 and 1 (exclusive).");
        }
    }

    #[test]
    fn test_too_few_symbols_or_dates() {
        let one_symbol = DMatrix::from_row_slice(3, 1, &[0.01, 0.02, -0.01]);
        let err = compute_ewma_cov_from_matrix(one_symbol, 0.94).unwrap_err();
        assert_eq!(err, "Need at least 2 symbols to compute covariance");

        let one_date = DMatrix::from_row_slice(1, 2, &[0.01, 0.02]);
        let err = compute_ewma_cov_from_matrix(one_date, 0.94).unwrap_err();
        assert_eq!(
            err,
            "Need at least 2 overlapping dates across all symbols to compute covariance"
        );
    }

    #[test]
    fn test_hand_computed_two_symbol_three_date() {
        // Hand-computed example with lambda = 0.5:
        //   A: d1=0.01, d2=0.02, d3=-0.01
        //   B: d1=0.02, d2=0.01, d3=-0.02
        // Raw weights (newest last): [0.25, 0.5, 1.0], normalized by 1.75
        //   -> w = [1/7, 2/7, 4/7]; sum(w^2) = 21/49 = 3/7
        //   -> bias correction 1/(1 - 3/7) = 7/4 = 1.75
        // Weighted means:
        //   mu_A = (0.01 + 2*0.02 - 4*0.01)/7 = 0.01/7
        //   mu_B = (0.02 + 2*0.01 - 4*0.02)/7 = -0.04/7
        // Centered A: [0.06/7, 0.13/7, -0.08/7]
        // Centered B: [0.18/7, 0.11/7, -0.10/7]
        // Weighted sums before correction:
        //   AA: (1*0.0036 + 2*0.0169 + 4*0.0064)/343 = 0.0630/343
        //   BB: (1*0.0324 + 2*0.0121 + 4*0.0100)/343 = 0.0966/343
        //   AB: (1*0.0108 + 2*0.0143 + 4*0.0080)/343 = 0.0714/343
        // Corrected (x 7/4):
        //   AA = 9/28000        = 0.0003214285714285714
        //   BB = 3381/6860000   = 0.0004928571428571428
        //   AB = 2499/6860000   = 0.0003642857142857143
        let returns = DMatrix::from_row_slice(3, 2, &[0.01, 0.02, 0.02, 0.01, -0.01, -0.02]);
        let cov = compute_ewma_cov_from_matrix(returns, 0.5).unwrap();

        assert!((cov[(0, 0)] - 9.0 / 28000.0).abs() < 1e-12);
        assert!((cov[(1, 1)] - 3381.0 / 6860000.0).abs() < 1e-12);
        assert!((cov[(0, 1)] - 2499.0 / 6860000.0).abs() < 1e-12);
        assert_eq!(cov[(0, 1)], cov[(1, 0)]);
    }

    #[test]
    fn test_lambda_close_to_one_matches_sample_cov() {
        // lambda -> 1 concentrates the weights on nothing: the EWMA estimate
        // must approach the standard sample covariance.
        let returns =
            DMatrix::from_row_slice(4, 2, &[0.01, 0.02, 0.02, 0.01, -0.01, -0.02, 0.03, 0.01]);
        let ewma = compute_ewma_cov_from_matrix(returns.clone(), 1.0 - 1e-12).unwrap();

        let num_dates = returns.nrows();
        let num_symbols = returns.ncols();
        let mut means: DVector<f64> = DVector::zeros(num_symbols);
        for t in 0..num_dates {
            for j in 0..num_symbols {
                means[j] += returns[(t, j)];
            }
        }
        means /= num_dates as f64;

        let mut sample = DMatrix::zeros(num_symbols, num_symbols);
        for i in 0..num_symbols {
            for j in 0..num_symbols {
                let mut acc = 0.0_f64;
                for t in 0..num_dates {
                    acc += (returns[(t, i)] - means[i]) * (returns[(t, j)] - means[j]);
                }
                sample[(i, j)] = acc / ((num_dates - 1) as f64);
            }
        }

        for i in 0..num_symbols {
            for j in 0..num_symbols {
                assert!(
                    (ewma[(i, j)] - sample[(i, j)]).abs() < 1e-6,
                    "ewma[({}, {})] = {}, sample = {}",
                    i,
                    j,
                    ewma[(i, j)],
                    sample[(i, j)]
                );
            }
        }
    }
}

#[cfg(feature = "pg_test")]
#[pg_schema]
mod tests {

    #[pg_test(error = "value column cannot be null")]
    fn test_pgquant_ewma_cov_rejects_null() {
        let query = "
            SELECT s::text, DATE '2026-01-01' + i,
                CASE WHEN s = 'A' AND i = 1
                    THEN NULL::float8
                    ELSE (i * factor)::float8
                END
            FROM (VALUES ('A', 1), ('B', 2), ('C', -1))
                AS assets(s, factor)
            CROSS JOIN generate_series(0, 2) AS dates(i)
        ";
        let _ = super::pgquant_ewma_cov(query, 0.94).unwrap();
    }

    #[pg_test(error = "pgquant_ewma_cov_matrix: Returns must contain only finite values")]
    fn test_pgquant_ewma_cov_matrix_rejects_infinity() {
        let query = "
            SELECT s::text, DATE '2026-01-01' + i,
                CASE WHEN s = 'A' AND i = 1
                    THEN 'Infinity'::float8
                    ELSE (i * factor)::float8
                END
            FROM (VALUES ('A', 1), ('B', 2), ('C', -1))
                AS assets(s, factor)
            CROSS JOIN generate_series(0, 2) AS dates(i)
        ";
        let _ = super::pgquant_ewma_cov_matrix(query, 0.94).unwrap();
    }

    #[pg_test(error = "pgquant_ewma_cov: Returns must contain only finite values")]
    fn test_pgquant_ewma_cov_rejects_nan() {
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

        let _ = super::pgquant_ewma_cov(query, 0.94).unwrap();
    }

    #[pg_test(error = "pgquant_ewma_cov: duplicate symbol/date pair for A on 2026-01-01")]
    fn test_pgquant_ewma_cov_rejects_duplicate_symbol_date() {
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

        let _ = super::pgquant_ewma_cov(query, 0.94).unwrap();
    }

    #[pg_test(error = "pgquant_ewma_cov_matrix: duplicate symbol/date pair for A on 2026-01-01")]
    fn test_pgquant_ewma_cov_matrix_rejects_duplicate_symbol_date() {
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

        let _ = super::pgquant_ewma_cov_matrix(query, 0.94).unwrap();
    }

    use super::{pgquant_ewma_cov, pgquant_ewma_cov_matrix};
    use pgrx::prelude::*;

    const TEST_QUERY: &str = "SELECT symbol, date, ret FROM ewma_cov_test";

    #[pg_test]
    fn test_pgquant_ewma_cov_small_lambda() {
        let query = "
            SELECT symbol, date::date, ret
            FROM (VALUES
                ('A', '2026-01-01', 0.0::double precision),
                ('B', '2026-01-01', 1.0),
                ('A', '2026-01-02', 2.0),
                ('B', '2026-01-02', 5.0)
            ) AS t(symbol, date, ret)
        ";

        let lambda = 1e-20;
        let rows: Vec<_> = pgquant_ewma_cov(query, lambda).unwrap().collect();

        assert_eq!(rows.len(), 4);

        for (s1, s2, value) in rows {
            let expected = match (s1.as_str(), s2.as_str()) {
                ("A", "A") => 2.0,
                ("A", "B") | ("B", "A") => 4.0,
                ("B", "B") => 8.0,
                _ => panic!("Unexpected symbol pair"),
            };

            assert!(
                value.is_finite() && (value - expected).abs() < 1e-12,
                "{s1}-{s2}: expected {expected}, got {value}"
            );
        }

        let matrix: Vec<_> = pgquant_ewma_cov_matrix(query, lambda).unwrap().collect();

        assert_eq!(matrix.len(), 1);
        assert_eq!(matrix[0].0, vec!["A".to_string(), "B".to_string()]);
        assert_eq!(matrix[0].1.len(), 4);

        for (actual, expected) in matrix[0].1.iter().zip([2.0, 4.0, 4.0, 8.0]) {
            assert!(actual.is_finite() && (actual - expected).abs() < 1e-12);
        }
    }

    #[pg_test]
    fn test_pgquant_ewma_cov_hand_computed() {
        Spi::run("CREATE TEMP TABLE ewma_cov_test (symbol text, date date, ret double precision);")
            .unwrap();
        Spi::run(
            "INSERT INTO ewma_cov_test VALUES
                ('A', '2026-01-01', 0.01), ('A', '2026-01-02', 0.02), ('A', '2026-01-03', -0.01),
                ('B', '2026-01-01', 0.02), ('B', '2026-01-02', 0.01), ('B', '2026-01-03', -0.02);",
        )
        .unwrap();

        let result = pgquant_ewma_cov(TEST_QUERY, 0.5).unwrap();
        let rows: Vec<_> = result.collect();
        assert_eq!(rows.len(), 4);

        let mut aa = 0.0;
        let mut bb = 0.0;
        let mut ab = 0.0;
        let mut ba = 0.0;
        for (s1, s2, cov) in &rows {
            match (s1.as_str(), s2.as_str()) {
                ("A", "A") => aa = *cov,
                ("B", "B") => bb = *cov,
                ("A", "B") => ab = *cov,
                ("B", "A") => ba = *cov,
                _ => panic!("unexpected pair {}-{}", s1, s2),
            }
        }
        assert!((aa - 9.0 / 28000.0).abs() < 1e-12, "AA = {}", aa);
        assert!((bb - 3381.0 / 6860000.0).abs() < 1e-12, "BB = {}", bb);
        assert!((ab - 2499.0 / 6860000.0).abs() < 1e-12, "AB = {}", ab);
        assert_eq!(ab, ba);
    }

    #[pg_test]
    fn test_pgquant_ewma_cov_matrix_matches_long_form() {
        Spi::run("CREATE TEMP TABLE ewma_cov_test (symbol text, date date, ret double precision);")
            .unwrap();
        Spi::run(
            "INSERT INTO ewma_cov_test VALUES
                ('A', '2026-01-01', 0.01), ('A', '2026-01-02', 0.02), ('A', '2026-01-03', -0.01),
                ('B', '2026-01-01', 0.02), ('B', '2026-01-02', 0.01), ('B', '2026-01-03', -0.02);",
        )
        .unwrap();

        let long_rows: Vec<_> = pgquant_ewma_cov(TEST_QUERY, 0.5).unwrap().collect();
        let matrix_result = pgquant_ewma_cov_matrix(TEST_QUERY, 0.5).unwrap();
        let matrix_rows: Vec<_> = matrix_result.collect();
        assert_eq!(matrix_rows.len(), 1);

        let (symbols, flat) = matrix_rows[0].clone();
        assert_eq!(symbols, vec!["A".to_string(), "B".to_string()]);
        assert_eq!(flat.len(), 4, "2x2 matrix must be row-major flattened");

        // Long form is (i, j) ordered like the row-major flatten.
        let mut expected = vec![0.0; 4];
        for (s1, s2, cov) in &long_rows {
            let idx = match (s1.as_str(), s2.as_str()) {
                ("A", "A") => 0,
                ("A", "B") => 1,
                ("B", "A") => 2,
                ("B", "B") => 3,
                _ => panic!("unexpected pair {}-{}", s1, s2),
            };
            expected[idx] = *cov;
        }
        for (e, f) in expected.iter().zip(flat.iter()) {
            assert_eq!(e, f);
        }
    }

    #[pg_test]
    fn test_pgquant_ewma_cov_feeds_risk_parity() {
        Spi::run("CREATE TEMP TABLE ewma_cov_test (symbol text, date date, ret double precision);")
            .unwrap();
        Spi::run(
            "INSERT INTO ewma_cov_test VALUES
                ('A', '2026-01-01', 0.01), ('A', '2026-01-02', 0.02), ('A', '2026-01-03', -0.01),
                ('B', '2026-01-01', 0.02), ('B', '2026-01-02', 0.01), ('B', '2026-01-03', -0.02);",
        )
        .unwrap();

        let weights: Vec<f64> = Spi::get_one::<Vec<f64>>(&format!(
            "SELECT pgquant_risk_parity_optimize(
                 (SELECT cov_matrix FROM pgquant_ewma_cov_matrix('{TEST_QUERY}', 0.94)))"
        ))
        .unwrap()
        .unwrap();

        assert_eq!(weights.len(), 2);
        assert!((weights.iter().sum::<f64>() - 1.0).abs() < 1e-9);
        for w in &weights {
            assert!(w.is_finite() && *w > 0.0);
        }
    }

    #[pg_test]
    fn test_pgquant_ewma_cov_lambda_close_to_one_matches_sample_cov() {
        Spi::run("CREATE TEMP TABLE ewma_cov_test (symbol text, date date, ret double precision);")
            .unwrap();
        Spi::run(
            "INSERT INTO ewma_cov_test VALUES
                ('A', '2026-01-01', 0.01), ('A', '2026-01-02', 0.02), ('A', '2026-01-03', -0.01),
                ('B', '2026-01-01', 0.02), ('B', '2026-01-02', 0.01), ('B', '2026-01-03', -0.02);",
        )
        .unwrap();

        // With lambda -> 1 the weights are uniform, so the EWMA covariance
        // must approach pgquant_sample_cov on the same data.
        let ewma_rows: Vec<_> = pgquant_ewma_cov(TEST_QUERY, 1.0 - 1e-12).unwrap().collect();
        let sample_rows: Vec<_> = crate::covariance::core::pgquant_sample_cov(TEST_QUERY)
            .unwrap()
            .collect();
        assert_eq!(ewma_rows.len(), sample_rows.len());

        let get = |rows: &[(String, String, f64)], s1: &str, s2: &str| -> f64 {
            rows.iter()
                .find(|(a, b, _)| a == s1 && b == s2)
                .expect("pair missing")
                .2
        };
        for (s1, s2) in [("A", "A"), ("A", "B"), ("B", "A"), ("B", "B")] {
            let ew = get(&ewma_rows, s1, s2);
            let sa = get(&sample_rows, s1, s2);
            assert!(
                (ew - sa).abs() < 1e-6,
                "{}-{}: ewma = {}, sample = {}",
                s1,
                s2,
                ew,
                sa
            );
        }
    }

    #[pg_test(error = "Lambda must be between 0 and 1 (exclusive).")]
    fn test_pgquant_ewma_cov_lambda_zero() {
        Spi::run("CREATE TEMP TABLE ewma_cov_test (symbol text, date date, ret double precision);")
            .unwrap();
        Spi::run(
            "INSERT INTO ewma_cov_test VALUES
                ('A', '2026-01-01', 0.01), ('A', '2026-01-02', 0.02),
                ('B', '2026-01-01', 0.02), ('B', '2026-01-02', 0.01);",
        )
        .unwrap();
        pgquant_ewma_cov(TEST_QUERY, 0.0).unwrap();
    }

    #[pg_test(error = "Lambda must be between 0 and 1 (exclusive).")]
    fn test_pgquant_ewma_cov_lambda_one() {
        Spi::run("CREATE TEMP TABLE ewma_cov_test (symbol text, date date, ret double precision);")
            .unwrap();
        Spi::run(
            "INSERT INTO ewma_cov_test VALUES
                ('A', '2026-01-01', 0.01), ('A', '2026-01-02', 0.02),
                ('B', '2026-01-01', 0.02), ('B', '2026-01-02', 0.01);",
        )
        .unwrap();
        pgquant_ewma_cov(TEST_QUERY, 1.0).unwrap();
    }

    #[pg_test(error = "Need at least 2 symbols to compute covariance")]
    fn test_pgquant_ewma_cov_one_symbol() {
        Spi::run("CREATE TEMP TABLE ewma_cov_test (symbol text, date date, ret double precision);")
            .unwrap();
        Spi::run(
            "INSERT INTO ewma_cov_test VALUES
                ('A', '2026-01-01', 0.01), ('A', '2026-01-02', 0.02);",
        )
        .unwrap();
        pgquant_ewma_cov(TEST_QUERY, 0.94).unwrap();
    }

    #[pg_test(error = "Need at least 2 overlapping dates across all symbols to compute covariance")]
    fn test_pgquant_ewma_cov_one_aligned_date() {
        Spi::run("CREATE TEMP TABLE ewma_cov_test (symbol text, date date, ret double precision);")
            .unwrap();
        Spi::run(
            "INSERT INTO ewma_cov_test VALUES
                ('A', '2026-01-01', 0.01), ('A', '2026-01-02', 0.02),
                ('B', '2026-01-01', 0.02);",
        )
        .unwrap();
        pgquant_ewma_cov(TEST_QUERY, 0.94).unwrap();
    }
}
