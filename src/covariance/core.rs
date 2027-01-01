use nalgebra::DMatrix;
use pgrx::prelude::*;
use std::collections::{BTreeMap, BTreeSet};

pub(crate) type CovInternalResult = Result<Option<(Vec<String>, DMatrix<f64>)>, pgrx::spi::Error>;

pub(crate) fn fetch_and_align_returns(
    query: &str,
    min_dates: usize,
    function_name: &str,
) -> CovInternalResult {
    Ok(
        fetch_and_align_returns_with_validation(query, min_dates, function_name)?
            .map(|(symbols, _, matrix)| (symbols, matrix)),
    )
}

pub(crate) type DatedCovInternalResult =
    Result<Option<(Vec<String>, Vec<pgrx::datum::Date>, DMatrix<f64>)>, pgrx::spi::Error>;

pub(crate) fn fetch_and_align_returns_with_dates(
    query: &str,
    min_dates: usize,
    function_name: &str,
) -> DatedCovInternalResult {
    fetch_and_align_returns_with_validation(query, min_dates, function_name)
}

pub(crate) fn fetch_and_align_returns_with_validation(
    query: &str,
    min_dates: usize,
    function_name: &str,
) -> DatedCovInternalResult {
    let data = crate::spi_helpers::fetch_timeseries(query)?;

    if function_name.is_empty() {
        if let Some((symbol, date)) = crate::spi_helpers::find_duplicate_symbol_date(
            data.iter().map(|row| (row.0.as_str(), &row.1)),
        ) {
            pgrx::error!("duplicate symbol/date pair for {} on {}", symbol, date);
        }
    } else {
        crate::spi_helpers::validate_unique_symbol_dates(
            data.iter().map(|row| (row.0.as_str(), &row.1)),
            function_name,
        );
    }
    if data.is_empty() {
        return Ok(None);
    }

    let mut symbols_set = BTreeSet::new();
    let mut date_map: BTreeMap<pgrx::datum::Date, BTreeMap<String, f64>> = BTreeMap::new();

    for (sym, date, val) in data {
        pgrx::check_for_interrupts!();

        if !val.is_finite() {
            if function_name.is_empty() {
                pgrx::error!("Returns must contain only finite values");
            } else {
                pgrx::error!("{}: Returns must contain only finite values", function_name);
            }
        }

        symbols_set.insert(sym.clone());
        date_map.entry(date).or_default().insert(sym, val);
    }

    let symbols: Vec<String> = symbols_set.into_iter().collect();
    let num_symbols = symbols.len();

    if num_symbols < 2 {
        pgrx::error!("Need at least 2 symbols to compute covariance");
    }

    let mut aligned_dates = Vec::new();
    for (date, sym_vals) in &date_map {
        if sym_vals.len() == num_symbols {
            aligned_dates.push(*date);
        }
    }

    let num_dates = aligned_dates.len();
    if num_dates < min_dates {
        pgrx::error!(
            "Need at least {} overlapping dates across all symbols to compute covariance",
            min_dates
        );
    }

    let mut matrix_data = Vec::with_capacity(num_dates * num_symbols);
    for date in &aligned_dates {
        pgrx::check_for_interrupts!();
        let sym_vals = match date_map.get(date) {
            Some(map) => map,
            None => pgrx::error!("Missing data for aligned date {:?}", date),
        };
        for sym in &symbols {
            match sym_vals.get(sym) {
                Some(&val) => matrix_data.push(val),
                None => pgrx::error!("Missing data for symbol {} on date {:?}", sym, date),
            }
        }
    }

    let returns_matrix = DMatrix::from_row_slice(num_dates, num_symbols, &matrix_data);
    Ok(Some((symbols, aligned_dates, returns_matrix)))
}

pub fn compute_sample_cov_internal(query: &str, function_name: &str) -> CovInternalResult {
    let (symbols, returns_matrix) = match fetch_and_align_returns(query, 2, function_name)? {
        Some(res) => res,
        None => return Ok(None),
    };

    Ok(Some((symbols, sample_covariance(returns_matrix))))
}

// Center before forming the Gram matrix. Subtracting two raw moments
// can lose the entire variance of a nearly constant return series.
pub(crate) fn sample_covariance(mut returns: DMatrix<f64>) -> DMatrix<f64> {
    let t = returns.nrows() as f64;
    for mut column in returns.column_iter_mut() {
        // Shift first so even a repeated, inexact decimal centers to zero.
        let origin = column[0];
        column.add_scalar_mut(-origin);
        let mean = column.sum() / t;
        column.add_scalar_mut(-mean);
    }
    returns.tr_mul(&returns) / (t - 1.0)
}

/// Computes the Ledoit-Wolf shrinkage covariance matrix towards a scaled identity
/// target (`mu * I`) directly from a T x N return matrix (rows = dates, cols = assets).
///
/// Uses the finite-sample unbiased variance estimator for sample covariance entries
/// `s_ij = (T / (T - 1)) * w_bar`, where `w_t = x_{t,i} * x_{t,j}`:
///
/// `Var(s_ij) = (T / (T - 1)^3) * sum_t (w_t - w_bar)^2`
///
/// (Schaefer & Strimmer, 2005; asymptotically equivalent to Ledoit & Wolf, 2004).
pub fn compute_shrinkage_cov_lw_from_matrix(
    mut returns_matrix: DMatrix<f64>,
) -> Result<DMatrix<f64>, &'static str> {
    let num_dates = returns_matrix.nrows();
    let num_symbols = returns_matrix.ncols();

    if num_symbols < 2 {
        return Err("Need at least 2 symbols to compute covariance");
    }
    if num_dates < 3 {
        return Err(
            "Need at least 3 overlapping dates to compute Ledoit-Wolf shrinkage covariance",
        );
    }

    for j in 0..num_symbols {
        let mean = returns_matrix.column(j).sum() / (num_dates as f64);
        for i in 0..num_dates {
            returns_matrix[(i, j)] -= mean;
        }
    }

    let sample_cov = returns_matrix.tr_mul(&returns_matrix) / ((num_dates - 1) as f64);

    let mut trace = 0.0;
    for i in 0..num_symbols {
        trace += sample_cov[(i, i)];
    }
    let mu = trace / (num_symbols as f64);

    let mut sum_var_s_ij = 0.0;
    let mut sum_sq_diff = 0.0;

    let t_f64 = num_dates as f64;
    let t_minus_1 = t_f64 - 1.0;
    let var_multiplier = t_f64 / (t_minus_1 * t_minus_1 * t_minus_1);

    for i in 0..num_symbols {
        #[cfg(not(test))]
        pgrx::check_for_interrupts!();
        for j in i..num_symbols {
            let f_ij = if i == j { mu } else { 0.0 };
            let s_ij = sample_cov[(i, j)];
            let sq_diff = (s_ij - f_ij) * (s_ij - f_ij);

            let w_bar = s_ij * (t_minus_1 / t_f64);
            let mut var_s_ij = 0.0;

            for t in 0..num_dates {
                let x_ti = returns_matrix[(t, i)];
                let x_tj = returns_matrix[(t, j)];
                let w_t = x_ti * x_tj;
                let diff = w_t - w_bar;
                var_s_ij += diff * diff;
            }
            var_s_ij *= var_multiplier;

            if i == j {
                sum_sq_diff += sq_diff;
                sum_var_s_ij += var_s_ij;
            } else {
                sum_sq_diff += 2.0 * sq_diff;
                sum_var_s_ij += 2.0 * var_s_ij;
            }
        }
    }

    let lambda = if sum_sq_diff > 0.0 {
        (sum_var_s_ij / sum_sq_diff).clamp(0.0, 1.0)
    } else {
        1.0
    };

    let mut shrunk_cov = DMatrix::zeros(num_symbols, num_symbols);
    for i in 0..num_symbols {
        #[cfg(not(test))]
        pgrx::check_for_interrupts!();
        for j in i..num_symbols {
            let f_ij = if i == j { mu } else { 0.0 };
            let val = lambda * f_ij + (1.0 - lambda) * sample_cov[(i, j)];
            shrunk_cov[(i, j)] = val;
            shrunk_cov[(j, i)] = val;
        }
    }

    Ok(shrunk_cov)
}

pub fn compute_shrinkage_cov_lw_internal(query: &str, function_name: &str) -> CovInternalResult {
    let (symbols, returns_matrix) = match fetch_and_align_returns(query, 3, function_name)? {
        Some(res) => res,
        None => return Ok(None),
    };

    let shrunk_cov = compute_shrinkage_cov_lw_from_matrix(returns_matrix)
        .unwrap_or_else(|e| pgrx::error!("{}", e));

    Ok(Some((symbols, shrunk_cov)))
}

pub(crate) fn flatten_cov_matrix(
    symbols: Vec<String>,
    cov_matrix: DMatrix<f64>,
) -> Vec<(String, String, f64)> {
    let num_symbols = symbols.len();
    let mut results = Vec::with_capacity(num_symbols * num_symbols);
    for i in 0..num_symbols {
        pgrx::check_for_interrupts!();
        let s1 = symbols[i].clone();
        for j in 0..num_symbols {
            results.push((s1.clone(), symbols[j].clone(), cov_matrix[(i, j)]));
        }
    }
    results
}

pub(crate) fn flatten_cov_matrix_1d(
    symbols: Vec<String>,
    cov_matrix: DMatrix<f64>,
) -> (Vec<String>, Vec<f64>) {
    let num_symbols = symbols.len();
    let mut cov_flat = Vec::with_capacity(num_symbols * num_symbols);
    for i in 0..num_symbols {
        pgrx::check_for_interrupts!();
        for j in 0..num_symbols {
            cov_flat.push(cov_matrix[(i, j)]);
        }
    }
    (symbols, cov_flat)
}

/// Computes the sample covariance matrix for a panel of returns.
/// The input query must return (symbol TEXT, date DATE, return DOUBLE PRECISION or NUMERIC).
/// Returns a flattened table of (symbol1, symbol2, covariance).
#[pg_extern]
pub fn pgquant_sample_cov(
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
    match compute_sample_cov_internal(query, "pgquant_sample_cov")? {
        Some((symbols, cov_matrix)) => {
            Ok(TableIterator::new(flatten_cov_matrix(symbols, cov_matrix)))
        }
        None => Ok(TableIterator::new(vec![])),
    }
}

/// Computes the sample covariance matrix as compact 1D array output.
/// Returns (symbols TEXT[], cov_matrix DOUBLE PRECISION[]).
#[pg_extern]
#[allow(clippy::type_complexity)]
pub fn pgquant_sample_cov_matrix(
    query: &str,
) -> Result<
    TableIterator<'static, (name!(symbols, Vec<String>), name!(cov_matrix, Vec<f64>))>,
    pgrx::spi::Error,
> {
    match compute_sample_cov_internal(query, "pgquant_sample_cov_matrix")? {
        Some((symbols, cov_matrix)) => {
            let (syms, flat_cov) = flatten_cov_matrix_1d(symbols, cov_matrix);
            Ok(TableIterator::new(std::iter::once((syms, flat_cov))))
        }
        None => Ok(TableIterator::new(std::iter::empty())),
    }
}

/// Computes the Ledoit-Wolf shrinkage covariance matrix towards a scaled identity target.
/// The input query must return (symbol TEXT, date DATE, return DOUBLE PRECISION or NUMERIC).
/// Returns a flattened table of (symbol1, symbol2, covariance).
#[pg_extern]
pub fn pgquant_shrinkage_cov_lw(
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
    match compute_shrinkage_cov_lw_internal(query, "pgquant_shrinkage_cov_lw")? {
        Some((symbols, cov_matrix)) => {
            Ok(TableIterator::new(flatten_cov_matrix(symbols, cov_matrix)))
        }
        None => Ok(TableIterator::new(vec![])),
    }
}

/// Computes the Ledoit-Wolf shrinkage covariance matrix as compact 1D array output.
/// Returns (symbols TEXT[], cov_matrix DOUBLE PRECISION[]).
#[pg_extern]
#[allow(clippy::type_complexity)]
pub fn pgquant_shrinkage_cov_lw_matrix(
    query: &str,
) -> Result<
    TableIterator<'static, (name!(symbols, Vec<String>), name!(cov_matrix, Vec<f64>))>,
    pgrx::spi::Error,
> {
    match compute_shrinkage_cov_lw_internal(query, "pgquant_shrinkage_cov_lw_matrix")? {
        Some((symbols, cov_matrix)) => {
            let (syms, flat_cov) = flatten_cov_matrix_1d(symbols, cov_matrix);
            Ok(TableIterator::new(std::iter::once((syms, flat_cov))))
        }
        None => Ok(TableIterator::new(std::iter::empty())),
    }
}

#[cfg(feature = "pg_test")]
#[pg_schema]
mod tests {

    #[pg_test(error = "value column cannot be null")]
    fn test_pgquant_shrinkage_cov_lw_rejects_null() {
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
        let _ = super::pgquant_shrinkage_cov_lw(query).unwrap();
    }

    #[pg_test(error = "value column cannot be null")]
    fn test_pgquant_sample_cov_rejects_null() {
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
        let _ = super::pgquant_sample_cov(query).unwrap();
    }

    #[pg_test(error = "pgquant_sample_cov: Returns must contain only finite values")]
    fn test_pgquant_sample_cov_rejects_unaligned_nan() {
        let query = "
            SELECT s::text, DATE '2026-01-01' + i,
                (i * factor)::float8
            FROM (VALUES ('A', 1), ('B', 2), ('C', -1))
                AS assets(s, factor)
            CROSS JOIN generate_series(0, 2) AS dates(i)
            UNION ALL
            SELECT 'A', DATE '2026-02-01', 'NaN'::float8
        ";
        let _ = super::pgquant_sample_cov(query).unwrap();
    }

    #[pg_test(error = "pgquant_shrinkage_cov_lw_matrix: Returns must contain only finite values")]
    fn test_pgquant_shrinkage_cov_lw_matrix_rejects_negative_infinity() {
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
        let _ = super::pgquant_shrinkage_cov_lw_matrix(query).unwrap();
    }

    #[pg_test(error = "pgquant_sample_cov_matrix: Returns must contain only finite values")]
    fn test_pgquant_sample_cov_matrix_rejects_infinity() {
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
        let _ = super::pgquant_sample_cov_matrix(query).unwrap();
    }

    #[pg_test(error = "pgquant_sample_cov: Returns must contain only finite values")]
    fn test_pgquant_sample_cov_rejects_nan() {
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

        let _ = super::pgquant_sample_cov(query).unwrap();
    }

    #[pg_test(error = "pgquant_shrinkage_cov_lw: Returns must contain only finite values")]
    fn test_pgquant_shrinkage_cov_lw_rejects_nan() {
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

        let _ = super::pgquant_shrinkage_cov_lw(query).unwrap();
    }

    #[pg_test(error = "pgquant_sample_cov: duplicate symbol/date pair for A on 2026-01-01")]
    fn test_pgquant_sample_cov_rejects_duplicate_symbol_date() {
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

        let _ = super::pgquant_sample_cov(query).unwrap();
    }

    #[pg_test(error = "pgquant_sample_cov_matrix: duplicate symbol/date pair for A on 2026-01-01")]
    fn test_pgquant_sample_cov_matrix_rejects_duplicate_symbol_date() {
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

        let _ = super::pgquant_sample_cov_matrix(query).unwrap();
    }

    #[pg_test(error = "pgquant_shrinkage_cov_lw: duplicate symbol/date pair for A on 2026-01-01")]
    fn test_pgquant_shrinkage_cov_lw_rejects_duplicate_symbol_date() {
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

        let _ = super::pgquant_shrinkage_cov_lw(query).unwrap();
    }

    #[pg_test(
        error = "pgquant_shrinkage_cov_lw_matrix: duplicate symbol/date pair for A on 2026-01-01"
    )]
    fn test_lw_matrix_rejects_duplicate_symbol_date() {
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

        let _ = super::pgquant_shrinkage_cov_lw_matrix(query).unwrap();
    }

    use super::*;

    #[pg_test]
    fn sample_covariance_matches_postgres_and_feeds_hrp() {
        let query = "SELECT s, DATE '2026-01-01' + i, r::float8 FROM
            (VALUES ('A',0,0.000999999999), ('A',1,0.001), ('A',2,0.001000000001),
                    ('B',0,1e-12), ('B',1,-2e-12), ('B',2,1e-12)) AS v(s,i,r)";
        let (_, matrix) = pgquant_sample_cov_matrix(query).unwrap().next().unwrap();
        let weights = crate::optimization::hrp::compute_hrp(&matrix).unwrap();
        assert!((weights[0] - 0.75).abs() < 1e-7);
        let reference = Spi::get_one::<f64>(
            "SELECT covar_samp(a::float8,b::float8) FROM (VALUES (1,2),(2,4),(4,5)) v(a,b)",
        )
        .unwrap()
        .unwrap();
        let ordinary = DMatrix::from_row_slice(3, 2, &[1., 2., 2., 4., 4., 5.]);
        assert!((sample_covariance(ordinary)[(0, 1)] - reference).abs() < 1e-12);
    }

    #[pg_test]
    fn test_pgquant_sample_cov() {
        Spi::run("CREATE TEMP TABLE cov_test (symbol text, date date, ret double precision);")
            .unwrap();
        Spi::run(
            "INSERT INTO cov_test VALUES 
            ('A', '2026-01-01', 0.01), ('A', '2026-01-02', 0.02), ('A', '2026-01-03', -0.01),
            ('B', '2026-01-01', 0.02), ('B', '2026-01-02', 0.01), ('B', '2026-01-03', -0.02)
        ;",
        )
        .unwrap();

        let query = "SELECT symbol, date, ret FROM cov_test ORDER BY date, symbol";
        let result = pgquant_sample_cov(query).unwrap();
        let rows: Vec<_> = result.collect();

        assert_eq!(rows.len(), 4); // 2x2 matrix

        // Calculate expected covariance:
        // A means: (0.01 + 0.02 - 0.01) / 3 = 0.006666...
        // B means: (0.02 + 0.01 - 0.02) / 3 = 0.003333...
        // Var(A) = [(0.01 - 0.0066)^2 + (0.02 - 0.0066)^2 + (-0.01 - 0.0066)^2] / 2
        // Var(A) = [0.0000111 + 0.0001777 + 0.0002777] / 2 = 0.0002333

        let mut var_a = 0.0;
        let mut cov_ab = 0.0;
        for (s1, s2, cov) in rows {
            if s1 == "A" && s2 == "A" {
                var_a = cov;
            } else if s1 == "A" && s2 == "B" {
                cov_ab = cov;
            }
        }

        assert!((var_a - 0.000233333).abs() < 1e-6);
        assert!((cov_ab - 0.000266666).abs() < 1e-6);
    }

    #[pg_test]
    fn test_pgquant_shrinkage_cov_lw() {
        Spi::run("CREATE TEMP TABLE cov_test_lw (symbol text, date date, ret double precision);")
            .unwrap();
        Spi::run(
            "INSERT INTO cov_test_lw VALUES 
            ('A', '2026-01-01', 0.01), ('A', '2026-01-02', 0.02), ('A', '2026-01-03', -0.01),
            ('B', '2026-01-01', 0.02), ('B', '2026-01-02', 0.01), ('B', '2026-01-03', -0.02)
        ;",
        )
        .unwrap();

        let query = "SELECT symbol, date, ret FROM cov_test_lw ORDER BY date, symbol";
        let result = pgquant_shrinkage_cov_lw(query).unwrap();
        let rows: Vec<_> = result.collect();

        assert_eq!(rows.len(), 4);

        // Analytical Ledoit-Wolf shrinkage for this 2x3 panel:
        // S = [[7/30000, 8/30000], [8/30000, 13/30000]], mu = 10/30000
        // lambda = 50/73 ≈ 0.684931506849
        // shrunk(A, A) ≈ 0.000301826484, shrunk(B, B) ≈ 0.000364840183, shrunk(A, B) ≈ 0.000084018265
        let mut cov_ab = 0.0;
        let mut cov_ba = 0.0;
        let mut var_a = 0.0;
        let mut var_b = 0.0;
        for (s1, s2, cov) in rows {
            if s1 == "A" && s2 == "A" {
                var_a = cov;
            } else if s1 == "B" && s2 == "B" {
                var_b = cov;
            } else if s1 == "A" && s2 == "B" {
                cov_ab = cov;
            } else if s1 == "B" && s2 == "A" {
                cov_ba = cov;
            }
        }

        assert!((var_a - 0.000301826484).abs() < 1e-9);
        assert!((var_b - 0.000364840183).abs() < 1e-9);
        assert!((cov_ab - 0.000084018265).abs() < 1e-9);
        assert!((cov_ab - cov_ba).abs() < 1e-15);
    }
}

#[cfg(test)]
mod unit_tests {
    use super::*;

    #[test]
    fn sample_covariance_preserves_small_variances_after_translation() {
        let mut x = DMatrix::from_column_slice(3, 2, &[-1e-12, 0., 1e-12, 1e-12, -2e-12, 1e-12]);
        let baseline = sample_covariance(x.clone());
        x.column_mut(0).add_scalar_mut(0.001);
        let cov = sample_covariance(x);
        assert!((cov[(0, 0)] / 1e-24 - 1.0).abs() < 1e-6);
        assert!((&cov - baseline).norm() < 1e-30);
        assert_eq!(cov, cov.transpose());
        assert!(cov.cholesky().is_some());
    }

    #[test]
    fn constant_columns_center_exactly() {
        assert_eq!(
            sample_covariance(DMatrix::from_element(100, 2, 0.1)),
            DMatrix::zeros(2, 2)
        );
    }

    #[test]
    fn test_shrinkage_cov_lw_exact_2x3() {
        let returns = DMatrix::from_row_slice(3, 2, &[0.01, 0.02, 0.02, 0.01, -0.01, -0.02]);
        let shrunk = compute_shrinkage_cov_lw_from_matrix(returns).unwrap();

        // Exact values with var_multiplier = T / (T - 1)^3:
        // lambda = 50 / 73 ≈ 0.684931506849
        assert!((shrunk[(0, 0)] - 0.000301826484).abs() < 1e-9);
        assert!((shrunk[(1, 1)] - 0.000364840183).abs() < 1e-9);
        assert!((shrunk[(0, 1)] - 0.000084018265).abs() < 1e-9);
        assert!((shrunk[(0, 1)] - shrunk[(1, 0)]).abs() < 1e-15);

        // Shrinkage towards mu * I preserves matrix trace exactly:
        // tr(S) = 7/30000 + 13/30000 = 20/30000
        let trace = shrunk[(0, 0)] + shrunk[(1, 1)];
        assert!((trace - (20.0 / 30_000.0)).abs() < 1e-12);
    }

    #[test]
    fn test_shrinkage_cov_lw_exact_2x5() {
        let returns = DMatrix::from_row_slice(
            5,
            2,
            &[
                0.01, 0.02, 0.03, 0.06, -0.02, -0.04, 0.04, 0.05, -0.01, -0.04,
            ],
        );
        let shrunk = compute_shrinkage_cov_lw_from_matrix(returns).unwrap();

        // Exact analytical values (lambda ≈ 0.142586416010):
        assert!((shrunk[(0, 0)] - 0.000767633793).abs() < 1e-9);
        assert!((shrunk[(1, 1)] - 0.002182366207).abs() < 1e-9);
        assert!((shrunk[(0, 1)] - 0.001007460961).abs() < 1e-9);
        assert!((shrunk[(0, 1)] - shrunk[(1, 0)]).abs() < 1e-15);

        // Trace preservation: tr(S) = 0.00065 + 0.00230 = 0.00295
        assert!(((shrunk[(0, 0)] + shrunk[(1, 1)]) - 0.00295).abs() < 1e-12);
    }

    #[test]
    fn test_shrinkage_cov_lw_large_t_consistency() {
        // Deterministic LCG + Box-Muller for 1000 observations of 3 correlated assets
        let t_obs = 1000;
        let n_assets = 3;
        let mut seed: u64 = 42;
        let mut next_uniform = || -> f64 {
            seed = seed
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (seed >> 11) as f64 / (1u64 << 53) as f64
        };
        let mut next_normal = || -> f64 {
            let u1 = next_uniform().max(1e-15);
            let u2 = next_uniform();
            (-2.0 * u1.ln()).sqrt() * (2.0 * std::f64::consts::PI * u2).cos()
        };

        let mut data = Vec::with_capacity(t_obs * n_assets);
        for _ in 0..t_obs {
            let z1 = next_normal();
            let z2 = next_normal();
            let z3 = next_normal();
            let r1 = 0.01 * z1;
            let r2 = 0.02 * (0.6 * z1 + 0.8 * z2);
            let r3 = 0.04 * (0.3 * z1 + 0.2 * z2 + (1.0 - 0.09 - 0.04_f64).sqrt() * z3);
            data.push(r1);
            data.push(r2);
            data.push(r3);
        }

        let returns = DMatrix::from_row_slice(t_obs, n_assets, &data);

        // Compute sample covariance for comparison
        let mut centered = returns.clone();
        for j in 0..n_assets {
            let mean = centered.column(j).sum() / (t_obs as f64);
            for i in 0..t_obs {
                centered[(i, j)] -= mean;
            }
        }
        let sample_cov = centered.tr_mul(&centered) / ((t_obs - 1) as f64);

        let shrunk = compute_shrinkage_cov_lw_from_matrix(returns).unwrap();

        // With T = 1000, shrinkage intensity lambda is ~0.005, so off-diagonal
        // covariance must closely track sample_cov (the previous T/(T-1)^2 bug
        // drove lambda to 1.0 and collapsed all off-diagonals to 0.0).
        let implied_lambda = 1.0 - (shrunk[(0, 1)] / sample_cov[(0, 1)]);
        assert!(
            implied_lambda > 0.0 && implied_lambda < 0.02,
            "Expected small shrinkage intensity for T=1000, got {}",
            implied_lambda
        );
        assert!(
            (shrunk[(0, 1)] - sample_cov[(0, 1)]).abs() / sample_cov[(0, 1)].abs() < 0.02,
            "Off-diagonal covariance should be closely preserved for T=1000"
        );

        // Verify symmetry and trace preservation
        let sample_trace: f64 = (0..n_assets).map(|i| sample_cov[(i, i)]).sum();
        let shrunk_trace: f64 = (0..n_assets).map(|i| shrunk[(i, i)]).sum();
        assert!((sample_trace - shrunk_trace).abs() < 1e-12);
        for i in 0..n_assets {
            for j in (i + 1)..n_assets {
                assert!((shrunk[(i, j)] - shrunk[(j, i)]).abs() < 1e-15);
            }
        }
    }

    #[test]
    fn test_shrinkage_cov_lw_identity_target() {
        // Sample covariance is already an exact scaled identity: S = (0.0004 / 3) * I
        let returns =
            DMatrix::from_row_slice(4, 2, &[0.01, 0.01, 0.01, -0.01, -0.01, 0.01, -0.01, -0.01]);
        let shrunk = compute_shrinkage_cov_lw_from_matrix(returns).unwrap();
        let expected_var = 0.0004 / 3.0;

        assert!((shrunk[(0, 0)] - expected_var).abs() < 1e-12);
        assert!((shrunk[(1, 1)] - expected_var).abs() < 1e-12);
        assert!(shrunk[(0, 1)].abs() < 1e-15);
        assert!(shrunk[(1, 0)].abs() < 1e-15);
    }

    #[test]
    fn test_shrinkage_cov_lw_validation() {
        let too_few_dates = DMatrix::from_row_slice(2, 2, &[0.01, 0.02, 0.02, 0.01]);
        assert!(compute_shrinkage_cov_lw_from_matrix(too_few_dates).is_err());

        let too_few_assets = DMatrix::from_row_slice(3, 1, &[0.01, 0.02, -0.01]);
        assert!(compute_shrinkage_cov_lw_from_matrix(too_few_assets).is_err());
    }
}
