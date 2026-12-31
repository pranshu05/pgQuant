use nalgebra::{DMatrix, SymmetricEigen};

#[derive(Debug, Clone, Copy)]
pub struct RmtSpectrum {
    pub lambda_plus: f64,
    pub n_signal: usize,
    pub n_noise: usize,
    pub n_symbols: usize,
    pub n_dates: usize,
}

fn validate_returns(x: &DMatrix<f64>) -> Result<(), String> {
    let (t, n) = x.shape();

    if n < 2 {
        return Err("Need at least 2 symbols to compute covariance".into());
    }

    if t < 2 {
        return Err("Need at least 2 overlapping dates to compute covariance".into());
    }

    if n >= t {
        return Err(format!(
            "RMT requires N < T: got {} symbols and {} dates",
            n, t
        ));
    }

    if x.iter().any(|value| !value.is_finite()) {
        return Err("RMT requires finite returns".into());
    }

    Ok(())
}

fn marchenko_pastur_upper(n: usize, t: usize) -> f64 {
    let q = n as f64 / t as f64;
    (1.0 + q.sqrt()).powi(2)
}

fn sample_correlation(returns: DMatrix<f64>) -> Result<(DMatrix<f64>, Vec<f64>), String> {
    validate_returns(&returns)?;

    let n = returns.ncols();
    let covariance = super::core::sample_covariance(returns);

    if covariance.iter().any(|v| !v.is_finite()) {
        return Err("RMT sample covariance must be finite".into());
    }

    let variances: Vec<f64> = (0..n).map(|i| covariance[(i, i)]).collect();

    if variances.iter().any(|v| *v <= 0.0) {
        return Err("RMT requires positive finite variance for every symbol".into());
    }

    let stddev: Vec<f64> = variances.iter().map(|v| v.sqrt()).collect();

    let mut correlation = DMatrix::identity(n, n);

    for i in 0..n {
        for j in (i + 1)..n {
            let value = covariance[(i, j)] / stddev[i] / stddev[j];

            if !value.is_finite() {
                return Err("RMT correlation must be finite".into());
            }

            correlation[(i, j)] = value;
            correlation[(j, i)] = value;
        }
    }

    Ok((correlation, stddev))
}

fn clip_correlation(
    correlation: DMatrix<f64>,
    n_dates: usize,
) -> Result<(DMatrix<f64>, RmtSpectrum), String> {
    let n = correlation.nrows();
    let lambda_plus = marchenko_pastur_upper(n, n_dates);

    let decomposition = SymmetricEigen::try_new(correlation, f64::EPSILON, n.saturating_mul(100))
        .ok_or_else(|| "RMT eigendecomposition failed to converge".to_string())?;

    let mut eigenvalues = decomposition.eigenvalues;
    let eigenvectors = decomposition.eigenvectors;

    if eigenvalues.iter().any(|v| !v.is_finite()) || eigenvectors.iter().any(|v| !v.is_finite()) {
        return Err("RMT eigendecomposition must be finite".into());
    }

    let n_signal = eigenvalues.iter().filter(|&&v| v > lambda_plus).count();

    let n_noise = n - n_signal;

    if n_noise > 0 {
        let noise_sum: f64 = eigenvalues.iter().filter(|&&v| v <= lambda_plus).sum();

        let noise_average = noise_sum / n_noise as f64;

        let tolerance = 8.0 * n as f64 * f64::EPSILON;
        if !noise_average.is_finite() || noise_average < -tolerance {
            return Err("RMT noise eigenvalue average is invalid".into());
        }

        for value in eigenvalues.iter_mut() {
            if *value <= lambda_plus {
                *value = noise_average.max(0.0);
            }
        }
    }

    let cleaned = &eigenvectors * DMatrix::from_diagonal(&eigenvalues) * eigenvectors.transpose();

    if cleaned.iter().any(|v| !v.is_finite()) {
        return Err("RMT cleaned correlation must be finite".into());
    }

    let spectrum = RmtSpectrum {
        lambda_plus,
        n_signal,
        n_noise,
        n_symbols: n,
        n_dates,
    };

    Ok((cleaned, spectrum))
}

fn restore_covariance(cleaned: DMatrix<f64>, stddev: &[f64]) -> Result<DMatrix<f64>, String> {
    let n = cleaned.nrows();

    let diagonal: Vec<f64> = (0..n).map(|i| cleaned[(i, i)]).collect();

    if diagonal.iter().any(|v| !v.is_finite() || *v <= 0.0) {
        return Err("RMT cleaned correlation requires positive finite diagonal values".into());
    }

    let scales: Vec<f64> = diagonal.iter().map(|v| v.sqrt()).collect();

    let mut covariance = DMatrix::zeros(n, n);

    for i in 0..n {
        covariance[(i, i)] = stddev[i] * stddev[i];

        for j in (i + 1)..n {
            let symmetric = 0.5 * cleaned[(i, j)] + 0.5 * cleaned[(j, i)];

            let correlation = symmetric / scales[i] / scales[j];
            let value = correlation * stddev[i] * stddev[j];

            covariance[(i, j)] = value;
            covariance[(j, i)] = value;
        }
    }

    if covariance.iter().any(|v| !v.is_finite()) {
        return Err("RMT cleaned covariance must be finite".into());
    }

    Ok(covariance)
}

/// Cleans sample covariance using Marchenko-Pastur eigenvalue clipping.
pub fn compute_cov_rmt_from_matrix(
    returns: DMatrix<f64>,
) -> Result<(DMatrix<f64>, RmtSpectrum), String> {
    let n_dates = returns.nrows();

    let (correlation, stddev) = sample_correlation(returns)?;
    let (cleaned, spectrum) = clip_correlation(correlation, n_dates)?;
    let covariance = restore_covariance(cleaned, &stddev)?;

    Ok((covariance, spectrum))
}

use super::core::{fetch_and_align_returns_with_validation, flatten_cov_matrix};
use pgrx::prelude::*;

/// Returns the covariance matrix cleaned using RMT eigenvalue clipping.
#[pg_extern]
pub fn pgquant_cov_rmt(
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
    let Some((symbols, _, returns)) =
        fetch_and_align_returns_with_validation(query, 2, "pgquant_cov_rmt")?
    else {
        return Ok(TableIterator::new(std::iter::empty()));
    };

    pgrx::check_for_interrupts!();

    let (covariance, _) =
        compute_cov_rmt_from_matrix(returns).unwrap_or_else(|e| pgrx::error!("{}", e));

    pgrx::check_for_interrupts!();

    Ok(TableIterator::new(flatten_cov_matrix(symbols, covariance)))
}

/// Reports the Marchenko-Pastur threshold and signal/noise counts.
#[pg_extern]
pub fn pgquant_rmt_spectrum(
    query: &str,
) -> Result<
    TableIterator<
        'static,
        (
            name!(lambda_plus, f64),
            name!(n_signal, i32),
            name!(n_noise, i32),
            name!(n_symbols, i32),
            name!(n_dates, i32),
        ),
    >,
    pgrx::spi::Error,
> {
    let Some((_, _, returns)) =
        fetch_and_align_returns_with_validation(query, 2, "pgquant_rmt_spectrum")?
    else {
        return Ok(TableIterator::new(std::iter::empty()));
    };

    let n_dates = returns.nrows();

    pgrx::check_for_interrupts!();

    let (correlation, _) = sample_correlation(returns).unwrap_or_else(|e| pgrx::error!("{}", e));

    let (_, spectrum) =
        clip_correlation(correlation, n_dates).unwrap_or_else(|e| pgrx::error!("{}", e));

    pgrx::check_for_interrupts!();

    let to_i32 = |value: usize| {
        i32::try_from(value).unwrap_or_else(|_| pgrx::error!("RMT count exceeds INTEGER range"))
    };

    Ok(TableIterator::once((
        spectrum.lambda_plus,
        to_i32(spectrum.n_signal),
        to_i32(spectrum.n_noise),
        to_i32(spectrum.n_symbols),
        to_i32(spectrum.n_dates),
    )))
}

#[cfg(test)]
mod unit_tests {
    use super::*;

    fn one_factor() -> DMatrix<f64> {
        DMatrix::from_fn(16, 3, |i, j| {
            let factor = if i % 2 == 0 { 1.0 } else { -1.0 };
            let noise = if (i >> (j + 1)) & 1 == 0 { 0.1 } else { -0.1 };

            (factor + noise) * (j + 1) as f64
        })
    }

    #[test]
    fn rmt_one_factor_spectrum() {
        let (_, spectrum) = compute_cov_rmt_from_matrix(one_factor()).unwrap();

        let expected = (1.0 + (3.0_f64 / 16.0).sqrt()).powi(2);

        assert!((spectrum.lambda_plus - expected).abs() < 1e-12);
        assert_eq!(spectrum.n_signal, 1);
        assert_eq!(spectrum.n_noise, 2);
        assert_eq!(spectrum.n_symbols, 3);
        assert_eq!(spectrum.n_dates, 16);
    }

    #[test]
    fn rmt_preserves_covariance_trace() {
        let returns = one_factor();
        let sample = super::super::core::sample_covariance(returns.clone());

        let (cleaned, _) = compute_cov_rmt_from_matrix(returns).unwrap();

        assert!((sample.trace() - cleaned.trace()).abs() < 1e-12);

        for i in 0..3 {
            assert!((sample[(i, i)] - cleaned[(i, i)]).abs() < 1e-12);
        }
    }

    #[test]
    fn rmt_symmetric_and_psd() {
        let (cleaned, _) = compute_cov_rmt_from_matrix(one_factor()).unwrap();

        for i in 0..3 {
            for j in 0..3 {
                assert_eq!(cleaned[(i, j)], cleaned[(j, i)]);
            }
        }

        let eigenvalues = SymmetricEigen::new(cleaned).eigenvalues;

        assert!(eigenvalues.iter().all(|v| *v >= -1e-12));
    }

    #[test]
    fn rmt_pure_noise() {
        let returns = DMatrix::from_fn(16, 3, |i, j| {
            let value = if (i >> j) & 1 == 0 { 1.0 } else { -1.0 };

            value * (j + 1) as f64
        });

        let (cleaned, spectrum) = compute_cov_rmt_from_matrix(returns).unwrap();

        assert_eq!(spectrum.n_signal, 0);
        assert_eq!(spectrum.n_noise, 3);

        for i in 0..3 {
            for j in 0..3 {
                if i != j {
                    assert!(cleaned[(i, j)].abs() < 1e-12);
                }
            }
        }
    }

    #[test]
    fn rmt_rejects_n_greater_or_equal_t() {
        for n in [3, 4] {
            let returns = DMatrix::from_element(3, n, 1.0);

            let error = compute_cov_rmt_from_matrix(returns).unwrap_err();

            assert!(error.contains("RMT requires N < T"));
            assert!(error.contains(&format!("{} symbols", n)));
            assert!(error.contains("3 dates"));
        }
    }
}

#[cfg(test)]
mod edge_case_tests {
    use super::*;

    #[test]
    fn rmt_rejects_constant_column() {
        let returns = DMatrix::from_fn(8, 2, |i, j| if j == 0 { 0.1 } else { i as f64 });

        let error = compute_cov_rmt_from_matrix(returns).unwrap_err();

        assert!(error.contains("positive finite variance"));
    }

    #[test]
    fn rmt_rejects_nonfinite_returns() {
        for invalid in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            let mut returns = DMatrix::from_fn(8, 2, |i, j| (i + j) as f64);

            returns[(0, 0)] = invalid;

            let error = compute_cov_rmt_from_matrix(returns).unwrap_err();

            assert!(error.contains("finite returns"));
        }
    }

    #[test]
    fn rmt_rejects_single_symbol() {
        let returns = DMatrix::from_element(8, 1, 1.0);

        let error = compute_cov_rmt_from_matrix(returns).unwrap_err();

        assert!(error.contains("at least 2 symbols"));
    }

    #[test]
    fn rmt_rejects_insufficient_dates() {
        let returns = DMatrix::from_element(1, 2, 1.0);

        let error = compute_cov_rmt_from_matrix(returns).unwrap_err();

        assert!(error.contains("at least 2 overlapping dates"));
    }

    #[test]
    fn rmt_removes_nonzero_noise_correlation() {
        let returns = DMatrix::from_fn(16, 2, |i, j| {
            let a = if i & 1 == 0 { 1.0 } else { -1.0 };
            let b = if i & 2 == 0 { 1.0 } else { -1.0 };

            if j == 0 {
                a
            } else {
                0.3 * a + b
            }
        });

        let sample = super::super::core::sample_covariance(returns.clone());

        assert!(sample[(0, 1)].abs() > 0.1);

        let (cleaned, spectrum) = compute_cov_rmt_from_matrix(returns).unwrap();

        assert_eq!(spectrum.n_signal, 0);
        assert_eq!(spectrum.n_noise, 2);
        assert!(cleaned[(0, 1)].abs() < 1e-12);
        assert!((cleaned.trace() - sample.trace()).abs() < 1e-12);
    }
}

#[cfg(feature = "pg_test")]
#[pg_schema]
mod tests {
    use super::*;

    const PANEL: &str = "
        SELECT s, DATE '2026-01-01' + i, r::float8
        FROM (VALUES
            ('A',0,-2), ('B',0,-4),
            ('A',1,-1), ('B',1,-2),
            ('A',2,0),  ('B',2,0),
            ('A',3,1),  ('B',3,2),
            ('A',4,2),  ('B',4,4),
            ('A',5,3),  ('B',5,6)
        ) AS v(s,i,r)";

    #[pg_test]
    fn pg_rmt_public_functions() {
        let covariance: Vec<_> = pgquant_cov_rmt(PANEL).unwrap().collect();

        assert_eq!(covariance.len(), 4);

        let spectrum = pgquant_rmt_spectrum(PANEL).unwrap().next().unwrap();

        let expected = (1.0 + (2.0_f64 / 6.0).sqrt()).powi(2);

        assert!((spectrum.0 - expected).abs() < 1e-12);
        assert_eq!(spectrum.1, 0);
        assert_eq!(spectrum.2, 2);
        assert_eq!(spectrum.3, 2);
        assert_eq!(spectrum.4, 6);
    }

    #[pg_test]
    fn pg_rmt_alias_equivalence() {
        for (main, alias) in [
            ("pgquant_cov_rmt", "pgq_cov_rmt"),
            ("pgquant_rmt_spectrum", "pgq_rmt_spectrum"),
        ] {
            let sql = format!(
                "WITH a AS (
                    SELECT * FROM {main}($panel${PANEL}$panel$)
                ), b AS (
                    SELECT * FROM {alias}($panel${PANEL}$panel$)
                )
                SELECT
                    (SELECT count(*) FROM a) > 0
                    AND NOT EXISTS (
                        SELECT * FROM a EXCEPT ALL SELECT * FROM b
                    )
                    AND NOT EXISTS (
                        SELECT * FROM b EXCEPT ALL SELECT * FROM a
                    )"
            );

            assert_eq!(Spi::get_one::<bool>(&sql).unwrap(), Some(true));
        }
    }

    #[pg_test]
    fn pg_rmt_empty_input() {
        let query = "SELECT ''::text, CURRENT_DATE, 0::float8 WHERE false";

        assert_eq!(pgquant_cov_rmt(query).unwrap().count(), 0);
        assert_eq!(pgquant_rmt_spectrum(query).unwrap().count(), 0);
    }

    #[pg_test]
    fn pg_rmt_incomplete_panel() {
        let query = format!("{PANEL} UNION ALL SELECT 'A', DATE '2026-02-01', 9999::float8");

        let expected: Vec<_> = pgquant_cov_rmt(PANEL).unwrap().collect();

        let actual: Vec<_> = pgquant_cov_rmt(&query).unwrap().collect();

        assert_eq!(actual, expected);

        let spectrum = pgquant_rmt_spectrum(&query).unwrap().next().unwrap();

        assert_eq!(spectrum.4, 6);
    }

    #[pg_test(error = "pgquant_cov_rmt: duplicate symbol/date pair for A on 2026-01-01")]
    fn pg_rmt_duplicate_input() {
        let query = format!("{PANEL} UNION ALL SELECT 'A', DATE '2026-01-01', 1::float8");

        let _ = pgquant_cov_rmt(&query);
    }

    #[pg_test(error = "pgquant_cov_rmt: Returns must contain only finite values")]
    fn pg_rmt_nonfinite_input() {
        let query = format!("{PANEL} UNION ALL SELECT 'A', DATE '2026-02-01', 'NaN'::float8");

        let _ = pgquant_cov_rmt(&query);
    }

    #[pg_test(error = "value column cannot be null")]
    fn pg_rmt_null_input() {
        let query = format!("{PANEL} UNION ALL SELECT 'A', DATE '2026-02-01', NULL::float8");

        let _ = pgquant_cov_rmt(&query);
    }

    #[pg_test(error = "RMT requires positive finite variance for every symbol")]
    fn pg_rmt_constant_column() {
        let query = "
            SELECT s, DATE '2026-01-01' + i,
                CASE WHEN s = 'A' THEN 0.1 ELSE i END::float8
            FROM unnest(ARRAY['A','B']) AS u(s)
            CROSS JOIN generate_series(0,5) AS g(i)";

        let _ = pgquant_cov_rmt(query);
    }

    #[pg_test(error = "RMT requires N < T: got 2 symbols and 2 dates")]
    fn pg_rmt_invalid_dimensions() {
        let query = "
            SELECT s, DATE '2026-01-01' + i, i::float8
            FROM unnest(ARRAY['A','B']) AS u(s)
            CROSS JOIN generate_series(0,1) AS g(i)";

        let _ = pgquant_rmt_spectrum(query);
    }
}

#[cfg(test)]
mod numerical_tests {
    use super::*;

    #[test]
    fn rmt_perfectly_correlated_assets() {
        let returns = DMatrix::from_fn(32, 3, |i, j| (i as f64 - 15.5) * (j + 1) as f64);

        let sample = super::super::core::sample_covariance(returns.clone());

        let (cleaned, spectrum) = compute_cov_rmt_from_matrix(returns).unwrap();

        assert_eq!(spectrum.n_signal, 1);
        assert_eq!(spectrum.n_noise, 2);

        for i in 0..3 {
            for j in 0..3 {
                assert!((cleaned[(i, j)] - sample[(i, j)]).abs() < 1e-10);
            }
        }
    }

    #[test]
    fn rmt_preserves_unequal_variances() {
        let returns = DMatrix::from_fn(32, 3, |i, j| {
            let factor = if i & 1 == 0 { 1.0 } else { -1.0 };
            let noise = if (i >> (j + 1)) & 1 == 0 { 1.0 } else { -1.0 };

            let scale = (j + 1) as f64;
            scale * (factor + 0.1 * scale * noise)
        });

        let sample = super::super::core::sample_covariance(returns.clone());

        let (cleaned, spectrum) = compute_cov_rmt_from_matrix(returns).unwrap();

        assert_eq!(spectrum.n_signal, 1);
        assert!((sample.trace() - cleaned.trace()).abs() < 1e-12);

        for i in 0..3 {
            assert!((sample[(i, i)] - cleaned[(i, i)]).abs() < 1e-12);
        }

        let eigenvalues = SymmetricEigen::new(cleaned).eigenvalues;
        assert!(eigenvalues.iter().all(|v| *v >= -1e-12));
    }
}
