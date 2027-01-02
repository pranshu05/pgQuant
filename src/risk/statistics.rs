use pgrx::prelude::*;
use statrs::distribution::{ChiSquared, ContinuousCDF};

/// Computes the Jarque-Bera normality test using population
/// central moments, matching the Cornish-Fisher convention.
pub fn compute_jarque_bera(returns: &[f64]) -> Result<(f64, f64, f64, f64), &'static str> {
    if returns.len() < 4 {
        return Err("Jarque-Bera requires at least four returns");
    }

    if returns.iter().any(|r| !r.is_finite()) {
        return Err("Returns array cannot contain NaN or infinite values");
    }

    if returns.iter().all(|&r| r == returns[0]) {
        return Err("Standard deviation must be strictly positive and finite");
    }

    let n = returns.len() as f64;
    let mean = returns.iter().sum::<f64>() / n;

    let variance = returns.iter().map(|x| (x - mean).powi(2)).sum::<f64>() / n;

    let scale = variance.sqrt();

    if scale <= 0.0 || !scale.is_finite() {
        return Err("Standard deviation must be strictly positive and finite");
    }

    let mut third = 0.0;
    let mut fourth = 0.0;

    for x in returns {
        let u = (x - mean) / scale;
        third += u.powi(3);
        fourth += u.powi(4);
    }

    let skewness = third / n;
    let excess_kurtosis = fourth / n - 3.0;

    let statistic = (n / 6.0) * (skewness.powi(2) + excess_kurtosis.powi(2) / 4.0);

    if !statistic.is_finite() {
        return Err("Jarque-Bera statistic must be finite");
    }

    let p_value = (-statistic / 2.0).exp();

    Ok((statistic, p_value, skewness, excess_kurtosis))
}

/// Tests the normality of an iid return series.
///
/// Uses population moments and the asymptotic chi-squared
/// distribution with two degrees of freedom. Its upper-tail
/// probability is computed directly as exp(-JB / 2).
/// The p-value may underflow to zero for large statistics.
#[pg_extern]
pub fn pgquant_jarque_bera(
    returns: Vec<f64>,
) -> TableIterator<
    'static,
    (
        name!(statistic, f64),
        name!(p_value, f64),
        name!(skewness, f64),
        name!(excess_kurtosis, f64),
    ),
> {
    let result = compute_jarque_bera(&returns).unwrap_or_else(|e| pgrx::error!("{}", e));

    TableIterator::new(std::iter::once(result))
}

fn compute_ljung_box(returns: &[f64], lags: i32, squared: bool) -> Result<(f64, f64, i32), String> {
    let n = i32::try_from(returns.len()).map_err(|_| "Too many returns")?;
    if n < 3 {
        return Err("At least 3 returns are required".into());
    }
    if lags < 1 || lags >= n {
        return Err(format!(
            "Lags must satisfy 1 <= lags < n (lags = {lags}, n = {n})"
        ));
    }
    if returns.iter().any(|value| !value.is_finite()) {
        return Err("Returns must contain only finite values".into());
    }

    // Rescaling leaves autocorrelations unchanged and avoids overflow when squaring.
    let scale = returns.iter().map(|value| value.abs()).fold(0.0, f64::max);
    if scale == 0.0 {
        return Err("The tested series must have nonzero variance".into());
    }
    let mut values: Vec<_> = returns
        .iter()
        .map(|value| {
            let scaled = value / scale;
            if squared {
                scaled * scaled
            } else {
                scaled
            }
        })
        .collect();

    // Shift before taking the mean so near-constant inputs retain their deviations.
    let first = values[0];
    for value in &mut values {
        *value -= first;
    }
    let sample_size = f64::from(n);
    let mean = values.iter().sum::<f64>() / sample_size;
    for value in &mut values {
        *value -= mean;
    }
    let sum_squares = values.iter().map(|value| value * value).sum::<f64>();
    if sum_squares == 0.0 {
        return Err("The tested series must have nonzero variance".into());
    }

    let weighted_sum = (1..=lags)
        .map(|lag| {
            let cross_products = values[lag as usize..]
                .iter()
                .zip(&values)
                .map(|(later, earlier)| later * earlier)
                .sum::<f64>();
            let autocorrelation = cross_products / sum_squares;
            autocorrelation.powi(2) / f64::from(n - lag)
        })
        .sum::<f64>();
    let statistic = sample_size * (sample_size + 2.0) * weighted_sum;
    let distribution = ChiSquared::new(f64::from(lags)).expect("validated positive lag count");
    Ok((statistic, distribution.sf(statistic), n))
}

/// Test autocorrelation jointly across lags 1 through `lags` in an ordered
/// return series. Set `squared` to test squared returns for volatility clustering.
/// The p-value uses the upper tail of the asymptotic chi-squared distribution.
#[pg_extern]
pub fn pgquant_ljung_box(
    returns: Vec<f64>,
    lags: default!(i32, 10),
    squared: default!(bool, false),
) -> TableIterator<
    'static,
    (
        name!(statistic, f64),
        name!(p_value, f64),
        name!(lags, i32),
        name!(n, i32),
    ),
> {
    let (statistic, p_value, n) =
        compute_ljung_box(&returns, lags, squared).unwrap_or_else(|message| error!("{message}"));
    TableIterator::once((statistic, p_value, lags, n))
}

fn compute_autocorr(returns: &[f64], max_lag: i32) -> Result<Vec<(i32, f64, f64)>, String> {
    let n = returns.len();

    if n < 4 {
        return Err("Autocorrelation requires at least four returns".into());
    }

    if max_lag < 1 || max_lag as usize >= n {
        return Err(format!(
            "Maximum lag must satisfy 1 <= max_lag < n (max_lag = {max_lag}, n = {n})"
        ));
    }

    if returns.iter().any(|value| !value.is_finite()) {
        return Err("Returns array cannot contain NaN or infinite values".into());
    }

    let scale = returns
        .iter()
        .map(|value| value.abs())
        .fold(0.0_f64, f64::max);

    if scale == 0.0 || returns.iter().all(|value| *value == returns[0]) {
        return Err("Autocorrelation is undefined for a constant series".into());
    }

    let scaled: Vec<f64> = returns.iter().map(|value| value / scale).collect();
    let mean = scaled.iter().sum::<f64>() / n as f64;

    let centered: Vec<f64> = scaled.iter().map(|value| value - mean).collect();

    let denominator = centered.iter().map(|value| value * value).sum::<f64>();

    if denominator <= 0.0 || !denominator.is_finite() {
        return Err("Autocorrelation requires positive finite variance".into());
    }

    let band = 1.96 / (n as f64).sqrt();
    let mut rows = Vec::with_capacity(max_lag as usize + 1);

    rows.push((0, 1.0, band));

    for lag in 1..=max_lag as usize {
        let numerator = centered[lag..]
            .iter()
            .zip(&centered[..n - lag])
            .map(|(a, b)| a * b)
            .sum::<f64>();

        rows.push((lag as i32, numerator / denominator, band));
    }

    Ok(rows)
}

/// Computes the biased sample autocorrelation function.
///
/// Returns lags zero through max_lag and the approximate
/// white-noise confidence bound 1.96 / sqrt(n).
/// Observations must be supplied in chronological order.
#[pg_extern]
pub fn pgquant_autocorr(
    returns: Vec<f64>,
    max_lag: default!(i32, 10),
) -> TableIterator<'static, (name!(lag, i32), name!(acf, f64), name!(band, f64))> {
    let rows = compute_autocorr(&returns, max_lag).unwrap_or_else(|message| error!("{message}"));

    TableIterator::new(rows.into_iter())
}

#[cfg(test)]
mod unit_tests {
    use super::*;

    fn assert_close(actual: f64, expected: f64) {
        assert!(
            (actual - expected).abs() < 1e-12,
            "expected {expected}, got {actual}"
        );
    }

    #[test]
    fn test_jarque_bera_normal_moments() {
        // Symmetric fixture with mean 0, variance 1,
        // skewness 0 and excess kurtosis 0.
        let a = 3.0_f64.sqrt();
        let returns = [-a, 0.0, 0.0, 0.0, 0.0, a];

        let (jb, p, skew, excess) = compute_jarque_bera(&returns).unwrap();

        assert_close(jb, 0.0);
        assert_close(p, 1.0);
        assert_close(skew, 0.0);
        assert_close(excess, 0.0);
    }

    #[test]
    fn test_jarque_bera_hand_calculation() {
        // For [0, 0, 0, 4]:
        // mean = 1, m2 = 3, m3 = 6, m4 = 21.
        // S = 2/sqrt(3), K = -2/3.
        // JB = (4/6) * (4/3 + 1/9) = 26/27.
        let returns = [0.0, 0.0, 0.0, 4.0];

        let (jb, p, skew, excess) = compute_jarque_bera(&returns).unwrap();

        assert_close(jb, 26.0 / 27.0);
        assert_close(p, (-13.0_f64 / 27.0).exp());
        assert_close(skew, 2.0 / 3.0_f64.sqrt());
        assert_close(excess, -2.0 / 3.0);
    }

    #[test]
    fn test_jarque_bera_scipy_reference() {
        // scipy.stats.jarque_bera:
        // statistic = 0.7763577529633241
        // pvalue = 0.6782910021038883
        // scipy.stats.skew (bias=True):
        // -0.7541811826357386
        // scipy.stats.kurtosis (fisher=True, bias=True):
        // -0.23219869492011957
        let returns = [0.01, -0.02, 0.03, -0.05, 0.02, 0.0, 0.01, -0.01];

        let (jb, p, skew, excess) = compute_jarque_bera(&returns).unwrap();

        assert_close(jb, 0.7763577529633241);
        assert_close(p, 0.6782910021038883);
        assert_close(skew, -0.7541811826357386);
        assert_close(excess, -0.23219869492011957);
    }

    #[test]
    fn test_jarque_bera_insufficient_returns() {
        assert_eq!(
            compute_jarque_bera(&[0.01, 0.02, 0.03]).unwrap_err(),
            "Jarque-Bera requires at least four returns"
        );
    }

    #[test]
    fn test_jarque_bera_constant_returns() {
        assert_eq!(
            compute_jarque_bera(&[0.01; 8]).unwrap_err(),
            "Standard deviation must be strictly positive and finite"
        );
    }

    #[test]
    fn test_jarque_bera_nonfinite_returns() {
        for invalid in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            assert_eq!(
                compute_jarque_bera(&[0.01, 0.02, 0.03, invalid]).unwrap_err(),
                "Returns array cannot contain NaN or infinite values"
            );
        }
    }

    #[test]
    fn test_jarque_bera_p_value_underflow() {
        let mut returns = vec![0.0; 1000];
        returns[999] = 1.0;

        let (jb, p, skew, excess) = compute_jarque_bera(&returns).unwrap();

        assert!(jb.is_finite());
        assert!(jb > 1500.0);
        assert!(skew.is_finite());
        assert!(excess.is_finite());
        assert_eq!(p, 0.0);
    }

    #[test]
    fn ljung_box_matches_hand_calculation() {
        let returns = [1.0, 3.0, 2.0, 5.0, 4.0, 7.0, 6.0, 8.0, 10.0, 9.0];
        let (statistic, p_value, n) = compute_ljung_box(&returns, 2, false).unwrap();

        // Mean = 5.5, sum of squared deviations = 82.5, and the two lagged
        // cross-product sums are 49.25 and 35.5. For df=2 the upper tail is exp(-Q/2).
        let expected_q = 122987.0 / 16335.0;
        assert_eq!(n, 10);
        assert!((statistic - expected_q).abs() < 1e-12);
        assert!((p_value - (-expected_q / 2.0_f64).exp()).abs() < 1e-12);
    }

    #[test]
    fn ljung_box_detects_negative_autocorrelation() {
        let returns = [1.0, -1.0].repeat(10);
        let (statistic, p_value, _) = compute_ljung_box(&returns, 1, false).unwrap();
        // Lag-one autocorrelation is -19/20.
        assert!((statistic - 20.9).abs() < 1e-12);
        assert!(p_value < 0.0001);
        assert!(compute_ljung_box(&returns, 1, true).is_err());
    }

    fn ar1_sample(n: usize, coefficient: f64, mut seed: u32) -> Vec<f64> {
        let mut previous = 0.0;
        (0..n)
            .map(|_| {
                seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                let noise = f64::from(seed) / 4_294_967_296.0 - 0.5;
                previous = coefficient * previous + noise;
                previous
            })
            .collect()
    }

    #[test]
    fn ljung_box_detects_moderate_positive_autocorrelation() {
        let returns = ar1_sample(200, 0.5, 1);
        let (statistic, p_value, _) = compute_ljung_box(&returns, 1, false).unwrap();
        let lag_one_magnitude = (statistic * 199.0 / (200.0 * 202.0)).sqrt();
        assert!((0.4..0.6).contains(&lag_one_magnitude));
        assert!(p_value < 1e-7);
    }

    #[test]
    fn ljung_box_can_distinguish_raw_and_squared_returns() {
        let returns = ar1_sample(40, 0.8, 7);

        // For this fixed AR(1) sample, the raw series rejects and the squared
        // series does not. This is a property of the fixture, not of AR(1) in general.
        assert!(compute_ljung_box(&returns, 2, false).unwrap().1 < 0.001);
        assert!(compute_ljung_box(&returns, 2, true).unwrap().1 > 0.2);
    }

    #[test]
    fn ljung_box_handles_extreme_scales_in_squared_mode() {
        let ordinary = [0.5, -1.0, 0.25, 0.125];
        let expected = compute_ljung_box(&ordinary, 1, true).unwrap();
        for scale in [f64::MAX, f64::MIN_POSITIVE] {
            assert_eq!(
                compute_ljung_box(&ordinary.map(|value| value * scale), 1, true).unwrap(),
                expected
            );
        }
    }

    #[test]
    fn autocorr_matches_hand_calculation() {
        let rows = compute_autocorr(&[1.0, 2.0, 3.0, 4.0], 3).unwrap();

        assert_eq!(rows.len(), 4);
        assert_eq!(rows[0], (0, 1.0, 0.98));

        for (i, expected) in [1.0, 0.25, -0.3, -0.45].iter().enumerate() {
            assert_eq!(rows[i].0, i as i32);
            assert_close(rows[i].1, *expected);
            assert_close(rows[i].2, 0.98);
        }
    }

    #[test]
    fn autocorr_matches_ar1_reference() {
        let returns = ar1_sample(10000, 0.6, 1);
        let rows = compute_autocorr(&returns, 5).unwrap();

        let n = returns.len();
        let mean = returns.iter().sum::<f64>() / n as f64;

        let variance = returns.iter().map(|r| (r - mean).powi(2)).sum::<f64>() / n as f64;

        assert_eq!(rows[0].1, 1.0);
        assert!((rows[1].1 - 0.6).abs() < 0.05);

        for (lag, acf, band) in rows {
            let k = lag as usize;

            let covariance = (k..n)
                .map(|i| (returns[i] - mean) * (returns[i - k] - mean))
                .sum::<f64>()
                / n as f64;

            assert_close(acf, covariance / variance);
            assert_close(band, 1.96 / (n as f64).sqrt());

            assert!((acf - 0.6_f64.powi(lag)).abs() < 0.05);
        }
    }

    #[test]
    fn autocorr_rejects_invalid_inputs() {
        assert_eq!(
            compute_autocorr(&[1.0, 2.0, 3.0], 1).unwrap_err(),
            "Autocorrelation requires at least four returns"
        );

        let returns = [1.0, 2.0, 3.0, 4.0];

        for lag in [-1, 0, 4, 5] {
            assert_eq!(
                compute_autocorr(&returns, lag).unwrap_err(),
                format!("Maximum lag must satisfy 1 <= max_lag < n (max_lag = {lag}, n = 4)")
            );
        }

        assert_eq!(
            compute_autocorr(&[1.0; 4], 1).unwrap_err(),
            "Autocorrelation is undefined for a constant series"
        );

        for invalid in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            assert_eq!(
                compute_autocorr(&[1.0, 2.0, 3.0, invalid], 1).unwrap_err(),
                "Returns array cannot contain NaN or infinite values"
            );
        }
    }

    #[test]
    fn autocorr_handles_extreme_scales() {
        let ordinary = [0.5, -1.0, 0.25, 0.125];
        let expected = compute_autocorr(&ordinary, 3).unwrap();

        for scale in [f64::MAX, f64::MIN_POSITIVE] {
            let scaled = ordinary.map(|value| value * scale);
            let actual = compute_autocorr(&scaled, 3).unwrap();

            for (a, b) in actual.iter().zip(&expected) {
                assert_eq!(a.0, b.0);
                assert_close(a.1, b.1);
                assert_close(a.2, b.2);
            }
        }
    }

    #[test]
    fn ljung_box_rejects_invalid_inputs() {
        assert!(compute_ljung_box(&[1.0, 2.0], 1, false).is_err());
        assert!(compute_ljung_box(&[1.0, 2.0, 3.0], 0, false).is_err());
        assert!(compute_ljung_box(&[1.0, 2.0, 3.0], 3, false).is_err());
        assert!(compute_ljung_box(&[1.0; 3], 1, false).is_err());
        assert!(compute_ljung_box(&[f64::NAN, 2.0, 3.0], 1, false).is_err());
        assert!(compute_ljung_box(&[f64::INFINITY, 2.0, 3.0], 1, true).is_err());
    }
}

#[cfg(feature = "pg_test")]
#[pg_schema]
mod tests {
    use pgrx::prelude::*;

    #[pg_test]
    fn test_jarque_bera_sql() {
        let valid = Spi::get_one::<bool>(
            "SELECT
                statistic >= 0
                AND statistic < 'Infinity'::float8
                AND p_value BETWEEN 0 AND 1
                AND abs(skewness) < 'Infinity'::float8
                AND abs(excess_kurtosis) < 'Infinity'::float8
             FROM pgquant_jarque_bera(
                ARRAY[0.01, -0.02, 0.03, -0.05,
                      0.02, 0.0, 0.01, -0.01]::float8[]
             )",
        )
        .unwrap();

        assert_eq!(valid, Some(true));
    }

    #[pg_test]
    fn test_jarque_bera_alias() {
        let matches = Spi::get_one::<bool>(
            "SELECT
                a.statistic = b.statistic
                AND a.p_value = b.p_value
                AND a.skewness = b.skewness
                AND a.excess_kurtosis = b.excess_kurtosis
             FROM pgquant_jarque_bera(
                ARRAY[0.01, -0.02, 0.03, -0.05,
                      0.02, 0.0, 0.01, -0.01]::float8[]
             ) a
             CROSS JOIN pgq_jarque_bera(
                ARRAY[0.01, -0.02, 0.03, -0.05,
                      0.02, 0.0, 0.01, -0.01]::float8[]
             ) b",
        )
        .unwrap();

        assert_eq!(matches, Some(true));
    }

    #[pg_test(error = "Jarque-Bera requires at least four returns")]
    fn test_jarque_bera_sql_insufficient_returns() {
        Spi::run(
            "SELECT * FROM pgquant_jarque_bera(
                ARRAY[0.01, 0.02, 0.03]::float8[]
             )",
        )
        .unwrap();
    }

    #[pg_test(error = "Standard deviation must be strictly positive and finite")]
    fn test_jarque_bera_sql_constant_returns() {
        Spi::run(
            "SELECT * FROM pgquant_jarque_bera(
                ARRAY[0.01, 0.01, 0.01, 0.01]::float8[]
             )",
        )
        .unwrap();
    }

    #[pg_test(error = "Returns array cannot contain NaN or infinite values")]
    fn test_jarque_bera_sql_nonfinite_returns() {
        Spi::run(
            "SELECT * FROM pgquant_jarque_bera(
                ARRAY[0.01, 0.02, 0.03, 'NaN'::float8]
             )",
        )
        .unwrap();
    }

    #[pg_test]
    fn test_ljung_box_sql() {
        let ok = Spi::get_one::<bool>(
            "SELECT abs(statistic - 7.529048056320784) < 1e-12
                    AND abs(p_value - 0.023178641991038317) < 1e-12
                    AND lags = 2 AND n = 10
             FROM pgquant_ljung_box(ARRAY[1,3,2,5,4,7,6,8,10,9]::float8[], 2)",
        )
        .unwrap();
        assert_eq!(ok, Some(true));
    }

    #[pg_test]
    fn test_ljung_box_alias_defaults_and_squared_mode() {
        let ok = Spi::get_one::<bool>(
            "WITH sample AS (SELECT ARRAY[1,-2,3,-4,5,-6,7,-8,9,-10,11]::float8[] AS r)
             SELECT a.lags = 10 AND a.n = 11 AND a.statistic = b.statistic
                    AND a.p_value = b.p_value AND abs(c.statistic - d.statistic) < 1e-12
                    AND abs(c.p_value - d.p_value) < 1e-12
             FROM sample,
                  LATERAL pgq_ljung_box(r) a,
                  LATERAL pgquant_ljung_box(r, 10, false) b,
                  LATERAL pgq_ljung_box(r, 2, true) c,
                  LATERAL pgquant_ljung_box(ARRAY[1,4,9,16,25,36,49,64,81,100,121]::float8[], 2) d",
        )
        .unwrap();
        assert_eq!(ok, Some(true));
    }

    #[pg_test]
    fn test_autocorr_sql() {
        let ok = Spi::get_one::<bool>(
            "SELECT count(*) = 4
                AND bool_and(abs(band - 0.98) < 1e-12)
                AND bool_and(abs(acf - CASE lag
                    WHEN 0 THEN 1.0
                    WHEN 1 THEN 0.25
                    WHEN 2 THEN -0.3
                    WHEN 3 THEN -0.45
                END) < 1e-12)
             FROM pgquant_autocorr(ARRAY[1,2,3,4]::float8[], 3)",
        )
        .unwrap();

        assert_eq!(ok, Some(true));
    }

    #[pg_test]
    fn test_autocorr_alias() {
        let ok = Spi::get_one::<bool>(
            "SELECT count(*) = 11
                AND bool_and(a.acf = b.acf AND a.band = b.band)
             FROM pgq_autocorr(
                 ARRAY[1,2,3,4,5,6,7,8,9,10,11]::float8[]
             ) a
             JOIN pgquant_autocorr(
                 ARRAY[1,2,3,4,5,6,7,8,9,10,11]::float8[], 10
             ) b USING (lag)",
        )
        .unwrap();

        assert_eq!(ok, Some(true));
    }

    #[pg_test(error = "Autocorrelation requires at least four returns")]
    fn test_autocorr_sql_short_sample() {
        Spi::run("SELECT * FROM pgquant_autocorr(ARRAY[1,2,3]::float8[], 1)").unwrap();
    }

    #[pg_test(error = "Autocorrelation is undefined for a constant series")]
    fn test_autocorr_sql_constant() {
        Spi::run("SELECT * FROM pgquant_autocorr(ARRAY[1,1,1,1]::float8[], 1)").unwrap();
    }

    #[pg_test(error = "Returns array cannot contain NaN or infinite values")]
    fn test_autocorr_sql_nonfinite() {
        Spi::run(
            "SELECT * FROM pgquant_autocorr(
                ARRAY[1,2,3,'NaN'::float8], 1
            )",
        )
        .unwrap();
    }

    #[pg_test(error = "Maximum lag must satisfy 1 <= max_lag < n (max_lag = 4, n = 4)")]
    fn test_autocorr_sql_invalid_lag() {
        Spi::run("SELECT * FROM pgquant_autocorr(ARRAY[1,2,3,4]::float8[], 4)").unwrap();
    }

    #[pg_test(error = "Lags must satisfy 1 <= lags < n (lags = 3, n = 3)")]
    fn test_ljung_box_invalid_lags() {
        let _ = Spi::get_one::<f64>(
            "SELECT statistic FROM pgquant_ljung_box(ARRAY[1,2,3]::float8[], 3)",
        );
    }
}
