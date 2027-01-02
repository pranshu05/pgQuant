use nalgebra::{DMatrix, DVector};
use pgrx::prelude::*;

/// MacKinnon's response-surface coefficients for the Dickey-Fuller t-statistic
/// with a constant and no trend, one row per level: 1%, 5% and 10%. Each row is
/// `[b_inf, b_1, b_2, b_3]` in `cv(N) = b_inf + b_1/N + b_2/N^2 + b_3/N^3`.
///
/// Source: J. G. MacKinnon, "Critical Values for Cointegration Tests", Queen's
/// Economics Department Working Paper 1227 (2010), Table 2, rows `N = 1`,
/// variant `c`. The table leaves the cubic term of the 10% row blank, meaning
/// that it was not needed, so it is zero here.
/// <https://www.econ.queensu.ca/sites/econ.queensu.ca/files/qed_wp_1227.pdf>
const MACKINNON_CONSTANT: [[f64; 4]; 3] = [
    [-3.43035, -6.5393, -16.786, -79.433],
    [-2.86154, -2.8903, -4.234, -40.040],
    [-2.56677, -1.5384, -2.809, 0.0],
];

/// The smallest sample that MacKinnon simulated to fit the response surface.
const MIN_OBSERVATIONS: usize = 20;

/// The most values the regression may hold, as observations times columns. It
/// keeps memory to tens of megabytes and the QR decomposition to about a second,
/// so a long series with many lags cannot exhaust the server.
const MAX_REGRESSION_VALUES: usize = 5_000_000;

/// Below this, relative to the size of the data, a sum of squares is rounding
/// error rather than variation.
const RELATIVE_TOLERANCE: f64 = 1e-12;

/// A column whose values move by less than this, relative to the largest of
/// them, moves by rounding error only: a few units in the last place.
const RESOLUTION: f64 = 64.0 * f64::EPSILON;

/// Result of an augmented Dickey-Fuller test.
#[derive(Debug, Clone, PartialEq)]
pub struct AdfTestResult {
    pub statistic: f64,
    pub lags: i32,
    pub n_obs: i32,
    pub critical_1pct: f64,
    pub critical_5pct: f64,
    pub critical_10pct: f64,
    pub stationary_5pct: bool,
}

/// MacKinnon's critical values at 1%, 5% and 10% for `n_obs` observations.
fn critical_values(n_obs: usize) -> [f64; 3] {
    let inverse = 1.0 / n_obs as f64;
    MACKINNON_CONSTANT.map(|[b0, b1, b2, b3]| b0 + inverse * (b1 + inverse * (b2 + inverse * b3)))
}

/// Subtracts the mean, which is the same as having a constant in the regression.
///
/// The second pass removes the rounding error of the first mean. It matters
/// when the level is large next to the variation: for values near 1e9, the
/// first mean is off by about 1e-7, which would shift every centred value.
fn centered(values: impl Iterator<Item = f64>) -> DVector<f64> {
    let mut column = DVector::from_vec(values.collect());
    for _ in 0..2 {
        let mean = column.mean();
        column.add_scalar_mut(-mean);
    }
    column
}

/// The largest absolute value, which sets how finely a column can vary.
fn max_abs(values: impl Iterator<Item = f64>) -> f64 {
    values.fold(0.0_f64, |max, value| max.max(value.abs()))
}

/// The t-statistic of `gamma` in
/// `Δy_t = gamma * y_{t-1} + sum(delta_i * Δy_{t-i}) + c + e_t`.
///
/// The caller makes sure that there are more observations than coefficients.
fn adf_statistic(series: &[f64], lags: usize) -> Result<f64, &'static str> {
    const SINGULAR: &str =
        "Series must vary: the lagged level does not move by more than rounding \
         error, or it is collinear with the lagged differences";

    // The statistic does not depend on the scale. Dividing by a power of two
    // keeps the squares finite without rounding any value, so a small
    // variation on a large level survives.
    let largest = max_abs(series.iter().copied());
    if largest == 0.0 {
        return Err(SINGULAR);
    }
    let scale = 2.0_f64.powi(largest.log2().floor() as i32);
    let y: Vec<f64> = series.iter().map(|value| value / scale).collect();
    let dy: Vec<f64> = y.windows(2).map(|pair| pair[1] - pair[0]).collect();
    let n = dy.len() - lags;
    let sqrt_n = (n as f64).sqrt();

    // The level comes last, so that the last step of the QR decomposition holds
    // what it explains beyond the lagged differences.
    let mut raw_columns: Vec<&[f64]> = (1..=lags)
        .map(|lag| &dy[lags - lag..lags - lag + n])
        .collect();
    raw_columns.push(&y[lags..lags + n]);
    let mut columns = Vec::with_capacity(raw_columns.len());
    for raw in raw_columns {
        let mut column = centered(raw.iter().copied());
        let norm = column.norm();
        // Measured against the column's own values rather than the whole
        // series, so a large level does not hide a small variation.
        if norm <= RESOLUTION * max_abs(raw.iter().copied()) * sqrt_n {
            return Err(SINGULAR);
        }
        column /= norm;
        columns.push(column);
    }

    let k = columns.len();
    let qr = DMatrix::from_columns(&columns).qr();
    let (q, r) = (qr.q(), qr.r());
    if (0..k).any(|i| r[(i, i)].abs() <= RELATIVE_TOLERANCE) {
        return Err(SINGULAR);
    }

    let response = centered(dy[lags..].iter().copied());
    let explained = q.transpose() * &response;
    let residuals = &response - &q * &explained;
    let exact = RESOLUTION * max_abs(dy[lags..].iter().copied()) * sqrt_n;
    if residuals.norm() <= exact.max(RELATIVE_TOLERANCE * response.norm()) {
        return Err("Series is fitted exactly: the residual variance is zero");
    }
    let residual_std_error = residuals.norm() / ((n - k - 1) as f64).sqrt();

    Ok(explained[k - 1] * r[(k - 1, k - 1)].signum() / residual_std_error)
}

/// Standalone mathematical computation for the augmented Dickey-Fuller test
/// with a constant and no trend.
///
/// `lags` is the number of lagged differences in the regression, so zero gives
/// the plain Dickey-Fuller test. The regression uses `series.len() - 1 - lags`
/// observations. The null hypothesis is a unit root, and only a statistic below
/// a critical value rejects it.
///
/// Errors when fewer than [`MIN_OBSERVATIONS`] observations are left, because
/// the critical values were never fitted there, when there are not enough of
/// them to estimate every coefficient, and when the regression is singular.
pub fn compute_adf_test(series: &[f64], lags: i32) -> Result<AdfTestResult, String> {
    if series.iter().any(|value| !value.is_finite()) {
        return Err("Series cannot contain NaN or infinite values".to_string());
    }
    let length = series.len();
    if length < MIN_OBSERVATIONS + 1 {
        return Err(format!(
            "Series needs at least {} values: got {length}",
            MIN_OBSERVATIONS + 1
        ));
    }
    // One value is lost to differencing. What is left has to cover the lagged
    // differences, the level, the constant and one degree of freedom.
    let max_lags = (length - 1 - MIN_OBSERVATIONS)
        .min((length - 4) / 2)
        .min((MAX_REGRESSION_VALUES / length).saturating_sub(1));
    let lag_count = usize::try_from(lags)
        .ok()
        .filter(|count| *count <= max_lags)
        .ok_or_else(|| {
            format!("Lags must be between 0 and {max_lags} for {length} values: got {lags}")
        })?;

    let statistic = adf_statistic(series, lag_count)?;
    let n_obs = length - 1 - lag_count;
    let [critical_1pct, critical_5pct, critical_10pct] = critical_values(n_obs);

    Ok(AdfTestResult {
        statistic,
        lags,
        n_obs: n_obs as i32,
        critical_1pct,
        critical_5pct,
        critical_10pct,
        stationary_5pct: statistic < critical_5pct,
    })
}

/// Augmented Dickey-Fuller test for a unit root, with a constant and no trend.
///
/// `lags` is the number of lagged differences in the regression. `n_obs` is the
/// number of observations the regression used, which is `lags + 1` fewer than
/// the series has.
///
/// The null hypothesis is a unit root. The test is one-sided: `stationary_5pct`
/// is `statistic < critical_5pct`, and a large positive statistic is evidence
/// for a unit root. The statistic does not follow a Student-t distribution, so
/// compare it with the returned critical values only. They come from MacKinnon
/// (2010).
#[allow(clippy::type_complexity)]
#[pg_extern]
pub fn pgquant_adf_test(
    series: Vec<f64>,
    lags: default!(i32, 0),
) -> Result<
    TableIterator<
        'static,
        (
            name!(statistic, f64),
            name!(lags, i32),
            name!(n_obs, i32),
            name!(critical_1pct, f64),
            name!(critical_5pct, f64),
            name!(critical_10pct, f64),
            name!(stationary_5pct, bool),
        ),
    >,
    pgrx::spi::Error,
> {
    let result = compute_adf_test(&series, lags).unwrap_or_else(|e| pgrx::error!("{}", e));

    Ok(TableIterator::once((
        result.statistic,
        result.lags,
        result.n_obs,
        result.critical_1pct,
        result.critical_5pct,
        result.critical_10pct,
        result.stationary_5pct,
    )))
}

#[cfg(test)]
mod unit_tests {
    use super::*;

    /// Uniform noise between -0.5 and 0.5 from a small fixed-seed generator.
    fn noise(count: usize) -> Vec<f64> {
        let mut state = 42_u64;
        (0..count)
            .map(|_| {
                state = (state * 1_103_515_245 + 12_345) % (1 << 31);
                state as f64 / (1_u64 << 31) as f64 - 0.5
            })
            .collect()
    }

    fn random_walk(count: usize) -> Vec<f64> {
        noise(count)
            .into_iter()
            .scan(0.0, |level, step| {
                *level += step;
                Some(*level)
            })
            .collect()
    }

    fn stationary(count: usize) -> Vec<f64> {
        noise(count).into_iter().map(|e| 100.0 + e).collect()
    }

    #[test]
    fn test_adf_statistic_hand_computed() {
        // y = 1, 3, 2, 5, 4, so x = y_{t-1} = 1, 3, 2, 5 and Δy = 2, -1, 3, -1.
        // Sxx = 8.75, Sxy = -8.25 and Syy = 12.75, so with two degrees of freedom
        // t = Sxy / sqrt((Sxx * Syy - Sxy^2) / 2) = -8.25 / sqrt(21.75).
        let statistic = adf_statistic(&[1.0, 3.0, 2.0, 5.0, 4.0], 0).unwrap();
        assert!((statistic - -8.25 / 21.75_f64.sqrt()).abs() < 1e-10);
    }

    #[test]
    fn test_adf_matches_statsmodels() {
        // adfuller(series, maxlag=lags, autolag=None, regression="c")
        for (series, lags, expected) in [
            (random_walk(200), 0, -0.14690852359379541),
            (random_walk(200), 2, -0.18612436108719996),
            (random_walk(200), 5, -0.29520250843536777),
            (stationary(200), 0, -13.263729261452122),
            (stationary(200), 2, -7.19706490806968),
            (stationary(200), 5, -5.180402357386354),
        ] {
            let result = compute_adf_test(&series, lags).unwrap();
            assert!(
                (result.statistic - expected).abs() < 1e-9,
                "lags {lags}: got {}, expected {expected}",
                result.statistic
            );
        }
    }

    #[test]
    fn test_adf_tells_a_random_walk_from_a_stationary_series() {
        let walk = compute_adf_test(&random_walk(200), 0).unwrap();
        assert!(walk.statistic > walk.critical_5pct);
        assert!(!walk.stationary_5pct);

        let stationary = compute_adf_test(&stationary(200), 0).unwrap();
        assert!(stationary.statistic < stationary.critical_5pct);
        assert!(stationary.stationary_5pct);
    }

    #[test]
    fn test_adf_explosive_series_is_not_stationary() {
        let series: Vec<f64> = noise(60)
            .iter()
            .enumerate()
            .map(|(i, e)| 1.1_f64.powi(i as i32) + e)
            .collect();
        let result = compute_adf_test(&series, 0).unwrap();
        assert!(result.statistic > 3.0);
        assert!(!result.stationary_5pct);
    }

    #[test]
    fn test_adf_critical_values_match_mackinnon() {
        for (n_obs, expected) in [
            (20, [-3.80921, -3.02165, -2.65071]),
            (100, [-3.49750, -2.89091, -2.58243]),
        ] {
            for (value, want) in critical_values(n_obs).iter().zip(expected) {
                assert!((value - want).abs() < 1e-3, "{n_obs}: {value} vs {want}");
            }
        }
        // They approach the asymptotic values in the first column of the table.
        for (value, row) in critical_values(1_000_000).iter().zip(MACKINNON_CONSTANT) {
            assert!((value - row[0]).abs() < 1e-4);
        }
    }

    #[test]
    fn test_adf_counts_the_observations_used() {
        for (length, lags, n_obs) in [(21, 0, 20), (100, 0, 99), (100, 4, 95)] {
            let result = compute_adf_test(&random_walk(length), lags).unwrap();
            assert_eq!((result.n_obs, result.lags), (n_obs, lags));
        }
    }

    #[test]
    fn test_adf_does_not_depend_on_scale() {
        let expected = compute_adf_test(&random_walk(100), 1).unwrap().statistic;
        for scale in [1e-200, 1e-6, 1e6, 1e200] {
            let series: Vec<f64> = random_walk(100).iter().map(|y| y * scale).collect();
            let statistic = compute_adf_test(&series, 1).unwrap().statistic;
            assert!((statistic - expected).abs() < 1e-9, "{scale}: {statistic}");
        }
    }

    #[test]
    fn test_adf_rejects_bad_lags() {
        let error = |length, lags| compute_adf_test(&random_walk(length), lags).unwrap_err();
        assert_eq!(
            error(50, -1),
            "Lags must be between 0 and 23 for 50 values: got -1"
        );
        // 29 lags would leave the 20 observations, but 31 coefficients.
        assert_eq!(
            error(50, 24),
            "Lags must be between 0 and 23 for 50 values: got 24"
        );
        assert_eq!(
            error(25, 5),
            "Lags must be between 0 and 4 for 25 values: got 5"
        );
        assert!(error(50, i32::MAX).starts_with("Lags must be between 0 and 23"));
        assert!(compute_adf_test(&random_walk(50), 23).is_ok());
        assert!(compute_adf_test(&random_walk(25), 4).is_ok());
    }

    #[test]
    fn test_adf_bounds_the_size_of_the_regression() {
        // 100,000 values allow 50 columns, one of which is the level.
        let series = random_walk(100_000);
        assert_eq!(
            compute_adf_test(&series, 40_000).unwrap_err(),
            "Lags must be between 0 and 49 for 100000 values: got 40000"
        );
        assert!(compute_adf_test(&series, 10).is_ok());
    }

    #[test]
    fn test_adf_rejects_short_series() {
        assert_eq!(
            compute_adf_test(&random_walk(20), 0),
            Err("Series needs at least 21 values: got 20".to_string())
        );
        assert!(compute_adf_test(&[], 0).is_err());
    }

    #[test]
    fn test_adf_rejects_series_without_variation() {
        for value in [0.0, 0.1, -1e9] {
            for lags in [0, 2] {
                let error = compute_adf_test(&[value; 50], lags).unwrap_err();
                assert!(error.starts_with("Series must vary"), "{error}");
            }
        }
        // It only moves in the last step, so the lagged level never varies.
        let mut series = vec![0.1; 50];
        series[49] = 0.2;
        let error = compute_adf_test(&series, 0).unwrap_err();
        assert!(error.starts_with("Series must vary"), "{error}");
    }

    #[test]
    fn test_adf_accepts_a_small_variation_on_a_large_level() {
        let wave: Vec<f64> = (1..=200)
            .map(|i| 1e9 + 1e-3 * (i as f64 * 0.7).sin())
            .collect();
        let offset = |level: f64, size: f64| -> Vec<f64> {
            noise(200).iter().map(|e| level + size * e).collect()
        };
        for series in [
            wave,
            offset(1e12, 1.0),
            offset(1e6, 1e-6),
            offset(1e9, 1e-3),
        ] {
            let statistic = compute_adf_test(&series, 0).unwrap().statistic;
            // The same values moved to a mean of zero, which is exact here.
            let mean = series.iter().sum::<f64>() / series.len() as f64;
            let shifted: Vec<f64> = series.iter().map(|y| y - mean).collect();
            let expected = compute_adf_test(&shifted, 0).unwrap().statistic;
            assert!(
                (statistic - expected).abs() < 1e-10,
                "{statistic} vs {expected} for level {}",
                series[0]
            );
            assert!(compute_adf_test(&series, 2).is_ok());
        }
    }

    #[test]
    fn test_adf_rejects_exact_fit() {
        // Every step of a straight line is the same, so nothing is left over.
        let series: Vec<f64> = (0..50).map(|i| 0.1 * i as f64).collect();
        let error = compute_adf_test(&series, 0).unwrap_err();
        assert!(error.starts_with("Series is fitted exactly"), "{error}");
    }

    #[test]
    fn test_adf_rejects_non_finite_values() {
        for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            let mut series = random_walk(50);
            series[10] = bad;
            assert_eq!(
                compute_adf_test(&series, 0),
                Err("Series cannot contain NaN or infinite values".to_string())
            );
        }
    }
}

#[cfg(feature = "pg_test")]
#[pg_schema]
mod tests {
    use super::*;

    /// Sixty whole numbers from 0 to 10 in a fixed, irregular order.
    const SERIES: &str = "WITH s AS (
            SELECT array_agg(((i * i * 7 + i * 3) % 11)::float8 ORDER BY i) AS y
            FROM generate_series(1, 60) AS g(i)
        )";

    #[pg_test]
    fn test_pg_adf_test_columns() {
        let row = Spi::connect(|client| {
            let table = client.select(
                &format!(
                    "{SERIES} SELECT t.statistic, t.lags, t.n_obs, t.critical_1pct,
                         t.critical_5pct, t.critical_10pct, t.stationary_5pct
                     FROM s, LATERAL pgquant_adf_test(y, 1) AS t"
                ),
                None,
                &[],
            )?;
            let row = table.first();
            Ok::<_, pgrx::spi::Error>((
                row.get::<f64>(1)?.unwrap(),
                row.get::<i32>(2)?.unwrap(),
                row.get::<i32>(3)?.unwrap(),
                [
                    row.get::<f64>(4)?.unwrap(),
                    row.get::<f64>(5)?.unwrap(),
                    row.get::<f64>(6)?.unwrap(),
                ],
                row.get::<bool>(7)?.unwrap(),
            ))
        })
        .unwrap();

        let series: Vec<f64> = (1..=60)
            .map(|i| ((i * i * 7 + i * 3) % 11) as f64)
            .collect();
        let expected = compute_adf_test(&series, 1).unwrap();
        assert!((row.0 - expected.statistic).abs() < 1e-12);
        assert_eq!((row.1, row.2), (1, 58));
        assert_eq!(row.3, critical_values(58));
        assert_eq!(row.4, row.0 < row.3[1]);
    }

    #[pg_test]
    fn test_pg_adf_test_alias_and_default() {
        let same = Spi::get_one::<bool>(&format!(
            "{SERIES} SELECT to_jsonb(a) = to_jsonb(b) AND to_jsonb(a) = to_jsonb(c)
             FROM s, LATERAL pgquant_adf_test(y) AS a,
                  LATERAL pgquant_adf_test(y, 0) AS b,
                  LATERAL pgq_adf_test(y) AS c"
        ))
        .unwrap();
        assert_eq!(same, Some(true));
    }

    #[pg_test(error = "Lags must be between 0 and 28 for 60 values: got 29")]
    fn test_pg_adf_test_too_many_lags() {
        Spi::run(&format!(
            "{SERIES} SELECT t.* FROM s, LATERAL pgquant_adf_test(y, 29) AS t"
        ))
        .unwrap();
    }

    #[pg_test]
    fn test_pg_adf_test_large_level() {
        let statistic = Spi::get_one::<f64>(
            "SELECT statistic FROM pgquant_adf_test(
                ARRAY(SELECT 1e9 + 1e-3 * sin(i * 0.7) FROM generate_series(1, 200) AS g(i))
            )",
        )
        .unwrap()
        .unwrap();
        assert!(statistic.is_finite());
    }

    #[pg_test(
        error = "Series must vary: the lagged level does not move by more than rounding error, or it is collinear with the lagged differences"
    )]
    fn test_pg_adf_test_constant_series() {
        Spi::run("SELECT * FROM pgquant_adf_test(array_fill(0.1::float8, ARRAY[50]))").unwrap();
    }
}
