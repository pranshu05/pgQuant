use nalgebra::DMatrix;
use pgrx::prelude::*;

use super::core::{fetch_and_align_returns_with_dates, flatten_cov_matrix_1d};

#[derive(Clone)]
struct Moments {
    count: usize,
    origin: Vec<f64>,
    mean: Vec<f64>,
    scatter: Vec<f64>,
}

impl Moments {
    fn new(n: usize) -> Self {
        Self {
            count: 0,
            origin: vec![0.0; n],
            mean: vec![0.0; n],
            scatter: vec![0.0; n * (n + 1) / 2],
        }
    }

    fn push(&mut self, row: &[f64]) {
        if self.count == 0 {
            self.origin.copy_from_slice(row);
            self.count = 1;
            return;
        }

        let delta: Vec<f64> = row
            .iter()
            .zip(&self.origin)
            .zip(&self.mean)
            .map(|((&x, &o), &m)| (x - o) - m)
            .collect();

        let old = self.count as f64;
        self.count += 1;
        let total = self.count as f64;

        let factor = old / total;

        let mut k = 0;

        for j in 0..delta.len() {
            for i in 0..=j {
                self.scatter[k] += delta[i] * delta[j] * factor;
                k += 1;
            }
        }

        for (mean, d) in self.mean.iter_mut().zip(delta) {
            *mean += d / total;
        }
    }
}

fn combine(left: &Moments, right: &Moments) -> DMatrix<f64> {
    let n = left.mean.len();
    let total = left.count + right.count;

    let delta: Vec<f64> = (0..n)
        .map(|i| {
            if right.count == 0 {
                0.0
            } else {
                (right.origin[i] - left.origin[i]) + (right.mean[i] - left.mean[i])
            }
        })
        .collect();

    let factor = left.count as f64 * right.count as f64 / total as f64;

    let denominator = (total - 1) as f64;

    let mut result = DMatrix::zeros(n, n);
    let mut k = 0;

    for j in 0..n {
        for i in 0..=j {
            let value =
                (left.scatter[k] + right.scatter[k] + delta[i] * delta[j] * factor) / denominator;

            result[(i, j)] = value;
            result[(j, i)] = value;
            k += 1;
        }
    }

    result
}

// Bound the estimated storage of cached suffix summaries.
// Larger windows use direct accumulation instead.
const SUMMARY_BUDGET_BYTES: usize = 16 * 1024 * 1024;

pub(crate) struct RollingCovariance {
    data: DMatrix<f64>,
    window: usize,
    next_start: usize,
    summaries: Vec<Moments>,
    prefix: Moments,
    row: Vec<f64>,
    use_cache: bool,
}

impl RollingCovariance {
    pub(crate) fn new(data: DMatrix<f64>, window: usize) -> Result<Self, &'static str> {
        Self::with_budget(data, window, SUMMARY_BUDGET_BYTES)
    }

    fn with_budget(data: DMatrix<f64>, window: usize, budget: usize) -> Result<Self, &'static str> {
        let n = data.ncols();

        if window < 2 {
            return Err("Window size must be greater than 1");
        }

        if n < 2 {
            return Err("Need at least 2 symbols to compute covariance");
        }

        if data.iter().any(|x| !x.is_finite()) {
            return Err("Returns must contain only finite values");
        }

        let packed = n
            .checked_add(1)
            .and_then(|v| n.checked_mul(v))
            .map(|v| v / 2)
            .ok_or("Covariance dimensions are too large")?;

        let summary_bytes = packed
            .saturating_add(n.saturating_mul(2))
            .saturating_mul(std::mem::size_of::<f64>())
            .saturating_add(std::mem::size_of::<Moments>());

        let use_cache = window.saturating_mul(summary_bytes) <= budget;

        Ok(Self {
            data,
            window,
            next_start: 0,
            summaries: Vec::new(),
            prefix: Moments::new(n),
            row: vec![0.0; n],
            use_cache,
        })
    }

    fn load_row(&mut self, index: usize) {
        for (j, value) in self.row.iter_mut().enumerate() {
            *value = self.data[(index, j)];
        }
    }

    fn build_suffixes(&mut self, start: usize) {
        self.summaries.clear();

        let n = self.data.ncols();
        let mut suffix = Moments::new(n);

        for index in (start..start + self.window).rev() {
            #[cfg(not(test))]
            pgrx::check_for_interrupts!();

            self.load_row(index);
            suffix.push(&self.row);
            self.summaries.push(suffix.clone());
        }

        self.prefix = Moments::new(n);
    }

    fn direct_window(&self, start: usize) -> DMatrix<f64> {
        super::core::sample_covariance(self.data.rows(start, self.window).into_owned())
    }

    // Scale centered observations before forming cross-products
    // when the unnormalized scatter matrix overflows.
    fn scaled_window(&self, start: usize) -> DMatrix<f64> {
        let mut centered = self.data.rows(start, self.window).into_owned();

        let count = self.window as f64;
        let scale = (count - 1.0).sqrt();

        for mut column in centered.column_iter_mut() {
            #[cfg(not(test))]
            pgrx::check_for_interrupts!();

            let origin = column[0];
            column.add_scalar_mut(-origin);

            let mean = column.sum() / count;
            column.add_scalar_mut(-mean);
            column /= scale;
        }

        centered.tr_mul(&centered)
    }
}

impl Iterator for RollingCovariance {
    type Item = Result<DMatrix<f64>, &'static str>;

    fn next(&mut self) -> Option<Self::Item> {
        let last_start = self.data.nrows().checked_sub(self.window)?;

        if self.next_start > last_start {
            return None;
        }

        #[cfg(not(test))]
        pgrx::check_for_interrupts!();

        let start = self.next_start;

        let mut result = if self.use_cache {
            let offset = start % self.window;

            if offset == 0 {
                self.build_suffixes(start);
            } else {
                self.load_row(start + self.window - 1);
                self.prefix.push(&self.row);
            }

            let left = &self.summaries[self.window - 1 - offset];
            combine(left, &self.prefix)
        } else {
            self.direct_window(start)
        };

        self.next_start += 1;

        if result.iter().any(|x| !x.is_finite()) {
            result = self.scaled_window(start);
        }

        if result.iter().any(|x| !x.is_finite()) {
            self.next_start = self.data.nrows();
            return Some(Err("Rolling covariance must be finite"));
        }

        Some(Ok(result))
    }
}

/// Computes rolling sample covariance matrices over aligned return observations.
///
/// Each output row contains the window-ending date, ordered asset symbols,
/// and the row-major flattened covariance matrix. Only complete windows
/// are returned.
#[pg_extern]
#[allow(clippy::type_complexity)]
pub fn pgquant_rolling_cov_matrix(
    query: &str,
    window: i32,
) -> Result<
    TableIterator<
        'static,
        (
            name!(date, pgrx::datum::Date),
            name!(symbols, Vec<String>),
            name!(cov_matrix, Vec<f64>),
        ),
    >,
    pgrx::spi::Error,
> {
    if window < 2 {
        pgrx::error!("Window size must be greater than 1");
    }

    let window = window as usize;

    let Some((symbols, dates, data)) = fetch_and_align_returns_with_dates(query, 0, "")? else {
        return Ok(TableIterator::new(std::iter::empty()));
    };

    let rolling = RollingCovariance::new(data, window).unwrap_or_else(|e| pgrx::error!("{}", e));

    let rows = rolling.enumerate().map(move |(offset, result)| {
        let covariance = result.unwrap_or_else(|e| pgrx::error!("{}", e));

        let date = dates[offset + window - 1];

        let (symbols, flat) = flatten_cov_matrix_1d(symbols.clone(), covariance);

        (date, symbols, flat)
    });

    Ok(TableIterator::new(rows))
}

#[cfg(test)]
mod unit_tests {
    use super::*;

    fn collect(data: DMatrix<f64>, window: usize) -> Vec<DMatrix<f64>> {
        RollingCovariance::new(data, window)
            .unwrap()
            .collect::<Result<Vec<_>, _>>()
            .unwrap()
    }

    fn assert_matrix_close(actual: &DMatrix<f64>, expected: &DMatrix<f64>) {
        assert_eq!(actual.shape(), expected.shape());

        for (a, e) in actual.iter().zip(expected.iter()) {
            assert!(
                (a - e).abs() <= 1e-12 * e.abs().max(1e-30),
                "Expected {e:e}, found {a:e}"
            );
        }
    }

    #[test]
    fn rolling_covariance_hand_computed() {
        let data = DMatrix::from_row_slice(3, 2, &[1.0, 2.0, 3.0, 6.0, 5.0, 4.0]);

        let rows = collect(data, 2);

        assert_eq!(rows.len(), 2);

        assert_matrix_close(
            &rows[0],
            &DMatrix::from_row_slice(2, 2, &[2.0, 4.0, 4.0, 8.0]),
        );

        assert_matrix_close(
            &rows[1],
            &DMatrix::from_row_slice(2, 2, &[2.0, -2.0, -2.0, 2.0]),
        );
    }

    #[test]
    fn rolling_covariance_exact_window() {
        let data = DMatrix::from_row_slice(3, 2, &[1.0, 2.0, 3.0, 6.0, 5.0, 4.0]);

        let rows = collect(data, 3);

        assert_eq!(rows.len(), 1);

        assert_matrix_close(
            &rows[0],
            &DMatrix::from_row_slice(2, 2, &[4.0, 2.0, 2.0, 4.0]),
        );
    }

    #[test]
    fn rolling_covariance_short_series() {
        let data = DMatrix::zeros(2, 2);
        assert!(collect(data, 3).is_empty());
    }

    #[test]
    fn rolling_covariance_constant_series() {
        let data = DMatrix::from_element(50, 3, 0.1);

        for matrix in collect(data, 7) {
            assert_eq!(matrix, DMatrix::zeros(3, 3));
        }
    }

    #[test]
    fn rolling_covariance_translated_series() {
        let data = DMatrix::from_row_slice(
            3,
            2,
            &[
                1e12,
                -1e12,
                1e12 + 2.0,
                -1e12 + 4.0,
                1e12 + 4.0,
                -1e12 + 8.0,
            ],
        );

        let rows = collect(data, 3);

        assert_matrix_close(
            &rows[0],
            &DMatrix::from_row_slice(2, 2, &[4.0, 8.0, 8.0, 16.0]),
        );
    }

    #[test]
    fn rolling_covariance_recovers_after_outlier() {
        let data =
            DMatrix::from_row_slice(4, 2, &[1e10, -1e10, 1e-9, 2e-9, 2e-9, 4e-9, 3e-9, 6e-9]);

        let rows = collect(data, 3);

        assert_eq!(rows.len(), 2);

        assert_matrix_close(
            &rows[1],
            &DMatrix::from_row_slice(2, 2, &[1e-18, 2e-18, 2e-18, 4e-18]),
        );
    }

    #[test]
    fn rolling_covariance_memory_fallback_matches_cache() {
        let data = DMatrix::from_fn(31, 3, |i, j| ((i * 7 + j * 3) % 19) as f64 / 100.0);

        let cached = RollingCovariance::with_budget(data.clone(), 7, usize::MAX).unwrap();

        let fallback = RollingCovariance::with_budget(data, 7, 0).unwrap();

        assert!(cached.use_cache);
        assert!(!fallback.use_cache);

        let cached = cached.collect::<Result<Vec<_>, _>>().unwrap();
        let fallback = fallback.collect::<Result<Vec<_>, _>>().unwrap();

        assert_eq!(cached.len(), fallback.len());

        for (a, b) in cached.iter().zip(fallback.iter()) {
            assert_matrix_close(a, b);
        }
    }

    #[test]
    fn rolling_covariance_invalid_window() {
        let data = DMatrix::zeros(3, 2);

        for window in [0, 1] {
            assert!(RollingCovariance::new(data.clone(), window).is_err());
        }
    }

    #[test]
    fn rolling_covariance_insufficient_assets() {
        assert!(RollingCovariance::new(DMatrix::zeros(5, 1), 2,).is_err());
    }

    #[test]
    fn rolling_covariance_non_finite_inputs() {
        for value in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            let data = DMatrix::from_row_slice(2, 2, &[1.0, 2.0, value, 4.0]);

            assert!(RollingCovariance::new(data, 2).is_err());
        }
    }

    #[test]
    fn rolling_covariance_recovers_intermediate_overflow() {
        let data = DMatrix::from_fn(10, 2, |i, j| {
            let value = if i % 2 == 0 { 5e153 } else { -5e153 };
            if j == 0 {
                value
            } else {
                -value
            }
        });

        // The unnormalized scatter exceeds f64::MAX,
        // but the sample covariance is representable.
        let expected = 2.5e307 * (10.0 / 9.0);

        let expected_matrix =
            DMatrix::from_row_slice(2, 2, &[expected, -expected, -expected, expected]);

        for budget in [0, usize::MAX] {
            let mut rolling = RollingCovariance::with_budget(data.clone(), 10, budget).unwrap();

            let actual = rolling.next().unwrap().unwrap();

            assert_matrix_close(&actual, &expected_matrix);
            assert!(rolling.next().is_none());
        }
    }

    #[test]
    fn rolling_covariance_overflow_is_rejected() {
        let data = DMatrix::from_row_slice(2, 2, &[-1e308, 0.0, 1e308, 1.0]);

        let mut rolling = RollingCovariance::new(data, 2).unwrap();

        assert!(rolling.next().unwrap().is_err());
        assert!(rolling.next().is_none());
    }
}

#[cfg(feature = "pg_test")]
#[pg_schema]
mod tests {
    use super::*;

    #[pg_test(error = "Window size must be greater than 1")]
    fn rolling_covariance_sql_alias_invalid_window() {
        Spi::run("SELECT * FROM pgq_rolling_cov_matrix('SELECT 1', 1)").unwrap();
    }

    #[pg_test(error = "Returns must contain only finite values")]
    fn rolling_covariance_sql_alias_nan() {
        Spi::run(
            "SELECT * FROM pgq_rolling_cov_matrix($$
                SELECT * FROM (VALUES
                    ('A'::text, DATE '2026-01-01', 'NaN'::float8),
                    ('B'::text, DATE '2026-01-01', 0.02::float8)
                ) AS t(symbol, date, ret)
            $$, 2)",
        )
        .unwrap();
    }

    #[pg_test(error = "duplicate symbol/date pair for A on 2026-01-01")]
    fn rolling_covariance_sql_alias_duplicate() {
        Spi::run(
            "SELECT * FROM pgq_rolling_cov_matrix($$
                SELECT * FROM (VALUES
                    ('A'::text, DATE '2026-01-01', 0.01::float8),
                    ('A'::text, DATE '2026-01-01', 0.02::float8)
                ) AS t(symbol, date, ret)
            $$, 2)",
        )
        .unwrap();
    }

    const PANEL: &str = "
        SELECT symbol, date::date, ret
        FROM (VALUES
            ('B', '2026-01-03', 4.0::float8),
            ('A', '2026-01-01', 1.0),
            ('B', '2026-01-01', 2.0),
            ('A', '2026-01-03', 5.0),
            ('B', '2026-01-02', 6.0),
            ('A', '2026-01-02', 3.0)
        ) AS t(symbol, date, ret)
    ";

    #[pg_test]
    fn rolling_covariance_sql_hand_computed() {
        let query = format!(
            "WITH actual AS (
                SELECT * FROM pgquant_rolling_cov_matrix($${}$$, 2)
            )
            SELECT
                COUNT(*) = 2 AND
                BOOL_AND(
                    symbols = ARRAY['A', 'B']::text[]
                    AND CASE
                        WHEN date = DATE '2026-01-02'
                        THEN cov_matrix = ARRAY[2,4,4,8]::float8[]
                        WHEN date = DATE '2026-01-03'
                        THEN cov_matrix = ARRAY[2,-2,-2,2]::float8[]
                        ELSE false
                    END
                )
                AND COUNT(DISTINCT date) = 2
            FROM actual",
            PANEL
        );

        assert_eq!(Spi::get_one::<bool>(&query).unwrap(), Some(true));
    }

    #[pg_test]
    fn rolling_covariance_sql_alias_parity() {
        let query = format!(
            "WITH canonical AS (
                SELECT * FROM pgquant_rolling_cov_matrix($${0}$$, 2)
            ),
            alias AS (
                SELECT * FROM pgq_rolling_cov_matrix($${0}$$, 2)
            )
            SELECT NOT EXISTS (
                (SELECT * FROM canonical EXCEPT ALL SELECT * FROM alias)
                UNION ALL
                (SELECT * FROM alias EXCEPT ALL SELECT * FROM canonical)
            )",
            PANEL
        );

        assert_eq!(Spi::get_one::<bool>(&query).unwrap(), Some(true));
    }

    #[pg_test]
    fn rolling_covariance_sql_matches_sample_covariance() {
        let query = format!(
            "SELECT
                r.symbols = s.symbols
                AND NOT EXISTS (
                    SELECT 1
                    FROM unnest(r.cov_matrix, s.cov_matrix) AS t(a, b)
                    WHERE ABS(a - b) > 1e-12
                )
            FROM pgquant_rolling_cov_matrix($${0}$$, 3) r
            CROSS JOIN pgquant_sample_cov_matrix($${0}$$) s",
            PANEL
        );

        assert_eq!(Spi::get_one::<bool>(&query).unwrap(), Some(true));
    }

    #[pg_test]
    fn rolling_covariance_sql_listwise_alignment() {
        let input = "
            SELECT symbol, date::date, ret
            FROM (VALUES
                ('A', '2026-01-01', 1.0::float8),
                ('B', '2026-01-01', 2.0),
                ('A', '2026-01-02', 999.0),
                ('A', '2026-01-03', 3.0),
                ('B', '2026-01-03', 6.0)
            ) AS t(symbol, date, ret)
        ";

        let query = format!(
            "SELECT COUNT(*) = 1 AND BOOL_AND(
                date = DATE '2026-01-03'
                AND symbols = ARRAY['A','B']::text[]
                AND cov_matrix = ARRAY[2,4,4,8]::float8[]
            )
            FROM pgquant_rolling_cov_matrix($${}$$, 2)",
            input
        );

        assert_eq!(Spi::get_one::<bool>(&query).unwrap(), Some(true));
    }

    #[pg_test]
    fn rolling_covariance_sql_numeric_input() {
        let input = format!(
            "SELECT symbol, date, ret::numeric FROM ({}) AS panel",
            PANEL
        );

        let rows: Vec<_> = pgquant_rolling_cov_matrix(&input, 2).unwrap().collect();

        assert_eq!(rows.len(), 2);
        assert_eq!(rows[0].2, vec![2.0, 4.0, 4.0, 8.0]);
        assert_eq!(rows[1].2, vec![2.0, -2.0, -2.0, 2.0]);
    }

    #[pg_test]
    fn rolling_covariance_sql_short_input() {
        assert_eq!(pgquant_rolling_cov_matrix(PANEL, 4).unwrap().count(), 0);
    }

    #[pg_test]
    fn rolling_covariance_sql_empty_input() {
        let query = "
            SELECT NULL::text, NULL::date, NULL::float8
            WHERE false
        ";

        assert_eq!(pgquant_rolling_cov_matrix(query, 2).unwrap().count(), 0);
    }

    #[pg_test]
    fn rolling_covariance_sql_no_common_dates() {
        let query = "
            SELECT symbol, date::date, ret
            FROM (VALUES
                ('A', '2026-01-01', 1.0::float8),
                ('B', '2026-01-02', 2.0)
            ) AS t(symbol, date, ret)
        ";

        assert_eq!(pgquant_rolling_cov_matrix(query, 2).unwrap().count(), 0);
    }

    #[pg_test]
    #[should_panic(expected = "Window size must be greater than 1")]
    fn rolling_covariance_sql_invalid_window() {
        pgquant_rolling_cov_matrix(PANEL, 1).unwrap();
    }

    #[pg_test]
    #[should_panic(expected = "Need at least 2 symbols")]
    fn rolling_covariance_sql_single_asset() {
        let query = format!("SELECT * FROM ({}) AS panel WHERE symbol = 'A'", PANEL);

        pgquant_rolling_cov_matrix(&query, 2).unwrap();
    }

    #[pg_test]
    #[should_panic(expected = "duplicate symbol/date pair for")]
    fn rolling_covariance_sql_duplicate() {
        let query = format!(
            "SELECT * FROM ({0}) AS panel
             UNION ALL
             SELECT * FROM ({0}) AS repeated",
            PANEL
        );

        pgquant_rolling_cov_matrix(&query, 2).unwrap();
    }

    #[pg_test]
    #[should_panic(expected = "Returns must contain only finite values")]
    fn rolling_covariance_sql_nan() {
        let query = format!(
            "SELECT symbol, date,
                CASE WHEN symbol = 'A'
                    THEN 'NaN'::float8 ELSE ret END
             FROM ({}) AS panel",
            PANEL
        );

        pgquant_rolling_cov_matrix(&query, 2).unwrap();
    }

    #[pg_test]
    #[should_panic(expected = "Returns must contain only finite values")]
    fn rolling_covariance_sql_infinity() {
        let query = format!(
            "SELECT symbol, date,
                CASE WHEN symbol = 'A'
                    THEN 'Infinity'::float8 ELSE ret END
             FROM ({}) AS panel",
            PANEL
        );

        pgquant_rolling_cov_matrix(&query, 2).unwrap();
    }

    #[pg_test]
    #[should_panic(expected = "Returns must contain only finite values")]
    fn rolling_covariance_sql_negative_infinity() {
        let query = format!(
            "SELECT symbol, date,
                CASE WHEN symbol = 'A'
                    THEN '-Infinity'::float8 ELSE ret END
             FROM ({}) AS panel",
            PANEL
        );

        pgquant_rolling_cov_matrix(&query, 2).unwrap();
    }
}
