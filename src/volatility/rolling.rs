use crate::spi_helpers::fetch_timeseries;
use pgrx::prelude::*;

/// Running Welford accumulator for incremental mean and sample variance computation.
#[derive(Debug, Clone, Default)]
pub struct WelfordAccumulator {
    pub count: usize,
    pub mean: f64,
    pub m2: f64,
}

impl WelfordAccumulator {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn update(&mut self, x: f64) {
        self.count += 1;
        let delta = x - self.mean;
        self.mean += delta / (self.count as f64);
        let delta2 = x - self.mean;
        self.m2 += delta * delta2;
    }

    pub fn variance(&self) -> f64 {
        if self.count < 2 {
            0.0
        } else {
            (self.m2 / (self.count as f64 - 1.0)).max(0.0)
        }
    }

    pub fn std_dev(&self) -> f64 {
        self.variance().sqrt()
    }
}

/// Cached centered moments for one stack prefix.
#[derive(Debug, Clone, Copy)]
struct MomentEntry {
    value: f64,
    mean_offset: f64,
    m2: f64,
}

/// A stack whose entries cache the aggregate of all preceding entries.
/// Means are represented relative to the first observation in the stack.
#[derive(Default)]
struct MomentStack {
    entries: Vec<MomentEntry>,
}

impl MomentStack {
    fn len(&self) -> usize {
        self.entries.len()
    }

    fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    fn push(&mut self, value: f64) {
        let entry = match self.entries.last() {
            Some(previous) => {
                let n = self.entries.len() as f64 + 1.0;
                let inverse_n = 1.0 / n;
                let origin = self.entries[0].value;
                let delta = (value - origin) - previous.mean_offset;

                MomentEntry {
                    value,
                    mean_offset: previous.mean_offset + delta * inverse_n,
                    m2: previous.m2 + delta * (delta * (1.0 - inverse_n)),
                }
            }
            None => MomentEntry {
                value,
                mean_offset: 0.0,
                m2: 0.0,
            },
        };

        self.entries.push(entry);
    }

    fn pop(&mut self) -> Option<f64> {
        self.entries.pop().map(|entry| entry.value)
    }

    fn clear(&mut self) {
        self.entries.clear();
    }
}

/// Two-stack queue of mergeable centered moments.
///
/// Each observation is pushed, transferred at most once, and removed.
/// Consequently, a complete series takes O(T) time and O(window) storage.
pub(crate) struct RollingVolatility {
    window: usize,
    inverse_window: f64,
    inverse_dof: f64,
    front: MomentStack,
    back: MomentStack,
}

impl RollingVolatility {
    pub(crate) fn new(window: usize) -> Self {
        Self {
            window,
            inverse_window: 1.0 / window as f64,
            inverse_dof: 1.0 / (window as f64 - 1.0),
            front: MomentStack::default(),
            back: MomentStack::default(),
        }
    }

    fn len(&self) -> usize {
        self.front.len() + self.back.len()
    }

    fn clear(&mut self) {
        self.front.clear();
        self.back.clear();
    }

    fn pop_oldest(&mut self) {
        if self.front.is_empty() {
            self.front.entries.reserve(self.back.len());

            while let Some(value) = self.back.pop() {
                self.front.push(value);
            }
        }

        self.front.pop();
    }

    pub(crate) fn push(&mut self, value: f64) -> Option<f64> {
        let len = self.len();

        if len == self.window {
            self.pop_oldest();
        }

        self.back.push(value);

        if len >= self.window - 1 {
            Some(self.std_dev())
        } else {
            None
        }
    }

    /// Mean of the observations currently in the rolling window.
    pub(crate) fn mean(&self) -> f64 {
        match (self.front.entries.last(), self.back.entries.last()) {
            (Some(front), Some(back)) => {
                let front_origin = self.front.entries[0].value;
                let back_origin = self.back.entries[0].value;
                let delta = (back_origin - front_origin) + (back.mean_offset - front.mean_offset);
                let weight = self.back.len() as f64 / self.len() as f64;

                front_origin + (front.mean_offset + delta * weight)
            }
            (Some(front), None) => self.front.entries[0].value + front.mean_offset,
            (None, Some(back)) => self.back.entries[0].value + back.mean_offset,
            (None, None) => 0.0,
        }
    }

    fn std_dev(&self) -> f64 {
        let m2 = match (self.front.entries.last(), self.back.entries.last()) {
            (Some(front), Some(back)) => {
                let n_front = self.front.len() as f64;
                let n_back = self.back.len() as f64;

                let delta = (self.back.entries[0].value - self.front.entries[0].value)
                    + (back.mean_offset - front.mean_offset);

                let weight = n_front * (n_back * self.inverse_window);

                front.m2 + back.m2 + delta * (delta * weight)
            }
            (Some(entry), None) | (None, Some(entry)) => entry.m2,
            (None, None) => 0.0,
        };

        (m2 * self.inverse_dof).sqrt()
    }
}

/// Computes rolling sample volatility using mergeable centered moments.
///
/// Runs in O(T) total time with O(window) working storage, without
/// subtractive variance updates or periodic full-window recomputation.
///
/// Returns an empty vector if the window is less than two or exceeds
/// the number of observations.
pub fn compute_rolling_vol_series(values: &[f64], window: usize) -> Vec<f64> {
    if window <= 1 || values.len() < window {
        return Vec::new();
    }

    let mut results = Vec::with_capacity(values.len() - window + 1);
    let mut rolling = RollingVolatility::new(window);

    for &value in values {
        if let Some(vol) = rolling.push(value) {
            results.push(vol);
        }
    }

    results
}

#[pg_extern]
pub fn pgquant_rolling_vol(
    query: &str,
    window: default!(i32, 50),
) -> Result<
    pgrx::iter::TableIterator<
        'static,
        (
            name!(symbol, String),
            name!(date, pgrx::datum::Date),
            name!(vol, f64),
        ),
    >,
    pgrx::spi::Error,
> {
    if window <= 1 {
        pgrx::error!("Window size must be greater than 1");
    }

    let mut timeseries = fetch_timeseries(query)?;

    if let Some((symbol, date)) = crate::spi_helpers::find_duplicate_symbol_date(
        timeseries.iter().map(|row| (row.0.as_str(), &row.1)),
    ) {
        pgrx::error!("duplicate symbol/date pair for {} on {}", symbol, date);
    }

    // Sort by symbol and date
    timeseries.sort_by(|a, b| a.0.cmp(&b.0).then(a.1.cmp(&b.1)));

    let mut results = Vec::new();
    let mut current_symbol = String::new();
    let mut rolling = RollingVolatility::new(window as usize);

    for (sym, date, val) in timeseries {
        pgrx::check_for_interrupts!();

        if !val.is_finite() {
            pgrx::error!("Returns must contain only finite values.");
        }

        if sym != current_symbol {
            current_symbol = sym.clone();
            rolling.clear();
        }

        if let Some(vol) = rolling.push(val) {
            results.push((sym, date, vol));
        }
    }

    Ok(pgrx::iter::TableIterator::new(results))
}

#[cfg(feature = "pg_test")]
#[pg_schema]
mod tests {

    #[pg_test(error = "duplicate symbol/date pair for A on 2026-01-01")]
    fn test_pgquant_rolling_vol_rejects_duplicate_symbol_date() {
        let query = "SELECT s::text, DATE '2026-01-01' + i, r::float8
            FROM (VALUES
                (1, 'A', 0, 0.01),
                (2, 'B', 0, 0.02),
                (3, 'C', 0, 0.03),
                (4, 'A', 1, 0.04),
                (5, 'A', 2, 0.02),
                (6, 'A', 0, 0.05)
            ) AS v(ord, s, i, r)
            ORDER BY ord";

        let _ = super::pgquant_rolling_vol(query, 3).unwrap();
    }

    #[pg_test(error = "duplicate symbol/date pair for A on 2026-01-01")]
    fn test_pgq_rolling_vol_rejects_duplicate_symbol_date() {
        Spi::run(
            "SELECT * FROM pgq_rolling_vol($$
                SELECT * FROM (VALUES
                    ('A'::text, DATE '2026-01-01', 0.01::float8),
                    ('A'::text, DATE '2026-01-01', 0.02::float8)
                ) AS t(symbol, date, ret)
            $$, 2);",
        )
        .unwrap();
    }

    use pgrx::prelude::*;

    #[pg_test]
    fn test_pgquant_rolling_vol_translated_multi_symbol() {
        let query = r#"
            WITH actual AS (
                SELECT * FROM pgquant_rolling_vol($$
                    SELECT * FROM (VALUES
                        ('B', DATE '2026-01-04', 6.0::float8),
                        ('A', DATE '2026-01-04', 1000000000000.000244140625::float8),
                        ('A', DATE '2026-01-01', 1000000000002.0::float8),
                        ('C', DATE '2026-01-02', 5.0::float8),
                        ('B', DATE '2026-01-02', 2.0::float8),
                        ('A', DATE '2026-01-03', 1000000000000.0::float8),
                        ('B', DATE '2026-01-01', 0.0::float8),
                        ('C', DATE '2026-01-01', 3.0::float8),
                        ('A', DATE '2026-01-02', 1000000000000.0::float8),
                        ('B', DATE '2026-01-03', 4.0::float8)
                    ) AS t(symbol, date, ret)
                $$, 3)
            ), expected(symbol, date, vol) AS (
                VALUES
                    ('A', DATE '2026-01-03',
                         2.0::float8 / sqrt(3.0::float8)),
                    ('A', DATE '2026-01-04',
                         0.000244140625::float8 / sqrt(3.0::float8)),
                    ('B', DATE '2026-01-03', 2.0::float8),
                    ('B', DATE '2026-01-04', 2.0::float8)
            )
            SELECT
                (SELECT COUNT(*) FROM actual) = 4
                AND NOT EXISTS (
                    SELECT 1
                    FROM actual a
                    FULL JOIN expected e USING (symbol, date)
                    WHERE a.symbol IS NULL
                       OR e.symbol IS NULL
                       OR NOT COALESCE(
                           abs(a.vol - e.vol) <= e.vol * 1e-12,
                           false
                       )
                )
        "#;

        assert_eq!(Spi::get_one::<bool>(query).unwrap(), Some(true));
    }

    #[pg_test]
    fn test_pgquant_rolling_vol_default_window_alias() {
        let query = r#"
            WITH actual AS (
                SELECT * FROM pgquant_rolling_vol($$
                    SELECT 'A'::text AS symbol,
                           DATE '2026-01-01' + i AS date,
                           0.01::float8 AS ret
                    FROM generate_series(0, 50) AS t(i)
                $$)
            ), aliased AS (
                SELECT * FROM pgq_rolling_vol($$
                    SELECT 'A'::text AS symbol,
                           DATE '2026-01-01' + i AS date,
                           0.01::float8 AS ret
                    FROM generate_series(0, 50) AS t(i)
                $$, 50)
            )
            SELECT
                (SELECT COUNT(*) FROM actual) = 2
                AND (SELECT MIN(date) FROM actual) = DATE '2026-02-19'
                AND (SELECT MAX(date) FROM actual) = DATE '2026-02-20'
                AND (SELECT bool_and(vol = 0.0) FROM actual)
                AND NOT EXISTS (
                    SELECT * FROM actual
                    EXCEPT ALL
                    SELECT * FROM aliased
                )
                AND NOT EXISTS (
                    SELECT * FROM aliased
                    EXCEPT ALL
                    SELECT * FROM actual
                )
        "#;

        assert_eq!(Spi::get_one::<bool>(query).unwrap(), Some(true));
    }

    #[pg_test(error = "Window size must be greater than 1")]
    fn test_pgquant_rolling_vol_invalid_window() {
        Spi::run(
            "SELECT * FROM pgquant_rolling_vol(
                'SELECT ''A''::text, CURRENT_DATE, 0.01::float8',
                1
            );",
        )
        .unwrap();
    }

    #[pg_test(error = "Returns must contain only finite values.")]
    fn test_rolling_vol_nan_return() {
        Spi::run(
            "SELECT * FROM pgquant_rolling_vol($$
                SELECT * FROM (VALUES
                    ('A', DATE '2026-01-01', 0.01::float8),
                    ('A', DATE '2026-01-02', 'NaN'::float8),
                    ('A', DATE '2026-01-03', 0.03::float8)
                ) AS t(symbol, date, ret)
            $$, 3);",
        )
        .unwrap();
    }

    #[pg_test(error = "Returns must contain only finite values.")]
    fn test_rolling_vol_positive_infinite_return() {
        Spi::run(
            "SELECT * FROM pgquant_rolling_vol($$
                SELECT * FROM (VALUES
                    ('A', DATE '2026-01-01', 0.01::float8),
                    ('A', DATE '2026-01-02', 'Infinity'::float8),
                    ('A', DATE '2026-01-03', 0.03::float8)
                ) AS t(symbol, date, ret)
            $$, 3);",
        )
        .unwrap();
    }

    #[pg_test(error = "Returns must contain only finite values.")]
    fn test_rolling_vol_negative_infinite_return() {
        Spi::run(
            "SELECT * FROM pgquant_rolling_vol($$
                SELECT * FROM (VALUES
                    ('A', DATE '2026-01-01', 0.01::float8),
                    ('A', DATE '2026-01-02', '-Infinity'::float8),
                    ('A', DATE '2026-01-03', 0.03::float8)
                ) AS t(symbol, date, ret)
            $$, 3);",
        )
        .unwrap();
    }
    #[pg_test]
    fn test_pgquant_rolling_vol_cancellation() {
        let query = "
        SELECT vol FROM pgquant_rolling_vol($$
            SELECT * FROM (VALUES
                ('A', DATE '2026-01-01', 0.2::float8),
                ('A', DATE '2026-01-02', 0.01::float8),
                ('A', DATE '2026-01-03', 0.01::float8),
                ('A', DATE '2026-01-04', 0.010000001::float8)
            ) AS t(symbol, date, ret)
        $$, 3)
        ORDER BY date DESC LIMIT 1;
    ";

        let vol = Spi::get_one::<f64>(query).unwrap().unwrap();
        let expected = 0.000000001 / 3.0_f64.sqrt();

        assert!(vol > 0.0);
        assert!(
            (vol - expected).abs() < 1e-15,
            "Expected {}, got {}",
            expected,
            vol
        );
    }
    #[pg_test]
    fn test_pgquant_rolling_vol() {
        Spi::run("CREATE TEMP TABLE test_rolling_returns (symbol text, date date, return_val double precision);").unwrap();
        Spi::run(
            "INSERT INTO test_rolling_returns VALUES 
            ('AAPL', '2026-10-01', 0.01), 
            ('AAPL', '2026-10-02', 0.02),
            ('AAPL', '2026-10-03', -0.01),
            ('AAPL', '2026-10-04', 0.03);",
        )
        .unwrap();

        // 3-day rolling window
        let query = "SELECT * FROM pgquant_rolling_vol('SELECT symbol, date, return_val FROM test_rolling_returns', 3);";

        let results = Spi::connect(|client| {
            let table = client.select(query, None, &[]).unwrap();
            let mut vec = Vec::new();
            for row in table {
                let sym: String = row.get(1).unwrap().unwrap();
                let vol: f64 = row.get(3).unwrap().unwrap();
                vec.push((sym, vol));
            }
            Ok::<_, pgrx::spi::Error>(vec)
        })
        .unwrap();

        // Window is 3, so we should get results only for 10-03 and 10-04
        assert_eq!(results.len(), 2);

        // AAPL days 1-3: 0.01, 0.02, -0.01
        // mean = 0.02/3 = 0.006666...
        // var = ((0.01-0.00666)^2 + (0.02-0.00666)^2 + (-0.01-0.00666)^2) / 2
        // sum = 0.02, sum_sq = 0.0001 + 0.0004 + 0.0001 = 0.0006
        // var = (0.0006 - 0.0004 / 3) / 2 = (0.0006 - 0.0001333) / 2 = 0.0004666 / 2 = 0.0002333
        // vol = sqrt(0.0002333) ≈ 0.01527525
        assert!((results[0].1 - 0.01527525).abs() < 1e-6);

        // AAPL days 2-4: 0.02, -0.01, 0.03
        // mean = 0.04/3 = 0.013333...
        // sum = 0.04, sum_sq = 0.0004 + 0.0001 + 0.0009 = 0.0014
        // var = (0.0014 - 0.0016 / 3) / 2 = (0.0014 - 0.0005333) / 2 = 0.0008666 / 2 = 0.0004333
        // vol = sqrt(0.0004333) ≈ 0.02081666
        assert!((results[1].1 - 0.02081666).abs() < 1e-6);
    }
}

#[cfg(test)]
mod unit_tests {

    #[test]
    fn test_rolling_vol_translated_cancellation() {
        let origin = 1e12;
        let delta = 0.000244140625;

        let values = [origin + 2.0, origin, origin, origin + delta];

        let result = super::compute_rolling_vol_series(&values, 3);

        let expected = delta / 3.0_f64.sqrt();

        assert_eq!(result.len(), 2);

        assert!(
            (result[1] - expected).abs() <= expected * 1e-12,
            "Expected {}, got {}",
            expected,
            result[1]
        );
    }

    #[test]
    fn test_rolling_vol_translated_low_variance() {
        let origin = 1e12;
        let step = 0.000244140625;

        let ticks: Vec<u64> = (0..1200).map(|i| i % 7).collect();

        let values: Vec<f64> = ticks.iter().map(|&x| origin + x as f64 * step).collect();

        for window in [7usize, 20, 100, 500] {
            let result = super::compute_rolling_vol_series(&values, window);

            assert_eq!(result.len(), values.len() - window + 1);

            for (i, slice) in ticks.windows(window).enumerate() {
                let n = window as u64;
                let sum: u64 = slice.iter().sum();
                let sum_sq: u64 = slice.iter().map(|&x| x * x).sum();

                let numerator = n * sum_sq - sum * sum;

                let expected = step * (numerator as f64 / (n * (n - 1)) as f64).sqrt();

                assert!(
                    (result[i] - expected).abs() <= expected * 1e-12,
                    "Window {}, index {}: expected {}, got {}",
                    window,
                    i,
                    expected,
                    result[i]
                );
            }
        }
    }

    use super::*;
    #[test]
    fn test_rolling_vol_cancellation() {
        let values = [0.2, 0.01, 0.01, 0.010000001];
        let window = 3;

        let rolling = compute_rolling_vol_series(&values, window);

        assert_eq!(rolling.len(), 2);

        let last_window = &values[1..];
        let mean = last_window.iter().sum::<f64>() / window as f64;

        let m2: f64 = last_window.iter().map(|&x| (x - mean).powi(2)).sum();

        let expected = (m2 / (window as f64 - 1.0)).sqrt();

        assert!(rolling[1] > 0.0);

        assert!(
            (rolling[1] - expected).abs() < 1e-15,
            "Expected {}, got {}",
            expected,
            rolling[1]
        );
    }
    #[test]
    fn test_rolling_vol_constant_window() {
        let values = vec![0.01; 1000];
        let rolling = compute_rolling_vol_series(&values, 3);

        assert_eq!(rolling.len(), 998);

        for vol in rolling {
            assert!(vol.abs() < 1e-15, "Expected zero volatility, got {}", vol);
        }
    }
    #[test]
    fn test_welford_accumulator() {
        let mut acc = WelfordAccumulator::new();
        let samples = [1.0, 2.0, 3.0, 4.0, 5.0];
        for &x in &samples {
            acc.update(x);
        }
        assert_eq!(acc.count, 5);
        assert!((acc.mean - 3.0).abs() < 1e-12);
        // sample variance for [1, 2, 3, 4, 5] is 10 / 4 = 2.5
        assert!((acc.variance() - 2.5).abs() < 1e-12);
        assert!((acc.std_dev() - (2.5_f64).sqrt()).abs() < 1e-12);
    }

    #[test]
    fn test_rolling_vol_short_or_empty() {
        assert!(compute_rolling_vol_series(&[], 10).is_empty());
        assert!(compute_rolling_vol_series(&[1.0, 2.0], 5).is_empty());
        assert!(compute_rolling_vol_series(&[1.0, 2.0], 1).is_empty());
    }

    #[test]
    fn test_rolling_vol_drift_guard_10k_steps() {
        let n = 10_000;
        let window = 50;
        let mut values = Vec::with_capacity(n);
        for i in 0..n {
            values.push(100.0 + (i as f64 * 0.01).sin() * 5.0 + ((i % 7) as f64) * 0.1);
        }

        let rolling = compute_rolling_vol_series(&values, window);
        assert_eq!(rolling.len(), n - window + 1);

        // Check the very last step against an exact calculation
        let last_window = &values[n - window..n];
        let exact_mean = last_window.iter().sum::<f64>() / (window as f64);
        let exact_m2: f64 = last_window.iter().map(|&x| (x - exact_mean).powi(2)).sum();
        let exact_vol = (exact_m2 / (window as f64 - 1.0)).sqrt();

        let rolling_vol = *rolling.last().unwrap();
        assert!(
            (rolling_vol - exact_vol).abs() < 1e-10,
            "Drift accumulated after 10,000 steps: rolling={}, exact={}",
            rolling_vol,
            exact_vol
        );
    }
}
