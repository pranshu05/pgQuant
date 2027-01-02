use crate::spi_helpers::{fetch_timeseries, validate_unique_symbol_dates};
use pgrx::prelude::*;
use std::collections::BTreeMap;

type Date = pgrx::datum::Date;

#[derive(Clone, Copy)]
struct Moments {
    n: usize,
    origin: [f64; 2],
    mean: [f64; 2],
    m2: [f64; 2],
    cross: f64,
}

impl Moments {
    fn new(value: [f64; 2]) -> Self {
        Self {
            n: 1,
            origin: value,
            mean: [0.0; 2],
            m2: [0.0; 2],
            cross: 0.0,
        }
    }

    fn merge(self, other: Self) -> Self {
        let n = self.n + other.n;
        let ratio = other.n as f64 / n as f64;
        let weight = self.n as f64 * ratio;

        let dx = (other.origin[0] - self.origin[0]) + (other.mean[0] - self.mean[0]);
        let dy = (other.origin[1] - self.origin[1]) + (other.mean[1] - self.mean[1]);

        Self {
            n,
            origin: self.origin,
            mean: [self.mean[0] + dx * ratio, self.mean[1] + dy * ratio],
            m2: [
                self.m2[0] + other.m2[0] + dx * (dx * weight),
                self.m2[1] + other.m2[1] + dy * (dy * weight),
            ],
            cross: self.cross + other.cross + dx * (dy * weight),
        }
    }

    fn correlation(self) -> Option<f64> {
        if self.m2[0] == 0.0 || self.m2[1] == 0.0 {
            return None;
        }

        let corr = self.cross / self.m2[0].sqrt() / self.m2[1].sqrt();

        Some(corr.clamp(-1.0, 1.0))
    }
}

#[derive(Default)]
struct MomentStack {
    entries: Vec<([f64; 2], Moments)>,
}

impl MomentStack {
    fn push(&mut self, value: [f64; 2]) {
        let current = Moments::new(value);
        let aggregate = match self.entries.last() {
            Some((_, previous)) => previous.merge(current),
            None => current,
        };
        self.entries.push((value, aggregate));
    }

    fn pop(&mut self) -> Option<[f64; 2]> {
        self.entries.pop().map(|(value, _)| value)
    }

    fn aggregate(&self) -> Option<Moments> {
        self.entries.last().map(|(_, moments)| *moments)
    }
}

struct RollingCorrelation {
    window: usize,
    front: MomentStack,
    back: MomentStack,
}

impl RollingCorrelation {
    fn new(window: usize) -> Self {
        Self {
            window,
            front: MomentStack::default(),
            back: MomentStack::default(),
        }
    }

    fn len(&self) -> usize {
        self.front.entries.len() + self.back.entries.len()
    }

    fn push(&mut self, value: [f64; 2]) -> Option<Option<f64>> {
        if self.len() == self.window {
            if self.front.entries.is_empty() {
                while let Some(value) = self.back.pop() {
                    self.front.push(value);
                }
            }
            self.front.pop();
        }

        self.back.push(value);

        if self.len() < self.window {
            return None;
        }

        let moments = match (self.front.aggregate(), self.back.aggregate()) {
            (Some(a), Some(b)) => a.merge(b),
            (Some(a), None) | (None, Some(a)) => a,
            (None, None) => return None,
        };

        Some(moments.correlation())
    }
}

/// Computes rolling Pearson correlations against a benchmark.
///
/// Observations are aligned by shared dates. Only complete windows
/// are returned, labelled by their final date. Zero-variance
/// windows return NULL, and the benchmark itself is excluded.
#[pg_extern]
pub fn pgquant_rolling_corr(
    query: &str,
    benchmark: &str,
    window: default!(i32, 250),
) -> Result<
    pgrx::iter::TableIterator<
        'static,
        (
            name!(symbol, String),
            name!(date, Date),
            name!(corr, Option<f64>),
        ),
    >,
    pgrx::spi::Error,
> {
    if window <= 1 {
        pgrx::error!("Window size must be greater than 1");
    }

    let timeseries = fetch_timeseries(query)?;

    validate_unique_symbol_dates(
        timeseries.iter().map(|row| (row.0.as_str(), &row.1)),
        "pgquant_rolling_corr",
    );

    let mut series: BTreeMap<String, BTreeMap<Date, f64>> = BTreeMap::new();

    for (symbol, date, value) in timeseries {
        pgrx::check_for_interrupts!();

        if !value.is_finite() {
            pgrx::error!("Returns array cannot contain NaN or infinite values");
        }

        series.entry(symbol).or_default().insert(date, value);
    }

    let benchmark_rows = series
        .remove(benchmark)
        .unwrap_or_else(|| pgrx::error!("Benchmark symbol '{}' not found", benchmark));

    let mut results = Vec::new();

    for (symbol, rows) in series {
        let mut rolling = RollingCorrelation::new(window as usize);

        for (date, asset_return) in rows {
            pgrx::check_for_interrupts!();

            if let Some(&benchmark_return) = benchmark_rows.get(&date) {
                if let Some(corr) = rolling.push([asset_return, benchmark_return]) {
                    results.push((symbol.clone(), date, corr));
                }
            }
        }
    }

    Ok(pgrx::iter::TableIterator::new(results))
}

#[cfg(test)]
mod unit_tests {
    use super::*;

    fn calculate(x: &[f64], y: &[f64], window: usize) -> Vec<Option<f64>> {
        let mut rolling = RollingCorrelation::new(window);

        x.iter()
            .zip(y.iter())
            .filter_map(|(&a, &b)| rolling.push([a, b]))
            .collect()
    }

    #[test]
    fn test_rolling_corr_positive() {
        let x = [1.0, 2.0, 3.0, 4.0];
        let y = [2.0, 4.0, 6.0, 8.0];

        let result = calculate(&x, &y, 3);
        assert_eq!(result.len(), 2);

        for value in result {
            assert!((value.unwrap() - 1.0).abs() < 1e-12);
        }
    }

    #[test]
    fn test_rolling_corr_negative() {
        let x = [1.0, 2.0, 3.0, 4.0];
        let y = [8.0, 6.0, 4.0, 2.0];

        for value in calculate(&x, &y, 3) {
            assert!((value.unwrap() + 1.0).abs() < 1e-12);
        }
    }

    #[test]
    fn test_rolling_corr_zero_variance() {
        let x = [1.0, 1.0, 1.0, 1.0];
        let y = [1.0, 2.0, 3.0, 4.0];

        assert_eq!(calculate(&x, &y, 3), vec![None, None]);
        assert_eq!(calculate(&y, &x, 3), vec![None, None]);
    }

    #[test]
    fn test_rolling_corr_short_series() {
        assert!(calculate(&[1.0, 2.0], &[2.0, 4.0], 3).is_empty());
        assert!(calculate(&[], &[], 3).is_empty());
    }

    #[test]
    fn test_rolling_corr_zero_correlation() {
        let x = [1.0, 2.0, 3.0];
        let y = [1.0, 0.0, 1.0];

        let result = calculate(&x, &y, 3);
        assert_eq!(result.len(), 1);
        assert!(result[0].unwrap().abs() < 1e-12);
    }

    #[test]
    fn test_rolling_corr_constant_window_transition() {
        let x = [2.0, 1.0, 1.0, 1.0];
        let y = [4.0, 3.0, 2.0, 1.0];

        let result = calculate(&x, &y, 3);
        assert!(result[0].is_some());
        assert_eq!(result[1], None);
    }

    #[test]
    fn test_rolling_corr_numerical_stability() {
        let x: Vec<f64> = (0..1000)
            .map(|i| 1e12 + (i % 7) as f64 * 0.000244140625)
            .collect();

        let result = calculate(&x, &x, 50);

        assert_eq!(result.len(), 951);

        for value in result {
            assert!((value.unwrap() - 1.0).abs() < 1e-12);
        }
    }

    #[test]
    fn test_rolling_corr_matches_reference() {
        let x: Vec<f64> = (0..1000).map(|i| (i as f64 * 0.13).sin()).collect();

        let y: Vec<f64> = (0..1000).map(|i| (i as f64 * 0.07).cos()).collect();

        for window in [2, 3, 20, 50, 250] {
            let actual = calculate(&x, &y, window);

            assert_eq!(actual.len(), x.len() - window + 1);

            for (i, value) in actual.iter().enumerate() {
                let a = &x[i..i + window];
                let b = &y[i..i + window];

                let ma = a.iter().sum::<f64>() / window as f64;
                let mb = b.iter().sum::<f64>() / window as f64;

                let mut cross = 0.0;
                let mut va = 0.0;
                let mut vb = 0.0;

                for (&u, &v) in a.iter().zip(b.iter()) {
                    cross += (u - ma) * (v - mb);
                    va += (u - ma).powi(2);
                    vb += (v - mb).powi(2);
                }

                let expected = cross / va.sqrt() / vb.sqrt();

                assert!(
                    (value.unwrap() - expected).abs() < 1e-10,
                    "window={window}, index={i}"
                );
            }
        }
    }
}

#[cfg(feature = "pg_test")]
#[pg_schema]
mod tests {
    use super::*;

    #[pg_test]
    fn test_pgquant_rolling_corr_alignment() {
        let sql = r#"
            WITH actual AS (
                SELECT * FROM pgquant_rolling_corr($$
                    SELECT s::text, DATE '2026-01-01' + d, r::float8
                    FROM (VALUES
                        ('SPY', 0, 1.0),
                        ('SPY', 1, 2.0),
                        ('SPY', 2, 3.0),
                        ('SPY', 3, 4.0),
                        ('A', 0, 2.0),
                        ('A', 2, 6.0),
                        ('A', 3, 8.0),
                        ('B', 0, -1.0),
                        ('B', 1, -2.0),
                        ('B', 2, -3.0),
                        ('C', 0, 1.0),
                        ('C', 1, 1.0),
                        ('C', 2, 1.0),
                        ('D', 0, 2.0),
                        ('D', 1, 3.0)
                    ) AS t(s,d,r)
                $$, 'SPY', 3)
            )
            SELECT count(*) = 3
                AND count(*) FILTER (
                    WHERE symbol = 'A'
                    AND date = DATE '2026-01-04'
                    AND abs(corr - 1.0) < 1e-12
                ) = 1
                AND count(*) FILTER (
                    WHERE symbol = 'B'
                    AND abs(corr + 1.0) < 1e-12
                ) = 1
                AND count(*) FILTER (
                    WHERE symbol = 'C' AND corr IS NULL
                ) = 1
            FROM actual
        "#;

        assert_eq!(Spi::get_one::<bool>(sql).unwrap(), Some(true));
    }

    #[pg_test]
    fn test_pgquant_rolling_corr_hand_computed() {
        let sql = r#"
            SELECT corr FROM pgquant_rolling_corr($$
                SELECT s::text, DATE '2026-01-01' + d, r::float8
                FROM (VALUES
                    ('SPY', 0, 1.0),
                    ('SPY', 1, 2.0),
                    ('SPY', 2, 3.0),
                    ('A', 0, 1.0),
                    ('A', 1, 3.0),
                    ('A', 2, 2.0)
                ) AS t(s,d,r)
            $$, 'SPY', 3)
        "#;

        let corr = Spi::get_one::<f64>(sql).unwrap().unwrap();
        assert!((corr - 0.5).abs() < 1e-12);
    }

    #[pg_test]
    fn test_pgquant_rolling_corr_alias() {
        let sql = r#"
            SELECT corr FROM pgq_rolling_corr($$
                SELECT s::text, DATE '2026-01-01' + d, r::float8
                FROM (VALUES
                    ('SPY', 0, 1.0),
                    ('SPY', 1, 2.0),
                    ('A', 0, 2.0),
                    ('A', 1, 4.0)
                ) AS t(s,d,r)
            $$, 'SPY', 2)
        "#;

        let corr = Spi::get_one::<f64>(sql).unwrap().unwrap();
        assert!((corr - 1.0).abs() < 1e-12);
    }

    #[pg_test(error = "Benchmark symbol 'MISSING' not found")]
    fn test_pgquant_rolling_corr_missing_benchmark() {
        let _ = pgquant_rolling_corr("SELECT 'A'::text, CURRENT_DATE, 0.01::float8", "MISSING", 3);
    }

    #[pg_test(error = "Window size must be greater than 1")]
    fn test_pgquant_rolling_corr_invalid_window() {
        let _ = pgquant_rolling_corr("SELECT 1", "SPY", 1);
    }

    #[pg_test(error = "Returns array cannot contain NaN or infinite values")]
    fn test_pgquant_rolling_corr_nonfinite() {
        let _ = pgquant_rolling_corr("SELECT 'SPY'::text, CURRENT_DATE, 'NaN'::float8", "SPY", 3);
    }

    #[pg_test(error = "pgquant_rolling_corr: duplicate symbol/date pair for A on 2026-01-01")]
    fn test_pgquant_rolling_corr_duplicate_dates() {
        let _ = pgquant_rolling_corr(
            "SELECT 'A'::text, DATE '2026-01-01', r::float8
             FROM (VALUES (0.01), (0.02)) AS t(r)",
            "SPY",
            3,
        );
    }
}

#[cfg(test)]
mod beta_identity_tests {
    use super::*;
    use crate::risk::beta_alpha::compute_beta;

    #[test]
    fn test_rolling_corr_beta_identity() {
        let asset = [0.01, 0.04, -0.02, 0.06, 0.03];
        let benchmark = [0.02, 0.01, -0.01, 0.03, 0.015];
        let window = 3;

        fn stddev(values: &[f64]) -> f64 {
            let mean = values.iter().sum::<f64>() / values.len() as f64;
            (values.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / (values.len() - 1) as f64)
                .sqrt()
        }

        let mut rolling = RollingCorrelation::new(window);

        for i in 0..asset.len() {
            if let Some(corr) = rolling.push([asset[i], benchmark[i]]) {
                let start = i + 1 - window;
                let a = &asset[start..=i];
                let b = &benchmark[start..=i];

                let beta = compute_beta(a, b).unwrap();
                let expected = beta * stddev(b) / stddev(a);

                assert!((corr.unwrap() - expected).abs() < 1e-12);
            }
        }
    }
}
