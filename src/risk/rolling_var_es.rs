use crate::risk::var_es::compute_var_es_historical;
use crate::spi_helpers::fetch_timeseries;
use pgrx::prelude::*;
use std::collections::VecDeque;

/// One output row: (symbol, date, var, es).
type RollingVarEsRow = (String, pgrx::datum::Date, f64, f64);

/// Standalone mathematical computation for the rolling historical VaR and ES
/// series of a single symbol.
///
/// The i-th output row covers the window of `window` observations ending at
/// observation `i + window - 1`, inclusive — the same convention as
/// `pgquant_rolling_vol`. Values come from `compute_var_historical` and
/// `compute_es_historical` on that window, so they match the scalar functions:
/// bitwise for VaR, and to rounding for ES.
pub fn compute_rolling_var_es_series(
    values: &[f64],
    window: usize,
    confidence: f64,
) -> Result<Vec<(f64, f64)>, &'static str> {
    if values.iter().any(|v| v.is_nan() || v.is_infinite()) {
        return Err("Returns array cannot contain NaN or infinite values");
    }
    if window <= 1 {
        return Err("Window size must be greater than 1");
    }
    if confidence.is_nan() || confidence <= 0.0 || confidence >= 1.0 {
        return Err("Confidence must be strictly between 0.0 and 1.0 (e.g., 0.95)");
    }
    if values.len() < window {
        return Ok(Vec::new());
    }

    // Use the scalar path for small windows or when tree memory
    // overhead is disproportionate to the window size.
    let max_abs = values.iter().fold(0.0_f64, |m, v| m.max(v.abs()));

    if window < 128
        || values.len() - window + 1 < window
        || values.len() / window > 64
        || max_abs > f64::MAX / (2.0 * window as f64)
        || values.iter().any(|&v| {
            (v == 0.0 && v.is_sign_negative()) || (v != 0.0 && v.abs() < f64::MIN_POSITIVE)
        })
    {
        return rolling_scalar(values, window, confidence);
    }

    rolling_tree(values, window, confidence, max_abs)
}

fn rolling_scalar(
    values: &[f64],
    window: usize,
    confidence: f64,
) -> Result<Vec<(f64, f64)>, &'static str> {
    let mut results = Vec::with_capacity(values.len() - window + 1);
    let mut window_vals: VecDeque<f64> = VecDeque::with_capacity(window);

    for &value in values {
        if window_vals.len() == window {
            window_vals.pop_front();
        }
        window_vals.push_back(value);

        if window_vals.len() == window {
            // One copy, one quickselect: the combined helper returns both
            // the VaR threshold and the ES tail average in a single pass.
            let window_vec: Vec<f64> = window_vals.iter().copied().collect();
            let (var, es) = compute_var_es_historical(window_vec, confidence)?;
            results.push((var, es));
        }
    }

    Ok(results)
}

// Counts and sums are recomputed from children after each update,
// avoiding accumulated error from repeatedly adding and subtracting returns.
struct TailTree {
    leaves: usize,
    counts: Vec<usize>,
    sums: Vec<f64>,
}

impl TailTree {
    fn new(size: usize) -> Self {
        let leaves = size.next_power_of_two();
        Self {
            leaves,
            counts: vec![0; 2 * leaves],
            sums: vec![0.0; 2 * leaves],
        }
    }

    fn update(&mut self, rank: usize, value: f64, insert: bool) {
        let mut node = self.leaves + rank;

        if insert {
            self.counts[node] += 1;
        } else {
            self.counts[node] -= 1;
        }

        self.sums[node] = self.counts[node] as f64 * value;

        while node > 1 {
            node /= 2;
            self.counts[node] = self.counts[node * 2] + self.counts[node * 2 + 1];
            self.sums[node] = self.sums[node * 2] + self.sums[node * 2 + 1];
        }
    }

    fn lower_tail(&self, coordinates: &[f64], mut k: usize) -> (f64, f64) {
        let mut node = 1;
        let mut sum = 0.0;

        while node < self.leaves {
            let left = node * 2;

            if k <= self.counts[left] {
                node = left;
            } else {
                k -= self.counts[left];
                sum += self.sums[left];
                node = left + 1;
            }
        }

        let threshold = coordinates[node - self.leaves];
        (threshold, sum + threshold * k as f64)
    }
}

fn rolling_tree(
    values: &[f64],
    window: usize,
    confidence: f64,
    max_abs: f64,
) -> Result<Vec<(f64, f64)>, &'static str> {
    let mut coordinates = values.to_vec();
    coordinates.sort_unstable_by(f64::total_cmp);
    coordinates.dedup();

    let mut tree = TailTree::new(coordinates.len());

    let rank = |value: f64| {
        coordinates
            .binary_search_by(|v| v.total_cmp(&value))
            .expect("return must exist in compressed coordinates")
    };

    let k = (((1.0 - confidence) * window as f64).round() as usize)
        .max(1)
        .min(window);

    let mut results = Vec::with_capacity(values.len() - window + 1);

    for (i, &value) in values.iter().enumerate() {
        if i >= window {
            let outgoing = values[i - window];
            tree.update(rank(outgoing), outgoing, false);
        }

        tree.update(rank(value), value, true);

        if i + 1 >= window {
            let (threshold, sum) = tree.lower_tail(&coordinates, k);
            let mean = sum / k as f64;

            // Preserve the scalar calculation near numerical cancellation.
            let cancellation_bound = 8.0 * f64::EPSILON * k as f64 * max_abs;

            if !sum.is_finite() || mean.abs() <= cancellation_bound {
                results.push(compute_var_es_historical(
                    values[i + 1 - window..=i].to_vec(),
                    confidence,
                )?);
            } else {
                results.push((-threshold, -mean));
            }
        }
    }

    Ok(results)
}

/// Appends the rows for one symbol to the output, pairing each window's VaR and
/// ES with the date of the window's last observation.
fn push_symbol_rows(
    symbol: &str,
    rows: &[(pgrx::datum::Date, f64)],
    window: usize,
    confidence: f64,
    out: &mut Vec<RollingVarEsRow>,
) -> Result<(), &'static str> {
    let values: Vec<f64> = rows.iter().map(|&(_, value)| value).collect();

    for (offset, (var, es)) in compute_rolling_var_es_series(&values, window, confidence)?
        .into_iter()
        .enumerate()
    {
        out.push((symbol.to_string(), rows[offset + window - 1].0, var, es));
    }

    Ok(())
}

/// Computes a rolling historical VaR and ES series from a query.
///
/// The query must return `(symbol TEXT, date DATE, return DOUBLE PRECISION or NUMERIC)`,
/// the same contract as `pgquant_rolling_vol`. One row is emitted per
/// observation, starting at the `window`-th observation of each symbol, with
/// the window ending at that date (inclusive). Symbols with fewer than
/// `window` observations produce no rows.
#[pg_extern]
pub fn pgquant_rolling_var_es(
    query: &str,
    window: default!(i32, 250),
    confidence: default!(f64, 0.95),
) -> Result<
    pgrx::iter::TableIterator<
        'static,
        (
            name!(symbol, String),
            name!(date, pgrx::datum::Date),
            name!(var, f64),
            name!(es, f64),
        ),
    >,
    pgrx::spi::Error,
> {
    if window <= 1 {
        pgrx::error!("Window size must be greater than 1");
    }
    if confidence.is_nan() || confidence <= 0.0 || confidence >= 1.0 {
        pgrx::error!("Confidence must be strictly between 0.0 and 1.0 (e.g., 0.95)");
    }

    let mut timeseries = fetch_timeseries(query)?;

    crate::spi_helpers::validate_unique_symbol_dates(
        timeseries.iter().map(|row| (row.0.as_str(), &row.1)),
        "pgquant_rolling_var_es",
    );

    // Sort by symbol and date, the same ordering pgquant_rolling_vol uses.
    timeseries.sort_by(|a, b| a.0.cmp(&b.0).then(a.1.cmp(&b.1)));

    let mut results: Vec<RollingVarEsRow> = Vec::new();
    let mut current_symbol: Option<String> = None;
    let mut rows: Vec<(pgrx::datum::Date, f64)> = Vec::new();

    for (symbol, date, value) in timeseries {
        pgrx::check_for_interrupts!();
        if current_symbol.as_deref() != Some(symbol.as_str()) {
            if let Some(previous) = current_symbol.take() {
                push_symbol_rows(&previous, &rows, window as usize, confidence, &mut results)
                    .unwrap_or_else(|e| pgrx::error!("{}", e));
            }
            current_symbol = Some(symbol);
            rows.clear();
        }
        rows.push((date, value));
    }

    if let Some(previous) = current_symbol {
        push_symbol_rows(&previous, &rows, window as usize, confidence, &mut results)
            .unwrap_or_else(|e| pgrx::error!("{}", e));
    }

    Ok(pgrx::iter::TableIterator::new(results))
}

#[cfg(test)]
mod unit_tests {
    use super::*;

    #[test]
    fn test_rolling_matches_scalar_reference() {
        let mut seed = 42_u64;
        let random: Vec<f64> = (0..3072)
            .map(|_| {
                seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
                ((seed >> 32) as f64 / u32::MAX as f64 - 0.5) * 0.1
            })
            .collect();

        let repeated: Vec<f64> = (0..3072).map(|i| (i % 7) as f64 * 0.01 - 0.03).collect();

        let constant = vec![-0.025; 3072];

        for values in [&random, &repeated, &constant] {
            for window in [2, 64, 256, 1024] {
                for confidence in [0.01, 0.5, 0.95, 0.9999] {
                    let actual = compute_rolling_var_es_series(values, window, confidence).unwrap();

                    assert_eq!(actual.len(), values.len() - window + 1);

                    for (i, slice) in values.windows(window).enumerate() {
                        let expected =
                            compute_var_es_historical(slice.to_vec(), confidence).unwrap();

                        assert_eq!(actual[i].0.to_bits(), expected.0.to_bits());

                        let error = (actual[i].1 - expected.1).abs();
                        assert!(
                            error <= 1e-12,
                            "ES mismatch at window {i}: {:?} vs {:?}",
                            actual[i],
                            expected
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn test_rolling_preserves_special_finite_values() {
        let signed_zero: Vec<f64> = (0..2048)
            .map(|i| if i % 2 == 0 { 0.0 } else { -0.0 })
            .collect();

        let extreme: Vec<f64> = (0..2048)
            .map(|i| match i % 3 {
                0 => f64::MAX,
                1 => -f64::MAX,
                _ => 1.0,
            })
            .collect();

        for values in [&signed_zero, &extreme] {
            for confidence in [0.01, 0.5, 0.95] {
                let actual = compute_rolling_var_es_series(values, 256, confidence).unwrap();

                for (i, slice) in values.windows(256).enumerate() {
                    let expected = compute_var_es_historical(slice.to_vec(), confidence).unwrap();

                    assert_eq!(actual[i].0.to_bits(), expected.0.to_bits());

                    assert!(
                        actual[i].1.to_bits() == expected.1.to_bits()
                            || (actual[i].1.is_nan() && expected.1.is_nan()),
                        "ES mismatch at window {i}"
                    );
                }
            }
        }
    }

    #[test]
    #[ignore = "manual performance benchmark"]
    fn benchmark_rolling_var_es() {
        use std::hint::black_box;
        use std::time::{Duration, Instant};

        let cases = [
            (4096, 32),
            (4096, 128),
            (4096, 256),
            (4096, 1024),
            (16384, 256),
            (16384, 1024),
            (100000, 250),
            (100000, 5000),
        ];

        println!("N,W,confidence,scalar_ms,tree_ms,speedup,scalar_KiB,tree_KiB,max_es_error");

        for (n, window) in cases {
            let mut seed = 42_u64;
            let values: Vec<f64> = (0..n)
                .map(|_| {
                    seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
                    ((seed >> 32) as f64 / u32::MAX as f64 - 0.5) * 0.1
                })
                .collect();

            let max_abs = values.iter().fold(0.0_f64, |m, v| m.max(v.abs()));

            let mut unique = values.clone();
            unique.sort_unstable_by(f64::total_cmp);
            unique.dedup();

            let leaves = unique.len().next_power_of_two();

            let scalar_bytes = 2 * window * std::mem::size_of::<f64>();
            let tree_bytes = n * std::mem::size_of::<f64>()
                + 2 * leaves * (std::mem::size_of::<usize>() + std::mem::size_of::<f64>());

            for confidence in [0.5, 0.95, 0.99] {
                let mut scalar_times = Vec::<Duration>::new();
                let mut tree_times = Vec::<Duration>::new();
                let mut max_error = 0.0_f64;

                for _ in 0..3 {
                    let start = Instant::now();

                    let expected =
                        black_box(rolling_scalar(black_box(&values), window, confidence).unwrap());

                    scalar_times.push(start.elapsed());

                    let start = Instant::now();

                    let actual = black_box(
                        rolling_tree(black_box(&values), window, confidence, max_abs).unwrap(),
                    );

                    tree_times.push(start.elapsed());

                    assert_eq!(expected.len(), actual.len());

                    for (a, b) in expected.iter().zip(&actual) {
                        assert_eq!(a.0.to_bits(), b.0.to_bits());
                        max_error = max_error.max((a.1 - b.1).abs());
                    }
                }

                scalar_times.sort_unstable();
                tree_times.sort_unstable();

                let scalar_ms = scalar_times[1].as_secs_f64() * 1000.0;
                let tree_ms = tree_times[1].as_secs_f64() * 1000.0;

                assert!(max_error <= 1e-12);

                println!(
                    "{n},{window},{confidence},{scalar_ms:.3},{tree_ms:.3},{:.2},{:.2},{:.2},{max_error:.3e}",
                    scalar_ms / tree_ms,
                    scalar_bytes as f64 / 1024.0,
                    tree_bytes as f64 / 1024.0,
                );
            }
        }
    }

    fn worked_example() -> Vec<f64> {
        // 41 returns in 0.001 steps from -0.019 to 0.021, so the two windows
        // of length 40 have fully known order statistics.
        (1..=41).map(|i| (i as f64 - 20.0) / 1000.0).collect()
    }

    #[test]
    fn test_rolling_var_es_nan_and_infinity() {
        assert_eq!(
            compute_rolling_var_es_series(&[0.01, f64::NAN], 10, 0.95).unwrap_err(),
            "Returns array cannot contain NaN or infinite values"
        );

        assert_eq!(
            compute_rolling_var_es_series(&[0.01, f64::INFINITY], 10, 0.95).unwrap_err(),
            "Returns array cannot contain NaN or infinite values"
        );
    }

    #[test]
    fn test_rolling_var_es_hand_computed() {
        // window = 40, confidence = 0.95 -> alpha = 0.05
        // index = round(0.05 * 40) = 2, used zero-based as position 1, so VaR
        // and ES both use the two smallest returns.
        // Window 1 (observations 1-40): returns -0.019 .. 0.020
        //   sorted head [-0.019, -0.018]
        //   VaR = -(-0.018) = 0.018, ES = -((-0.019 + -0.018) / 2) = 0.0185
        // Window 2 (observations 2-41): returns -0.018 .. 0.021
        //   sorted head [-0.018, -0.017]
        //   VaR = 0.017, ES = 0.0175
        let series = compute_rolling_var_es_series(&worked_example(), 40, 0.95).unwrap();
        assert_eq!(series.len(), 2);
        assert!((series[0].0 - 0.018).abs() < 1e-12);
        assert!((series[0].1 - 0.0185).abs() < 1e-12);
        assert!((series[1].0 - 0.017).abs() < 1e-12);
        assert!((series[1].1 - 0.0175).abs() < 1e-12);
    }

    fn realistic_series() -> Vec<f64> {
        (0..300).map(|i| 0.01 * ((i as f64) * 1.7).sin()).collect()
    }

    #[test]
    fn test_rolling_var_es_var_never_exceeds_es() {
        let series = compute_rolling_var_es_series(&realistic_series(), 60, 0.95).unwrap();
        assert_eq!(series.len(), 300 - 60 + 1);
        for (var, es) in series {
            assert!(var <= es + 1e-12, "VaR {} exceeded ES {}", var, es);
        }
    }

    #[test]
    fn test_rolling_var_es_monotonic_in_confidence() {
        let values = realistic_series();
        let mut previous = (f64::NEG_INFINITY, f64::NEG_INFINITY);
        for confidence in [0.5, 0.75, 0.9, 0.95, 0.99] {
            let last = *compute_rolling_var_es_series(&values, 60, confidence)
                .unwrap()
                .last()
                .unwrap();
            assert!(last.0 >= previous.0 - 1e-12, "VaR fell at {}", confidence);
            assert!(last.1 >= previous.1 - 1e-12, "ES fell at {}", confidence);
            previous = last;
        }
    }

    #[test]
    fn test_rolling_var_es_short_series_is_empty() {
        assert!(compute_rolling_var_es_series(&[0.01, -0.02], 5, 0.95)
            .unwrap()
            .is_empty());
        assert!(compute_rolling_var_es_series(&[], 5, 0.95)
            .unwrap()
            .is_empty());
        // Exactly one observation short of a full window.
        assert!(compute_rolling_var_es_series(&[0.03, -0.01], 3, 0.95)
            .unwrap()
            .is_empty());
    }

    #[test]
    fn test_rolling_var_es_exact_window_boundary() {
        // len == window produces exactly one row, ending at the last date.
        // At 0.95 the tail is the single smallest return, so VaR == ES.
        let series = compute_rolling_var_es_series(&[0.03, -0.01, -0.02], 3, 0.95).unwrap();
        assert_eq!(series.len(), 1);
        assert!((series[0].0 - 0.02).abs() < 1e-12);
        assert!((series[0].1 - 0.02).abs() < 1e-12);
    }

    #[test]
    fn test_rolling_var_es_validation() {
        assert!(compute_rolling_var_es_series(&[0.01, -0.02], 1, 0.95).is_err());
        assert!(compute_rolling_var_es_series(&[0.01, -0.02], 0, 0.95).is_err());
        assert!(compute_rolling_var_es_series(&[0.01, -0.02], 2, 0.0).is_err());
        assert!(compute_rolling_var_es_series(&[0.01, -0.02], 2, 1.0).is_err());
        assert!(compute_rolling_var_es_series(&[0.01, -0.02], 2, f64::NAN).is_err());
        // NaN inside a full window is rejected by the scalar functions.
        assert!(compute_rolling_var_es_series(&[0.01, f64::NAN], 2, 0.95).is_err());
    }
}

#[cfg(feature = "pg_test")]
#[pg_schema]
mod tests {

    #[pg_test(error = "pgquant_rolling_var_es: duplicate symbol/date pair for A on 2026-01-01")]
    fn test_pgquant_rolling_var_es_rejects_duplicate_symbol_date() {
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

        let _ = super::pgquant_rolling_var_es(query, 3, 0.95).unwrap();
    }

    use super::*;

    #[pg_test]
    fn test_pg_quant_rolling_var_es() {
        Spi::run(
            "CREATE TEMP TABLE test_rolling_rets (symbol text, date date, ret double precision);",
        )
        .unwrap();
        // 41 AAPL returns in 0.001 steps from -0.019 to 0.021, plus one MSFT
        // observation that is shorter than the window.
        Spi::run(
            "INSERT INTO test_rolling_rets
             SELECT 'AAPL', date '2026-01-01' + (i - 1), (i - 20) / 1000.0
             FROM generate_series(1, 41) AS i;
             INSERT INTO test_rolling_rets VALUES ('MSFT', '2026-01-01', 0.02);",
        )
        .unwrap();

        // MSFT has 1 observation and the window is 40, so it contributes no rows.
        let results = Spi::connect(|client| {
            let table = client.select(
                "SELECT * FROM pgquant_rolling_var_es(
                    'SELECT symbol, date, ret FROM test_rolling_rets', 40, 0.95)",
                None,
                &[],
            )?;
            let mut rows = Vec::new();
            for row in table {
                let symbol: String = row.get::<String>(1)?.unwrap();
                let var: f64 = row.get::<f64>(3)?.unwrap();
                let es: f64 = row.get::<f64>(4)?.unwrap();
                rows.push((symbol, var, es));
            }
            Ok::<_, pgrx::spi::Error>(rows)
        })
        .unwrap();

        assert_eq!(results.len(), 2);
        assert_eq!(results[0].0, "AAPL");
        assert!((results[0].1 - 0.018).abs() < 1e-12);
        assert!((results[0].2 - 0.0185).abs() < 1e-12);
        assert!((results[1].1 - 0.017).abs() < 1e-12);
        assert!((results[1].2 - 0.0175).abs() < 1e-12);
    }

    #[pg_test]
    fn test_rolling_var_es_optimized_sql() {
        let results = Spi::connect(|client| {
            let table = client.select(
                "SELECT symbol, date - DATE '2026-01-01', var, es
                 FROM pgquant_rolling_var_es(
                    $query$
                    SELECT s::text, DATE '2026-01-01' + i,
                           ((i % 17) - 8 + bias)::float8 / 128.0
                    FROM (VALUES ('A', 300, 0), ('B', 260, 1),
                                 ('C', 1, 0)) AS v(s, n, bias)
                    CROSS JOIN LATERAL generate_series(0, n - 1) AS g(i)
                    ORDER BY i DESC, s DESC
                    $query$, 128, 0.95)",
                None,
                &[],
            )?;

            let mut rows = Vec::new();
            for row in table {
                rows.push((
                    row.get::<String>(1)?.unwrap(),
                    row.get::<i32>(2)?.unwrap(),
                    row.get::<f64>(3)?.unwrap(),
                    row.get::<f64>(4)?.unwrap(),
                ));
            }
            Ok::<_, pgrx::spi::Error>(rows)
        })
        .unwrap();

        let mut index = 0;
        for (symbol, n, bias) in [("A", 300, 0), ("B", 260, 1)] {
            let values: Vec<f64> = (0..n)
                .map(|i| ((i % 17) - 8 + bias) as f64 / 128.0)
                .collect();

            for (offset, slice) in values.windows(128).enumerate() {
                let expected = compute_var_es_historical(slice.to_vec(), 0.95).unwrap();
                let actual = &results[index];

                assert_eq!(actual.0, symbol);
                assert_eq!(actual.1, (offset + 127) as i32);
                assert_eq!(actual.2.to_bits(), expected.0.to_bits());
                assert!((actual.3 - expected.1).abs() < 1e-12);

                index += 1;
            }
        }

        assert_eq!(results.len(), index);
        assert_eq!(index, 306);
    }

    #[pg_test(error = "Window size must be greater than 1")]
    fn test_pg_quant_rolling_var_es_bad_window_errors() {
        let _ = pgquant_rolling_var_es("SELECT 1", 1, 0.95);
    }

    #[pg_test(error = "Confidence must be strictly between 0.0 and 1.0 (e.g., 0.95)")]
    fn test_pg_quant_rolling_var_es_bad_confidence_errors() {
        let _ = pgquant_rolling_var_es("SELECT 1", 10, 1.5);
    }

    #[pg_test(error = "Returns array cannot contain NaN or infinite values")]
    fn test_pg_quant_rolling_var_es_nan_errors() {
        Spi::run(
            "CREATE TEMP TABLE test_rolling_nan (symbol text, date date, ret double precision);",
        )
        .unwrap();
        Spi::run(
            "INSERT INTO test_rolling_nan VALUES
                ('N', '2026-01-01', 0.01),
                ('N', '2026-01-02', 'NaN'),
                ('N', '2026-01-03', 0.02);",
        )
        .unwrap();
        // The NaN falls inside a complete window, so the scalar check rejects it.
        let _ = pgquant_rolling_var_es("SELECT * FROM test_rolling_nan", 2, 0.95);
    }
}
