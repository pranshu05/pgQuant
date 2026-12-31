use pgrx::prelude::*;
use std::collections::BTreeMap;

/// Sorts and buckets stocks cross-sectionally by a characteristic.
/// The input query must return (symbol TEXT, date DATE, value DOUBLE PRECISION or NUMERIC).
/// Characteristic values must be finite; NaN and infinities are rejected.
/// Returns a flattened table of (symbol, date, bucket_id).
/// Bucket IDs are 1-indexed, where 1 is the lowest characteristic value.
/// The number of buckets is capped at the number of assets for each date.
#[pg_extern]
pub fn pgquant_portfolio_sort(
    query: &str,
    num_buckets: i32,
) -> Result<
    TableIterator<
        'static,
        (
            name!(symbol, String),
            name!(date, pgrx::datum::Date),
            name!(bucket, i32),
        ),
    >,
    pgrx::spi::Error,
> {
    if num_buckets < 1 {
        pgrx::error!("num_buckets must be >= 1");
    }

    let data = crate::spi_helpers::fetch_timeseries(query)?;

    if let Some((symbol, date)) = crate::spi_helpers::find_duplicate_symbol_date(
        data.iter().map(|row| (row.0.as_str(), &row.1)),
    ) {
        pgrx::error!("duplicate symbol/date pair for {} on {}", symbol, date);
    }
    if data.is_empty() {
        return Ok(TableIterator::new(vec![]));
    }

    let data_len = data.len();
    // Group by date: date -> Vec<(symbol, value)>
    let mut grouped_by_date: BTreeMap<pgrx::datum::Date, Vec<(String, f64)>> = BTreeMap::new();
    for (sym, date, val) in data {
        if !val.is_finite() {
            pgrx::error!("Characteristic values must contain only finite values.");
        }

        grouped_by_date.entry(date).or_default().push((sym, val));
    }

    let mut results = Vec::with_capacity(data_len);

    for (date, mut records) in grouped_by_date {
        // Sort by characteristic value ascending, breaking ties by symbol.
        records.sort_by(|a, b| {
            a.1.partial_cmp(&b.1)
                .expect("characteristic values are finite")
                .then_with(|| a.0.cmp(&b.0))
        });
        let n = records.len() as f64;
        let effective_buckets = (num_buckets as usize).min(records.len()) as i32;

        for (i, (sym, _val)) in records.into_iter().enumerate() {
            // Linear bucket assignment using the effective bucket count
            let bucket = ((i as f64 * effective_buckets as f64) / n).floor() as i32 + 1;
            // Bound check just in case float math is weird
            let final_bucket = bucket.clamp(1, effective_buckets);
            results.push((sym, date, final_bucket));
        }
    }

    Ok(TableIterator::new(results))
}

#[cfg(feature = "pg_test")]
#[pg_schema]
mod tests {

    #[pg_test(error = "duplicate symbol/date pair for A on 2026-01-01")]
    fn test_pgq_portfolio_sort_rejects_duplicate_symbol_date() {
        Spi::run(
            "SELECT * FROM pgq_portfolio_sort($$
                SELECT * FROM (VALUES
                    ('A'::text, DATE '2026-01-01', 0.01::float8),
                    ('A'::text, DATE '2026-01-01', 0.02::float8)
                ) AS t(symbol, date, val)
            $$, 2);",
        )
        .unwrap();
    }

    #[pg_test(error = "duplicate symbol/date pair for A on 2026-01-01")]
    fn test_pgquant_portfolio_sort_rejects_duplicate_symbol_date() {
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

        let _ = super::pgquant_portfolio_sort(query, 3).unwrap();
    }

    use super::*;

    #[pg_test(error = "Characteristic values must contain only finite values.")]
    fn test_portfolio_sort_nan() {
        Spi::run(
            "SELECT * FROM pgquant_portfolio_sort($$
                SELECT symbol, date, val
                FROM (VALUES
                    (1, 'A', DATE '2026-01-01', 30.0::float8),
                    (2, 'B', DATE '2026-01-01', 'NaN'::float8),
                    (3, 'C', DATE '2026-01-01', 10.0::float8)
                ) AS t(ord, symbol, date, val)
                ORDER BY ord ASC
            $$, 3);",
        )
        .unwrap();
    }

    #[pg_test(error = "Characteristic values must contain only finite values.")]
    fn test_portfolio_sort_nan_reversed() {
        Spi::run(
            "SELECT * FROM pgquant_portfolio_sort($$
                SELECT symbol, date, val
                FROM (VALUES
                    (1, 'A', DATE '2026-01-01', 30.0::float8),
                    (2, 'B', DATE '2026-01-01', 'NaN'::float8),
                    (3, 'C', DATE '2026-01-01', 10.0::float8)
                ) AS t(ord, symbol, date, val)
                ORDER BY ord DESC
            $$, 3);",
        )
        .unwrap();
    }

    #[pg_test(error = "Characteristic values must contain only finite values.")]
    fn test_portfolio_sort_positive_infinity() {
        Spi::run(
            "SELECT * FROM pgquant_portfolio_sort($$
                SELECT symbol, date, val
                FROM (VALUES
                    (1, 'A', DATE '2026-01-01', 30.0::float8),
                    (2, 'B', DATE '2026-01-01', 'Infinity'::float8),
                    (3, 'C', DATE '2026-01-01', 10.0::float8)
                ) AS t(ord, symbol, date, val)
                ORDER BY ord ASC
            $$, 3);",
        )
        .unwrap();
    }

    #[pg_test(error = "Characteristic values must contain only finite values.")]
    fn test_portfolio_sort_negative_infinity() {
        Spi::run(
            "SELECT * FROM pgquant_portfolio_sort($$
                SELECT symbol, date, val
                FROM (VALUES
                    (1, 'A', DATE '2026-01-01', 30.0::float8),
                    (2, 'B', DATE '2026-01-01', '-Infinity'::float8),
                    (3, 'C', DATE '2026-01-01', 10.0::float8)
                ) AS t(ord, symbol, date, val)
                ORDER BY ord ASC
            $$, 3);",
        )
        .unwrap();
    }

    #[pg_test]
    fn test_portfolio_sort_finite_values() {
        for sql_type in ["double precision", "numeric"] {
            let query = format!(
                "SELECT * FROM (VALUES
                    ('A'::text, DATE '2026-01-01', 10.0::{0}),
                    ('B', DATE '2026-01-01', -10.0::{0}),
                    ('C', DATE '2026-01-01', 0.0::{0})
                ) AS t(symbol, date, val)",
                sql_type
            );

            let mut rows: Vec<_> = pgquant_portfolio_sort(&query, 3).unwrap().collect();

            rows.sort_by_key(|row| row.0.clone());

            let assignments: Vec<_> = rows.iter().map(|row| (row.0.as_str(), row.2)).collect();

            assert_eq!(assignments, vec![("A", 3), ("B", 1), ("C", 2)]);
        }
    }

    #[pg_test(error = "Characteristic values must contain only finite values.")]
    fn test_portfolio_sort_alias_nan() {
        Spi::run(
            "SELECT * FROM pgq_portfolio_sort($$
                SELECT 'A'::text, DATE '2026-01-01', 'NaN'::float8
            $$, 1);",
        )
        .unwrap();
    }

    #[pg_test(error = "Characteristic values must contain only finite values.")]
    fn test_portfolio_sort_numeric_nan() {
        Spi::run(
            "SELECT * FROM pgquant_portfolio_sort($$
                SELECT 'A'::text, DATE '2026-01-01', 'NaN'::numeric
            $$, 1);",
        )
        .unwrap();
    }

    #[pg_test(error = "Characteristic values must contain only finite values.")]
    fn test_portfolio_sort_numeric_positive_infinity() {
        Spi::run(
            "SELECT * FROM pgquant_portfolio_sort($$
                SELECT 'A'::text, DATE '2026-01-01', 'Infinity'::numeric
            $$, 1);",
        )
        .unwrap();
    }

    #[pg_test(error = "Characteristic values must contain only finite values.")]
    fn test_portfolio_sort_numeric_negative_infinity() {
        Spi::run(
            "SELECT * FROM pgquant_portfolio_sort($$
                SELECT 'A'::text, DATE '2026-01-01', '-Infinity'::numeric
            $$, 1);",
        )
        .unwrap();
    }

    #[pg_test]
    fn test_portfolio_sort_ties_are_deterministic() {
        for sql_type in ["double precision", "numeric"] {
            let query = format!(
                "SELECT symbol, date, val FROM (VALUES
                    ('A'::text, DATE '2026-01-01', 10.0::{0}),
                    ('B', DATE '2026-01-01', 20.0::{0}),
                    ('C', DATE '2026-01-01', 20.0::{0}),
                    ('D', DATE '2026-01-01', 30.0::{0})
                ) AS t(symbol, date, val)",
                sql_type
            );

            let mut ascending: Vec<_> =
                pgquant_portfolio_sort(&format!("{query} ORDER BY symbol ASC"), 2)
                    .unwrap()
                    .collect();

            let mut descending: Vec<_> =
                pgquant_portfolio_sort(&format!("{query} ORDER BY symbol DESC"), 2)
                    .unwrap()
                    .collect();

            ascending.sort_by_key(|row| row.0.clone());
            descending.sort_by_key(|row| row.0.clone());

            assert_eq!(ascending, descending);

            let assignments: Vec<_> = ascending
                .iter()
                .map(|row| (row.0.as_str(), row.2))
                .collect();

            assert_eq!(assignments, vec![("A", 1), ("B", 1), ("C", 2), ("D", 2)]);
        }
    }

    #[pg_test]
    fn test_pgquant_portfolio_sort() {
        Spi::run("CREATE TEMP TABLE char_test (symbol text, date date, val double precision);")
            .unwrap();
        Spi::run(
            "INSERT INTO char_test VALUES 
            ('A', '2026-01-01', 10.0), 
            ('B', '2026-01-01', 20.0), 
            ('C', '2026-01-01', 30.0),
            ('D', '2026-01-01', 40.0)
        ;",
        )
        .unwrap();

        let query = "SELECT symbol, date, val FROM char_test ORDER BY symbol";

        // 2 buckets -> A, B in bucket 1 | C, D in bucket 2
        let result = pgquant_portfolio_sort(query, 2).unwrap();
        let mut rows: Vec<_> = result.collect();
        rows.sort_by_key(|r| r.0.clone());

        assert_eq!(rows.len(), 4);
        assert_eq!(rows[0].0, "A");
        assert_eq!(rows[0].2, 1);
        assert_eq!(rows[1].0, "B");
        assert_eq!(rows[1].2, 1);
        assert_eq!(rows[2].0, "C");
        assert_eq!(rows[2].2, 2);
        assert_eq!(rows[3].0, "D");
        assert_eq!(rows[3].2, 2);
    }

    #[pg_test]
    fn test_pgquant_portfolio_sort_more_buckets_than_assets() {
        Spi::run(
            "CREATE TEMP TABLE char_test_sparse (symbol text, date date, val double precision);",
        )
        .unwrap();
        Spi::run(
            "INSERT INTO char_test_sparse VALUES
            ('A', '2026-01-01', 10.0),
            ('B', '2026-01-01', 20.0),
            ('C', '2026-01-01', 30.0)
        ;",
        )
        .unwrap();

        let query = "SELECT symbol, date, val FROM char_test_sparse ORDER BY symbol";

        // Three assets and five buckets -> buckets 1, 2 and 3
        let result = pgquant_portfolio_sort(query, 5).unwrap();
        let mut rows: Vec<_> = result.collect();
        rows.sort_by_key(|r| r.0.clone());

        assert_eq!(rows.len(), 3);
        assert_eq!(rows[0].0, "A");
        assert_eq!(rows[0].2, 1);
        assert_eq!(rows[1].0, "B");
        assert_eq!(rows[1].2, 2);
        assert_eq!(rows[2].0, "C");
        assert_eq!(rows[2].2, 3);
    }

    #[pg_test]
    fn test_pgquant_portfolio_sort_caps_buckets_per_date() {
        let query = "
            SELECT * FROM (VALUES
                ('A'::text, DATE '2026-01-01', 10.0::double precision),
                ('E', DATE '2026-01-02', 10.0),
                ('B', DATE '2026-01-01', 20.0),
                ('F', DATE '2026-01-02', 20.0),
                ('C', DATE '2026-01-01', 30.0),
                ('G', DATE '2026-01-02', 30.0),
                ('D', DATE '2026-01-01', 40.0),
                ('H', DATE '2026-01-02', 40.0),
                ('I', DATE '2026-01-02', 50.0),
                ('J', DATE '2026-01-02', 60.0)
            ) AS stocks(symbol, date, val)";

        let result = pgquant_portfolio_sort(query, 6).unwrap();
        let mut rows: Vec<_> = result.collect();
        rows.sort_by_key(|r| r.0.clone());

        let assignments: Vec<_> = rows.iter().map(|r| (r.0.as_str(), r.2)).collect();

        assert_eq!(rows.len(), 10);
        assert_eq!(
            assignments,
            vec![
                ("A", 1),
                ("B", 2),
                ("C", 3),
                ("D", 4),
                ("E", 1),
                ("F", 2),
                ("G", 3),
                ("H", 4),
                ("I", 5),
                ("J", 6),
            ]
        );
    }
}
