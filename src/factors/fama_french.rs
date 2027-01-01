use crate::spi_helpers::FactorPanelRow;
use pgrx::prelude::*;
use std::collections::BTreeMap;

type DateFactorMap<'a> = BTreeMap<pgrx::datum::Date, Vec<&'a FactorPanelRow>>;

/// Calculates a factor spread only when both portfolio legs exist.
fn factor_spread(
    first_sum: f64,
    first_count: f64,
    second_sum: f64,
    second_count: f64,
) -> Option<f64> {
    if first_count > 0.0 && second_count > 0.0 {
        Some(first_sum / first_count - second_sum / second_count)
    } else {
        None
    }
}

/// Internal helper to calculate 6-portfolio returns (2x3 sort) for a given date
/// Expects data: (symbol, date, return, size_bucket (1..2), value_bucket (1..3), weight)
fn calculate_daily_factor_returns(
    data: &[FactorPanelRow],
    second_bucket_name: &str,
) -> BTreeMap<pgrx::datum::Date, (Option<f64>, Option<f64>)> {
    // Returns (SMB, HML)
    // Group by date
    let mut by_date: DateFactorMap = BTreeMap::new();
    for row in data {
        by_date.entry(row.1).or_default().push(row);
    }

    let mut factors = BTreeMap::new();

    for (date, rows) in by_date {
        // We need 6 portfolios: SV, SN, SG, BV, BN, BG
        // Arrays for sum_ret*weight and sum_weight
        // indices: [size-1][btm-1] -> [0..1][0..2]
        let mut sums = [[0.0; 3]; 2];
        let mut weights = [[0.0; 3]; 2];

        for r in rows {
            if !(1..=2).contains(&r.3) {
                pgrx::error!(
                    "invalid size_bucket {} for {} on {} (expected 1..=2)",
                    r.3,
                    r.0,
                    r.1
                );
            }

            if !(1..=3).contains(&r.4) {
                pgrx::error!(
                    "invalid {} {} for {} on {} (expected 1..=3)",
                    second_bucket_name,
                    r.4,
                    r.0,
                    r.1
                );
            }

            let size_idx = (r.3 - 1) as usize;
            let btm_idx = (r.4 - 1) as usize;
            let ret = r.2;
            let w = r.5;

            sums[size_idx][btm_idx] += ret * w;
            weights[size_idx][btm_idx] += w;
        }

        // Calculate weighted average returns
        let mut p_ret = [[0.0; 3]; 2];
        for s in 0..2 {
            for b in 0..3 {
                if weights[s][b] > 0.0 {
                    p_ret[s][b] = sums[s][b] / weights[s][b];
                }
            }
        }

        // Average available portfolios, requiring both opposing factor legs.
        // SMB: Small (size 0) vs Big (size 1)
        let mut small_sum = 0.0;
        let mut small_count = 0.0;
        for b in 0..3 {
            if weights[0][b] > 0.0 {
                small_sum += p_ret[0][b];
                small_count += 1.0;
            }
        }

        let mut big_sum = 0.0;
        let mut big_count = 0.0;
        for b in 0..3 {
            if weights[1][b] > 0.0 {
                big_sum += p_ret[1][b];
                big_count += 1.0;
            }
        }

        let smb = factor_spread(small_sum, small_count, big_sum, big_count);

        // HML: Value (btm 2) vs Growth (btm 0)
        let mut value_sum = 0.0;
        let mut value_count = 0.0;
        if weights[0][2] > 0.0 {
            value_sum += p_ret[0][2];
            value_count += 1.0;
        }
        if weights[1][2] > 0.0 {
            value_sum += p_ret[1][2];
            value_count += 1.0;
        }

        let mut growth_sum = 0.0;
        let mut growth_count = 0.0;
        if weights[0][0] > 0.0 {
            growth_sum += p_ret[0][0];
            growth_count += 1.0;
        }
        if weights[1][0] > 0.0 {
            growth_sum += p_ret[1][0];
            growth_count += 1.0;
        }

        let hml = factor_spread(value_sum, value_count, growth_sum, growth_count);

        factors.insert(date, (smb, hml));
    }

    factors
}

/// Constructs the Fama-French SMB factor return from a double-sort panel.
/// Dates without either the small or big leg are omitted.
/// Query must return (symbol TEXT, date DATE, return DOUBLE PRECISION or NUMERIC, size_bucket INT, btm_bucket INT, weight DOUBLE PRECISION or NUMERIC)
#[pg_extern]
pub fn pgquant_construct_smb(
    query: &str,
) -> Result<
    TableIterator<'static, (name!(date, pgrx::datum::Date), name!(smb_return, f64))>,
    pgrx::spi::Error,
> {
    let data = crate::spi_helpers::fetch_factor_panel(query)?;

    if let Some((symbol, date)) = crate::spi_helpers::find_duplicate_symbol_date(
        data.iter().map(|row| (row.0.as_str(), &row.1)),
    ) {
        pgrx::error!("duplicate symbol/date pair for {} on {}", symbol, date);
    }

    let factors = calculate_daily_factor_returns(&data, "btm_bucket");

    Ok(TableIterator::new(factors.into_iter().filter_map(
        |(date, (smb, _))| smb.map(|value| (date, value)),
    )))
}

/// Constructs the Fama-French HML factor return from a double-sort panel.
/// Dates without either the value or growth leg are omitted.
/// Query must return (symbol TEXT, date DATE, return DOUBLE PRECISION or NUMERIC, size_bucket INT, btm_bucket INT, weight DOUBLE PRECISION or NUMERIC)
#[pg_extern]
pub fn pgquant_construct_hml(
    query: &str,
) -> Result<
    TableIterator<'static, (name!(date, pgrx::datum::Date), name!(hml_return, f64))>,
    pgrx::spi::Error,
> {
    let data = crate::spi_helpers::fetch_factor_panel(query)?;

    if let Some((symbol, date)) = crate::spi_helpers::find_duplicate_symbol_date(
        data.iter().map(|row| (row.0.as_str(), &row.1)),
    ) {
        pgrx::error!("duplicate symbol/date pair for {} on {}", symbol, date);
    }

    let factors = calculate_daily_factor_returns(&data, "btm_bucket");

    Ok(TableIterator::new(factors.into_iter().filter_map(
        |(date, (_, hml))| hml.map(|value| (date, value)),
    )))
}

/// Constructs both Fama-French SMB and HML factor returns in a single pass.
/// Preserves every input date, returning NULL for each undefined factor.
/// Query must return (symbol TEXT, date DATE, return DOUBLE PRECISION or NUMERIC, size_bucket INT, btm_bucket INT, weight DOUBLE PRECISION or NUMERIC)
#[pg_extern]
#[allow(clippy::type_complexity)]
pub fn pgquant_construct_ff_factors(
    query: &str,
) -> Result<
    TableIterator<
        'static,
        (
            name!(date, pgrx::datum::Date),
            name!(smb_return, Option<f64>),
            name!(hml_return, Option<f64>),
        ),
    >,
    pgrx::spi::Error,
> {
    let data = crate::spi_helpers::fetch_factor_panel(query)?;

    if let Some((symbol, date)) = crate::spi_helpers::find_duplicate_symbol_date(
        data.iter().map(|row| (row.0.as_str(), &row.1)),
    ) {
        pgrx::error!("duplicate symbol/date pair for {} on {}", symbol, date);
    }

    let factors = calculate_daily_factor_returns(&data, "btm_bucket");

    Ok(TableIterator::new(
        factors
            .into_iter()
            .map(|(date, (smb, hml))| (date, smb, hml)),
    ))
}

/// Constructs the Fama-French WML (Momentum) factor return from a double-sort panel.
/// Dates without either the winner or loser leg are omitted.
/// Query must return (symbol TEXT, date DATE, return DOUBLE PRECISION or NUMERIC, size_bucket INT, mom_bucket INT, weight DOUBLE PRECISION or NUMERIC)
/// Momentum buckets should be 1 (Losers), 2 (Neutral), 3 (Winners).
#[pg_extern]
pub fn pgquant_construct_wml(
    query: &str,
) -> Result<
    TableIterator<'static, (name!(date, pgrx::datum::Date), name!(wml_return, f64))>,
    pgrx::spi::Error,
> {
    let data = crate::spi_helpers::fetch_factor_panel(query)?;

    if let Some((symbol, date)) = crate::spi_helpers::find_duplicate_symbol_date(
        data.iter().map(|row| (row.0.as_str(), &row.1)),
    ) {
        pgrx::error!("duplicate symbol/date pair for {} on {}", symbol, date);
    }

    let factors = calculate_daily_factor_returns(&data, "mom_bucket");

    Ok(TableIterator::new(factors.into_iter().filter_map(
        |(date, (_, wml))| wml.map(|value| (date, value)),
    )))
}

#[cfg(test)]
mod unit_tests {
    use super::*;

    #[test]
    fn test_factor_spread_requires_both_legs() {
        assert_eq!(factor_spread(0.04, 1.0, 0.0, 0.0), None);
        assert_eq!(factor_spread(0.0, 0.0, 0.04, 1.0), None);
        assert_eq!(factor_spread(0.0, 0.0, 0.0, 0.0), None);
    }

    #[test]
    fn test_factor_spread_preserves_genuine_zero() {
        assert_eq!(factor_spread(0.04, 1.0, 0.0, 1.0), Some(0.04));
        assert_eq!(factor_spread(0.0, 1.0, 0.04, 1.0), Some(-0.04));
        assert_eq!(factor_spread(0.0, 1.0, 0.0, 1.0), Some(0.0));
    }

    #[test]
    fn test_factor_spread_averages_available_portfolios() {
        let result = factor_spread(0.12, 3.0, 0.06, 2.0).unwrap();
        assert!((result - 0.01).abs() < 1e-12);
    }
}

#[cfg(feature = "pg_test")]
#[pg_schema]
mod tests {

    #[pg_test(error = "duplicate symbol/date pair for A on 2026-01-01")]
    fn test_pgquant_construct_smb_rejects_duplicate_symbol_date() {
        let query = "SELECT s::text, DATE '2026-01-01',
                r::float8, sz::int, btm::int, w::float8
            FROM (VALUES
                (1, 'A', 0.10, 1, 3, 1.0),
                (2, 'B', 0.05, 1, 2, 1.0),
                (3, 'C', 0.02, 1, 1, 1.0),
                (4, 'D', 0.08, 2, 3, 1.0),
                (5, 'E', 0.04, 2, 2, 1.0),
                (6, 'F', 0.01, 2, 1, 1.0),
                (7, 'A', 0.12, 2, 1, 1.0)
            ) AS v(ord, s, r, sz, btm, w)
            ORDER BY ord";

        let _ = super::pgquant_construct_smb(query).unwrap();
    }

    #[pg_test(error = "duplicate symbol/date pair for A on 2026-01-01")]
    fn test_pgquant_construct_hml_rejects_duplicate_symbol_date() {
        let query = "SELECT s::text, DATE '2026-01-01',
                r::float8, sz::int, btm::int, w::float8
            FROM (VALUES
                (1, 'A', 0.10, 1, 3, 1.0),
                (2, 'B', 0.05, 1, 2, 1.0),
                (3, 'C', 0.02, 1, 1, 1.0),
                (4, 'D', 0.08, 2, 3, 1.0),
                (5, 'E', 0.04, 2, 2, 1.0),
                (6, 'F', 0.01, 2, 1, 1.0),
                (7, 'A', 0.12, 2, 1, 1.0)
            ) AS v(ord, s, r, sz, btm, w)
            ORDER BY ord";

        let _ = super::pgquant_construct_hml(query).unwrap();
    }

    #[pg_test(error = "duplicate symbol/date pair for A on 2026-01-01")]
    fn test_pgquant_construct_ff_factors_rejects_duplicate_symbol_date() {
        let query = "SELECT s::text, DATE '2026-01-01',
                r::float8, sz::int, btm::int, w::float8
            FROM (VALUES
                (1, 'A', 0.10, 1, 3, 1.0),
                (2, 'B', 0.05, 1, 2, 1.0),
                (3, 'C', 0.02, 1, 1, 1.0),
                (4, 'D', 0.08, 2, 3, 1.0),
                (5, 'E', 0.04, 2, 2, 1.0),
                (6, 'F', 0.01, 2, 1, 1.0),
                (7, 'A', 0.12, 2, 1, 1.0)
            ) AS v(ord, s, r, sz, btm, w)
            ORDER BY ord";

        let _ = super::pgquant_construct_ff_factors(query).unwrap();
    }

    #[pg_test(error = "duplicate symbol/date pair for A on 2026-01-01")]
    fn test_pgquant_construct_wml_rejects_duplicate_symbol_date() {
        let query = "SELECT s::text, DATE '2026-01-01',
                r::float8, sz::int, btm::int, w::float8
            FROM (VALUES
                (1, 'A', 0.10, 1, 3, 1.0),
                (2, 'B', 0.05, 1, 2, 1.0),
                (3, 'C', 0.02, 1, 1, 1.0),
                (4, 'D', 0.08, 2, 3, 1.0),
                (5, 'E', 0.04, 2, 2, 1.0),
                (6, 'F', 0.01, 2, 1, 1.0),
                (7, 'A', 0.12, 2, 1, 1.0)
            ) AS v(ord, s, r, sz, btm, w)
            ORDER BY ord";

        let _ = super::pgquant_construct_wml(query).unwrap();
    }

    use super::*;

    #[pg_test]
    fn test_pgquant_construct_smb_hml() {
        Spi::run("CREATE TEMP TABLE ff_test (symbol text, date date, ret double precision, size int, btm int, weight double precision);").unwrap();
        // SV: A, SN: B, SG: C
        // BV: D, BN: E, BG: F
        Spi::run(
            "INSERT INTO ff_test VALUES 
            ('A', '2026-01-01', 0.10, 1, 3, 1.0),
            ('B', '2026-01-01', 0.05, 1, 2, 1.0),
            ('C', '2026-01-01', 0.02, 1, 1, 1.0),
            ('D', '2026-01-01', 0.08, 2, 3, 1.0),
            ('E', '2026-01-01', 0.04, 2, 2, 1.0),
            ('F', '2026-01-01', 0.01, 2, 1, 1.0)
        ;",
        )
        .unwrap();

        let query = "SELECT symbol, date, ret, size, btm, weight FROM ff_test";

        let smb_result = pgquant_construct_smb(query).unwrap();
        let smb_rows: Vec<_> = smb_result.collect();
        assert_eq!(smb_rows.len(), 1);

        // Small = (0.10 + 0.05 + 0.02)/3 = 0.17/3 = 0.05666...
        // Big = (0.08 + 0.04 + 0.01)/3 = 0.13/3 = 0.04333...
        // SMB = 0.05666 - 0.04333 = 0.01333...
        assert!((smb_rows[0].1 - 0.0133333333333333).abs() < 1e-6);

        let hml_result = pgquant_construct_hml(query).unwrap();
        let hml_rows: Vec<_> = hml_result.collect();
        assert_eq!(hml_rows.len(), 1);

        // Value = (0.10 + 0.08)/2 = 0.09
        // Growth = (0.02 + 0.01)/2 = 0.015
        // HML = 0.09 - 0.015 = 0.075
        assert!((hml_rows[0].1 - 0.075).abs() < 1e-6);
    }

    #[pg_test]
    fn test_pgquant_construct_ff_factors() {
        Spi::run("CREATE TEMP TABLE ff_test_multi (symbol text, date date, ret double precision, size int, btm int, weight double precision);").unwrap();
        Spi::run(
            "INSERT INTO ff_test_multi VALUES 
            ('A', '2026-01-01', 0.10, 1, 3, 1.0),
            ('B', '2026-01-01', 0.05, 1, 2, 1.0),
            ('C', '2026-01-01', 0.02, 1, 1, 1.0),
            ('D', '2026-01-01', 0.08, 2, 3, 1.0),
            ('E', '2026-01-01', 0.04, 2, 2, 1.0),
            ('F', '2026-01-01', 0.01, 2, 1, 1.0)
        ;",
        )
        .unwrap();

        let query = "SELECT symbol, date, ret, size, btm, weight FROM ff_test_multi";
        let result = pgquant_construct_ff_factors(query).unwrap();
        let rows: Vec<_> = result.collect();
        assert_eq!(rows.len(), 1);
        assert!((rows[0].1.unwrap() - 0.0133333333333333).abs() < 1e-6);
        assert!((rows[0].2.unwrap() - 0.075).abs() < 1e-6);
    }

    #[pg_test]
    fn test_pgquant_construct_ff_factors_numeric() {
        Spi::run(
            "CREATE TEMP TABLE ff_test_numeric
                 (symbol text, date date, ret numeric, size int, btm int, weight numeric);",
        )
        .unwrap();
        Spi::run(
            "INSERT INTO ff_test_numeric VALUES
                ('A', '2026-01-01', 0.10, 1, 3, 1.0),
                ('B', '2026-01-01', 0.05, 1, 2, 1.0),
                ('C', '2026-01-01', 0.02, 1, 1, 1.0),
                ('D', '2026-01-01', 0.08, 2, 3, 1.0),
                ('E', '2026-01-01', 0.04, 2, 2, 1.0),
                ('F', '2026-01-01', 0.01, 2, 1, 1.0);",
        )
        .unwrap();

        let query = "SELECT symbol, date, ret, size, btm, weight FROM ff_test_numeric";
        let rows: Vec<_> = pgquant_construct_ff_factors(query).unwrap().collect();

        assert_eq!(rows.len(), 1);
        assert!((rows[0].1.unwrap() - 0.0133333333333333).abs() < 1e-6);
        assert!((rows[0].2.unwrap() - 0.075).abs() < 1e-6);
    }

    #[pg_test]
    fn test_pgquant_construct_wml() {
        Spi::run("CREATE TEMP TABLE wml_test (symbol text, date date, ret double precision, size int, mom int, weight double precision);").unwrap();
        // SL: A, SN: B, SW: C
        // BL: D, BN: E, BW: F
        Spi::run(
            "INSERT INTO wml_test VALUES 
            ('A', '2026-01-01', 0.10, 1, 1, 1.0),
            ('B', '2026-01-01', 0.05, 1, 2, 1.0),
            ('C', '2026-01-01', 0.02, 1, 3, 1.0),
            ('D', '2026-01-01', 0.08, 2, 1, 1.0),
            ('E', '2026-01-01', 0.04, 2, 2, 1.0),
            ('F', '2026-01-01', 0.01, 2, 3, 1.0)
        ;",
        )
        .unwrap();

        let query = "SELECT symbol, date, ret, size, mom, weight FROM wml_test";
        let result = pgquant_construct_wml(query).unwrap();
        let rows: Vec<_> = result.collect();
        assert_eq!(rows.len(), 1);

        // Winners = (0.02 + 0.01)/2 = 0.015
        // Losers = (0.10 + 0.08)/2 = 0.09
        // WML = Winners - Losers = 0.015 - 0.09 = -0.075
        assert!((rows[0].1 - (-0.075)).abs() < 1e-6);
    }

    fn issue131_panel(size: i32, btm: i32) -> String {
        format!(
            "SELECT 'TEST'::text, DATE '2026-01-01',
                    0.05::double precision, {}, {},
                    1.0::double precision",
            size, btm
        )
    }

    #[pg_test]
    #[should_panic(expected = "invalid size_bucket 0 for TEST on 2026-01-01")]
    fn issue131_size_below_range() {
        let _ = pgquant_construct_smb(&issue131_panel(0, 1))
            .unwrap()
            .collect::<Vec<_>>();
    }

    #[pg_test]
    #[should_panic(expected = "invalid size_bucket 3 for TEST on 2026-01-01")]
    fn issue131_size_above_range() {
        let _ = pgquant_construct_hml(&issue131_panel(3, 1))
            .unwrap()
            .collect::<Vec<_>>();
    }

    #[pg_test]
    #[should_panic(expected = "invalid btm_bucket 0 for TEST on 2026-01-01")]
    fn issue131_btm_below_range() {
        let _ = pgquant_construct_ff_factors(&issue131_panel(1, 0))
            .unwrap()
            .collect::<Vec<_>>();
    }

    #[pg_test]
    #[should_panic(expected = "invalid btm_bucket 4 for TEST on 2026-01-01")]
    fn issue131_btm_above_range() {
        let _ = pgquant_construct_hml(&issue131_panel(1, 4))
            .unwrap()
            .collect::<Vec<_>>();
    }

    #[pg_test]
    #[should_panic(expected = "invalid mom_bucket 0 for TEST on 2026-01-01")]
    fn issue131_momentum_below_range() {
        let _ = pgquant_construct_wml(&issue131_panel(1, 0))
            .unwrap()
            .collect::<Vec<_>>();
    }

    #[pg_test]
    #[should_panic(expected = "invalid mom_bucket 4 for TEST on 2026-01-01")]
    fn issue131_momentum_above_range() {
        let _ = pgquant_construct_wml(&issue131_panel(1, 4))
            .unwrap()
            .collect::<Vec<_>>();
    }

    const ISSUE77_PANEL: &str = "
        SELECT symbol, date::date, ret, size_bucket,
               other_bucket, 1.0::double precision
        FROM (VALUES
            ('A', '2026-01-01', 0.02::double precision, 1, 1),
            ('B', '2026-01-01', 0.05, 1, 2),
            ('C', '2026-01-01', 0.10, 1, 3),
            ('D', '2026-01-01', 0.01, 2, 1),
            ('E', '2026-01-01', 0.04, 2, 2),
            ('F', '2026-01-01', 0.08, 2, 3),

            ('A', '2026-01-02', 0.02, 1, 1),
            ('B', '2026-01-02', 0.04, 1, 2),
            ('C', '2026-01-02', 0.06, 1, 3),

            ('A', '2026-01-03', 0.06, 1, 3),
            ('D', '2026-01-03', 0.02, 2, 3),

            ('A', '2026-01-04', 0.04, 1, 1),
            ('D', '2026-01-04', 0.02, 2, 1),

            ('A', '2026-01-05', 0.02, 1, 1),
            ('C', '2026-01-05', 0.06, 1, 3),
            ('D', '2026-01-05', 0.00, 2, 1),
            ('F', '2026-01-05', 0.00, 2, 3),

            ('D', '2026-01-06', 0.02, 2, 1),
            ('F', '2026-01-06', 0.04, 2, 3),

            ('A', '2026-01-07', 0.03, 1, 2)
        ) AS panel(symbol, date, ret, size_bucket, other_bucket)
    ";

    #[pg_test]
    fn test_pgquant_smb_missing_legs() {
        let rows: Vec<_> = pgquant_construct_smb(ISSUE77_PANEL).unwrap().collect();

        assert_eq!(rows.len(), 4);

        let expected = [0.013333333333333333, 0.04, 0.02, 0.04];

        for (row, want) in rows.iter().zip(expected) {
            assert!((row.1 - want).abs() < 1e-12);
        }

        let dates_match = Spi::get_one::<bool>(&format!(
            "SELECT array_agg(date ORDER BY date) =
             ARRAY[DATE '2026-01-01', DATE '2026-01-03',
                   DATE '2026-01-04', DATE '2026-01-05']
             FROM pgquant_construct_smb($${}$$)",
            ISSUE77_PANEL
        ))
        .unwrap();

        assert_eq!(dates_match, Some(true));
    }

    #[pg_test]
    fn test_pgquant_hml_missing_legs() {
        let rows: Vec<_> = pgquant_construct_hml(ISSUE77_PANEL).unwrap().collect();

        assert_eq!(rows.len(), 4);

        let expected = [0.075, 0.04, 0.02, 0.02];

        for (row, want) in rows.iter().zip(expected) {
            assert!((row.1 - want).abs() < 1e-12);
        }

        let dates_match = Spi::get_one::<bool>(&format!(
            "SELECT array_agg(date ORDER BY date) =
             ARRAY[DATE '2026-01-01', DATE '2026-01-02',
                   DATE '2026-01-05', DATE '2026-01-06']
             FROM pgquant_construct_hml($${}$$)",
            ISSUE77_PANEL
        ))
        .unwrap();

        assert_eq!(dates_match, Some(true));
    }

    #[pg_test]
    fn test_pgquant_wml_missing_legs() {
        let rows: Vec<_> = pgquant_construct_wml(ISSUE77_PANEL).unwrap().collect();

        assert_eq!(rows.len(), 4);

        let expected = [0.075, 0.04, 0.02, 0.02];

        for (row, want) in rows.iter().zip(expected) {
            assert!((row.1 - want).abs() < 1e-12);
        }

        let dates_match = Spi::get_one::<bool>(&format!(
            "SELECT array_agg(date ORDER BY date) =
             ARRAY[DATE '2026-01-01', DATE '2026-01-02',
                   DATE '2026-01-05', DATE '2026-01-06']
             FROM pgquant_construct_wml($${}$$)",
            ISSUE77_PANEL
        ))
        .unwrap();

        assert_eq!(dates_match, Some(true));
    }

    #[pg_test]
    fn test_pgquant_ff_factors_preserve_missing_legs_as_null() {
        let result = Spi::get_one::<bool>(&format!(
            "WITH actual AS (
                SELECT * FROM pgquant_construct_ff_factors($${}$$)
            ), expected(date, smb, hml) AS (
                VALUES
                    (DATE '2026-01-01',
                     0.013333333333333333::double precision,
                     0.075::double precision),
                    (DATE '2026-01-02', NULL, 0.04),
                    (DATE '2026-01-03', 0.04, NULL),
                    (DATE '2026-01-04', 0.02, NULL),
                    (DATE '2026-01-05', 0.04, 0.02),
                    (DATE '2026-01-06', NULL, 0.02),
                    (DATE '2026-01-07', NULL, NULL)
            )
            SELECT
                (SELECT COUNT(*) FROM actual) = 7
                AND NOT EXISTS (
                    SELECT 1
                    FROM actual a
                    FULL JOIN expected e USING (date)
                    WHERE a.date IS NULL
                       OR e.date IS NULL
                       OR NOT COALESCE(
                           ABS(a.smb_return - e.smb) < 1e-12,
                           a.smb_return IS NULL AND e.smb IS NULL
                       )
                       OR NOT COALESCE(
                           ABS(a.hml_return - e.hml) < 1e-12,
                           a.hml_return IS NULL AND e.hml IS NULL
                       )
                )",
            ISSUE77_PANEL
        ))
        .unwrap();

        assert_eq!(result, Some(true));
    }
}
