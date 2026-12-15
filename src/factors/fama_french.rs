use crate::spi_helpers::FactorPanelRow;
use pgrx::prelude::*;
use std::collections::BTreeMap;

type DateFactorMap<'a> = BTreeMap<pgrx::datum::Date, Vec<&'a FactorPanelRow>>;

/// Internal helper to calculate 6-portfolio returns (2x3 sort) for a given date
/// Expects data: (symbol, date, return, size_bucket (1..2), value_bucket (1..3), weight)
fn calculate_daily_factor_returns(
    data: &[FactorPanelRow],
) -> BTreeMap<pgrx::datum::Date, (f64, f64)> {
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
            let size_idx = (r.3 - 1).clamp(0, 1) as usize;
            let btm_idx = (r.4 - 1).clamp(0, 2) as usize;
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

        // Fama-French formulations with missing bucket compensation
        // SMB: Small (size 0) vs Big (size 1)
        let mut small_sum = 0.0;
        let mut small_count = 0.0;
        for b in 0..3 {
            if weights[0][b] > 0.0 {
                small_sum += p_ret[0][b];
                small_count += 1.0;
            }
        }
        let small_avg = if small_count > 0.0 {
            small_sum / small_count
        } else {
            0.0
        };

        let mut big_sum = 0.0;
        let mut big_count = 0.0;
        for b in 0..3 {
            if weights[1][b] > 0.0 {
                big_sum += p_ret[1][b];
                big_count += 1.0;
            }
        }
        let big_avg = if big_count > 0.0 {
            big_sum / big_count
        } else {
            0.0
        };

        let smb = small_avg - big_avg;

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
        let value_avg = if value_count > 0.0 {
            value_sum / value_count
        } else {
            0.0
        };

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
        let growth_avg = if growth_count > 0.0 {
            growth_sum / growth_count
        } else {
            0.0
        };

        let hml = value_avg - growth_avg;

        factors.insert(date, (smb, hml));
    }

    factors
}

/// Constructs the Fama-French SMB factor return from a double-sort panel.
/// Query must return (symbol TEXT, date DATE, return DOUBLE PRECISION or NUMERIC, size_bucket INT, btm_bucket INT, weight DOUBLE PRECISION or NUMERIC)
#[pg_extern]
pub fn pgquant_construct_smb(
    query: &str,
) -> Result<
    TableIterator<'static, (name!(date, pgrx::datum::Date), name!(smb_return, f64))>,
    pgrx::spi::Error,
> {
    let data = crate::spi_helpers::fetch_factor_panel(query)?;
    let factors = calculate_daily_factor_returns(&data);

    Ok(TableIterator::new(
        factors.into_iter().map(|(date, (smb, _))| (date, smb)),
    ))
}

/// Constructs the Fama-French HML factor return from a double-sort panel.
/// Query must return (symbol TEXT, date DATE, return DOUBLE PRECISION or NUMERIC, size_bucket INT, btm_bucket INT, weight DOUBLE PRECISION or NUMERIC)
#[pg_extern]
pub fn pgquant_construct_hml(
    query: &str,
) -> Result<
    TableIterator<'static, (name!(date, pgrx::datum::Date), name!(hml_return, f64))>,
    pgrx::spi::Error,
> {
    let data = crate::spi_helpers::fetch_factor_panel(query)?;
    let factors = calculate_daily_factor_returns(&data);

    Ok(TableIterator::new(
        factors.into_iter().map(|(date, (_, hml))| (date, hml)),
    ))
}

/// Constructs both Fama-French SMB and HML factor returns in a single pass.
/// Query must return (symbol TEXT, date DATE, return DOUBLE PRECISION or NUMERIC, size_bucket INT, btm_bucket INT, weight DOUBLE PRECISION or NUMERIC)
#[pg_extern]
pub fn pgquant_construct_ff_factors(
    query: &str,
) -> Result<
    TableIterator<
        'static,
        (
            name!(date, pgrx::datum::Date),
            name!(smb_return, f64),
            name!(hml_return, f64),
        ),
    >,
    pgrx::spi::Error,
> {
    let data = crate::spi_helpers::fetch_factor_panel(query)?;
    let factors = calculate_daily_factor_returns(&data);

    Ok(TableIterator::new(
        factors
            .into_iter()
            .map(|(date, (smb, hml))| (date, smb, hml)),
    ))
}

/// Constructs the Fama-French WML (Momentum) factor return from a double-sort panel.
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
    let factors = calculate_daily_factor_returns(&data);

    Ok(TableIterator::new(
        factors.into_iter().map(|(date, (_, wml))| (date, wml)),
    ))
}

#[cfg(feature = "pg_test")]
#[pg_schema]
mod tests {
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
        assert!((rows[0].1 - 0.0133333333333333).abs() < 1e-6);
        assert!((rows[0].2 - 0.075).abs() < 1e-6);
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
        assert!((rows[0].1 - 0.0133333333333333).abs() < 1e-6);
        assert!((rows[0].2 - 0.075).abs() < 1e-6);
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
}
