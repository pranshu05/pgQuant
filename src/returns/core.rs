use crate::spi_helpers::fetch_timeseries;
use pgrx::prelude::*;

/// Standalone mathematical computation for log return of a single period.
pub fn compute_log_return(p_t: f64, p_t_minus_1: f64) -> Result<f64, &'static str> {
    if p_t <= 0.0 || p_t.is_nan() || p_t.is_infinite() {
        return Err("Price p_t must be strictly positive and finite");
    }
    if p_t_minus_1 <= 0.0 || p_t_minus_1.is_nan() || p_t_minus_1.is_infinite() {
        return Err("Previous price p_t_minus_1 must be strictly positive and finite");
    }
    Ok((p_t / p_t_minus_1).ln())
}

/// Standalone mathematical computation for simple return of a single period.
pub fn compute_simple_return(p_t: f64, p_t_minus_1: f64) -> Result<f64, &'static str> {
    if p_t <= 0.0 || p_t.is_nan() || p_t.is_infinite() {
        return Err("Price p_t must be strictly positive and finite");
    }
    if p_t_minus_1 <= 0.0 || p_t_minus_1.is_nan() || p_t_minus_1.is_infinite() {
        return Err("Previous price p_t_minus_1 must be strictly positive and finite");
    }
    Ok((p_t - p_t_minus_1) / p_t_minus_1)
}

/// Standalone mathematical computation for annualizing daily simple return.
pub fn compute_annualize_simple(daily_return: f64, trading_days: i32) -> f64 {
    (1.0 + daily_return).powi(trading_days) - 1.0
}

/// Standalone mathematical computation for annualizing daily log return.
pub fn compute_annualize_log(daily_return: f64, trading_days: i32) -> f64 {
    daily_return * (trading_days as f64)
}

/// Standalone mathematical computation for cumulative simple return.
pub fn compute_cumulative_simple_return(returns: &[f64]) -> f64 {
    returns.iter().fold(1.0, |acc, &r| acc * (1.0 + r)) - 1.0
}

/// Standalone mathematical computation for cumulative log return.
pub fn compute_cumulative_log_return(returns: &[f64]) -> f64 {
    returns.iter().sum()
}

/// Computes the log return of a single period given p_t and p_t_minus_1.
#[pg_extern]
pub fn pgquant_log_return(p_t: f64, p_t_minus_1: f64) -> f64 {
    compute_log_return(p_t, p_t_minus_1).unwrap_or_else(|e| pgrx::error!("{}", e))
}

/// Takes a price series query and computes log returns per symbol over time.
/// The query must return (symbol text, date date, price double precision or numeric).
/// Rows are sorted by symbol and date before the walk, so the result does not
/// depend on the ORDER BY clause of the supplied query.
#[pg_extern]
pub fn pgquant_log_returns(
    query: &str,
) -> pgrx::iter::TableIterator<
    'static,
    (
        name!(symbol, String),
        name!(date, pgrx::datum::Date),
        name!(log_return, f64),
    ),
> {
    let mut timeseries = fetch_timeseries(query).unwrap_or_else(|e| {
        pgrx::error!("Failed to fetch timeseries: {}", e);
    });

    // The per-symbol return walk expects rows grouped by symbol and sorted
    // by date ascending. Sort here so the caller's ORDER BY cannot silently
    // change the computed values or drop rows for interleaved panels, the
    // same way pgquant_rolling_vol prepares its input.
    timeseries.sort_by(|a, b| a.0.cmp(&b.0).then(a.1.cmp(&b.1)));

    if timeseries.is_empty() {
        return pgrx::iter::TableIterator::new(Vec::new());
    }

    let mut results = Vec::with_capacity(timeseries.len());
    let mut iter = timeseries.into_iter();
    let mut prev = iter.next().unwrap();

    for current in iter {
        if current.0 == prev.0 {
            let log_ret = (current.2 / prev.2).ln();
            results.push((current.0, current.1, log_ret));
            prev.2 = current.2;
        } else {
            prev = current;
        }
    }

    pgrx::iter::TableIterator::new(results)
}

/// Computes the simple return of a single period given p_t and p_t_minus_1.
#[pg_extern]
pub fn pgquant_simple_return(p_t: f64, p_t_minus_1: f64) -> f64 {
    compute_simple_return(p_t, p_t_minus_1).unwrap_or_else(|e| pgrx::error!("{}", e))
}

/// Takes a price series query and computes simple returns per symbol over time.
/// The query must return (symbol text, date date, price double precision or numeric).
/// Rows are sorted by symbol and date before the walk, so the result does not
/// depend on the ORDER BY clause of the supplied query.
#[pg_extern]
pub fn pgquant_simple_returns(
    query: &str,
) -> pgrx::iter::TableIterator<
    'static,
    (
        name!(symbol, String),
        name!(date, pgrx::datum::Date),
        name!(simple_return, f64),
    ),
> {
    let mut timeseries = fetch_timeseries(query).unwrap_or_else(|e| {
        pgrx::error!("Failed to fetch timeseries: {}", e);
    });

    // The per-symbol return walk expects rows grouped by symbol and sorted
    // by date ascending. Sort here so the caller's ORDER BY cannot silently
    // change the computed values or drop rows for interleaved panels, the
    // same way pgquant_rolling_vol prepares its input.
    timeseries.sort_by(|a, b| a.0.cmp(&b.0).then(a.1.cmp(&b.1)));

    if timeseries.is_empty() {
        return pgrx::iter::TableIterator::new(Vec::new());
    }

    let mut results = Vec::with_capacity(timeseries.len());
    let mut iter = timeseries.into_iter();
    let mut prev = iter.next().unwrap();

    for current in iter {
        if current.0 == prev.0 {
            let simple_ret = (current.2 - prev.2) / prev.2;
            results.push((current.0, current.1, simple_ret));
            prev.2 = current.2;
        } else {
            prev = current;
        }
    }

    pgrx::iter::TableIterator::new(results)
}

/// Annualizes a daily simple return given a number of trading days in a year (e.g., 252).
#[pg_extern]
pub fn pgquant_annualize_simple(daily_return: f64, trading_days: i32) -> f64 {
    compute_annualize_simple(daily_return, trading_days)
}

/// Annualizes a daily log return given a number of trading days in a year (e.g., 252).
#[pg_extern]
pub fn pgquant_annualize_log(daily_return: f64, trading_days: i32) -> f64 {
    compute_annualize_log(daily_return, trading_days)
}

/// Validates portfolio weights: non-empty, finite, and not all zero.
pub fn validate_portfolio_weights(weights: &[f64]) -> Result<(), String> {
    if weights.is_empty() {
        return Err("Weights array cannot be empty".to_string());
    }
    if weights.iter().any(|&w| w.is_nan() || w.is_infinite()) {
        return Err("Weights array cannot contain NaN or infinite values".to_string());
    }
    if weights.iter().all(|&w| w == 0.0) {
        return Err("Weights array cannot be all zero".to_string());
    }
    Ok(())
}

/// Computes a weighted portfolio return series and its cumulative growth of 1.0
/// from raw `(symbol, date, price)` rows.
///
/// Symbols are sorted alphabetically so `weights[0]` corresponds to the
/// alphabetically first symbol. Prices are converted to simple returns per
/// symbol, aligned list-wise across all symbols by date, and compounded into
/// `growth_of_one`.
pub fn compute_portfolio_returns<D: Ord + Copy>(
    mut timeseries: Vec<(String, D, f64)>,
    weights: &[f64],
) -> Result<Vec<(D, f64, f64)>, String> {
    use std::collections::{BTreeMap, BTreeSet};

    validate_portfolio_weights(weights)?;

    if timeseries.is_empty() {
        return Ok(Vec::new());
    }

    timeseries.sort_by(|a, b| a.0.cmp(&b.0).then(a.1.cmp(&b.1)));

    let mut symbols_set = BTreeSet::new();
    let mut date_returns: BTreeMap<D, BTreeMap<String, f64>> = BTreeMap::new();

    let mut iter = timeseries.into_iter();
    let mut prev = iter.next().unwrap();
    symbols_set.insert(prev.0.clone());

    for current in iter {
        symbols_set.insert(current.0.clone());
        if current.0 == prev.0 {
            let ret = compute_simple_return(current.2, prev.2).map_err(|e| e.to_string())?;
            date_returns
                .entry(current.1)
                .or_default()
                .insert(current.0, ret);
            prev.2 = current.2;
        } else {
            prev = current;
        }
    }

    let symbols: Vec<String> = symbols_set.into_iter().collect();
    if weights.len() != symbols.len() {
        return Err(format!(
            "Weights length ({}) must match the number of symbols ({})",
            weights.len(),
            symbols.len()
        ));
    }

    let mut results = Vec::new();
    let mut growth = 1.0_f64;

    for (date, sym_rets) in date_returns {
        if sym_rets.len() != symbols.len() {
            continue;
        }
        let mut port_ret = 0.0_f64;
        for (sym, &weight) in symbols.iter().zip(weights.iter()) {
            let ret = sym_rets[sym];
            port_ret += weight * ret;
        }
        growth *= 1.0 + port_ret;
        results.push((date, port_ret, growth));
    }

    Ok(results)
}

/// Computes a weighted portfolio return series and equity curve (`growth_of_one`)
/// from a price query returning `(symbol text, date date, price double precision or numeric)`.
///
/// Symbols are sorted alphabetically, so `weights[0]` applies to the alphabetically
/// first symbol. Weights do not need to sum to 1 (leverage is allowed).
#[pg_extern]
pub fn pgquant_portfolio_returns(
    query: &str,
    weights: Vec<f64>,
) -> Result<
    pgrx::iter::TableIterator<
        'static,
        (
            name!(date, pgrx::datum::Date),
            name!(portfolio_return, f64),
            name!(growth_of_one, f64),
        ),
    >,
    pgrx::spi::Error,
> {
    validate_portfolio_weights(&weights).unwrap_or_else(|e| pgrx::error!("{}", e));
    let timeseries = fetch_timeseries(query)?;
    let rows = compute_portfolio_returns(timeseries, &weights)
        .unwrap_or_else(|e| pgrx::error!("{}", e));
    Ok(pgrx::iter::TableIterator::new(rows))
}

/// Computes the cumulative simple return from an array of simple returns.
#[pg_extern]
pub fn pgquant_cumulative_simple_return(returns: Vec<f64>) -> f64 {
    compute_cumulative_simple_return(&returns)
}

/// Computes the cumulative log return from an array of log returns.
#[pg_extern]
pub fn pgquant_cumulative_log_return(returns: Vec<f64>) -> f64 {
    compute_cumulative_log_return(&returns)
}

#[cfg(test)]
mod unit_tests {
    use super::*;

    #[test]
    fn test_compute_log_return() {
        let ret = compute_log_return(105.0, 100.0).unwrap();
        assert!((ret - 0.048790164169).abs() < 1e-6);
    }

    #[test]
    fn test_compute_simple_return() {
        let ret = compute_simple_return(105.0, 100.0).unwrap();
        assert!((ret - 0.05).abs() < 1e-12);
    }

    #[test]
    fn test_returns_validation() {
        assert!(compute_log_return(-1.0, 100.0).is_err());
        assert!(compute_log_return(100.0, 0.0).is_err());
        assert!(compute_log_return(f64::NAN, 100.0).is_err());
        assert!(compute_simple_return(-1.0, 100.0).is_err());
        assert!(compute_simple_return(100.0, 0.0).is_err());
    }

    #[test]
    fn test_annualize_simple() {
        let ret = compute_annualize_simple(0.001, 252);
        let expected = (1.001_f64).powi(252) - 1.0;
        assert!((ret - expected).abs() < 1e-6);
    }

    #[test]
    fn test_annualize_log() {
        let ret = compute_annualize_log(0.001, 252);
        assert!((ret - 0.252).abs() < 1e-6);
    }

    #[test]
    fn test_cumulative_simple() {
        let returns = [0.01, -0.02, 0.03];
        let ret = compute_cumulative_simple_return(&returns);
        assert!((ret - 0.019494).abs() < 1e-6);
    }

    #[test]
    fn test_cumulative_log() {
        let returns = [0.01, -0.02, 0.03];
        let ret = compute_cumulative_log_return(&returns);
        assert!((ret - 0.02).abs() < 1e-6);
    }

    #[test]
    fn test_portfolio_returns_hand_computed_2x3() {
        // 2 symbols (AAPL, MSFT) x 3 dates (1, 2, 3), weights [0.6, 0.4] (alphabetical: AAPL=0.6, MSFT=0.4):
        // AAPL prices: 100 -> 110 (+0.10) -> 99 (-0.10)
        // MSFT prices: 200 -> 190 (-0.05) -> 209 (+0.10)
        // Date 2: port_ret = 0.6 * 0.10 + 0.4 * (-0.05) = 0.06 - 0.02 = 0.04; growth = 1.04
        // Date 3: port_ret = 0.6 * (-0.10) + 0.4 * 0.10 = -0.06 + 0.04 = -0.02; growth = 1.04 * 0.98 = 1.0192
        let rows = vec![
            ("MSFT".to_string(), 1, 200.0),
            ("AAPL".to_string(), 1, 100.0),
            ("AAPL".to_string(), 2, 110.0),
            ("MSFT".to_string(), 2, 190.0),
            ("MSFT".to_string(), 3, 209.0),
            ("AAPL".to_string(), 3, 99.0),
        ];
        let res = compute_portfolio_returns(rows, &[0.6, 0.4]).unwrap();
        assert_eq!(res.len(), 2);
        assert_eq!(res[0].0, 2);
        assert!((res[0].1 - 0.04).abs() < 1e-12);
        assert!((res[0].2 - 1.04).abs() < 1e-12);
        assert_eq!(res[1].0, 3);
        assert!((res[1].1 - (-0.02)).abs() < 1e-12);
        assert!((res[1].2 - 1.0192).abs() < 1e-12);
    }

    #[test]
    fn test_portfolio_returns_validation_errors() {
        let rows = vec![
            ("AAPL".to_string(), 1, 100.0),
            ("AAPL".to_string(), 2, 110.0),
        ];
        assert!(compute_portfolio_returns(rows.clone(), &[]).is_err());
        assert!(compute_portfolio_returns(rows.clone(), &[f64::NAN]).is_err());
        assert!(compute_portfolio_returns(rows.clone(), &[f64::INFINITY]).is_err());
        assert!(compute_portfolio_returns(rows.clone(), &[0.0]).is_err());
        assert!(compute_portfolio_returns(rows, &[0.5, 0.5]).is_err());
    }
}

#[cfg(feature = "pg_test")]
#[pg_schema]
mod tests {
    use super::*;

    #[pg_test]
    fn test_pgquant_log_return() {
        let ret = pgquant_log_return(105.0, 100.0);
        assert!((ret - 0.048790164169).abs() < 1e-6);
    }

    #[pg_test]
    fn test_pgquant_log_returns() {
        // Create a temporary table for testing
        Spi::run("CREATE TEMP TABLE test_prices_returns (symbol text, date date, price double precision);").unwrap();
        Spi::run(
            "INSERT INTO test_prices_returns VALUES 
            ('AAPL', '2026-10-01', 150.0), 
            ('AAPL', '2026-10-02', 155.0),
            ('AAPL', '2026-10-03', 153.0),
            ('MSFT', '2026-10-01', 300.0),
            ('MSFT', '2026-10-02', 295.0);
        ",
        )
        .unwrap();

        let query = "SELECT symbol, date, price FROM test_prices_returns ORDER BY symbol, date;";
        let results_iter = pgquant_log_returns(query);
        let results: Vec<_> = results_iter.collect();

        // AAPL should have 2 returns, MSFT should have 1 return
        assert_eq!(results.len(), 3);

        // AAPL 2026-10-02 return: ln(155/150)
        assert_eq!(results[0].0, "AAPL");
        assert!((results[0].2 - (155.0_f64 / 150.0_f64).ln()).abs() < 1e-6);

        // AAPL 2026-10-03 return: ln(153/155)
        assert_eq!(results[1].0, "AAPL");
        assert!((results[1].2 - (153.0_f64 / 155.0_f64).ln()).abs() < 1e-6);

        // MSFT 2026-10-02 return: ln(295/300)
        assert_eq!(results[2].0, "MSFT");
        assert!((results[2].2 - (295.0_f64 / 300.0_f64).ln()).abs() < 1e-6);
    }

    #[pg_test]
    fn test_pgquant_log_returns_numeric_prices() {
        // numeric is what real price tables usually use; the SPI helper must
        // accept it alongside double precision.
        Spi::run(
            "CREATE TEMP TABLE test_prices_numeric_returns
                 (symbol text, date date, price numeric);",
        )
        .unwrap();
        Spi::run(
            "INSERT INTO test_prices_numeric_returns VALUES
                ('AAPL', '2026-01-01', 100.00),
                ('AAPL', '2026-01-02', 105.00),
                ('AAPL', '2026-01-03', 103.00);",
        )
        .unwrap();

        let query =
            "SELECT symbol, date, price FROM test_prices_numeric_returns ORDER BY symbol, date";
        let results: Vec<_> = pgquant_log_returns(query).collect();

        assert_eq!(results.len(), 2);
        assert!((results[0].2 - (105.0_f64 / 100.0_f64).ln()).abs() < 1e-12);
        assert!((results[1].2 - (103.0_f64 / 105.0_f64).ln()).abs() < 1e-12);
    }

    #[pg_test]
    fn test_pgquant_log_returns_ignores_query_order() {
        // Rows are inserted in reverse date order on purpose. The function must
        // sort by (symbol, date) itself, so the result has to match the forward
        // series no matter what ORDER BY the caller used.
        Spi::run(
            "CREATE TEMP TABLE order_prices (symbol text, date date, price double precision);",
        )
        .unwrap();
        Spi::run(
            "INSERT INTO order_prices VALUES
            ('AAPL', '2026-01-04', 110.0),
            ('AAPL', '2026-01-03', 103.0),
            ('AAPL', '2026-01-02', 105.0),
            ('AAPL', '2026-01-01', 100.0);",
        )
        .unwrap();

        let query = "SELECT symbol, date, price FROM order_prices";
        let results: Vec<_> = pgquant_log_returns(query).collect();

        assert_eq!(results.len(), 3);
        assert!((results[0].2 - (105.0_f64 / 100.0_f64).ln()).abs() < 1e-12);
        assert!((results[1].2 - (103.0_f64 / 105.0_f64).ln()).abs() < 1e-12);
        assert!((results[2].2 - (110.0_f64 / 103.0_f64).ln()).abs() < 1e-12);
    }

    #[pg_test]
    fn test_pgquant_simple_returns_interleaved_panel() {
        // Two symbols interleaved by date. Before the sort fix no two adjacent
        // rows shared a symbol and the function returned an empty set.
        Spi::run(
            "CREATE TEMP TABLE panel_prices (symbol text, date date, price double precision);",
        )
        .unwrap();
        Spi::run(
            "INSERT INTO panel_prices VALUES
            ('AAPL', '2026-01-01', 100.0),
            ('MSFT', '2026-01-01', 300.0),
            ('AAPL', '2026-01-02', 105.0),
            ('MSFT', '2026-01-02', 297.0),
            ('AAPL', '2026-01-03', 103.0),
            ('MSFT', '2026-01-03', 303.0);",
        )
        .unwrap();

        let query = "SELECT symbol, date, price FROM panel_prices ORDER BY date, symbol";
        let results: Vec<_> = pgquant_simple_returns(query).collect();

        // Three prices per symbol yield two returns each.
        assert_eq!(results.len(), 4);

        // Sorted by (symbol, date): AAPL first, then MSFT.
        assert_eq!(results[0].0, "AAPL");
        assert!((results[0].2 - 0.05).abs() < 1e-12);
        assert_eq!(results[1].0, "AAPL");
        assert!((results[1].2 - (103.0_f64 - 105.0) / 105.0).abs() < 1e-12);
        assert_eq!(results[2].0, "MSFT");
        assert!((results[2].2 - (297.0_f64 - 300.0) / 300.0).abs() < 1e-12);
        assert_eq!(results[3].0, "MSFT");
        assert!((results[3].2 - (303.0_f64 - 297.0) / 297.0).abs() < 1e-12);
    }

    #[pg_test]
    fn test_annualize_simple() {
        // A daily simple return of 0.001 (0.1%) annualized over 252 days
        let ret = pgquant_annualize_simple(0.001, 252);
        let expected = (1.001_f64).powi(252) - 1.0;
        assert!((ret - expected).abs() < 1e-6);
    }

    #[pg_test]
    fn test_annualize_log() {
        // A daily log return of 0.001 annualized over 252 days
        let ret = pgquant_annualize_log(0.001, 252);
        assert!((ret - 0.252).abs() < 1e-6);
    }

    #[pg_test]
    fn test_cumulative_simple() {
        let returns = vec![0.01, -0.02, 0.03];
        // (1.01 * 0.98 * 1.03) - 1.0 = 1.019494 - 1.0 = 0.019494
        let ret = pgquant_cumulative_simple_return(returns);
        assert!((ret - 0.019494).abs() < 1e-6);
    }

    #[pg_test]
    fn test_cumulative_log() {
        let returns = vec![0.01, -0.02, 0.03];
        // 0.01 - 0.02 + 0.03 = 0.02
        let ret = pgquant_cumulative_log_return(returns);
        assert!((ret - 0.02).abs() < 1e-6);
    }

    #[pg_test]
    fn test_pgquant_portfolio_returns_matches_single_symbol_and_multi_symbol() {
        Spi::run(
            "CREATE TEMP TABLE port_prices (symbol text, date date, price double precision);",
        )
        .unwrap();
        Spi::run(
            "INSERT INTO port_prices VALUES
            ('MSFT', '2026-01-01', 200.0),
            ('AAPL', '2026-01-01', 100.0),
            ('AAPL', '2026-01-02', 110.0),
            ('MSFT', '2026-01-02', 190.0),
            ('AAPL', '2026-01-03', 99.0),
            ('MSFT', '2026-01-03', 209.0);",
        )
        .unwrap();

        // 2 symbols x 3 dates with weights [0.6, 0.4] (AAPL=0.6, MSFT=0.4)
        let rows: Vec<_> = pgquant_portfolio_returns(
            "SELECT symbol, date, price FROM port_prices ORDER BY date, symbol",
            vec![0.6, 0.4],
        )
        .unwrap()
        .collect();
        assert_eq!(rows.len(), 2);
        assert!((rows[0].1 - 0.04).abs() < 1e-12);
        assert!((rows[0].2 - 1.04).abs() < 1e-12);
        assert!((rows[1].1 - (-0.02)).abs() < 1e-12);
        assert!((rows[1].2 - 1.0192).abs() < 1e-12);

        // Single-symbol portfolio with weight 1.0 reproduces pgquant_simple_returns
        let single_query =
            "SELECT symbol, date, price FROM port_prices WHERE symbol = 'AAPL' ORDER BY date";
        let single_port: Vec<_> = pgquant_portfolio_returns(single_query, vec![1.0])
            .unwrap()
            .collect();
        let simple: Vec<_> = pgquant_simple_returns(single_query).collect();
        assert_eq!(single_port.len(), simple.len());
        for (p, s) in single_port.iter().zip(simple.iter()) {
            assert_eq!(p.0, s.1);
            assert!((p.1 - s.2).abs() < 1e-12);
        }
    }
}
