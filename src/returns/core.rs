use crate::spi_helpers::fetch_timeseries;
use pgrx::prelude::*;
use std::collections::{BTreeMap, BTreeSet};

#[derive(Debug, PartialEq)]
pub enum PriceError {
    InvalidCurrentPrice,
    InvalidPreviousPrice,
}

impl std::fmt::Display for PriceError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            PriceError::InvalidCurrentPrice => {
                write!(f, "Price p_t must be strictly positive and finite")
            }
            PriceError::InvalidPreviousPrice => {
                write!(
                    f,
                    "Previous price p_t_minus_1 must be strictly positive and finite"
                )
            }
        }
    }
}

/// Standalone mathematical computation for log return of a single period.
pub fn compute_log_return(p_t: f64, p_t_minus_1: f64) -> Result<f64, PriceError> {
    if p_t <= 0.0 || !p_t.is_finite() {
        return Err(PriceError::InvalidCurrentPrice);
    }
    if p_t_minus_1 <= 0.0 || !p_t_minus_1.is_finite() {
        return Err(PriceError::InvalidPreviousPrice);
    }

    let relative_change = (p_t - p_t_minus_1) / p_t_minus_1;
    let log_return = if relative_change.is_finite() && relative_change > -0.5 {
        relative_change.ln_1p()
    } else {
        p_t.ln() - p_t_minus_1.ln()
    };

    Ok(log_return)
}

/// Standalone mathematical computation for simple return of a single period.
pub fn compute_simple_return(p_t: f64, p_t_minus_1: f64) -> Result<f64, PriceError> {
    if p_t <= 0.0 || !p_t.is_finite() {
        return Err(PriceError::InvalidCurrentPrice);
    }
    if p_t_minus_1 <= 0.0 || !p_t_minus_1.is_finite() {
        return Err(PriceError::InvalidPreviousPrice);
    }

    Ok((p_t - p_t_minus_1) / p_t_minus_1)
}

/// Standalone mathematical computation for annualizing daily simple return.
pub fn compute_annualize_simple(daily_return: f64, trading_days: i32) -> Result<f64, &'static str> {
    if trading_days <= 0 {
        return Err("Trading days must be strictly positive");
    }

    if !daily_return.is_finite() {
        return Err("Daily return must be finite");
    }

    if daily_return <= -1.0 {
        return Err("Daily return must be greater than -1");
    }
    let result = (1.0 + daily_return).powi(trading_days) - 1.0;

    if !result.is_finite() {
        return Err("Annualized return must be finite");
    }

    Ok(result)
}

/// Standalone mathematical computation for annualizing daily log return.
pub fn compute_annualize_log(daily_return: f64, trading_days: i32) -> Result<f64, &'static str> {
    if trading_days <= 0 {
        return Err("Trading days must be strictly positive");
    }

    if !daily_return.is_finite() {
        return Err("Daily return must be finite");
    }
    let result = daily_return * (trading_days as f64);

    if !result.is_finite() {
        return Err("Annualized return must be finite");
    }

    Ok(result)
}

/// Computes the cumulative simple return from an array of simple returns.
///
/// Each return must be finite and greater than or equal to -1.0.
/// Returns `0.0` when the input array is empty.
pub fn compute_cumulative_simple_return(returns: &[f64]) -> Result<f64, &'static str> {
    if returns.iter().any(|&r| !r.is_finite()) {
        return Err("Returns must be finite");
    }

    if returns.iter().any(|&r| r < -1.0) {
        return Err("Simple returns must be at least -1");
    }

    let result = returns.iter().fold(1.0, |acc, &r| acc * (1.0 + r)) - 1.0;

    if !result.is_finite() {
        return Err("Cumulative return must be finite");
    }

    Ok(result)
}

/// Computes the cumulative log return from an array of log returns.
///
/// Returns `0.0` when the input array is empty.
pub fn compute_cumulative_log_return(returns: &[f64]) -> Result<f64, &'static str> {
    if returns.iter().any(|&r| !r.is_finite()) {
        return Err("Returns must be finite");
    }

    let result: f64 = returns.iter().sum();

    if !result.is_finite() {
        return Err("Cumulative return must be finite");
    }

    Ok(result)
}

// Input must already be sorted by symbol and date.
fn find_duplicate_price_date(
    timeseries: &[(String, pgrx::datum::Date, f64)],
) -> Option<&(String, pgrx::datum::Date, f64)> {
    let (symbol, date) = crate::spi_helpers::find_duplicate_symbol_date(
        timeseries.iter().map(|row| (row.0.as_str(), &row.1)),
    )?;

    timeseries
        .iter()
        .filter(|row| {
            row.0.as_str() == symbol && row.1.to_pg_epoch_days() == date.to_pg_epoch_days()
        })
        .nth(1)
}

fn validate_unique_price_dates(timeseries: &[(String, pgrx::datum::Date, f64)], function: &str) {
    if let Some((symbol, date, _)) = find_duplicate_price_date(timeseries) {
        pgrx::error!("{}: duplicate price for {} on {}", function, symbol, date);
    }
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
/// Duplicate symbol-date combinations are rejected.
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
    validate_unique_price_dates(&timeseries, "pgquant_log_returns");

    if timeseries.is_empty() {
        return pgrx::iter::TableIterator::new(Vec::new());
    }

    let mut results = Vec::with_capacity(timeseries.len());
    let mut iter = timeseries.into_iter();
    let mut prev = iter.next().unwrap();

    for current in iter {
        if current.0 == prev.0 {
            let log_ret = match compute_log_return(current.2, prev.2) {
                Ok(value) => value,
                Err(PriceError::InvalidCurrentPrice) => {
                    pgrx::error!("pgquant_log_returns: price for {} on {} must be strictly positive and finite", current.0, current.1);
                }

                Err(PriceError::InvalidPreviousPrice) => {
                    pgrx::error!("pgquant_log_returns: previous price for {} on {} must be strictly positive and finite", prev.0, prev.1);
                }
            };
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
/// Duplicate symbol-date combinations are rejected.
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
    validate_unique_price_dates(&timeseries, "pgquant_simple_returns");

    if timeseries.is_empty() {
        return pgrx::iter::TableIterator::new(Vec::new());
    }

    let mut results = Vec::with_capacity(timeseries.len());
    let mut iter = timeseries.into_iter();
    let mut prev = iter.next().unwrap();

    for current in iter {
        if current.0 == prev.0 {
            let simple_ret = match compute_simple_return(current.2, prev.2) {
                Ok(value) => value,

                Err(PriceError::InvalidCurrentPrice) => {
                    pgrx::error!("pgquant_simple_returns: price for {} on {} must be strictly positive and finite", current.0, current.1);
                }

                Err(PriceError::InvalidPreviousPrice) => {
                    pgrx::error!("pgquant_simple_returns: previous price for {} on {} must be strictly positive and finite", prev.0, prev.1);
                }
            };
            results.push((current.0, current.1, simple_ret));
            prev.2 = current.2;
        } else {
            prev = current;
        }
    }

    pgrx::iter::TableIterator::new(results)
}
/// Validates the portfolio weight vector.
fn validate_portfolio_weights(weights: &[f64]) -> Result<(), &'static str> {
    if weights.is_empty() {
        return Err("Weights array cannot be empty");
    }

    if weights.iter().any(|w| !w.is_finite()) {
        return Err("Weights array cannot contain NaN or infinite values");
    }

    if weights.iter().all(|&w| w == 0.0) {
        return Err("Weights array cannot be all zero");
    }

    Ok(())
}
/// Computes weighted simple returns and cumulative portfolio growth.
///
/// Weights correspond to symbols in alphabetical order.
/// Prices are aligned on common dates before computing returns.
fn compute_portfolio_returns<D: Ord + Copy + std::fmt::Display>(
    mut prices: Vec<(String, D, f64)>,
    weights: &[f64],
) -> Result<Vec<(D, f64, f64)>, String> {
    validate_portfolio_weights(weights).map_err(str::to_string)?;

    let symbols: BTreeSet<&str> = prices.iter().map(|row| row.0.as_str()).collect();

    if weights.len() != symbols.len() {
        return Err(format!(
            "Weights length ({}) must match the number of symbols ({})",
            weights.len(),
            symbols.len()
        ));
    }

    let symbol_weights: BTreeMap<String, f64> = symbols
        .into_iter()
        .zip(weights.iter().copied())
        .map(|(symbol, weight)| (symbol.to_string(), weight))
        .collect();

    prices.sort_by(|a, b| a.0.cmp(&b.0).then(a.1.cmp(&b.1)));

    let mut prices_by_date: BTreeMap<D, BTreeMap<String, f64>> = BTreeMap::new();

    for (symbol, date, price) in prices {
        if !price.is_finite() || price <= 0.0 {
            return Err(format!(
                "pgquant_portfolio_returns: price for {} on {} must be strictly positive and finite",
                symbol, date
            ));
        }

        if prices_by_date
            .entry(date)
            .or_default()
            .insert(symbol, price)
            .is_some()
        {
            return Err("Duplicate symbol/date pair in portfolio prices".to_string());
        }
    }

    let aligned_prices: Vec<_> = prices_by_date
        .into_iter()
        .filter(|(_, prices)| prices.len() == symbol_weights.len())
        .collect();

    if aligned_prices.len() < 2 {
        return Err(format!(
            "pgquant_portfolio_returns: Need at least 2 dates shared by all symbols (found {})",
            aligned_prices.len()
        ));
    }

    let mut results = Vec::new();
    let mut growth_of_one = 1.0;

    for pair in aligned_prices.windows(2) {
        let (previous_date, previous_prices) = &pair[0];
        let (current_date, current_prices) = &pair[1];

        let mut portfolio_return = 0.0;

        for (symbol, weight) in &symbol_weights {
            let simple_return = compute_simple_return(
                current_prices[symbol],
                previous_prices[symbol],
            ).map_err(|e| match e {
                PriceError::InvalidCurrentPrice => format!(
                    "pgquant_portfolio_returns: price for {} on {} must be strictly positive and finite",
                    symbol, current_date
                ),
                PriceError::InvalidPreviousPrice => format!(
                    "pgquant_portfolio_returns: previous price for {} on {} must be strictly positive and finite",
                    symbol, previous_date
                ),
            })?;

            portfolio_return += weight * simple_return;
        }

        growth_of_one *= 1.0 + portfolio_return;
        results.push((*current_date, portfolio_return, growth_of_one));
    }

    Ok(results)
}

/// Computes a portfolio return series and equity curve.
///
/// Weights follow alphabetical symbol order and do not
/// need to sum to one.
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

    let mut prices = fetch_timeseries(query)?;

    prices.sort_by(|a, b| a.0.cmp(&b.0).then(a.1.cmp(&b.1)));
    validate_unique_price_dates(&prices, "pgquant_portfolio_returns");

    let rows =
        compute_portfolio_returns(prices, &weights).unwrap_or_else(|e| pgrx::error!("{}", e));

    Ok(pgrx::iter::TableIterator::new(rows))
}

/// Annualizes a daily simple return given a number of trading days in a year (e.g., 252).
#[pg_extern]
pub fn pgquant_annualize_simple(daily_return: f64, trading_days: i32) -> f64 {
    compute_annualize_simple(daily_return, trading_days)
        .unwrap_or_else(|e| pgrx::error!("pgquant_annualize_simple: {}", e))
}

/// Annualizes a daily log return given a number of trading days in a year (e.g., 252).
#[pg_extern]
pub fn pgquant_annualize_log(daily_return: f64, trading_days: i32) -> f64 {
    compute_annualize_log(daily_return, trading_days)
        .unwrap_or_else(|e| pgrx::error!("pgquant_annualize_log: {}", e))
}

/// Computes the cumulative simple return from an array of simple returns.
/// Each return must be finite and greater than or equal to -1.0.
#[pg_extern]
pub fn pgquant_cumulative_simple_return(returns: Vec<f64>) -> f64 {
    compute_cumulative_simple_return(&returns)
        .unwrap_or_else(|e| pgrx::error!("pgquant_cumulative_simple_return: {}", e))
}

/// Computes the cumulative log return from an array of log returns.
#[pg_extern]
pub fn pgquant_cumulative_log_return(returns: Vec<f64>) -> f64 {
    compute_cumulative_log_return(&returns)
        .unwrap_or_else(|e| pgrx::error!("pgquant_cumulative_log_return: {}", e))
}

#[cfg(test)]
mod unit_tests {

    #[test]
    fn test_portfolio_returns_hand_computed() {
        // A: 100 -> 110 -> 99 (+10%, -10%)
        // B: 200 -> 190 -> 209 (-5%, +10%)
        // Weights: A=0.6, B=0.4
        // Date 2: 0.6*0.10 + 0.4*(-0.05) = 0.04
        // Date 3: 0.6*(-0.10) + 0.4*0.10 = -0.02
        // Growth: 1.04 * 0.98 = 1.0192
        let prices = vec![
            ("B".to_string(), 1, 200.0),
            ("A".to_string(), 3, 99.0),
            ("A".to_string(), 1, 100.0),
            ("B".to_string(), 3, 209.0),
            ("A".to_string(), 2, 110.0),
            ("B".to_string(), 2, 190.0),
        ];

        let rows = compute_portfolio_returns(prices, &[0.6, 0.4]).unwrap();

        assert_eq!(rows.len(), 2);
        assert_eq!(rows[0].0, 2);
        assert!((rows[0].1 - 0.04).abs() < 1e-12);
        assert!((rows[0].2 - 1.04).abs() < 1e-12);

        assert_eq!(rows[1].0, 3);
        assert!((rows[1].1 + 0.02).abs() < 1e-12);
        assert!((rows[1].2 - 1.0192).abs() < 1e-12);
    }

    #[test]
    fn test_portfolio_invalid_weights() {
        let prices = vec![("A".to_string(), 1, 100.0), ("A".to_string(), 2, 110.0)];

        for weights in [
            vec![],
            vec![0.0],
            vec![f64::NAN],
            vec![f64::INFINITY],
            vec![f64::NEG_INFINITY],
            vec![0.5, 0.5],
        ] {
            assert!(compute_portfolio_returns(prices.clone(), &weights).is_err());
        }
    }

    #[test]
    fn test_portfolio_single_symbol() {
        let prices = vec![
            ("A".to_string(), 1, 100.0),
            ("A".to_string(), 2, 110.0),
            ("A".to_string(), 3, 99.0),
        ];

        let rows = compute_portfolio_returns(prices, &[1.0]).unwrap();

        assert_eq!(rows.len(), 2);
        assert_eq!(rows[0].1, compute_simple_return(110.0, 100.0).unwrap());
        assert_eq!(rows[1].1, compute_simple_return(99.0, 110.0).unwrap());
    }

    #[test]
    fn test_portfolio_leverage_and_short_weights() {
        let prices = vec![
            ("A".to_string(), 1, 100.0),
            ("A".to_string(), 2, 110.0),
            ("B".to_string(), 1, 100.0),
            ("B".to_string(), 2, 105.0),
        ];

        // Leverage and short exposure:
        // 2.0 * 0.10 - 0.5 * 0.05 = 0.175
        let rows = compute_portfolio_returns(prices, &[2.0, -0.5]).unwrap();

        assert_eq!(rows.len(), 1);
        assert!((rows[0].1 - 0.175).abs() < 1e-12);
        assert!((rows[0].2 - 1.175).abs() < 1e-12);
    }

    #[test]
    fn test_portfolio_no_shared_dates() {
        let prices = vec![
            ("A".to_string(), 1, 100.0),
            ("A".to_string(), 2, 110.0),
            ("B".to_string(), 3, 200.0),
            ("B".to_string(), 4, 210.0),
        ];

        let err = compute_portfolio_returns(prices, &[0.5, 0.5]).unwrap_err();

        assert_eq!(
            err,
            "pgquant_portfolio_returns: Need at least 2 dates shared by all symbols (found 0)"
        );
    }

    #[test]
    fn test_portfolio_one_shared_date() {
        let prices = vec![
            ("A".to_string(), 1, 100.0),
            ("A".to_string(), 2, 110.0),
            ("B".to_string(), 2, 200.0),
            ("B".to_string(), 3, 210.0),
        ];

        let err = compute_portfolio_returns(prices, &[0.5, 0.5]).unwrap_err();

        assert_eq!(
            err,
            "pgquant_portfolio_returns: Need at least 2 dates shared by all symbols (found 1)"
        );
    }

    #[test]
    fn test_portfolio_missing_dates() {
        let prices = vec![
            ("A".to_string(), 1, 100.0),
            ("A".to_string(), 2, 110.0),
            ("A".to_string(), 3, 121.0),
            ("B".to_string(), 1, 200.0),
            ("B".to_string(), 3, 230.0),
        ];

        let rows = compute_portfolio_returns(prices, &[0.5, 0.5]).unwrap();

        // Common dates: 1 and 3.
        // A returns 21%, B returns 15%.
        // Equal-weighted portfolio return is 18%.
        assert_eq!(rows.len(), 1);
        assert_eq!(rows[0].0, 3);
        assert!((rows[0].1 - 0.18).abs() < 1e-12);
        assert!((rows[0].2 - 1.18).abs() < 1e-12);
    }

    #[test]
    fn test_portfolio_duplicate_dates() {
        let prices = vec![
            ("A".to_string(), 1, 100.0),
            ("A".to_string(), 1, 105.0),
            ("A".to_string(), 2, 110.0),
        ];

        assert!(compute_portfolio_returns(prices, &[1.0]).is_err());
    }

    #[test]
    fn test_portfolio_empty_prices() {
        assert!(compute_portfolio_returns::<i32>(vec![], &[1.0]).is_err());
    }

    use super::*;

    #[test]
    fn duplicate_return_dates_valid_series() {
        use pgrx::datum::Date;

        let d1 = Date::try_from(0_i32).unwrap();
        let d2 = Date::try_from(1_i32).unwrap();

        let rows = vec![
            ("A".to_string(), d1, 100.0),
            ("A".to_string(), d2, 110.0),
            ("B".to_string(), d1, 200.0),
            ("B".to_string(), d2, 210.0),
        ];

        assert!(find_duplicate_price_date(&[]).is_none());
        assert!(find_duplicate_price_date(&rows[..1]).is_none());
        assert!(find_duplicate_price_date(&rows).is_none());
    }

    #[test]
    fn duplicate_return_dates_identical_later_prices() {
        use pgrx::datum::Date;

        let d1 = Date::try_from(0_i32).unwrap();
        let d2 = Date::try_from(1_i32).unwrap();

        let rows = vec![
            ("A".to_string(), d1, 100.0),
            ("A".to_string(), d2, 110.0),
            ("A".to_string(), d2, 110.0),
        ];

        let duplicate = find_duplicate_price_date(&rows).unwrap();

        assert_eq!(duplicate.0, "A");
        assert_eq!(duplicate.1.to_pg_epoch_days(), d2.to_pg_epoch_days());
    }

    #[test]
    fn test_compute_log_return() {
        let ret = compute_log_return(105.0, 100.0).unwrap();
        assert!((ret - 0.048790164169).abs() < 1e-6);
    }
    #[test]
    fn test_compute_log_return_extreme_prices() {
        let expected = 1418.3924172843322;

        let large_to_small = compute_log_return(1e308, 1e-308).unwrap();
        let small_to_large = compute_log_return(1e-308, 1e308).unwrap();

        let near_total_loss = compute_log_return(1e-10, 1.0).unwrap();
        assert!((near_total_loss - (-23.025850929940457)).abs() < 1e-12);

        assert!(large_to_small.is_finite());
        assert!((large_to_small - expected).abs() < 1e-12);

        assert!(small_to_large.is_finite());
        assert!((small_to_large + expected).abs() < 1e-12);
    }

    #[test]
    fn test_compute_simple_return() {
        let ret = compute_simple_return(105.0, 100.0).unwrap();
        assert!((ret - 0.05).abs() < 1e-12);
    }

    #[test]
    fn test_returns_validation() {
        assert_eq!(
            compute_log_return(-1.0, 100.0),
            Err(PriceError::InvalidCurrentPrice)
        );
        assert_eq!(
            compute_log_return(f64::NAN, 100.0),
            Err(PriceError::InvalidCurrentPrice)
        );
        assert_eq!(
            compute_log_return(100.0, 0.0),
            Err(PriceError::InvalidPreviousPrice)
        );
        assert_eq!(
            compute_simple_return(-1.0, 100.0),
            Err(PriceError::InvalidCurrentPrice)
        );
        assert_eq!(
            compute_simple_return(100.0, 0.0),
            Err(PriceError::InvalidPreviousPrice)
        );
    }

    #[test]
    fn test_annualize_simple() {
        let ret = compute_annualize_simple(0.001, 252).unwrap();
        let expected = (1.001_f64).powi(252) - 1.0;
        assert!((ret - expected).abs() < 1e-6);
    }

    #[test]
    fn test_annualize_log() {
        let ret = compute_annualize_log(0.001, 252).unwrap();
        assert!((ret - 0.252).abs() < 1e-6);
    }

    #[test]
    fn test_cumulative_simple() {
        let returns = [0.01, -0.02, 0.03];
        let ret = compute_cumulative_simple_return(&returns).unwrap();
        assert!((ret - 0.019494).abs() < 1e-6);
    }

    #[test]
    fn test_cumulative_simple_rejects_below_minus_one() {
        let result = compute_cumulative_simple_return(&[-1.01]);
        assert!(result.is_err());
    }
    #[test]
    fn test_cumulative_simple_rejects_invalid_sequences() {
        for returns in [[-2.0, -2.0], [0.1, -2.0], [-1.0, -2.0]] {
            assert!(compute_cumulative_simple_return(&returns).is_err());
        }
    }

    #[test]
    fn test_cumulative_simple_loss_boundary() {
        assert_eq!(compute_cumulative_simple_return(&[-1.0]), Ok(-1.0));
        let result = compute_cumulative_simple_return(&[-0.999]).unwrap();
        assert!((result + 0.999).abs() < 1e-12);
    }

    #[test]
    fn test_cumulative_log_below_minus_one() {
        assert_eq!(compute_cumulative_log_return(&[-2.0, -2.0]), Ok(-4.0));
    }

    #[test]
    fn test_cumulative_log() {
        let returns = [0.01, -0.02, 0.03];
        let ret = compute_cumulative_log_return(&returns).unwrap();
        assert!((ret - 0.02).abs() < 1e-6);
    }
}

#[cfg(feature = "pg_test")]
#[pg_schema]
mod tests {

    #[pg_test]
    fn test_pgquant_portfolio_returns_sql() {
        Spi::run(
            "CREATE TEMP TABLE portfolio_prices (
                symbol text,
                date date,
                price double precision
            );",
        )
        .unwrap();

        Spi::run(
            "INSERT INTO portfolio_prices VALUES
                ('B', '2026-01-01', 200.0),
                ('A', '2026-01-01', 100.0),
                ('A', '2026-01-02', 110.0),
                ('B', '2026-01-02', 190.0),
                ('A', '2026-01-03', 99.0),
                ('B', '2026-01-03', 209.0);",
        )
        .unwrap();

        // A = 0.6, B = 0.4.
        // First return = 0.04, growth = 1.04.
        // Second return = -0.02, growth = 1.0192.
        let rows: Vec<_> = pgquant_portfolio_returns(
            "SELECT symbol, date, price FROM portfolio_prices
             ORDER BY date DESC, symbol DESC",
            vec![0.6, 0.4],
        )
        .unwrap()
        .collect();

        assert_eq!(rows.len(), 2);
        assert!((rows[0].1 - 0.04).abs() < 1e-12);
        assert!((rows[0].2 - 1.04).abs() < 1e-12);
        assert!((rows[1].1 + 0.02).abs() < 1e-12);
        assert!((rows[1].2 - 1.0192).abs() < 1e-12);

        // Verify that the generated SQL function is callable.
        let count = Spi::get_one::<i64>(
            "SELECT count(*) FROM pgquant_portfolio_returns(
                'SELECT symbol, date, price FROM portfolio_prices',
                ARRAY[0.6, 0.4]::double precision[]
            )",
        )
        .unwrap()
        .unwrap();

        assert_eq!(count, 2);

        // Both SQL function names must return identical results.
        let aliases_match = Spi::get_one::<bool>(
            "WITH original AS (
                SELECT * FROM pgquant_portfolio_returns(
                    'SELECT symbol, date, price FROM portfolio_prices',
                    ARRAY[0.6, 0.4]::double precision[]
                )
            ), alias AS (
                SELECT * FROM pgq_portfolio_returns(
                    'SELECT symbol, date, price FROM portfolio_prices',
                    ARRAY[0.6, 0.4]::double precision[]
                )
            )
            SELECT NOT EXISTS (
                (SELECT * FROM original EXCEPT ALL SELECT * FROM alias)
                UNION ALL
                (SELECT * FROM alias EXCEPT ALL SELECT * FROM original)
            )",
        )
        .unwrap()
        .unwrap();

        assert!(aliases_match);

        // A single symbol with weight 1 must reproduce
        // the existing simple return series exactly.
        let query = "SELECT symbol, date, price FROM portfolio_prices
             WHERE symbol = 'A'";

        let portfolio: Vec<_> = pgquant_portfolio_returns(query, vec![1.0])
            .unwrap()
            .collect();

        let simple: Vec<_> = pgquant_simple_returns(query).collect();

        assert_eq!(portfolio.len(), simple.len());

        for (p, s) in portfolio.iter().zip(simple.iter()) {
            assert_eq!(p.0, s.1);
            assert_eq!(p.1, s.2);
        }
    }

    #[pg_test(
        error = "pgquant_portfolio_returns: Need at least 2 dates shared by all symbols (found 0)"
    )]
    fn test_pgquant_portfolio_no_shared_dates() {
        let _ = pgquant_portfolio_returns(
            "SELECT * FROM (VALUES
                ('A'::text, DATE '2026-01-01', 100.0::float8),
                ('A', DATE '2026-01-02', 110.0),
                ('B', DATE '2026-01-03', 200.0),
                ('B', DATE '2026-01-04', 210.0)
            ) AS prices(symbol, date, price)",
            vec![0.5, 0.5],
        );
    }

    #[pg_test(
        error = "pgquant_portfolio_returns: Need at least 2 dates shared by all symbols (found 1)"
    )]
    fn test_pgquant_portfolio_one_shared_date() {
        let _ = pgquant_portfolio_returns(
            "SELECT * FROM (VALUES
                ('A'::text, DATE '2026-01-01', 100.0::float8),
                ('A', DATE '2026-01-02', 110.0),
                ('B', DATE '2026-01-02', 200.0),
                ('B', DATE '2026-01-03', 210.0)
            ) AS prices(symbol, date, price)",
            vec![0.5, 0.5],
        );
    }

    #[pg_test(error = "Weights array cannot be empty")]
    fn test_pgquant_portfolio_empty_weights() {
        let _ = pgquant_portfolio_returns("SELECT 'A'::text, CURRENT_DATE, 100.0::float8", vec![]);
    }

    #[pg_test(error = "Weights array cannot be all zero")]
    fn test_pgquant_portfolio_zero_weights() {
        let _ =
            pgquant_portfolio_returns("SELECT 'A'::text, CURRENT_DATE, 100.0::float8", vec![0.0]);
    }

    #[pg_test(error = "Weights array cannot contain NaN or infinite values")]
    fn test_pgquant_portfolio_nonfinite_weights() {
        let _ = pgquant_portfolio_returns(
            "SELECT 'A'::text, CURRENT_DATE, 100.0::float8",
            vec![f64::NAN],
        );
    }

    #[pg_test(error = "Weights length (2) must match the number of symbols (1)")]
    fn test_pgquant_portfolio_wrong_weight_count() {
        let _ = pgquant_portfolio_returns(
            "SELECT 'A'::text, CURRENT_DATE, 100.0::float8",
            vec![0.5, 0.5],
        );
    }

    use super::*;

    fn duplicate_price_query(order: &str) -> String {
        format!(
            "SELECT * FROM (VALUES
                ('A'::text, DATE '2026-01-01', 100::double precision),
                ('A', DATE '2026-01-01', 110::double precision),
                ('A', DATE '2026-01-02', 121::double precision)
            ) AS prices(symbol, date, price)
            ORDER BY date, price {}",
            order
        )
    }

    #[pg_test]
    #[should_panic(expected = "duplicate price for A")]
    fn duplicate_return_dates_simple_asc() {
        let _: Vec<_> = pgquant_simple_returns(&duplicate_price_query("ASC")).collect();
    }

    #[pg_test]
    #[should_panic(expected = "duplicate price for A")]
    fn duplicate_return_dates_simple_desc() {
        let _: Vec<_> = pgquant_simple_returns(&duplicate_price_query("DESC")).collect();
    }

    #[pg_test]
    #[should_panic(expected = "duplicate price for A")]
    fn duplicate_return_dates_log_asc() {
        let _: Vec<_> = pgquant_log_returns(&duplicate_price_query("ASC")).collect();
    }

    #[pg_test]
    #[should_panic(expected = "duplicate price for A")]
    fn duplicate_return_dates_log_desc() {
        let _: Vec<_> = pgquant_log_returns(&duplicate_price_query("DESC")).collect();
    }

    #[pg_test]
    fn test_pgquant_log_return() {
        let ret = pgquant_log_return(105.0, 100.0);
        assert!((ret - 0.048790164169).abs() < 1e-6);
    }
    #[pg_test]
    fn test_pgquant_log_returns_extreme_prices() {
        Spi::run(
            "CREATE TEMP TABLE test_extreme_prices (
                symbol text,
                date date,
                price double precision
            );",
        )
        .unwrap();

        Spi::run(
            "INSERT INTO test_extreme_prices VALUES
                ('TEST', '2026-01-01', 1e-308),
                ('TEST', '2026-01-02', 1e308),
                ('TEST', '2026-01-03', 1e-308);",
        )
        .unwrap();

        let results: Vec<_> =
            pgquant_log_returns("SELECT symbol, date, price FROM test_extreme_prices").collect();

        let expected = 1e308_f64.ln() - 1e-308_f64.ln();

        assert_eq!(results.len(), 2);
        assert!(results[0].2.is_finite());
        assert!((results[0].2 - expected).abs() < 1e-12);
        assert!(results[1].2.is_finite());
        assert!((results[1].2 + expected).abs() < 1e-12);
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
    #[should_panic(expected = "pgquant_log_returns: price for AAPL")]
    fn test_pgquant_log_returns_nan_input() {
        Spi::run(
            "CREATE TEMP TABLE test_nan_prices (
               symbol text,
               date date,
               price double precision
           );",
        )
        .unwrap();

        Spi::run(
            "INSERT INTO test_nan_prices VALUES
           ('AAPL', '2026-10-01', 150.0),
           ('AAPL', '2026-10-02', 'NaN');",
        )
        .unwrap();

        let query = "
           SELECT symbol, date, price
           FROM test_nan_prices
           ORDER BY symbol, date;
       ";

        let _results: Vec<_> = pgquant_log_returns(query).collect();
    }

    #[pg_test]
    #[should_panic(expected = "pgquant_log_returns: previous price for AAPL")]
    fn test_pgquant_log_returns_nan_previous_price() {
        Spi::run(
            "CREATE TEMP TABLE test_nan_previous_prices (
                symbol text,
                date date,
                price double precision
            );",
        )
        .unwrap();

        Spi::run(
            "INSERT INTO test_nan_previous_prices VALUES
            ('AAPL', '2026-10-01', 'NaN'),
            ('AAPL', '2026-10-02', 150.0);",
        )
        .unwrap();

        let query = "
            SELECT symbol, date, price
            FROM test_nan_previous_prices
            ORDER BY symbol, date;
        ";

        let _results: Vec<_> = pgquant_log_returns(query).collect();
    }

    #[pg_test]
    #[should_panic(expected = "pgquant_simple_returns: price for AAPL")]
    fn test_pgquant_simple_returns_nan_input() {
        Spi::run(
            "CREATE TEMP TABLE test_nan_prices (
                symbol text,
                date date,
                price double precision
            );",
        )
        .unwrap();

        Spi::run(
            "INSERT INTO test_nan_prices VALUES
            ('AAPL', '2026-10-01', 150.0),
            ('AAPL', '2026-10-02', 'NaN');",
        )
        .unwrap();

        let query = "
            SELECT symbol, date, price
            FROM test_nan_prices
            ORDER BY symbol, date;
        ";

        let _results: Vec<_> = pgquant_simple_returns(query).collect();
    }

    #[pg_test]
    #[should_panic(expected = "pgquant_simple_returns: previous price for AAPL")]
    fn test_pgquant_simple_nan_previous_price() {
        Spi::run(
            "CREATE TEMP TABLE test_nan_prices (
                symbol text,
                date date,
                price double precision
            );",
        )
        .unwrap();

        Spi::run(
            "INSERT INTO test_nan_prices VALUES
            ('AAPL', '2026-10-01', 'Nan'),
            ('AAPL', '2026-10-02', 150.0);",
        )
        .unwrap();

        let query = "
            SELECT symbol, date, price
            FROM test_nan_prices
            ORDER BY symbol, date;
        ";

        let _results: Vec<_> = pgquant_simple_returns(query).collect();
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
    #[should_panic(expected = "pgquant_log_returns: price for AAPL")]
    fn test_pgquant_log_returns_zero_price() {
        Spi::run(
            "CREATE TEMP TABLE test_zero_prices (
                symbol text,
                date date,
                price double precision
            );",
        )
        .unwrap();

        Spi::run(
            "INSERT INTO test_zero_prices VALUES
            ('AAPL', '2026-10-01', 150.0),
            ('AAPL', '2026-10-02', 0.0);",
        )
        .unwrap();

        let query = "SELECT symbol, date, price FROM test_zero_prices ORDER BY symbol, date;";
        let _results: Vec<_> = pgquant_log_returns(query).collect();
    }

    #[pg_test]
    #[should_panic(expected = "pgquant_log_returns: price for AAPL")]
    fn test_pgquant_log_returns_negative_price() {
        Spi::run(
            "CREATE TEMP TABLE test_negative_prices (
                symbol text,
                date date,
                price double precision
            );",
        )
        .unwrap();

        Spi::run(
            "INSERT INTO test_negative_prices VALUES
            ('AAPL', '2026-10-01', 150.0),
            ('AAPL', '2026-10-02', -10.0);",
        )
        .unwrap();

        let query = "SELECT symbol, date, price FROM test_negative_prices ORDER BY symbol, date;";
        let _results: Vec<_> = pgquant_log_returns(query).collect();
    }

    #[pg_test]
    #[should_panic(expected = "pgquant_simple_returns: price for AAPL")]
    fn test_pgquant_simple_returns_zero_price() {
        Spi::run(
            "CREATE TEMP TABLE test_zero_prices (
                symbol text,
                date date,
                price double precision
            );",
        )
        .unwrap();

        Spi::run(
            "INSERT INTO test_zero_prices VALUES
            ('AAPL', '2026-10-01', 150.0),
            ('AAPL', '2026-10-02', 0.0);",
        )
        .unwrap();

        let query = "SELECT symbol, date, price FROM test_zero_prices ORDER BY symbol, date;";
        let _results: Vec<_> = pgquant_simple_returns(query).collect();
    }

    #[pg_test]
    #[should_panic(expected = "pgquant_simple_returns: price for AAPL")]
    fn test_pgquant_simple_returns_negative_price() {
        Spi::run(
            "CREATE TEMP TABLE test_negative_prices (
                symbol text,
                date date,
                price double precision
            );",
        )
        .unwrap();

        Spi::run(
            "INSERT INTO test_negative_prices VALUES
            ('AAPL', '2026-10-01', 150.0),
            ('AAPL', '2026-10-02', -10.0);",
        )
        .unwrap();

        let query = "SELECT symbol, date, price FROM test_negative_prices ORDER BY symbol, date;";
        let _results: Vec<_> = pgquant_simple_returns(query).collect();
    }

    #[pg_test]
    fn test_annualize_simple() {
        let ret = pgquant_annualize_simple(0.001, 252);
        let expected = (1.001_f64).powi(252) - 1.0;
        assert!((ret - expected).abs() < 1e-6);
    }

    #[pg_test]
    fn test_annualize_log() {
        let ret = pgquant_annualize_log(0.001, 252);
        assert!((ret - 0.252).abs() < 1e-6);
    }

    #[pg_test]
    #[should_panic(expected = "pgquant_annualize_simple: Trading days must be strictly positive")]
    fn test_pgquant_annualize_simple_invalid_trading_days() {
        pgquant_annualize_simple(0.001, 0);
    }

    #[pg_test]
    #[should_panic(expected = "pgquant_annualize_simple: Daily return must be finite")]
    fn test_pgquant_annualize_simple_nan_input() {
        pgquant_annualize_simple(f64::NAN, 252);
    }

    #[pg_test]
    #[should_panic(expected = "pgquant_annualize_simple: Daily return must be greater than -1")]
    fn test_pgquant_annualize_simple_invalid_return() {
        pgquant_annualize_simple(-1.0, 252);
    }

    #[pg_test]
    #[should_panic(expected = "pgquant_annualize_log: Trading days must be strictly positive")]
    fn test_pgquant_annualize_log_invalid_trading_days() {
        pgquant_annualize_log(0.001, 0);
    }

    #[pg_test]
    #[should_panic(expected = "pgquant_annualize_log: Daily return must be finite")]
    fn test_pgquant_annualize_log_nan_input() {
        pgquant_annualize_log(f64::NAN, 252);
    }

    #[pg_test]
    #[should_panic(expected = "pgquant_annualize_simple: Daily return must be finite")]
    fn test_pgquant_annualize_simple_infinite_input() {
        pgquant_annualize_simple(f64::INFINITY, 252);
    }

    #[pg_test]
    #[should_panic(expected = "pgquant_annualize_log: Daily return must be finite")]
    fn test_pgquant_annualize_log_infinite_input() {
        pgquant_annualize_log(f64::INFINITY, 252);
    }

    #[test]
    fn test_annualize_negative_trading_days() {
        assert!(compute_annualize_simple(0.001, -1).is_err());
        assert!(compute_annualize_log(0.001, -1).is_err());
    }

    #[pg_test]
    #[should_panic(expected = "pgquant_annualize_simple: Annualized return must be finite")]
    fn test_pgquant_annualize_simple_overflow() {
        pgquant_annualize_simple(1e5, 252);
    }

    #[pg_test]
    #[should_panic(expected = "pgquant_annualize_log: Annualized return must be finite")]
    fn test_pgquant_annualize_log_overflow() {
        pgquant_annualize_log(1e306, 252);
    }

    #[pg_test]
    fn test_cumulative_simple() {
        let returns = vec![0.01, -0.02, 0.03];
        let ret = pgquant_cumulative_simple_return(returns);
        assert!((ret - 0.019494).abs() < 1e-6);
    }

    #[test]
    fn test_cumulative_simple_empty_input() {
        let result = compute_cumulative_simple_return(&vec![]);
        assert_eq!(result.unwrap(), 0.0);
    }

    #[pg_test]
    fn test_cumulative_log() {
        let returns = vec![0.01, -0.02, 0.03];
        let ret = pgquant_cumulative_log_return(returns);
        assert!((ret - 0.02).abs() < 1e-6);
    }

    #[test]
    fn test_cumulative_log_empty_input() {
        let result = compute_cumulative_log_return(&[]);
        assert_eq!(result.unwrap(), 0.0);
    }

    #[pg_test]
    #[should_panic(
        expected = "pgquant_cumulative_simple_return: Simple returns must be at least -1"
    )]
    fn test_pgquant_cumulative_simple_below_minus_one() {
        pgquant_cumulative_simple_return(vec![-1.01]);
    }

    #[pg_test]
    fn test_pgquant_cumulative_simple_total_loss() {
        let result = pgquant_cumulative_simple_return(vec![-1.0, 0.2]);
        assert_eq!(result, -1.0);
    }

    #[pg_test]
    #[should_panic(expected = "pgquant_cumulative_simple_return: Returns must be finite")]
    fn test_pgquant_cumulative_simple_nan_input() {
        pgquant_cumulative_simple_return(vec![0.1, f64::NAN]);
    }

    #[pg_test]
    #[should_panic(expected = "pgquant_cumulative_log_return: Returns must be finite")]
    fn test_pgquant_cumulative_log_nan_input() {
        pgquant_cumulative_log_return(vec![0.1, f64::NAN]);
    }

    #[pg_test]
    #[should_panic(expected = "pgquant_cumulative_simple_return: Returns must be finite")]
    fn test_pgquant_cumulative_simple_positive_infinity() {
        pgquant_cumulative_simple_return(vec![0.1, f64::INFINITY]);
    }

    #[pg_test]
    #[should_panic(expected = "pgquant_cumulative_simple_return: Returns must be finite")]
    fn test_pgquant_cumulative_simple_negative_infinity() {
        pgquant_cumulative_simple_return(vec![0.1, f64::NEG_INFINITY]);
    }

    #[pg_test]
    #[should_panic(expected = "pgquant_cumulative_log_return: Returns must be finite")]
    fn test_pgquant_cumulative_log_positive_infinity() {
        pgquant_cumulative_log_return(vec![0.1, f64::INFINITY]);
    }

    #[pg_test]
    #[should_panic(expected = "pgquant_cumulative_log_return: Returns must be finite")]
    fn test_pgquant_cumulative_log_negative_infinity() {
        pgquant_cumulative_log_return(vec![0.1, f64::NEG_INFINITY]);
    }

    #[pg_test]
    #[should_panic(expected = "pgquant_cumulative_simple_return: Cumulative return must be finite")]
    fn test_pgquant_cumulative_simple_overflow() {
        pgquant_cumulative_simple_return(vec![f64::MAX, f64::MAX]);
    }

    #[pg_test]
    #[should_panic(expected = "pgquant_cumulative_log_return: Cumulative return must be finite")]
    fn test_pgquant_cumulative_log_overflow() {
        pgquant_cumulative_log_return(vec![f64::MAX, f64::MAX]);
    }
}
