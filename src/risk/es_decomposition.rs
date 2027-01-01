//! Euler allocation of historical Expected Shortfall across the assets of a portfolio.

use crate::risk::var_es::compute_es_historical;
use crate::spi_helpers::{fetch_timeseries, validate_unique_symbol_dates};
use pgrx::prelude::*;
use std::collections::{BTreeMap, BTreeSet};

const FUNCTION: &str = "pgquant_es_decomposition";

/// One asset's share of the portfolio ES.
#[derive(Debug, Clone, PartialEq)]
struct Contribution {
    marginal: f64,
    component: f64,
    /// `None` when the portfolio ES is zero.
    share: Option<f64>,
}

/// Splits the historical ES of the portfolio `weights' r_t` across its assets.
///
/// `returns[t][i]` is the return of asset `i` on the `t`-th date, in date order.
/// Returns the portfolio ES and one contribution per asset.
fn compute_es_decomposition(
    returns: &[Vec<f64>],
    weights: &[f64],
    confidence: f64,
) -> Result<(f64, Vec<Contribution>), String> {
    let t = returns.len();
    if t < 2 {
        return Err(format!(
            "Need at least 2 dates shared by all symbols (found {t})"
        ));
    }
    if weights.iter().any(|w| !w.is_finite()) {
        return Err("Weights array cannot contain NaN or infinite values".to_string());
    }
    if returns.iter().any(|row| row.len() != weights.len()) {
        return Err(format!(
            "Weights length ({}) must match the number of symbols ({})",
            weights.len(),
            returns[0].len()
        ));
    }

    let portfolio: Vec<f64> = returns
        .iter()
        .map(|row| row.iter().zip(weights).map(|(r, w)| r * w).sum())
        .collect();

    // The portfolio column uses the same definition of the tail as
    // pgquant_es_historical. This also validates `confidence`.
    let es = compute_es_historical(portfolio.clone(), confidence)?;

    // The k dates with the lowest portfolio return, k = max(1, round((1 - c) T)).
    // The sort is stable, so of two equal returns the earlier date is taken first.
    let k = (((1.0 - confidence) * t as f64).round() as usize).clamp(1, t);
    let mut order: Vec<usize> = (0..t).collect();
    order.sort_by(|&a, &b| portfolio[a].total_cmp(&portfolio[b]));
    let tail = &order[..k];

    let contributions = weights
        .iter()
        .enumerate()
        .map(|(i, &weight)| {
            // Conditional mean of this asset's return on the portfolio's tail dates.
            let marginal = -tail.iter().map(|&day| returns[day][i]).sum::<f64>() / k as f64;
            let component = weight * marginal;
            Contribution {
                marginal,
                component,
                share: (es != 0.0).then(|| component / es),
            }
        })
        .collect();

    Ok((es, contributions))
}

/// Arranges `(symbol, date, return)` rows as one row of returns per date, with
/// symbols in alphabetical order. Dates that any symbol is missing are dropped,
/// as in `pgquant_portfolio_returns`.
fn align_by_date<D: Ord>(rows: Vec<(String, D, f64)>) -> Vec<Vec<f64>> {
    let symbols: BTreeSet<String> = rows.iter().map(|row| row.0.clone()).collect();
    let mut by_date: BTreeMap<D, BTreeMap<String, f64>> = BTreeMap::new();
    for (symbol, date, value) in rows {
        by_date.entry(date).or_default().insert(symbol, value);
    }
    by_date
        .into_values()
        .filter(|assets| assets.len() == symbols.len())
        .map(|assets| assets.into_values().collect())
        .collect()
}

/// Decomposes the historical Expected Shortfall of a portfolio into per-asset contributions.
///
/// `query` returns `(symbol, date, simple_return)`. `weights` follow the symbols in
/// alphabetical order and need not sum to 1.
///
/// With `S` the `k = max(1, round((1 - confidence) * T))` dates on which the portfolio
/// return `w' r_t` is lowest:
///
/// - `portfolio_es` = minus the mean portfolio return over `S`
/// - `marginal_es` = minus the mean return of the asset over `S`
/// - `component_es` = `weight * marginal_es`
/// - `pct_es` = `component_es / portfolio_es`, NULL when `portfolio_es` is zero
///
/// The component values sum to `portfolio_es` (Euler). `marginal_es` is the mean
/// conditional on the portfolio's tail; it equals the Gaussian derivative of ES with
/// respect to the weight only when returns are elliptically distributed.
#[pg_extern]
#[allow(clippy::type_complexity)]
pub fn pgquant_es_decomposition(
    query: &str,
    weights: Vec<f64>,
    confidence: default!(f64, 0.975),
) -> Result<
    TableIterator<
        'static,
        (
            name!(asset_index, i32),
            name!(weight, f64),
            name!(marginal_es, f64),
            name!(component_es, f64),
            name!(pct_es, Option<f64>),
            name!(portfolio_es, f64),
        ),
    >,
    pgrx::spi::Error,
> {
    let data = fetch_timeseries(query)?;
    validate_unique_symbol_dates(data.iter().map(|row| (row.0.as_str(), &row.1)), FUNCTION);
    if data.iter().any(|row| !row.2.is_finite()) {
        pgrx::error!("{}: Returns must contain only finite values", FUNCTION);
    }

    let returns = align_by_date(data);
    let (es, contributions) = compute_es_decomposition(&returns, &weights, confidence)
        .unwrap_or_else(|e| pgrx::error!("{}", e));

    let rows: Vec<_> = contributions
        .into_iter()
        .zip(weights)
        .enumerate()
        .map(|(i, (c, weight))| ((i + 1) as i32, weight, c.marginal, c.component, c.share, es))
        .collect();

    Ok(TableIterator::new(rows))
}

#[cfg(test)]
mod unit_tests {
    use super::*;

    /// Portfolio returns at weights (0.6, 0.4): 0.014, -0.028, 0.000, -0.026, 0.022.
    fn five_days() -> Vec<Vec<f64>> {
        vec![
            vec![0.01, 0.02],
            vec![-0.04, -0.01],
            vec![0.02, -0.03],
            vec![-0.01, -0.05],
            vec![0.03, 0.01],
        ]
    }

    fn close(a: f64, b: f64) -> bool {
        (a - b).abs() < 1e-12
    }

    #[test]
    fn two_assets_by_hand() {
        // confidence 0.6 gives k = 2: the second and fourth days.
        let (es, parts) = compute_es_decomposition(&five_days(), &[0.6, 0.4], 0.6).unwrap();
        assert!(close(es, 0.027));
        assert!(close(parts[0].marginal, 0.025) && close(parts[1].marginal, 0.03));
        assert!(close(parts[0].component, 0.015) && close(parts[1].component, 0.012));
        assert!(close(parts[0].share.unwrap(), 5.0 / 9.0));
    }

    #[test]
    fn components_sum_to_the_portfolio_es() {
        let returns: Vec<Vec<f64>> = (0..250)
            .map(|t| {
                let x = t as f64;
                vec![
                    (x * 0.37).sin() / 50.0,
                    (x * 0.91).cos() / 30.0,
                    (x * 1.7).sin() / 80.0,
                ]
            })
            .collect();
        let weights = [0.5, 0.3, 0.2];
        for confidence in [0.5, 0.9, 0.975, 0.999] {
            let (es, parts) = compute_es_decomposition(&returns, &weights, confidence).unwrap();
            let sum: f64 = parts.iter().map(|p| p.component).sum();
            assert!(close(sum, es), "{confidence}: {sum} != {es}");
        }
    }

    #[test]
    fn single_asset_takes_all_of_it() {
        let returns = vec![vec![0.02], vec![-0.05], vec![0.01]];
        let (es, parts) = compute_es_decomposition(&returns, &[1.0], 0.975).unwrap();
        assert!(close(es, 0.05) && close(parts[0].component, es));
        assert!(close(parts[0].share.unwrap(), 1.0));
    }

    #[test]
    fn identical_assets_split_evenly() {
        let returns = vec![vec![0.02, 0.02], vec![-0.05, -0.05], vec![0.01, 0.01]];
        let (es, parts) = compute_es_decomposition(&returns, &[0.5, 0.5], 0.9).unwrap();
        assert!(close(parts[0].component, es / 2.0) && close(parts[1].component, es / 2.0));
    }

    #[test]
    fn hedge_has_a_negative_component() {
        // Long A, short B: on the worst day B falls too, which the short gains from.
        let returns = vec![vec![0.01, 0.00], vec![-0.06, -0.02], vec![0.02, 0.01]];
        let (es, parts) = compute_es_decomposition(&returns, &[1.0, -1.0], 0.9).unwrap();
        assert!(close(es, 0.04));
        assert!(close(parts[0].component, 0.06) && close(parts[1].component, -0.02));
    }

    #[test]
    fn zero_es_has_no_shares() {
        let returns = vec![vec![0.01, 0.01], vec![0.02, 0.02]];
        let (es, parts) = compute_es_decomposition(&returns, &[1.0, -1.0], 0.9).unwrap();
        assert_eq!(es, 0.0);
        assert!(parts.iter().all(|p| p.share.is_none()));
    }

    #[test]
    fn invalid_inputs() {
        let err = |returns: &[Vec<f64>], weights: &[f64], confidence: f64| {
            compute_es_decomposition(returns, weights, confidence).unwrap_err()
        };
        let days = five_days();
        for confidence in [0.0, 1.0, -0.1, f64::NAN] {
            assert!(err(&days, &[0.6, 0.4], confidence).contains("Confidence"));
        }
        assert!(err(&days[..1], &[0.6, 0.4], 0.9).contains("at least 2 dates"));
        assert!(err(&days, &[1.0], 0.9).contains("must match the number of symbols (2)"));
        assert!(err(&days, &[f64::NAN, 1.0], 0.9).contains("Weights"));
    }

    #[test]
    fn alignment_keeps_shared_dates_in_order() {
        let row = |s: &str, d: u8, v: f64| (s.to_string(), d, v);
        let aligned = align_by_date(vec![
            row("B", 2, 4.0),
            row("A", 2, 3.0),
            row("A", 1, 1.0),
            row("B", 1, 2.0),
            row("A", 3, 5.0),
        ]);
        assert_eq!(aligned, vec![vec![1.0, 2.0], vec![3.0, 4.0]]);
    }
}

#[cfg(feature = "pg_test")]
#[pg_schema]
mod tests {
    use super::*;

    fn setup() {
        Spi::run("CREATE TEMP TABLE rets (symbol text, date date, simple_return float8);").unwrap();
        // Inserted out of order. 'B' has one date that 'A' lacks.
        Spi::run(
            "INSERT INTO rets VALUES
                ('B', '2026-01-05', 0.01), ('A', '2026-01-05', 0.03),
                ('A', '2026-01-01', 0.01), ('B', '2026-01-01', 0.02),
                ('A', '2026-01-02', -0.04), ('B', '2026-01-02', -0.01),
                ('A', '2026-01-03', 0.02), ('B', '2026-01-03', -0.03),
                ('A', '2026-01-04', -0.01), ('B', '2026-01-04', -0.05),
                ('B', '2026-01-06', -0.90);",
        )
        .unwrap();
    }

    #[pg_test]
    fn test_es_decomposition_sql() {
        setup();
        let checked = Spi::get_one::<bool>(
            "SELECT count(*) = 2
                    AND min(asset_index) = 1
                    AND max(asset_index) = 2
                    AND bool_and(abs(portfolio_es - 0.027) < 1e-12)
                    AND abs(sum(component_es) - 0.027) < 1e-12
                    AND abs(sum(pct_es) - 1.0) < 1e-12
             FROM pgquant_es_decomposition(
                 'SELECT symbol, date, simple_return FROM rets', ARRAY[0.6, 0.4], 0.6)",
        )
        .unwrap();
        assert_eq!(checked, Some(true));
    }

    #[pg_test]
    fn test_es_decomposition_alias_and_default_confidence() {
        setup();
        // 0.975 of five dates is a tail of one: the worst day, -0.028.
        let es = Spi::get_one::<f64>(
            "SELECT portfolio_es FROM pgq_es_decomposition(
                 'SELECT symbol, date, simple_return FROM rets', ARRAY[0.6, 0.4])
             LIMIT 1",
        )
        .unwrap()
        .unwrap();
        assert!((es - 0.028).abs() < 1e-12);
    }

    #[pg_test(error = "Weights length (1) must match the number of symbols (2)")]
    fn test_es_decomposition_wrong_weight_count() {
        setup();
        Spi::run(
            "SELECT * FROM pgquant_es_decomposition(
                 'SELECT symbol, date, simple_return FROM rets', ARRAY[1.0]::float8[])",
        )
        .unwrap();
    }

    #[pg_test(error = "pgquant_es_decomposition: duplicate symbol/date pair for A on 2026-01-01")]
    fn test_es_decomposition_duplicate_date() {
        setup();
        Spi::run("INSERT INTO rets VALUES ('A', '2026-01-01', 0.5);").unwrap();
        Spi::run(
            "SELECT * FROM pgquant_es_decomposition(
                 'SELECT symbol, date, simple_return FROM rets', ARRAY[0.6, 0.4])",
        )
        .unwrap();
    }

    #[pg_test(error = "pgquant_es_decomposition: Returns must contain only finite values")]
    fn test_es_decomposition_non_finite_return() {
        setup();
        Spi::run("INSERT INTO rets VALUES ('A', '2026-01-07', 'NaN');").unwrap();
        Spi::run(
            "SELECT * FROM pgquant_es_decomposition(
                 'SELECT symbol, date, simple_return FROM rets', ARRAY[0.6, 0.4])",
        )
        .unwrap();
    }
}
