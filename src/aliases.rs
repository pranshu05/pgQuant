//! `pgq_` aliases for every public SQL function.
//!
//! Each wrapper delegates to the canonical `pgquant_*` function with an
//! identical signature (including argument names and defaults), so existing
//! queries keep working and new queries can use the shorter prefix. No
//! validation or math lives here; behaviour is exactly the canonical one.

use pgrx::prelude::*;

/// `pgq_` alias for [`crate::pgquant_version`].
#[pg_extern]
pub fn pgq_version() -> &'static str {
    crate::pgquant_version()
}

// ---------------------------------------------------------------------------
// Returns
// ---------------------------------------------------------------------------

/// `pgq_` alias for [`crate::returns::core::pgquant_log_return`].
#[pg_extern]
pub fn pgq_log_return(p_t: f64, p_t_minus_1: f64) -> f64 {
    crate::returns::core::pgquant_log_return(p_t, p_t_minus_1)
}

/// `pgq_` alias for [`crate::returns::core::pgquant_log_returns`].
#[pg_extern]
pub fn pgq_log_returns(
    query: &str,
) -> TableIterator<
    'static,
    (
        name!(symbol, String),
        name!(date, pgrx::datum::Date),
        name!(log_return, f64),
    ),
> {
    crate::returns::core::pgquant_log_returns(query)
}

/// `pgq_` alias for [`crate::returns::core::pgquant_simple_return`].
#[pg_extern]
pub fn pgq_simple_return(p_t: f64, p_t_minus_1: f64) -> f64 {
    crate::returns::core::pgquant_simple_return(p_t, p_t_minus_1)
}

/// `pgq_` alias for [`crate::returns::core::pgquant_simple_returns`].
#[pg_extern]
pub fn pgq_simple_returns(
    query: &str,
) -> TableIterator<
    'static,
    (
        name!(symbol, String),
        name!(date, pgrx::datum::Date),
        name!(simple_return, f64),
    ),
> {
    crate::returns::core::pgquant_simple_returns(query)
}

/// `pgq_` alias for [`crate::returns::core::pgquant_portfolio_returns`].
#[pg_extern]
pub fn pgq_portfolio_returns(
    query: &str,
    weights: Vec<f64>,
) -> Result<
    TableIterator<
        'static,
        (
            name!(date, pgrx::datum::Date),
            name!(portfolio_return, f64),
            name!(growth_of_one, f64),
        ),
    >,
    pgrx::spi::Error,
> {
    crate::returns::core::pgquant_portfolio_returns(query, weights)
}

/// `pgq_` alias for [`crate::returns::core::pgquant_annualize_simple`].
#[pg_extern]
pub fn pgq_annualize_simple(daily_return: f64, trading_days: i32) -> f64 {
    crate::returns::core::pgquant_annualize_simple(daily_return, trading_days)
}

/// `pgq_` alias for [`crate::returns::core::pgquant_annualize_log`].
#[pg_extern]
pub fn pgq_annualize_log(daily_return: f64, trading_days: i32) -> f64 {
    crate::returns::core::pgquant_annualize_log(daily_return, trading_days)
}

/// `pgq_` alias for [`crate::returns::core::pgquant_cumulative_simple_return`].
#[pg_extern]
pub fn pgq_cumulative_simple_return(returns: Vec<f64>) -> f64 {
    crate::returns::core::pgquant_cumulative_simple_return(returns)
}

/// `pgq_` alias for [`crate::returns::core::pgquant_cumulative_log_return`].
#[pg_extern]
pub fn pgq_cumulative_log_return(returns: Vec<f64>) -> f64 {
    crate::returns::core::pgquant_cumulative_log_return(returns)
}

// ---------------------------------------------------------------------------
// Risk
// ---------------------------------------------------------------------------

/// `pgq_` alias for [`crate::risk::beta_alpha::pgquant_beta`].
#[pg_extern]
pub fn pgq_beta(asset_returns: Vec<f64>, benchmark_returns: Vec<f64>) -> f64 {
    crate::risk::beta_alpha::pgquant_beta(asset_returns, benchmark_returns)
}

/// `pgq_` alias for [`crate::risk::beta_alpha::pgquant_alpha`].
#[pg_extern]
pub fn pgq_alpha(asset_returns: Vec<f64>, benchmark_returns: Vec<f64>) -> f64 {
    crate::risk::beta_alpha::pgquant_alpha(asset_returns, benchmark_returns)
}

/// `pgq_` alias for [`crate::risk::drawdown::pgquant_max_drawdown`].
#[pg_extern]
pub fn pgq_max_drawdown(returns: Vec<f64>) -> f64 {
    crate::risk::drawdown::pgquant_max_drawdown(returns)
}

/// `pgq_` alias for [`crate::risk::drawdown::pgquant_drawdown_stats`].
#[pg_extern]
#[allow(clippy::type_complexity)]
pub fn pgq_drawdown_stats(
    returns: Vec<f64>,
) -> TableIterator<
    'static,
    (
        name!(max_drawdown, f64),
        name!(peak_index, Option<i32>),
        name!(trough_index, Option<i32>),
        name!(recovery_index, Option<i32>),
        name!(max_drawdown_duration, i32),
        name!(time_underwater, f64),
    ),
> {
    crate::risk::drawdown::pgquant_drawdown_stats(returns)
}

#[pg_extern]
pub fn pgq_mc_portfolio_var_es(
    weights: Vec<f64>,
    cov_matrix: Vec<f64>,
    confidence: default!(f64, 0.95),
    dof: default!(f64, 5.0),
    paths: default!(i32, 10000),
    seed: default!(i64, 42),
) -> TableIterator<'static, (name!(var, f64), name!(es, f64), name!(paths_used, i32))> {
    crate::risk::portfolio::pgquant_mc_portfolio_var_es(
        weights, cov_matrix, confidence, dof, paths, seed,
    )
}

/// `pgq_` alias for [`crate::risk::portfolio::pgquant_portfolio_var_es`].
#[pg_extern]
#[allow(clippy::type_complexity)]
pub fn pgq_portfolio_var_es(
    weights: Option<Vec<f64>>,
    cov_matrix: Option<Vec<f64>>,
    confidence: default!(f64, 0.95),
    mean_returns: default!(Option<Vec<f64>>, "NULL"),
) -> TableIterator<
    'static,
    (
        name!(portfolio_mean, f64),
        name!(portfolio_volatility, f64),
        name!(var, f64),
        name!(es, f64),
    ),
> {
    crate::risk::portfolio::pgquant_portfolio_var_es(weights, cov_matrix, confidence, mean_returns)
}

/// `pgq_` alias for [`crate::risk::es_decomposition::pgquant_es_decomposition`].
#[pg_extern]
#[allow(clippy::type_complexity)]
pub fn pgq_es_decomposition(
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
    crate::risk::es_decomposition::pgquant_es_decomposition(query, weights, confidence)
}

/// `pgq_` alias for [`crate::risk::ratios::pgquant_sharpe`].
#[pg_extern]
pub fn pgq_sharpe(returns: Vec<f64>, risk_free: f64, periods_per_year: i32) -> f64 {
    crate::risk::ratios::pgquant_sharpe(returns, risk_free, periods_per_year)
}

/// `pgq_` alias for [`crate::risk::ratios::pgquant_probabilistic_sharpe`].
#[pg_extern]
pub fn pgq_probabilistic_sharpe(returns: Vec<f64>, benchmark_sharpe: default!(f64, 0.0)) -> f64 {
    crate::risk::ratios::pgquant_probabilistic_sharpe(returns, benchmark_sharpe)
}

/// `pgq_` alias for [`crate::risk::sizing::pgquant_kelly_fraction`].
#[pg_extern]
pub fn pgq_kelly_fraction(
    returns: Vec<f64>,
    risk_free: default!(f64, 0.0),
) -> TableIterator<'static, (name!(full_kelly, f64), name!(half_kelly, f64))> {
    crate::risk::sizing::pgquant_kelly_fraction(returns, risk_free)
}

/// `pgq_` alias for [`crate::risk::ratios::pgquant_sortino`].
#[pg_extern]
pub fn pgq_sortino(returns: Vec<f64>, risk_free: f64, periods_per_year: i32) -> f64 {
    crate::risk::ratios::pgquant_sortino(returns, risk_free, periods_per_year)
}

/// `pgq_` alias for [`crate::risk::ratios::pgquant_calmar`].
#[pg_extern]
pub fn pgq_calmar(returns: Vec<f64>, periods_per_year: i32) -> f64 {
    crate::risk::ratios::pgquant_calmar(returns, periods_per_year)
}

/// `pgq_` alias for [`crate::risk::ratios::pgquant_tracking_error`].
#[pg_extern]
pub fn pgq_tracking_error(
    asset_returns: Vec<f64>,
    benchmark_returns: Vec<f64>,
    periods_per_year: default!(i32, 252),
) -> f64 {
    crate::risk::ratios::pgquant_tracking_error(asset_returns, benchmark_returns, periods_per_year)
}

/// `pgq_` alias for [`crate::risk::ratios::pgquant_information_ratio`].
#[pg_extern]
pub fn pgq_information_ratio(
    asset_returns: Vec<f64>,
    benchmark_returns: Vec<f64>,
    periods_per_year: default!(i32, 252),
) -> f64 {
    crate::risk::ratios::pgquant_information_ratio(
        asset_returns,
        benchmark_returns,
        periods_per_year,
    )
}

/// `pgq_` alias for [`crate::risk::statistics::pgquant_jarque_bera`].
#[pg_extern]
pub fn pgq_jarque_bera(
    returns: Vec<f64>,
) -> TableIterator<
    'static,
    (
        name!(statistic, f64),
        name!(p_value, f64),
        name!(skewness, f64),
        name!(excess_kurtosis, f64),
    ),
> {
    crate::risk::statistics::pgquant_jarque_bera(returns)
}

/// `pgq_` alias for [`crate::risk::stationarity::pgquant_adf_test`].
#[allow(clippy::type_complexity)]
#[pg_extern]
pub fn pgq_adf_test(
    series: Vec<f64>,
    lags: default!(i32, 0),
) -> Result<
    TableIterator<
        'static,
        (
            name!(statistic, f64),
            name!(lags, i32),
            name!(n_obs, i32),
            name!(critical_1pct, f64),
            name!(critical_5pct, f64),
            name!(critical_10pct, f64),
            name!(stationary_5pct, bool),
        ),
    >,
    pgrx::spi::Error,
> {
    crate::risk::stationarity::pgquant_adf_test(series, lags)
}

/// `pgq_` alias for [`crate::risk::evt::pgquant_evt_tail`].
#[allow(clippy::type_complexity)]
#[pg_extern]
pub fn pgq_evt_tail(
    returns: Vec<f64>,
    threshold: f64,
    confidence: default!(f64, 0.99),
) -> TableIterator<
    'static,
    (
        name!(threshold, f64),
        name!(n_exceedances, i32),
        name!(sigma, f64),
        name!(xi, f64),
        name!(var, f64),
        name!(es, Option<f64>),
    ),
> {
    crate::risk::evt::pgquant_evt_tail(returns, threshold, confidence)
}

/// `pgq_` alias for [`crate::risk::var_es::pgquant_var_historical`].
#[pg_extern]
pub fn pgq_var_historical(returns: Vec<f64>, confidence: f64) -> f64 {
    crate::risk::var_es::pgquant_var_historical(returns, confidence)
}

/// `pgq_` alias for [`crate::risk::var_es::pgquant_es_historical`].
#[pg_extern]
pub fn pgq_es_historical(returns: Vec<f64>, confidence: f64) -> f64 {
    crate::risk::var_es::pgquant_es_historical(returns, confidence)
}

/// `pgq_` alias for [`crate::risk::var_es::pgquant_var_es_age_weighted`].
#[pg_extern]
pub fn pgq_var_es_age_weighted(
    returns: Vec<f64>,
    confidence: f64,
    decay: default!(f64, 0.99),
) -> TableIterator<'static, (name!(var, f64), name!(es, f64))> {
    crate::risk::var_es::pgquant_var_es_age_weighted(returns, confidence, decay)
}

/// `pgq_` alias for [`crate::risk::var_es::pgquant_var_fhs`].
#[pg_extern]
pub fn pgq_var_fhs(
    returns: Vec<f64>,
    confidence: default!(f64, 0.95),
    lambda: default!(f64, 0.94),
) -> f64 {
    crate::risk::var_es::pgquant_var_fhs(returns, confidence, lambda)
}

/// `pgq_` alias for [`crate::risk::var_es::pgquant_es_fhs`].
#[pg_extern]
pub fn pgq_es_fhs(
    returns: Vec<f64>,
    confidence: default!(f64, 0.95),
    lambda: default!(f64, 0.94),
) -> f64 {
    crate::risk::var_es::pgquant_es_fhs(returns, confidence, lambda)
}

/// `pgq_` alias for [`crate::risk::var_es::pgquant_var_cf`].
#[pg_extern]
pub fn pgq_var_cf(returns: Vec<f64>, confidence: f64) -> f64 {
    crate::risk::var_es::pgquant_var_cf(returns, confidence)
}

/// `pgq_` alias for [`crate::risk::var_es::pgquant_es_cf`].
#[pg_extern]
pub fn pgq_es_cf(returns: Vec<f64>, confidence: f64) -> f64 {
    crate::risk::var_es::pgquant_es_cf(returns, confidence)
}

/// `pgq_` alias for [`crate::risk::var_es::pgquant_var_gaussian`].
#[pg_extern]
pub fn pgq_var_gaussian(mean: f64, stddev: f64, confidence: f64) -> f64 {
    crate::risk::var_es::pgquant_var_gaussian(mean, stddev, confidence)
}

/// `pgq_` alias for [`crate::risk::var_es::pgquant_es_gaussian`].
#[pg_extern]
pub fn pgq_es_gaussian(mean: f64, stddev: f64, confidence: f64) -> f64 {
    crate::risk::var_es::pgquant_es_gaussian(mean, stddev, confidence)
}

/// `pgq_` alias for [`crate::risk::var_es::pgquant_var_t`].
#[pg_extern]
pub fn pgq_var_t(mean: f64, stddev: f64, dof: f64, confidence: f64) -> f64 {
    crate::risk::var_es::pgquant_var_t(mean, stddev, dof, confidence)
}

/// `pgq_` alias for [`crate::risk::var_es::pgquant_es_t`].
#[pg_extern]
pub fn pgq_es_t(mean: f64, stddev: f64, dof: f64, confidence: f64) -> f64 {
    crate::risk::var_es::pgquant_es_t(mean, stddev, dof, confidence)
}

/// `pgq_` alias for [`crate::risk::rolling_corr::pgquant_rolling_corr`].
#[pg_extern]
pub fn pgq_rolling_corr(
    query: &str,
    benchmark: &str,
    window: default!(i32, 250),
) -> Result<
    pgrx::iter::TableIterator<
        'static,
        (
            name!(symbol, String),
            name!(date, pgrx::datum::Date),
            name!(corr, Option<f64>),
        ),
    >,
    pgrx::spi::Error,
> {
    crate::risk::rolling_corr::pgquant_rolling_corr(query, benchmark, window)
}

/// `pgq_` alias for [`crate::risk::rolling_ratios::pgquant_rolling_sharpe`].
#[pg_extern]
pub fn pgq_rolling_sharpe(
    query: &str,
    window: default!(i32, 250),
    risk_free: default!(f64, 0.0),
    periods_per_year: default!(i32, 252),
) -> Result<
    pgrx::iter::TableIterator<
        'static,
        (
            name!(symbol, String),
            name!(date, pgrx::datum::Date),
            name!(sharpe, f64),
        ),
    >,
    pgrx::spi::Error,
> {
    crate::risk::rolling_ratios::pgquant_rolling_sharpe(query, window, risk_free, periods_per_year)
}

/// `pgq_` alias for [`crate::risk::rolling_ratios::pgquant_rolling_moments`].
#[allow(clippy::type_complexity)]
#[pg_extern]
pub fn pgq_rolling_moments(
    query: &str,
    window: default!(i32, 250),
) -> Result<
    pgrx::iter::TableIterator<
        'static,
        (
            name!(symbol, String),
            name!(date, pgrx::datum::Date),
            name!(skew, Option<f64>),
            name!(excess_kurtosis, Option<f64>),
        ),
    >,
    pgrx::spi::Error,
> {
    crate::risk::rolling_ratios::pgquant_rolling_moments(query, window)
}

/// `pgq_` alias for [`crate::risk::rolling_var_es::pgquant_rolling_var_es`].
#[pg_extern]
pub fn pgq_rolling_var_es(
    query: &str,
    window: default!(i32, 250),
    confidence: default!(f64, 0.95),
) -> Result<
    TableIterator<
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
    crate::risk::rolling_var_es::pgquant_rolling_var_es(query, window, confidence)
}
/// `pgq_` alias for [`crate::risk::es_backtest::pgquant_es_backtest`].
#[allow(clippy::type_complexity)]
#[pg_extern]
pub fn pgq_es_backtest(
    returns: Vec<f64>,
    var_forecast: Vec<f64>,
    es_forecast: Vec<f64>,
    confidence: f64,
) -> Result<
    TableIterator<
        'static,
        (
            name!(z1, Option<f64>),
            name!(z2, f64),
            name!(p_value_z2, Option<f64>),
            name!(n_exceptions, i32),
        ),
    >,
    pgrx::spi::Error,
> {
    crate::risk::es_backtest::pgquant_es_backtest(returns, var_forecast, es_forecast, confidence)
}

/// `pgq_` alias for [`crate::risk::statistics::pgquant_ljung_box`].
#[pg_extern]
pub fn pgq_ljung_box(
    returns: Vec<f64>,
    lags: default!(i32, 10),
    squared: default!(bool, false),
) -> TableIterator<
    'static,
    (
        name!(statistic, f64),
        name!(p_value, f64),
        name!(lags, i32),
        name!(n, i32),
    ),
> {
    crate::risk::statistics::pgquant_ljung_box(returns, lags, squared)
}

/// `pgq_` alias for [`crate::risk::statistics::pgquant_autocorr`].
#[pg_extern]
pub fn pgq_autocorr(
    returns: Vec<f64>,
    max_lag: default!(i32, 10),
) -> TableIterator<'static, (name!(lag, i32), name!(acf, f64), name!(band, f64))> {
    crate::risk::statistics::pgquant_autocorr(returns, max_lag)
}

/// `pgq_` alias for [`crate::risk::beta_alpha::pgquant_rolling_beta`].
#[pg_extern]
pub fn pgq_rolling_beta(
    query: &str,
    benchmark: &str,
    window: i32,
) -> Result<
    TableIterator<
        'static,
        (
            name!(symbol, String),
            name!(date, pgrx::datum::Date),
            name!(beta, f64),
        ),
    >,
    pgrx::spi::Error,
> {
    crate::risk::beta_alpha::pgquant_rolling_beta(query, benchmark, window)
} 

/// `pgq_` alias for [`crate::risk::var_backtest::pgquant_var_backtest`].
#[allow(clippy::type_complexity)]
#[pg_extern]
pub fn pgq_var_backtest(
    returns: Vec<f64>,
    var_forecast: Vec<f64>,
    confidence: f64,
) -> Result<
    TableIterator<
        'static,
        (
            name!(n_obs, i32),
            name!(n_exceptions, i32),
            name!(exception_rate, f64),
            name!(expected_rate, f64),
            name!(lr_uc, Option<f64>),
            name!(p_uc, Option<f64>),
            name!(lr_ind, Option<f64>),
            name!(p_ind, Option<f64>),
            name!(lr_cc, Option<f64>),
            name!(p_cc, Option<f64>),
        ),
    >,
    pgrx::spi::Error,
> {
    crate::risk::var_backtest::pgquant_var_backtest(returns, var_forecast, confidence)
}

// ---------------------------------------------------------------------------
// Covariance
// ---------------------------------------------------------------------------

/// `pgq_` alias for [`crate::covariance::core::pgquant_sample_cov`].
#[pg_extern]
pub fn pgq_sample_cov(
    query: &str,
) -> Result<
    TableIterator<
        'static,
        (
            name!(symbol1, String),
            name!(symbol2, String),
            name!(covariance, f64),
        ),
    >,
    pgrx::spi::Error,
> {
    crate::covariance::core::pgquant_sample_cov(query)
}

/// `pgq_` alias for [`crate::covariance::core::pgquant_sample_cov_matrix`].
#[allow(clippy::type_complexity)]
#[pg_extern]
pub fn pgq_sample_cov_matrix(
    query: &str,
) -> Result<
    TableIterator<'static, (name!(symbols, Vec<String>), name!(cov_matrix, Vec<f64>))>,
    pgrx::spi::Error,
> {
    crate::covariance::core::pgquant_sample_cov_matrix(query)
}

/// `pgq_` alias for [`crate::covariance::rolling::pgquant_rolling_cov_matrix`].
#[allow(clippy::type_complexity)]
#[pg_extern]
pub fn pgq_rolling_cov_matrix(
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
    crate::covariance::rolling::pgquant_rolling_cov_matrix(query, window)
}

/// `pgq_` alias for [`crate::covariance::core::pgquant_shrinkage_cov_lw`].
#[pg_extern]
pub fn pgq_shrinkage_cov_lw(
    query: &str,
) -> Result<
    TableIterator<
        'static,
        (
            name!(symbol1, String),
            name!(symbol2, String),
            name!(covariance, f64),
        ),
    >,
    pgrx::spi::Error,
> {
    crate::covariance::core::pgquant_shrinkage_cov_lw(query)
}

/// `pgq_` alias for [`crate::covariance::constant_correlation::pgquant_shrinkage_cov_cc`].
#[pg_extern]
pub fn pgq_shrinkage_cov_cc(
    query: &str,
) -> Result<
    TableIterator<
        'static,
        (
            name!(symbol1, String),
            name!(symbol2, String),
            name!(covariance, f64),
        ),
    >,
    pgrx::spi::Error,
> {
    crate::covariance::constant_correlation::pgquant_shrinkage_cov_cc(query)
}

/// `pgq_` alias for [`crate::covariance::core::pgquant_shrinkage_cov_lw_matrix`].
#[allow(clippy::type_complexity)]
#[pg_extern]
pub fn pgq_shrinkage_cov_lw_matrix(
    query: &str,
) -> Result<
    TableIterator<'static, (name!(symbols, Vec<String>), name!(cov_matrix, Vec<f64>))>,
    pgrx::spi::Error,
> {
    crate::covariance::core::pgquant_shrinkage_cov_lw_matrix(query)
}

/// `pgq_` alias for [`crate::covariance::diagnostics_sql::pgquant_covariance_diagnostics`].
#[pg_extern(strict)]
#[allow(clippy::type_complexity)]
pub fn pgq_covariance_diagnostics(
    cov_matrix: pgrx::Array<'_, f64>,
) -> TableIterator<
    'static,
    (
        name!(dimension, i32),
        name!(status, String),
        name!(is_psd, bool),
        name!(numerical_rank, i32),
        name!(min_eigenvalue, f64),
        name!(max_eigenvalue, f64),
        name!(condition_number, Option<f64>),
        name!(relative_tolerance, f64),
    ),
> {
    crate::covariance::diagnostics_sql::pgquant_covariance_diagnostics(cov_matrix)
}

/// `pgq_` alias for [`crate::covariance::nearest_correlation_sql::pgquant_nearest_correlation`].
#[pg_extern(strict)]
pub fn pgq_nearest_correlation(
    input_matrix: pgrx::Array<'_, f64>,
    tolerance: default!(f64, 0.000000000001),
    max_iterations: default!(i32, 4000),
) -> TableIterator<
    'static,
    (
        name!(corr_matrix, Vec<f64>),
        name!(iterations, i32),
        name!(frobenius_distance, f64),
    ),
> {
    crate::covariance::nearest_correlation_sql::pgquant_nearest_correlation(
        input_matrix,
        tolerance,
        max_iterations,
    )
}

/// `pgq_` alias for [`crate::covariance::oas::pgquant_shrinkage_cov_oas`].
#[pg_extern]
pub fn pgq_shrinkage_cov_oas(
    query: &str,
) -> Result<
    TableIterator<
        'static,
        (
            name!(symbol1, String),
            name!(symbol2, String),
            name!(covariance, f64),
        ),
    >,
    pgrx::spi::Error,
> {
    crate::covariance::oas::pgquant_shrinkage_cov_oas(query)
}

/// `pgq_` alias for [`crate::covariance::oas::pgquant_shrinkage_cov_oas_matrix`].
#[allow(clippy::type_complexity)]
#[pg_extern]
pub fn pgq_shrinkage_cov_oas_matrix(
    query: &str,
) -> Result<
    TableIterator<'static, (name!(symbols, Vec<String>), name!(cov_matrix, Vec<f64>))>,
    pgrx::spi::Error,
> {
    crate::covariance::oas::pgquant_shrinkage_cov_oas_matrix(query)
}

/// `pgq_` alias for [`crate::covariance::ewma::pgquant_ewma_cov`].
#[pg_extern]
pub fn pgq_ewma_cov(
    query: &str,
    lambda: default!(f64, 0.94),
) -> Result<
    TableIterator<
        'static,
        (
            name!(symbol1, String),
            name!(symbol2, String),
            name!(covariance, f64),
        ),
    >,
    pgrx::spi::Error,
> {
    crate::covariance::ewma::pgquant_ewma_cov(query, lambda)
}

/// `pgq_` alias for [`crate::covariance::ewma::pgquant_ewma_cov_matrix`].
#[allow(clippy::type_complexity)]
#[pg_extern]
pub fn pgq_ewma_cov_matrix(
    query: &str,
    lambda: default!(f64, 0.94),
) -> Result<
    TableIterator<'static, (name!(symbols, Vec<String>), name!(cov_matrix, Vec<f64>))>,
    pgrx::spi::Error,
> {
    crate::covariance::ewma::pgquant_ewma_cov_matrix(query, lambda)
}

// ---------------------------------------------------------------------------
// Factors
// ---------------------------------------------------------------------------

/// `pgq_` alias for [`crate::factors::sort::pgquant_portfolio_sort`].
#[pg_extern]
pub fn pgq_portfolio_sort(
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
    crate::factors::sort::pgquant_portfolio_sort(query, num_buckets)
}

/// `pgq_` alias for [`crate::factors::fama_french::pgquant_construct_smb`].
#[pg_extern]
pub fn pgq_construct_smb(
    query: &str,
) -> Result<
    TableIterator<'static, (name!(date, pgrx::datum::Date), name!(smb_return, f64))>,
    pgrx::spi::Error,
> {
    crate::factors::fama_french::pgquant_construct_smb(query)
}

/// `pgq_` alias for [`crate::factors::fama_french::pgquant_construct_hml`].
#[pg_extern]
pub fn pgq_construct_hml(
    query: &str,
) -> Result<
    TableIterator<'static, (name!(date, pgrx::datum::Date), name!(hml_return, f64))>,
    pgrx::spi::Error,
> {
    crate::factors::fama_french::pgquant_construct_hml(query)
}

/// `pgq_` alias for [`crate::factors::fama_french::pgquant_construct_ff_factors`].
#[pg_extern]
#[allow(clippy::type_complexity)]
pub fn pgq_construct_ff_factors(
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
    crate::factors::fama_french::pgquant_construct_ff_factors(query)
}

/// `pgq_` alias for [`crate::factors::fama_french::pgquant_construct_wml`].
#[pg_extern]
pub fn pgq_construct_wml(
    query: &str,
) -> Result<
    TableIterator<'static, (name!(date, pgrx::datum::Date), name!(wml_return, f64))>,
    pgrx::spi::Error,
> {
    crate::factors::fama_french::pgquant_construct_wml(query)
}

/// `pgq_` alias for [`crate::factors::regression::pgquant_factor_regression`].
#[allow(clippy::type_complexity)]
#[pg_extern]
pub fn pgq_factor_regression(
    asset_returns: Vec<f64>,
    factor_returns: Vec<f64>,
    n_factors: i32,
) -> Result<
    TableIterator<
        'static,
        (
            name!(term, String),
            name!(estimate, f64),
            name!(std_error, f64),
            name!(t_stat, f64),
            name!(p_value, f64),
        ),
    >,
    pgrx::spi::Error,
> {
    crate::factors::regression::pgquant_factor_regression(asset_returns, factor_returns, n_factors)
}

/// Short alias for Newey-West HAC factor regression.
#[allow(clippy::type_complexity)]
#[pg_extern]
pub fn pgq_factor_regression_hac(
    asset_returns: Vec<f64>,
    factor_returns: Vec<f64>,
    n_factors: i32,
    max_lag: i32,
) -> Result<
    TableIterator<
        'static,
        (
            name!(term, String),
            name!(estimate, f64),
            name!(std_error, f64),
            name!(t_stat, f64),
            name!(p_value, f64),
        ),
    >,
    pgrx::spi::Error,
> {
    crate::factors::regression::pgquant_factor_regression_hac(
        asset_returns,
        factor_returns,
        n_factors,
        max_lag,
    )
}

/// Date-aware HAC regression overload.
#[allow(clippy::type_complexity)]
#[pg_extern(name = "pgq_factor_regression_hac")]
pub fn pgq_factor_regression_hac_dated(
    asset_returns: Vec<f64>,
    factor_returns: Vec<f64>,
    n_factors: i32,
    max_lag: i32,
    dates: Vec<Option<pgrx::datum::Date>>,
) -> Result<
    TableIterator<
        'static,
        (
            name!(term, String),
            name!(estimate, f64),
            name!(std_error, f64),
            name!(t_stat, f64),
            name!(p_value, f64),
        ),
    >,
    pgrx::spi::Error,
> {
    crate::factors::regression::pgquant_factor_regression_hac_dated(
        asset_returns,
        factor_returns,
        n_factors,
        max_lag,
        dates,
    )
}

/// `pgq_` alias for [`crate::factors::regression::pgquant_factor_regression_stats`].
#[allow(clippy::type_complexity)]
#[pg_extern]
pub fn pgq_factor_regression_stats(
    asset_returns: Vec<f64>,
    factor_returns: Vec<f64>,
    n_factors: i32,
) -> Result<
    TableIterator<
        'static,
        (
            name!(n_obs, i32),
            name!(r_squared, f64),
            name!(adj_r_squared, f64),
            name!(residual_std_error, f64),
        ),
    >,
    pgrx::spi::Error,
> {
    crate::factors::regression::pgquant_factor_regression_stats(
        asset_returns,
        factor_returns,
        n_factors,
    )
}

// ---------------------------------------------------------------------------
// Optimization
// ---------------------------------------------------------------------------

/// `pgq_` alias for [`crate::optimization::black_litterman::pgquant_black_litterman`].
#[allow(clippy::type_complexity)]
#[pg_extern]
pub fn pgq_black_litterman(
    market_weights: Vec<f64>,
    cov_matrix: Vec<f64>,
    risk_aversion: f64,
    tau: f64,
    p_matrix: Vec<f64>,
    q_vector: Vec<f64>,
    omega_matrix: Vec<f64>,
) -> Result<
    TableIterator<
        'static,
        (
            name!(expected_returns, Vec<f64>),
            name!(posterior_covariance, Vec<f64>),
        ),
    >,
    pgrx::spi::Error,
> {
    crate::optimization::black_litterman::pgquant_black_litterman(
        market_weights,
        cov_matrix,
        risk_aversion,
        tau,
        p_matrix,
        q_vector,
        omega_matrix,
    )
}

/// `pgq_` alias for [`crate::optimization::idzorek::pgquant_bl_idzorek_omega`].
#[pg_extern]
pub fn pgq_bl_idzorek_omega(
    _market_weights: Vec<f64>,
    cov_matrix: Vec<f64>,
    _risk_aversion: f64,
    tau: f64,
    p_matrix: Vec<f64>,
    view_confidences: Vec<f64>,
) -> Result<Vec<f64>, pgrx::spi::Error> {
    crate::optimization::idzorek::pgquant_bl_idzorek_omega(
        _market_weights,
        cov_matrix,
        _risk_aversion,
        tau,
        p_matrix,
        view_confidences,
    )
}

/// `pgq_` alias for [`crate::optimization::constrained::pgquant_mv_optimize_constrained`].
#[pg_extern]
pub fn pgq_mv_optimize_constrained(
    returns: Vec<f64>,
    cov_matrix: Vec<f64>,
    risk_free_rate: f64,
    risk_aversion: f64,
) -> Result<Vec<f64>, pgrx::spi::Error> {
    crate::optimization::constrained::pgquant_mv_optimize_constrained(
        returns,
        cov_matrix,
        risk_free_rate,
        risk_aversion,
    )
}

/// `pgq_` alias for [`crate::optimization::unconstrained::pgquant_mv_optimize_unconstrained`].
#[pg_extern]
pub fn pgq_mv_optimize_unconstrained(
    returns: Vec<f64>,
    cov_matrix: Vec<f64>,
    risk_free_rate: f64,
    risk_aversion: f64,
) -> Result<Vec<f64>, pgrx::spi::Error> {
    crate::optimization::unconstrained::pgquant_mv_optimize_unconstrained(
        returns,
        cov_matrix,
        risk_free_rate,
        risk_aversion,
    )
}

/// `pgq_` alias for [`crate::optimization::risk_parity::pgquant_risk_parity_optimize`].
#[pg_extern]
pub fn pgq_risk_parity_optimize(cov_matrix: Vec<f64>) -> Result<Vec<f64>, pgrx::spi::Error> {
    crate::optimization::risk_parity::pgquant_risk_parity_optimize(cov_matrix)
}

/// `pgq_` alias for [`crate::optimization::mdp_sql::pgquant_mdp_optimize`].
#[pg_extern(strict)]
pub fn pgq_mdp_optimize(
    cov_matrix: pgrx::Array<'_, f64>,
) -> Result<TableIterator<'static, (name!(asset_index, i32), name!(weight, f64))>, pgrx::spi::Error>
{
    crate::optimization::mdp_sql::pgquant_mdp_optimize(cov_matrix)
}

/// `pgq_` alias for [`crate::optimization::risk_budget_sql::pgquant_risk_budget_optimize`].
#[pg_extern(strict)]
pub fn pgq_risk_budget_optimize(
    cov_matrix: pgrx::Array<'_, f64>,
    risk_budgets: pgrx::Array<'_, f64>,
) -> Vec<f64> {
    crate::optimization::risk_budget_sql::pgquant_risk_budget_optimize(cov_matrix, risk_budgets)
}

/// `pgq_` alias for [`crate::optimization::hrp::pgquant_hrp_optimize`].
#[pg_extern]
pub fn pgq_hrp_optimize(cov_matrix: Vec<f64>) -> Result<Vec<f64>, pgrx::spi::Error> {
    crate::optimization::hrp::pgquant_hrp_optimize(cov_matrix)
}

/// `pgq_` alias for [`crate::optimization::risk_decomposition::pgquant_risk_decomposition`].
#[allow(clippy::type_complexity)]
#[pg_extern]
pub fn pgq_risk_decomposition(
    weights: Vec<f64>,
    cov_matrix: Vec<f64>,
) -> Result<
    TableIterator<
        'static,
        (
            name!(asset_index, i32),
            name!(weight, f64),
            name!(marginal_risk_contribution, f64),
            name!(component_risk_contribution, f64),
            name!(pct_risk_contribution, f64),
            name!(portfolio_volatility, f64),
        ),
    >,
    pgrx::spi::Error,
> {
    crate::optimization::risk_decomposition::pgquant_risk_decomposition(weights, cov_matrix)
}

// ---------------------------------------------------------------------------
// Volatility
// ---------------------------------------------------------------------------

/// `pgq_` alias for [`crate::volatility::ewma::pgquant_ewma_vol`].
#[pg_extern]
pub fn pgq_ewma_vol(returns: Vec<f64>, lambda: f64) -> Vec<f64> {
    crate::volatility::ewma::pgquant_ewma_vol(returns, lambda)
}

/// `pgq_` alias for [`crate::volatility::ewma::pgquant_ewma_lambda_mle`].
#[pg_extern]
pub fn pgq_ewma_lambda_mle(returns: Vec<f64>) -> f64 {
    crate::volatility::ewma::pgquant_ewma_lambda_mle(returns)
}

/// `pgq_` alias for [`crate::volatility::garch::pgquant_garch11_normal`].
#[pg_extern]
pub fn pgq_garch11_normal(
    returns: Vec<f64>,
) -> Result<
    TableIterator<
        'static,
        (
            name!(omega, f64),
            name!(alpha, f64),
            name!(beta, f64),
            name!(loglik, f64),
        ),
    >,
    pgrx::spi::Error,
> {
    crate::volatility::garch::pgquant_garch11_normal(returns)
}

/// `pgq_` alias for [`crate::volatility::garch::pgquant_garch11_t`].
#[allow(clippy::type_complexity)]
#[pg_extern]
pub fn pgq_garch11_t(
    returns: Vec<f64>,
) -> Result<
    TableIterator<
        'static,
        (
            name!(omega, f64),
            name!(alpha, f64),
            name!(beta, f64),
            name!(nu, f64),
            name!(loglik, f64),
        ),
    >,
    pgrx::spi::Error,
> {
    crate::volatility::garch::pgquant_garch11_t(returns)
}

/// `pgq_` alias for [`crate::volatility::rolling::pgquant_rolling_vol`].
#[pg_extern]
pub fn pgq_rolling_vol(
    query: &str,
    window: default!(i32, 50),
) -> Result<
    TableIterator<
        'static,
        (
            name!(symbol, String),
            name!(date, pgrx::datum::Date),
            name!(vol, f64),
        ),
    >,
    pgrx::spi::Error,
> {
    crate::volatility::rolling::pgquant_rolling_vol(query, window)
}

// ---------------------------------------------------------------------------
// Derivatives
// ---------------------------------------------------------------------------

/// `pgq_` alias for [`crate::derivatives::black_scholes::pgquant_bs_price`].
#[pg_extern]
pub fn pgq_bs_price(
    spot: f64,
    strike: f64,
    time: f64,
    rate: f64,
    volatility: f64,
    option_type: &str,
    dividend_yield: default!(f64, 0.0),
) -> f64 {
    crate::derivatives::black_scholes::pgquant_bs_price(
        spot,
        strike,
        time,
        rate,
        volatility,
        option_type,
        dividend_yield,
    )
}

/// `pgq_` alias for [`crate::derivatives::greeks::pgquant_bs_greeks`].
#[allow(clippy::type_complexity)]
#[pg_extern]
pub fn pgq_bs_greeks(
    spot: f64,
    strike: f64,
    time: f64,
    rate: f64,
    volatility: f64,
    option_type: &str,
    dividend_yield: default!(f64, 0.0),
) -> TableIterator<
    'static,
    (
        name!(delta, Option<f64>),
        name!(gamma, Option<f64>),
        name!(vega, Option<f64>),
        name!(theta, Option<f64>),
        name!(rho, Option<f64>),
    ),
> {
    crate::derivatives::greeks::pgquant_bs_greeks(
        spot,
        strike,
        time,
        rate,
        volatility,
        option_type,
        dividend_yield,
    )
}

/// `pgq_` alias for [`crate::derivatives::implied_volatility::pgquant_implied_volatility`].
#[allow(clippy::too_many_arguments)]
#[pg_extern]
pub fn pgq_implied_volatility(
    option_price: f64,
    spot: f64,
    strike: f64,
    time: f64,
    rate: f64,
    option_type: &str,
    dividend_yield: default!(f64, 0.0),
    tolerance: default!(f64, 1e-8),
) -> f64 {
    crate::derivatives::implied_volatility::pgquant_implied_volatility(
        option_price,
        spot,
        strike,
        time,
        rate,
        option_type,
        dividend_yield,
        tolerance,
    )
}

/// `pgq_` alias for [`crate::derivatives::binomial::pgquant_binomial_american`].
#[allow(clippy::too_many_arguments)]
#[pg_extern]
pub fn pgq_binomial_american(
    spot: f64,
    strike: f64,
    time: f64,
    rate: f64,
    volatility: f64,
    option_type: &str,
    dividend_yield: default!(f64, 0.0),
    steps: default!(i32, 500),
) -> f64 {
    crate::derivatives::binomial::pgquant_binomial_american(
        spot,
        strike,
        time,
        rate,
        volatility,
        option_type,
        dividend_yield,
        steps,
    )
}

#[cfg(feature = "pg_test")]
#[pg_schema]
mod tests {
    use pgrx::prelude::*;

    #[pg_test]
    fn test_pgq_alias_coverage_and_parity() {
        // Every pgquant_* function must have a pgq_* alias in the same schema
        // with the same argument types, return type, default count, volatility
        // and parallel safety, and there must be no extra pgq_* functions.
        let missing: i64 = Spi::get_one::<i64>(
            "SELECT count(*) FROM pg_proc p
             WHERE p.proname LIKE 'pgquant\\_%'
               AND NOT EXISTS (
                 SELECT 1 FROM pg_proc a
                 WHERE a.pronamespace = p.pronamespace
                   AND a.proname = 'pgq_' || substr(p.proname, 9)
                   AND a.proargtypes = p.proargtypes
                   AND a.prorettype = p.prorettype
                   AND a.pronargdefaults = p.pronargdefaults
                   AND a.proisstrict = p.proisstrict
                   AND a.proargnames IS NOT DISTINCT FROM p.proargnames
                   AND a.provolatile = p.provolatile
                   AND a.proparallel = p.proparallel
               )",
        )
        .expect("alias coverage query failed")
        .expect("alias coverage query returned no row");
        assert_eq!(
            missing, 0,
            "some pgquant_ functions lack a matching pgq_ alias"
        );

        let extra: i64 = Spi::get_one::<i64>(
            "SELECT count(*) FROM pg_proc a
             WHERE a.proname LIKE 'pgq\\_%'
               AND NOT EXISTS (
                 SELECT 1 FROM pg_proc p
                 WHERE p.pronamespace = a.pronamespace
                   AND p.proname = 'pgquant_' || substr(a.proname, 5)
                   AND p.proargtypes = a.proargtypes
                   AND p.prorettype = a.prorettype
                   AND p.pronargdefaults = a.pronargdefaults
                   AND p.proisstrict = a.proisstrict
                   AND p.proargnames IS NOT DISTINCT FROM a.proargnames
               )",
        )
        .expect("extra alias query failed")
        .expect("extra alias query returned no row");
        assert_eq!(
            extra, 0,
            "pgq_ aliases exist without a pgquant_ counterpart"
        );

        let total: i64 = Spi::get_one::<i64>(
            "SELECT count(*) FROM pg_proc p WHERE p.proname LIKE 'pgquant\\_%'",
        )
        .expect("count query failed")
        .expect("count query returned no row");
        assert!(total >= 1, "coverage query matched no pgquant_ functions");
    }

    #[pg_test]
    fn test_pgq_alias_scalar_results_match() {
        // Representative scalar functions must return identical values.
        let sharpe: f64 =
            Spi::get_one::<f64>("SELECT pgquant_sharpe(ARRAY[0.02,-0.01,0.03,0.0], 0.005, 252)")
                .unwrap()
                .unwrap();
        let sharpe_alias: f64 =
            Spi::get_one::<f64>("SELECT pgq_sharpe(ARRAY[0.02,-0.01,0.03,0.0], 0.005, 252)")
                .unwrap()
                .unwrap();
        assert_eq!(sharpe, sharpe_alias);

        let tracking_error: f64 = Spi::get_one::<f64>(
            "SELECT pgquant_tracking_error(
                ARRAY[0.03,0.01,0.04,0.02], ARRAY[0.02,0.02,0.01,0.00])",
        )
        .unwrap()
        .unwrap();
        let tracking_error_alias: f64 = Spi::get_one::<f64>(
            "SELECT pgq_tracking_error(
                ARRAY[0.03,0.01,0.04,0.02], ARRAY[0.02,0.02,0.01,0.00])",
        )
        .unwrap()
        .unwrap();
        assert_eq!(tracking_error, tracking_error_alias);

        let information_ratio: f64 = Spi::get_one::<f64>(
            "SELECT pgquant_information_ratio(
                ARRAY[0.03,0.01,0.04,0.02], ARRAY[0.02,0.02,0.01,0.00])",
        )
        .unwrap()
        .unwrap();
        let information_ratio_alias: f64 = Spi::get_one::<f64>(
            "SELECT pgq_information_ratio(
                ARRAY[0.03,0.01,0.04,0.02], ARRAY[0.02,0.02,0.01,0.00])",
        )
        .unwrap()
        .unwrap();
        assert_eq!(information_ratio, information_ratio_alias);

        let var: f64 = Spi::get_one::<f64>(
            "SELECT pgquant_var_historical(ARRAY[0.02,-0.01,0.03,0.0,-0.02], 0.95)",
        )
        .unwrap()
        .unwrap();
        let var_alias: f64 = Spi::get_one::<f64>(
            "SELECT pgq_var_historical(ARRAY[0.02,-0.01,0.03,0.0,-0.02], 0.95)",
        )
        .unwrap()
        .unwrap();
        assert_eq!(var, var_alias);

        let fhs_aliases_match = Spi::get_one::<bool>(
            "SELECT
                pgquant_var_fhs(ARRAY[0.02,-0.04,-0.01]::float8[])
                = pgq_var_fhs(ARRAY[0.02,-0.04,-0.01]::float8[])
                AND
                pgquant_es_fhs(ARRAY[0.02,-0.04,-0.01]::float8[])
                = pgq_es_fhs(ARRAY[0.02,-0.04,-0.01]::float8[])
                AND
                pgquant_var_fhs(
                    ARRAY[0.02,-0.04,-0.01]::float8[], 0.5, 0.5
                )
                = pgq_var_fhs(
                    ARRAY[0.02,-0.04,-0.01]::float8[], 0.5, 0.5
                )
                AND
                pgquant_es_fhs(
                    ARRAY[0.02,-0.04,-0.01]::float8[], 0.5, 0.5
                )
                = pgq_es_fhs(
                    ARRAY[0.02,-0.04,-0.01]::float8[], 0.5, 0.5
                )",
        )
        .unwrap();

        assert_eq!(fhs_aliases_match, Some(true));

        let ewma: Vec<f64> =
            Spi::get_one::<Vec<f64>>("SELECT pgquant_ewma_vol(ARRAY[0.01,-0.02,0.005], 0.94)")
                .unwrap()
                .unwrap();
        let ewma_alias: Vec<f64> =
            Spi::get_one::<Vec<f64>>("SELECT pgq_ewma_vol(ARRAY[0.01,-0.02,0.005], 0.94)")
                .unwrap()
                .unwrap();
        assert_eq!(ewma, ewma_alias);

        let version: String = Spi::get_one::<String>("SELECT pgquant_version()")
            .unwrap()
            .unwrap();
        let version_alias: String = Spi::get_one::<String>("SELECT pgq_version()")
            .unwrap()
            .unwrap();
        assert_eq!(version, version_alias);
    }

    #[pg_test]
    fn test_pgq_alias_srf_results_match() {
        Spi::run(
            "CREATE TEMP TABLE alias_prices (symbol text, date date, price double precision);",
        )
        .unwrap();
        Spi::run(
            "INSERT INTO alias_prices VALUES
                ('AAPL', '2026-01-01', 100.0),
                ('AAPL', '2026-01-02', 105.0),
                ('AAPL', '2026-01-03', 103.0),
                ('MSFT', '2026-01-01', 300.0),
                ('MSFT', '2026-01-02', 295.0);",
        )
        .unwrap();

        let query = "SELECT symbol, date, price FROM alias_prices";

        // Set-returning aliases must produce identical rows.
        let diff_log: i64 = Spi::get_one::<i64>(&format!(
            "SELECT count(*) FROM (
                 SELECT symbol, date, log_return FROM pgq_log_returns('{query}')
                 EXCEPT
                 SELECT symbol, date, log_return FROM pgquant_log_returns('{query}')
             ) x"
        ))
        .unwrap()
        .unwrap();
        assert_eq!(
            diff_log, 0,
            "pgq_log_returns rows differ from pgquant_log_returns"
        );

        let diff_simple: i64 = Spi::get_one::<i64>(&format!(
            "SELECT count(*) FROM (
                 SELECT symbol, date, simple_return FROM pgq_simple_returns('{query}')
                 EXCEPT
                 SELECT symbol, date, simple_return FROM pgquant_simple_returns('{query}')
             ) x"
        ))
        .unwrap()
        .unwrap();
        assert_eq!(
            diff_simple, 0,
            "pgq_simple_returns rows differ from pgquant_simple_returns"
        );

        // Defaulted arguments must behave identically: window 3 fits the
        // AAPL series (3 rows) and the default window (50) must not.
        let rolling: i64 = Spi::get_one::<i64>(&format!(
            "SELECT (SELECT count(*) FROM pgq_rolling_vol('{query}', 3))
                  - (SELECT count(*) FROM pgquant_rolling_vol('{query}', 3))"
        ))
        .unwrap()
        .unwrap();
        assert_eq!(
            rolling, 0,
            "pgq_rolling_vol rows differ from pgquant_rolling_vol"
        );

        let rolling_default: i64 = Spi::get_one::<i64>(&format!(
            "SELECT (SELECT count(*) FROM pgq_rolling_vol('{query}'))
                  - (SELECT count(*) FROM pgquant_rolling_vol('{query}'))"
        ))
        .unwrap()
        .unwrap();
        assert_eq!(rolling_default, 0, "pgq_rolling_vol default window differs");

        let var_es: i64 = Spi::get_one::<i64>(&format!(
            "SELECT count(*) FROM (
                 SELECT * FROM pgq_rolling_var_es('{query}', 2, 0.95)
                 EXCEPT
                 SELECT * FROM pgquant_rolling_var_es('{query}', 2, 0.95)
             ) x"
        ))
        .unwrap()
        .unwrap();
        assert_eq!(
            var_es, 0,
            "pgq_rolling_var_es rows differ from pgquant_rolling_var_es"
        );
    }
}

/// `pgq_` alias for [`crate::covariance::rmt::pgquant_cov_rmt`].
#[pg_extern]
pub fn pgq_cov_rmt(
    query: &str,
) -> Result<
    TableIterator<
        'static,
        (
            name!(symbol1, String),
            name!(symbol2, String),
            name!(covariance, f64),
        ),
    >,
    pgrx::spi::Error,
> {
    crate::covariance::rmt::pgquant_cov_rmt(query)
}

/// `pgq_` alias for [`crate::covariance::rmt::pgquant_rmt_spectrum`].
#[allow(clippy::type_complexity)]
#[pg_extern]
pub fn pgq_rmt_spectrum(
    query: &str,
) -> Result<
    TableIterator<
        'static,
        (
            name!(lambda_plus, f64),
            name!(n_signal, i32),
            name!(n_noise, i32),
            name!(n_symbols, i32),
            name!(n_dates, i32),
        ),
    >,
    pgrx::spi::Error,
> {
    crate::covariance::rmt::pgquant_rmt_spectrum(query)
}

/// `pgq_` alias for [`crate::fixed_income::bond::pgquant_bond_price`].
#[pg_extern(immutable, parallel_safe)]
pub fn pgq_bond_price(face: f64, coupon_rate: f64, ytm: f64, years: f64, freq: i32) -> f64 {
    crate::fixed_income::bond::pgquant_bond_price(face, coupon_rate, ytm, years, freq)
}

/// `pgq_` alias for [`crate::fixed_income::bond::pgquant_bond_ytm`].
#[pg_extern(immutable, parallel_safe)]
pub fn pgq_bond_ytm(price: f64, face: f64, coupon_rate: f64, years: f64, freq: i32) -> f64 {
    crate::fixed_income::bond::pgquant_bond_ytm(price, face, coupon_rate, years, freq)
}

/// `pgq_` alias for [`crate::fixed_income::bond::pgquant_bond_duration`].
#[pg_extern(immutable, parallel_safe)]
pub fn pgq_bond_duration(
    face: f64,
    coupon_rate: f64,
    ytm: f64,
    years: f64,
    freq: i32,
) -> TableIterator<
    'static,
    (
        name!(macaulay, f64),
        name!(modified, f64),
        name!(convexity, f64),
    ),
> {
    crate::fixed_income::bond::pgquant_bond_duration(face, coupon_rate, ytm, years, freq)
}

#[pg_extern]
pub fn pgq_ns_yield(tau: f64, beta0: f64, beta1: f64, beta2: f64, lambda: f64) -> f64 {
    crate::fixed_income::yield_curve::pgquant_ns_yield(tau, beta0, beta1, beta2, lambda)
}

#[pg_extern]
pub fn pgq_ns_fit(
    maturities: Vec<f64>,
    yields: Vec<f64>,
) -> TableIterator<
    'static,
    (
        name!(beta0, f64),
        name!(beta1, f64),
        name!(beta2, f64),
        name!(lambda, f64),
        name!(rmse, f64),
    ),
> {
    crate::fixed_income::yield_curve::pgquant_ns_fit(maturities, yields)
}

#[pg_extern]
pub fn pgq_nss_yield(
    tau: f64,
    beta0: f64,
    beta1: f64,
    beta2: f64,
    beta3: f64,
    lambda1: f64,
    lambda2: f64,
) -> f64 {
    crate::fixed_income::yield_curve::pgquant_nss_yield(
        tau, beta0, beta1, beta2, beta3, lambda1, lambda2,
    )
}

#[pg_extern]
pub fn pgq_nss_fit(
    maturities: Vec<f64>,
    yields: Vec<f64>,
) -> TableIterator<
    'static,
    (
        name!(beta0, f64),
        name!(beta1, f64),
        name!(beta2, f64),
        name!(beta3, f64),
        name!(lambda1, f64),
        name!(lambda2, f64),
        name!(rmse, f64),
    ),
> {
    crate::fixed_income::yield_curve::pgquant_nss_fit(maturities, yields)
}

#[pg_extern(immutable, parallel_safe)]
pub fn pgq_bootstrap_curve(
    maturities: Vec<f64>,
    coupons: Vec<f64>,
    prices: Vec<f64>,
    frequency: default!(i32, 2),
) -> TableIterator<
    'static,
    (
        name!(maturity, f64),
        name!(zero_rate, f64),
        name!(discount_factor, f64),
    ),
> {
    crate::fixed_income::curve_bootstrap::pgquant_bootstrap_curve(
        maturities, coupons, prices, frequency,
    )
}

/// `pgq_` alias for [`crate::risk::variance_ratio::pgquant_variance_ratio`].
#[pg_extern]
pub fn pgq_variance_ratio(
    returns: Vec<f64>,
    q: default!(Vec<i32>, "ARRAY[2, 4, 8, 16]"),
    robust: default!(bool, true),
) -> TableIterator<
    'static,
    (
        name!(q, i32),
        name!(vr, f64),
        name!(z_stat, f64),
        name!(p_value, f64),
    ),
> {
    crate::risk::variance_ratio::pgquant_variance_ratio(returns, q, robust)
}
