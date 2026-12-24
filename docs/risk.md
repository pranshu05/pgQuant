# Risk Metrics (VaR, ES & Drawdown)

`pgQuant` provides Value at Risk (VaR) and Expected Shortfall (ES, also known as Conditional VaR) estimation natively inside Postgres. All functions here are also available under the `pgq_` prefix (e.g. `pgquant_var_historical` / `pgq_var_historical`); the `pgquant_` names are canonical.

Historical (non-parametric), Gaussian, Student-t (parametric) and Cornish-Fisher methods are supported. The functions accept a `confidence` parameter strictly between 0 and 1 (e.g., `0.95` for 95% confidence). Results use the same units as the input returns. Positive values represent losses.

## Historical Method

The historical method computes VaR and ES by looking at the empirical distribution of past returns.

### `pgquant_var_historical(returns DOUBLE PRECISION[], confidence DOUBLE PRECISION)`
Computes the historical Value at Risk at the given confidence level.
- **Arguments:**
  - `returns`: Nonempty array of finite historical daily returns.
  - `confidence`: Confidence level (e.g., 0.95).
- **Returns:** `DOUBLE PRECISION` — the negated lower-tail return threshold.
- **Quantile convention:** with `alpha = 1 - confidence`, the threshold is the `k`-th smallest return, where `k = max(1, round(alpha·n))` (nearest rank, clamped to at least one observation). `pgquant_rolling_var_es` applies the same convention inside each window, and `pgquant_es_historical` averages the `k` smallest returns (the VaR threshold included). This differs from SQL `percentile_disc`/`percentile_cont`, which interpolate or floor differently.
- **Example:**
  ```sql
  SELECT pgquant_var_historical(
      returns => ARRAY[-0.04, -0.02, 0.01, 0.02, 0.03]::DOUBLE PRECISION[],
      confidence => 0.95
  ) AS var_95;
  ```

### `pgquant_es_historical(returns DOUBLE PRECISION[], confidence DOUBLE PRECISION)`
Computes the historical Expected Shortfall by averaging the lowest returns up to and including the ranked VaR observation.
- **Arguments:**
  - `returns`: Nonempty array of finite historical daily returns.
  - `confidence`: Confidence level (e.g., 0.95).
- **Returns:** `DOUBLE PRECISION` — the negated average of the selected tail returns.
- **Example:**
  ```sql
  -- Use 60% confidence so the five sample returns provide two tail observations.
  SELECT pgquant_es_historical(
      returns => ARRAY[-0.04, -0.02, 0.01, 0.02, 0.03]::DOUBLE PRECISION[],
      confidence => 0.60
  ) AS es_60;
  ```

## Parametric (Gaussian) Method

The parametric method assumes returns are normally distributed. You must supply the mean and standard deviation of the returns.

### `pgquant_var_gaussian(mean DOUBLE PRECISION, stddev DOUBLE PRECISION, confidence DOUBLE PRECISION)`
Computes the Gaussian Value at Risk using the inverse cumulative distribution function (CDF) of the normal distribution.
- **Arguments:**
  - `mean`: Finite mean of the return series.
  - `stddev`: Positive, finite standard deviation of the return series.
  - `confidence`: Confidence level (e.g., 0.95).
- **Returns:** `DOUBLE PRECISION` — the negated return quantile at probability `1 - confidence`.
- **Example:**
  ```sql
  SELECT pgquant_var_gaussian(mean => 0.001, stddev => 0.015, confidence => 0.95) AS var_95;
  ```

### `pgquant_es_gaussian(mean DOUBLE PRECISION, stddev DOUBLE PRECISION, confidence DOUBLE PRECISION)`
Computes the Gaussian Expected Shortfall, the expected loss in the lower tail beyond the Gaussian VaR threshold.
- **Arguments:**
  - `mean`: Finite mean of the return series.
  - `stddev`: Positive, finite standard deviation of the return series.
  - `confidence`: Confidence level (e.g., 0.95).
- **Returns:** `DOUBLE PRECISION` — the negated conditional mean of returns in the lower tail.
- **Example:**
  ```sql
  SELECT pgquant_es_gaussian(mean => 0.001, stddev => 0.015, confidence => 0.95) AS es_95;
  ```

## Parametric (Student-t) Method

The Student-t method assumes returns follow a Student-t distribution, which has heavier tails than a normal distribution. Lower degrees of freedom (`dof`) give heavier tails.

Both Student-t risk functions require caller-supplied degrees of freedom and perform no internal estimation. To estimate them from returns, fit [`pgquant_garch11_t`](volatility.md#pgquant_garch11_treturns-double-precision) and pass its `nu` output as `dof`. For daily equity returns, 4–6 is an illustrative range to explore. The appropriate value depends on the return series.

### `pgquant_var_t(mean DOUBLE PRECISION, stddev DOUBLE PRECISION, dof DOUBLE PRECISION, confidence DOUBLE PRECISION)`
Computes the Student-t Value at Risk using the inverse cumulative distribution function.
- **Arguments:**
  - `mean`: Finite location parameter of the Student-t distribution.
  - `stddev`: Positive, finite scale parameter of the Student-t distribution.
  - `dof`: Positive, finite degrees of freedom.
  - `confidence`: Confidence level (e.g., 0.95).
- **Returns:** `DOUBLE PRECISION` — the negated return quantile at probability `1 - confidence`.
- **Example:**
  ```sql
  SELECT pgquant_var_t(mean => 0.001, stddev => 0.015, dof => 5.0, confidence => 0.95) AS var_95_t;
  ```

### `pgquant_es_t(mean DOUBLE PRECISION, stddev DOUBLE PRECISION, dof DOUBLE PRECISION, confidence DOUBLE PRECISION)`
Computes the Student-t Expected Shortfall, the expected loss in the lower tail beyond the Student-t VaR threshold.
- **Arguments:**
  - `mean`: Finite location parameter of the Student-t distribution.
  - `stddev`: Positive, finite scale parameter of the Student-t distribution.
  - `dof`: Finite degrees of freedom strictly greater than 1. The function raises an error at or below 1 because the tail mean is undefined.
  - `confidence`: Confidence level (e.g., 0.95).
- **Returns:** `DOUBLE PRECISION` — the negated conditional mean of returns in the lower tail.
- **Example:**
  ```sql
  SELECT pgquant_es_t(mean => 0.001, stddev => 0.015, dof => 5.0, confidence => 0.95) AS es_95_t;
  ```

## Rolling VaR and ES

`pgquant_rolling_var_es` turns the whole-series historical VaR and ES into a daily series, which is what risk reporting and VaR backtesting need.

### `pgquant_rolling_var_es(query TEXT, window INTEGER DEFAULT 250, confidence DOUBLE PRECISION DEFAULT 0.95)`
Runs a query that returns `(symbol TEXT, date DATE, return DOUBLE PRECISION or NUMERIC)` — the same contract as `pgquant_rolling_vol` — and emits one row per observation, starting at the `window`-th observation of each symbol. VaR and ES are computed over the window ending at that date, inclusive. Rows come out grouped by symbol in alphabetical order, each symbol in date order.
- **Values:** identical to `pgquant_var_historical` and `pgquant_es_historical` applied to the same window, with the same conventions (positive loss magnitude, confidence strictly between 0 and 1).
- **Window:** `window` must be greater than 1. A symbol with fewer than `window` observations produces no rows rather than an error.
- **Arguments:**
  - `query`: SQL returning `(symbol, date, return)`; rows may arrive in any order, since the function sorts them by symbol, then date.
  - `window`: number of observations per window (250 is roughly one trading year).
  - `confidence`: confidence level, as in the scalar functions.
- **Returns:** `TABLE(symbol TEXT, date DATE, var DOUBLE PRECISION, es DOUBLE PRECISION)`.
- **Errors:** `window <= 1`, confidence outside `(0, 1)`, and a NaN or infinite return inside any complete window (the same check the scalar functions do).
- **Example:**
  ```sql
  -- One VaR/ES row per day from the 250th observation onward, per symbol.
  SELECT *
  FROM pgquant_rolling_var_es(
      'SELECT symbol, date, ret FROM returns ORDER BY symbol, date',
      250,
      0.95
  );
  ```

## VaR Backtesting

A VaR model is only useful if it holds up out of sample. `pgquant_var_backtest` takes a series of VaR forecasts and the returns they were meant to cover, and reports Kupiec's unconditional coverage test, Christoffersen's independence test and their combination as conditional coverage.

### `pgquant_var_backtest(returns DOUBLE PRECISION[], var_forecast DOUBLE PRECISION[], confidence DOUBLE PRECISION)`
`returns[i]` and `var_forecast[i]` describe the same period. `var_forecast` is a **positive loss magnitude**, exactly what the VaR functions return, and an **exception** is `returns[i] < -var_forecast[i]` (strictly less than).

With `n` observations, `x` exceptions and `p = 1 - confidence`:

- **Unconditional coverage (Kupiec):** `LR_uc = -2 [ (n-x) ln(1-p) + x ln(p) - (n-x) ln(1 - x/n) - x ln(x/n) ]`, chi-squared with 1 degree of freedom. It asks whether the exception rate matches the rate the confidence level implies.
- **Independence (Christoffersen):** counts the transitions `n00, n01, n10, n11` of the exception sequence, estimates `pi01 = n01/(n00+n01)` and `pi11 = n11/(n10+n11)`, and computes `LR_ind = -2 [ (n00+n10) ln(1 - x/n) + (n01+n11) ln(x/n) - n00 ln(1-pi01) - n01 ln(pi01) - n10 ln(1-pi11) - n11 ln(pi11) ]`, chi-squared with 1 degree of freedom. It asks whether exceptions cluster: a model that breaches in runs is worse than one that breaches independently.
- **Conditional coverage:** `LR_cc = LR_uc + LR_ind`, chi-squared with 2 degrees of freedom.

Each `p_*` column is the upper-tail p-value of its statistic. A small p-value (below `0.05`, say) rejects the model at that level: `p_uc` means the exception rate is wrong, `p_ind` means exceptions are clustered, and `p_cc` means either or both.

- **Arguments:**
  - `returns`: finite per-period returns, in date order.
  - `var_forecast`: finite positive loss magnitudes for the same periods, same length as `returns`.
  - `confidence`: the confidence level the forecasts were built at, strictly between 0 and 1.
- **Returns:** one row `TABLE(n_obs INTEGER, n_exceptions INTEGER, exception_rate DOUBLE PRECISION, expected_rate DOUBLE PRECISION, lr_uc DOUBLE PRECISION, p_uc DOUBLE PRECISION, lr_ind DOUBLE PRECISION, p_ind DOUBLE PRECISION, lr_cc DOUBLE PRECISION, p_cc DOUBLE PRECISION)`, where `exception_rate = x/n` and `expected_rate = 1 - confidence`.
- **NULLs:** `x = 0` or `x = n` makes `LR_uc` undefined (a logarithm of zero), so `lr_uc` and `p_uc` are NULL. `LR_ind` is also undefined when there is no transition out of an exception — no exceptions, all exceptions, or a single exception on the last observation — so `lr_ind` and `p_ind` are NULL. `lr_cc` and `p_cc` are NULL whenever either component is.
- **Errors:** empty input, mismatched lengths, NaN or infinite values in either array, and confidence outside `(0, 1)`.
- **Example:**
  ```sql
  -- 250 daily returns with 10 exceptions against a constant 2% VaR forecast.
  WITH data AS (
      SELECT array_agg((CASE WHEN i IN (10,11,50,51,90,91,130,131,170,171)
                             THEN -0.03 ELSE 0.0 END)::DOUBLE PRECISION
                       ORDER BY i) AS returns,
             array_agg(0.02::DOUBLE PRECISION ORDER BY i) AS var_forecast
      FROM generate_series(1, 250) AS i
  )
  SELECT b.n_obs, b.n_exceptions, b.exception_rate, b.expected_rate,
         b.p_uc, b.p_ind, b.p_cc
  FROM data, LATERAL pgquant_var_backtest(returns, var_forecast, 0.95) b;
  -- n_obs 250, n_exceptions 10, exception_rate 0.04, expected_rate 0.05
  -- p_uc 0.4529 (rate is fine), p_ind 3.6e-06 (exceptions cluster),
  -- p_cc 1.6e-05 (reject at 5%)
  ```

To compare two models on real data, build both forecast series out of sample and backtest each. This example forecasts the return on each date from the 250 returns before it:

```sql
WITH forecasts AS (
    SELECT date, ret, hist_var, gauss_var
    FROM (
        SELECT date, ret,
               pgquant_var_historical(array_agg(ret) OVER w, 0.95) AS hist_var,
               pgquant_var_gaussian(avg(ret) OVER w, stddev_samp(ret) OVER w, 0.95) AS gauss_var,
               count(*) OVER w AS n_window
        FROM returns
        WHERE symbol = 'AAPL'
        WINDOW w AS (ORDER BY date ROWS BETWEEN 250 PRECEDING AND 1 PRECEDING)
    ) s
    WHERE n_window = 250
), aligned AS (
    SELECT array_agg(ret ORDER BY date) AS rets,
           array_agg(hist_var ORDER BY date) AS hist_vars,
           array_agg(gauss_var ORDER BY date) AS gauss_vars
    FROM forecasts
    WHERE hist_var IS NOT NULL AND gauss_var IS NOT NULL
)
SELECT 'historical' AS model, b.*
FROM aligned, LATERAL pgquant_var_backtest(rets, hist_vars, 0.95) b
UNION ALL
SELECT 'gaussian', b.*
FROM aligned, LATERAL pgquant_var_backtest(rets, gauss_vars, 0.95) b;
```

`pgquant_rolling_var_es` produces the same historical forecasts directly, so its output can be joined to realized returns instead of building the window with `array_agg`.

## Beta and Alpha vs a Benchmark

`pgQuant` can measure a return series against a benchmark (e.g. a market index). Beta is the ordinary least-squares slope of the asset's returns on the benchmark's returns, and alpha is the per-period intercept of that regression — Jensen's alpha when both series are excess returns over the risk-free rate.

### `pgquant_beta(asset_returns DOUBLE PRECISION[], benchmark_returns DOUBLE PRECISION[])`
Computes `beta = cov(asset, benchmark) / var(benchmark)`, using the sample covariance and sample variance (the sample-size factors cancel, matching `stddev_samp` conventions in plain SQL).
- **Arguments:**
  - `asset_returns`: Array of finite asset returns, in date order.
  - `benchmark_returns`: Array of finite benchmark returns, aligned one-to-one by date with `asset_returns` — element *i* of both arrays must be the same trading day — and with non-zero variance.
- **Date alignment:** the function receives only the two arrays, so mismatched dates cannot be detected. Build both arrays from a single date join (see the example under `pgquant_alpha` below) instead of aggregating each table separately.
- **Returns:** `DOUBLE PRECISION` — the beta coefficient.
- **Example:**
  ```sql
  -- Asset returns are exactly 2x the benchmark returns, so beta = 2.0.
  SELECT pgquant_beta(
      asset_returns => ARRAY[0.02, -0.04, 0.06]::DOUBLE PRECISION[],
      benchmark_returns => ARRAY[0.01, -0.02, 0.03]::DOUBLE PRECISION[]
  ) AS beta;
  ```

### `pgquant_alpha(asset_returns DOUBLE PRECISION[], benchmark_returns DOUBLE PRECISION[])`
Computes the per-period regression intercept: `alpha = mean(asset) - beta * mean(benchmark)`. With raw returns this is the regression intercept, not Jensen's alpha — it equals Jensen's alpha only when both series are excess returns over the risk-free rate, otherwise the risk-free component `rf * (1 - beta)` is missing. Pass excess returns (`ret - rf`) if you want Jensen's alpha.
- **Arguments:**
  - `asset_returns`: Array of finite asset returns, in date order.
  - `benchmark_returns`: Array of finite benchmark returns, aligned one-to-one by date with `asset_returns` — element *i* of both arrays must be the same trading day — and with non-zero variance.
- **Returns:** `DOUBLE PRECISION` — the per-period regression intercept.
- **Example:**
  ```sql
  -- Pair the two series on date FIRST, then aggregate, so element i of both
  -- arrays is the same trading day. Dates present in only one table are dropped.
  WITH aligned AS (
      SELECT a.date, a.ret AS asset_ret, b.ret AS benchmark_ret
      FROM asset_rets AS a
      JOIN bench_rets AS b USING (date)
  )
  SELECT
      pgquant_beta(
          asset_returns     => array_agg(asset_ret     ORDER BY date),
          benchmark_returns => array_agg(benchmark_ret ORDER BY date)
      ) AS beta,
      pgquant_alpha(
          asset_returns     => array_agg(asset_ret     ORDER BY date),
          benchmark_returns => array_agg(benchmark_ret ORDER BY date)
      ) AS alpha
  FROM aligned;
  ```

## Benchmark-Relative Performance

Tracking error and information ratio measure a return series relative to a benchmark. Both form the aligned excess series `e_t = asset_t - benchmark_t` and use its sample standard deviation (`n - 1`), the same definition as `pgquant_sharpe` and PostgreSQL's `stddev_samp`.

### `pgquant_tracking_error(asset_returns DOUBLE PRECISION[], benchmark_returns DOUBLE PRECISION[], periods_per_year INTEGER DEFAULT 252)`
Computes `tracking_error = stddev_samp(asset - benchmark) * sqrt(periods_per_year)`.
- **Arguments:**
  - `asset_returns`: Array of finite asset returns, in date order.
  - `benchmark_returns`: Array of finite benchmark returns, aligned one-to-one by date with `asset_returns` and of the same length.
  - `periods_per_year`: Annualization factor (default `252` for daily equity data; `1` for the un-annualized value).
- **Returns:** `DOUBLE PRECISION` — the annualized tracking error.
- **Errors:** raises an error on empty arrays, fewer than 2 observations, mismatched lengths, NaN or infinite returns, `periods_per_year <= 0`, and zero excess-return dispersion (a constant excess series, including identical asset and benchmark arrays).
- **Example:**
  ```sql
  -- excess = [0.01, -0.01, 0.03, 0.02], sample stddev ≈ 0.0170783
  SELECT pgquant_tracking_error(
      asset_returns => ARRAY[0.03, 0.01, 0.04, 0.02]::DOUBLE PRECISION[],
      benchmark_returns => ARRAY[0.02, 0.02, 0.01, 0.00]::DOUBLE PRECISION[]
  ) AS tracking_error;
  -- ≈ 0.2711
  ```

### `pgquant_information_ratio(asset_returns DOUBLE PRECISION[], benchmark_returns DOUBLE PRECISION[], periods_per_year INTEGER DEFAULT 252)`
Computes `information_ratio = mean(asset - benchmark) / stddev_samp(asset - benchmark) * sqrt(periods_per_year)`, which equals `mean(asset - benchmark) * periods_per_year / tracking_error`.
- **Arguments:** same as `pgquant_tracking_error`.
- **Returns:** `DOUBLE PRECISION` — the annualized information ratio.
- **Errors:** same as `pgquant_tracking_error`, with an error message naming the information ratio for zero excess-return dispersion.
- **Example:**
  ```sql
  -- Same excess series: mean = 0.0125, sample stddev ≈ 0.0170783
  SELECT pgquant_information_ratio(
      asset_returns => ARRAY[0.03, 0.01, 0.04, 0.02]::DOUBLE PRECISION[],
      benchmark_returns => ARRAY[0.02, 0.02, 0.01, 0.00]::DOUBLE PRECISION[],
      periods_per_year => 252
  ) AS information_ratio;
  -- ≈ 11.6190
  ```

## Maximum Drawdown

Maximum drawdown is the worst peak-to-trough loss of a cumulative return path. It complements VaR and ES, which describe the return distribution and ignore the order of returns.

### `pgquant_max_drawdown(returns DOUBLE PRECISION[])`
Computes the maximum drawdown of a simple-return series. A wealth index is built as `W_i = W_{i-1} * (1 + r_i)` with `W_0 = 1`, the running peak is `P_i = max(W_0..=W_i)`, and the result is the maximum of `1 - W_i / P_i`.
- **Arguments:**
  - `returns`: Nonempty array of finite simple returns in time order, each at least `-1.0`.
- **Returns:** `DOUBLE PRECISION` — the maximum drawdown in `[0, 1]`. `0.202` means a 20.2% peak-to-trough loss. The function returns `0.0` if the path never falls below a previous peak, and `max(0, -r)` for a single return `r`.
- **Errors:** raises an error for an empty array, for NaN or infinite values, and for returns below `-1.0`.
- **Example:**
  ```sql
  SELECT pgquant_max_drawdown(
      returns => ARRAY[0.10, -0.20, 0.05, -0.05]::DOUBLE PRECISION[]
  ) AS max_drawdown;
  -- ≈ 0.202
  ```

### `pgquant_drawdown_stats(returns DOUBLE PRECISION[])`
Describes the drawdowns of a simple-return series: how deep the worst one is, where it starts and ends, and how long the path stays below a previous peak. It uses the same wealth index and running peak as `pgquant_max_drawdown`.
- **Arguments:** same as `pgquant_max_drawdown`.
- **Returns:** one row. Indices are 1-based positions in `returns`.
  - `max_drawdown DOUBLE PRECISION`: the same value as `pgquant_max_drawdown`.
  - `peak_index INTEGER`: the peak before the worst drawdown. It is `0` if that peak is the starting wealth `W_0`, before the first return. If the path stays flat at the peak, it is the last period there.
  - `trough_index INTEGER`: the lowest point of the worst drawdown. If several are equally deep, the first one counts.
  - `recovery_index INTEGER`: where the wealth index first regains that peak, or NULL if it never does.
  - `max_drawdown_duration INTEGER`: the longest peak-to-recovery span in periods, over every drawdown and not just the worst one. A drawdown that never recovers counts up to the end of the series.
  - `time_underwater DOUBLE PRECISION`: the fraction of periods that end below a previous peak.
- **No drawdown:** if the path never falls below a previous peak, the three indices are NULL and the other columns are `0`.
- **Tolerance:** wealth within a relative `1e-12` of the peak counts as recovered, so floating-point rounding cannot decide it. `max_drawdown` is not affected, so a fall smaller than that is reported there with NULL indices.
- **Errors:** same as `pgquant_max_drawdown`.
- **Example:**
  ```sql
  -- Wealth index: 1.1, 0.88, 0.968, 1.21, 1.089
  SELECT * FROM pgquant_drawdown_stats(
      returns => ARRAY[0.10, -0.20, 0.10, 0.25, -0.10]::DOUBLE PRECISION[]
  );
  -- max_drawdown ≈ 0.2, peak_index = 1, trough_index = 2, recovery_index = 4,
  -- max_drawdown_duration = 3, time_underwater = 0.6
  ```

## Performance Ratios

Sharpe and Sortino measure how much excess return a series earns per unit of risk, while Calmar relates the annualized return to the maximum drawdown. The first two take `risk_free` **per period** — the same period as the returns, so a daily rate for daily data — and annualize by multiplying the per-period ratio by `sqrt(periods_per_year)`.

### `pgquant_sharpe(returns DOUBLE PRECISION[], risk_free DOUBLE PRECISION, periods_per_year INTEGER)`
Computes `sharpe = (mean(returns) - risk_free) / stddev_samp(returns) * sqrt(periods_per_year)`.
- **Dispersion:** the **sample** standard deviation (`n - 1`), the same definition as PostgreSQL's `stddev_samp`, so the value matches `(avg(r) - risk_free) / stddev_samp(r) * sqrt(252)` up to floating-point rounding: Welford's algorithm and PostgreSQL's accumulation can differ in the last bits. A long constant series has exactly zero dispersion and raises the error below instead of returning a huge ratio from floating-point dust.
- **Arguments:**
  - `returns`: Array of finite returns, at least 2 observations, in date order.
  - `risk_free`: Per-period risk-free rate on the same scale as `returns` (`0.0002` for roughly 5% a year on daily data, not `0.05`).
  - `periods_per_year`: Annualization factor: `252` for daily equity data, `12` for monthly, `1` for the un-annualized ratio.
- **Returns:** `DOUBLE PRECISION` — the annualized Sharpe ratio.
- **Errors:** raises an error on an empty array, fewer than 2 observations, NaN or infinite returns, a non-finite `risk_free`, `periods_per_year <= 0`, and zero standard deviation (e.g. a constant series).
- **Example:**
  ```sql
  -- mean = 0.01, risk_free = 0.005, sample stddev ≈ 0.0182574
  SELECT pgquant_sharpe(
      returns => ARRAY[0.02, -0.01, 0.03, 0.00]::DOUBLE PRECISION[],
      risk_free => 0.005,
      periods_per_year => 252
  ) AS sharpe;
  -- ≈ 4.3474
  ```

### `pgquant_sortino(returns DOUBLE PRECISION[], risk_free DOUBLE PRECISION, periods_per_year INTEGER)`
Computes `sortino = (mean(returns) - risk_free) / downside_dev * sqrt(periods_per_year)`, where `downside_dev = sqrt(mean(min(returns - risk_free, 0)^2))`.
- **Downside deviation:** only returns below `risk_free` contribute (returns above it contribute `0`), and the mean is taken over **all** observations (divide by `n`, no `n - 1` correction). It is therefore not the same dispersion measure as the Sharpe denominator; Sortino only penalises downside volatility.
- **Arguments:** same as `pgquant_sharpe`.
- **Returns:** `DOUBLE PRECISION` — the annualized Sortino ratio.
- **Errors:** raises an error on the same inputs as `pgquant_sharpe`, and additionally when no return falls below `risk_free` (zero downside deviation, so the ratio is undefined).
- **Example:**
  ```sql
  -- Same series: shortfalls below 0.005 are [-0.015, -0.005], so
  -- downside_dev = sqrt(2.5e-4 / 4) ≈ 0.0079057
  SELECT pgquant_sortino(
      returns => ARRAY[0.02, -0.01, 0.03, 0.00]::DOUBLE PRECISION[],
      risk_free => 0.005,
      periods_per_year => 252
  ) AS sortino;
  -- ≈ 10.0399
  ```

Annualizing with `sqrt(periods_per_year)` is the standard convention for Sharpe and Sortino, and is not the same as compounding a return with `pgquant_annualize_simple`.

### `pgquant_calmar(returns DOUBLE PRECISION[], periods_per_year INTEGER)`
Computes `calmar = annualized_return / max_drawdown`, where both terms come from the same wealth index `W_i = W_{i-1} * (1 + r_i)`, `W_0 = 1`:
- `annualized_return = W_n^(periods_per_year / n) - 1` — the **geometric** annualized return of the path, not the arithmetic mean compounded.
- `max_drawdown = max_i (1 - W_i / max(W_0..=W_i))` — the same value `pgquant_max_drawdown` returns.
- **No risk-free rate:** the classic Calmar ratio uses total return, so there is no `risk_free` argument (unlike Sharpe and Sortino).
- **Arguments:**
  - `returns`: Array of finite returns, at least 2 observations, each at least `-1.0`, in date order.
  - `periods_per_year`: Annualization factor: `252` for daily equity data, `12` for monthly.
- **Returns:** `DOUBLE PRECISION` — the annualized return per unit of maximum drawdown.
- **Errors:** raises an error on an empty array, fewer than 2 observations, NaN or infinite returns, returns below `-1.0` (the wealth index would go negative), `periods_per_year <= 0`, zero maximum drawdown (a path that never falls below a peak), and an annualized return that overflows to infinity (a large wealth index combined with a large `periods_per_year / n` ratio).
- **Example:**
  ```sql
  -- wealth 1.10 -> 0.99 -> 1.188 -> 1.2474, worst drawdown 0.10,
  -- annualized return (4 periods = one year) 0.2474
  SELECT pgquant_calmar(
      returns => ARRAY[0.10, -0.10, 0.20, 0.05]::DOUBLE PRECISION[],
      periods_per_year => 4
  ) AS calmar;
  -- ≈ 2.474
  ```

## Cornish-Fisher VaR and ES

Use these estimates when returns depart moderately from normality.
Both functions use the sample standard deviation (divisor n − 1) and
standardized central moments (divisor n) for skewness and excess kurtosis.
ES integrates the adjusted return quantile over the lower tail. Both
results use the loss convention and reduce to Gaussian risk estimates
when skewness and excess kurtosis vanish.

```sql
WITH sample AS (
    SELECT ARRAY[-0.05, 0.04, 0.01, 0, 0, 0, 0, 0]::float8[] AS r
)
SELECT pgquant_var_cf(r, 0.95), pgquant_es_cf(r, 0.95) FROM sample;
```

Supply at least four finite returns with positive variance and confidence
strictly between zero and one. The cubic approximation can reverse order,
especially with high skewness or negative excess kurtosis. Both functions
reject any fit whose quantile derivative is negative anywhere. Consider
historical VaR and ES in that case. Even a monotone expansion can be
inaccurate in extreme tails.
