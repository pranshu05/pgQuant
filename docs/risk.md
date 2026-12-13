# Risk Metrics (VaR, ES & Drawdown)

`pgQuant` provides Value at Risk (VaR) and Expected Shortfall (ES, also known as Conditional VaR) estimation natively inside Postgres.

Historical (non-parametric), Gaussian and Student-t (parametric) methods are supported. The functions accept a `confidence` parameter strictly between 0 and 1 (e.g., `0.95` for 95% confidence). Results use the same units as the input returns. Positive values represent losses.

## Historical Method

The historical method computes VaR and ES by looking at the empirical distribution of past returns.

### `pgquant_var_historical(returns DOUBLE PRECISION[], confidence DOUBLE PRECISION)`
Computes the historical Value at Risk at the given confidence level.
- **Arguments:**
  - `returns`: Nonempty array of finite historical daily returns.
  - `confidence`: Confidence level (e.g., 0.95).
- **Returns:** `DOUBLE PRECISION` — the negated lower-tail return threshold.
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
