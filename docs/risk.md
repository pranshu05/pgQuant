# Risk Metrics (VaR & ES)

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
