# Covariance

This module contains functions for computing the sample, rolling, shrinkage, and exponentially weighted (EWMA) covariance matrices of an asset panel. All functions here are also available under the `pgq_` prefix (e.g. `pgquant_sample_cov` / `pgq_sample_cov`); the `pgquant_` names are canonical.

### `pgquant_sample_cov(query TEXT)`
Computes the sample covariance matrix for a panel of returns using list-wise deletion (only dates where all queried symbols have data are included). 
The calculation centers each column before taking cross-products and divides by the number of common dates minus one. This preserves small variances when returns have a nonzero mean.

- **Arguments:**
  - `query`: A string containing a SQL query that returns exactly three columns: `(symbol TEXT, date DATE, return DOUBLE PRECISION or NUMERIC)`.
- **Returns:** A flattened table with columns `(symbol1 TEXT, symbol2 TEXT, covariance DOUBLE PRECISION)`.
- **Example:**
  ```sql
  WITH rets AS (SELECT * FROM pgquant_log_returns('SELECT symbol, date, price FROM my_prices'))
  SELECT * FROM pgquant_sample_cov('SELECT symbol, date, log_return FROM rets');
  ```

### `pgquant_shrinkage_cov_lw(query TEXT)`
Computes the Ledoit-Wolf shrinkage covariance matrix towards a scaled identity target ($F = \mu I$, where $\mu = \operatorname{tr}(S)/N$). This is useful when the number of observations is comparable to or smaller than the number of assets, making the sample covariance matrix ill-conditioned. The optimal shrinkage intensity $\lambda \in [0, 1]$ is computed analytically using the finite-sample unbiased variance estimator for sample covariance entries (Schäfer & Strimmer, 2005; Ledoit & Wolf, 2004):

$$\Sigma_{\text{shrunk}} = \lambda (\mu I) + (1 - \lambda) S, \qquad \lambda = \operatorname{clamp}\!\left(\frac{\sum_{i,j} \widehat{\operatorname{Var}}(s_{ij})}{\sum_{i,j} (s_{ij} - f_{ij})^2},\; 0,\; 1\right)$$

where $\widehat{\operatorname{Var}}(s_{ij}) = \frac{T}{(T - 1)^3} \sum_{t=1}^{T} (w_{t,ij} - \bar{w}_{ij})^2$ for centered returns $w_{t,ij} = (r_{t,i} - \bar{r}_i)(r_{t,j} - \bar{r}_j)$.

- **Arguments:**
  - `query`: A string containing a SQL query that returns exactly three columns: `(symbol TEXT, date DATE, return DOUBLE PRECISION or NUMERIC)`.
- **Returns:** A flattened table with columns `(symbol1 TEXT, symbol2 TEXT, covariance DOUBLE PRECISION)`.
- **Example:**
  ```sql
  WITH rets AS (SELECT * FROM pgquant_log_returns('SELECT symbol, date, price FROM my_prices'))
  SELECT * FROM pgquant_shrinkage_cov_lw('SELECT symbol, date, log_return FROM rets');
  ```

### `pgquant_ewma_cov(query TEXT, lambda DOUBLE PRECISION DEFAULT 0.94)`
Computes the exponentially weighted (EWMA) covariance matrix of a return panel, so recent observations influence the estimate more than old ones. This is the RiskMetrics-style input for portfolio VaR and gives a correlation that reacts to the last few weeks instead of the full history.

The weight of the `t`-th aligned date (newest last) is `lambda^(T-1-t) / sum_s lambda^(T-1-s)`, the weighted means and covariances are computed with those weights, and the result is multiplied by the bias correction `1 / (1 - sum_t w_t^2)` so the estimator uses the same `1 / (T - 1)` convention as `pgquant_sample_cov` (as `lambda -> 1`, the two agree).

The bias correction is evaluated using a numerically stable formulation that avoids subtracting nearly equal floating-point values. A common weight factor is canceled before division to preserve accuracy for very small positive `lambda` values without changing the estimator.

- **Arguments:**
  - `query`: A string containing a SQL query that returns exactly three columns: `(symbol TEXT, date DATE, return DOUBLE PRECISION or NUMERIC)`. Dates are aligned list-wise like `pgquant_sample_cov`: only dates where every symbol has a return are used.
  - `lambda`: decay factor strictly between 0 and 1. Closer to 1 keeps more history (approaching the sample covariance); closer to 0 concentrates on the most recent observation. `0.94` is the standard RiskMetrics daily value.
- **Returns:** A flattened table with columns `(symbol1 TEXT, symbol2 TEXT, covariance DOUBLE PRECISION)`.
- **Example:**
  ```sql
  WITH rets AS (SELECT * FROM pgquant_log_returns('SELECT symbol, date, price FROM my_prices'))
  SELECT * FROM pgquant_ewma_cov('SELECT symbol, date, log_return FROM rets', 0.94);
  ```

### `pgquant_ewma_cov_matrix(query TEXT, lambda DOUBLE PRECISION DEFAULT 0.94)`
The same EWMA covariance matrix in compact row-major form, matching `pgquant_sample_cov_matrix`'s layout so the output feeds directly into the array-based functions.

- **Arguments:** identical to `pgquant_ewma_cov`.
- **Returns:** A table with columns `(symbols TEXT[], cov_matrix DOUBLE PRECISION[])`, one row, row-major flattened.
- **Example:**
  ```sql
  SELECT pgquant_risk_parity_optimize(cov_matrix)
  FROM pgquant_ewma_cov_matrix('SELECT symbol, date, ret FROM my_rets', 0.94);
  ```

### `pgquant_rolling_cov_matrix(query TEXT, window INTEGER)`

Computes rolling sample covariance matrices across successive windows of aligned asset returns. Each matrix uses the sample covariance convention with denominator `window - 1`.

- **Arguments:**
  - `query`: A SQL query returning exactly three columns: `(symbol TEXT, date DATE, return DOUBLE PRECISION or NUMERIC)`.
  - `window`: Number of consecutive common observation dates. Must be at least 2.
- **Returns:** `(date DATE, symbols TEXT[], cov_matrix DOUBLE PRECISION[])`.
  - `date`: Last observation date of the window.
  - `symbols`: Assets in deterministic sorted order.
  - `cov_matrix`: Covariance matrix flattened in row-major order.
- **Alias:** `pgq_rolling_cov_matrix`.

#### Date alignment and validation

- Only dates containing observations for every queried symbol are included.
- Windows use common observation dates rather than calendar days.
- Non-empty input requires at least two distinct symbols.
- Empty input or fewer common dates than the window produces no rows.
- Duplicate symbol/date observations and non-finite returns raise PostgreSQL errors.

#### Computational approach

The implementation combines centered statistical summaries of overlapping windows without subtractive covariance updates.

For T aligned observations, N assets and window size W, the cached computation has amortized time complexity O(T N²) and uses O(W N²) summary storage.

When estimated summary-cache storage exceeds 16 MiB, the implementation falls back to recomputing sample covariance for each window, with time complexity O(T W N²).

The cache threshold is not a total process-memory limit. The aligned input and output matrices also require memory.

Non-finite intermediate results trigger scaled recomputation. If the final covariance remains non-finite, the function raises an error.

#### Example

```sql
SELECT date, symbols, cov_matrix
FROM pgquant_rolling_cov_matrix(
    'SELECT symbol, date, ret FROM my_rets',
    60
)
ORDER BY date;
```

The resulting matrices can also be supplied to portfolio optimization functions:

```sql
SELECT
    date,
    symbols,
    pgquant_risk_parity_optimize(cov_matrix) AS weights
FROM pgquant_rolling_cov_matrix(
    'SELECT symbol, date, ret FROM my_rets',
    60
)
ORDER BY date;
```

## Constant-correlation shrinkage

Use `pgquant_shrinkage_cov_cc` when assets have different volatilities but
share a common market exposure. Unlike the scaled identity target, this
target preserves sample variances and pulls pairwise correlations toward
their average. The Ledoit–Wolf (2004) weight is bounded between zero and one.

```sql
SELECT symbol1, symbol2, covariance
FROM pgquant_shrinkage_cov_cc('SELECT symbol, date, ret FROM returns ORDER BY date, symbol');
```

Supply at least two assets with nonzero variance and three common dates.
With two assets the target already equals the sample covariance.
