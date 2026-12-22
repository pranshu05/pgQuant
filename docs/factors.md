# Factor Construction

This module provides infrastructure to construct custom financial factors (like the Fama-French factors) directly within PostgreSQL. All functions here are also available under the `pgq_` prefix (e.g. `pgquant_portfolio_sort` / `pgq_portfolio_sort`); the `pgquant_` names are canonical.

### `pgquant_portfolio_sort(query TEXT, num_buckets INT)`
Sorts and buckets stocks cross-sectionally for each date based on a characteristic value. This is the foundational plumbing for constructing Long-Short portfolios.

- **Arguments:**
  - `query`: A SQL query returning exactly `(symbol TEXT, date DATE, characteristic_value DOUBLE PRECISION or NUMERIC)`.
  - `num_buckets`: The number of quantiles to divide the cross-section into (e.g. 2 for median split, 5 for quintiles, 10 for deciles).
- **Returns:** A flattened table with columns `(symbol TEXT, date DATE, bucket INT)`.
- **Input validation:** Characteristic values must be finite. NaN and positive or negative infinity raise a descriptive PostgreSQL error.
- **Note:** Bucket 1 contains the lowest characteristic values. For each date, the effective number of buckets is the smaller of `num_buckets` and the number of available assets.
- **Example:**
  ```sql
  SELECT * FROM pgquant_portfolio_sort(
    $$
      SELECT symbol, DATE '2026-01-01', market_cap
      FROM (VALUES ('A', 10.0::double precision), ('B', 20.0),
                   ('C', 30.0), ('D', 40.0)) AS stocks(symbol, market_cap)
    $$,
    2
  ) ORDER BY date, bucket, symbol;
  ```
  ```text
  symbol | date       | bucket
  A      | 2026-01-01 | 1
  B      | 2026-01-01 | 1
  C      | 2026-01-01 | 2
  D      | 2026-01-01 | 2
  ```

### `pgquant_construct_smb(query TEXT)`
Constructs the Fama-French SMB (Small Minus Big) factor return from a double-sort panel (Size and Book-to-Market). 

- **Arguments:**
  - `query`: A SQL query returning exactly `(symbol TEXT, date DATE, return DOUBLE PRECISION or NUMERIC, size_bucket INT, btm_bucket INT, weight DOUBLE PRECISION or NUMERIC)`.
    - `size_bucket`: 1 (Small) or 2 (Big).
    - `btm_bucket`: 1 (Growth), 2 (Neutral), or 3 (Value).
    - `weight`: The weight of the asset in the bucket (e.g. market cap for value-weighted, or `1.0` for equal-weighted).
- **Returns:** A table of `(date DATE, smb_return DOUBLE PRECISION)`.
- **Missing legs:** Dates without either the small or big leg are omitted.
- **Example:**
  ```sql
  SELECT * FROM pgquant_construct_smb($$
    SELECT symbol, DATE '2026-01-01', ret, size_bucket, btm_bucket, 1.0::double precision
    FROM (VALUES
      ('A', 0.02::double precision, 1, 1),
      ('B', 0.05, 1, 2),
      ('C', 0.10, 1, 3),
      ('D', 0.01, 2, 1),
      ('E', 0.04, 2, 2),
      ('F', 0.08, 2, 3)
    ) AS panel(symbol, ret, size_bucket, btm_bucket)
  $$);
  ```
  ```text
  date       | smb_return
  2026-01-01 | 0.013333333333333336
  ```

### `pgquant_construct_hml(query TEXT)`
Constructs the Fama-French HML (High Minus Low) factor return. It uses the exact same input query structure as `pgquant_construct_smb` but outputs the HML portfolio return.

- **Arguments:** Same as `pgquant_construct_smb`.
- **Returns:** A table of `(date DATE, hml_return DOUBLE PRECISION)`.
- **Missing legs:** Dates without either the value or growth leg are omitted.
- **Example:**
  ```sql
  SELECT * FROM pgquant_construct_hml($$
    SELECT symbol, DATE '2026-01-01', ret, size_bucket, btm_bucket, 1.0::double precision
    FROM (VALUES
      ('A', 0.02::double precision, 1, 1),
      ('B', 0.05, 1, 2),
      ('C', 0.10, 1, 3),
      ('D', 0.01, 2, 1),
      ('E', 0.04, 2, 2),
      ('F', 0.08, 2, 3)
    ) AS panel(symbol, ret, size_bucket, btm_bucket)
  $$);
  ```
  ```text
  date       | hml_return
  2026-01-01 | 0.075
  ```

### `pgquant_construct_wml(query TEXT)`
Constructs the WML (Winners Minus Losers) momentum factor return. Similar to SMB and HML, it operates on a double-sort panel (Size and Momentum).

- **Arguments:**
  - `query`: A SQL query returning exactly `(symbol TEXT, date DATE, return DOUBLE PRECISION or NUMERIC, size_bucket INT, mom_bucket INT, weight DOUBLE PRECISION or NUMERIC)`.
    - `size_bucket`: 1 (Small) or 2 (Big).
    - `mom_bucket`: 1 (Losers), 2 (Neutral), or 3 (Winners).
    - `weight`: The weight of the asset in the bucket (e.g. market cap for value-weighted, or `1.0` for equal-weighted).
- **Returns:** A table of `(date DATE, wml_return DOUBLE PRECISION)`.
- **Missing legs:** Dates without either the winner or loser leg are omitted.
- **Example:**
  ```sql
  SELECT * FROM pgquant_construct_wml($$
    SELECT symbol, DATE '2026-01-01', ret, size_bucket, mom_bucket, 1.0::double precision
    FROM (VALUES
      ('A', 0.02::double precision, 1, 1),
      ('B', 0.05, 1, 2),
      ('C', 0.10, 1, 3),
      ('D', 0.01, 2, 1),
      ('E', 0.04, 2, 2),
      ('F', 0.08, 2, 3)
    ) AS panel(symbol, ret, size_bucket, mom_bucket)
  $$);
  ```
  ```text
  date       | wml_return
  2026-01-01 | 0.075
  ```

### `pgquant_construct_ff_factors(query TEXT)`
Constructs SMB and HML factor returns in a single pass.

- **Arguments:** Same as `pgquant_construct_smb`.
- **Returns:** A table of `(date DATE, smb_return DOUBLE PRECISION, hml_return DOUBLE PRECISION)`.
- **Missing legs:** Every input date is preserved. Each factor is calculated independently and returned as `NULL` when either of its opposing legs is unavailable, including when both factors are unavailable.

For all factor construction functions, available portfolio buckets are averaged using the existing methodology. A leg is unavailable when none of its constituent buckets has positive total weight. A genuine zero portfolio return is valid and is not treated as missing.

### `pgquant_factor_regression(asset_returns DOUBLE PRECISION[], factor_returns DOUBLE PRECISION[], n_factors INT)`
Runs an ordinary least squares (OLS) regression with an intercept on `asset_returns` against a flattened row-major `T x K` matrix `factor_returns` (`K = n_factors`), returning factor alpha (`intercept`), factor loadings (`factor_1` through `factor_K`), standard errors, t-statistics, and two-sided Student-t p-values with `T - K - 1` degrees of freedom.

- **Arguments:**
  - `asset_returns`: Array of `T` asset or portfolio returns (aligned by date).
  - `factor_returns`: Flattened row-major `T x K` matrix of factor returns, with row `t` aligned to `asset_returns[t]`.
  - `n_factors`: Number of factors `K >= 1`. Requires `T > K + 1` so the regression is identified, `factor_returns.len() = T * K`, finite inputs, and a full-rank design matrix.
- **Returns:** A table with columns `(term TEXT, estimate DOUBLE PRECISION, std_error DOUBLE PRECISION, t_stat DOUBLE PRECISION, p_value DOUBLE PRECISION)` for `intercept` followed by `factor_1` .. `factor_K`.

### `pgquant_factor_regression_stats(asset_returns DOUBLE PRECISION[], factor_returns DOUBLE PRECISION[], n_factors INT)`
Returns goodness-of-fit summary statistics for the same OLS factor regression specification.

- **Arguments:** Same as `pgquant_factor_regression`.
- **Returns:** A single-row table with columns `(n_obs INT, r_squared DOUBLE PRECISION, adj_r_squared DOUBLE PRECISION, residual_std_error DOUBLE PRECISION)`.

- **Runnable Example (regressing a portfolio on `pgquant_construct_ff_factors` output):**
  ```sql
  WITH ff AS (
    SELECT date, smb_return, hml_return
    FROM pgquant_construct_ff_factors($$
      SELECT symbol, date::date, ret, size_bucket, btm_bucket, 1.0::double precision
      FROM (VALUES
        ('A', '2026-01-01',  0.02::double precision, 1, 1), ('B', '2026-01-01',  0.05, 1, 2),
        ('C', '2026-01-01',  0.10, 1, 3), ('D', '2026-01-01',  0.01, 2, 1),
        ('E', '2026-01-01',  0.04, 2, 2), ('F', '2026-01-01',  0.08, 2, 3),
        ('A', '2026-01-02', -0.01, 1, 1), ('B', '2026-01-02',  0.01, 1, 2),
        ('C', '2026-01-02',  0.03, 1, 3), ('D', '2026-01-02',  0.02, 2, 1),
        ('E', '2026-01-02',  0.03, 2, 2), ('F', '2026-01-02',  0.04, 2, 3),
        ('A', '2026-01-03',  0.03, 1, 1), ('B', '2026-01-03',  0.05, 1, 2),
        ('C', '2026-01-03',  0.01, 1, 3), ('D', '2026-01-03', -0.02, 2, 1),
        ('E', '2026-01-03',  0.00, 2, 2), ('F', '2026-01-03', -0.04, 2, 3),
        ('A', '2026-01-04',  0.00, 1, 1), ('B', '2026-01-04',  0.02, 1, 2),
        ('C', '2026-01-04',  0.04, 1, 3), ('D', '2026-01-04',  0.01, 2, 1),
        ('E', '2026-01-04',  0.02, 2, 2), ('F', '2026-01-04',  0.06, 2, 3),
        ('A', '2026-01-05', -0.03, 1, 1), ('B', '2026-01-05',  0.00, 1, 2),
        ('C', '2026-01-05',  0.00, 1, 3), ('D', '2026-01-05', -0.01, 2, 1),
        ('E', '2026-01-05', -0.02, 2, 2), ('F', '2026-01-05', -0.03, 2, 3)
      ) AS panel(symbol, date, ret, size_bucket, btm_bucket)
    $$)
  ),
  portfolio_returns(date, ret) AS (
    VALUES
      (DATE '2026-01-01', 0.045::double precision),
      (DATE '2026-01-02', -0.002),
      (DATE '2026-01-03', 0.038),
      (DATE '2026-01-04', 0.018),
      (DATE '2026-01-05', 0.009)
  ),
  aligned AS (
    SELECT p.date, p.ret, ff.smb_return, ff.hml_return
    FROM portfolio_returns p
    JOIN ff ON ff.date = p.date
    WHERE ff.smb_return IS NOT NULL
      AND ff.hml_return IS NOT NULL
  ),
  asset_vec AS (
    SELECT array_agg(ret ORDER BY date) AS asset_rets FROM aligned
  ),
  factor_vec AS (
    SELECT array_agg(f.val ORDER BY a.date, f.k) AS factor_rets
    FROM aligned a,
    LATERAL (VALUES (1, a.smb_return), (2, a.hml_return)) AS f(k, val)
  )
  SELECT r.*
  FROM asset_vec, factor_vec,
  LATERAL pgquant_factor_regression(asset_vec.asset_rets, factor_vec.factor_rets, 2) r;
  ```
  You can pass the same `asset_rets` and `factor_rets` into `pgquant_factor_regression_stats(..., 2)` to inspect `n_obs`, `r_squared`, `adj_r_squared`, and `residual_std_error`.
