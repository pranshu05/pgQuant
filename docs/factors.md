# Factor Construction

This module provides infrastructure to construct custom financial factors (like the Fama-French factors) directly within PostgreSQL. All functions here are also available under the `pgq_` prefix (e.g. `pgquant_portfolio_sort` / `pgq_portfolio_sort`); the `pgquant_` names are canonical.

### `pgquant_portfolio_sort(query TEXT, num_buckets INT)`
Sorts and buckets stocks cross-sectionally for each date based on a characteristic value. This is the foundational plumbing for constructing Long-Short portfolios.

- **Arguments:**
  - `query`: A SQL query returning exactly `(symbol TEXT, date DATE, characteristic_value DOUBLE PRECISION or NUMERIC)`.
  - `num_buckets`: The number of quantiles to divide the cross-section into (e.g. 2 for median split, 5 for quintiles, 10 for deciles).
- **Returns:** A flattened table with columns `(symbol TEXT, date DATE, bucket INT)`.
- **Note:** Bucket 1 always contains the lowest characteristic values, up to `num_buckets` for the highest values.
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
