# Returns Functions

`pgQuant` provides functions to compute daily simple and logarithmic returns directly from timeseries queries, as well as utilities to annualize and compute cumulative returns. All functions here are also available under the `pgq_` prefix (e.g. `pgquant_log_returns` / `pgq_log_returns`); the `pgquant_` names are canonical.

## Time-Series Returns

These functions take a SQL query string as input. The query MUST return three columns: `symbol` (TEXT), `date` (DATE), and `price` (DOUBLE PRECISION or NUMERIC). Rows are sorted internally by `symbol` and then `date` before any return is computed, so the output does not depend on the `ORDER BY` clause of the supplied query. Writing `ORDER BY symbol, date` anyway keeps the intent explicit and makes the raw query easier to read.

### `pgquant_simple_returns(query TEXT)`
Computes the daily simple return for each row in the input query. The first date for each symbol will be dropped since a return requires a previous day's price.
- **Returns:** `TABLE(symbol TEXT, date DATE, simple_return DOUBLE PRECISION)`
- **Example:**
  ```sql
  SELECT * FROM pgquant_simple_returns(
      'SELECT symbol, date, price FROM prices_long WHERE symbol = ''ADANIENT'' ORDER BY date'
  );
  ```

### `pgquant_log_returns(query TEXT)`
Computes the daily logarithmic return ($\ln(P_t / P_{t-1})$) for each row.
- **Returns:** `TABLE(symbol TEXT, date DATE, log_return DOUBLE PRECISION)`
- **Example:**
  ```sql
  SELECT * FROM pgquant_log_returns('SELECT symbol, date, price FROM prices_long ORDER BY symbol, date');
  ```

## Aggregations & Utilities

These functions operate on scalar values or arrays of returns.

### `pgquant_cumulative_simple_return(returns DOUBLE PRECISION[])`
Computes the total cumulative return from an array of sequential daily simple returns.
- **Returns:** `DOUBLE PRECISION`
- **Example:**
  ```sql
  WITH rets AS (SELECT simple_return FROM pgquant_simple_returns('...'))
  SELECT pgquant_cumulative_simple_return(array_agg(simple_return)) FROM rets;
  ```

### `pgquant_cumulative_log_return(returns DOUBLE PRECISION[])`
Computes the total cumulative return from an array of sequential daily log returns (which is simply the sum of the log returns).
- **Returns:** `DOUBLE PRECISION`

### `pgquant_annualize_simple(avg_daily_return DOUBLE PRECISION, trading_days INTEGER)`
Annualizes an average daily simple return over the specified number of trading days (e.g., 252).
- **Returns:** `DOUBLE PRECISION`

### `pgquant_annualize_log(avg_daily_return DOUBLE PRECISION, trading_days INTEGER)`
Annualizes an average daily logarithmic return.
- **Returns:** `DOUBLE PRECISION`

## Input Validation and Error Handling

### Series Returns

The `pgquant_log_returns` and `pgquant_simple_returns` functions validate both current and previous prices.

- Prices must be strictly positive.
- NaN and infinite prices are rejected.
- Invalid prices raise a descriptive PostgreSQL error containing the function name, symbol, and date.
- An invalid price causes the entire query to fail rather than returning partial results.

### Annualized Returns

The annualization functions validate their inputs:

- `trading_days` must be positive.
- Daily returns must be finite.
- Simple daily returns must be greater than `-1.0`.
- Non-finite annualized results caused by overflow are rejected.

### Cumulative Returns

The cumulative return functions:

- Reject NaN and infinite input values.
- Reject simple returns below `-1.0`, while accepting `-1.0` (total loss). This lower bound does not apply to log returns.
- Reject non-finite cumulative results caused by overflow.
- Return `0.0` for empty input arrays, preserving the existing behavior.