# Returns

Every model in pgQuant starts from a return series, so this module is the front door: it turns a table of prices into per-period returns, and it compounds or annualizes a series once you have one. Use it when your data is still prices, or when you need to restate a series on a different basis before feeding it to the risk, volatility or optimization functions.

All functions here also exist under the `pgq_` prefix (`pgquant_log_returns` / `pgq_log_returns`). The `pgquant_` names are the documented ones.

## The price query convention

The set-returning functions in this module do not read a table. They take one `TEXT` argument, a SQL query that you write, and read its result. That query must return exactly three columns, in this order:

| Column | Type | Meaning |
| --- | --- | --- |
| `symbol` | `TEXT` | The instrument |
| `date` | `DATE` | The observation date |
| `price` | `DOUBLE PRECISION` or `NUMERIC` | The price on that date |

Because pgQuant reads the query's output rather than a table, it works with whatever storage you already have, and it never needs a schema of its own. Three details matter in practice:

- Rows are sorted internally by `symbol` and then `date` before any return is computed. Your `ORDER BY` is not load-bearing, but writing `ORDER BY symbol, date` keeps the query readable and makes the intent obvious to the next person.
- Each `(symbol, date)` combination must be unique. Duplicate observations, including identical prices, raise an error identifying the symbol and date. Different symbols may share the same date.
- The query is a string, so a query written inline needs doubled quotes (`''`) or dollar quoting (`$$ ... $$`).

```sql
-- Ten days of synthetic prices for two tickers.
CREATE TEMP TABLE prices AS
SELECT s.symbol,
       DATE '2026-01-01' + g.i AS date,
       (100 * exp(0.02 * sin(g.i / 2.0 + s.phase)))::double precision AS price
FROM generate_series(0, 9) AS g(i)
CROSS JOIN (VALUES ('ALFA', 0.0), ('BETA', 1.0)) AS s(symbol, phase);

SELECT * FROM pgquant_simple_returns(
    $$SELECT symbol, date, price FROM prices$$
) ORDER BY symbol, date;
```

The result is nine rows per ticker, not ten: the first date has no previous price to compare with.

## Simple and log returns

A **simple return** is the percentage change in price, `(P_t - P_t-1) / P_t-1`. A **log return** is `ln(P_t / P_t-1)`. They answer the same question in different units, and the choice matters downstream:

- Simple returns add up across assets. If you hold 60% of one stock and 40% of another, the portfolio return is the weighted sum of their simple returns. That is why the portfolio functions in this extension take simple returns.
- Log returns add up across time. The log return over a week is the sum of the daily log returns, which is why compounding and cumulative functions are trivial in log space.
- For small moves the two are nearly identical. They diverge when moves are large: a 50% loss is `-0.5` as a simple return but `-0.693` as a log return, and log returns have no lower bound while simple returns stop at `-1`.

### `pgquant_simple_returns(query TEXT)`
Returns the simple return for every row of the price query except the first date of each symbol.
- **Arguments:** `query`, a SQL query returning `(symbol TEXT, date DATE, price DOUBLE PRECISION or NUMERIC)`.
- **Returns:** `TABLE(symbol TEXT, date DATE, simple_return DOUBLE PRECISION)`.
- **Example:** the block above. Read each row as "the return earned from the previous date to this one", stamped with the date it ends on.

### `pgquant_log_returns(query TEXT)`
Same walk, with `ln(P_t / P_t-1)` instead.
- **Arguments:** as `pgquant_simple_returns`.
- **Returns:** `TABLE(symbol TEXT, date DATE, log_return DOUBLE PRECISION)`.
- **Example:**
  ```sql
  SELECT * FROM pgquant_log_returns(
      $$SELECT symbol, date, price FROM prices$$
  ) ORDER BY symbol, date;
  ```

### `pgquant_simple_return(p_t DOUBLE PRECISION, p_t_minus_1 DOUBLE PRECISION)`
The single-pair version, for when you already have both prices in a row of your own table rather than in a query.
- **Returns:** `DOUBLE PRECISION`, `(p_t - p_t_minus_1) / p_t_minus_1`.
- **Example:**
  ```sql
  SELECT pgquant_simple_return(105.0, 100.0);  -- 0.05
  ```

### `pgquant_log_return(p_t DOUBLE PRECISION, p_t_minus_1 DOUBLE PRECISION)`
The single-pair log return, `ln(p_t / p_t_minus_1)`.
- **Returns:** `DOUBLE PRECISION`. The computation stays finite for extreme prices: it forms the relative change `(p_t - p_t_minus_1) / p_t_minus_1`, takes `ln(1 + change)` when that change is finite and above `-0.5`, and falls back to `ln(p_t) - ln(p_t_minus_1)` for a loss of 50% or worse or when the relative change itself overflows, so any two positive finite prices give a finite log return. `pgquant_simple_return` has no such fallback, and a relative change beyond the double precision range still returns infinity.
- **Example:**
  ```sql
  SELECT pgquant_log_return(105.0, 100.0);  -- 0.048790...
  ```

## Portfolio returns and equity curve

### `pgquant_portfolio_returns(query TEXT, weights DOUBLE PRECISION[])`

Computes weighted portfolio returns and an equity curve starting from 1.0.

- Weights correspond to distinct symbols in alphabetical order.
- Prices are first aligned to dates shared by every symbol.
- All symbols must share at least two dates. Fewer than two shared dates raise an error reporting the number found.
- Simple returns are computed between consecutive aligned dates.
- Portfolio returns are the weighted sum of simple returns.
- Growth compounds as `growth_of_one * (1 + portfolio_return)`.
- Negative weights and leverage are supported.
- Weights are not normalized and need not sum to one.
- Empty, all-zero, non-finite or incorrectly sized weights raise errors.
- Duplicate symbol/date observations raise errors.
- A single symbol with weight 1.0 reproduces its simple returns.
- The equity curve is a rebalanced portfolio: the weights apply to every period's return, not to a position that is bought once and left to drift. Buy-and-hold would give a different curve as soon as the weights would have moved.
- A return across a gap counts as one period. When the symbols share no price on a date, that date is dropped and the next return spans the whole interval, so a two-week gap produces one two-week return rather than ten daily ones. The `date` column always names the later of the two dates.

**Arguments:** A price query and an array of weights.

**Returns:** `TABLE(date DATE, portfolio_return DOUBLE PRECISION, growth_of_one DOUBLE PRECISION)`.

**Example:**

    SELECT * FROM pgquant_portfolio_returns(
        $$SELECT symbol, date, price
          FROM (VALUES
            ('ALFA'::text, DATE '2026-01-01', 100.0::float8),
            ('ALFA', DATE '2026-01-02', 110.0),
            ('ALFA', DATE '2026-01-03', 99.0),
            ('BETA', DATE '2026-01-01', 200.0),
            ('BETA', DATE '2026-01-02', 190.0),
            ('BETA', DATE '2026-01-03', 209.0)
          ) AS prices(symbol, date, price)$$,
        -- Alphabetical weight order: ALFA = 0.6, BETA = 0.4.
        ARRAY[0.6, 0.4]::double precision[]
    ) ORDER BY date;

For ALFA prices of 100, 110, 99 and BETA prices of 200, 190, 209:

| date | portfolio_return | growth_of_one |
| --- | ---: | ---: |
| 2026-01-02 | 0.0400 | 1.0400 |
| 2026-01-03 | -0.0200 | 1.0192 |

The first return is `0.6 * 0.10 + 0.4 * (-0.05) = 0.04`.
The second return is `0.6 * (-0.10) + 0.4 * 0.10 = -0.02`.
The final growth is `1.04 * 0.98 = 1.0192`.

## Compounding a series

Once returns are in an array, these two functions collapse the series into one number: the total return over the whole period.

They differ in the same way the per-period versions do. Compounding simple returns means multiplying `(1 + r)` across the series, because each period's growth applies to the previous period's ending value. Compounding log returns means adding them, because logs turn multiplication into addition. Applied to the same series, both give the same growth factor; only the reporting unit differs.

```sql
WITH rets AS (
    SELECT symbol, array_agg(simple_return ORDER BY date) AS r
    FROM pgquant_simple_returns($$SELECT symbol, date, price FROM prices$$)
    GROUP BY symbol
)
SELECT symbol,
       pgquant_cumulative_simple_return(r) AS total_simple
FROM rets ORDER BY symbol;
```

A `total_simple` of `0.0213` means the price ended 2.13% above where it started.

### `pgquant_cumulative_simple_return(returns DOUBLE PRECISION[])`
- **Arguments:** `returns`, the per-period simple returns in date order.
- **Returns:** `DOUBLE PRECISION`, `prod(1 + r) - 1`. An empty array returns `0.0`.
- **Example:** as above.

### `pgquant_cumulative_log_return(returns DOUBLE PRECISION[])`
- **Arguments:** `returns`, the per-period log returns in date order.
- **Returns:** `DOUBLE PRECISION`, the sum of the array. An empty array returns `0.0`.
- **Example:**
  ```sql
  SELECT pgquant_cumulative_log_return(ARRAY[0.048790, -0.051293]::double precision[]);  -- -0.002503
  ```

## Annualizing

Annualizing restates a per-period number as a yearly one. Both functions assume `trading_days` periods per year, conventionally 252 for daily data.

Simple returns compound, so annualizing one means raising it to the number of periods in a year: `(1 + r)^trading_days - 1`. Log returns add, so annualizing one means multiplying: `r * trading_days`.

A warning that belongs in the docs rather than in a footnote: annualizing the average of ten days of data gives you a number, not a forecast. It is a rescaling, and it is only as meaningful as the sample behind it.

```sql
WITH rets AS (
    SELECT symbol,
           array_agg(simple_return ORDER BY date) AS r,
           avg(simple_return) AS mean_daily
    FROM pgquant_simple_returns($$SELECT symbol, date, price FROM prices$$)
    GROUP BY symbol
)
SELECT symbol,
       round(mean_daily::numeric, 6)                  AS mean_daily,
       round(pgquant_annualize_simple(mean_daily, 252)::numeric, 4) AS annualized
FROM rets ORDER BY symbol;
```

### `pgquant_annualize_simple(daily_return DOUBLE PRECISION, trading_days INTEGER)`
- **Arguments:** `daily_return`, a per-period simple return; `trading_days`, periods per year.
- **Returns:** `DOUBLE PRECISION`, `(1 + daily_return)^trading_days - 1`.
- **Example:**
  ```sql
  SELECT pgquant_annualize_simple(0.0005, 252);  -- 0.1342...
  ```

### `pgquant_annualize_log(daily_return DOUBLE PRECISION, trading_days INTEGER)`
- **Arguments:** as above, with a log return.
- **Returns:** `DOUBLE PRECISION`, `daily_return * trading_days`.
- **Example:**
  ```sql
  SELECT pgquant_annualize_log(0.0005, 252);  -- 0.126
  ```

## Errors

Prices are checked, not repaired. A non-positive or non-finite price raises an error naming the function, the symbol and the date, and the whole query fails rather than returning a partial series. The same rule applies to the single-pair functions, which report whether the current or the previous price was at fault.

The array functions reject `NaN` and infinity. The simple-return ones additionally reject values below `-1.0`, since a simple return cannot lose more than everything; `-1.0` itself is accepted. Log returns have no such floor, and the log functions do not apply one.

`trading_days` must be positive. `pgquant_annualize_simple` also rejects a daily return of `-1.0` or below, because compounding a total loss for a year is not a number worth returning. Both annualizers reject a result that overflows to infinity rather than returning it.
