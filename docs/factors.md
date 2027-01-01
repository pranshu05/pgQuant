# Factors

Factor construction answers a different question from the rest of the library. Instead of measuring one series, it builds a series out of a cross-section: sort stocks by a characteristic, form portfolios, and take the spread between portfolios as a return you can regress on.

This module does both halves. `pgquant_portfolio_sort` turns a characteristic into buckets. The `construct_*` functions turn a bucketed panel into the standard Fama-French style spreads: SMB (small minus big), HML (high minus low book-to-market), and WML (winners minus losers). `pgquant_factor_regression` then fits an asset's returns against those factors.

All functions here also exist under the `pgq_` prefix. The `pgquant_` names are the documented ones.

## Sorting a cross-section into buckets

A cross-sectional sort ranks every symbol on a given date by some number (market cap, book-to-market, past return) and cuts the ranking into buckets. Do that on every date and you have, for each date, a bucket label per symbol.

Two conventions to know before you use the output:

- Buckets are numbered from `1`, and `1` holds the **lowest** characteristic values. A size sort with two buckets puts the smallest companies in bucket 1.
- Ties are broken by symbol, so the ordering is total and the same input always produces the same buckets. Without that, which of two tied names lands in the top bucket would depend on row order.

If the cross-section has fewer symbols than you asked for buckets, the bucket count is capped at the number of symbols, so you never get empty buckets.

### `pgquant_portfolio_sort(query TEXT, num_buckets INT)`
- **Arguments:**
  - `query`: a SQL query returning `(symbol TEXT, date DATE, characteristic_value DOUBLE PRECISION or NUMERIC)`.
  - `num_buckets`: the number of buckets per date, at least `1`. `2` gives a median split, `5` quintiles, `10` deciles.
- **Returns:** `TABLE(symbol TEXT, date DATE, bucket INT)`.
- **Example:**
  ```sql
  SELECT * FROM pgquant_portfolio_sort(
      $$SELECT symbol, date, simple_return FROM rets$$, 2
  ) ORDER BY date, bucket, symbol;
  ```
  With two buckets and three symbols, one bucket holds two names and the other holds one. Bucket sizes differ by at most one whenever the cross-section does not divide evenly.

Characteristic values must be finite. `NaN` and the infinities raise an error rather than being sorted to one end.

## Building the spreads

The classic Fama-French construction is a double sort: first split by size, then split by value within each size group, which gives six portfolios (small and big, crossed with growth, neutral and value). Each portfolio's return is the weighted average of its members' returns. The factor is then the difference between the two sides:

- **SMB** = the average return of the small portfolios minus the average of the big ones, averaged across the value buckets that exist that day.
- **HML** = the average of the value portfolios (bucket 3) minus the average of the growth portfolios (bucket 1), across both size groups.
- **WML** = the average of the winner portfolios (momentum bucket 3) minus the average of the loser portfolios (bucket 1).

The input to all four functions is a panel you have already bucketed, with one row per symbol and date:

| Column | Type | Meaning |
| --- | --- | --- |
| `symbol` | `TEXT` | The instrument |
| `date` | `DATE` | The observation date |
| `return` | `DOUBLE PRECISION` or `NUMERIC` | The period's return |
| `size_bucket` | `INT` | `1` small, `2` big |
| `btm_bucket` | `INT` | `1` growth, `2` neutral, `3` value. For WML this column carries the momentum bucket, `1` losers, `2` neutral, `3` winners |
| `weight` | `DOUBLE PRECISION` or `NUMERIC` | The weight within the portfolio, usually market cap. A portfolio's return is `sum(return * weight) / sum(weight)`. Weights must not be NULL. For equal-weighted portfolios, explicitly supply `1.0` for each row. |

Size buckets must be 1 or 2, and book-to-market or momentum buckets must be between 1 and 3. Invalid buckets raise an error identifying the offending value, symbol and date rather than being silently clamped.

A date only produces a factor if both legs exist. If nothing is in the small group that day, SMB is undefined for that date, and the function says so in one of two ways: `pgquant_construct_smb`, `_hml` and `_wml` **omit** the date, while `pgquant_construct_ff_factors` keeps every date and returns **NULL** for the factor that could not be computed.

```sql
-- A panel already carrying a size bucket and a value bucket per symbol-date.
SELECT * FROM pgquant_construct_ff_factors(
    $$SELECT symbol, date, ret, size_bucket, btm_bucket, weight FROM ff_panel$$
) ORDER BY date;
```

Reading the output: each row is one date's factor return in the same units as the input returns. A daily `smb_return` of `0.001` means small companies outperformed large ones by ten basis points that day.

### `pgquant_construct_smb(query TEXT)`
- **Arguments:** `query`, the six-column panel above.
- **Returns:** `TABLE(date DATE, smb_return DOUBLE PRECISION)`, dates with both legs only.
- **Example:**
  ```sql
  SELECT * FROM pgquant_construct_smb(
      $$SELECT symbol, date, ret, size_bucket, btm_bucket, weight FROM ff_panel$$
  ) ORDER BY date;
  ```

### `pgquant_construct_hml(query TEXT)`
- **Arguments:** the same panel.
- **Returns:** `TABLE(date DATE, hml_return DOUBLE PRECISION)`, dates with both value and growth legs only.
- **Example:**
  ```sql
  SELECT * FROM pgquant_construct_hml(
      $$SELECT symbol, date, ret, size_bucket, btm_bucket, weight FROM ff_panel$$
  ) ORDER BY date;
  ```

### `pgquant_construct_wml(query TEXT)`
- **Arguments:** the same panel, with the momentum bucket in the fifth column.
- **Returns:** `TABLE(date DATE, wml_return DOUBLE PRECISION)`, dates with both winner and loser legs only.
- **Example:**
  ```sql
  SELECT * FROM pgquant_construct_wml(
      $$SELECT symbol, date, ret, size_bucket, mom_bucket, weight FROM ff_panel$$
  ) ORDER BY date;
  ```

### `pgquant_construct_ff_factors(query TEXT)`
SMB and HML in one pass over the panel, which is cheaper than calling the two separately.
- **Arguments:** the same panel.
- **Returns:** `TABLE(date DATE, smb_return DOUBLE PRECISION, hml_return DOUBLE PRECISION)`, every input date, with `NULL` where a leg was missing.
- **Example:** above.

## Regressing returns on factors

The regression is ordinary least squares with an intercept:

`asset_return_t = alpha + beta_1 * factor_1_t + ... + beta_K * factor_K_t + error_t`

The intercept is the alpha: the average return left unexplained by the factors. A `t_stat` beyond about 2 is the usual informal bar for "this coefficient is probably not zero", and `p_value` is the two-sided test for the same thing.

The factor matrix is passed as one flat array, laid out row by row: observation `t` occupies positions `t*K` to `t*K + K - 1`, aligned with `asset_returns[t]`. It is the same flattening the covariance matrices use, so a `T x K` matrix becomes a `T*K` array with no transposition.

### `pgquant_factor_regression(asset_returns DOUBLE PRECISION[], factor_returns DOUBLE PRECISION[], n_factors INT)`
- **Arguments:**
  - `asset_returns`: the series being explained, length `T`.
  - `factor_returns`: the `T x K` factor matrix flattened row-major, length `T * K`.
  - `n_factors`: `K`, at least `1`.
- **Returns:** `TABLE(term TEXT, estimate DOUBLE PRECISION, std_error DOUBLE PRECISION, t_stat DOUBLE PRECISION, p_value DOUBLE PRECISION)`, one row for `intercept` followed by `factor_1` to `factor_K`.
- **Example:**
  ```sql
  SELECT * FROM pgquant_factor_regression(
      ARRAY[0.010, -0.004, 0.007, 0.002, -0.006, 0.003]::double precision[],
      ARRAY[0.008, -0.003, 0.005, 0.001, -0.005, 0.002]::double precision[],
      1
  );
  ```
  Six observations and one factor gives two rows: the intercept and `factor_1`. Read `factor_1.estimate` as the asset's sensitivity to the factor, and the intercept as the return that sensitivity does not explain.

### `pgquant_factor_regression_stats(asset_returns DOUBLE PRECISION[], factor_returns DOUBLE PRECISION[], n_factors INT)`
The same fit, reported as fit quality instead of coefficients.
- **Arguments:** identical to the regression above, and it must be the same specification.
- **Returns:** `TABLE(n_obs INT, r_squared DOUBLE PRECISION, adj_r_squared DOUBLE PRECISION, residual_std_error DOUBLE PRECISION)`.
- **Example:**
  ```sql
  SELECT * FROM pgquant_factor_regression_stats(
      ARRAY[0.010, -0.004, 0.007, 0.002, -0.006, 0.003]::double precision[],
      ARRAY[0.008, -0.003, 0.005, 0.001, -0.005, 0.002]::double precision[],
      1
  );
  ```
  `r_squared` is the share of variance the factors explain. `adj_r_squared` charges for the number of factors, which is the one to compare across specifications with different `K`.


### pgquant_factor_regression_hac

Accepts asset_returns, factor_returns, n_factors and max_lag, with an optional fifth argument, dates DATE[].

Returns OLS estimates with Newey-West HAC standard errors
using Bartlett kernel weights.

- The four-argument form preserves positional behavior and assumes chronological order.
- Unordered observations can produce plausible but incorrect HAC standard errors when max_lag > 0.
- The five-argument overload sorts observations by ascending date before fitting.
- Each date corresponds to one asset return and one complete factor row.
- Duplicate dates, NULL date elements and mismatched date array lengths are rejected.
- Each invocation operates on a single observation series.
- For positional inputs, use consistent ORDER BY date ordering.
- Maximum lag must be between zero and T - 1.
- Finite-sample correction: T / (T - K - 1).
- Lag zero corresponds to HC1 standard errors.
- P-values use Student-t with T - K - 1 degrees of freedom.
- Returns the same columns as conventional factor regression.
- Short alias: pgq_factor_regression_hac.

Reference: Newey and West (1987).

## Numerical behavior

Factor regression uses QR decomposition after independently scaling
the response and each factor column by powers of two. Coefficients
and standard errors are restored to their original units, while
goodness-of-fit and inference statistics are computed in normalized
coordinates. This reduces avoidable intermediate overflow and underflow.

The existing relative rank threshold of `1e-12` is retained and
applied to the normalized design matrix. Rank-deficient designs
remain unsupported, including when the response is constant.

For an exactly constant response and a full-rank design:

- The intercept equals the constant response.
- All factor coefficients and standard errors are zero.
- Both R-squared statistics are `1.0`, following pgQuant's convention.
- The residual standard error is zero.

For zero standard errors, a nonzero coefficient has a signed infinite
t-statistic and a p-value of zero. A zero coefficient has undefined
t-statistic and p-value, represented by `NaN`.

Near the lower end of the floating-point range, candidate exact fits
may be recovered when bounded exact binary arithmetic certifies every
original observation. An inconclusive certificate does not establish
an exact fit, and the normal numerical safeguards remain in effect.

Scaling improves numerical robustness but does not eliminate the
limitations of binary64 arithmetic. Extremely ill-conditioned
designs, very large differences within one column, and results near
the limits of representability may still cause loss of precision or
explicit numerical range errors. In particular, conservative range
checks may reject some regressions at subnormal scales.

The normalization and validation steps introduce additional
computational work. Their performance cost depends on the number
of observations, factors and input scales.

## Errors

`pgquant_portfolio_sort` rejects a bucket count below `1` and any non-finite characteristic value. It and the four construct functions reject a duplicate `(symbol, date)` pair in the query result with `duplicate symbol/date pair for <symbol> on <date>`, rather than letting the second row shadow the first.

The regression needs `T > K + 1`: strictly more observations than parameters, intercept included. Fewer raises an error rather than returning a fit with no residual degrees of freedom. `n_factors` below `1` is rejected, and the length of `factor_returns` must be exactly `T * K`.
