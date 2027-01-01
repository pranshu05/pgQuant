# Volatility

Volatility is the standard deviation of returns, and almost every risk number downstream is a volatility in some form. This module gives you three ways to estimate it: a plain rolling standard deviation over a window, an exponentially weighted series that reacts faster to recent moves, and a GARCH(1,1) fit that separates today's variance from its long-run level.

Use the rolling version when you want a number you can explain to someone in one sentence. Use EWMA when recent observations should count more. Use GARCH when you want the model's own view of persistence rather than a fixed decay.

All functions here also exist under the `pgq_` prefix. The `pgquant_` names are the documented ones.

## Rolling volatility

A rolling standard deviation answers "how much has this series moved over the last `window` periods". It is computed as the **sample** standard deviation, dividing by `window - 1` rather than `window`, because the window is treated as a sample of the process rather than the whole population.

Two consequences you will notice in the output:

- No rows appear until the window is full. A 50-day window over 30 days of data returns nothing at all, and the first emitted row is the 50th observation.
- The series is computed per symbol. Each symbol gets its own window, and a new symbol starts with an empty one.

### `pgquant_rolling_vol(query TEXT, window INTEGER DEFAULT 50)`
Rolling sample standard deviation of a return series.
- **Arguments:**
  - `query`: a SQL query returning `(symbol TEXT, date DATE, return_value DOUBLE PRECISION or NUMERIC)`. Returns, not prices.
  - `window`: the lookback in periods. Default `50`. Must be greater than `1`.
- **Returns:** `TABLE(symbol TEXT, date DATE, vol DOUBLE PRECISION)`, one row per date where the window is full.
- **Example:**
  ```sql
  CREATE TEMP TABLE rets AS
  SELECT * FROM pgquant_simple_returns($$SELECT symbol, date, price FROM prices$$);

  SELECT * FROM pgquant_rolling_vol(
      $$SELECT symbol, date, simple_return FROM rets$$, 5
  ) ORDER BY symbol, date;
  ```
  With ten days of prices there are nine returns per symbol, so a window of 5 produces five rows per symbol, the first stamped with the fifth return's date. Read each `vol` as "the standard deviation of the last five daily returns, as of this date", in the same units as the returns themselves.

The window is maintained with mergeable centred moments rather than a subtractive `sum(x^2) - sum(x)^2/n` update, so series with a large common level and tiny variation (prices around 1e12 that move in the fourth decimal, for instance) do not lose their variance to cancellation. Cost is O(T) time and O(window) working storage for T observations.

## EWMA volatility

An exponentially weighted moving average keeps a running variance estimate and updates it with each new return:

`var_t = lambda * var_t-1 + (1 - lambda) * r_t-1^2`

`lambda` is the decay. At `0.94`, the RiskMetrics default, a return's weight halves roughly every eleven periods, so the estimate tracks recent turbulence instead of averaging it away. Lower `lambda` reacts faster and is noisier; higher `lambda` is smoother and slower.

Both EWMA functions initialize variance with the first squared return (`r[0] * r[0]`). For a fixed lambda, appending additional returns does not change previously calculated volatility values. This makes the volatility series prefix-stable.

One consequence of that seed is worth knowing so it does not read as a bug: the first update applies `r[0]^2` again to a variance that is already `r[0]^2`, so the first two entries are always identical, `vols[0] == vols[1] == |r[0]|`. The series only starts to move on the third entry, when `r[1]^2` first enters.

### `pgquant_ewma_vol(returns DOUBLE PRECISION[], lambda DOUBLE PRECISION)`
- **Arguments:**
  - `returns`: per-period returns in date order.
  - `lambda`: the decay, strictly between `0` and `1`.
- **Returns:** `DOUBLE PRECISION[]`, one volatility per input return, same length and order.
- **Example:**
  ```sql
  SELECT round(v::numeric, 7) AS ewma_vol
  FROM unnest(pgquant_ewma_vol(ARRAY[0.01, -0.02, 0.015]::double precision[], 0.94)) AS v;
  ```
  The first entry is `0.0100000`, the square root of the initial variance `0.0001`, and the second entry repeats it for the reason above. Each subsequent entry is the volatility forecast for the corresponding return, based on previous returns. The variance is emitted before incorporating the current return. The first element uses the initial seed rather than a forecast from earlier observations.

### `pgquant_ewma_lambda_mle(returns DOUBLE PRECISION[])`
Estimates `lambda` from the data instead of guessing it.
- **Arguments:** `returns`, at least three observations.
- **Returns:** `DOUBLE PRECISION`, the `lambda` in `[0.01, 0.9999]` that maximises the Gaussian log-likelihood of the EWMA variance model.
- **Method:** Brent's method on a bounded one-dimensional search. The initial variance is the first squared return, matching `pgquant_ewma_vol`. The likelihood scores each observation against its forecast variance before incorporating that observation, matching the timing of `pgquant_ewma_vol`. If the current variance is non-positive, the likelihood uses the existing floor of `1e-12`.
- **Example:**
  ```sql
  WITH lam AS (
      SELECT symbol, pgquant_ewma_lambda_mle(array_agg(simple_return ORDER BY date)) AS l
      FROM rets GROUP BY symbol
  )
  SELECT r.symbol, round(l.l::numeric, 4) AS lambda_hat,
         pgquant_ewma_vol(array_agg(r.simple_return ORDER BY r.date), l.l) AS vols
  FROM rets r JOIN lam l USING (symbol)
  GROUP BY r.symbol, l.l ORDER BY r.symbol;
  ```
  Feeding the estimate straight back into `pgquant_ewma_vol` gives a series calibrated to the sample rather than to a convention.

## GARCH(1,1)

GARCH adds a second channel. EWMA says "variance is a weighted average of past squared returns". GARCH(1,1) says "variance pulls towards a long-run level and is also pushed by the last shock":

`var_t = omega + alpha * r_t-1^2 + beta * var_t-1`

- `omega` is the floor the variance reverts to, on its own.
- `alpha` is the reaction to the last squared return. A large `alpha` means shocks hit volatility hard.
- `beta` is persistence. `alpha + beta` close to one means volatility is slow to forget; the fit is constrained to keep `alpha + beta < 1`, so the variance is stationary.

The normal and Student-t estimators both assume a **zero conditional mean**. Given past returns, the expected next return is zero. Both functions fit the model by maximum likelihood using the returns as supplied. Each squared return enters both the likelihood and the variance update.

Welford's algorithm uses a running mean to compute the sample variance that starts the recursion. Neither estimator subtracts that mean from the returns before fitting. If you want to remove a constant drift, subtract it from each return before calling either function.

Estimation needs at least ten observations. Parameter estimates can be unstable in small samples.

### `pgquant_garch11_normal(returns DOUBLE PRECISION[])`
- **Arguments:** `returns`, at least ten observations.
- **Returns:** one row of `(omega DOUBLE PRECISION, alpha DOUBLE PRECISION, beta DOUBLE PRECISION, loglik DOUBLE PRECISION)`.
- **Example:**
  ```sql
  WITH r AS (
      SELECT symbol, array_agg(simple_return ORDER BY date) AS x
      FROM rets GROUP BY symbol
  )
  SELECT r.symbol, g.omega, g.alpha, g.beta, g.loglik
  FROM r CROSS JOIN LATERAL pgquant_garch11_normal(r.x) AS g
  ORDER BY r.symbol;
  ```
  `alpha + beta` is the persistence: at `0.97` a shock to variance has a half-life of about 23 periods, which you can read off as `ln(0.5) / ln(alpha + beta)`.

### `pgquant_garch11_t(returns DOUBLE PRECISION[])`
The same model with Student-t innovations, which lets the likelihood account for fat tails instead of treating a large move as impossible.
- **Arguments:** as above.
- **Returns:** one row of `(omega, alpha, beta, nu, loglik)`, where `nu` is the estimated degrees of freedom. Smaller `nu` means fatter tails; values below about 5 describe very jumpy series.
- **Example:**
  ```sql
  WITH r AS (
      SELECT symbol, array_agg(simple_return ORDER BY date) AS x
      FROM rets GROUP BY symbol
  )
  SELECT r.symbol, g.nu, g.loglik
  FROM r CROSS JOIN LATERAL pgquant_garch11_t(r.x) AS g
  ORDER BY r.symbol;
  ```
  Compare `loglik` between the two variants on the same data: the t version has an extra parameter, so it should score at least as high, and a large gap is evidence the tails matter.

### `pgquant_garch11_forecast(returns DOUBLE PRECISION[], horizon INTEGER DEFAULT 1)`
Fits the normal-innovation model and forecasts the conditional variance. A second form, `pgquant_garch11_forecast(omega, alpha, beta, returns, horizon)`, uses your parameters without refitting.
- **Returns:** rows of `(step, variance, volatility)`. Step `0` is the filtered variance at the end of the sample; steps `1..horizon` are forecasts, which converge to `omega / (1 - alpha - beta)`.
- **Example:**
  ```sql
  SELECT step, variance, volatility
  FROM pgquant_garch11_forecast(
      0.1, 0.2, 0.5,
      ARRAY[1,-1,1,-1,1,-1,1,-1,1,-1]::DOUBLE PRECISION[],
      3
  );
  ```
  The variance starts near `0.601` at step `0` and moves toward `0.333`.

## Errors

`pgquant_garch11_forecast` requires `horizon >= 1`, at least ten finite returns, `omega > 0`, `alpha >= 0`, `beta >= 0` and `alpha + beta < 1`.

`pgquant_rolling_vol` rejects a window of `1` or less, and rejects any `NaN` or infinite return in the query result rather than skipping the row.

`pgquant_ewma_vol` requires `lambda` strictly between `0` and `1`; `0`, `1`, `NaN` and the infinities all raise an error. An empty array returns an empty array.

`pgquant_ewma_lambda_mle` needs at least three observations. Both EWMA functions reject non-finite returns.

Both GARCH estimators need at least ten observations and reject non-finite returns. If the optimiser cannot find a valid parameter set, the function raises an error rather than returning the starting guess.
