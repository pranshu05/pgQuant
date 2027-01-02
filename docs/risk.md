# Risk

This module answers three separate questions, and it helps to keep them apart:

- **How bad can a bad day be?** Value at Risk and Expected Shortfall put a number on the tail of a return distribution.
- **How bad was the worst stretch?** Drawdown measures the fall from a peak, and how long the portfolio stayed below it.
- **Was the return worth the risk?** The ratios divide return by some measure of risk, and each one uses a different denominator.

All functions here also exist under the `pgq_` prefix. The `pgquant_` names are the documented ones.

## Reading the numbers

Two conventions apply throughout the page, and getting them wrong is the most common way to misread a risk report.

**VaR and ES are reported as positive losses.** A 95% one-day VaR of `0.023` means "on the worst 5% of days, the loss was at least 2.3%", not a gain of 2.3%. The functions negate the lower tail for you, so the sign you see is the size of the loss.

**Everything is in return units, not currency.** Multiply by the portfolio value yourself if you want money.

`confidence` is the level, not the tail: `0.95` means the 95% worst case, so the tail probability is `1 - confidence = 0.05`. It must be strictly between `0` and `1`.

## Value at Risk and Expected Shortfall

VaR is a quantile of the loss distribution: the loss that is exceeded only `1 - confidence` of the time. ES, also called Conditional VaR, is the average loss *given* that the VaR threshold was breached. ES is always at least as large as VaR, and it is the better number when the tail is fat, because it looks at the whole tail rather than a single point.

Five methods are available, and the choice is really a choice about what you believe about the distribution:

| Method | What it assumes | Use it when |
| --- | --- | --- |
| Historical | Nothing. It reads the empirical quantile | You have enough history and want no distributional assumption |
| Filtered historical simulation | EWMA volatility and empirical standardized residuals | Recent volatility differs from historical volatility |
| Gaussian | Normal returns, described by mean and standard deviation | A quick baseline, or when comparing against a vendor's number |
| Student-t | Fat tails, with degrees of freedom you choose | Daily equity returns, where the normal tail is too thin |
| Cornish-Fisher | Normal, corrected for the sample's skewness and excess kurtosis | You want the historical asymmetry without giving up a parametric form |

```sql
-- One series of daily returns, four ways.
SELECT pgquant_var_historical(r, 0.95) AS var_hist,
       pgquant_var_gaussian(avg(r), stddev_samp(r), 0.95) AS var_gauss,
       pgquant_var_t(avg(r), stddev_samp(r), 5.0, 0.95)   AS var_t,
       pgquant_var_cf(r, 0.95)                            AS var_cf
FROM (SELECT array_agg(simple_return ORDER BY date) AS r FROM rets) t;
```

The historical method uses a **nearest-rank** quantile: with `alpha = 1 - confidence` and `n` observations, it takes the `k`-th smallest return where `k = max(1, round(alpha * n))`, and the ES averages those `k` smallest returns. This is deliberately not the same as SQL's `percentile_disc` or `percentile_cont`, so a hand-check against those will disagree at the margin.

### `pgquant_var_historical(returns DOUBLE PRECISION[], confidence DOUBLE PRECISION)`
- **Arguments:** `returns`, the return series; `confidence`, strictly between `0` and `1`.
- **Returns:** `DOUBLE PRECISION`, the loss threshold as a positive number.
- **Example:**
  ```sql
  SELECT pgquant_var_historical(ARRAY[0.01, -0.02, 0.03, -0.05, 0.0]::double precision[], 0.95);
  ```
  With five returns and `alpha = 0.05`, `round(0.05 * 5) = 0`, clamped to `k = 1`, so the answer is the negative of the smallest return: `0.05`.

### `pgquant_es_historical(returns DOUBLE PRECISION[], confidence DOUBLE PRECISION)`
- **Arguments:** as above.
- **Returns:** `DOUBLE PRECISION`, the average of the `k` worst returns, as a positive number.
- **Example:**
  ```sql
  SELECT pgquant_es_historical(ARRAY[0.01, -0.02, 0.03, -0.05, 0.0]::double precision[], 0.95);
  ```

### Age-weighted historical VaR and ES

`pgquant_var_es_age_weighted(returns DOUBLE PRECISION[], confidence DOUBLE PRECISION, decay DOUBLE PRECISION DEFAULT 0.99)`

Returns a single row containing `var` and `es` in loss units.

- Returns must be ordered from oldest to newest.
- An observation of age `i` receives normalized weight
  `(1-decay)*decay^i/(1-decay^n)`.
- Decay must be greater than zero and at most one.
- Decay equal to one reproduces historical VaR and ES exactly.
- Confidence must be strictly between zero and one.
- Returns must be nonempty and finite.
- The entire boundary observation is included in the weighted ES.

Example:

    SELECT *
    FROM pgquant_var_es_age_weighted(
        ARRAY[0.01, -0.02, 0.03, -0.05, 0.02]::float8[],
        0.95,
        0.99
    );

Alias: `pgq_var_es_age_weighted`.

### Filtered historical simulation (FHS)

FHS adjusts historical returns for changing volatility using EWMA.
The implementation is deterministic and does not use bootstrap sampling.

Supply returns in chronological order, oldest first.

- Initial variance: `s_1^2 = r_1^2`.
- Standardized residual: `z_t = r_t / s_t`.
- EWMA update: `s_(t+1)^2 = lambda * s_t^2 + (1 - lambda) * r_t^2`.
- VaR: negative residual quantile multiplied by the next volatility forecast.
- ES: negative mean of the selected residual tail multiplied by the next volatility forecast.

The residuals are not demeaned: `s_t` comes from raw squared returns, the same recursion `pgquant_ewma_vol` runs, so a persistent drift stays inside `z` rather than being removed. That is the RiskMetrics choice and it matches the volatility module.

The quantile and fixed-count ES tail conventions match historical simulation.
For a nonzero initial return, as lambda approaches 1, FHS approaches historical VaR and ES computed on the returns after the first observation.

Both functions require at least two finite, non-constant returns.
Confidence and lambda must be strictly between 0 and 1.
The first standardized residual is excluded because it is an artifact
of EWMA initialization. Later observations with zero forecast volatility
are also excluded from the residual sample, but still update the EWMA variance.

Leading zero returns are supported. An error is raised if no usable
standardized residuals remain or if the calculation produces nonfinite
values. The final forecast variance must be strictly positive.

### `pgquant_var_fhs(returns DOUBLE PRECISION[], confidence DOUBLE PRECISION DEFAULT 0.95, lambda DOUBLE PRECISION DEFAULT 0.94)`

- **Returns:** `DOUBLE PRECISION`, the filtered historical loss quantile.
- **Example:**

    SELECT pgquant_var_fhs(ARRAY[0.01,-0.02,0.03,-0.05,0.02], 0.95, 0.94);

### `pgquant_es_fhs(returns DOUBLE PRECISION[], confidence DOUBLE PRECISION DEFAULT 0.95, lambda DOUBLE PRECISION DEFAULT 0.94)`

- **Returns:** `DOUBLE PRECISION`, the filtered historical expected shortfall.
- **Example:**

    SELECT pgquant_es_fhs(ARRAY[0.01,-0.02,0.03,-0.05,0.02]);

The equivalent aliases are `pgq_var_fhs` and `pgq_es_fhs`.

### `pgquant_var_gaussian(mean DOUBLE PRECISION, stddev DOUBLE PRECISION, confidence DOUBLE PRECISION)`
- **Arguments:** the series `mean` and `stddev`, and `confidence`. The standard deviation must be strictly positive.
- **Returns:** `DOUBLE PRECISION`, `-(mean + z_alpha * stddev)` where `z_alpha` is the `1 - confidence` quantile of the standard normal.
- **Example:**
  ```sql
  SELECT pgquant_var_gaussian(0.0005, 0.012, 0.95);
  ```

### `pgquant_es_gaussian(mean DOUBLE PRECISION, stddev DOUBLE PRECISION, confidence DOUBLE PRECISION)`
- **Arguments:** as above.
- **Returns:** `DOUBLE PRECISION`, `-mean + stddev * phi(z_alpha) / alpha`, where `phi` is the standard normal density.
- **Example:**
  ```sql
  SELECT pgquant_es_gaussian(0.0005, 0.012, 0.95);
  ```

### `pgquant_portfolio_var_es(weights DOUBLE PRECISION[], cov_matrix DOUBLE PRECISION[], confidence DOUBLE PRECISION DEFAULT 0.95, mean_returns DOUBLE PRECISION[] DEFAULT NULL)`
The Gaussian VaR and ES of a portfolio, straight from its weights and a covariance matrix. With `mu_p = w'mu` and `sigma_p = sqrt(w' Sigma w)`, the results are those of `pgquant_var_gaussian(mu_p, sigma_p, confidence)` and `pgquant_es_gaussian(mu_p, sigma_p, confidence)`.
- **Arguments:** `weights`, one per asset; `cov_matrix`, the flat `N x N` matrix in the same asset order, as returned by `pgquant_sample_cov_matrix`; `confidence`, default `0.95`; `mean_returns`, one mean per asset, where `NULL` (the default) means zero.
- **Returns:** `TABLE(portfolio_mean DOUBLE PRECISION, portfolio_volatility DOUBLE PRECISION, var DOUBLE PRECISION, es DOUBLE PRECISION)`, one row.
- **Example:**
  ```sql
  SELECT * FROM pgquant_portfolio_var_es(ARRAY[0.6, 0.4], ARRAY[0.04, 0.015, 0.015, 0.09]);
  ```
  This gives a volatility of about `0.190`, a VaR of `0.312` and an ES of `0.391`.

  The weights don't have to sum to `1`, unlike in `pgquant_risk_decomposition`, so long-short books work. Positions in currency work too, and then all four columns are in currency. The horizon is that of the covariance matrix: daily covariances give a one-day VaR. A `NULL` weights array or a `NULL` covariance matrix raises an error naming the argument, as does a matrix that is asymmetric beyond rounding or a portfolio variance that is not positive.

### `pgquant_mc_portfolio_var_es(weights, cov_matrix, confidence DEFAULT 0.95, dof DEFAULT 5, paths DEFAULT 10000, seed DEFAULT 42)`

Estimate loss VaR and expected shortfall for a zero-mean linear portfolio with heavy-tailed shocks. The alias is `pgq_mc_portfolio_var_es`.

```sql
SELECT * FROM pgquant_mc_portfolio_var_es(
    ARRAY[0.6, 0.4], ARRAY[0.04, 0.015, 0.015, 0.09],
    0.99, 5.0, 100000, 42
);
```

Supply a nonempty array of finite weights and a flattened, symmetric, positive definite covariance matrix in the same asset order. For N weights, supply N² finite entries. Confidence must be strictly between 0 and 1, degrees of freedom (`dof`) must be finite and greater than 2, and `paths` must be at least 1,000.

Each path draws independent Student-t shocks, scales them by `sqrt((dof - 2) / dof)` for unit variance, then applies the Cholesky factor of the covariance matrix. As degrees of freedom increase, the portfolio approaches the Gaussian model in `pgquant_portfolio_var_es`.

The single output row contains `var`, `es` and `paths_used`. As in historical VaR, take the worst `max(1, round((1 - confidence) * paths))` losses. VaR is the smallest loss in that tail and ES is its mean, so ES is at least VaR by construction. Repeating the inputs and seed reproduces the same estimates. At 99% confidence, 100,000 paths give 1,000 tail observations. Monte Carlo error falls roughly as `1/sqrt(paths)`, so quadrupling the path count roughly halves the error.

### `pgquant_es_decomposition(query TEXT, weights DOUBLE PRECISION[], confidence DOUBLE PRECISION DEFAULT 0.975)`
Which position contributes how much to the portfolio's historical ES.

- **Arguments:** `query`, returning `(symbol, date, simple_return)`; `weights`, one per symbol in alphabetical order, which don't have to sum to `1`; `confidence`, strictly between `0` and `1`.
- **Returns:** `TABLE(asset_index INTEGER, weight DOUBLE PRECISION, marginal_es DOUBLE PRECISION, component_es DOUBLE PRECISION, pct_es DOUBLE PRECISION, portfolio_es DOUBLE PRECISION)`, one row per symbol. `asset_index` starts at `1`.
- **Tail:** with `T` dates, the `k = max(1, round((1 - confidence) * T))` dates with the lowest portfolio return, the same count as `pgquant_es_historical`. Of two equal portfolio returns, the earlier date is taken first.
- **Columns:** `marginal_es` is minus the asset's mean return on those dates, `component_es = weight * marginal_es`, and `pct_es = component_es / portfolio_es` (`NULL` when `portfolio_es` is zero). A hedge can have a negative component.
- **Euler identity:** the `component_es` values sum to `portfolio_es`.
- **Missing dates:** only dates that every symbol has are used, as in `pgquant_portfolio_returns`. At least two are needed.
- **Example:**
  ```sql
  SELECT * FROM pgquant_es_decomposition(
      $$SELECT symbol, date, simple_return FROM rets$$,
      ARRAY[0.6, 0.4],
      0.975
  );
  ```

`marginal_es` is the asset's mean return conditional on the portfolio being in its tail. It is the same as the Gaussian derivative of ES with respect to the weight only when returns are elliptically distributed.

Alias: `pgq_es_decomposition`.

### `pgquant_var_t(mean DOUBLE PRECISION, stddev DOUBLE PRECISION, dof DOUBLE PRECISION, confidence DOUBLE PRECISION)`
Computes the Student-t Value at Risk using the inverse cumulative distribution function.
- **Arguments:**
  - `mean`: Finite location parameter of the Student-t distribution.
  - `stddev`: Positive, finite scale parameter of the Student-t distribution.
  - `dof`: Finite degrees of freedom strictly greater than 0. The error for invalid values is `Degrees of freedom must be strictly positive and finite`.
  - `confidence`: Confidence level (e.g., 0.95).
- **Returns:** `DOUBLE PRECISION` — the negated return quantile at probability `1 - confidence`.
- **Example:**
  ```sql
  SELECT pgquant_var_t(0.0005, 0.012, 5.0, 0.95);
  ```

### `pgquant_es_t(mean DOUBLE PRECISION, stddev DOUBLE PRECISION, dof DOUBLE PRECISION, confidence DOUBLE PRECISION)`
Computes the Student-t Expected Shortfall, the expected loss in the lower tail beyond the Student-t VaR threshold.
- **Arguments:**
  - `mean`: Finite location parameter of the Student-t distribution.
  - `stddev`: Positive, finite scale parameter of the Student-t distribution.
  - `dof`: Finite degrees of freedom strictly greater than 1. The error for invalid values is `Degrees of freedom must be > 1 for Expected Shortfall to be defined`.
  - `confidence`: Confidence level (e.g., 0.95).
- **Returns:** `DOUBLE PRECISION` — the negated conditional mean of returns in the lower tail.
- **Example:**
  ```sql
  SELECT pgquant_es_t(0.0005, 0.012, 5.0, 0.95);
  ```

### `pgquant_var_cf(returns DOUBLE PRECISION[], confidence DOUBLE PRECISION)`
The Cornish-Fisher expansion adjusts the normal quantile using the sample skewness and excess kurtosis, so a series with a fat left tail gets a wider quantile than the Gaussian method would give it.
- **Arguments:** `returns`, at least four observations; `confidence`.
- **Returns:** `DOUBLE PRECISION`, the loss threshold.
- **Example:**
  ```sql
  SELECT pgquant_var_cf(ARRAY[0.01, -0.02, 0.03, -0.05, 0.0, 0.02]::double precision[], 0.95);
  ```
  The expansion is only monotonic for some combinations of skewness and kurtosis. The function requires the fitted quantile curve to be increasing from the median out to the requested quantile, and the expected shortfall that comes off the same curve to be at least the VaR. The function raises distinct errors for these two conditions: one when the fitted curve is not monotone between the median and the requested quantile, and another when the expected shortfall falls below its VaR. Beyond the requested quantile the curve enters only through the ES, which is the exact integral of the same polynomial, so the ES is the one that checks the rest of the tail.

### `pgquant_es_cf(returns DOUBLE PRECISION[], confidence DOUBLE PRECISION)`
- **Arguments:** as above.
- **Returns:** `DOUBLE PRECISION`, the expected shortfall on the same Cornish-Fisher quantile curve, so the ES and the VaR stay consistent with each other.
- **Example:**
  ```sql
  SELECT pgquant_es_cf(ARRAY[0.01, -0.02, 0.03, -0.05, 0.0, 0.02]::double precision[], 0.95);
  ```

## Extreme value theory: peaks over threshold

The peaks-over-threshold method models losses beyond a positive
threshold using a generalized Pareto distribution (GPD). Unlike
historical VaR and ES, it extrapolates the fitted tail beyond the
empirical quantiles.

### `pgquant_evt_tail(returns DOUBLE PRECISION[], threshold DOUBLE PRECISION, confidence DOUBLE PRECISION DEFAULT 0.99)`

Alias: `pgq_evt_tail`.

The function converts returns to losses (`L = -r`) and retains strict
exceedances `y = L - threshold` where `L > threshold`.

The GPD scale (`sigma`) and shape (`xi`) are fitted using the
Hosking-Wallis probability-weighted moments (PWM) estimator.
The fit is deterministic and non-iterative.

For sorted exceedances, the survival-weighted sample moments are:

- `a0 = mean(y)`
- `a1 = mean(y_i * (m - i) / (m - 1))`, using one-based ranks
  `i = 1, ..., m` for `m` exceedances.

The fitted parameters are:

- `sigma = 2 * a0 * a1 / (a0 - 2 * a1)`
- `xi = 1 - 2 * a1 / (a0 - 2 * a1)`

The function returns one row:

| Column | Type | Description |
| --- | --- | --- |
| `threshold` | DOUBLE PRECISION | Input loss threshold |
| `n_exceedances` | INTEGER | Number of losses strictly above the threshold |
| `sigma` | DOUBLE PRECISION | Fitted GPD scale |
| `xi` | DOUBLE PRECISION | Fitted GPD shape |
| `var` | DOUBLE PRECISION | Tail value at risk |
| `es` | DOUBLE PRECISION | Tail expected shortfall, or NULL |

With `p = n_exceedances / n` and confidence `q`, the extrapolated
VaR is:

- `VaR = threshold + (sigma / xi) * ((p / (1 - q))^xi - 1)`
  when `xi != 0`.
- `VaR = threshold + sigma * ln(p / (1 - q))` when `xi = 0`.

For `xi < 1`, expected shortfall is:

`ES = (VaR + sigma - xi * threshold) / (1 - xi)`.

ES is returned as NULL when `xi >= 1`, because the fitted distribution
has no finite mean. Standard PWM on positive, non-degenerate
exceedances produces `xi < 1` in exact arithmetic. A fitted shape near
one is at the boundary of what this estimator can reliably fit.
The NULL-ES branch is a defensive safeguard in tail extrapolation,
not a claim that PWM can consistently estimate shapes above one.

Near-constant exceedances can make the moment denominator numerically
degenerate and are rejected instead of returning unreliable parameters.

**Validation:**

- At least 20 finite returns are required.
- The threshold must be positive and finite.
- At least 10 strict exceedances are required.
- Confidence must be strictly between zero and one.
- Confidence must exceed `1 - n_exceedances / n`.
- Degenerate fits and non-finite computed results raise errors.

**Example:**

```sql
SELECT *
FROM pgquant_evt_tail(
    ARRAY(
        SELECT -i::float8 / 1000.0
        FROM generate_series(1, 40) AS g(i)
        ORDER BY i
    ),
    0.02,
    0.99
);
```

### Comparison with historical risk estimation

A deterministic regression fixture contains 10,000 observations:
8,000 zero returns and 2,000 losses generated from GPD exceedances
with threshold 0.02, scale 0.02 and shape 0.5.

At 99% confidence:

| Estimator | VaR | ES |
| --- | ---: | ---: |
| Historical | 0.149748 | 0.283320 |
| EVT | 0.147954 | 0.291684 |

These are reproducible results from a synthetic fixture, not a
guarantee that EVT always produces larger risk estimates.

Reference: Hosking, J. R. M. and Wallis, J. R. (1987),
*Parameter and Quantile Estimation for the Generalized Pareto Distribution*.

## Rolling VaR and ES

A single VaR describes one sample. A rolling series shows how the estimate moved, using the historical method over a window.

The window convention is the same as `pgquant_rolling_vol`: one row per observation from the `window`-th onward, with the window ending at that row's date, and the values identical to what `pgquant_var_historical` and `pgquant_es_historical` would return on that window.

Each output row's `date` identifies the last observation included in the rolling window. For an out-of-sample backtest, compare its VaR with the next available observation's return for the same symbol, not the return at the window's ending date.

### `pgquant_rolling_var_es(query TEXT, window INTEGER DEFAULT 250, confidence DOUBLE PRECISION DEFAULT 0.95)`
- **Arguments:** `query`, returning `(symbol TEXT, date DATE, return DOUBLE PRECISION or NUMERIC)`; `window`, greater than `1`, default `250` (about a trading year); `confidence`, default `0.95`.
- **Returns:** `TABLE(symbol TEXT, date DATE, var DOUBLE PRECISION, es DOUBLE PRECISION)`.
- **Example:**
  ```sql
  SELECT * FROM pgquant_rolling_var_es(
      $$SELECT symbol, date, simple_return FROM rets$$, 60, 0.95
  ) ORDER BY symbol, date;
  ```
  Symbols with fewer than `window` observations produce no rows at all.

## Rolling Sharpe ratio

### `pgquant_rolling_sharpe(query TEXT, window INTEGER DEFAULT 250, risk_free DOUBLE PRECISION DEFAULT 0.0, periods_per_year INTEGER DEFAULT 252)`

Computes the annualized Sharpe ratio over a rolling window for each symbol.

```sql
SELECT *
FROM pgquant_rolling_sharpe(
    $$SELECT symbol, date, simple_return FROM rets$$,
    250, 0.0, 252
)
ORDER BY symbol, date;
```

Returns `(symbol TEXT, date DATE, sharpe DOUBLE PRECISION)`.

Each rolling value uses the same mathematical definition as the scalar
`pgquant_sharpe` function applied to the corresponding window.

Windows of up to 32 observations retain the scalar implementation for exact
floating-point compatibility. Larger windows reuse the rolling volatility
centered-moment accumulator and may differ slightly due to floating-point
rounding.

The rolling computation takes O(T) time for T observations and O(window)
working storage, excluding the output and SQL sorting costs.

In a local release-mode benchmark with 50,000 observations and a window
of 1,000, computation time decreased from approximately 351 ms to 1.1 ms
(317x faster). Actual performance depends on hardware and input data.

`risk_free` is a per-period rate on the same scale as the returns, as in `pgquant_sharpe`, not an annual rate. Passing an annual `0.05` with daily returns gives a Sharpe about `sqrt(252)` too small, with no error.

- Windows end at the output date, inclusive.
- Results begin at the window-th observation.
- Symbols with insufficient observations produce no rows.
- Window size must be greater than one.
- Periods per year must be positive.
- Negative finite risk-free rates are accepted.
- Non-finite returns and duplicate symbol/date pairs are rejected.
- A constant-return window aborts the entire query with the scalar zero-standard-deviation error.

Alias: `pgq_rolling_sharpe`.

## Backtesting a VaR model

A VaR number is a forecast, and forecasts can be checked. The exception rate should be about `1 - confidence`: at 95%, roughly one day in twenty should breach the forecast.

Two things can go wrong, and they need separate tests. The rate can be wrong (too many or too few exceptions), or the exceptions can be clustered (the model misses every crisis in a row, then behaves for a year). Kupiec's test checks the rate, Christoffersen's checks independence, and conditional coverage tests both together.

An **exception** is `returns[i] < -var_forecast[i]`, so `var_forecast` is a positive loss magnitude, exactly what the VaR functions return.

### `pgquant_var_backtest(returns DOUBLE PRECISION[], var_forecast DOUBLE PRECISION[], confidence DOUBLE PRECISION)`
- **Arguments:** `returns` and `var_forecast`, aligned one-to-one and of equal length; `confidence`, the level the forecast was made at.
- **Returns:** `TABLE(n_obs INT, n_exceptions INT, exception_rate DOUBLE PRECISION, expected_rate DOUBLE PRECISION, lr_uc DOUBLE PRECISION, p_uc DOUBLE PRECISION, lr_ind DOUBLE PRECISION, p_ind DOUBLE PRECISION, lr_cc DOUBLE PRECISION, p_cc DOUBLE PRECISION)`.
- **Example:**
  ```sql
  WITH bt AS (
      SELECT * FROM pgquant_rolling_var_es(
          $$SELECT symbol, date, simple_return FROM rets$$, 60, 0.95
      )
  ),
  next_returns AS (
      SELECT symbol, date,
             lead(simple_return) OVER (
                 PARTITION BY symbol ORDER BY date
             ) AS next_return
      FROM rets
  ),
  aligned AS (
      SELECT bt.date, r.next_return, bt.var
      FROM bt
      JOIN next_returns r
        ON r.symbol = bt.symbol AND r.date = bt.date
      WHERE bt.symbol = 'ALFA'
        AND r.next_return IS NOT NULL
  )
  SELECT * FROM pgquant_var_backtest(
      (SELECT array_agg(next_return ORDER BY date) FROM aligned),
      (SELECT array_agg(var ORDER BY date) FROM aligned),
      0.95
  );
  ```
  This example assumes one non-null return per symbol and date, more than 60 observations for `ALFA`, and positive VaR forecasts. The `lead` function selects the next observation even across weekends and holidays. Both arrays use the same aligned rows in the same order.

  For `N` observations and a window of length `W`, the rolling function produces `N - W + 1` estimates when `N >= W`. The final estimate has no subsequent observed return, leaving `N - W` out-of-sample pairs when `N > W`.

  A small `p_uc` says the exception rate is wrong, a small `p_ind` says the exceptions are clustered, and a small `p_cc` says one or both. The statistics are likelihood ratios, so they are compared to a chi-squared distribution, not to a ratio.

Some statistics are genuinely undefined and come back `NULL` rather than as an error: `lr_uc` needs at least one exception and at least one non-exception, `lr_ind` additionally needs a transition out of an exception state, and `lr_cc` is `NULL` whenever either part is.

## Backtesting Expected Shortfall

### `pgquant_es_backtest(returns DOUBLE PRECISION[], var_forecast DOUBLE PRECISION[], es_forecast DOUBLE PRECISION[], confidence DOUBLE PRECISION)`

VaR coverage counts exceptions. Expected Shortfall (ES) also asks how large the losses were on those days. Pair each signed return with the positive VaR and ES forecasts made for that period. All three arrays must be nonempty, equally long and finite. Each ES must be at least its VaR, and confidence must lie strictly between 0 and 1.

```sql
SELECT * FROM pgquant_es_backtest(
    ARRAY[-0.04, -0.02, -0.06]::float8[],
    ARRAY[ 0.01,  0.02,  0.03]::float8[],
    ARRAY[ 0.02,  0.02,  0.04]::float8[],
    0.5
);
```

The confidence is 0.5 in that example only to keep the arithmetic small; real backtests use 0.95 or 0.99.

An exception occurs when `return < -VaR`. Set `L = -return / ES` on exceptions and zero otherwise. With T periods and alpha = 1 − confidence, the single output row reports:

- `n_exceptions` counts the exceptions. Equality with the threshold does not count.
- `z1 = 1 - sum(L) / n_exceptions` measures severity conditional on a breach. It is NULL without exceptions, and with a single exception it collapses to that one day's loss ratio, so it says nothing about the tail as a whole.
- `z2 = 1 - mean(L) / alpha` reflects both frequency and severity. It equals 1 without exceptions.
- `p_value_z2` tests for underestimated risk in the lower tail of Z2.

Here the loss ratios are 2, 0 and 1.5. The two exceptions give Z1 = −0.75 and Z2 = −4/3. Both statistics target zero under correct forecasts. Negative values indicate worse tail losses than predicted.

The statistics follow [Acerbi and Szekely (2014), equations (4) and (6)](https://www.msci.com/documents/10199/22aa9922-f874-4060-b77a-0f0e267a489b). The point forecasts do not specify a distribution to simulate. We approximate the one-sided p-value using the standard normal CDF at `(alpha - mean(L)) * sqrt(T) / sample_sd(L)`, including zeros. This assumes independent observations with finite variance and enough exceptions for a normal approximation. Sparse or clustered exceptions can make it unreliable, especially in a tiny example like this one. The p-value is NULL for a single observation or a zero or nonfinite sample variance.

## Drawdown

A drawdown is the fall from a running peak: `1 - W_t / peak_t`, where `W` is a wealth index built from the returns and `peak` is its highest value so far. The maximum drawdown is the worst such fall, and it is the number people quote when they ask "how bad did this get".

```sql
SELECT pgquant_max_drawdown(ARRAY[0.10, -0.20, 0.10, 0.25, -0.10]::double precision[]);
-- 0.2: wealth went 1.1 -> 0.88, a fall of 20% from the peak
```

### `pgquant_max_drawdown(returns DOUBLE PRECISION[])`
- **Arguments:** `returns`, a simple-return series. Values below `-1.0` are rejected, since a loss larger than everything is not possible.
- **Returns:** `DOUBLE PRECISION`, the depth of the worst peak-to-trough fall, between `0` and `1`.
- **Example:** above.

### `pgquant_drawdown_stats(returns DOUBLE PRECISION[])`
The depth on its own does not say whether the drawdown recovered, how long it lasted, or how much of the sample was spent below a previous high. This function reports all of it in one row, using the same wealth index and running peak as `pgquant_max_drawdown`, so `max_drawdown` always agrees with the function above.

Indices are 1-based positions in the return series. The starting wealth `W_0` sits before the first return, so a drawdown that begins there reports `peak_index = 0`.

- **Arguments:** same as `pgquant_max_drawdown`.
- **Returns:** one row.
  - `max_drawdown DOUBLE PRECISION`: the same value as `pgquant_max_drawdown`.
  - `peak_index INTEGER`: the peak before the worst drawdown, `0` if that peak is `W_0`. If the path is flat at the peak, this is the last period there.
  - `trough_index INTEGER`: the lowest point of the worst drawdown; the first one if several are equally deep.
  - `recovery_index INTEGER`: where wealth first regains that peak, `NULL` if it never does.
  - `max_drawdown_duration INTEGER`: the longest peak-to-recovery span in periods, over every drawdown rather than only the worst; a drawdown that never recovers counts to the end of the series.
  - `time_underwater DOUBLE PRECISION`: the fraction of periods ending below a previous peak.
- **Example:**
  ```sql
  SELECT * FROM pgquant_drawdown_stats(
      ARRAY[0.10, -0.20, 0.10, 0.25, -0.10]::double precision[]
  );
  -- max_drawdown 0.2, peak_index 1, trough_index 2, recovery_index 4,
  -- max_drawdown_duration 3, time_underwater 0.6
  ```
  Read that as: wealth peaked after the first return, fell 20% to the second, recovered by the fourth, and was underwater for three of the five periods.

When the path never falls below a peak, the three indices are `NULL` and the other columns are `0`.

Wealth within a relative `1e-12` of the peak counts as recovered, so floating-point rounding cannot decide whether a series recovered at all. The same tolerance decides which of two equally deep drawdowns is reported, keeping the first. `max_drawdown` itself is not rounded, so a fall smaller than the tolerance still shows up there, with `NULL` indices.

## Performance ratios

Each ratio divides return by a different measure of risk. They are not interchangeable, and a portfolio can look good on one and bad on another.

The risk-free rate here is **per period**, on the same scale as the returns: for daily data, a daily rate, not an annual one. `periods_per_year` (252 for daily equity data) annualizes the result.

```sql
SELECT round(pgquant_sharpe(r, 0.0, 252)::numeric, 3)  AS sharpe,
       round(pgquant_sortino(r, 0.0, 252)::numeric, 3) AS sortino,
       round(pgquant_calmar(r, 252)::numeric, 3)       AS calmar
FROM (SELECT array_agg(simple_return ORDER BY date) AS r FROM rets) t;
```

### `pgquant_probabilistic_sharpe(returns DOUBLE PRECISION[], benchmark_sharpe DOUBLE PRECISION DEFAULT 0.0)`

Estimates the probability that the true Sharpe ratio exceeds a specified
benchmark, accounting for sample size, skewness, and raw kurtosis.

Reference: Bailey and Lopez de Prado (2012),
*The Sharpe Ratio Efficient Frontier*.

The formula is:

`PSR = Phi((SR - benchmark) * sqrt(n - 1) / sqrt(1 - skewness * SR + (kurtosis - 1) * SR^2 / 4))`

Both Sharpe ratios are per-period, without annualization.
Sharpe uses sample standard deviation, while skewness and raw kurtosis
use standardized central moments. The risk-free rate is zero.

The result is a probability between 0 and 1.

```sql
SELECT pgquant_probabilistic_sharpe(
    ARRAY[0.02, -0.01, 0.03, 0.0]::DOUBLE PRECISION[],
    0.0
);
-- Approximately 0.8253967984
```

For the same Sharpe ratio above the benchmark, a larger sample
provides stronger statistical evidence.

The function rejects fewer than two observations, non-finite inputs,
zero standard deviation, and non-finite or nonpositive denominator terms.
Denominators indistinguishable from zero within floating-point rounding
tolerance are also rejected.

Alias: `pgq_probabilistic_sharpe`.

### `pgquant_sharpe(returns DOUBLE PRECISION[], risk_free DOUBLE PRECISION, periods_per_year INTEGER)`
- **Arguments:** `returns`; `risk_free`, per period; `periods_per_year`.
- **Returns:** `DOUBLE PRECISION`, `(mean(r) - risk_free) / stddev_samp(r) * sqrt(periods_per_year)`. The standard deviation is the sample one (`n - 1`), the same as PostgreSQL's `stddev_samp`.
- **Example:** above. A constant series has exactly zero dispersion and raises an error rather than returning infinity.

### `pgquant_sortino(returns DOUBLE PRECISION[], risk_free DOUBLE PRECISION, periods_per_year INTEGER)`
- **Arguments:** as above.
- **Returns:** `DOUBLE PRECISION`, `(mean(r) - risk_free) / downside_dev * sqrt(periods_per_year)`, where `downside_dev = sqrt(mean(min(r - risk_free, 0)^2))` averaged over **all** observations, not just the negative ones.
- **Example:** above. If no return falls below the risk-free rate the ratio is undefined and raises an error.

### `pgquant_calmar(returns DOUBLE PRECISION[], periods_per_year INTEGER)`
- **Arguments:** `returns`; `periods_per_year`. There is no risk-free parameter: the numerator is the total return, not an excess return.
- **Returns:** `DOUBLE PRECISION`, the annualized geometric return `W_n^(periods_per_year / n) - 1` divided by the maximum drawdown of the same wealth index.
- **Example:** above. A series with no drawdown makes the ratio infinite, so it raises an error instead.

### `pgquant_alpha(asset_returns DOUBLE PRECISION[], benchmark_returns DOUBLE PRECISION[])`
- **Arguments:** two equal-length arrays aligned one-to-one by date; the benchmark must have non-zero variance.
- **Returns:** `DOUBLE PRECISION`, the per-period regression intercept `mean(asset) - beta * mean(benchmark)`.
- **Example:**
  ```sql
  SELECT pgquant_alpha(
      ARRAY[0.012, -0.003, 0.008]::double precision[],
      ARRAY[0.010, -0.002, 0.006]::double precision[]
  );
  ```
  This is Jensen's alpha only when both series are already excess returns over the risk-free rate. On raw returns it is just the intercept of a regression on the benchmark.


### `pgquant_rolling_beta(query TEXT, benchmark TEXT, window INTEGER)`
- **Arguments:** A SQL query returning `symbol`, `date`, and `return` columns; the benchmark symbol; and the rolling window size (must be greater than 1).
- **Returns:** A set of rows containing `symbol`, `date`, and `beta`. Each beta is calculated over a rolling window of aligned dates ending at the returned date.
- **Behavior:** Only complete windows are returned. Dates are aligned across symbols before calculating beta. The benchmark's own row is excluded from the output. The window counts observations, not calendar days. The benchmark must have non-zero variance in every window; otherwise, the entire call returns an error.
- **Example:**
  ```sql
  SELECT *
  FROM pgquant_rolling_beta(
      'SELECT symbol, date, return FROM daily_returns',
      'SPY',
      30
  );
  ```

### `pgquant_beta(asset_returns DOUBLE PRECISION[], benchmark_returns DOUBLE PRECISION[])`
- **Arguments:** as above.
- **Returns:** `DOUBLE PRECISION`, `cov(asset, benchmark) / var(benchmark)`, the ordinary least-squares slope.
- **Example:**
  ```sql
  SELECT pgquant_beta(
      ARRAY[0.012, -0.003, 0.008]::double precision[],
      ARRAY[0.010, -0.002, 0.006]::double precision[]
  );
  ```
  A beta of `1.2` means the asset has historically moved 1.2% for each 1% the benchmark moved.

### `pgquant_tracking_error(asset_returns DOUBLE PRECISION[], benchmark_returns DOUBLE PRECISION[], periods_per_year INTEGER DEFAULT 252)`
- **Arguments:** the two aligned series and the annualization factor.
- **Returns:** `DOUBLE PRECISION`, `stddev_samp(asset - benchmark) * sqrt(periods_per_year)`.
- **Example:**
  ```sql
  SELECT pgquant_tracking_error(
      ARRAY[0.012, -0.003, 0.008]::double precision[],
      ARRAY[0.010, -0.002, 0.006]::double precision[]
  );
  ```
  This is the volatility of the active return, so it measures how far the portfolio's returns wander from the benchmark's, in either direction.

### `pgquant_information_ratio(asset_returns DOUBLE PRECISION[], benchmark_returns DOUBLE PRECISION[], periods_per_year INTEGER DEFAULT 252)`
- **Arguments:** as above.
- **Returns:** `DOUBLE PRECISION`, `mean(asset - benchmark) / stddev_samp(asset - benchmark) * sqrt(periods_per_year)`: the active return per unit of tracking error.
- **Example:**
  ```sql
  SELECT pgquant_information_ratio(
      ARRAY[0.012, -0.003, 0.008]::double precision[],
      ARRAY[0.010, -0.002, 0.006]::double precision[]
  );
  ```
  Tracking error alone says how much the portfolio deviates; the information ratio says whether the deviation paid.

### Kelly fraction

`pgquant_kelly_fraction(returns, risk_free = 0)` returns one row with
`full_kelly` and `half_kelly`, the growth-optimal fraction of capital for a
per-period return series:

```sql
SELECT round(full_kelly::numeric, 4) AS full_kelly,
       round(half_kelly::numeric, 4) AS half_kelly
FROM pgquant_kelly_fraction(ARRAY[0.21, 0.01, -0.19]::float8[], 0.0);
-- full_kelly | half_kelly
--     0.2500 |     0.1250
```

The unrounded values print as `0.2500000000000002` and `0.1250000000000001`,
because the mean carries rounding dust; the figures are exact only up to that.

`full_kelly = (mean(returns) - risk_free) / var_samp(returns)`, using sample
variance with an `n - 1` denominator to match `pgquant_sharpe`, and
`half_kelly = full_kelly / 2`. The fraction is per-period: a daily series
gives a daily fraction, which must be annualised by the caller before
comparing it with annual figures.

A negative excess mean gives a negative fraction, meaning the growth-optimal
position is short; it is not floored at zero. Small variance can give a
fraction above 1, which implies leverage and the drawdown that comes with it,
so treat large values as a warning rather than a target. Fewer than two
returns, non-finite input, or zero variance raise an error.
### `pgquant_variance_ratio(returns DOUBLE PRECISION[], q INTEGER[] DEFAULT ARRAY[2, 4, 8, 16], robust BOOLEAN DEFAULT true)`
- **Returns:** Table of `(q, vr, z_stat, p_value)` for Lo & MacKinlay (1988) variance ratio tests.
- **When to use `robust`:** Use `robust = true` (default) for daily equity returns or series with volatility clustering; use `robust = false` for homoskedastic / i.i.d. returns.
- **Interpretation:** `vr < 1` indicates mean reversion, `vr > 1` indicates momentum, and `vr ≈ 1` matches a random walk.


## Errors

`confidence` must be strictly between `0` and `1` everywhere it appears. The parametric VaR and ES functions also require a strictly positive, finite standard deviation, and the Student-t versions a strictly positive `dof`; a constant series has no Gaussian or t VaR to report.

Return arrays must be non-empty and finite. `pgquant_max_drawdown`, `pgquant_drawdown_stats` and `pgquant_calmar` additionally reject returns below `-1.0`, because the wealth index would otherwise go negative.

The ratios need at least two observations, and a positive `periods_per_year`. Each raises an error when its denominator vanishes: zero standard deviation for Sharpe, no shortfall for Sortino, no drawdown for Calmar, zero benchmark variance for beta and alpha.

`pgquant_rolling_var_es` rejects a duplicate `(symbol, date)` pair in its query result with `pgquant_rolling_var_es: duplicate symbol/date pair for <symbol> on <date>` rather than letting the second row shadow the first. The name in that message is the canonical one, so a caller who used the `pgq_` alias sees it too.

`pgquant_var_backtest` needs two arrays of equal length, and returns `NULL` for the statistics that are undefined rather than raising an error, since "no exceptions at all" is a result rather than a mistake.


## Rolling skewness and excess kurtosis

### `pgquant_rolling_moments(query TEXT, window INTEGER DEFAULT 250)`

Computes population skewness and excess kurtosis over complete
rolling windows for each symbol.

The query must return symbol, date and simple return.

    SELECT *
    FROM pgquant_rolling_moments(
        'SELECT symbol, date, simple_return FROM daily_returns',
        250
    )
    ORDER BY symbol, date;

Returns symbol, date, skew and excess_kurtosis.

- Skewness is m3 / m2^(3/2).
- Excess kurtosis is m4 / m2^2 - 3.
- Central moments use the population 1/n convention,
  matching pgquant_jarque_bera without sample bias correction.
- The minimum window size is four.
- Only complete windows are returned.
- Each output date is the final observation in its window.
- Constant windows return NULL for both moments.
- Duplicate symbol/date pairs and non-finite returns are rejected.
- Computation takes O(T * window) time.

Alias: `pgq_rolling_moments`.

## Jarque-Bera Normality Test

`pgquant_jarque_bera(returns)` tests whether an iid return
series is consistent with normality based on skewness
and excess kurtosis.

Alias: `pgq_jarque_bera(returns)`.

```sql
SELECT *
FROM pgquant_jarque_bera(
    ARRAY[0.01, -0.02, 0.03, -0.05,
          0.02, 0.0, 0.01, -0.01]::float8[]
);
```

The function returns one row containing:

| Column | Description |
| --- | --- |
| `statistic` | Jarque-Bera test statistic |
| `p_value` | Asymptotic chi-squared upper-tail probability |
| `skewness` | Population-moment skewness |
| `excess_kurtosis` | Population-moment kurtosis minus three |

The statistic is calculated as:

`JB = (n / 6) * (S^2 + K^2 / 4)`

where `S` is skewness, `K` is excess kurtosis, and
`n` is the number of observations.

The p-value is computed as `exp(-JB / 2)`, using the
chi-squared distribution with two degrees of freedom.

### Validation and interpretation

- At least four observations are required.
- NaN and infinite returns are rejected.
- Standard deviation must be strictly positive and finite.
- A p-value below 0.05 indicates rejection of normality
  at the 5% significance level.
- A large p-value does not establish normality.
- The p-value is asymptotic and may be unreliable for
  small samples.
- The test assumes independent and identically distributed
  observations.
- Very large statistics may produce a p-value of zero
  due to floating-point underflow.

## Augmented Dickey-Fuller test for stationarity

Regressing one series on another assumes that both are stationary. Two series that only trend together give a high R-squared and a large t-statistic that mean nothing. This test checks a series before you rely on such a regression.

### `pgquant_adf_test(series DOUBLE PRECISION[], lags INTEGER DEFAULT 0)`

Alias: `pgq_adf_test`.

- **Arguments:** `series`, the levels to test in time order; `lags`, the number of lagged differences in the regression. Zero gives the plain Dickey-Fuller test. More lags absorb autocorrelation in the changes.
- **Returns:** `TABLE(statistic DOUBLE PRECISION, lags INT, n_obs INT, critical_1pct DOUBLE PRECISION, critical_5pct DOUBLE PRECISION, critical_10pct DOUBLE PRECISION, stationary_5pct BOOLEAN)`.
- **Example:** a series that moves around a fixed level, and its running total, which does not:
  ```sql
  WITH steps AS (
      SELECT i, ((i * i * 7 + i * 3) % 11)::float8 - 4.5 AS e
      FROM generate_series(1, 60) AS g(i)
  ),
  series AS (
      SELECT array_agg(e ORDER BY i) AS level,
             array_agg(total ORDER BY i) AS running_total
      FROM (SELECT i, e, sum(e) OVER (ORDER BY i) AS total FROM steps) AS s
  )
  SELECT name, round(statistic::numeric, 3) AS statistic, n_obs,
         round(critical_5pct::numeric, 3) AS critical_5pct, stationary_5pct
  FROM series,
       LATERAL (VALUES ('level', level), ('running total', running_total)) AS v(name, y),
       LATERAL pgquant_adf_test(y);
  ```
  ```text
       name      | statistic | n_obs | critical_5pct | stationary_5pct
  ---------------+-----------+-------+---------------+-----------------
   level         |   -20.316 |    59 |        -2.912 | t
   running total |    -1.553 |    59 |        -2.912 | f
  ```

The regression has a constant and no trend:

`Δy_t = gamma * y_{t-1} + sum(delta_i * Δy_{t-i}, i = 1..lags) + c + e_t`

`statistic` is `gamma / se(gamma)`. The null hypothesis is `gamma = 0`, a unit root. `n_obs` is the number of observations the regression used, which is `lags + 1` fewer than the length of the series.

### Reading the result

- The test is one-sided. Only a statistic below the critical value rejects a unit root, and `stationary_5pct` is `statistic < critical_5pct`. A large positive statistic is evidence of a unit root, however far it is from zero.
- Do not compare the statistic with a normal or Student-t table. Under a unit root it follows the Dickey-Fuller distribution, where the 5% critical value is about -2.9 rather than -1.6.
- The critical values depend on `n_obs`. They come from the response surface `b_inf + b_1/N + b_2/N^2 + b_3/N^3` in [MacKinnon (2010)](https://www.econ.queensu.ca/sites/econ.queensu.ca/files/qed_wp_1227.pdf), Table 2, for one series with a constant.
- `stationary_5pct = false` does not prove a unit root. The test often misses slow mean reversion in short samples.
- A series that is stationary around a trend can look like a unit root here, because the regression has no trend term.

### Validation

- At least 20 observations must be left after differencing and lags, because MacKinnon simulated no smaller sample.
- `lags` must not be negative, and there must be more observations than coefficients. Very long series allow fewer lags, to limit memory: 49 for 100,000 values. The error names the largest `lags` allowed.
- NaN and infinite values are rejected.
- A constant series, or one that the regression fits exactly such as a straight line, raises an error, because the t-statistic is undefined. A series counts as constant when its lagged level moves by no more than rounding error, judged against its own values, so a small variation on a large level, such as `1e9 + 1e-3 * sin(i)`, is still tested.

## Return series diagnostics

### `pgquant_autocorr(returns DOUBLE PRECISION[], max_lag INTEGER DEFAULT 10)`

Computes the sample autocorrelation function (ACF) for lags
zero through `max_lag`.

Returns:

- `lag`: observation lag, including zero.
- `acf`: sample autocorrelation at that lag.
- `band`: approximate 95% white-noise confidence bound,
  calculated as `1.96 / sqrt(n)`.

Uses the biased autocovariance estimator with denominator
`n` rather than `n - lag`. Lag zero is exactly 1.0.

Supply observations in chronological order. The bounds
are pointwise white-noise reference bounds around zero.

At least four finite returns are required.
The maximum lag must satisfy `1 <= max_lag < n`.
Constant series are rejected because autocorrelation is
undefined when variance is zero.

Alias: `pgq_autocorr`.

```sql
SELECT * FROM pgquant_autocorr(
    ARRAY(SELECT simple_return FROM rets ORDER BY date),
    10
);
```

### `pgquant_ljung_box(returns DOUBLE PRECISION[], lags INTEGER DEFAULT 10, squared BOOLEAN DEFAULT false)`

Tests the joint null hypothesis of zero autocorrelation at lags 1 through
`lags`. Supply returns in chronological order at a regular sampling interval.
The function returns one row with `statistic`, `p_value`, `lags`, and `n`.

For each lag $k$, the sample autocorrelation $r_k$ is the sum of lagged
cross-products of centered observations divided by the full sum of squared
deviations. The statistic is $Q = n(n+2)\sum_{k=1}^{h} r_k^2/(n-k)$, where
$h$ is `lags`. The p-value is the approximate upper-tail probability from a
chi-squared distribution with $h$ degrees of freedom. Use modest lag counts
relative to the sample size for meaningful inference.

```sql
-- Test serial correlation in the returns themselves.
SELECT * FROM pgquant_ljung_box(
    ARRAY[0.01, 0.03, 0.02, 0.05, 0.04, 0.07, 0.06, 0.08, 0.10, 0.09]::float8[], 2
);

-- Test serial correlation in the squared returns as a volatility diagnostic.
SELECT * FROM pgquant_ljung_box(
    ARRAY[0.01, -0.02, 0.03, -0.01, 0.02, -0.08, 0.09, -0.07, 0.01, -0.02]::float8[],
    2, true
);
```

A small p-value for squared returns can indicate volatility clustering.
A large p-value means the test did not find sufficient evidence of autocorrelation
at the selected lags. The function requires at least three finite returns,
`1 <= lags < n`, and nonzero variance in the series being tested. For example,
alternating returns of equal magnitude become constant when squared.


### `pgquant_rolling_corr(query TEXT, benchmark TEXT, window INTEGER DEFAULT 250)`

Computes rolling Pearson correlations against a benchmark.

Example:

    SELECT * FROM pgquant_rolling_corr(
        'SELECT symbol, date, simple_return FROM daily_returns',
        'SPY', 60
    );

Returns symbol, date, and nullable corr.

- Aligns observations by shared dates.
- Returns only complete windows.
- Labels each window by its final date.
- Returns NULL for zero-variance windows.
- Excludes the benchmark itself.
- Skips symbols with insufficient shared observations.
- Rejects invalid windows, missing benchmarks, duplicate dates and non-finite returns.

Alias: `pgq_rolling_corr`.
