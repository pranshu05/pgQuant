# Derivatives

Option pricing, in SQL, for the two cases that matter in practice: European options, which can only be exercised at expiry and have a closed-form price, and American options, which can be exercised at any time and need a lattice.

Use `pgquant_bs_price` when the exercise date is fixed and you want an exact number. Use `pgquant_binomial_american` when early exercise is allowed, which for a put is not a detail: the right to exercise early is worth real money, and a European price understates an American put.

All functions here also exist under the `pgq_` prefix. The `pgquant_` names are the documented ones.

## Conventions

These hold for every function on the page.

- `time` is in **years**. Thirty days is `30.0 / 365`.
- `rate`, `volatility` and `dividend_yield` are **decimals**, not percentages: `0.05` is 5%, `0.20` is 20%.
- `dividend_yield` is the **continuous** yield `q` of the Merton extension, not a discrete dividend schedule. It defaults to `0.0`.
- `option_type` is `'call'` or `'put'`, case-insensitive and trimmed, so `'Call'` works.
- `spot` and `strike` must be positive and finite. `rate` may be negative, which happens in euros and yen; a negative `dividend_yield` is also allowed and acts as a cost of carry.
- `time` and `volatility` may be zero. Both are handled as limits rather than as errors, described under each function.

```sql
-- At the money, one year, 5% rates, 20% volatility, no dividend.
SELECT pgquant_bs_price(100.0, 100.0, 1.0, 0.05, 0.20, 'call') AS call,
       pgquant_bs_price(100.0, 100.0, 1.0, 0.05, 0.20, 'put')  AS put;
-- call ≈ 10.4506, put ≈ 5.5735
```

## Pricing European options

The Black-Scholes-Merton price comes from the two terms `d1` and `d2`, which measure how far the strike sits from the forward in standard deviations. The price is the discounted expected payoff under the risk-neutral measure, and the dividend yield enters as a drift on the spot.

Two edge cases are worth knowing because they come up in real data:

- At expiry (`time = 0`) the price is the intrinsic value, `max(S - K, 0)` for a call and `max(K - S, 0)` for a put. Rates, dividends and volatility drop out because no time is left.
- With `volatility = 0` and `time > 0` the option is a deterministic forward: the price is `max(S*e^(-qT) - K*e^(-rT), 0)` for a call and the mirror for a put, which is the `sigma -> 0` limit of the general formula.

### `pgquant_bs_price(spot DOUBLE PRECISION, strike DOUBLE PRECISION, time DOUBLE PRECISION, rate DOUBLE PRECISION, volatility DOUBLE PRECISION, option_type TEXT, dividend_yield DOUBLE PRECISION DEFAULT 0.0)`
- **Arguments:** as in the conventions above.
- **Returns:** `DOUBLE PRECISION`, the option price in the same units as `spot`.
- **Example:**
  ```sql
  SELECT pgquant_bs_price(100.0, 105.0, 0.5, 0.03, 0.22, 'call', 0.02);
  ```
  Halve the time and the price falls towards intrinsic; raise the volatility and it rises. The sensitivity to each input is what the Greeks quantify.

### `pgquant_bs_greeks(spot DOUBLE PRECISION, strike DOUBLE PRECISION, time DOUBLE PRECISION, rate DOUBLE PRECISION, volatility DOUBLE PRECISION, option_type TEXT, dividend_yield DOUBLE PRECISION DEFAULT 0.0)`
The five first-order sensitivities, as raw partial derivatives rather than per-1% conventions.

| Greek | Units | Meaning |
| --- | --- | --- |
| `delta` | per `1.0` of spot | Change in price for a one-unit move in the underlying |
| `gamma` | per `1.0` of spot squared | Change in delta for a one-unit move |
| `vega` | per `1.0` of volatility | Change in price for a move from `0.20` to `1.20` volatility, so divide by 100 for a vol point |
| `theta` | per `1.0` year, as `-dPrice/dT` | Time decay, negative for a long option unless the carry terms dominate |
| `rho` | per `1.0` of rate | Change in price for a move from `0.05` to `1.05` |

- **Returns:** `TABLE(delta DOUBLE PRECISION, gamma DOUBLE PRECISION, vega DOUBLE PRECISION, theta DOUBLE PRECISION, rho DOUBLE PRECISION)`.
- **Example:**
  ```sql
  SELECT * FROM pgquant_bs_greeks(100.0, 100.0, 1.0, 0.05, 0.20, 'call');
  ```
  For that at-the-money call, `delta` is about `0.6368` and `vega` about `37.52`, so a one-point move in volatility (to `0.21`) adds roughly `0.375` to the price.

Two cases return `NULL` instead of a number, because the Greek is genuinely undefined there: at expiry (`time = 0`) every Greek is `NULL`; with `volatility = 0` and time left, `gamma` and `vega` are `NULL` while `delta`, `theta` and `rho` take their deterministic limits.

The Greeks use total volatility (`volatility * sqrt(time)`) and forward
log-moneyness, consistent with the Black-Scholes price calculation. This
avoids incorrectly taking the infinite-volatility limit when the square of
annualized volatility overflows but total volatility remains finite.
Scaled arithmetic also reduces avoidable intermediate overflow and underflow
in the sensitivities, and the deep-tail normal CDF remains accurate instead
of collapsing to zero: representable deep out-of-the-money Greeks are
returned as small nonzero values rather than zero. Extreme inputs can still
produce an overflow error. Theta overflow is intentionally asymmetric: theta
may return negative infinity when its magnitude exceeds the range of
`DOUBLE PRECISION`, while a positive overflow raises an error instead of
returning positive infinity.

## Implied volatility

Given a price someone else is quoting, implied volatility inverts the pricing formula to recover the volatility that price implies. The Black-Scholes price is strictly increasing in volatility, so the answer is unique when it exists.

The solver is Brent's method, which brackets the root instead of using the derivative. That matters in practice: for deep in-the-money or out-of-the-money options vega is nearly zero, and a Newton-style solver stalls there while a bracketing one does not.

For maturities below one year, the solver brackets in total volatility
(`sigma * sqrt(time)`) and converts the result back to annualized volatility.
This avoids rejecting valid prices solely because the annualized volatility
is too large for the original search bracket. For maturities below one year,
the mathematical solution is unchanged, but the last floating-point digits
may differ from the previous implementation.

### `pgquant_implied_volatility(option_price DOUBLE PRECISION, spot DOUBLE PRECISION, strike DOUBLE PRECISION, time DOUBLE PRECISION, rate DOUBLE PRECISION, option_type TEXT, dividend_yield DOUBLE PRECISION DEFAULT 0.0, tolerance DOUBLE PRECISION DEFAULT 1e-8)`
- **Arguments:** the observed `option_price`, then the contract and market inputs as above, and `tolerance`, the target absolute accuracy in annualized volatility, subject to floating-point resolution.
- **Returns:** `DOUBLE PRECISION`, the annualized volatility implied by `option_price`.
- **Example:**
  ```sql
  -- Price a call, then recover the volatility that produced it.
  SELECT pgquant_implied_volatility(
      pgquant_bs_price(100.0, 105.0, 0.5, 0.03, 0.22, 'call', 0.02),
      100.0, 105.0, 0.5, 0.03, 'call', 0.02
  );  -- 0.22
  ```
  A price below what the model can produce at zero volatility, or at or above its upper bound, has no implied volatility: that raises an error rather than returning a boundary value. A price exactly at the zero-volatility value returns `0`. Implied volatility is undefined at expiry, which is also an error.

## American options

An American option can be exercised at any time, so its price is the best of exercising now and holding. There is no closed form; the price comes from a binomial tree.

The tree is Cox-Ross-Rubinstein: each step moves the price up by `u = e^(sigma * sqrt(dt))` or down by `1/u`, with the risk-neutral probability `p = (e^((r - q) * dt) - d) / (u - d)`. The option is then valued backwards from expiry, taking `max(intrinsic, discounted expected continuation)` at every node, which is where early exercise enters.

Two results worth sanity-checking against:

- A **call on a non-dividend-paying stock is never worth exercising early**, so `pgquant_binomial_american` with `dividend_yield = 0` should return the same price as `pgquant_bs_price`, up to the discretisation error of the tree.
- A **put can be worth exercising early**, so the American price should sit above the European one. The gap widens with the interest rate and with how deep in the money the put is.

### `pgquant_binomial_american(spot DOUBLE PRECISION, strike DOUBLE PRECISION, time DOUBLE PRECISION, rate DOUBLE PRECISION, volatility DOUBLE PRECISION, option_type TEXT, dividend_yield DOUBLE PRECISION DEFAULT 0.0, steps INTEGER DEFAULT 500)`
- **Arguments:** as above, plus `steps`, the number of time steps in the tree, between `1` and `100000`, default `500`. More steps means less discretisation error and more work.
- **Returns:** `DOUBLE PRECISION`, the American option price.
- **Example:**
  ```sql
  SELECT pgquant_binomial_american(100.0, 100.0, 1.0, 0.05, 0.20, 'put')  AS american_put,
         pgquant_bs_price(100.0, 100.0, 1.0, 0.05, 0.20, 'put')            AS european_put;
  ```
  The American put comes out above the European one, which is the early-exercise premium. Run the same pair with `'call'` and the two agree, because a call with no dividend has nothing to gain from early exercise.

The tree carries node prices in log space and exponentiates once per node, so a large `volatility` no longer overflows the price to infinity part-way down the tree. When the terminal price is still outside the range of a double, the function raises `Option price overflowed: inputs are too extreme` rather than returning `Infinity`.

At `time = 0` the price is intrinsic. With `volatility = 0` the underlying follows the deterministic path `S(t) = spot * e^((rate - dividend_yield) * t)`, early exercise is still checked along that path, and the price is the best discounted intrinsic value over the life of the option, so it is never below immediate intrinsic value.

## Errors

Invalid inputs raise errors that name the offending argument: a non-positive spot or strike, a negative time, a negative volatility, or a non-finite rate or dividend yield. `option_type` must be `'call'` or `'put'`.

For small positive volatility, the tree evaluates the risk-neutral
probability and near-the-money payoffs without subtracting nearly equal
floating-point values. Valid small-volatility cases therefore retain
their representable option values, rather than producing invalid
probabilities from rounded up and down factors.

`steps` must be between `1` and `100000`. Inputs so extreme that the up and down factors stop being finite, or that push the risk-neutral probability outside `[0, 1]`, are rejected rather than producing a meaningless price.

`tolerance` must be finite and greater than zero, and the observed option price must be finite and non-negative.
