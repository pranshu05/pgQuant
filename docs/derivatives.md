# Derivatives

Option pricing with the Black-Scholes-Merton model. All functions here are also available under the `pgq_` prefix (e.g. `pgquant_bs_price` / `pgq_bs_price`); the `pgquant_` names are canonical.

## Conventions

- `time` is measured in **years** (30 days = `30.0 / 365`).
- `rate`, `volatility`, and `dividend_yield` are **decimals**, not percentages (`0.05` = 5%, `0.20` = 20%).
- `dividend_yield` is the **continuous** dividend yield `q` (Merton extension); it defaults to `0.0`. The risk-free rate may be negative (e.g. EUR rates).
- Inputs must be finite; `spot > 0`, `strike > 0`, `time > 0`, `volatility > 0`.
- Expiry (`time = 0`) is rejected for now; intrinsic value at expiry is on the roadmap.

## `pgquant_bs_price`

### `pgquant_bs_price(spot DOUBLE PRECISION, strike DOUBLE PRECISION, time DOUBLE PRECISION, rate DOUBLE PRECISION, volatility DOUBLE PRECISION, option_type TEXT, dividend_yield DOUBLE PRECISION DEFAULT 0.0)`

Prices a European call or put option:

- `d1 = (ln(S/K) + (r - q + σ²/2)T) / (σ√T)`, `d2 = d1 - σ√T`
- `call = S·e^(−qT)·N(d1) − K·e^(−rT)·N(d2)`
- `put  = K·e^(−rT)·N(−d2) − S·e^(−qT)·N(−d1)`

where `N` is the standard normal CDF.

- **Arguments:**
  - `spot`: current underlying price (> 0).
  - `strike`: option strike price (> 0).
  - `time`: time to maturity in years (> 0).
  - `rate`: risk-free rate as a decimal; may be negative.
  - `volatility`: annualized volatility as a decimal (> 0).
  - `option_type`: `'call'` or `'put'` (case-insensitive).
  - `dividend_yield`: continuous dividend yield as a decimal (default `0.0`).
- **Returns:** the option price.
- **Errors:**
  - `Spot price must be finite` / `Spot price must be greater than 0` (and the same pattern for strike, time, volatility)
  - `Risk-free rate must be finite`, `Dividend yield must be finite`
  - `Option type must be 'call' or 'put'`
- **Example:**
  ```sql
  -- Hull's textbook example: S=42, K=40, T=0.5, r=10%, sigma=20%
  SELECT pgquant_bs_price(42.0, 40.0, 0.5, 0.10, 0.20, 'call');  -- 4.7594
  SELECT pgquant_bs_price(42.0, 40.0, 0.5, 0.10, 0.20, 'put');   -- 0.8086

  -- With a 3% continuous dividend yield
  SELECT pgquant_bs_price(100.0, 100.0, 1.0, 0.05, 0.20, 'call', 0.03);  -- 8.6525
  ```

## Roadmap

- **Greeks** — `pgquant_bs_greeks`: `TABLE(delta, gamma, vega, theta, rho)` for calls and puts.
- **Implied volatility** — `pgquant_implied_volatility`: inverts the price with no-arbitrage bounds checks.
- Backlog: American options (CRR binomial tree), Black-76 futures options, intrinsic-value/payoff helpers.
