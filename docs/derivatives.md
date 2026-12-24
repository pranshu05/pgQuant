# Derivatives

Option pricing with the Black-Scholes-Merton model. All functions here are also available under the `pgq_` prefix (e.g. `pgquant_bs_price` / `pgq_bs_price`); the `pgquant_` names are canonical.

## Conventions

- `time` is measured in **years** (30 days = `30.0 / 365`).
- `rate`, `volatility`, and `dividend_yield` are **decimals**, not percentages (`0.05` = 5%, `0.20` = 20%).
- `dividend_yield` is the **continuous** dividend yield `q` (Merton extension); it defaults to `0.0`. The risk-free rate may be negative (e.g. EUR rates).
- Inputs must be finite; `spot > 0`, `strike > 0`, `time >= 0`, `volatility >= 0`.
- At expiry (`time = 0`) the price is the intrinsic value: `max(S - K, 0)` for a call, `max(K - S, 0)` for a put. Rates, dividends and volatility drop out because no time is left.
- With `volatility = 0` (and `time > 0`) the price is deterministic: `max(S·e^(−qT) − K·e^(−rT), 0)` for a call and `max(K·e^(−rT) − S·e^(−qT), 0)` for a put — the `σ -> 0` limit of the general formula.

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
  - `time`: time to maturity in years (>= 0; `0` prices at expiry, i.e. intrinsic value).
  - `rate`: risk-free rate as a decimal; may be negative.
  - `volatility`: annualized volatility as a decimal (>= 0; `0` prices the deterministic discounted intrinsic value).
  - `option_type`: `'call'` or `'put'` (case-insensitive, surrounding whitespace ignored).
  - `dividend_yield`: continuous dividend yield as a decimal (default `0.0`).
- **Returns:** the option price.
- **Errors:**
  - `Spot price must be finite` / `Spot price must be greater than 0` (and the same pattern for strike)
  - `Time to maturity must be finite` / `Time to maturity must be greater than or equal to 0`
  - `Volatility must be finite` / `Volatility must be greater than or equal to 0`
  - `Risk-free rate must be finite`, `Dividend yield must be finite`
  - `Option type must be 'call' or 'put'`
  - `Option price overflowed: inputs are too extreme` (when the closed form overflows; as volatility grows without bound the price tends to `S·e^(−qT)` for a call and `K·e^(−rT)` for a put, and that limit is returned exactly for extreme volatilities)
- **Example:**
  ```sql
  -- Hull's textbook example: S=42, K=40, T=0.5, r=10%, sigma=20%
  SELECT pgquant_bs_price(42.0, 40.0, 0.5, 0.10, 0.20, 'call');  -- 4.7594
  SELECT pgquant_bs_price(42.0, 40.0, 0.5, 0.10, 0.20, 'put');   -- 0.8086

  -- With a 3% continuous dividend yield
  SELECT pgquant_bs_price(100.0, 100.0, 1.0, 0.05, 0.20, 'call', 0.03);  -- 8.6525

  -- At expiry (time = 0) and with zero volatility
  SELECT pgquant_bs_price(105.0, 100.0, 0.0, 0.10, 0.30, 'call');         -- 5.0 (intrinsic)
  SELECT pgquant_bs_price(100.0, 90.0, 1.0, 0.05, 0.0, 'call', 0.02);     -- 12.4092 (discounted intrinsic)
  ```

## `pgquant_bs_greeks`

### `pgquant_bs_greeks(spot DOUBLE PRECISION, strike DOUBLE PRECISION, time DOUBLE PRECISION, rate DOUBLE PRECISION, volatility DOUBLE PRECISION, option_type TEXT, dividend_yield DOUBLE PRECISION DEFAULT 0.0)`

Computes the five first-order Greeks of a European call or put:

- `delta = e^(−qT)·N(d1)` for calls, `e^(−qT)·(N(d1) − 1)` for puts
- `gamma = e^(−qT)·φ(d1) / (S·σ·√T)` (same for call and put)
- `vega = S·e^(−qT)·φ(d1)·√T` (same for call and put)
- `theta_call = −S·e^(−qT)·φ(d1)·σ/(2√T) − r·K·e^(−rT)·N(d2) + q·S·e^(−qT)·N(d1)`
- `theta_put = −S·e^(−qT)·φ(d1)·σ/(2√T) + r·K·e^(−rT)·N(−d2) − q·S·e^(−qT)·N(−d1)`
- `rho_call = K·T·e^(−rT)·N(d2)`, `rho_put = −K·T·e^(−rT)·N(−d2)`

- **Arguments:** identical to `pgquant_bs_price` (same validation, `option_type` trimmed and case-insensitive).
- **Returns:** one row `TABLE(delta, gamma, vega, theta, rho)`; columns are nullable because some Greeks are undefined for degenerate inputs.
- **Units:** raw partial derivatives — delta per $1 spot, gamma per $1², vega per 1.0 volatility, rho per 1.0 rate. **theta uses the time-decay convention** (`theta = −∂price/∂T`, per year, negative for long options when rates/dividends don't dominate). Divide vega/rho by 100 for per-1% sensitivity, theta by 365 for a daily value.
- **Edge cases:**
  - `time = 0` (expiry): **all five are NULL** — Greeks are undefined at expiry.
  - `volatility = 0` with `time > 0`: **gamma and vega are NULL** (they diverge); delta/theta/rho take their deterministic step-function limits (ITM: delta = ±`e^(−qT)`, theta = ±(`q·S·e^(−qT) − r·K·e^(−rT)`), rho = ±`T·K·e^(−rT)`; OTM: all 0).
  - Extreme volatility (quadratic term overflowing): the σ→∞ limits are returned — call: delta = `e^(−qT)`, gamma/vega/rho = 0, theta = `q·S·e^(−qT)`; put: delta = 0, gamma/vega = 0, theta = `r·K·e^(−rT)`, rho = `−T·K·e^(−rT)`. Inputs that overflow the discount factors raise `Option price overflowed: inputs are too extreme`.
- **Example:**
  ```sql
  SELECT * FROM pgquant_bs_greeks(42.0, 40.0, 0.5, 0.10, 0.20, 'call');
  --  delta | gamma | vega | theta | rho
  --  0.779 | 0.050 | 8.81 | -4.56 | 13.98   (approx)
  ```

### Per-position risk across a book

```sql
CREATE TABLE options_book (
  contract    text,
  spot        double precision,
  strike      double precision,
  t           double precision,  -- years to expiry
  r           double precision,
  vol         double precision,
  q           double precision,  -- continuous dividend yield
  option_type text,              -- 'call' or 'put'
  position    integer            -- contracts, +100 long / -50 short
);

INSERT INTO options_book VALUES
  ('AAPL 120C', 118.50, 120.0, 45.0/365, 0.05, 0.24, 0.005, 'call', 100),
  ('AAPL 110P', 118.50, 110.0, 45.0/365, 0.05, 0.26, 0.005, 'put',  -50),
  ('MSFT 430C', 425.00, 430.0, 30.0/365, 0.05, 0.21, 0.010, 'call',  40);

SELECT
  b.contract,
  pgquant_bs_price(b.spot, b.strike, b.t, b.r, b.vol, b.option_type, b.q) AS price,
  b.position * 100 * g.delta  AS pos_delta,   -- share-equivalent units
  b.position * 100 * g.gamma  AS pos_gamma,
  b.position * 100 * g.vega   AS pos_vega,
  b.position * 100 * g.theta  AS pos_theta,   -- $ per year
  b.position * 100 * g.rho    AS pos_rho
FROM options_book b
CROSS JOIN LATERAL pgquant_bs_greeks(b.spot, b.strike, b.t, b.r, b.vol, b.option_type, b.q) g
ORDER BY b.contract;
```

### Book totals and a scenario P&L estimate

```sql
WITH risks AS (
  SELECT
    b.position * 100 * g.delta  AS pos_delta,
    b.position * 100 * g.gamma  AS pos_gamma,
    b.position * 100 * g.vega   AS pos_vega,
    b.position * 100 * g.theta  AS pos_theta
  FROM options_book b
  CROSS JOIN LATERAL pgquant_bs_greeks(b.spot, b.strike, b.t, b.r, b.vol, b.option_type, b.q) g
)
SELECT
  sum(pos_delta) AS book_delta,
  sum(pos_gamma) AS book_gamma,
  sum(pos_vega)  AS book_vega,
  sum(pos_theta) AS book_theta,
  sum(pos_delta) * 2.0 + 0.5 * sum(pos_gamma) * 4.0 + sum(pos_vega) * 0.01 + sum(pos_theta) / 365.0
    AS est_pnl_spot_up2_vol_up1pt_one_day
FROM risks;
```

## `pgquant_implied_volatility`

### `pgquant_implied_volatility(option_price DOUBLE PRECISION, spot DOUBLE PRECISION, strike DOUBLE PRECISION, time DOUBLE PRECISION, rate DOUBLE PRECISION, option_type TEXT, dividend_yield DOUBLE PRECISION DEFAULT 0.0, tolerance DOUBLE PRECISION DEFAULT 1e-8)`

Recovers the volatility implied by a market option price: the `σ` for which `pgquant_bs_price(σ)` equals `option_price`. The price is strictly increasing in volatility, so the root is unique; it is found with bracketed Brent's method, which stays accurate even deep ITM/OTM where vega is tiny.

- **Arguments:**
  - `option_price`: observed market price (>= 0).
  - `spot`, `strike`, `time`, `rate`, `option_type`, `dividend_yield`: same conventions as `pgquant_bs_price` (`time > 0` — at expiry σ is not identifiable and errors).
  - `tolerance`: bound on the absolute error of the returned volatility (default `1e-8`; must be > 0).
- **Returns:** the implied volatility as a decimal (`0.20` = 20%).
- **Bounds (no-arbitrage):** the price must satisfy
  - call: `max(0, S·e^(−qT) − K·e^(−rT)) < option_price < S·e^(−qT)`
  - put: `max(0, K·e^(−rT) − S·e^(−qT)) < option_price < K·e^(−rT)`
  - A price equal to the lower bound means the unique root is `σ = 0` (returned as `0.0`); a price at or outside the bounds raises `Option price is outside the no-arbitrage bounds; implied volatility does not exist`.
- **Example:**
  ```sql
  -- Round trip: price a 20%-vol option, then recover the vol
  SELECT pgquant_implied_volatility(
           pgquant_bs_price(42.0, 40.0, 0.5, 0.10, 0.20, 'call'),
           42.0, 40.0, 0.5, 0.10, 'call');          -- 0.20

  -- Volatility smile across strikes from market quotes
  SELECT
    quote.strike,
    quote.market_price,
    pgquant_implied_volatility(
      quote.market_price, quote.spot, quote.strike,
      quote.t, quote.r, 'call', quote.q) AS implied_vol
  FROM quotes quote
  ORDER BY quote.strike;
  ```

## `pgquant_binomial_american`

### `pgquant_binomial_american(spot DOUBLE PRECISION, strike DOUBLE PRECISION, time DOUBLE PRECISION, rate DOUBLE PRECISION, volatility DOUBLE PRECISION, option_type TEXT, dividend_yield DOUBLE PRECISION DEFAULT 0.0, steps INTEGER DEFAULT 500)`

Prices an American call or put option with the Cox-Ross-Rubinstein binomial tree, checking early exercise at every node.

- **Method:** `dt = time/steps`, `u = e^(σ·√dt)`, `d = 1/u`, `p = (e^((r−q)·dt) − d)/(u − d)`; backward induction `V = max(intrinsic, e^(−r·dt)·(p·V_up + (1−p)·V_down))` with terminal payoff equal to the intrinsic value.
- **Arguments:**
  - `spot`, `strike`, `time`, `rate`, `volatility`, `option_type`, `dividend_yield`: same conventions as `pgquant_bs_price`.
  - `steps`: number of tree steps (default `500`, 1..=100000). More steps are more accurate but slower.
- **Returns:** the American option price.
- **Edge cases:**
  - `time = 0` (expiry): intrinsic value — American equals European at expiry.
  - `volatility = 0`: the underlying follows the deterministic path `S·e^((r−q)·t)`, and early exercise is still checked along it, so the price is the maximum discounted intrinsic value over `t ∈ [0, time]` and is never below immediate intrinsic value.
  - Extreme volatility making `u`/`d` non-finite raises `Option price overflowed: inputs are too extreme`; inputs so extreme that the risk-neutral probability leaves `[0, 1]` raise a clear error.
- **Early exercise:** a no-dividend call never exercises early, so its price converges to `pgquant_bs_price` as `steps` grows; puts and dividend-paying calls carry an early-exercise premium.
- **Example:**
  ```sql
  -- American put: worth more than the European put
  SELECT pgquant_binomial_american(90.0, 100.0, 1.0, 0.05, 0.20, 'put');       -- ~11.5

  -- No-dividend call: matches Black-Scholes
  SELECT pgquant_binomial_american(100.0, 100.0, 1.0, 0.05, 0.20, 'call', 0.0, 1000);
  ```

## Roadmap

- Backlog: Black-76 futures options, intrinsic-value/payoff helpers, second-order Greeks.
