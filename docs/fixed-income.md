# Fixed Income

Bond pricing and interest-rate sensitivity for a plain fixed-coupon bond, assuming settlement falls on a coupon date. There is no accrued interest or odd first or last coupon period, and `years * freq` must be a whole number of coupon periods.

All functions here also exist under the `pgq_` prefix. The `pgquant_` names are the documented ones.

Bond pricing and duration take the same arguments:

| Argument | Meaning |
| --- | --- |
| `face` | Face (par) value repaid at maturity |
| `coupon_rate` | Annual coupon rate as a decimal, so `0.05` is 5% |
| `ytm` | Annual yield to maturity as a decimal, compounded `freq` times a year |
| `years` | Years to maturity |
| `freq` | Coupon payments per year, so `2` is semi-annual |

A `coupon_rate` of `0` gives a zero-coupon bond.

## Bond price

`pgquant_bond_price(face, coupon_rate, ytm, years, freq)` discounts every coupon and the face value at the yield to maturity. When the coupon rate equals the yield, the price is the face value; a higher coupon than the yield gives a premium bond.

```sql
-- 10-year, 5% semi-annual bond yielding 4%: a premium bond.
SELECT pgquant_bond_price(1000, 0.05, 0.04, 10, 2);
-- 1081.757...

-- At par, and as a zero-coupon bond.
SELECT pgquant_bond_price(1000, 0.05, 0.05, 10, 2);  -- 1000
SELECT pgquant_bond_price(1000, 0, 0.05, 5, 1);      -- 783.526...
```

## Yield to maturity

`pgquant_bond_ytm(price, face, coupon_rate, years, freq)` recovers
the annual yield to maturity implied by a quoted bond price.

Alias: `pgq_bond_ytm`.

The solver uses bracketed bisection and shares the cash-flow
calculation and input validation used by `pgquant_bond_price`.

- The quoted price must be positive and finite.
- Negative yields are supported within the domain `ytm > -freq`.
- An exact par price returns the coupon rate exactly.
- A price above par implies a yield below the coupon rate, but
  not necessarily a negative yield.
- A price above the undiscounted cash-flow sum implies a
  negative yield.
- Extreme prices may raise an error if the required yield is
  outside the representable floating-point range.

```sql
-- Recover the yield from a quoted bond price.
SELECT pgquant_bond_ytm(973.42, 1000, 0.05, 10, 2);
-- 0.053466135984655...

-- Round trip: price the bond and recover its original yield.
SELECT pgquant_bond_ytm(
    pgquant_bond_price(1000, 0.05, 0.04, 10, 2),
    1000, 0.05, 10, 2
);
-- 0.04

-- Premium bond with a positive yield.
SELECT pgquant_bond_ytm(110, 100, 0.02, 10, 2);

-- Price above total undiscounted cash flows: negative yield.
SELECT pgquant_bond_ytm(130, 100, 0.02, 10, 2);
```

For zero-coupon bonds, the solution can also be checked against
the independent closed-form expression:

`ytm = freq * ((face / price)^(1 / (years * freq)) - 1)`.

## Duration and convexity

`pgquant_bond_duration(face, coupon_rate, ytm, years, freq)` returns one row with three columns:

- `macaulay`: the present-value-weighted average time to the cash flows, in years.
- `modified`: Macaulay duration divided by `1 + ytm / freq`. The approximate percentage price change for a small yield change is `-modified * dy`.
- `convexity`: the second-order term, in years squared. Adding `0.5 * convexity * dy^2` to the duration estimate improves it for larger yield moves.

```sql
SELECT * FROM pgquant_bond_duration(1000, 0.05, 0.04, 10, 2);

-- A zero-coupon bond has Macaulay duration equal to its maturity.
SELECT * FROM pgquant_bond_duration(1000, 0, 0.05, 5, 1);
--  macaulay |     modified     |     convexity
-- ----------+------------------+------------------
--         5 | 4.76190476190476 | 27.2108843537415
```

## Nelson-Siegel yield curve

`pgquant_ns_fit(maturities, yields)` fits a Nelson-Siegel curve to observed
(maturity, yield) pairs and returns one row with five columns: `beta0` (the
long-run level), `beta1` (the slope), `beta2` (the curvature), `lambda` (the
decay, in years) and `rmse` (the root mean squared fitting error, in yield
units). Maturities are in years and yields are decimals, so `0.04` is 4%. At
least four observations at four distinct maturities are required.

`pgquant_ns_yield(tau, beta0, beta1, beta2, lambda)` evaluates the fitted curve
at maturity `tau` years. At `tau = 0` the yield is `beta0 + beta1`; as `tau`
grows it tends to `beta0`.

```sql
SELECT * FROM pgquant_ns_fit(
    ARRAY[0.25, 0.5, 1, 2, 5, 10, 30],
    ARRAY[0.047719, 0.045827, 0.042970, 0.039749, 0.037821, 0.038527, 0.039500]
);
--  beta0 | beta1 | beta2 | lambda |  rmse
-- -------+-------+-------+--------+--------
--   0.04 |  0.01 | -0.02 |    1.5 | ~0

SELECT pgquant_ns_yield(5, 0.04, 0.01, -0.02, 1.5);  -- 0.037820...
SELECT pgquant_ns_yield(0, 0.04, 0.01, -0.02, 1.5);  -- 0.05
```

## Bootstrap a zero-coupon curve

`pgquant_bootstrap_curve(maturities, coupons, prices, frequency DEFAULT 2)`
returns one row per bond in input order. Each row contains the maturity in
years, the continuously compounded annual zero rate, and the discount factor
`D(t) = exp(-zero_rate * t)`. The short name is `pgq_bootstrap_curve`.

Supply three equal-length arrays with at least two bonds. Maturities must be
positive, strictly increasing and on the coupon schedule. Coupons are
nonnegative annual decimal rates and prices are positive dirty prices per
100 of face value. All inputs must be finite. Use a positive integer frequency
for the number of payments per year.

```sql
SELECT * FROM pgquant_bootstrap_curve(
    ARRAY[0.5, 1.0, 1.5],
    ARRAY[0.02, 0.04, 0.06],
    ARRAY[98.98, 99.88, 99.55]
);
```

The discount factors are 0.98, 0.96 and 0.91. For example, the second
bond pays 2 after six months and 102 after a year, giving a price of
`2 * 0.98 + 102 * 0.96 = 99.88`.

The curve uses log-linear interpolation of discount factors, starting at
`D(0) = 1`. For example, the discount factor halfway between two quoted
dates is the geometric mean of their factors. When a coupon falls between
the previous quote and the new maturity, the solver uses bisection to
find the new discount factor that prices all those payments together.
Quotes that imply a nonpositive discount factor raise an error.
