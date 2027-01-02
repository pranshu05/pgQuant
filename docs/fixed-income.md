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

### Nelson-Siegel-Svensson extension

`pgquant_nss_fit(maturities, yields)` extends Nelson-Siegel with a second
curvature term `beta3` and decay constant `lambda2`, allowing the curve to
capture two humps (a belly and a long-end hump) simultaneously. It returns one
row with seven columns: `beta0`, `beta1`, `beta2`, `beta3`, `lambda1`,
`lambda2`, and `rmse`.

- At least six observations at six distinct maturities are required, with
  finite non-negative maturities (at least one positive) and finite yields.
- `pgquant_nss_fit` enforces `lambda1 < lambda2` internally and skips equal or
  near-equal decay pairs where the two curvature loadings are collinear.
- Because Nelson-Siegel is nested in Svensson (`beta3 = 0`), when the fourth
  factor does not improve SSE beyond numerical tolerance the fit falls back to
  the Nelson-Siegel parameters with `beta3 = 0`.

`pgquant_nss_yield(tau, beta0, beta1, beta2, beta3, lambda1, lambda2)`
evaluates the four-factor curve at maturity `tau` years. Both `lambda1` and
`lambda2` must be finite and positive; at `tau = 0` the yield is
`beta0 + beta1`, and as `tau` grows it tends to `beta0`.

Aliases: `pgq_nss_fit`, `pgq_nss_yield`.

The fitted `beta0` to `beta3` are only meaningful paired with `lambda1` and
`lambda2` in the order returned: the fit enforces `lambda1 < lambda2`, so a
curve written down with the long-end decay first comes back with the two
curvature terms swapped over.

```sql
-- Fit a two-hump yield curve.
SELECT * FROM pgquant_nss_fit(
    ARRAY[0.25, 0.5, 1, 2, 3, 5, 7, 10, 20, 30],
    ARRAY[0.0477, 0.0458, 0.0430, 0.0397, 0.0385, 0.0378, 0.0381, 0.0385, 0.0395, 0.0398]
);

-- Evaluate the four-factor curve at 5 years.
SELECT pgquant_nss_yield(5, 0.04, 0.01, -0.02, 0.015, 1.5, 8.0);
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


## Interpolate observed yield curve nodes

`pgquant_curve_interp(maturities, rates, targets, method DEFAULT 'linear')`
returns one row per target tenor (columns `target` and `rate`) in the input
target order. Its short name is `pgq_curve_interp`.

Use two or more maturity/rate pairs, with maturities measured in years and
rates expressed as decimals (0.04 means 4%). Unsorted nodes are sorted as
pairs before interpolation. Inputs must be finite; maturities and targets
must be non-negative, node maturities must be distinct, and the maturity
and rate arrays must have equal lengths. Negative finite rates are allowed.
Targets can be repeated or unsorted; an empty target array yields no rows.

- `linear` is the default and interpolates along a straight line between nodes.
- `monotone_cubic` uses a shape-preserving piecewise cubic Hermite interpolant
  (PCHIP) with weighted harmonic interior derivatives and shape-limited
  endpoint derivatives. It avoids overshooting the node rates within each
  interval, but does not itself guarantee arbitrage-free forward rates.
  With two nodes it reduces to linear interpolation.

Both methods reproduce nodes exactly and hold the nearest end rate flat
outside the node range rather than extrapolating a slope. Unrepresentable
non-finite cubic calculations raise an error.

```sql
SELECT * FROM pgquant_curve_interp(
    ARRAY[1, 2, 5, 10, 30],
    ARRAY[0.043, 0.041, 0.039, 0.040, 0.042],
    ARRAY[3, 7, 20],
    'monotone_cubic'
);

-- Linear example, including flat extrapolation and unsorted targets:
SELECT * FROM pgq_curve_interp(
    ARRAY[1, 2, 5], ARRAY[0.02, 0.03, 0.04], ARRAY[3.5, 0, 8]
);
-- target | rate
-- 3.5    | 0.035
-- 0      | 0.02
-- 8      | 0.04
```
