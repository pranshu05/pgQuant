# Fixed Income

Bond pricing and interest-rate sensitivity for a plain fixed-coupon bond, assuming settlement falls on a coupon date. There is no accrued interest or odd first or last coupon period, and `years * freq` must be a whole number of coupon periods.

All functions here also exist under the `pgq_` prefix. The `pgquant_` names are the documented ones.

Both functions take the same arguments:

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
