# Portfolio Optimization

Everything on this page takes a covariance matrix and returns weights. The difference is what else it takes and what it assumes: mean-variance optimization needs expected returns, which are the hardest input to get right; risk-based allocation needs none, and gives up the claim to an optimal expected return in exchange.

Use mean-variance when you have a view on expected returns you are willing to defend. Use risk parity or hierarchical risk parity when you want a diversified allocation you can justify without forecasting returns. Use Black-Litterman when you have views but want them expressed relative to the market rather than in isolation.

All functions here also exist under the `pgq_` prefix. The `pgquant_` names are the documented ones.

## The inputs they share

Two conventions run through the whole page.

**The covariance matrix is a flat array.** An `N x N` matrix is passed as `N * N` values, row by row: row 0 first, then row 1, and so on. This is the same order `pgquant_sample_cov_matrix` and the other `_matrix` covariance functions return, so you can feed one straight into the other without reshaping. The array is 1-based in SQL, but that only matters if you index into it by hand.

**Weights come back in the order of the matrix.** `weights[1]` belongs to row and column 1 of the covariance matrix, which is the first symbol in the `symbols` array from the covariance function. Nothing is re-sorted.

```sql
-- A 2-asset covariance matrix and two expected returns.
-- Sigma = [[0.04, 0.01], [0.01, 0.05]]
SELECT pgquant_mv_optimize_unconstrained(
    ARRAY[0.10, 0.12]::double precision[],          -- expected returns
    ARRAY[0.04, 0.01, 0.01, 0.05]::double precision[], -- covariance, row-major
    0.02,                                           -- risk-free rate
    2.0                                             -- risk aversion
);
```

## Mean-variance optimization

The classic problem: choose weights that balance expected return against variance. Written as a utility, the investor maximises `w^T (mu - r_f) - (lambda / 2) * w^T Sigma w`. `lambda` is risk aversion: at `1` a unit of variance costs as much as a unit of excess return, at `10` variance is expensive and the answer moves towards the minimum-variance portfolio.

Solving the first-order condition gives the closed form

`w = (1 / lambda) * Sigma^-1 * (mu - r_f * 1)`

which is what the unconstrained version computes, using a pseudo-inverse so a singular matrix returns something rather than failing.

### `pgquant_mv_optimize_unconstrained(returns DOUBLE PRECISION[], cov_matrix DOUBLE PRECISION[], risk_free_rate DOUBLE PRECISION, risk_aversion DOUBLE PRECISION)`
- **Arguments:**
  - `returns`: expected returns per asset, length `N`.
  - `cov_matrix`: the flattened `N x N` covariance matrix, length `N * N`.
  - `risk_free_rate`: the per-period risk-free rate, in the same units as the returns.
  - `risk_aversion`: `lambda`, finite and greater than zero.
- **Returns:** `DOUBLE PRECISION[]`, `N` weights.
- **Example:** the query above returns `{0.789474, 0.842105}`.

The weights are not normalised, and they can be negative. That is not a bug: an unconstrained mean-variance portfolio holds the tangency portfolio plus a position in the risk-free asset, so the risky weights need not sum to one, and a negative weight means a short. The remaining `1 - sum(w)` is implicitly in cash. If you want weights that sum to one with no shorts, use the constrained version.

### `pgquant_mv_optimize_constrained(returns DOUBLE PRECISION[], cov_matrix DOUBLE PRECISION[], risk_free_rate DOUBLE PRECISION, risk_aversion DOUBLE PRECISION)`
The same objective, solved as a quadratic program with two constraints added: weights sum to `1`, and no weight is negative.
- **Arguments:** identical to the unconstrained version.
- **Returns:** `DOUBLE PRECISION[]`, `N` non-negative weights summing to `1`.
- **Example:**
  ```sql
  SELECT pgquant_mv_optimize_constrained(
      ARRAY[0.10, 0.12]::double precision[],
      ARRAY[0.04, 0.01, 0.01, 0.05]::double precision[],
      0.02, 2.0
  );
  ```
  The long-only constraint binds whenever the unconstrained answer wanted a short, so the two functions agree only when every unconstrained weight is already non-negative and the sum is one.

## Black-Litterman

Mean-variance is only as good as its expected returns, and raw forecasts produce extreme, unstable weights. Black-Litterman starts from the market's own implied returns and tilts them with your views, weighted by how confident you are in each.

The market equilibrium is `Pi = risk_aversion * Sigma * market_weights`: the returns that would make the market portfolio optimal. Views are rows of a `K x N` picking matrix `P` with expected values `Q`, and each view carries an uncertainty in `Omega`. The posterior blends the two:

Let `A = tau * Sigma` and `S = P * A * P^T + Omega`.

- Posterior mean: `E[R] = Pi + A * P^T * S^-1 * (Q - P * Pi)`
- Posterior predictive covariance: `Sigma_p = Sigma + A - A * P^T * S^-1 * P * A`

The covariance form supports singular prior covariance matrices when the innovation covariance `S` is positive definite. The implementation solves a linear system rather than explicitly forming an inverse.

For no views, the result is `Pi` and `Sigma + A`. A singular or non-positive-definite innovation covariance is rejected.

`tau` scales how much the prior is trusted relative to the views; `0.05` is the conventional starting point.

### `pgquant_black_litterman(market_weights DOUBLE PRECISION[], cov_matrix DOUBLE PRECISION[], risk_aversion DOUBLE PRECISION, tau DOUBLE PRECISION, p_matrix DOUBLE PRECISION[], q_vector DOUBLE PRECISION[], omega_matrix DOUBLE PRECISION[])`
- **Arguments:**
  - `market_weights`: capitalisation weights, length `N`.
  - `cov_matrix`: flattened `N x N`.
  - `risk_aversion`: `delta`, the same risk aversion used to back out the equilibrium returns.
  - `tau`: the weight on the prior.
  - `p_matrix`: the views matrix `P`, flattened row-major, length `K * N`.
  - `q_vector`: the view returns, length `K`.
  - `omega_matrix`: the view uncertainty `Omega`, flattened, length `K * K`.
- **Returns:** `TABLE(expected_returns DOUBLE PRECISION[], posterior_covariance DOUBLE PRECISION[])`.
- **Example:**
  ```sql
  SELECT * FROM pgquant_black_litterman(
      ARRAY[0.6, 0.4]::double precision[],
      ARRAY[0.04, 0.01, 0.01, 0.05]::double precision[],
      2.5, 0.05,
      ARRAY[1.0, 0.0]::double precision[],   -- one view, on the first asset only
      ARRAY[0.08]::double precision[],       -- expecting 8% from it
      ARRAY[0.0004]::double precision[]      -- and not very confident
  );
  ```
  Feed `expected_returns` and `posterior_covariance` into `pgquant_mv_optimize_unconstrained` to get weights that respect the views.

### `pgquant_bl_idzorek_omega(market_weights DOUBLE PRECISION[], cov_matrix DOUBLE PRECISION[], risk_aversion DOUBLE PRECISION, tau DOUBLE PRECISION, p_matrix DOUBLE PRECISION[], view_confidences DOUBLE PRECISION[])`
Builds the `Omega` matrix from per-view confidence instead of asking you for variances directly.

Each view gets `Omega_ii = max(tau * ((1 - c) / c) * (P_i Sigma P_i^T), 1e-8)`, where `c` is that view's confidence between `0` and `1`. The two boundaries are handled explicitly: a confidence of `0` gives `1e6`, which effectively removes the view, and a confidence of `1` is floored at `1e-8` rather than zero, because a zero would make the matrix singular.
- **Arguments:**
  - `cov_matrix`, `tau`, `p_matrix`: as above.
  - `view_confidences`: one value per view, in `[0, 1]`.
  - `market_weights` and `risk_aversion` are accepted for signature compatibility with the full implied-tilt calibration and are not used by this closed form.
- **Returns:** `DOUBLE PRECISION[]`, the flattened `K x K` matrix, ready for `pgquant_black_litterman`.
- **Example:**
  ```sql
  SELECT pgquant_bl_idzorek_omega(
      ARRAY[0.6, 0.4]::double precision[],
      ARRAY[0.04, 0.01, 0.01, 0.05]::double precision[],
      2.5, 0.05,
      ARRAY[1.0, 0.0]::double precision[],
      ARRAY[0.5]::double precision[]
  );
  ```
  A confidence of `0.5` puts `Omega_ii` at `tau * 1 * P Sigma P^T`, which is the "half as uncertain as the prior" point.

## Risk-based allocation

These two functions ignore expected returns entirely. They only ask how to spread risk, which makes them far more stable than an optimizer fed with noisy forecasts.

### `pgquant_risk_parity_optimize(cov_matrix DOUBLE PRECISION[])`
Equal risk contribution: every asset contributes the same share of portfolio volatility. The solver minimises `0.5 * x^T Sigma x - sum(b_i * ln(x_i))` with `b_i = 1/N`, which is the standard convex reformulation, then normalises `w = x / sum(x)`.
- **Arguments:** `cov_matrix`, flattened `N x N`.
- **Returns:** `DOUBLE PRECISION[]`, `N` weights summing to `1`.
- **Example:**
  ```sql
  SELECT pgquant_risk_parity_optimize(
      ARRAY[0.04, 0.01, 0.01, 0.05]::double precision[]
  );
  ```
  The result is solved by cyclical coordinate descent, so it is iterative rather than closed form; the weights are the fixed point, not an analytic expression.

### `pgquant_hrp_optimize(cov_matrix DOUBLE PRECISION[])`
Hierarchical risk parity, following López de Prado (2016). It clusters assets by correlation distance `d_ij = sqrt(0.5 * (1 - rho_ij))`, reorders them so similar assets sit together, then splits the ordered list in half repeatedly, allocating between the two halves in inverse proportion to their variance.

Average linkage uses a nearest-neighbor chain and stores `N * (N - 1) / 2` distances. The chain takes O(N²) time. If nearest neighbors or merge heights tie or fall within the rounding error estimate, clustering restarts with the original first-minimum scan to preserve deterministic ordering. That fallback takes O(N³) time and uses the same packed distance layout. Nearest-neighbor comparisons use a conservative rounding-error estimate, while merge-height comparisons use the actual cluster-tree depths to bound accumulated rounding error. Fallback performance depends on the input and may be slower than the original implementation.

- **Arguments:** `cov_matrix`, flattened `N x N`, symmetric with a strictly positive diagonal.
- **Returns:** `DOUBLE PRECISION[]`, `N` weights in the input order, summing to `1`.
- **Example:**
  ```sql
  SELECT pgquant_hrp_optimize(
      ARRAY[0.04, 0.01, 0.01, 0.05]::double precision[]
  );
  ```
  Unlike risk parity, HRP never inverts the covariance matrix, which is why it stays usable when the matrix is nearly singular.

## Maximum diversification

Maximum diversification uses a covariance matrix to maximize
the diversification ratio rather than equalize risk contributions.

### `pgquant_mdp_optimize(cov_matrix DOUBLE PRECISION[])`

Alias: `pgq_mdp_optimize(cov_matrix DOUBLE PRECISION[])`.

- **Arguments:** flattened, row-major covariance matrix.
- **Returns:** `TABLE(asset_index INTEGER, weight DOUBLE PRECISION)`.
- Asset indices are one-based.
- Weights are non-negative and normalized to sum to one.

### Example

```sql
SELECT *
FROM pgquant_mdp_optimize(
    ARRAY[
        0.04, 0.006, 0.002,
        0.006, 0.09, 0.009,
        0.002, 0.009, 0.01
    ]::float8[]
)
ORDER BY asset_index;
```

The expected weights are approximately `0.31428571`, `0.17142857`
and `0.51428571`. Their diversification ratio is `1.5051993223`,
against `1.4383899045` at equal weights and `1.5` at
inverse-volatility weights.

### Mathematical formulation

Let `Sigma` denote the covariance matrix and
`sigma_i = sqrt(Sigma_ii)` the volatility of asset `i`.

The diversification ratio is

`DR(w) = (w^T sigma) / sqrt(w^T Sigma w)`.

By scale invariance, the equivalent optimization is

`minimize x^T Sigma x`

subject to `x^T sigma = 1` and `x_i >= 0`.

Using `z_i = sigma_i * x_i` gives the simplex problem

`minimize z^T C z`

where `C_ij = Sigma_ij / (sigma_i * sigma_j)`,
`sum(z_i) = 1` and `z_i >= 0`.

Portfolio weights are recovered as

`w_i = (z_i / sigma_i) / sum_j(z_j / sigma_j)`.

For diagonal covariance matrices, the solution reduces
to inverse-volatility weighting.

```sql
SELECT *
FROM pgquant_mdp_optimize(
    ARRAY[0.04, 0, 0, 0.01]::float8[]
)
ORDER BY asset_index;
```

The expected weights are approximately
`0.3333333333` and `0.6666666667`.

### Numerical method and accuracy

The implementation combines active-set refinement,
interior-point quadratic programming using Clarabel,
and projected-gradient recovery.

Clarabel contributes a candidate only when its termination
status is `Solved`. Other termination statuses are retained
for convergence diagnostics. Independent uniform and
projected-gradient recovery candidates may still succeed.

All returned solutions must satisfy the independent
numerical certificate. The certificate bounds the relative
objective optimality gap by `1e-8`, which also bounds the
relative loss in diversification ratio by `1e-8`.

For the normalized objective `q`, the diversification ratio
is `1 / sqrt(q)`. The relative diversification-ratio loss
is therefore bounded by `1 - 1 / sqrt(1 + 1e-8)`.

Projected-gradient recovery uses a weight-change tolerance
of `1e-10` and a bounded iteration count.

Unverified solutions raise an error that distinguishes
solver termination failure from unsuccessful recovery.

### Input validation and limitations

- Empty or non-square arrays raise errors.
- Nonfinite entries and NULL elements are rejected.
- A NULL array argument produces no rows.
- Diagonal entries must be strictly positive.
- Symmetry uses the shared covariance validation helper.
  Accepted rounding differences are symmetrized.
- Materially indefinite matrices are rejected using
  a numerical spectral tolerance.
- A single valid asset receives weight `1.0`.
- Numerically singular matrices are supported when
  a finite optimum can be verified.
- Singular problems may have multiple optimal portfolios.
- Detected zero-risk portfolios in the normalized covariance
  raise an error because the diversification ratio has no
  finite maximum at working precision.
- Near-perfect negative correlations receive additional
  determinant-based validation using exact integer significand
  products. Unresolvable positive risk produces an explicit
  numerical precision error.
- Extremely ill-conditioned inputs may raise an error
  when double-precision accuracy cannot be established.

The optimizer maximizes diversification for the supplied
covariance estimate, not guaranteed future diversification
or investment returns.

### Reference

Choueifaty, Y., and Coignard, Y. (2008).
[Toward Maximum Diversification](https://doi.org/10.3905/JPM.2008.35.1.40).
*The Journal of Portfolio Management*, 35(1), 40-51.

## Risk decomposition

Once you have weights, this tells you where the risk actually comes from.

For weights `w` and covariance `Sigma`, portfolio volatility is `sigma_p = sqrt(w^T Sigma w)`. Each asset's **marginal** contribution is `(Sigma w)_i / sigma_p`, the change in volatility from a small increase in that weight; its **component** contribution is `w_i` times that; and the **percentage** contribution is the component divided by `sigma_p`.

By Euler's theorem the component contributions sum to the portfolio volatility exactly, and the percentage contributions sum to `1`. That is the check to run when a decomposition looks wrong.

### `pgquant_risk_decomposition(weights DOUBLE PRECISION[], cov_matrix DOUBLE PRECISION[])`
- **Arguments:**
  - `weights`: `N` portfolio weights, intended to sum to `1`.
  - `cov_matrix`: flattened `N x N`.
- **Returns:** `TABLE(asset_index INT, weight DOUBLE PRECISION, marginal_risk_contribution DOUBLE PRECISION, component_risk_contribution DOUBLE PRECISION, pct_risk_contribution DOUBLE PRECISION, portfolio_volatility DOUBLE PRECISION)`, one row per asset, with the same `portfolio_volatility` repeated on each row.
- **Example:**
  ```sql
  SELECT * FROM pgquant_risk_decomposition(
      ARRAY[0.5, 0.5]::double precision[],
      ARRAY[0.04, 0.01, 0.01, 0.05]::double precision[]
  );
  ```
  `asset_index` is `1`-based. With equal weights, the higher-variance asset carries the larger `pct_risk_contribution`, and the two percentages add to `1`.

## Errors

Both mean-variance functions reject an empty `returns` array, a covariance array whose length is not `N * N`, and a risk aversion that is not finite and strictly positive. The unconstrained version also rejects a non-finite risk-free rate, and reports an error if the pseudo-inverse cannot be computed.

`pgquant_risk_parity_optimize` rejects an empty covariance matrix, and `pgquant_hrp_optimize` requires a symmetric matrix with a positive diagonal; a cluster with non-positive variance raises an error rather than producing `NaN` weights.

`pgquant_black_litterman` expects `P` to be `K * N`, `Q` to be `K` and `Omega` to be `K * K`, all consistent with the number of views.

`pgquant_mv_optimize_unconstrained`, `pgquant_mv_optimize_constrained`, `pgquant_risk_parity_optimize`, `pgquant_hrp_optimize`, `pgquant_mdp_optimize`, `pgquant_risk_budget_optimize`, `pgquant_portfolio_var_es` and `pgquant_risk_decomposition` reject an asymmetric covariance matrix with `Covariance matrix must be symmetric.`, and `pgquant_black_litterman` applies the same test to its covariance and to `Omega`, reporting `Omega matrix must be symmetric.`. The test is relative: each pair of mirrored entries may differ by at most `1e-8` times the geometric mean of the two corresponding variances, so rounding is tolerated and a matrix assembled from one triangle of a correlation table, or from a source that rounds each cell independently, is refused.

## Generalized risk budgeting

Risk budgeting extends equal-risk-contribution portfolios by allowing
different target risk contributions for individual assets.

### Functions

- `pgquant_risk_budget_optimize(cov_matrix FLOAT8[], risk_budgets FLOAT8[])`
- `pgq_risk_budget_optimize(cov_matrix FLOAT8[], risk_budgets FLOAT8[])`

Both functions return a `FLOAT8[]` containing positive portfolio weights
in the input asset order.

### Example

~~~sql
SELECT pgquant_risk_budget_optimize(
    cov_matrix => ARRAY[4.0, 0.0, 0.0, 1.0]::float8[],
    risk_budgets => ARRAY[0.9, 0.1]::float8[]
);
~~~

The resulting weights are approximately 0.6 and 0.4. The assets
contribute 90% and 10% of total portfolio variance, respectively.

### Mathematical formulation

For covariance matrix $\Sigma$, positive target budgets $b_i$,
and normalized portfolio weights $w$, the desired condition is

$$
\frac{w_i(\Sigma w)_i}{w^\top \Sigma w}=b_i.
$$

The optimizer solves the strictly convex problem

$$
\min_{x>0}\left(
\frac{1}{2}x^\top\Sigma x-\sum_i b_i\log x_i
\right)
$$

and normalizes the resulting solution to unit total weight.

The implementation uses correlation-space scaling, cyclical coordinate
descent with radial normalization, and a preconditioned Newton fallback
with backtracking line search.

### Input requirements

- Supply a flattened row-major covariance matrix.
- Its length must equal the square of the number of risk budgets.
- Covariance entries must be finite, with strictly positive diagonals.
- The normalized, symmetrized matrix must pass a positive definite
  Cholesky factorization.
- Risk budgets must be finite, strictly positive, and sum to one
  within an absolute tolerance of `1e-12`.
- Paired covariance entries must agree within a correlation-scaled
  absolute tolerance of `1e-8`.
- NULL array arguments return NULL. NULL elements raise errors.

### Accuracy and numerical limitations

Returned weights are independently checked against the original
covariance matrix using compensated arithmetic and fused multiply-add.

The maximum accepted relative risk-budget error is `1e-8`.
Weights must remain strictly positive and sum to one within `1e-12`.

Highly ill-conditioned covariance matrices or extremely unequal
risk budgets may not admit sufficiently accurate representable
floating-point solutions.

Unsupported numerical ranges and failure to certify the result
raise errors rather than returning inaccurate weights.

The solver performs at most 32 coordinate-descent sweeps followed
by at most 80 Newton update iterations.

Dense matrix storage requires quadratic memory. Cholesky
factorization can require cubic time in the number of assets.

The existing `pgquant_risk_parity_optimize` function remains
unchanged and is available for portfolios with equal risk budgets.
