# Portfolio Optimization

This module provides tools for mean-variance portfolio optimization, allowing you to construct optimal weights based on expected returns and covariance matrices. All functions here are also available under the `pgq_` prefix (e.g. `pgquant_mv_optimize_unconstrained` / `pgq_mv_optimize_unconstrained`); the `pgquant_` names are canonical.

### `pgquant_mv_optimize_unconstrained(returns FLOAT[], cov_matrix FLOAT[], risk_free_rate FLOAT, risk_aversion FLOAT)`
Calculates the analytical (closed-form) optimal weights for the risky assets in a mean-variance framework without non-negativity (long-only) constraints.

The solution is computed via:

$$
w = \frac{1}{\lambda} \Sigma^{-1} (\mu - r_f \mathbf{1})
$$

Where $\lambda$ is risk aversion, $\Sigma$ is the covariance matrix, $\mu$ is the expected returns vector, and $r_f$ is the risk-free rate.

- **Arguments:**
  - `returns`: A 1D array of expected returns for the $N$ assets.
  - `cov_matrix`: A flattened 1D array of the $N \times N$ covariance matrix (row-major).
  - `risk_free_rate`: The baseline risk-free rate ($r_f$).
  - `risk_aversion`: The investor's risk aversion parameter ($\lambda > 0$).
- **Returns:** A 1D array (`DOUBLE PRECISION[]`) containing the optimal weights for the risky assets.
- **Note:** Because this is an *unconstrained* optimization, the sum of the returned weights is not guaranteed to be $1.0$, and the weights can be negative (implying short selling). The residual weight $1 - \sum w_i$ is implicitly allocated to the risk-free asset.

```sql
SELECT pgquant_mv_optimize_unconstrained(
    ARRAY[0.10, 0.12],
    ARRAY[0.04, 0.01, 0.01, 0.05],
    0.02,
    2.0
);
```
```text
pgquant_mv_optimize_unconstrained
{0.7894736842105262,0.8421052631578947}
```

### `pgquant_mv_optimize_constrained(returns FLOAT[], cov_matrix FLOAT[], risk_free_rate FLOAT, risk_aversion FLOAT)`

Computes long-only mean-variance portfolio weights using quadratic programming.

- **Arguments:** Same as `pgquant_mv_optimize_unconstrained`.
- **Returns:** Non-negative weights summing to 1.
- **Validation:** All inputs must be finite. Risk aversion must be strictly positive.
- **Numerical precision:** Nonzero covariance entries are preserved. Common linear offsets are removed and small objectives are rescaled without changing the mathematical minimizer.

## Black-Litterman Model

The Black-Litterman model combines market equilibrium returns with subjective investor views to produce stable expected returns, resolving the sensitivity issues of standard mean-variance optimization.

### `pgquant_black_litterman`

Calculates the Black-Litterman posterior expected returns and covariance matrix.

```sql
SELECT * FROM pgquant_black_litterman(
    market_weights => ARRAY[0.5, 0.5],
    cov_matrix => ARRAY[0.04, 0.01, 0.01, 0.05],
    risk_aversion => 2.0,
    tau => 0.05,
    p_matrix => ARRAY[1.0, -1.0], -- 1x2 view matrix
    q_vector => ARRAY[0.05], -- 1x1 view returns
    omega_matrix => ARRAY[0.01] -- 1x1 uncertainty matrix
);
```
```text
expected_returns                          | posterior_covariance
{0.05666666666666667,0.05111111111111112} | {0.041833333333333333,0.010722222222222223,0.010722222222222223,0.05220370370370371}
```
**Returns**: `(expected_returns double precision[], posterior_covariance double precision[])`

### `pgquant_bl_idzorek_omega`

Calibrates the Black-Litterman view uncertainty matrix ($\Omega$) from percentage confidence scores using the closed-form proportional variance method (He & Litterman, 1999; Idzorek, 2005):

$$\Omega_{ii} = \max\left( \tau \frac{1 - c_i}{c_i} (P \Sigma P^T)_{ii}, \, \epsilon \right), \quad \epsilon = 10^{-8}$$

**Boundary Handling & Numerical Stability:**
- **$c_i = 1.0$ (100% confidence):** $\Omega_{ii}$ is bounded below by $\epsilon = 10^{-8}$. This prevents the covariance matrix from becoming singular and ensures Black-Litterman does not discard the view via pseudo-inverse zeroing.
- **$c_i = 0.0$ (0% confidence):** $\Omega_{ii} = 10^6$ (uninformative prior, minimal weight on view).
- **$c_i \in (0.0, 1.0)$:** $\Omega_{ii}$ scales inversely with confidence.
- `market_weights` and `risk_aversion` are accepted for API compatibility with the full numerical implied tilt calibration framework.

```sql
SELECT pgquant_bl_idzorek_omega(
    ARRAY[0.5, 0.5],
    ARRAY[0.04, 0.01, 0.01, 0.05],
    2.0,
    0.05,
    ARRAY[1.0, -1.0],
    ARRAY[0.5] -- 50% confidence in the view
);
```
```text
pgquant_bl_idzorek_omega
{0.0035000000000000005}
```
**Returns**: `double precision[]` (A flattened KxK diagonal $\Omega$ matrix ready to be fed into `pgquant_black_litterman`).

## Risk Parity (Equal Risk Contribution)

Risk parity allocates capital such that the marginal risk contribution of each asset is equal, producing portfolios that are truly diversified by *risk* rather than by capital allocation.

### `pgquant_risk_parity_optimize(cov_matrix FLOAT[])`

Solves the strictly convex Equal Risk Contribution (ERC) formulation:

$$\min_{x > 0} \left( \frac{1}{2} x^T \Sigma x - \sum_{i=1}^N \frac{1}{N} \ln x_i \right)$$

Once optimal $x^*$ is found, the normalized portfolio weights are $w_i = x_i^* / \sum_{j=1}^N x_j^*$.

- **Arguments:**
  - `cov_matrix`: A flattened 1D array of the $N \times N$ covariance matrix (row-major).
- **Returns:** A 1D array (`DOUBLE PRECISION[]`) containing the risk parity weights.

**How it works:** Internally, the optimizer uses **Cyclical Coordinate Descent (CCD)** (Griveau-Billion et al., 2013). Each asset's coordinate update has a closed-form quadratic root:
$$x_i = \frac{-\sum_{j \ne i} \Sigma_{ij} x_j + \sqrt{\left(\sum_{j \ne i} \Sigma_{ij} x_j\right)^2 + 4 \Sigma_{ii} / N}}{2 \Sigma_{ii}}$$
The solver checks each normalized risk contribution against 1/N with a relative tolerance of 1e-6. Nearly offsetting positions may require more iterations. If the bounded iteration budget cannot achieve that accuracy, the function raises a convergence error.

```sql
-- 3-asset risk parity portfolio
SELECT pgquant_risk_parity_optimize(
    ARRAY[
        0.04, 0.006, 0.002,
        0.006, 0.09, 0.009,
        0.002, 0.009, 0.01
    ]
);
-- Result: {0.2903909680407214,0.17740225798981965,0.5322067739694589}

-- End-to-end: compute covariance from returns, then find risk parity weights
WITH cov AS (
    SELECT cov_matrix
    FROM pgquant_sample_cov_matrix($$
        SELECT symbol, date, ret
        FROM (VALUES
            ('A', DATE '2026-01-01',  0.01::double precision),
            ('A', DATE '2026-01-02',  0.02),
            ('A', DATE '2026-01-03', -0.01),
            ('B', DATE '2026-01-01',  0.02),
            ('B', DATE '2026-01-02',  0.01),
            ('B', DATE '2026-01-03', -0.02)
        ) AS returns(symbol, date, ret)
    $$)
)
SELECT pgquant_risk_parity_optimize(cov_matrix) FROM cov;
-- Result: {0.5767679976384092,0.42323200236159075}
```

**Key properties:**
- Higher-variance assets receive lower weights
- Each asset contributes equally to total portfolio risk
- For uncorrelated assets, weights are proportional to $1/\sigma_i$
- The optimizer initializes from the inverse-volatility heuristic


## Hierarchical Risk Parity (HRP)

Hierarchical Risk Parity (López de Prado, 2016, *"Building Diversified Portfolios that Outperform Out of Sample"*, *Journal of Portfolio Management*) constructs a diversified risk allocation without inverting the covariance matrix.

### `pgquant_hrp_optimize(cov_matrix FLOAT[])`

HRP takes the same row-major $N \times N$ covariance array as `pgquant_risk_parity_optimize` (`N >= 2`, length `>= 4`) and executes five steps:

1. Compute the asset correlation matrix $\rho$ from $\Sigma$.
2. Convert correlations into metric distances $d_{ij} = \sqrt{\frac{1}{2}(1 - \rho_{ij})}$.
3. Run agglomerative hierarchical clustering with average linkage (UPGMA).
4. Quasi-diagonalize the asset order from the dendrogram's leaf ordering so correlated assets sit adjacent to one another.
5. Recursively bisect the ordered asset list, computing each half's inverse-variance portfolio variance $\text{Var}_L, \text{Var}_R$ and splitting weight with $\alpha = 1 - \frac{\text{Var}_L}{\text{Var}_L + \text{Var}_R}$.

- **Arguments:**
  - `cov_matrix`: A flattened 1D array of the $N \times N$ covariance matrix (row-major), symmetric with strictly positive diagonal and $N \ge 2$.
- **Returns:** A 1D array (`DOUBLE PRECISION[]`) of non-negative portfolio weights summing to 1.0.
- **Output ordering:** Although clustering reorders assets internally for quasi-diagonalization, the returned vector maps back to the original asset indices: `weights[i]` belongs to row and column `i` of the input `cov_matrix` (1-indexed in SQL).

```sql
-- End-to-end: Ledoit-Wolf shrinkage covariance -> HRP weights
WITH cov AS (
    SELECT cov_matrix
    FROM pgquant_shrinkage_cov_lw_matrix($$
        SELECT symbol, date, ret
        FROM (VALUES
            ('A', DATE '2026-01-01',  0.02::double precision),
            ('A', DATE '2026-01-02',  0.01),
            ('A', DATE '2026-01-03', -0.015),
            ('A', DATE '2026-01-04',  0.012),
            ('B', DATE '2026-01-01',  0.03),
            ('B', DATE '2026-01-02',  0.015),
            ('B', DATE '2026-01-03', -0.02),
            ('B', DATE '2026-01-04',  0.018),
            ('C', DATE '2026-01-01', -0.005),
            ('C', DATE '2026-01-02',  0.004),
            ('C', DATE '2026-01-03',  0.006),
            ('C', DATE '2026-01-04', -0.002)
        ) AS returns(symbol, date, ret)
    $$)
)
SELECT pgquant_hrp_optimize(cov_matrix) FROM cov;
```

**When HRP beats plain risk parity:** Plain Equal Risk Contribution (`pgquant_risk_parity_optimize`) balances individual asset risk contributions using the full covariance matrix, which effectively spreads risk equally across every asset even when several assets are near-duplicates (e.g., five tightly correlated tech stocks alongside one bond ETF) and can be sensitive to estimation error in ill-conditioned covariance matrices. HRP avoids matrix inversion altogether and treats correlated clusters as hierarchical units before splitting within each cluster, delivering more stable out-of-sample allocations when assets have strong sector/factor clustering or $N$ is large relative to history length $T$.


## Portfolio Risk Decomposition & Attribution

After constructing any portfolio (mean-variance, risk parity, or custom), this function decomposes total portfolio risk into per-asset contributions.

### `pgquant_risk_decomposition(weights FLOAT[], cov_matrix FLOAT[])`

For a portfolio with weights $w$ and covariance matrix $\Sigma$:

| Metric | Formula | Interpretation |
|--------|---------|----------------|
| **Portfolio Volatility** | $\sigma_p = \sqrt{w^T \Sigma w}$ | Total portfolio risk |
| **Marginal Risk Contribution (MRC)** | $\text{MRC}_i = \frac{(\Sigma w)_i}{\sigma_p}$ | How much an infinitesimal increase in $w_i$ increases $\sigma_p$ |
| **Component Risk Contribution (CRC)** | $\text{CRC}_i = w_i \times \text{MRC}_i$ | Absolute contribution of asset $i$ to $\sigma_p$ |
| **Percentage Contribution (PCT)** | $\text{PCT}_i = \frac{\text{CRC}_i}{\sigma_p}$ | Fraction of total risk attributable to asset $i$ |

**Euler Identity:** By Euler's theorem for homogeneous functions, $\sum_i \text{CRC}_i = \sigma_p$ exactly.

- **Arguments:**
  - `weights`: A 1D array of portfolio weights (length $N$, must sum to 1.0).
  - `cov_matrix`: A flattened 1D array of the $N \times N$ covariance matrix (row-major).
- **Returns:** A set of rows with columns `(asset_index, weight, marginal_risk_contribution, component_risk_contribution, pct_risk_contribution, portfolio_volatility)`.

```sql
-- Basic 2-asset decomposition
SELECT * FROM pgquant_risk_decomposition(
    weights => ARRAY[0.6, 0.4],
    cov_matrix => ARRAY[0.04, 0.015, 0.015, 0.09]
) ORDER BY asset_index;
-- asset_index | weight | marginal_risk_contribution | component_risk_contribution | pct_risk_contribution | portfolio_volatility
-- 1 | 0.6 | 0.15811388300841897 | 0.09486832980505137 | 0.5 | 0.18973665961010275
-- 2 | 0.4 | 0.23717082451262847 | 0.09486832980505139 | 0.5000000000000001 | 0.18973665961010275

-- Verify Euler identity
SELECT
    SUM(component_risk_contribution) AS sum_crc,
    MAX(portfolio_volatility) AS port_vol
FROM pgquant_risk_decomposition(
    ARRAY[0.6, 0.4],
    ARRAY[0.04, 0.015, 0.015, 0.09]
);
-- sum_crc ≈ port_vol (exact equality to machine precision)
-- sum_crc: 0.18973665961010278; port_vol: 0.18973665961010275

-- Verify risk parity produces equal contributions
WITH rp AS (
    SELECT pgquant_risk_parity_optimize(
        ARRAY[0.04, 0.006, 0.002, 0.006, 0.09, 0.009, 0.002, 0.009, 0.01]
    ) AS weights
)
SELECT * FROM pgquant_risk_decomposition(
    (SELECT weights FROM rp),
    ARRAY[0.04, 0.006, 0.002, 0.006, 0.09, 0.009, 0.002, 0.009, 0.01]
) ORDER BY asset_index;
-- All pct_risk_contribution values should be ≈ 0.333 (1/3)
-- asset_index | weight | marginal_risk_contribution | component_risk_contribution | pct_risk_contribution | portfolio_volatility
-- 1 | 0.2903909680407214 | 0.12560639556680547 | 0.03647496280075042 | 0.33333333333333387 | 0.10942488840225108
-- 2 | 0.17740225798981965 | 0.20560596699306655 | 0.036474962800750334 | 0.3333333333333331 | 0.10942488840225108
-- 3 | 0.5322067739694589 | 0.06853532233102219 | 0.03647496280075034 | 0.33333333333333315 | 0.10942488840225108

-- Find concentrated risk positions
SELECT asset_index, pct_risk_contribution
FROM pgquant_risk_decomposition(
    ARRAY[0.25, 0.25, 0.25, 0.25],
    ARRAY[0.04, 0.01, 0.005, 0.002,
          0.01, 0.09, 0.008, 0.003,
          0.005, 0.008, 0.01, 0.002,
          0.002, 0.003, 0.002, 0.0064]
)
WHERE pct_risk_contribution > 0.30
ORDER BY pct_risk_contribution DESC, asset_index;
-- asset_index | pct_risk_contribution
-- 2 | 0.5377906976744187
```
