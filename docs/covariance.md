# Covariance

A covariance matrix says how a panel of assets moves together, and it is the input to almost everything else in pgQuant: portfolio optimization needs one, risk decomposition needs one, and any weighted portfolio's volatility is a quadratic form in it. This module provides several estimators, from the plain sample matrix to exponentially weighted and shrunk estimates.

The choice between them is a choice about how much to trust the sample. With more assets than observations the sample matrix is singular and the optimizer will produce weights you did not intend, which is what the shrinkage estimators exist to prevent.

All functions here also exist under the `pgq_` prefix. The `pgquant_` names are the documented ones.

## The return panel convention

Every function on this page takes a `TEXT` query returning three columns: `(symbol TEXT, date DATE, return DOUBLE PRECISION or NUMERIC)`. Unlike the price functions, these read returns, not prices.

Two things happen to that result before any maths:

- **Alignment.** Only dates where *every* symbol has an observation are used. If ALFA trades on a date BETA does not, that date is dropped for both. This is list-wise deletion, and it is what makes the matrix square and well defined.
- **Ordering.** Symbols are sorted alphabetically, and that order defines the rows and columns of the matrix and the order of the `symbols` array. You never have to match names to indices by hand; read them back from the `symbols` column.

```sql
CREATE TEMP TABLE rets AS
SELECT * FROM pgquant_simple_returns($$SELECT symbol, date, price FROM prices$$);

SELECT * FROM pgquant_sample_cov($$SELECT symbol, date, simple_return FROM rets$$);
```

## The two output shapes

Most estimators come in two forms, and they contain the same numbers.

- **Long form**, from `pgquant_sample_cov` and friends: one row per ordered pair, `(symbol1 TEXT, symbol2 TEXT, covariance DOUBLE PRECISION)`. A panel of three assets produces nine rows, including the mirrored pairs: the row `(ALFA, BETA)` and the row `(BETA, ALFA)` carry the same number.
- **Matrix form**, from the `_matrix` variants: one row holding `(symbols TEXT[], cov_matrix DOUBLE PRECISION[])`, where the array is the whole `N x N` matrix flattened row by row.

The flattened array is a PostgreSQL array, so it is **1-based**: entry `(i, j)` of the zero-based matrix sits at position `i * N + j + 1`. With three symbols, the diagonal variances are at positions 1, 5 and 9.

```sql
WITH m AS (
    SELECT * FROM pgquant_sample_cov_matrix($$SELECT symbol, date, simple_return FROM rets$$)
)
SELECT symbols[1] AS first_symbol,
       cov_matrix[1] AS its_variance,
       cov_matrix[2] AS its_covariance_with_second,
       cov_matrix[5] AS second_variance
FROM m;
```

Matrix form is what the optimization functions take, since they expect a flat array in exactly this order.

## Sample covariance

The sample covariance is the textbook estimator: centre each column on its mean, take cross-products, divide by `T - 1`. The `T - 1` denominator is the unbiased choice for a sample drawn from a larger population.

Centring is done by shifting each column by its first value before subtracting the mean. That matters in floating point: a series of nearly identical decimals can lose its entire variance if you subtract two large raw moments instead.

### `pgquant_sample_cov(query TEXT)`
- **Arguments:** `query`, returning `(symbol, date, return)`.
- **Returns:** `TABLE(symbol1 TEXT, symbol2 TEXT, covariance DOUBLE PRECISION)`, `N * N` rows.
- **Example:** above. Read `(ALFA, ALFA)` as ALFA's variance and `(ALFA, BETA)` as its covariance with BETA.

### `pgquant_sample_cov_matrix(query TEXT)`
- **Arguments:** as above.
- **Returns:** `TABLE(symbols TEXT[], cov_matrix DOUBLE PRECISION[])`, one row.
- **Example:**
  ```sql
  SELECT symbols, cov_matrix
  FROM pgquant_sample_cov_matrix($$SELECT symbol, date, simple_return FROM rets$$);
  ```

## Shrinkage

The sample matrix is unbiased but noisy: it has `N(N+1)/2` free numbers estimated from `T` observations, and when `N` is a large fraction of `T` the noise dominates. Shrinkage trades a little bias for a lot of stability by pulling the sample matrix towards a structured target:

`Sigma_shrunk = lambda * target + (1 - lambda) * sample`

where `lambda` is estimated from the data rather than chosen. Shrinkage can improve conditioning, although degenerate inputs may remain singular.

Two targets are available:

- **Scaled identity**, `mu * I`, where `mu` is the average variance (the trace over `N`). Shrinking towards it pulls all correlations towards zero. Ledoit-Wolf estimates the shrinkage intensity using the Schaefer-Strimmer finite-sample variance estimator.
- **Constant correlation**, where every off-diagonal correlation is replaced by the average correlation while the variances are kept. Use it when you believe assets are broadly correlated but not in a specific pattern.

### `pgquant_shrinkage_cov_lw(query TEXT)`
- **Arguments:** `query`, returning `(symbol, date, return)`.
- **Returns:** `TABLE(symbol1 TEXT, symbol2 TEXT, covariance DOUBLE PRECISION)`.
- **Example:**
  ```sql
  SELECT * FROM pgquant_shrinkage_cov_lw($$SELECT symbol, date, simple_return FROM rets$$);
  ```
  Compare a diagonal entry against `pgquant_sample_cov`: shrinkage moves the variances slightly and the covariances much more, because that is where the noise was.

### `pgquant_shrinkage_cov_lw_matrix(query TEXT)`
- **Arguments:** as above.
- **Returns:** `TABLE(symbols TEXT[], cov_matrix DOUBLE PRECISION[])`.
- **Example:**
  ```sql
  SELECT cov_matrix FROM pgquant_shrinkage_cov_lw_matrix(
      $$SELECT symbol, date, simple_return FROM rets$$
  );
  ```

### Oracle Approximating Shrinkage (OAS)

OAS shrinks the sample covariance S towards a scaled identity
target mu * I, where mu is the average sample variance.

The estimator follows equations (22) and (23) of Chen et al.
It retains the finite-dimensional correction terms and uses
T - 1 for both sample covariance normalization and effective
sample size after centering.

For N assets, let n = T - 1. The shrinkage intensity is:

    rho = min(1, ((1 - 2/N) * trace(S^2) + trace(S)^2)
          / ((n + 1 - 2/N) * (trace(S^2) - trace(S)^2/N)))

The shrinkage denominator is evaluated using the squared
Frobenius distance from the identity target to avoid cancellation.

Returns are shifted and scaled before covariance accumulation.
For extreme differences in asset scales, the implementation uses
separate column normalization to preserve representable cross-covariances
that could otherwise underflow during global normalization.
The original shrinkage intensity formula remains unchanged.

OAS requires at least two assets and three overlapping dates.
Duplicate observations and non-finite returns are rejected.
Empty queries return no rows. Constant panels produce a zero
covariance matrix, which remains singular. Extremely small values
are subject to floating-point underflow, and arithmetic overflow
is rejected.

OAS complements Ledoit-Wolf rather than replacing it. Reach for Ledoit-Wolf when you want an intensity estimated from the data without a distributional assumption, which holds up better on returns with fat tails. Reach for OAS when the panel is short relative to the number of symbols and a Gaussian prior is acceptable: its intensity is derived under that assumption and it shrinks hardest exactly where the sample matrix is noisiest, so on the same panel the two can differ by a lot, and OAS is usually the stronger of the two when `T / N` is small.

Reference: [Chen et al. (2010)](https://arxiv.org/abs/0907.4698),
DOI: [10.1109/TSP.2010.2053029](https://doi.org/10.1109/TSP.2010.2053029).

#### `pgquant_shrinkage_cov_oas(query TEXT)`

Returns a table containing symbol1, symbol2 and covariance.
Alias: `pgq_shrinkage_cov_oas`.

#### `pgquant_shrinkage_cov_oas_matrix(query TEXT)`

Returns symbols and a flattened row-major covariance matrix.
Alias: `pgq_shrinkage_cov_oas_matrix`.

### `pgquant_shrinkage_cov_cc(query TEXT)`
- **Arguments:** `query`, returning `(symbol, date, return)`.
- **Returns:** `TABLE(symbol1 TEXT, symbol2 TEXT, covariance DOUBLE PRECISION)`.
- **Example:**
  ```sql
  SELECT * FROM pgquant_shrinkage_cov_cc($$SELECT symbol, date, simple_return FROM rets$$);
  ```
  It needs a strictly positive, finite variance for every symbol; a constant series makes the correlations undefined and raises an error rather than returning `NaN`.

## Random matrix theory covariance cleaning

Random matrix theory (RMT) separates potentially informative eigenvalues from sampling noise.

For N symbols and T aligned dates, the Marchenko-Pastur upper edge is:

`lambda_plus = (1 + sqrt(N / T))^2`

Eigenvalues above this edge are retained. The remaining eigenvalues are replaced by their arithmetic mean, preserving the correlation trace during clipping.

The reconstructed correlation matrix is normalized to unit diagonal before restoring the original sample standard deviations. This preserves individual asset variances up to floating-point rounding. Renormalization slightly perturbs the clipped eigenvalue spectrum. The trace-preservation guarantee applies to the correlation matrix at the clipping step, not to the covariance trace.

### `pgquant_cov_rmt(query TEXT)`

- Returns `TABLE(symbol1 TEXT, symbol2 TEXT, covariance DOUBLE PRECISION)`.
- Returns one row per ordered symbol pair.
- Alias: `pgq_cov_rmt`.

Example:

    SELECT * FROM pgquant_cov_rmt(
        $$SELECT symbol, date, simple_return FROM rets$$
    );

### `pgquant_rmt_spectrum(query TEXT)`

Returns one row containing:

- `lambda_plus DOUBLE PRECISION`: Marchenko-Pastur upper edge.
- `n_signal INTEGER`: number of signal eigenvalues.
- `n_noise INTEGER`: number of noise eigenvalues.
- `n_symbols INTEGER`: number of symbols.
- `n_dates INTEGER`: number of aligned dates.

Alias: `pgq_rmt_spectrum`.

Example:

    SELECT * FROM pgquant_rmt_spectrum(
        $$SELECT symbol, date, simple_return FROM rets$$
    );

Both functions require at least two symbols, positive finite sample variances and N < T. Duplicate symbol/date pairs, NULL and non-finite returns are rejected. Empty input returns no rows.

When all eigenvalues are classified as noise, the cleaned correlation matrix becomes the identity matrix up to numerical rounding.

References:

- Laloux et al. (1999), Noise Dressing of Financial Correlation Matrices.
- Bun, Bouchaud and Potters (2017), Cleaning large correlation matrices: tools from random matrix theory.


## Rolling covariance

A single matrix summarises the whole sample. A rolling one gives you a matrix per date, so you can watch correlations move.

Each row is computed from a window of aligned dates using mergeable centred moments, the same technique the rolling volatility uses, so a series with a large common level does not lose its covariance to cancellation.

### `pgquant_rolling_cov_matrix(query TEXT, window INTEGER)`
- **Arguments:** `query`, returning `(symbol, date, return)`; `window`, the number of aligned dates per matrix. Must be greater than `1`.
- **Returns:** `TABLE(date DATE, symbols TEXT[], cov_matrix DOUBLE PRECISION[])`, one row per date from the `window`-th aligned date onward.
- **Example:**
  ```sql
  SELECT date, symbols, cov_matrix
  FROM pgquant_rolling_cov_matrix($$SELECT symbol, date, simple_return FROM rets$$, 5)
  ORDER BY date;
  ```
  The `date` column is the last date in the window. All covariance estimators reject duplicate `(symbol, date)` pairs before alignment. All covariance estimators also reject non-finite returns before alignment.

## EWMA covariance

The exponentially weighted matrix gives the newest date the most weight, with weights `lambda^(T-1-t)` normalised to sum to one, then multiplies by `1 / (1 - sum(w^2))` so that it matches the `1 / (T - 1)` sample convention as `lambda` approaches one.

At the default `0.94`, roughly the last fifty observations carry most of the weight. Lower `lambda` makes the matrix react faster and jumpier.

### `pgquant_ewma_cov(query TEXT, lambda DOUBLE PRECISION DEFAULT 0.94)`
- **Arguments:** `query`, returning `(symbol, date, return)`; `lambda`, strictly between `0` and `1`, default `0.94`.
- **Returns:** `TABLE(symbol1 TEXT, symbol2 TEXT, covariance DOUBLE PRECISION)`.
- **Example:**
  ```sql
  SELECT * FROM pgquant_ewma_cov($$SELECT symbol, date, simple_return FROM rets$$, 0.97);
  ```

### `pgquant_ewma_cov_matrix(query TEXT, lambda DOUBLE PRECISION DEFAULT 0.94)`
- **Arguments:** as above.
- **Returns:** `TABLE(symbols TEXT[], cov_matrix DOUBLE PRECISION[])`.
- **Example:**
  ```sql
  SELECT cov_matrix FROM pgquant_ewma_cov_matrix(
      $$SELECT symbol, date, simple_return FROM rets$$, 0.97
  );
  ```

## Covariance diagnostics

Covariance matrices may be singular or poorly conditioned, particularly
when the number of assets is large relative to the number of observations.
Spectral diagnostics help identify these properties before risk analysis
or portfolio optimization.

### `pgquant_covariance_diagnostics(cov_matrix DOUBLE PRECISION[])`

Accepts covariance entries in flattened row-major storage order.
The number of elements must be a nonzero perfect square.
Array shape metadata and lower bounds do not affect interpretation.

Returns one row for a valid non-NULL argument:

| Column | Type | Description |
| --- | --- | --- |
| dimension | INTEGER | Inferred matrix dimension. |
| status | TEXT | Spectral classification. |
| is_psd | BOOLEAN | Whether the matrix is PSD within tolerance. |
| numerical_rank | INTEGER | Eigenvalues with absolute magnitude above the threshold. |
| min_eigenvalue | DOUBLE PRECISION | Smallest computed eigenvalue in the original scale. |
| max_eigenvalue | DOUBLE PRECISION | Largest computed eigenvalue in the original scale. |
| condition_number | DOUBLE PRECISION | Maximum to minimum eigenvalue ratio for numerically positive definite matrices; NULL otherwise. |
| relative_tolerance | DOUBLE PRECISION | Dimensionless relative spectral tolerance. |

The corresponding alias is `pgq_covariance_diagnostics`.

Example:

    SELECT *
    FROM pgquant_covariance_diagnostics(
        ARRAY[1.0, 0.0, 0.0, 4.0]::double precision[]
    );

The matrix has numerical rank 2, eigenvalues 1 and 4, and
condition number 4.

A symmetric matrix is not necessarily positive semidefinite:

    SELECT *
    FROM pgquant_covariance_diagnostics(
        ARRAY[
            1.0, 0.9, 0.9,
            0.9, 1.0, -0.9,
            0.9, -0.9, 1.0
        ]::double precision[]
    );

Its eigenvalues are approximately -0.8, 1.9 and 1.9.
The result is `non_psd`, with rank 3 and a NULL condition number.

The function also accepts the flattened matrix returned by covariance
estimators such as `pgquant_shrinkage_cov_oas_matrix`.

### Numerical classification

The matrix is normalized using its largest absolute entry.
The relative tolerance is eight times the matrix dimension times
machine epsilon. The spectral threshold is this relative tolerance
multiplied by the largest absolute normalized eigenvalue.

- `positive_definite`: smallest eigenvalue exceeds the threshold.
- `non_psd`: smallest eigenvalue is below the negative threshold.
- `numerically_singular`: neither of the above.

Numerical rank counts eigenvalues whose absolute magnitudes exceed
the threshold, including negative eigenvalues for non-PSD matrices.

A zero matrix has rank zero and is numerically singular.
Small negative eigenvalues within tolerance may be classified as PSD.
The classification is numerical, not a proof of exact PSD.

Condition numbers are returned only for numerically positive definite
matrices. NULL does not necessarily imply mathematical singularity.

### Validation and numerical limits

- Empty arrays, nonsquare flattened lengths, NULL elements and nonfinite
  values raise errors.
- A NULL array argument produces no rows.
- Symmetry uses the same tolerance as `pgquant_portfolio_var_es`:
  the absolute difference between paired entries must not exceed
  `1e-8` times the geometric mean of the absolute diagonal entries.
  This symmetry tolerance is separate from the spectral tolerance
  used for classification and numerical rank.
- `pgquant_risk_parity_optimize` and `pgquant_hrp_optimize` currently
  use an absolute symmetry tolerance of `1e-10`.
- Differences within the symmetry tolerance are averaged before
  decomposition. Larger asymmetries raise errors.
- Normalization that rounds a nonzero entry to zero raises an error.
- Eigenvalue overflow, unrepresentable nonzero rescaled eigenvalues and
  eigensolver non-convergence raise errors.

Dense spectral decomposition has cubic computational complexity and
quadratic matrix storage in the usual dense-matrix complexity model.
The eigensolver has a finite iteration budget.

The function diagnoses matrices without changing existing portfolio
risk or optimization behavior.

## Nearest correlation matrix

The pgquant_nearest_correlation function approximates the nearest
correlation matrix in the Frobenius norm using Higham's modified
alternating projections algorithm with Dykstra's correction.

A final feasibility normalization and numerical PSD verification
ensure that the result satisfies the documented feasibility criterion.

### SQL interface

    pgquant_nearest_correlation(
        input_matrix DOUBLE PRECISION[],
        tolerance DOUBLE PRECISION DEFAULT 1e-12,
        max_iterations INTEGER DEFAULT 4000
    )

The input follows the flattened row-major matrix convention.
PostgreSQL array elements are read in storage order; array dimension
metadata is not used to determine the square matrix shape.
Pass a one-dimensional row-major array for clarity.

| Column | Type | Description |
|---|---|---|
| corr_matrix | DOUBLE PRECISION[] | Repaired correlation matrix |
| iterations | INTEGER | Number of repair iterations |
| frobenius_distance | DOUBLE PRECISION | Distance from the original input |

The pgq_nearest_correlation alias has the same signature and behavior.

### Example

    SELECT *
    FROM pgquant_nearest_correlation(
        ARRAY[1.0, 1.2, 1.2, 1.0]::DOUBLE PRECISION[]
    );

The repaired matrix is numerically equivalent to [1, 1, 1, 1],
with a Frobenius distance of approximately 0.282842712475.

### Numerical behavior and limitations

- Exactly symmetric unit-diagonal matrices satisfying the numerical
  PSD criterion are returned unchanged with zero iterations and zero
  Frobenius distance.
- Following covariance diagnostics, a matrix is numerically PSD when
  its minimum eigenvalue is at least minus eight times the matrix
  dimension, machine epsilon and the spectral radius. This criterion
  is separate from the user-supplied convergence tolerance.
  Small negative eigenvalues within this bound may be accepted.
- Tolerance must be finite and strictly between zero and one.
  It controls the relative convergence residual, not a direct
  bound on the distance to the exact minimizer.
- The iteration limit must be positive.
- Paired entries differing by at most 1e-8 in absolute correlation
  units are averaged. Larger asymmetries raise errors. The test is
  absolute here rather than relative because a correlation matrix has
  a unit diagonal, so the geometric mean of any two variances is one
  and the two forms agree; the optimizers take general covariance
  matrices, which is why they use the relative version.
- Pass a correlation matrix, not a covariance matrix. The diagonal
  is replaced with one, so a covariance matrix comes back as a
  correlation matrix with no other sign of the mix-up than a
  `frobenius_distance` that looks far too large for the change.
- Input diagonal entries are replaced with one before iteration,
  because their contribution to the squared objective is constant.
- Distance is calculated against the original input, including
  changes to diagonal entries and tolerated asymmetries.
- Empty arrays, nonsquare lengths, NULL elements and nonfinite
  input values raise errors.
- NULL SQL arguments produce no rows.
- Numerical failure or exhaustion of the iteration limit raises
  an error instead of returning an unconverged matrix.
- Repaired matrices may remain singular.
- Dense eigendecomposition has cubic cost in matrix dimension,
  and difficult inputs may require many iterations.

This function repairs matrix feasibility rather than performing
statistical noise reduction.

Reference: N. J. Higham (2002), Computing the nearest correlation
matrix - a problem from finance.

https://doi.org/10.1093/imanum/22.3.329

## Errors

All covariance estimators reject non-finite input returns (`NaN`, positive infinity, and negative infinity) before date alignment, including observations on dates that would otherwise be excluded. The error identifies the corresponding covariance estimator.

Every function on this page needs at least two symbols and raises an error if the query returns fewer.

The number of overlapping dates matters too, and the minimum differs: the sample and EWMA estimators need two, while the shrinkage estimators require at least three. Too few dates raises an error naming the minimum rather than returning a matrix built from nothing.

`lambda` must be strictly between `0` and `1`, for the same reason as in the volatility module.

## A note on scale

Covariance entries are in squared return units. If your returns are daily decimals, a variance of `0.0002` is a daily standard deviation of about 1.4%. The optimization functions do not annualize anything for you; if you annualize the matrix, scale every entry by the number of periods per year, variances and covariances alike.
