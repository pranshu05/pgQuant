# Covariance

This module contains functions for computing the sample and shrinkage covariance matrices of an asset panel. All functions here are also available under the `pgq_` prefix (e.g. `pgquant_sample_cov` / `pgq_sample_cov`); the `pgquant_` names are canonical.

### `pgquant_sample_cov(query TEXT)`
Computes the sample covariance matrix for a panel of returns using list-wise deletion (only dates where all queried symbols have data are included). 

- **Arguments:**
  - `query`: A string containing a SQL query that returns exactly three columns: `(symbol TEXT, date DATE, return DOUBLE PRECISION or NUMERIC)`.
- **Returns:** A flattened table with columns `(symbol1 TEXT, symbol2 TEXT, covariance DOUBLE PRECISION)`.
- **Example:**
  ```sql
  WITH rets AS (SELECT * FROM pgquant_log_returns('SELECT symbol, date, price FROM my_prices'))
  SELECT * FROM pgquant_sample_cov('SELECT symbol, date, log_return FROM rets');
  ```

### `pgquant_shrinkage_cov_lw(query TEXT)`
Computes the Ledoit-Wolf shrinkage covariance matrix towards a scaled identity target ($F = \mu I$, where $\mu = \operatorname{tr}(S)/N$). This is useful when the number of observations is comparable to or smaller than the number of assets, making the sample covariance matrix ill-conditioned. The optimal shrinkage intensity $\lambda \in [0, 1]$ is computed analytically using the finite-sample unbiased variance estimator for sample covariance entries (Schäfer & Strimmer, 2005; Ledoit & Wolf, 2004):

$$\Sigma_{\text{shrunk}} = \lambda (\mu I) + (1 - \lambda) S, \qquad \lambda = \operatorname{clamp}\!\left(\frac{\sum_{i,j} \widehat{\operatorname{Var}}(s_{ij})}{\sum_{i,j} (s_{ij} - f_{ij})^2},\; 0,\; 1\right)$$

where $\widehat{\operatorname{Var}}(s_{ij}) = \frac{T}{(T - 1)^3} \sum_{t=1}^{T} (w_{t,ij} - \bar{w}_{ij})^2$ for centered returns $w_{t,ij} = (r_{t,i} - \bar{r}_i)(r_{t,j} - \bar{r}_j)$.

- **Arguments:**
  - `query`: A string containing a SQL query that returns exactly three columns: `(symbol TEXT, date DATE, return DOUBLE PRECISION or NUMERIC)`.
- **Returns:** A flattened table with columns `(symbol1 TEXT, symbol2 TEXT, covariance DOUBLE PRECISION)`.
- **Example:**
  ```sql
  WITH rets AS (SELECT * FROM pgquant_log_returns('SELECT symbol, date, price FROM my_prices'))
  SELECT * FROM pgquant_shrinkage_cov_lw('SELECT symbol, date, log_return FROM rets');
  ```
