<div align="center">
  <img src="assets/logo.jpg" alt="pgQuant Logo" width="300"/>
  <h1>pgQuant</h1>
  <p><strong>The quant toolkit Postgres never had</strong></p>

  [![Release](https://img.shields.io/github/v/release/pranshu05/pgQuant?style=flat-square)](https://github.com/pranshu05/pgQuant/releases)
  [![Build Status](https://img.shields.io/github/actions/workflow/status/pranshu05/pgQuant/ci.yml?branch=main&style=flat-square)](https://github.com/pranshu05/pgQuant/actions)
  [![PostgreSQL](https://img.shields.io/badge/PostgreSQL-15%20%7C%2016%20%7C%2017%20%7C%2018-336791?style=flat-square&logo=postgresql)](https://postgresql.org)
  [![Rust](https://img.shields.io/badge/Rust-stable-black?style=flat-square&logo=rust)](https://rust-lang.org)
  [![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg?style=flat-square)](https://opensource.org/licenses/MIT)
  [![Discord](https://img.shields.io/badge/Discord-join%20the%20server-5865F2?style=flat-square&logo=discord&logoColor=white)](https://discord.gg/Nnq4js8MYW)
</div>

pgQuant is a PostgreSQL extension written in Rust with `pgrx` that brings quantitative finance primitives into SQL, running directly on the price and returns tables you already have.

## Features

**Returns** ([docs/returns.md](docs/returns.md))
- `pgquant_simple_returns` and `pgquant_log_returns` over a price query, plus the single-pair `pgquant_simple_return` / `pgquant_log_return`.
- Weighted portfolio return series and compounded equity curves from a price query (`pgquant_portfolio_returns`).
- `pgquant_cumulative_simple_return`, `pgquant_cumulative_log_return`, `pgquant_annualize_simple`, `pgquant_annualize_log`.

**Risk** ([docs/risk.md](docs/risk.md))
- Value at Risk and expected shortfall: historical (`pgquant_var_historical`, `pgquant_es_historical`), filtered historical simulation (`pgquant_var_fhs`, `pgquant_es_fhs`), Gaussian (`pgquant_var_gaussian`, `pgquant_es_gaussian`), Student-t (`pgquant_var_t`, `pgquant_es_t`), and Cornish-Fisher with skew and excess kurtosis (`pgquant_var_cf`, `pgquant_es_cf`).
- Extreme value theory (EVT) tail VaR and ES using peaks over threshold and a generalized Pareto fit (`pgquant_evt_tail`).
- Gaussian VaR and ES of a portfolio from its weights and a covariance matrix (`pgquant_portfolio_var_es`).
- Seeded Monte Carlo portfolio VaR and ES with Student-t innovations (`pgquant_mc_portfolio_var_es`).
- Rolling VaR and ES over a window (`pgquant_rolling_var_es`), rolling Sharpe (`pgquant_rolling_sharpe`), rolling benchmark correlation (`pgquant_rolling_corr`), rolling skewness and excess kurtosis (`pgquant_rolling_moments`), and backtesting for VaR (`pgquant_var_backtest`) and ES (`pgquant_es_backtest`).
- Age-weighted historical VaR and ES, so recent observations count for more (`pgquant_var_es_age_weighted`).
- Autocorrelation function with approximate confidence bands (`pgquant_autocorr`).
- Ljung-Box test for autocorrelation in returns or in squared returns (`pgquant_ljung_box`).
- Historical ES split across the assets of a portfolio, with marginal and component contributions (`pgquant_es_decomposition`).
- Drawdown and risk-adjusted ratios: `pgquant_max_drawdown`, `pgquant_drawdown_stats`, `pgquant_calmar`, `pgquant_sharpe`, `pgquant_sortino`, `pgquant_alpha`, `pgquant_beta`, `pgquant_tracking_error`, `pgquant_information_ratio`.
- Growth-optimal position sizing from a return series (`pgquant_kelly_fraction`).
- Jarque-Bera normality test with skewness, excess kurtosis and a chi-squared p-value (`pgquant_jarque_bera`).
- Augmented Dickey-Fuller test for a unit root, with MacKinnon critical values (`pgquant_adf_test`).

**Volatility** ([docs/volatility.md](docs/volatility.md))
- Rolling volatility with a configurable window (`pgquant_rolling_vol`).
- EWMA volatility and its lambda estimated by maximum likelihood (`pgquant_ewma_vol`, `pgquant_ewma_lambda_mle`).
- GARCH(1,1) estimation with normal or Student-t innovations (`pgquant_garch11_normal`, `pgquant_garch11_t`).

**Covariance** ([docs/covariance.md](docs/covariance.md))
- Sample covariance, flattened or as a matrix (`pgquant_sample_cov`, `pgquant_sample_cov_matrix`).
- Rolling sample covariance matrices over aligned observation windows (`pgquant_rolling_cov_matrix`).
- Ledoit-Wolf shrinkage towards a scaled identity and towards constant correlation (`pgquant_shrinkage_cov_lw`, `pgquant_shrinkage_cov_lw_matrix`, `pgquant_shrinkage_cov_cc`).
- Oracle Approximating Shrinkage (`pgquant_shrinkage_cov_oas`, `pgquant_shrinkage_cov_oas_matrix`).
- Random matrix theory covariance cleaning using Marchenko-Pastur eigenvalue clipping (`pgquant_cov_rmt`, `pgquant_rmt_spectrum`).
- EWMA (RiskMetrics-style) covariance (`pgquant_ewma_cov`, `pgquant_ewma_cov_matrix`).
- Spectral covariance diagnostics for PSD classification, numerical rank, eigenvalues and conditioning (`pgquant_covariance_diagnostics`).
- Nearest correlation matrix repair by Higham's alternating projections, for correlation matrices that are not positive semidefinite (`pgquant_nearest_correlation`).

**Factors** ([docs/factors.md](docs/factors.md))
- Cross-sectional portfolio sorts (`pgquant_portfolio_sort`) and SMB, HML, WML and combined factor construction (`pgquant_construct_smb`, `pgquant_construct_hml`, `pgquant_construct_wml`, `pgquant_construct_ff_factors`).
- Factor regression with alpha, loadings, t-stats, p-values and R-squared (`pgquant_factor_regression`, `pgquant_factor_regression_stats`).

**Portfolio optimization** ([docs/optimization.md](docs/optimization.md))
- Unconstrained and long-only constrained mean-variance optimization (`pgquant_mv_optimize_unconstrained`, `pgquant_mv_optimize_constrained`).
- Black-Litterman posterior returns and covariance, with Idzorek view confidences (`pgquant_black_litterman`, `pgquant_bl_idzorek_omega`).
- Risk parity and hierarchical risk parity (`pgquant_risk_parity_optimize`, `pgquant_hrp_optimize`).
- Generalized risk budgeting (`pgquant_risk_budget_optimize`).
- Maximum diversification (`pgquant_mdp_optimize`).
- Risk decomposition into marginal and component contributions (`pgquant_risk_decomposition`).

**Derivatives** ([docs/derivatives.md](docs/derivatives.md))
- European option pricing with the Black-Scholes-Merton model including a continuous dividend yield (`pgquant_bs_price`), Greeks (`pgquant_bs_greeks`), and implied volatility (`pgquant_implied_volatility`).
- American call/put pricing with the Cox-Ross-Rubinstein binomial tree (`pgquant_binomial_american`).

**Fixed income** ([docs/fixed-income.md](docs/fixed-income.md))
- Fixed-coupon bond pricing (`pgquant_bond_price`), yield to maturity (`pgquant_bond_ytm`), Macaulay duration, modified duration and convexity (`pgquant_bond_duration`), Nelson-Siegel / Nelson-Siegel-Svensson yield curve fitting and evaluation (`pgquant_ns_fit`, `pgquant_ns_yield`, `pgquant_nss_fit`, `pgquant_nss_yield`), zero-coupon curve bootstrap from bond prices (`pgquant_bootstrap_curve`), and linear or shape-preserving cubic interpolation at arbitrary tenors (`pgquant_curve_interp`).

## Installation

### One-line script (Linux)

The install script reads your `pg_config`, picks the matching pre-compiled binary from the latest release, verifies its SHA-256 checksum against the release's `SHA256SUMS` file, and copies it into place.

Required commands: `pg_config`, `curl`, `jq`, `sha256sum`, and `unzip`.

The installer aborts before extraction or installation if the checksum is missing, invalid, or does not match the downloaded archive. Releases without a `SHA256SUMS` file are not supported by the installer.

```bash
curl -fsSL https://raw.githubusercontent.com/pranshu05/pgQuant/main/install.sh | bash
```

Then enable the extension in the database you want to use it from:

```sql
CREATE EXTENSION pgquant;
```

The script supports PostgreSQL 15 through 18 on Linux. Pre-compiled binaries are not published for other operating systems or architectures, so use the source build below there.

### From a release zip

1. Download the zip for your PostgreSQL major version from [Releases](https://github.com/pranshu05/pgQuant/releases) (for example `pgquant-v0.7.21-pg17-linux-amd64.zip`).
2. Unzip it and copy the files into your PostgreSQL directories:

   ```bash
   unzip pgquant-v0.7.21-pg17-linux-amd64.zip

   PG_LIB=$(pg_config --pkglibdir)
   PG_EXT=$(pg_config --sharedir)/extension

   sudo cp pgquant.so "$PG_LIB/"
   sudo cp pgquant.control pgquant--*.sql "$PG_EXT/"
   ```

3. Enable the extension:

   ```sql
   CREATE EXTENSION pgquant;
   ```

### From source

Needs the Rust toolchain, `cargo-pgrx` 0.16.0, and PostgreSQL development headers.

```bash
git clone https://github.com/pranshu05/pgQuant.git
cd pgQuant

cargo install --locked cargo-pgrx --version "=0.16.0"
cargo pgrx init

cargo pgrx install --release
```

## Quickstart

Every function that works on a time series takes a SQL query string and reads its result, so pgQuant never owns a schema. The query must return `symbol, date, value` (prices for the return functions, returns for everything downstream), ordered by symbol and date.

```sql
CREATE EXTENSION IF NOT EXISTS pgquant;

-- Any table with (symbol, date, price) works. A small synthetic one to start with:
CREATE TEMP TABLE prices AS
SELECT symbol,
       DATE '2026-01-01' + i AS date,
       (100 + 10 * sin(i * drift) + i * drift)::double precision AS price
FROM generate_series(1, 60) AS g(i)
CROSS JOIN (VALUES
    ('ALFA',  0.3::float8),
    ('BETA', -0.2::float8),
    ('GAMA',  0.5::float8)
) AS t(symbol, drift);

-- Simple returns straight out of the price query.
CREATE TEMP TABLE rets AS
SELECT * FROM pgquant_simple_returns(
    'SELECT symbol, date, price FROM prices ORDER BY symbol, date'
);

-- Historical one-day 95% VaR and expected shortfall for one ticker.
SELECT round(pgquant_var_historical(r, 0.95)::numeric, 6) AS var_95,
       round(pgquant_es_historical(r, 0.95)::numeric, 6)   AS es_95
FROM (SELECT array_agg(simple_return ORDER BY date) AS r
      FROM rets WHERE symbol = 'ALFA') AS t;

-- Ledoit-Wolf shrinkage covariance across the three tickers.
SELECT * FROM pgquant_shrinkage_cov_lw(
    'SELECT symbol, date, simple_return FROM rets ORDER BY date, symbol'
);
```

`examples/` has a longer [runnable demo](examples/README.md) with a CSV of synthetic prices, covariance output and risk-parity weights.

## Documentation

| Area | Docs |
| --- | --- |
| Returns | [docs/returns.md](docs/returns.md) |
| Risk (VaR, ES, drawdown, ratios) | [docs/risk.md](docs/risk.md) |
| Volatility (rolling, EWMA, GARCH) | [docs/volatility.md](docs/volatility.md) |
| Covariance and shrinkage | [docs/covariance.md](docs/covariance.md) |
| Factor construction and regression | [docs/factors.md](docs/factors.md) |
| Portfolio optimization | [docs/optimization.md](docs/optimization.md) |
| Derivatives | [docs/derivatives.md](docs/derivatives.md) |

### `pgq_` aliases

Every function is exported under both the `pgquant_` and the `pgq_` prefix (`pgquant_sharpe` / `pgq_sharpe`, `pgquant_log_returns` / `pgq_log_returns`, and so on), with identical arguments, defaults and results. The `pgquant_` names are the documented ones and the examples use them.

`pgq` is also the name of an older PostgreSQL queueing extension. If both are installed in the same schema the `pgq_` names can clash; in that case use the `pgquant_` names.

## Contributing

Issues and pull requests are welcome. [CONTRIBUTING.md](CONTRIBUTING.md) covers the workflow: discuss larger changes in an issue first, add both Rust unit tests and `#[pg_test]` integration tests, and update `docs/` alongside the code. The [Code of Conduct](CODE_OF_CONDUCT.md) applies to all project spaces.

If you want an issue, comment on it and wait for it to be assigned before you start; keep one open issue at a time.

## Community

Join the Discord for questions, help with an issue, or to talk about the project: **https://discord.gg/Nnq4js8MYW**

Bugs and feature requests go in [GitHub Issues](https://github.com/pranshu05/pgQuant/issues), longer questions in [GitHub Discussions](https://github.com/pranshu05/pgQuant/discussions).

## Background

I started this project from **SC453: Applied Quantitative Finance**, taught by [Prof. Jayanth R Varma](https://github.com/jrvarma), together with my experience writing PostgreSQL extensions. The aim is to take the models from the classroom and run them on real data inside the database instead of exporting it to a notebook.

## License

[MIT](LICENSE).
