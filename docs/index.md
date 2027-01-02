# pgQuant

**The quant toolkit Postgres never had.**

pgQuant is a PostgreSQL extension written in Rust with `pgrx`. It brings quantitative finance primitives — returns, risk, volatility, covariance, factor construction, portfolio optimization and option pricing — into SQL, running directly on the price and returns tables you already have.

It never owns a schema. Every function that needs data takes a SQL query string, reads its result, and returns a table or a value, so it works with whatever tables you already keep.

## Install

Linux, PostgreSQL 15 through 18, pre-compiled binary:

```bash
curl -fsSL https://raw.githubusercontent.com/pranshu05/pgQuant/main/install.sh | bash
```

Then, in the database you want to use it from:

```sql
CREATE EXTENSION pgquant;

-- Which version is installed, e.g. "pgquant 0.20.0".
SELECT pgquant_version();
```

The script needs `pg_config`, `curl`, `jq`, `sha256sum` and `unzip`, and verifies the downloaded archive against the release's `SHA256SUMS` before installing it.

Release zips for each PostgreSQL major version, and the `cargo-pgrx` build from source, are covered in the [installation section of the README](https://github.com/pranshu05/pgQuant#installation).

## Quickstart

The data convention is one query returning `symbol, date, value`: prices for the return functions, returns for everything downstream. Rows are sorted internally by `symbol` and `date`, so the supplied `ORDER BY` only affects readability.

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

A longer runnable demo, with a CSV of synthetic prices, covariance output and risk-parity weights, lives in [`examples/`](https://github.com/pranshu05/pgQuant/tree/main/examples).

## Modules

| Area | What it covers | Docs |
| --- | --- | --- |
| Returns | Simple and log returns over a price query, cumulative returns, annualization | [Returns](returns.md) |
| Risk | VaR and ES (historical, Gaussian, Student-t, Cornish-Fisher), age-weighted historical VaR and ES, EVT tail risk (peaks over threshold, generalized Pareto), ES risk contributions per asset, rolling VaR/ES and rolling Sharpe, VaR and ES backtesting, drawdown, Sharpe, Sortino, Calmar, alpha, beta, tracking error, information ratio, Kelly fraction, Jarque-Bera normality, Ljung-Box autocorrelation, augmented Dickey-Fuller stationarity test | [Risk](risk.md) |
| Volatility | Rolling volatility, EWMA with maximum-likelihood lambda, GARCH(1,1) with normal or Student-t innovations | [Volatility](volatility.md) |
| Covariance | Sample, rolling, Ledoit-Wolf shrinkage towards scaled identity and constant correlation, EWMA, RMT eigenvalue clipping, spectral covariance diagnostics | [Covariance](covariance.md) |
| Factors | Cross-sectional portfolio sorts, SMB/HML/WML and combined Fama-French factors, factor regressions | [Factors](factors.md) |
| Optimization | Mean-variance (unconstrained and long-only), Black-Litterman with Idzorek confidences, risk parity, hierarchical risk parity, generalized risk budgeting, maximum diversification, risk decomposition | [Optimization](optimization.md) |
| Derivatives | Black-Scholes-Merton with a continuous dividend yield, Greeks, implied volatility, Cox-Ross-Rubinstein American pricing | [Derivatives](derivatives.md) |
| Fixed Income | Fixed-coupon bond pricing, yield to maturity, Macaulay and modified duration, convexity, Nelson-Siegel and Nelson-Siegel-Svensson fit and evaluation, zero-coupon curve bootstrap | [Fixed Income](fixed-income.md) |

## `pgquant_` and `pgq_`

Every function is exported under both the `pgquant_` and the `pgq_` prefix (`pgquant_sharpe` / `pgq_sharpe`, `pgquant_log_returns` / `pgq_log_returns`, and so on), with identical arguments, defaults and results. The `pgquant_` names are the documented ones and every example here uses them.

`pgq` is also the name of an older PostgreSQL queueing extension. If both are installed in the same schema the `pgq_` names can clash; use the `pgquant_` names there.

## Elsewhere

- Source, issues and discussions: [github.com/pranshu05/pgQuant](https://github.com/pranshu05/pgQuant)
- Releases and pre-compiled binaries: [github.com/pranshu05/pgQuant/releases](https://github.com/pranshu05/pgQuant/releases)
- Discord, for questions and help with an issue: [discord.gg/Nnq4js8MYW](https://discord.gg/Nnq4js8MYW)
- Contributing guide: [CONTRIBUTING.md](https://github.com/pranshu05/pgQuant/blob/main/CONTRIBUTING.md)
