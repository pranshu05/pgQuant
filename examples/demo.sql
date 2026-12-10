-- Calculate returns once; the first observation of each ticker has no return.
CREATE TEMP TABLE demo_returns AS
SELECT * FROM pgquant_simple_returns(
    'SELECT symbol, date, price FROM prices ORDER BY symbol, date'
);

SELECT symbol, count(*) AS return_count,
       round(avg(simple_return)::numeric, 6) AS mean_daily_return
FROM demo_returns GROUP BY symbol ORDER BY symbol;

-- Historical one-day loss estimates for ALFA at 95% confidence.
SELECT round(pgquant_var_historical(r, 0.95)::numeric, 6) AS var_95,
       round(pgquant_es_historical(r, 0.95)::numeric, 6) AS es_95
FROM (SELECT array_agg(simple_return ORDER BY date) AS r
      FROM demo_returns WHERE symbol = 'ALFA') AS ticker;

-- Store the actual shrinkage covariance output for display and optimization.
CREATE TEMP TABLE demo_covariance AS
SELECT * FROM pgquant_shrinkage_cov_lw(
    'SELECT symbol, date, simple_return FROM demo_returns ORDER BY date, symbol'
);

SELECT symbol1, symbol2, round(covariance::numeric, 8) AS covariance
FROM demo_covariance ORDER BY symbol1, symbol2;

-- Flatten row-major in the same alphabetical ticker order used to label weights.
WITH matrix AS (
    SELECT array_agg(covariance ORDER BY symbol1, symbol2) AS cov
    FROM demo_covariance
), weights AS (
    SELECT pgquant_risk_parity_optimize(cov) AS w FROM matrix
), symbols AS (
    SELECT DISTINCT symbol1 AS symbol FROM demo_covariance
)
SELECT symbol, round(weight::numeric, 6) AS weight
FROM (SELECT symbol, row_number() OVER (ORDER BY symbol) AS position FROM symbols) s
JOIN weights ON true
CROSS JOIN LATERAL unnest(w) WITH ORDINALITY AS u(weight, position)
WHERE s.position = u.position ORDER BY symbol;
