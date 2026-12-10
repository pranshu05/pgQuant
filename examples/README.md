# Runnable SQL demo

This example uses synthetic, fictional daily prices for four tickers over 129
weekdays (2026-01-01 through 2026-06-30). The dataset was created for this
repository and is distributed under the repository's [MIT license](../LICENSE).
It is not market data or investment advice.

## Run

Install pgQuant 0.7.2 or later for your PostgreSQL version, create a fresh
database, and run the following from the repository root. Replace `demo_db`
with its name and add connection options such as `-h`, `-p`, or `-U` as needed.
The scripts use temporary tables, so both files must run in the same session.

```sh
psql -X -d demo_db -v ON_ERROR_STOP=1 -c 'CREATE EXTENSION pgquant;' -f examples/load.sql -f examples/demo.sql
```

`load.sql` loads the CSV into a temporary table. `demo.sql` calculates simple
returns, historical one-day 95% VaR and expected shortfall for ALFA, the
Ledoit-Wolf shrinkage covariance matrix, and risk-parity weights using that
matrix in alphabetical ticker order. VaR and ES are loss estimates in daily
return units, not currency amounts.

## Expected output

Verified with pgQuant 0.7.2 and PostgreSQL 17.12. Values are rounded for
display; small platform-dependent differences are possible.

```text
 symbol | return_count | mean_daily_return
--------+--------------+------------------
 ALFA   |          128 |          0.000242
 BRAV   |          128 |          0.000264
 CRUX   |          128 |          0.000290
 DUNE   |          128 |          0.000266

  var_95  |  es_95
----------+----------
 0.007898 | 0.008148

 symbol1 | symbol2 | covariance
---------+---------+------------
 ALFA    | ALFA    | 0.00002171
 ALFA    | BRAV    | 0.00001583
 ALFA    | CRUX    | 0.00002152
 ALFA    | DUNE    | 0.00002767
 BRAV    | ALFA    | 0.00001583
 BRAV    | BRAV    | 0.00003787
 BRAV    | CRUX    | 0.00002870
 BRAV    | DUNE    | 0.00003711
 CRUX    | ALFA    | 0.00002152
 CRUX    | BRAV    | 0.00002870
 CRUX    | CRUX    | 0.00005876
 CRUX    | DUNE    | 0.00004475
 DUNE    | ALFA    | 0.00002767
 DUNE    | BRAV    | 0.00003711
 DUNE    | CRUX    | 0.00004475
 DUNE    | DUNE    | 0.00008371

 symbol |  weight
--------+----------
 ALFA   | 0.352160
 BRAV   | 0.265344
 CRUX   | 0.211001
 DUNE   | 0.171495
```
