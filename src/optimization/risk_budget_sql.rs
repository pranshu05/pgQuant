use super::risk_budget::compute_risk_budget;
use pgrx::prelude::*;
use pgrx::Array;

/// Computes long-only portfolio weights for prescribed risk contributions.
///
/// The covariance matrix is flattened in row-major order.
/// Risk budgets must be finite, strictly positive, and sum to one.
/// Returned weights are verified against the original covariance matrix.
#[pg_extern(strict)]
pub fn pgquant_risk_budget_optimize(
    cov_matrix: Array<'_, f64>,
    risk_budgets: Array<'_, f64>,
) -> Vec<f64> {
    let covariance: Vec<f64> = cov_matrix
        .iter()
        .map(|value| {
            value.unwrap_or_else(|| pgrx::error!("Covariance matrix must not contain NULL values."))
        })
        .collect();

    let budgets: Vec<f64> = risk_budgets
        .iter()
        .map(|value| {
            value.unwrap_or_else(|| pgrx::error!("Risk budgets must not contain NULL values."))
        })
        .collect();

    pgrx::check_for_interrupts!();

    let result = compute_risk_budget(&covariance, &budgets)
        .unwrap_or_else(|error| pgrx::error!("{}", error));

    pgrx::check_for_interrupts!();

    result
}

#[cfg(feature = "pg_test")]
#[pg_schema]
mod tests {
    use super::*;

    fn assert_sql(query: &str) {
        assert_eq!(Spi::get_one::<bool>(query).unwrap(), Some(true));
    }

    #[pg_test]
    fn pg_risk_budget_sql_named_arguments() {
        assert_sql(
            "SELECT cardinality(w) = 2
                AND abs(w[1] - 0.6) < 1e-8
                AND abs(w[2] - 0.4) < 1e-8
                AND pg_typeof(w) = 'float8[]'::regtype
             FROM (
                SELECT pgquant_risk_budget_optimize(
                    cov_matrix => ARRAY[4,0,0,1]::float8[],
                    risk_budgets => ARRAY[0.9,0.1]::float8[]
                ) AS w
             ) t",
        );
    }

    #[pg_test]
    fn pg_risk_budget_sql_alias_equivalence() {
        assert_sql(
            "SELECT pgquant_risk_budget_optimize(
                ARRAY[4,1,1,1]::float8[],
                ARRAY[0.8,0.2]::float8[]
             ) = pgq_risk_budget_optimize(
                ARRAY[4,1,1,1]::float8[],
                ARRAY[0.8,0.2]::float8[]
             )",
        );
    }

    #[pg_test]
    fn pg_risk_budget_sql_equal_budget_compatibility() {
        assert_sql(
            "WITH result AS (
                SELECT
                    pgquant_risk_budget_optimize(
                        ARRAY[4,1,1,1]::float8[],
                        ARRAY[0.5,0.5]::float8[]
                    ) AS actual,
                    pgquant_risk_parity_optimize(
                        ARRAY[4,1,1,1]::float8[]
                    ) AS expected
             )
             SELECT
                abs(actual[1] - expected[1]) < 1e-6
                AND abs(actual[2] - expected[2]) < 1e-6
             FROM result",
        );
    }

    #[pg_test]
    fn pg_risk_budget_sql_matches_risk_parity_three_assets() {
        assert_sql(
            "WITH input AS (
                SELECT ARRAY[
                    0.04, 0.006, 0.002,
                    0.006, 0.09, 0.009,
                    0.002, 0.009, 0.01
                ]::float8[] AS cov
             ), result AS (
                SELECT
                    pgquant_risk_budget_optimize(
                        cov, array_fill(1.0::float8 / 3.0, ARRAY[3])
                    ) AS actual,
                    pgquant_risk_parity_optimize(cov) AS expected
                FROM input
             )
             SELECT cardinality(actual) = 3
                AND cardinality(expected) = 3
                AND abs(actual[1] - expected[1]) < 1e-6
                AND abs(actual[2] - expected[2]) < 1e-6
                AND abs(actual[3] - expected[3]) < 1e-6
             FROM result",
        );
    }

    #[pg_test]
    fn pg_risk_budget_sql_null_arguments() {
        assert_sql(
            "SELECT
                pgquant_risk_budget_optimize(
                    NULL::float8[], ARRAY[1.0]::float8[]
                ) IS NULL
                AND pgquant_risk_budget_optimize(
                    ARRAY[1.0]::float8[], NULL::float8[]
                ) IS NULL
                AND pgq_risk_budget_optimize(
                    NULL::float8[], NULL::float8[]
                ) IS NULL",
        );
    }

    #[pg_test(error = "Covariance matrix must not contain NULL values.")]
    fn pg_risk_budget_sql_null_covariance_element() {
        Spi::run(
            "SELECT pgquant_risk_budget_optimize(
                ARRAY[1,NULL,NULL,1]::float8[],
                ARRAY[0.5,0.5]::float8[]
            )",
        )
        .unwrap();
    }

    #[pg_test(error = "Risk budgets must not contain NULL values.")]
    fn pg_risk_budget_sql_null_budget_element() {
        Spi::run(
            "SELECT pgquant_risk_budget_optimize(
                ARRAY[1,0,0,1]::float8[],
                ARRAY[0.5,NULL]::float8[]
            )",
        )
        .unwrap();
    }

    #[pg_test(error = "Covariance dimensions must match risk budgets.")]
    fn pg_risk_budget_sql_invalid_dimensions() {
        Spi::run(
            "SELECT pgquant_risk_budget_optimize(
                ARRAY[1,0,1]::float8[],
                ARRAY[0.5,0.5]::float8[]
            )",
        )
        .unwrap();
    }

    #[pg_test(error = "Risk budgets must sum to one.")]
    fn pg_risk_budget_sql_invalid_sum() {
        Spi::run(
            "SELECT pgquant_risk_budget_optimize(
                ARRAY[1,0,0,1]::float8[],
                ARRAY[0.6,0.6]::float8[]
            )",
        )
        .unwrap();
    }

    #[pg_test(error = "Risk budgets must be finite and strictly positive.")]
    fn pg_risk_budget_sql_zero_budget() {
        Spi::run(
            "SELECT pgquant_risk_budget_optimize(
                ARRAY[1,0,0,1]::float8[],
                ARRAY[0,1]::float8[]
            )",
        )
        .unwrap();
    }

    #[pg_test(error = "Covariance matrix must be positive definite.")]
    fn pg_risk_budget_sql_singular_covariance() {
        Spi::run(
            "SELECT pgquant_risk_budget_optimize(
                ARRAY[1,1,1,1]::float8[],
                ARRAY[0.5,0.5]::float8[]
            )",
        )
        .unwrap();
    }
}
