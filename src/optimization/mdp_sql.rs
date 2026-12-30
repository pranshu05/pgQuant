use super::mdp::compute_mdp;
use pgrx::prelude::*;
use pgrx::Array;

/// Computes long-only maximum diversification portfolio weights.
///
/// The covariance matrix must be flattened in row-major order.
/// Numerically singular covariance matrices are supported when
/// a verified finite optimum can be obtained.
///
/// Returns one row per asset using one-based asset indices.
#[pg_extern(strict)]
pub fn pgquant_mdp_optimize(
    cov_matrix: Array<'_, f64>,
) -> Result<TableIterator<'static, (name!(asset_index, i32), name!(weight, f64))>, pgrx::spi::Error>
{
    let covariance: Vec<f64> = cov_matrix
        .iter()
        .map(|value| {
            value.unwrap_or_else(|| pgrx::error!("Covariance matrix must not contain NULL values."))
        })
        .collect();

    pgrx::check_for_interrupts!();

    let weights = compute_mdp(&covariance).unwrap_or_else(|error| pgrx::error!("{}", error));

    pgrx::check_for_interrupts!();

    let rows: Vec<_> = weights
        .into_iter()
        .enumerate()
        .map(|(index, weight)| ((index + 1) as i32, weight))
        .collect();

    Ok(TableIterator::new(rows))
}

#[cfg(feature = "pg_test")]
#[pg_schema]
mod tests {
    use super::*;

    fn assert_sql(query: &str) {
        assert_eq!(Spi::get_one::<bool>(query).unwrap(), Some(true));
    }

    #[pg_test]
    fn pg_mdp_diagonal_named_argument() {
        assert_sql(
            "SELECT count(*) = 2
                AND array_agg(asset_index ORDER BY asset_index) = ARRAY[1,2]
                AND bool_and(
                    abs(weight - CASE asset_index
                        WHEN 1 THEN 1.0/3.0
                        ELSE 2.0/3.0 END) < 1e-8
                )
                AND bool_and(pg_typeof(weight) = 'float8'::regtype)
             FROM pgquant_mdp_optimize(
                cov_matrix => ARRAY[0.04,0,0,0.01]::float8[]
             )",
        );
    }

    #[pg_test]
    fn pg_mdp_identity() {
        assert_sql(
            "SELECT count(*) = 3
                AND bool_and(abs(weight - 1.0/3.0) < 1e-8)
             FROM pgquant_mdp_optimize(
                ARRAY[1,0,0,0,1,0,0,0,1]::float8[]
             )",
        );
    }

    #[pg_test]
    fn pg_mdp_single_asset() {
        assert_sql(
            "SELECT count(*) = 1
                AND bool_and(asset_index = 1 AND weight = 1.0)
             FROM pgquant_mdp_optimize(
                ARRAY[0.04]::float8[]
             )",
        );
    }

    #[pg_test]
    fn pg_mdp_portfolio_constraints() {
        assert_sql(
            "SELECT count(*) = 3
                AND abs(sum(weight) - 1.0) < 1e-10
                AND bool_and(weight >= 0.0)
                AND array_agg(asset_index ORDER BY asset_index)
                    = ARRAY[1,2,3]
             FROM pgquant_mdp_optimize(
                ARRAY[
                    0.04,0.006,0.002,
                    0.006,0.09,0.009,
                    0.002,0.009,0.01
                ]::float8[]
             )",
        );
    }

    #[pg_test]
    fn pg_mdp_diversification_ratio() {
        assert_sql(
            "WITH result AS (
                SELECT array_agg(weight ORDER BY asset_index) AS w
                FROM pgquant_mdp_optimize(
                    ARRAY[
                        0.04,0.006,0.002,
                        0.006,0.09,0.009,
                        0.002,0.009,0.01
                    ]::float8[]
                )
             )
             SELECT
                power(0.2*w[1]+0.3*w[2]+0.1*w[3],2)
                /
                (
                    0.04*w[1]*w[1]
                    +0.09*w[2]*w[2]
                    +0.01*w[3]*w[3]
                    +0.012*w[1]*w[2]
                    +0.004*w[1]*w[3]
                    +0.018*w[2]*w[3]
                ) >= 0.36/0.174 - 1e-8
             FROM result",
        );
    }

    #[pg_test]
    fn pg_mdp_alias_equivalence() {
        assert_sql(
            "SELECT
                (
                    SELECT array_agg(weight ORDER BY asset_index)
                    FROM pgquant_mdp_optimize(
                        ARRAY[4,1,1,1]::float8[]
                    )
                )
                =
                (
                    SELECT array_agg(weight ORDER BY asset_index)
                    FROM pgq_mdp_optimize(
                        ARRAY[4,1,1,1]::float8[]
                    )
                )",
        );
    }

    #[pg_test]
    fn pg_mdp_singular_positive_risk() {
        assert_sql(
            "SELECT count(*) = 2
                AND abs(sum(weight) - 1.0) < 1e-10
                AND bool_and(weight >= 0.0)
             FROM pgquant_mdp_optimize(
                ARRAY[1,1,1,1]::float8[]
             )",
        );
    }

    #[pg_test]
    fn pg_mdp_null_argument() {
        assert_sql(
            "SELECT
                (SELECT count(*) FROM
                    pgquant_mdp_optimize(NULL::float8[])) = 0
                AND
                (SELECT count(*) FROM
                    pgq_mdp_optimize(NULL::float8[])) = 0",
        );
    }

    #[pg_test(error = "Covariance matrix must not contain NULL values.")]
    fn pg_mdp_null_element() {
        Spi::run(
            "SELECT * FROM pgquant_mdp_optimize(
                ARRAY[1,NULL,NULL,1]::float8[]
             )",
        )
        .unwrap();
    }

    #[pg_test(error = "Covariance matrix must be symmetric.")]
    fn pg_mdp_asymmetric() {
        Spi::run(
            "SELECT * FROM pgquant_mdp_optimize(
                ARRAY[1,0.2,0.5,1]::float8[]
             )",
        )
        .unwrap();
    }
}
