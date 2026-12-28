use pgrx::prelude::*;
use pgrx::Array;

/// Computes the nearest correlation matrix in the Frobenius norm.
#[pg_extern(strict)]
pub fn pgquant_nearest_correlation(
    input_matrix: Array<'_, f64>,
    tolerance: default!(f64, 0.000000000001),
    max_iterations: default!(i32, 4000),
) -> TableIterator<
    'static,
    (
        name!(corr_matrix, Vec<f64>),
        name!(iterations, i32),
        name!(frobenius_distance, f64),
    ),
> {
    let values: Vec<f64> = input_matrix
        .iter()
        .map(|value| {
            value
                .unwrap_or_else(|| pgrx::error!("Correlation matrix must not contain NULL values."))
        })
        .collect();

    pgrx::check_for_interrupts!();

    let result =
        super::nearest_correlation::compute_nearest_correlation(&values, tolerance, max_iterations)
            .unwrap_or_else(|error| pgrx::error!("{}", error));

    pgrx::check_for_interrupts!();

    TableIterator::once((
        result.corr_matrix,
        result.iterations,
        result.frobenius_distance,
    ))
}

#[cfg(feature = "pg_test")]
#[pg_schema]
mod tests {
    use super::*;

    #[pg_test]
    fn pg_nearest_correlation_default_repair() {
        assert_eq!(
            Spi::get_one::<bool>(
                "SELECT
                    cardinality(corr_matrix) = 4
                    AND corr_matrix[1] = 1.0
                    AND abs(corr_matrix[2] - 1.0) < 1e-12
                    AND abs(corr_matrix[3] - 1.0) < 1e-12
                    AND corr_matrix[4] = 1.0
                    AND iterations > 0
                    AND iterations <= 4000
                    AND abs(frobenius_distance - sqrt(0.08::float8)) < 1e-12
                 FROM pgquant_nearest_correlation(
                    ARRAY[1.0, 1.2, 1.2, 1.0]::float8[]
                 )"
            )
            .unwrap(),
            Some(true)
        );
    }

    #[pg_test]
    fn pg_nearest_correlation_alias_equivalence() {
        assert_eq!(
            Spi::get_one::<bool>(
                "WITH a AS (
                    SELECT * FROM pgquant_nearest_correlation(
                        ARRAY[1.0, 1.2, 1.2, 1.0]::float8[]
                    )
                 ), b AS (
                    SELECT * FROM pgq_nearest_correlation(
                        ARRAY[1.0, 1.2, 1.2, 1.0]::float8[]
                    )
                 )
                 SELECT
                    (SELECT count(*) FROM a) = 1
                    AND (SELECT count(*) FROM b) = 1
                    AND NOT EXISTS (
                        SELECT * FROM a EXCEPT ALL SELECT * FROM b
                    )
                    AND NOT EXISTS (
                        SELECT * FROM b EXCEPT ALL SELECT * FROM a
                    )"
            )
            .unwrap(),
            Some(true)
        );
    }

    #[pg_test]
    fn pg_nearest_correlation_named_arguments() {
        assert_eq!(
            Spi::get_one::<bool>(
                "SELECT
                    corr_matrix = ARRAY[1.0, 1.0, 1.0, 1.0]::float8[]
                    AND iterations = 0
                    AND frobenius_distance = 0.0
                    AND pg_typeof(corr_matrix) = 'float8[]'::regtype
                    AND pg_typeof(iterations) = 'integer'::regtype
                    AND pg_typeof(frobenius_distance) = 'float8'::regtype
                 FROM pgquant_nearest_correlation(
                    input_matrix => ARRAY[1.0, 1.0, 1.0, 1.0]::float8[],
                    tolerance => 1e-12,
                    max_iterations => 4000
                 )"
            )
            .unwrap(),
            Some(true)
        );
    }

    #[pg_test]
    fn pg_nearest_correlation_null_arguments() {
        assert_eq!(
            Spi::get_one::<bool>(
                "SELECT
                    (SELECT count(*) FROM pgquant_nearest_correlation(
                        NULL::float8[]
                    )) = 0
                    AND
                    (SELECT count(*) FROM pgquant_nearest_correlation(
                        ARRAY[1.0]::float8[], NULL::float8, 4000
                    )) = 0
                    AND
                    (SELECT count(*) FROM pgq_nearest_correlation(
                        ARRAY[1.0]::float8[], 1e-12, NULL::integer
                    )) = 0"
            )
            .unwrap(),
            Some(true)
        );
    }

    #[pg_test(error = "Correlation matrix must not contain NULL values.")]
    fn pg_nearest_correlation_null_element() {
        Spi::run(
            "SELECT * FROM pgquant_nearest_correlation(
                ARRAY[1.0, NULL, NULL, 1.0]::float8[]
            )",
        )
        .unwrap();
    }

    #[pg_test(error = "Correlation matrix length must be a perfect square.")]
    fn pg_nearest_correlation_invalid_shape() {
        Spi::run(
            "SELECT * FROM pgquant_nearest_correlation(
                ARRAY[1.0, 2.0, 3.0]::float8[]
            )",
        )
        .unwrap();
    }

    #[pg_test(error = "Correlation matrix must be symmetric.")]
    fn pg_nearest_correlation_asymmetric() {
        Spi::run(
            "SELECT * FROM pgquant_nearest_correlation(
                ARRAY[1.0, 0.2, 0.8, 1.0]::float8[]
            )",
        )
        .unwrap();
    }

    #[pg_test(error = "Tolerance must be finite and strictly between zero and one.")]
    fn pg_nearest_correlation_invalid_tolerance() {
        Spi::run(
            "SELECT * FROM pgquant_nearest_correlation(
                ARRAY[1.0]::float8[], 1.0, 4000
            )",
        )
        .unwrap();
    }

    #[pg_test(error = "Nearest correlation repair failed to converge.")]
    fn pg_nearest_correlation_iteration_limit() {
        Spi::run(
            "SELECT * FROM pgquant_nearest_correlation(
                ARRAY[1.0, 1.2, 1.2, 1.0]::float8[],
                1e-12, 1
            )",
        )
        .unwrap();
    }

    #[pg_test]
    fn pg_nearest_correlation_array_storage_order() {
        assert_eq!(
            Spi::get_one::<bool>(
                "SELECT
                    (SELECT corr_matrix
                     FROM pgquant_nearest_correlation(
                        ARRAY[[1.0, 1.2], [1.2, 1.0]]::float8[]
                     ))
                    =
                    (SELECT corr_matrix
                     FROM pgquant_nearest_correlation(
                        ARRAY[1.0, 1.2, 1.2, 1.0]::float8[]
                     ))"
            )
            .unwrap(),
            Some(true)
        );
    }
}
