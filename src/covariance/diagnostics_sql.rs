use super::diagnostics::compute_covariance_diagnostics;
use pgrx::prelude::*;
use pgrx::Array;

/// Reports spectral diagnostics for a row-major flattened covariance matrix.
///
/// Positive semidefiniteness and numerical rank are evaluated within a
/// scale-aware floating-point tolerance. The condition number is returned
/// only for numerically positive definite matrices.
#[pg_extern(strict)]
#[allow(clippy::type_complexity)]
pub fn pgquant_covariance_diagnostics(
    cov_matrix: Array<'_, f64>,
) -> TableIterator<
    'static,
    (
        name!(dimension, i32),
        name!(status, String),
        name!(is_psd, bool),
        name!(numerical_rank, i32),
        name!(min_eigenvalue, f64),
        name!(max_eigenvalue, f64),
        name!(condition_number, Option<f64>),
        name!(relative_tolerance, f64),
    ),
> {
    let values: Vec<f64> = cov_matrix
        .iter()
        .map(|value| {
            value.unwrap_or_else(|| pgrx::error!("Covariance matrix must not contain NULL values."))
        })
        .collect();

    pgrx::check_for_interrupts!();

    let result =
        compute_covariance_diagnostics(&values).unwrap_or_else(|error| pgrx::error!("{}", error));

    pgrx::check_for_interrupts!();

    TableIterator::once((
        result.dimension,
        result.status.as_str().to_string(),
        result.status.is_psd(),
        result.numerical_rank,
        result.min_eigenvalue,
        result.max_eigenvalue,
        result.condition_number,
        result.relative_tolerance,
    ))
}

#[cfg(feature = "pg_test")]
#[pg_schema]
mod tests {
    use super::*;

    fn assert_sql(query: &str) {
        assert_eq!(Spi::get_one::<bool>(query).unwrap(), Some(true));
    }

    #[pg_test]
    fn pg_diagnostics_positive_definite() {
        assert_sql(
            "SELECT dimension = 2
                AND status = 'positive_definite'
                AND is_psd
                AND numerical_rank = 2
                AND min_eigenvalue = 1.0
                AND max_eigenvalue = 4.0
                AND condition_number = 4.0
                AND relative_tolerance > 0.0
                AND pg_typeof(dimension) = 'integer'::regtype
                AND pg_typeof(status) = 'text'::regtype
                AND pg_typeof(is_psd) = 'boolean'::regtype
                AND pg_typeof(min_eigenvalue) = 'float8'::regtype
             FROM pgquant_covariance_diagnostics(
                 cov_matrix => ARRAY[1.0, 0.0, 0.0, 4.0]::float8[]
             )",
        );
    }

    #[pg_test]
    fn pg_diagnostics_singular_and_zero() {
        assert_sql(
            "SELECT
                (SELECT status = 'numerically_singular'
                    AND is_psd
                    AND numerical_rank = 1
                    AND condition_number IS NULL
                    AND abs(min_eigenvalue) < 1e-12
                    AND abs(max_eigenvalue - 2.0) < 1e-12
                 FROM pgquant_covariance_diagnostics(
                    ARRAY[1.0, 1.0, 1.0, 1.0]::float8[]
                 ))
                AND
                (SELECT status = 'numerically_singular'
                    AND is_psd
                    AND numerical_rank = 0
                    AND min_eigenvalue = 0.0
                    AND max_eigenvalue = 0.0
                    AND condition_number IS NULL
                 FROM pgquant_covariance_diagnostics(
                    ARRAY[0.0, 0.0, 0.0, 0.0]::float8[]
                 ))",
        );
    }

    #[pg_test]
    fn pg_diagnostics_non_psd() {
        assert_sql(
            "SELECT dimension = 3
                AND status = 'non_psd'
                AND NOT is_psd
                AND numerical_rank = 3
                AND abs(min_eigenvalue + 0.8) < 1e-12
                AND abs(max_eigenvalue - 1.9) < 1e-12
                AND condition_number IS NULL
             FROM pgquant_covariance_diagnostics(
                ARRAY[
                    1.0, 0.9, 0.9,
                    0.9, 1.0, -0.9,
                    0.9, -0.9, 1.0
                ]::float8[]
             )",
        );
    }

    #[pg_test]
    fn pg_diagnostics_alias_equivalence() {
        for matrix in [
            "ARRAY[1.0, 0.0, 0.0, 2.0]",
            "ARRAY[1.0, 1.0, 1.0, 1.0]",
            "ARRAY[-1.0, 0.0, 0.0, 1.0]",
            "ARRAY[0.0, 0.0, 0.0, 0.0]",
        ] {
            assert_sql(&format!(
                "WITH a AS (
                    SELECT * FROM pgquant_covariance_diagnostics(
                        {matrix}::float8[]
                    )
                 ), b AS (
                    SELECT * FROM pgq_covariance_diagnostics(
                        {matrix}::float8[]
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
            ));
        }
    }

    #[pg_test]
    fn pg_diagnostics_null_argument() {
        assert_sql(
            "SELECT
                (SELECT count(*) FROM pgquant_covariance_diagnostics(
                    NULL::float8[]
                )) = 0
                AND
                (SELECT count(*) FROM pgq_covariance_diagnostics(
                    NULL::float8[]
                )) = 0",
        );
    }

    #[pg_test]
    fn pg_diagnostics_invalid_inputs() {
        let cases = [
            ("ARRAY[]::float8[]", "Covariance matrix cannot be empty."),
            (
                "ARRAY[1.0, 2.0]::float8[]",
                "Covariance matrix length must be a perfect square.",
            ),
            (
                "ARRAY['NaN'::float8]",
                "Covariance matrix must contain only finite values.",
            ),
            (
                "ARRAY['Infinity'::float8]",
                "Covariance matrix must contain only finite values.",
            ),
            (
                "ARRAY['-Infinity'::float8]",
                "Covariance matrix must contain only finite values.",
            ),
            (
                "ARRAY[1.0, NULL, 0.0, 1.0]::float8[]",
                "Covariance matrix must not contain NULL values.",
            ),
            (
                "ARRAY[1.0, 0.1, 0.9, 1.0]::float8[]",
                "Covariance matrix must be symmetric.",
            ),
        ];

        for function in [
            "pgquant_covariance_diagnostics",
            "pgq_covariance_diagnostics",
        ] {
            for (input, expected) in cases {
                let sql = format!(
                    "DO $body$
                    BEGIN
                        BEGIN
                            PERFORM * FROM {function}({input});

                            RAISE EXCEPTION 'Expected error was not raised.';
                        EXCEPTION WHEN OTHERS THEN
                            IF SQLERRM <> '{expected}' THEN
                                RAISE;
                            END IF;
                        END;
                    END;
                    $body$;"
                );

                Spi::run(&sql).unwrap();
            }
        }
    }

    #[pg_test]
    fn pg_diagnostics_array_storage_order() {
        for input in [
            "ARRAY[[1.0, 0.0], [0.0, 4.0]]::float8[]",
            "ARRAY[[1.0, 0.0, 0.0, 4.0]]::float8[]",
            "'[0:3]={1,0,0,4}'::float8[]",
        ] {
            assert_sql(&format!(
                "SELECT dimension = 2
                    AND status = 'positive_definite'
                    AND numerical_rank = 2
                    AND min_eigenvalue = 1.0
                    AND max_eigenvalue = 4.0
                    AND condition_number = 4.0
                 FROM pgquant_covariance_diagnostics({input})"
            ));
        }
    }

    #[pg_test]
    fn pg_diagnostics_tolerance_boundaries() {
        assert_sql(
            "WITH cases(factor, expected_status, expected_rank) AS (
                VALUES
                    (-2.0, 'non_psd', 2),
                    (-1.0, 'numerically_singular', 1),
                    (-0.5, 'numerically_singular', 1),
                    (0.0, 'numerically_singular', 1),
                    (0.5, 'numerically_singular', 1),
                    (1.0, 'numerically_singular', 1),
                    (2.0, 'positive_definite', 2)
             )
             SELECT count(*) = 7
                AND bool_and(
                    d.status = expected_status
                    AND d.numerical_rank = expected_rank
                    AND d.is_psd = (expected_status <> 'non_psd')
                    AND (d.condition_number IS NOT NULL)
                        = (expected_status = 'positive_definite')
                )
             FROM cases
             CROSS JOIN LATERAL pgquant_covariance_diagnostics(
                ARRAY[
                    1.0, 0.0, 0.0,
                    factor::float8 * 3.552713678800501e-15::float8
                ]::float8[]
             ) AS d",
        );
    }

    #[pg_test]
    fn pg_diagnostics_extreme_range_errors() {
        let cases = [
            (
                "ARRAY[[1.0,2.0,3.0],[4.0,5.0,6.0]]::float8[]",
                "Covariance matrix length must be a perfect square.",
            ),
            (
                "ARRAY[1e308,1e308,1e308,1e308]::float8[]",
                "Covariance eigenvalue is outside the representable range.",
            ),
            (
                "ARRAY[1e300,0.0,0.0,1e-300]::float8[]",
                "Covariance matrix scale exceeds the supported numerical range.",
            ),
        ];

        for function in [
            "pgquant_covariance_diagnostics",
            "pgq_covariance_diagnostics",
        ] {
            for (input, expected) in cases {
                Spi::run(&format!(
                    "DO $body$
                    BEGIN
                        BEGIN
                            PERFORM * FROM {function}({input});
                            RAISE EXCEPTION 'Expected error was not raised.';
                        EXCEPTION WHEN OTHERS THEN
                            IF SQLERRM <> '{expected}' THEN
                                RAISE;
                            END IF;
                        END;
                    END;
                    $body$;"
                ))
                .unwrap();
            }
        }
    }

    #[pg_test]
    fn pg_diagnostics_oas_integration() {
        assert_sql(
            "SELECT d.dimension = 2
                AND d.is_psd
                AND d.numerical_rank BETWEEN 1 AND 2
             FROM pgquant_shrinkage_cov_oas_matrix(
                $panel$
                SELECT symbol, day, ret
                FROM (VALUES
                    ('A'::text, DATE '2026-01-01', 0.01::float8),
                    ('A', DATE '2026-01-02', 0.02),
                    ('A', DATE '2026-01-03', -0.01),
                    ('A', DATE '2026-01-04', 0.03),
                    ('B', DATE '2026-01-01', 0.03),
                    ('B', DATE '2026-01-02', -0.01),
                    ('B', DATE '2026-01-03', 0.02),
                    ('B', DATE '2026-01-04', 0.01)
                ) AS t(symbol, day, ret)
                $panel$
             ) AS m
             CROSS JOIN LATERAL
                pgquant_covariance_diagnostics(m.cov_matrix) AS d",
        );
    }
}
