use pgrx::prelude::*;

/// Computes the Jarque-Bera normality test using population
/// central moments, matching the Cornish-Fisher convention.
pub fn compute_jarque_bera(returns: &[f64]) -> Result<(f64, f64, f64, f64), &'static str> {
    if returns.len() < 4 {
        return Err("Jarque-Bera requires at least four returns");
    }

    if returns.iter().any(|r| !r.is_finite()) {
        return Err("Returns array cannot contain NaN or infinite values");
    }

    if returns.iter().all(|&r| r == returns[0]) {
        return Err("Standard deviation must be strictly positive and finite");
    }

    let n = returns.len() as f64;
    let mean = returns.iter().sum::<f64>() / n;

    let variance = returns.iter().map(|x| (x - mean).powi(2)).sum::<f64>() / n;

    let scale = variance.sqrt();

    if scale <= 0.0 || !scale.is_finite() {
        return Err("Standard deviation must be strictly positive and finite");
    }

    let mut third = 0.0;
    let mut fourth = 0.0;

    for x in returns {
        let u = (x - mean) / scale;
        third += u.powi(3);
        fourth += u.powi(4);
    }

    let skewness = third / n;
    let excess_kurtosis = fourth / n - 3.0;

    let statistic = (n / 6.0) * (skewness.powi(2) + excess_kurtosis.powi(2) / 4.0);

    if !statistic.is_finite() {
        return Err("Jarque-Bera statistic must be finite");
    }

    let p_value = (-statistic / 2.0).exp();

    Ok((statistic, p_value, skewness, excess_kurtosis))
}

/// Tests the normality of an iid return series.
///
/// Uses population moments and the asymptotic chi-squared
/// distribution with two degrees of freedom. Its upper-tail
/// probability is computed directly as exp(-JB / 2).
/// The p-value may underflow to zero for large statistics.
#[pg_extern]
pub fn pgquant_jarque_bera(
    returns: Vec<f64>,
) -> TableIterator<
    'static,
    (
        name!(statistic, f64),
        name!(p_value, f64),
        name!(skewness, f64),
        name!(excess_kurtosis, f64),
    ),
> {
    let result = compute_jarque_bera(&returns).unwrap_or_else(|e| pgrx::error!("{}", e));

    TableIterator::new(std::iter::once(result))
}

#[cfg(test)]
mod unit_tests {
    use super::*;

    fn assert_close(actual: f64, expected: f64) {
        assert!(
            (actual - expected).abs() < 1e-12,
            "expected {expected}, got {actual}"
        );
    }

    #[test]
    fn test_jarque_bera_normal_moments() {
        // Symmetric fixture with mean 0, variance 1,
        // skewness 0 and excess kurtosis 0.
        let a = 3.0_f64.sqrt();
        let returns = [-a, 0.0, 0.0, 0.0, 0.0, a];

        let (jb, p, skew, excess) = compute_jarque_bera(&returns).unwrap();

        assert_close(jb, 0.0);
        assert_close(p, 1.0);
        assert_close(skew, 0.0);
        assert_close(excess, 0.0);
    }

    #[test]
    fn test_jarque_bera_hand_calculation() {
        // For [0, 0, 0, 4]:
        // mean = 1, m2 = 3, m3 = 6, m4 = 21.
        // S = 2/sqrt(3), K = -2/3.
        // JB = (4/6) * (4/3 + 1/9) = 26/27.
        let returns = [0.0, 0.0, 0.0, 4.0];

        let (jb, p, skew, excess) = compute_jarque_bera(&returns).unwrap();

        assert_close(jb, 26.0 / 27.0);
        assert_close(p, (-13.0_f64 / 27.0).exp());
        assert_close(skew, 2.0 / 3.0_f64.sqrt());
        assert_close(excess, -2.0 / 3.0);
    }

    #[test]
    fn test_jarque_bera_scipy_reference() {
        // scipy.stats.jarque_bera:
        // statistic = 0.7763577529633241
        // pvalue = 0.6782910021038883
        // scipy.stats.skew (bias=True):
        // -0.7541811826357386
        // scipy.stats.kurtosis (fisher=True, bias=True):
        // -0.23219869492011957
        let returns = [0.01, -0.02, 0.03, -0.05, 0.02, 0.0, 0.01, -0.01];

        let (jb, p, skew, excess) = compute_jarque_bera(&returns).unwrap();

        assert_close(jb, 0.7763577529633241);
        assert_close(p, 0.6782910021038883);
        assert_close(skew, -0.7541811826357386);
        assert_close(excess, -0.23219869492011957);
    }

    #[test]
    fn test_jarque_bera_insufficient_returns() {
        assert_eq!(
            compute_jarque_bera(&[0.01, 0.02, 0.03]).unwrap_err(),
            "Jarque-Bera requires at least four returns"
        );
    }

    #[test]
    fn test_jarque_bera_constant_returns() {
        assert_eq!(
            compute_jarque_bera(&[0.01; 8]).unwrap_err(),
            "Standard deviation must be strictly positive and finite"
        );
    }

    #[test]
    fn test_jarque_bera_nonfinite_returns() {
        for invalid in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            assert_eq!(
                compute_jarque_bera(&[0.01, 0.02, 0.03, invalid]).unwrap_err(),
                "Returns array cannot contain NaN or infinite values"
            );
        }
    }

    #[test]
    fn test_jarque_bera_p_value_underflow() {
        let mut returns = vec![0.0; 1000];
        returns[999] = 1.0;

        let (jb, p, skew, excess) = compute_jarque_bera(&returns).unwrap();

        assert!(jb.is_finite());
        assert!(jb > 1500.0);
        assert!(skew.is_finite());
        assert!(excess.is_finite());
        assert_eq!(p, 0.0);
    }
}

#[cfg(any(test, feature = "pg_test"))]
#[pg_schema]
mod tests {
    use pgrx::prelude::*;

    #[pg_test]
    fn test_jarque_bera_sql() {
        let valid = Spi::get_one::<bool>(
            "SELECT
                statistic >= 0
                AND statistic < 'Infinity'::float8
                AND p_value BETWEEN 0 AND 1
                AND abs(skewness) < 'Infinity'::float8
                AND abs(excess_kurtosis) < 'Infinity'::float8
             FROM pgquant_jarque_bera(
                ARRAY[0.01, -0.02, 0.03, -0.05,
                      0.02, 0.0, 0.01, -0.01]::float8[]
             )",
        )
        .unwrap();

        assert_eq!(valid, Some(true));
    }

    #[pg_test]
    fn test_jarque_bera_alias() {
        let matches = Spi::get_one::<bool>(
            "SELECT
                a.statistic = b.statistic
                AND a.p_value = b.p_value
                AND a.skewness = b.skewness
                AND a.excess_kurtosis = b.excess_kurtosis
             FROM pgquant_jarque_bera(
                ARRAY[0.01, -0.02, 0.03, -0.05,
                      0.02, 0.0, 0.01, -0.01]::float8[]
             ) a
             CROSS JOIN pgq_jarque_bera(
                ARRAY[0.01, -0.02, 0.03, -0.05,
                      0.02, 0.0, 0.01, -0.01]::float8[]
             ) b",
        )
        .unwrap();

        assert_eq!(matches, Some(true));
    }

    #[pg_test(error = "Jarque-Bera requires at least four returns")]
    fn test_jarque_bera_sql_insufficient_returns() {
        Spi::run(
            "SELECT * FROM pgquant_jarque_bera(
                ARRAY[0.01, 0.02, 0.03]::float8[]
             )",
        )
        .unwrap();
    }

    #[pg_test(error = "Standard deviation must be strictly positive and finite")]
    fn test_jarque_bera_sql_constant_returns() {
        Spi::run(
            "SELECT * FROM pgquant_jarque_bera(
                ARRAY[0.01, 0.01, 0.01, 0.01]::float8[]
             )",
        )
        .unwrap();
    }

    #[pg_test(error = "Returns array cannot contain NaN or infinite values")]
    fn test_jarque_bera_sql_nonfinite_returns() {
        Spi::run(
            "SELECT * FROM pgquant_jarque_bera(
                ARRAY[0.01, 0.02, 0.03, 'NaN'::float8]
             )",
        )
        .unwrap();
    }
}
