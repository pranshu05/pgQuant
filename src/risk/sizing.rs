use pgrx::prelude::*;

use crate::risk::ratios::{mean_and_m2, validate_ratio_inputs};

fn kelly_fraction(returns: &[f64], risk_free: f64) -> Result<(f64, f64), &'static str> {
    validate_ratio_inputs(returns, risk_free, 1)?;
    let (mean, m2) = mean_and_m2(returns);
    let variance = m2 / (returns.len() - 1) as f64;
    if variance == 0.0 {
        return Err("Returns variance is zero; Kelly fraction is undefined");
    }
    let full_kelly = (mean - risk_free) / variance;
    Ok((full_kelly, full_kelly / 2.0))
}

/// Growth-optimal (Kelly) fraction of capital for a per-period return series.
///
/// `full_kelly` is `(mean(returns) - risk_free) / var_samp(returns)`, using
/// sample variance with an `n - 1` denominator to match `pgquant_sharpe`.
/// The result is a per-period fraction: a daily series gives a daily
/// fraction, which must be annualised by the caller before comparing it
/// with annual figures. `half_kelly` is exactly `full_kelly / 2`.
///
/// A negative excess mean gives a negative fraction (the growth-optimal
/// position is short); it is not floored at zero. Small variance can give a
/// fraction above 1, which implies leverage. Fewer than two returns,
/// non-finite input, or zero variance raise an error.
#[pg_extern]
pub fn pgquant_kelly_fraction(
    returns: Vec<f64>,
    risk_free: default!(f64, 0.0),
) -> TableIterator<'static, (name!(full_kelly, f64), name!(half_kelly, f64))> {
    let (full_kelly, half_kelly) =
        kelly_fraction(&returns, risk_free).unwrap_or_else(|message| error!("{message}"));
    TableIterator::once((full_kelly, half_kelly))
}

#[cfg(test)]
mod unit_tests {
    use super::kelly_fraction;

    fn assert_close(actual: f64, expected: f64) {
        assert!(
            (actual - expected).abs() < 1e-12,
            "expected {expected}, got {actual}"
        );
    }

    #[test]
    fn known_mean_and_sample_variance() {
        // Mean 0.01; deviations 0.2, 0, -0.2 give sample variance 0.04.
        let (full, half) = kelly_fraction(&[0.21, 0.01, -0.19], 0.0).unwrap();
        assert_close(full, 0.25);
        assert_close(half, 0.125);
    }

    #[test]
    fn negative_mean_stays_negative() {
        let (full, half) = kelly_fraction(&[-0.21, -0.01, 0.19], 0.0).unwrap();
        assert_close(full, -0.25);
        assert_close(half, -0.125);
    }

    #[test]
    fn rejects_short_non_finite_and_constant_series() {
        assert_eq!(
            kelly_fraction(&[0.01], 0.0),
            Err("Returns array must contain at least 2 observations")
        );
        assert_eq!(
            kelly_fraction(&[0.01, f64::NAN], 0.0),
            Err("Returns array cannot contain NaN or infinite values")
        );
        assert_eq!(
            kelly_fraction(&[0.01, 0.01, 0.01], 0.0),
            Err("Returns variance is zero; Kelly fraction is undefined")
        );
    }

    #[test]
    fn doubling_returns_halves_fraction() {
        for seed in [1_u64, 7, 42, 1_234] {
            let mut state = seed;
            let returns: Vec<f64> = (0..32)
                .map(|_| {
                    state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
                    ((state >> 33) as f64 / (1_u64 << 31) as f64 - 0.45) * 0.1
                })
                .collect();
            let doubled: Vec<f64> = returns.iter().map(|r| r * 2.0).collect();
            let (full, _) = kelly_fraction(&returns, 0.0).unwrap();
            let (doubled_full, _) = kelly_fraction(&doubled, 0.0).unwrap();
            assert_close(doubled_full, full / 2.0);
        }
    }
}

#[cfg(feature = "pg_test")]
#[pg_schema]
mod tests {
    use pgrx::prelude::*;

    #[pg_test]
    fn test_pgquant_kelly_fraction_sql() {
        let full: f64 = Spi::get_one(
            "SELECT full_kelly FROM pgquant_kelly_fraction(ARRAY[0.21, 0.01, -0.19]::float8[], 0.0)",
        )
        .expect("full_kelly query failed")
        .expect("full_kelly was NULL");
        let half: f64 = Spi::get_one(
            "SELECT half_kelly FROM pgquant_kelly_fraction(ARRAY[0.21, 0.01, -0.19]::float8[], 0.0)",
        )
        .expect("half_kelly query failed")
        .expect("half_kelly was NULL");
        assert!((full - 0.25).abs() < 1e-12, "expected 0.25, got {full}");
        assert_eq!(half, full / 2.0);
    }
}
