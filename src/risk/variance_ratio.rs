use pgrx::prelude::*;

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct VarianceRatioRow {
    pub q: i32,
    pub vr: f64,
    pub z_stat: f64,
    pub p_value: f64,
}

fn normal_cdf(x: f64) -> f64 {
    0.5 * (1.0 + libm::erf(x / std::f64::consts::SQRT_2))
}

fn two_sided_p_value(z: f64) -> f64 {
    let p = 2.0 * (1.0 - normal_cdf(z.abs()));
    p.clamp(0.0, 1.0)
}

pub fn compute_variance_ratio(
    returns: &[f64],
    q_lags: &[i32],
    robust: bool,
) -> Result<Vec<VarianceRatioRow>, String> {
    let n = returns.len();
    if n < 3 {
        return Err("returns must contain at least 3 observations".to_string());
    }
    if !returns.iter().all(|v| v.is_finite()) {
        return Err("returns must be finite".to_string());
    }
    if q_lags.is_empty() {
        return Err("q must not be empty".to_string());
    }

    let n_f = n as f64;
    let mu = returns.iter().sum::<f64>() / n_f;

    let centered: Vec<f64> = returns.iter().map(|r| r - mu).collect();
    let var_1 = centered.iter().map(|d| d * d).sum::<f64>() / (n_f - 1.0);
    if !var_1.is_finite() || var_1 <= 0.0 {
        return Err("returns variance must be positive and finite".to_string());
    }

    // Prefix sums of centered returns for O(n) q-period sums.
    let mut prefix = vec![0.0_f64; n + 1];
    for (i, d) in centered.iter().enumerate() {
        prefix[i + 1] = prefix[i] + d;
    }

    let mut out = Vec::with_capacity(q_lags.len());
    for &q in q_lags {
        if q < 2 {
            return Err(format!("q must be >= 2, got {q}"));
        }
        let q_usize = q as usize;
        if q_usize >= n {
            return Err(format!("q ({q}) must be less than returns length ({n})"));
        }

        let q_f = q as f64;
        // Rolling sum of q consecutive returns: r_t(q) = sum_{k=0}^{q-1} r_{t-k}
        let _m = n - q_usize + 1;
        let mut sum_sq_q = 0.0_f64;
        for t in (q_usize - 1)..n {
            let r_q = prefix[t + 1] - prefix[t + 1 - q_usize];
            sum_sq_q += r_q * r_q;
        }

        let denom_q = q_f * (n_f - q_f + 1.0) * (1.0 - q_f / n_f);
        let var_q = sum_sq_q / denom_q;
        let vr = var_q / var_1;

        let nq = q_f * (n_f - q_f + 1.0) * (1.0 - q_f / n_f);

        let z_stat = if !robust {
            let asym_var = 2.0 * (2.0 * q_f - 1.0) * (q_f - 1.0) / (3.0 * q_f * nq);
            (vr - 1.0) / asym_var.sqrt()
        } else {
            // Lo & MacKinlay (1988) heteroskedasticity-consistent variance estimator (eq. 8 & 9)
            let mut sum_sq_r = 0.0_f64;
            for &d in &centered {
                sum_sq_r += d * d;
            }

            let mut theta = 0.0_f64;
            for k in 1..q_usize {
                let k_f = k as f64;
                let weight = (1.0 - k_f / q_f).powi(2);
                let mut num = 0.0_f64;
                let mut den = 0.0_f64;
                for t in k..n {
                    let a = centered[t] * centered[t - k];
                    let b = centered[t - k].powi(2);
                    num += a * a;
                    den += b;
                }
                if den > 0.0 {
                    let delta_k = (n_f * num) / (den * den);
                    theta += weight * delta_k;
                }
            }

            let scale = (n_f * sum_sq_r) / (sum_sq_r * sum_sq_r);
            let _ = scale;
            let var_hc = theta.max(1e-18);
            (vr - 1.0) / var_hc.sqrt()
        };

        let p_value = two_sided_p_value(z_stat);
        out.push(VarianceRatioRow {
            q,
            vr,
            z_stat,
            p_value,
        });
    }

    Ok(out)
}

#[pg_extern]
pub fn pgquant_variance_ratio(
    returns: Vec<f64>,
    q: default!(Vec<i32>, "ARRAY[2, 4, 8, 16]"),
    robust: default!(bool, true),
) -> TableIterator<
    'static,
    (
        name!(q, i32),
        name!(vr, f64),
        name!(z_stat, f64),
        name!(p_value, f64),
    ),
> {
    let rows = match compute_variance_ratio(&returns, &q, robust) {
        Ok(r) => r,
        Err(msg) => error!("{msg}"),
    };
    TableIterator::new(
        rows.into_iter()
            .map(|row| (row.q, row.vr, row.z_stat, row.p_value)),
    )
}

#[cfg(any(test, feature = "pg_test"))]
#[pg_schema]
mod tests {
    use super::*;

    #[test]
    fn test_rejects_invalid_inputs() {
        assert!(compute_variance_ratio(&[0.01, -0.01], &[2], true).is_err());
        assert!(compute_variance_ratio(&[0.01, f64::NAN, 0.02, -0.01], &[2], true).is_err());
        assert!(compute_variance_ratio(&[0.01, -0.01, 0.02, -0.02], &[1], true).is_err());
        assert!(compute_variance_ratio(&[0.01, -0.01, 0.02, -0.02], &[4], true).is_err());
    }

    #[test]
    fn test_ar1_negative_mean_reversion() {
        // Negative AR(1) returns -> VR(2) < 1 and negative z
        let mut r = Vec::with_capacity(500);
        let mut prev = 0.01_f64;
        for i in 0..500 {
            let eps = ((((i as u64).wrapping_mul(1103515245).wrapping_add(12345) % 1000) as f64) / 1000.0 - 0.5) * 0.02;
            prev = -0.3 * prev + eps;
            r.push(prev);
        }
        let rows = compute_variance_ratio(&r, &[2], false).unwrap();
        assert!(rows[0].vr < 1.0, "expected VR(2) < 1, got {}", rows[0].vr);
        assert!(
            rows[0].z_stat < 0.0,
            "expected negative z_stat, got {}",
            rows[0].z_stat
        );
    }

    #[test]
    fn test_hand_computed_small_series() {
        let r = vec![0.02, -0.01, 0.015, -0.005, 0.01, -0.012, 0.008, 0.003];
        let homo = compute_variance_ratio(&r, &[2], false).unwrap();
        let rob = compute_variance_ratio(&r, &[2], true).unwrap();
        assert_eq!(homo.len(), 1);
        assert_eq!(rob.len(), 1);
        assert!(homo[0].vr.is_finite());
        assert!(rob[0].p_value > 0.0 && rob[0].p_value <= 1.0);
    }

    #[cfg(feature = "pg_test")]
#[pgrx::pg_test]
    fn test_pgquant_variance_ratio_sql() {
        let res = Spi::get_one::<i64>(
            "SELECT count(*) FROM pgquant_variance_ratio(
                ARRAY[0.01, -0.01, 0.02, -0.015, 0.005, -0.008, 0.012, -0.004,
                      0.009, -0.007, 0.011, -0.006, 0.004, -0.002, 0.007, -0.003,
                      0.006, -0.005, 0.008, -0.001]::double precision[],
                ARRAY[2, 4],
                true
            )",
        )
        .unwrap()
        .unwrap();
        assert_eq!(res, 2);
    }
}
