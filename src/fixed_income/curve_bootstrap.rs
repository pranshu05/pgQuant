use pgrx::prelude::*;

// Sum D(k) over the new coupon dates, including the right endpoint.
// Log-linear interpolation makes this a geometric series. Sum from the
// larger endpoint to keep the exponential ratios bounded for negative rates.
fn segment_sum(left: f64, right: f64, n: f64) -> f64 {
    if n == 1.0 {
        return right;
    }
    let delta = right.ln() - left.ln();
    if delta == 0.0 {
        return n * right;
    }
    let step = delta / n;
    let largest = if delta > 0.0 {
        right
    } else {
        left * step.exp()
    };
    largest * (-delta.abs()).exp_m1() / (-step.abs()).exp_m1()
}

fn bootstrap(
    maturities: &[f64],
    coupons: &[f64],
    prices: &[f64],
    frequency: i32,
) -> Result<Vec<(f64, f64, f64)>, String> {
    if maturities.len() != coupons.len() || coupons.len() != prices.len() {
        return Err("maturities, coupons and prices must have equal lengths".into());
    }
    if maturities.len() < 2 {
        return Err("at least two bonds are required".into());
    }
    if frequency < 1 {
        return Err("frequency must be positive".into());
    }
    let mut rows = Vec::with_capacity(maturities.len());
    let (mut previous, mut left, mut sum) = (0.0, 1.0, 0.0);
    for ((&t, &rate), &price) in maturities.iter().zip(coupons).zip(prices) {
        let periods = t * frequency as f64;
        let end = periods.round();
        if !periods.is_finite() || end > i32::MAX as f64 || (periods - end).abs() > 1e-9 {
            return Err(
                "maturity times frequency must be a whole number of supported coupon periods"
                    .into(),
            );
        }
        if end <= previous {
            return Err("maturities must be positive and strictly increasing".into());
        }
        if !rate.is_finite() || rate < 0.0 {
            return Err("coupons must be finite and nonnegative".into());
        }
        if !price.is_finite() || price <= 0.0 {
            return Err("prices must be finite and positive".into());
        }
        let coupon = 100.0 * rate / frequency as f64;
        let remaining = price - coupon * sum;
        let n = end - previous;
        // Ignoring intermediate coupons gives an upper bound on D(t).
        let mut high = remaining / (100.0 + coupon);
        if !high.is_finite() || high <= 0.0 {
            return Err(format!("no positive discount factor at maturity {t}"));
        }
        if n > 1.0 && coupon > 0.0 {
            let mut low = 0.0;
            for _ in 0..200 {
                let mid = low + (high - low) * 0.5;
                if mid == low || mid == high {
                    break;
                }
                if 100.0 * mid + coupon * segment_sum(left, mid, n) < remaining {
                    low = mid;
                } else {
                    high = mid;
                }
            }
            if low == 0.0 {
                return Err(format!("could not resolve discount factor at maturity {t}"));
            }
        }
        sum += segment_sum(left, high, n);
        rows.push((t, -high.ln() / t, high));
        previous = end;
        left = high;
    }
    Ok(rows)
}

/// Bootstrap continuously compounded zero rates from dirty prices per 100.
/// Interpolate log discount factors linearly between knots, starting at D(0)=1.
#[pg_extern(immutable, parallel_safe)]
pub fn pgquant_bootstrap_curve(
    maturities: Vec<f64>,
    coupons: Vec<f64>,
    prices: Vec<f64>,
    frequency: default!(i32, 2),
) -> TableIterator<
    'static,
    (
        name!(maturity, f64),
        name!(zero_rate, f64),
        name!(discount_factor, f64),
    ),
> {
    TableIterator::new(
        bootstrap(&maturities, &coupons, &prices, frequency)
            .unwrap_or_else(|message| error!("{message}")),
    )
}

#[cfg(feature = "pg_test")]
#[pg_schema]
mod tests {
    use super::bootstrap;
    use crate::fixed_income::bond::pgquant_bond_price;
    use pgrx::prelude::*;

    #[pg_test]
    fn test_bootstrap_curve_reprices_bond_quotes() {
        let times = [0.5, 2.0, 3.0, 5.0];
        let coupons = [0.02, 0.035, 0.04, 0.05];
        let yields = [0.03, 0.045, 0.042, 0.055];
        let prices: Vec<_> = (0..times.len())
            .map(|i| pgquant_bond_price(100.0, coupons[i], yields[i], times[i], 2))
            .collect();
        let mut discounts = vec![1.0_f64];
        for (i, (t, z, _)) in bootstrap(&times, &coupons, &prices, 2)
            .unwrap()
            .into_iter()
            .enumerate()
        {
            let start = discounts.len() - 1;
            let end = (2.0 * t) as usize;
            let log_start = discounts[start].ln();
            for k in start + 1..=end {
                let w = (k - start) as f64 / (end - start) as f64;
                discounts.push(((1.0 - w) * log_start - w * z * t).exp());
            }
            let price =
                100.0 * discounts[end] + 50.0 * coupons[i] * discounts[1..].iter().sum::<f64>();
            assert!((price - prices[i]).abs() < 1e-10);
        }
    }

    #[pg_test]
    fn test_bootstrap_curve_sql() {
        for function in ["pgquant_bootstrap_curve", "pgq_bootstrap_curve"] {
            let query = format!(
                "SELECT count(*) FROM {function}(
                    ARRAY[0.5,1,1.5], ARRAY[0.02,0.04,0.06], ARRAY[101,104,109])
                 WHERE abs(zero_rate)<1e-12 AND abs(discount_factor-1)<1e-12"
            );
            assert_eq!(Spi::get_one::<i64>(&query).unwrap(), Some(3));
        }
    }
}

#[cfg(test)]
mod unit_tests {
    use super::bootstrap;

    #[test]
    fn bootstrap_curve_flat_sparse_quotes() {
        let times = [1.0, 1.5, 4.0, 10.0];
        let coupons = [0.03, 0.0, 0.045, 0.06];
        for zero in [-0.01_f64, 0.0, 0.04] {
            let prices: Vec<_> = times
                .iter()
                .zip(coupons)
                .map(|(&t, c)| {
                    let cashflows =
                        (1..=(t * 4.0) as i32).map(|k| 25.0 * c * (-zero * k as f64 / 4.0).exp());
                    cashflows.sum::<f64>() + 100.0 * (-zero * t).exp()
                })
                .collect();
            for (t, z, d) in bootstrap(&times, &coupons, &prices, 4).unwrap() {
                assert!((z - zero).abs() < 1e-10);
                assert!((d - (-zero * t).exp()).abs() < 1e-10);
            }
        }
    }

    #[test]
    fn bootstrap_curve_invalid_inputs() {
        let t = [0.5, 1.0];
        let c = [0.04; 2];
        let p = [100.0; 2];
        for bad in [
            [1.0, 0.5],
            [0.5, 0.5],
            [0.0, 1.0],
            [0.25, 1.0],
            [0.5, f64::NAN],
        ] {
            assert!(bootstrap(&bad, &c, &p, 2).is_err());
        }
        assert!(bootstrap(&t, &c[..1], &p, 2).is_err());
        assert!(bootstrap(&t[..1], &c[..1], &p[..1], 2).is_err());
        assert!(bootstrap(&t, &c, &p, 0).is_err());
        assert!(bootstrap(&t, &c, &[100.0, 0.0], 2).is_err());
        assert!(bootstrap(&t, &c, &[100.0, 1.0], 2).is_err());
        assert!(bootstrap(&t, &[0.0, -0.01], &p, 2).is_err());
    }
}
