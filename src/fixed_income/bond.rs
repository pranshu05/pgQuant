use pgrx::prelude::*;

struct BondMetrics {
    price: f64,
    macaulay: f64,
    modified: f64,
    convexity: f64,
}

fn validate_bond_inputs(
    face: f64,
    coupon_rate: f64,
    ytm: f64,
    years: f64,
    freq: i32,
) -> Result<i64, String> {
    if !face.is_finite() || face <= 0.0 {
        return Err("face must be finite and > 0".to_string());
    }
    if !coupon_rate.is_finite() || coupon_rate < 0.0 {
        return Err("coupon_rate must be finite and >= 0".to_string());
    }
    if freq <= 0 {
        return Err("freq must be > 0".to_string());
    }
    if !ytm.is_finite() || ytm <= -(freq as f64) {
        return Err("ytm must be finite and > -freq".to_string());
    }
    if !years.is_finite() || years <= 0.0 {
        return Err("years must be finite and > 0".to_string());
    }

    let periods_exact = years * freq as f64;
    let periods = periods_exact.round();
    if !periods.is_finite() || periods > i32::MAX as f64 {
        return Err("number of coupon periods exceeds the supported range".to_string());
    }
    if periods < 1.0 || (periods_exact - periods).abs() > 1e-9 {
        return Err("years * freq must be a whole number of periods".to_string());
    }
    let periods = periods as i64;

    Ok(periods)
}

fn bond_metrics(
    face: f64,
    coupon_rate: f64,
    ytm: f64,
    years: f64,
    freq: i32,
) -> Result<BondMetrics, String> {
    let periods = validate_bond_inputs(face, coupon_rate, ytm, years, freq)?;
    let metrics = bond_metrics_unchecked(face, coupon_rate, ytm, freq, periods);

    if !metrics.price.is_finite() || metrics.price <= 0.0 {
        return Err("bond price is not finite".to_string());
    }

    Ok(metrics)
}

fn bond_metrics_unchecked(
    face: f64,
    coupon_rate: f64,
    ytm: f64,
    freq: i32,
    periods: i64,
) -> BondMetrics {
    let coupon = face * coupon_rate / freq as f64;
    let yield_per_period = ytm / freq as f64;
    let discount_base = 1.0 + yield_per_period;

    let mut price = 0.0;
    let mut weighted_time = 0.0;
    let mut convexity_sum = 0.0;
    for period in 1..=periods {
        let time = period as f64 / freq as f64;
        let mut cash_flow = coupon;
        if period == periods {
            cash_flow += face;
        }
        let present_value = if cash_flow == 0.0 {
            0.0
        } else {
            let discount = discount_base.powi(period as i32);

            if discount.is_finite() && discount > 0.0 {
                cash_flow / discount
            } else {
                (cash_flow.ln() - period as f64 * discount_base.ln()).exp()
            }
        };
        price += present_value;
        weighted_time += time * present_value;
        convexity_sum += time * (time + 1.0 / freq as f64) * present_value;
    }

    let macaulay = weighted_time / price;
    BondMetrics {
        price,
        macaulay,
        modified: macaulay / discount_base,
        convexity: convexity_sum / (price * discount_base * discount_base),
    }
}

/// Solves the annual yield to maturity of a fixed-coupon bond
/// using bracketed bisection over the domain ytm > -freq.
pub fn compute_bond_ytm(
    price: f64,
    face: f64,
    coupon_rate: f64,
    years: f64,
    freq: i32,
) -> Result<f64, String> {
    if !price.is_finite() || price <= 0.0 {
        return Err("price must be finite and > 0".to_string());
    }

    let periods = validate_bond_inputs(face, coupon_rate, 0.0, years, freq)?;

    let coupon = face * coupon_rate / freq as f64;

    if !coupon.is_finite() || !(coupon + face).is_finite() {
        return Err("bond cash flows are not finite".to_string());
    }

    // An exact par price has an exact coupon-rate yield.
    if price == face {
        return Ok(coupon_rate);
    }

    let f = freq as f64;

    let price_at = |ytm: f64| -> Result<f64, String> {
        let value = bond_metrics_unchecked(face, coupon_rate, ytm, freq, periods).price;

        if value.is_nan() || value < 0.0 {
            return Err("cannot evaluate bond price while solving YTM".to_string());
        }

        // Infinite or zero trial prices are valid bracket limits.
        Ok(value)
    };

    let zero_price = price_at(0.0)?;

    if price == zero_price {
        return Ok(0.0);
    }

    let (mut lo, mut hi);

    if price > zero_price {
        // Negative yield: the lower endpoint is the closest
        // representable yield strictly above -freq.
        lo = (-f).next_up();
        hi = 0.0;

        let lower_price = price_at(lo)?;

        if lower_price < price {
            return Err(
                "price requires a yield closer to -freq than floating-point precision allows"
                    .to_string(),
            );
        }

        if lower_price == price {
            return Ok(lo);
        }
    } else {
        // Positive yield: expand the upper endpoint until
        // its price is no greater than the requested price.
        lo = 0.0;
        hi = 1.0;

        while price_at(hi)? > price {
            if hi == f64::MAX {
                return Err(
                    "price requires a yield beyond the finite floating-point range".to_string(),
                );
            }

            hi = (hi * 2.0).min(f64::MAX);
        }
    }

    // Bond price decreases monotonically with yield.
    // Continue to floating-point resolution, which also avoids
    // stopping prematurely for prices near the negative-yield bound.
    loop {
        let mid = lo + (hi - lo) * 0.5;

        if mid == lo || mid == hi {
            let lo_error = (price_at(lo)? - price).abs();
            let hi_error = (price_at(hi)? - price).abs();

            return Ok(if lo_error <= hi_error { lo } else { hi });
        }

        let mid_price = price_at(mid)?;

        if mid_price == price {
            return Ok(mid);
        }

        if mid_price > price {
            lo = mid;
        } else {
            hi = mid;
        }
    }
}

/// Recovers the annual yield to maturity from a quoted bond price.
/// Negative yields are supported, and an exact par price returns
/// the coupon rate.
#[pg_extern(immutable, parallel_safe)]
pub fn pgquant_bond_ytm(price: f64, face: f64, coupon_rate: f64, years: f64, freq: i32) -> f64 {
    compute_bond_ytm(price, face, coupon_rate, years, freq).unwrap_or_else(|e| error!("{e}"))
}

/// Price of a fixed-coupon bond, assuming settlement on a coupon date.
///
/// `coupon_rate` and `ytm` are annual rates as decimals (0.05 = 5%),
/// `years` is the time to maturity, and `freq` is the number of coupon
/// payments per year. A coupon rate of 0 gives a zero-coupon bond.
#[pg_extern(immutable, parallel_safe)]
pub fn pgquant_bond_price(face: f64, coupon_rate: f64, ytm: f64, years: f64, freq: i32) -> f64 {
    match bond_metrics(face, coupon_rate, ytm, years, freq) {
        Ok(metrics) => metrics.price,
        Err(message) => error!("{message}"),
    }
}

/// Macaulay duration, modified duration, and convexity of a
/// fixed-coupon bond, assuming settlement on a coupon date.
///
/// Arguments are the same as for `pgquant_bond_price`. Durations are
/// in years; convexity is in years squared.
#[pg_extern(immutable, parallel_safe)]
pub fn pgquant_bond_duration(
    face: f64,
    coupon_rate: f64,
    ytm: f64,
    years: f64,
    freq: i32,
) -> TableIterator<
    'static,
    (
        name!(macaulay, f64),
        name!(modified, f64),
        name!(convexity, f64),
    ),
> {
    let metrics = match bond_metrics(face, coupon_rate, ytm, years, freq) {
        Ok(metrics) => metrics,
        Err(message) => error!("{message}"),
    };
    TableIterator::new(vec![(
        metrics.macaulay,
        metrics.modified,
        metrics.convexity,
    )])
}

#[cfg(feature = "pg_test")]
#[pg_schema]
mod tests {
    use pgrx::prelude::*;

    fn scalar(sql: &str) -> f64 {
        Spi::get_one::<f64>(sql).unwrap().unwrap()
    }

    #[pg_test]
    fn test_bond_ytm_sql_example() {
        let ytm = scalar("SELECT pgquant_bond_ytm(973.42, 1000, 0.05, 10, 2)");
        assert!((ytm - 0.0534661359846551).abs() < 1e-12);
    }

    #[pg_test]
    fn test_bond_ytm_alias() {
        assert_eq!(
            scalar("SELECT pgquant_bond_ytm(973.42, 1000, 0.05, 10, 2)"),
            scalar("SELECT pgq_bond_ytm(973.42, 1000, 0.05, 10, 2)")
        );
    }

    #[pg_test]
    fn test_bond_ytm_sql_round_trip() {
        let ytm = scalar(
            "SELECT pgquant_bond_ytm(
                pgquant_bond_price(1000, 0.05, 0.04, 10, 2),
                1000, 0.05, 10, 2
            )",
        );
        assert!((ytm - 0.04).abs() < 1e-12);
    }

    #[pg_test]
    fn test_bond_ytm_sql_negative_yield() {
        let negative = scalar("SELECT pgquant_bond_ytm(130, 100, 0.02, 10, 2)");
        let positive = scalar("SELECT pgquant_bond_ytm(110, 100, 0.02, 10, 2)");
        assert!(negative < 0.0);
        assert!(positive > 0.0 && positive < 0.02);
    }

    #[pg_test]
    #[should_panic(expected = "price must be finite and > 0")]
    fn test_bond_ytm_invalid_price() {
        scalar("SELECT pgquant_bond_ytm(0, 1000, 0.05, 10, 2)");
    }

    #[pg_test]
    fn test_bond_price_par_bond() {
        let price = scalar("SELECT pgquant_bond_price(1000, 0.05, 0.05, 10, 2)");
        assert!((price - 1000.0).abs() < 1e-9, "price={price}");
    }

    #[pg_test]
    fn test_bond_price_premium_bond() {
        let price = scalar("SELECT pgquant_bond_price(1000, 0.05, 0.04, 10, 2)");
        assert!((price - 1081.7571665).abs() < 1e-6, "price={price}");
    }

    #[pg_test]
    fn test_bond_price_zero_coupon() {
        let price = scalar("SELECT pgquant_bond_price(1000, 0, 0.05, 5, 1)");
        assert!((price - 783.5261665).abs() < 1e-6, "price={price}");
    }

    #[pg_test]
    fn test_bond_duration_zero_coupon() {
        let ok = Spi::get_one::<bool>(
            "SELECT abs(macaulay - 5) < 1e-9 \
             AND abs(modified - 5.0 / 1.05) < 1e-9 \
             AND abs(convexity - 30.0 / 1.05 ^ 2) < 1e-9 \
             FROM pgquant_bond_duration(1000, 0, 0.05, 5, 1)",
        )
        .unwrap()
        .unwrap();
        assert!(ok);
    }

    #[pg_test]
    fn test_bond_duration_coupon_bond() {
        let ok = Spi::get_one::<bool>(
            "SELECT macaulay > 0 AND macaulay < 10 \
             AND abs(modified - macaulay / 1.02) < 1e-9 \
             AND modified < macaulay AND convexity > 0 \
             FROM pgquant_bond_duration(1000, 0.05, 0.04, 10, 2)",
        )
        .unwrap()
        .unwrap();
        assert!(ok);
    }

    #[pg_test]
    fn test_bond_aliases() {
        let price = scalar("SELECT pgq_bond_price(1000, 0.05, 0.05, 10, 2)");
        assert!((price - 1000.0).abs() < 1e-9, "price={price}");
        let ok = Spi::get_one::<bool>(
            "SELECT macaulay > modified AND convexity > 0 \
             FROM pgq_bond_duration(1000, 0.05, 0.04, 10, 2)",
        )
        .unwrap()
        .unwrap();
        assert!(ok);
    }

    #[pg_test]
    #[should_panic(expected = "face must be finite and > 0")]
    fn test_bond_price_invalid_face() {
        scalar("SELECT pgquant_bond_price(0, 0.05, 0.04, 10, 2)");
    }

    #[pg_test]
    #[should_panic(expected = "coupon_rate must be finite and >= 0")]
    fn test_bond_price_invalid_coupon_rate() {
        scalar("SELECT pgquant_bond_price(1000, -0.05, 0.04, 10, 2)");
    }

    #[pg_test]
    #[should_panic(expected = "freq must be > 0")]
    fn test_bond_price_invalid_freq() {
        scalar("SELECT pgquant_bond_price(1000, 0.05, 0.04, 10, 0)");
    }

    #[pg_test]
    #[should_panic(expected = "years * freq must be a whole number of periods")]
    fn test_bond_price_fractional_periods() {
        scalar("SELECT pgquant_bond_price(1000, 0.05, 0.04, 10.3, 2)");
    }
}
#[cfg(test)]
mod unit_tests {
    use super::bond_metrics;

    fn assert_close(actual: f64, expected: f64) {
        assert!((actual - expected).abs() < 1e-6, "actual={actual}");
    }

    #[test]
    fn par_bond_prices_at_face() {
        assert_close(
            bond_metrics(1000.0, 0.05, 0.05, 10.0, 2).unwrap().price,
            1000.0,
        );
    }

    #[test]
    fn premium_bond_price() {
        assert_close(
            bond_metrics(1000.0, 0.05, 0.04, 10.0, 2).unwrap().price,
            1081.7571665,
        );
    }

    #[test]
    fn zero_coupon_duration_and_convexity() {
        let metrics = bond_metrics(1000.0, 0.0, 0.05, 5.0, 1).unwrap();
        assert_close(metrics.price, 783.5261665);
        assert_close(metrics.macaulay, 5.0);
        assert_close(metrics.modified, 5.0 / 1.05);
        assert_close(metrics.convexity, 30.0 / 1.05_f64.powi(2));
    }
}

#[cfg(test)]
mod ytm_unit_tests {
    use super::*;

    #[test]
    fn ytm_round_trip() {
        for freq in [1, 2, 4] {
            for i in -2..=25 {
                let expected = i as f64 / 100.0;

                let price = bond_metrics(1000.0, 0.05, expected, 10.0, freq)
                    .unwrap()
                    .price;

                let actual = compute_bond_ytm(price, 1000.0, 0.05, 10.0, freq).unwrap();

                assert!((actual - expected).abs() < 1e-12);
            }
        }
    }

    #[test]
    fn ytm_zero_coupon_closed_form() {
        for years in [0.25, 0.5, 1.0, 5.0, 10.0, 30.0] {
            for price in [500.0_f64, 900.0, 1000.0, 1200.0] {
                let freq = 4;
                let periods = years * freq as f64;

                let expected = freq as f64 * ((1000.0 / price).powf(1.0 / periods) - 1.0);

                let actual = compute_bond_ytm(price, 1000.0, 0.0, years, freq).unwrap();

                assert!((actual - expected).abs() < 1e-12);
            }
        }
    }

    #[test]
    fn ytm_exact_par() {
        for coupon_rate in [0.0, 0.02, 0.05, 0.15] {
            for freq in [1, 2, 4] {
                let actual = compute_bond_ytm(1000.0, 1000.0, coupon_rate, 10.0, freq).unwrap();

                assert_eq!(actual, coupon_rate);
            }
        }
    }

    #[test]
    fn ytm_negative_above_undiscounted_cash_flows() {
        let price = 130.0;
        let face = 100.0;
        let coupon_rate = 0.02;

        let ytm = compute_bond_ytm(price, face, coupon_rate, 10.0, 2).unwrap();

        assert!(ytm < 0.0);

        let rebuilt = bond_metrics(face, coupon_rate, ytm, 10.0, 2).unwrap().price;

        assert!((rebuilt - price).abs() < 1e-10);

        assert_eq!(
            compute_bond_ytm(120.0, face, coupon_rate, 10.0, 2).unwrap(),
            0.0
        );
    }

    #[test]
    fn ytm_positive_premium_bond() {
        let ytm = compute_bond_ytm(110.0, 100.0, 0.02, 10.0, 2).unwrap();

        assert!(ytm > 0.0 && ytm < 0.02);

        let rebuilt = bond_metrics(100.0, 0.02, ytm, 10.0, 2).unwrap().price;

        assert!((rebuilt - 110.0).abs() < 1e-10);
    }

    #[test]
    fn ytm_monotonicity() {
        let mut previous = f64::NEG_INFINITY;

        for price in [1500.0, 1200.0, 1000.0, 900.0, 500.0] {
            let ytm = compute_bond_ytm(price, 1000.0, 0.05, 10.0, 2).unwrap();

            assert!(ytm > previous);
            previous = ytm;
        }
    }

    #[test]
    fn ytm_extreme_brackets() {
        for expected in [-1.9999, -1.9, 2.0, 25.0] {
            let price = bond_metrics(1000.0, 0.05, expected, 10.0, 2).unwrap().price;

            let actual = compute_bond_ytm(price, 1000.0, 0.05, 10.0, 2).unwrap();

            assert!((actual - expected).abs() < 1e-12);
        }
    }

    #[test]
    fn ytm_invalid_inputs() {
        for price in [0.0, -1.0, f64::NAN, f64::INFINITY] {
            assert!(compute_bond_ytm(price, 1000.0, 0.05, 10.0, 2)
                .unwrap_err()
                .contains("price must be finite and > 0"));
        }

        assert!(compute_bond_ytm(100.0, 0.0, 0.05, 10.0, 2).is_err());
        assert!(compute_bond_ytm(100.0, 100.0, -0.05, 10.0, 2).is_err());
        assert!(compute_bond_ytm(100.0, 100.0, 0.05, 0.0, 2).is_err());
        assert!(compute_bond_ytm(100.0, 100.0, 0.05, 10.0, 0).is_err());
        assert!(compute_bond_ytm(100.0, 100.0, 0.05, 10.3, 2).is_err());
    }
}
