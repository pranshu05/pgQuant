use pgrx::prelude::*;

struct BondMetrics {
    price: f64,
    macaulay: f64,
    modified: f64,
    convexity: f64,
}

fn bond_metrics(
    face: f64,
    coupon_rate: f64,
    ytm: f64,
    years: f64,
    freq: i32,
) -> Result<BondMetrics, String> {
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
    if periods < 1.0 || (periods_exact - periods).abs() > 1e-9 {
        return Err("years * freq must be a whole number of periods".to_string());
    }
    let periods = periods as i64;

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
        let present_value = cash_flow / discount_base.powi(period as i32);
        price += present_value;
        weighted_time += time * present_value;
        convexity_sum += time * (time + 1.0 / freq as f64) * present_value;
    }

    if !price.is_finite() || price <= 0.0 {
        return Err("bond price is not finite".to_string());
    }

    let macaulay = weighted_time / price;
    Ok(BondMetrics {
        price,
        macaulay,
        modified: macaulay / discount_base,
        convexity: convexity_sum / (price * discount_base * discount_base),
    })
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
