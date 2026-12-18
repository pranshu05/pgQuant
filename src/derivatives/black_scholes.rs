use pgrx::prelude::*;

use super::norm_cdf;

/// Validates the shared Black-Scholes-Merton inputs.
///
/// `time` is in years, `rate`/`volatility`/`dividend_yield` are decimals
/// (0.05 = 5%), and `dividend_yield` is the continuous yield `q`. Every input
/// must be finite; `spot` and `strike` must be positive, and `time` and
/// `volatility` may be zero:
///
/// - `time = 0` prices the option at expiry, where it is worth its intrinsic
///   value (`max(S - K, 0)` for a call, `max(K - S, 0)` for a put).
/// - `volatility = 0` prices the deterministic discounted intrinsic value,
///   the `σ -> 0` limit of the general formula.
///
/// The risk-free rate may be negative; a negative dividend yield (cost of
/// carry) is allowed as well.
pub fn validate_bs_inputs(
    spot: f64,
    strike: f64,
    time: f64,
    rate: f64,
    volatility: f64,
    dividend_yield: f64,
) -> Result<(), &'static str> {
    if !spot.is_finite() {
        return Err("Spot price must be finite");
    }
    if spot <= 0.0 {
        return Err("Spot price must be greater than 0");
    }
    if !strike.is_finite() {
        return Err("Strike price must be finite");
    }
    if strike <= 0.0 {
        return Err("Strike price must be greater than 0");
    }
    if !time.is_finite() {
        return Err("Time to maturity must be finite");
    }
    if time < 0.0 {
        return Err("Time to maturity must be greater than or equal to 0");
    }
    if !volatility.is_finite() {
        return Err("Volatility must be finite");
    }
    if volatility < 0.0 {
        return Err("Volatility must be greater than or equal to 0");
    }
    if !rate.is_finite() {
        return Err("Risk-free rate must be finite");
    }
    if !dividend_yield.is_finite() {
        return Err("Dividend yield must be finite");
    }
    Ok(())
}

/// The `d1` and `d2` terms of the Black-Scholes-Merton formula.
///
/// Callers must run [`validate_bs_inputs`] first so that `volatility > 0` and
/// `time > 0` hold and no division by zero can occur.
pub fn bs_d1_d2(
    spot: f64,
    strike: f64,
    time: f64,
    rate: f64,
    volatility: f64,
    dividend_yield: f64,
) -> (f64, f64) {
    let sqrt_t = time.sqrt();
    let d1 = ((spot / strike).ln()
        + (rate - dividend_yield + 0.5 * volatility * volatility) * time)
        / (volatility * sqrt_t);
    let d2 = d1 - volatility * sqrt_t;
    (d1, d2)
}

/// Standalone mathematical computation for the Black-Scholes-Merton price of
/// a European option with continuous dividend yield `q`.
///
/// - `d1 = (ln(S/K) + (r - q + σ²/2)T) / (σ√T)`, `d2 = d1 - σ√T`
/// - `call = S·e^(−qT)·N(d1) − K·e^(−rT)·N(d2)`
/// - `put  = K·e^(−rT)·N(−d2) − S·e^(−qT)·N(−d1)`
///
/// Edge cases covered by the same closed form:
/// - `time = 0`: the option is at expiry and worth its intrinsic value.
/// - `volatility = 0` (with `time > 0`): the deterministic discounted
///   intrinsic value, which is the `σ -> 0` limit of the general formula.
///
/// `is_call` selects the payoff; the SQL wrapper maps the `option_type` text
/// onto it. Inputs follow the [`validate_bs_inputs`] conventions.
pub fn compute_bs_price(
    spot: f64,
    strike: f64,
    time: f64,
    rate: f64,
    volatility: f64,
    is_call: bool,
    dividend_yield: f64,
) -> Result<f64, &'static str> {
    validate_bs_inputs(spot, strike, time, rate, volatility, dividend_yield)?;

    // At expiry there is no time left for rates, dividends or volatility:
    // the price is the intrinsic value.
    if time == 0.0 {
        return Ok(if is_call {
            (spot - strike).max(0.0)
        } else {
            (strike - spot).max(0.0)
        });
    }

    let df_q = (-dividend_yield * time).exp();
    let df_r = (-rate * time).exp();

    // Zero volatility makes the price deterministic: the discounted
    // intrinsic value (the sigma -> 0 limit).
    if volatility == 0.0 {
        let deterministic = if is_call {
            spot * df_q - strike * df_r
        } else {
            strike * df_r - spot * df_q
        };
        return Ok(deterministic.max(0.0));
    }

    // Extreme inputs: sigma (or sigma^2·T/2) so large that the quadratic
    // term in d1 overflows. The option is then at its sigma -> infinity
    // limit: call -> S·e^-qT, put -> K·e^-rT. Non-finite discount factors
    // have no meaningful limit, so they error below.
    let total = (rate - dividend_yield + 0.5 * volatility * volatility) * time;
    let denom = volatility * time.sqrt();
    if !denom.is_finite() || total.is_infinite() {
        if total > 0.0 && df_q.is_finite() && df_r.is_finite() {
            return Ok(if is_call { spot * df_q } else { strike * df_r });
        }
        return Err("Option price overflowed: inputs are too extreme");
    }

    let (d1, d2) = bs_d1_d2(spot, strike, time, rate, volatility, dividend_yield);

    let price = if is_call {
        spot * df_q * norm_cdf(d1) - strike * df_r * norm_cdf(d2)
    } else {
        strike * df_r * norm_cdf(-d2) - spot * df_q * norm_cdf(-d1)
    };

    if !price.is_finite() {
        return Err("Option price overflowed: inputs are too extreme");
    }
    Ok(price)
}

/// Prices a European call or put option with the Black-Scholes-Merton model.
///
/// - `spot`: current underlying price (must be > 0)
/// - `strike`: option strike price (must be > 0)
/// - `time`: time to maturity in years (e.g. `30.0 / 365`; must be >= 0 —
///   `0` prices the option at expiry, i.e. its intrinsic value)
/// - `rate`: risk-free rate as a decimal (0.05 = 5%; may be negative)
/// - `volatility`: annualized volatility as a decimal (0.20 = 20%; must be
///   >= 0 — `0` prices the deterministic discounted intrinsic value)
/// - `option_type`: `'call'` or `'put'` (case-insensitive, surrounding
///   whitespace is ignored)
/// - `dividend_yield`: continuous dividend yield `q` as a decimal (default 0.0)
#[pg_extern]
pub fn pgquant_bs_price(
    spot: f64,
    strike: f64,
    time: f64,
    rate: f64,
    volatility: f64,
    option_type: &str,
    dividend_yield: default!(f64, 0.0),
) -> f64 {
    let is_call = match option_type.trim().to_ascii_lowercase().as_str() {
        "call" => true,
        "put" => false,
        _ => pgrx::error!("Option type must be 'call' or 'put'"),
    };

    compute_bs_price(
        spot,
        strike,
        time,
        rate,
        volatility,
        is_call,
        dividend_yield,
    )
    .unwrap_or_else(|e| pgrx::error!("{}", e))
}

#[cfg(test)]
mod unit_tests {
    use super::*;

    #[test]
    fn test_hull_textbook_values() {
        // Hull, "Options, Futures, and Other Derivatives": S=42, K=40,
        // T=0.5, r=0.10, sigma=0.20, q=0 -> call 4.7594, put 0.8086.
        let call = compute_bs_price(42.0, 40.0, 0.5, 0.10, 0.20, true, 0.0).unwrap();
        let put = compute_bs_price(42.0, 40.0, 0.5, 0.10, 0.20, false, 0.0).unwrap();
        assert!((call - 4.7594).abs() < 1e-4, "call = {}", call);
        assert!((put - 0.8086).abs() < 1e-4, "put = {}", put);
    }

    #[test]
    fn test_hand_computed_dividend_values() {
        // S=K=100, T=1, r=0.05, sigma=0.20, q=0.03 gives
        // d1 = (0.05 - 0.03 + 0.02) / 0.2 = 0.2, d2 = 0.0, so
        // call = 100·e^-0.03·Φ(0.2) - 100·e^-0.05·Φ(0)
        //      = 56.2140 - 47.5615 = 8.6525
        // put  = 47.5615 - 40.8306 = 6.7309
        let call = compute_bs_price(100.0, 100.0, 1.0, 0.05, 0.20, true, 0.03).unwrap();
        let put = compute_bs_price(100.0, 100.0, 1.0, 0.05, 0.20, false, 0.03).unwrap();
        assert!((call - 8.6525).abs() < 1e-4, "call = {}", call);
        assert!((put - 6.7309).abs() < 1e-4, "put = {}", put);
    }

    #[test]
    fn test_put_call_parity_with_dividend() {
        let spot = 100.0;
        let strike = 105.0;
        let time = 0.75;
        let rate = 0.03;
        let volatility = 0.25;
        let q = 0.02;

        let call = compute_bs_price(spot, strike, time, rate, volatility, true, q).unwrap();
        let put = compute_bs_price(spot, strike, time, rate, volatility, false, q).unwrap();
        let parity = spot * (-q * time).exp() - strike * (-rate * time).exp();
        assert!(
            (call - put - parity).abs() < 1e-12,
            "call - put = {}",
            call - put
        );
    }

    #[test]
    fn test_sigma_limits() {
        // sigma -> 0: the price converges to the (discounted) intrinsic value.
        let intrinsic = 100.0 - 90.0 * (-0.05_f64).exp();
        let itm = compute_bs_price(100.0, 90.0, 1.0, 0.05, 1e-12, true, 0.0).unwrap();
        assert!((itm - intrinsic).abs() < 1e-9, "itm = {}", itm);

        let otm = compute_bs_price(90.0, 100.0, 1.0, 0.05, 1e-12, true, 0.0).unwrap();
        assert!(otm.abs() < 1e-9, "otm = {}", otm);

        // sigma -> inf: call -> S·e^-qT, put -> K·e^-rT.
        let call_inf = compute_bs_price(100.0, 100.0, 1.0, 0.05, 1000.0, true, 0.02).unwrap();
        assert!(
            (call_inf - 100.0 * (-0.02_f64).exp()).abs() < 1e-6,
            "call_inf = {}",
            call_inf
        );

        let put_inf = compute_bs_price(100.0, 100.0, 1.0, 0.05, 1000.0, false, 0.02).unwrap();
        assert!(
            (put_inf - 100.0 * (-0.05_f64).exp()).abs() < 1e-6,
            "put_inf = {}",
            put_inf
        );
    }

    #[test]
    fn test_negative_rate_and_dividend_are_allowed() {
        // Negative rates (e.g. EUR) and negative carry are valid inputs.
        let call = compute_bs_price(100.0, 100.0, 1.0, -0.005, 0.20, true, -0.01).unwrap();
        assert!(call.is_finite() && call > 0.0);
    }

    #[test]
    fn test_expiry_intrinsic_value() {
        // At expiry (time = 0) the price is the intrinsic value; rates,
        // dividends and volatility all drop out.
        let itm_call = compute_bs_price(105.0, 100.0, 0.0, 0.10, 0.30, true, 0.05).unwrap();
        assert_eq!(itm_call, 5.0);

        let otm_call = compute_bs_price(95.0, 100.0, 0.0, 0.10, 0.30, true, 0.05).unwrap();
        assert_eq!(otm_call, 0.0);

        let itm_put = compute_bs_price(95.0, 100.0, 0.0, 0.10, 0.30, false, 0.05).unwrap();
        assert_eq!(itm_put, 5.0);

        let otm_put = compute_bs_price(105.0, 100.0, 0.0, 0.10, 0.30, false, 0.05).unwrap();
        assert_eq!(otm_put, 0.0);

        let atm = compute_bs_price(100.0, 100.0, 0.0, 0.10, 0.30, true, 0.05).unwrap();
        assert_eq!(atm, 0.0);
    }

    #[test]
    fn test_zero_volatility_discounted_intrinsic() {
        // volatility = 0 with time > 0: the price is deterministic,
        // max(S·e^-qT - K·e^-rT, 0) for a call, mirrored for a put.
        let call = compute_bs_price(100.0, 90.0, 1.0, 0.05, 0.0, true, 0.02).unwrap();
        let expected_call = 100.0 * (-0.02_f64).exp() - 90.0 * (-0.05_f64).exp();
        assert_eq!(call, expected_call);

        let otm_call = compute_bs_price(90.0, 100.0, 1.0, 0.05, 0.0, true, 0.02).unwrap();
        assert_eq!(otm_call, 0.0);

        let put = compute_bs_price(90.0, 100.0, 1.0, 0.05, 0.0, false, 0.02).unwrap();
        let expected_put = 100.0 * (-0.05_f64).exp() - 90.0 * (-0.02_f64).exp();
        assert_eq!(put, expected_put);

        let otm_put = compute_bs_price(100.0, 90.0, 1.0, 0.05, 0.0, false, 0.02).unwrap();
        assert_eq!(otm_put, 0.0);
    }

    #[test]
    fn test_extreme_volatility_sigma_infinity_limit() {
        // sigma so large the quadratic term overflows: the price is at its
        // sigma -> infinity limit, call -> S·e^-qT, put -> K·e^-rT.
        let call = compute_bs_price(100.0, 90.0, 4.0, 0.05, 1e308, true, 0.02).unwrap();
        assert_eq!(call, 100.0 * (-0.08_f64).exp());

        let put = compute_bs_price(100.0, 90.0, 4.0, 0.05, 1e308, false, 0.02).unwrap();
        assert_eq!(put, 90.0 * (-0.20_f64).exp());

        // sigma^2/2 alone overflows while sigma·sqrt(T) stays finite.
        let call2 = compute_bs_price(100.0, 90.0, 1.0, 0.05, 1e200, true, 0.0).unwrap();
        assert_eq!(call2, 100.0);
    }

    #[test]
    fn test_extreme_rate_overflows_to_error() {
        // df_r = e^1000 overflows to infinity; there is no clean limit.
        let err = compute_bs_price(100.0, 100.0, 1.0, -1000.0, 0.2, true, 0.0).unwrap_err();
        assert_eq!(err, "Option price overflowed: inputs are too extreme");
    }

    #[test]
    fn test_validation_errors() {
        let cases: Vec<(f64, f64, f64, f64, f64, f64, &str)> = vec![
            (
                f64::NAN,
                100.0,
                1.0,
                0.05,
                0.2,
                0.0,
                "Spot price must be finite",
            ),
            (
                0.0,
                100.0,
                1.0,
                0.05,
                0.2,
                0.0,
                "Spot price must be greater than 0",
            ),
            (
                -5.0,
                100.0,
                1.0,
                0.05,
                0.2,
                0.0,
                "Spot price must be greater than 0",
            ),
            (
                100.0,
                f64::INFINITY,
                1.0,
                0.05,
                0.2,
                0.0,
                "Strike price must be finite",
            ),
            (
                100.0,
                0.0,
                1.0,
                0.05,
                0.2,
                0.0,
                "Strike price must be greater than 0",
            ),
            (
                100.0,
                100.0,
                f64::NAN,
                0.05,
                0.2,
                0.0,
                "Time to maturity must be finite",
            ),
            (
                100.0,
                100.0,
                -1.0,
                0.05,
                0.2,
                0.0,
                "Time to maturity must be greater than or equal to 0",
            ),
            (
                100.0,
                100.0,
                1.0,
                0.05,
                f64::NAN,
                0.0,
                "Volatility must be finite",
            ),
            (
                100.0,
                100.0,
                1.0,
                0.05,
                -0.5,
                0.0,
                "Volatility must be greater than or equal to 0",
            ),
            (
                100.0,
                100.0,
                1.0,
                f64::NAN,
                0.2,
                0.0,
                "Risk-free rate must be finite",
            ),
            (
                100.0,
                100.0,
                1.0,
                0.05,
                0.2,
                f64::INFINITY,
                "Dividend yield must be finite",
            ),
        ];

        for (spot, strike, time, rate, vol, q, expected) in cases {
            let err = compute_bs_price(spot, strike, time, rate, vol, true, q).unwrap_err();
            assert_eq!(err, expected);
        }
    }
}

#[cfg(feature = "pg_test")]
#[pg_schema]
mod tests {
    use super::{compute_bs_price, pgquant_bs_price};
    use pgrx::prelude::*;

    #[pg_test]
    fn test_pgquant_bs_price_hull_values() {
        let call: f64 =
            Spi::get_one::<f64>("SELECT pgquant_bs_price(42.0, 40.0, 0.5, 0.10, 0.20, 'call')")
                .unwrap()
                .unwrap();
        assert!((call - 4.7594).abs() < 1e-4, "call = {}", call);

        let put: f64 =
            Spi::get_one::<f64>("SELECT pgquant_bs_price(42.0, 40.0, 0.5, 0.10, 0.20, 'put')")
                .unwrap()
                .unwrap();
        assert!((put - 0.8086).abs() < 1e-4, "put = {}", put);
    }

    #[pg_test]
    fn test_pgquant_bs_price_dividend_parity_and_case() {
        // 'CALL' in uppercase must parse identically to 'call'.
        let upper: f64 = Spi::get_one::<f64>(
            "SELECT pgquant_bs_price(100.0, 100.0, 1.0, 0.05, 0.20, 'CALL', 0.03)",
        )
        .unwrap()
        .unwrap();
        let expected = compute_bs_price(100.0, 100.0, 1.0, 0.05, 0.20, true, 0.03).unwrap();
        assert_eq!(upper, expected);

        // Put-call parity with a dividend yield, evaluated entirely in SQL.
        let parity: f64 = Spi::get_one::<f64>(
            "SELECT pgquant_bs_price(100.0, 100.0, 1.0, 0.05, 0.20, 'call', 0.03)
                  - pgquant_bs_price(100.0, 100.0, 1.0, 0.05, 0.20, 'put', 0.03)
                  - (100.0 * exp(-0.03) - 100.0 * exp(-0.05))",
        )
        .unwrap()
        .unwrap();
        assert!(parity.abs() < 1e-12, "parity = {}", parity);
    }

    #[pg_test]
    fn test_pgquant_bs_price_default_dividend_yield() {
        // Omitting dividend_yield must equal passing 0.0 explicitly.
        let defaulted: f64 =
            Spi::get_one::<f64>("SELECT pgquant_bs_price(100.0, 105.0, 0.5, 0.05, 0.20, 'call')")
                .unwrap()
                .unwrap();
        let explicit: f64 = Spi::get_one::<f64>(
            "SELECT pgquant_bs_price(100.0, 105.0, 0.5, 0.05, 0.20, 'call', 0.0)",
        )
        .unwrap()
        .unwrap();
        assert_eq!(defaulted, explicit);
    }

    #[pg_test]
    fn test_pgquant_bs_price_sigma_infinity_limit() {
        // Extreme sigma: the SQL price must land on the sigma-infinity limit.
        let call: f64 = Spi::get_one::<f64>(
            "SELECT pgquant_bs_price(100.0, 90.0, 4.0, 0.05, 1e308, 'call', 0.02)",
        )
        .unwrap()
        .unwrap();
        assert_eq!(call, 100.0 * (-0.08_f64).exp());
    }

    #[pg_test(error = "Option price overflowed: inputs are too extreme")]
    fn test_pgquant_bs_price_overflow_error() {
        pgquant_bs_price(100.0, 100.0, 1.0, -1000.0, 0.2, "call", 0.0);
    }

    #[pg_test]
    fn test_pgquant_bs_price_strict_null() {
        // Non-optional arguments are STRICT: a NULL input yields NULL, not
        // an error.
        let n: Option<f64> =
            Spi::get_one::<f64>("SELECT pgquant_bs_price(NULL, 100.0, 1.0, 0.05, 0.20, 'call')")
                .unwrap();
        assert_eq!(n, None);
    }

    #[pg_test]
    fn test_pgquant_bs_price_expiry_intrinsic() {
        // At expiry (time = 0) the price is the intrinsic value.
        let itm_call: f64 =
            Spi::get_one::<f64>("SELECT pgquant_bs_price(105.0, 100.0, 0.0, 0.10, 0.30, 'call')")
                .unwrap()
                .unwrap();
        assert_eq!(itm_call, 5.0);

        let otm_put: f64 =
            Spi::get_one::<f64>("SELECT pgquant_bs_price(105.0, 100.0, 0.0, 0.10, 0.30, 'put')")
                .unwrap()
                .unwrap();
        assert_eq!(otm_put, 0.0);
    }

    #[pg_test]
    fn test_pgquant_bs_price_zero_volatility() {
        // volatility = 0 prices the deterministic discounted intrinsic value.
        let call: f64 = Spi::get_one::<f64>(
            "SELECT pgquant_bs_price(100.0, 90.0, 1.0, 0.05, 0.0, 'call', 0.02)",
        )
        .unwrap()
        .unwrap();
        let expected = 100.0 * (-0.02_f64).exp() - 90.0 * (-0.05_f64).exp();
        assert_eq!(call, expected);

        let otm: f64 = Spi::get_one::<f64>(
            "SELECT pgquant_bs_price(90.0, 100.0, 1.0, 0.05, 0.0, 'call', 0.02)",
        )
        .unwrap()
        .unwrap();
        assert_eq!(otm, 0.0);
    }

    #[pg_test]
    fn test_pgquant_bs_price_trims_option_type() {
        // Leading/trailing whitespace in option_type is ignored.
        let trimmed: f64 =
            Spi::get_one::<f64>("SELECT pgquant_bs_price(42.0, 40.0, 0.5, 0.10, 0.20, ' call ')")
                .unwrap()
                .unwrap();
        let plain: f64 =
            Spi::get_one::<f64>("SELECT pgquant_bs_price(42.0, 40.0, 0.5, 0.10, 0.20, 'call')")
                .unwrap()
                .unwrap();
        assert_eq!(trimmed, plain);
    }

    #[pg_test(error = "Option type must be 'call' or 'put'")]
    fn test_pgquant_bs_price_bad_option_type() {
        pgquant_bs_price(100.0, 100.0, 1.0, 0.05, 0.20, "straddle", 0.0);
    }

    #[pg_test(error = "Spot price must be greater than 0")]
    fn test_pgquant_bs_price_nonpositive_spot() {
        pgquant_bs_price(0.0, 100.0, 1.0, 0.05, 0.20, "call", 0.0);
    }

    #[pg_test(error = "Strike price must be greater than 0")]
    fn test_pgquant_bs_price_nonpositive_strike() {
        pgquant_bs_price(100.0, -100.0, 1.0, 0.05, 0.20, "call", 0.0);
    }

    #[pg_test(error = "Time to maturity must be greater than or equal to 0")]
    fn test_pgquant_bs_price_negative_time() {
        pgquant_bs_price(100.0, 100.0, -1.0, 0.05, 0.20, "call", 0.0);
    }

    #[pg_test(error = "Volatility must be greater than or equal to 0")]
    fn test_pgquant_bs_price_negative_volatility() {
        pgquant_bs_price(100.0, 100.0, 1.0, 0.05, -0.5, "call", 0.0);
    }
}
