use argmin::core::{CostFunction, Executor, State};
use argmin::solver::brent::BrentRoot;
use pgrx::prelude::*;

use super::black_scholes::{compute_bs_price, validate_bs_inputs};

/// Root-finding problem `price(σ) − option_price = 0`.
///
/// The Black-Scholes-Merton price is strictly increasing in volatility, so
/// the root is unique and Brent's method is well behaved even where vega is
/// tiny (deep ITM/OTM), because it is bracketing rather than Newton-based.
struct ImpliedVolProblem {
    target: f64,
    volatility_scale: f64,
    spot: f64,
    strike: f64,
    time: f64,
    rate: f64,
    is_call: bool,
    dividend_yield: f64,
}

impl CostFunction for ImpliedVolProblem {
    type Param = f64;
    type Output = f64;

    fn cost(&self, scaled_sigma: &Self::Param) -> Result<Self::Output, argmin::core::Error> {
        #[cfg(not(test))]
        pgrx::check_for_interrupts!();
        let price = compute_bs_price(
            self.spot,
            self.strike,
            self.time,
            self.rate,
            *scaled_sigma / self.volatility_scale,
            self.is_call,
            self.dividend_yield,
        )
        .map_err(argmin::core::Error::msg)?;
        Ok(price - self.target)
    }
}

/// Standalone mathematical computation for the implied volatility: the value
/// of `σ` for which the Black-Scholes-Merton price equals `option_price`.
///
/// The option price is strictly increasing in volatility, so the root is
/// unique whenever the price sits strictly between the deterministic
/// zero-volatility value and the volatility-∞ bound:
///
/// - call: `max(0, S·e^-qT − K·e^-rT) < price < S·e^-qT`
/// - put:  `max(0, K·e^-rT − S·e^-qT) < price < K·e^-rT`
///
/// Edge cases:
/// - `time = 0`: every σ prices the option at its intrinsic value, so σ is
///   not identifiable -> error.
/// - `price` equal to the deterministic zero-volatility value: the unique
///   root is `σ = 0`.
/// - `price` equal to the upper bound: the root is at infinity -> error.
/// - `price` outside the bounds: no σ exists -> error.
///
/// `tolerance` targets absolute accuracy in annualized volatility, subject
/// to floating-point resolution. Short maturities use total volatility
/// as the search parameter, with the tolerance scaled accordingly.
#[allow(clippy::too_many_arguments)]
pub fn compute_implied_volatility(
    option_price: f64,
    spot: f64,
    strike: f64,
    time: f64,
    rate: f64,
    is_call: bool,
    dividend_yield: f64,
    tolerance: f64,
) -> Result<f64, String> {
    // The implied-volatility function takes no sigma: validate every other
    // field using a placeholder volatility that always passes the
    // volatility checks in validate_bs_inputs.
    validate_bs_inputs(spot, strike, time, rate, 0.2, dividend_yield).map_err(String::from)?;

    if !option_price.is_finite() {
        return Err("Option price must be finite".to_string());
    }
    if option_price < 0.0 {
        return Err("Option price must be greater than or equal to 0".to_string());
    }
    if !tolerance.is_finite() {
        return Err("Tolerance must be finite".to_string());
    }
    if tolerance <= 0.0 {
        return Err("Tolerance must be greater than 0".to_string());
    }
    if time == 0.0 {
        return Err("Implied volatility is undefined at expiry".to_string());
    }

    let df_q = (-dividend_yield * time).exp();
    let df_r = (-rate * time).exp();

    let lower = if is_call {
        (spot * df_q - strike * df_r).max(0.0)
    } else {
        (strike * df_r - spot * df_q).max(0.0)
    };
    let upper = if is_call { spot * df_q } else { strike * df_r };

    // The deterministic zero-volatility value is the unique root when the
    // market price lands exactly on it.
    if option_price == lower {
        return Ok(0.0);
    }
    if option_price < lower || option_price >= upper {
        return Err(
            "Option price is outside the no-arbitrage bounds; implied volatility does not exist"
                .to_string(),
        );
    }

    // Search total volatility for short maturities to avoid an
    // excessively large annualized-volatility bracket. Keep the
    // original parameterization for T >= 1 to preserve bit-identical results.
    let volatility_scale = time.sqrt().min(1.0);
    let mut scaled_hi = 0.5_f64;
    let mut hi_price = compute_bs_price(
        spot,
        strike,
        time,
        rate,
        scaled_hi / volatility_scale,
        is_call,
        dividend_yield,
    )
    .map_err(String::from)?;
    let mut iterations = 0;
    while hi_price < option_price && iterations < 100 {
        #[cfg(not(test))]
        pgrx::check_for_interrupts!();
        scaled_hi *= 2.0;
        hi_price = compute_bs_price(
            spot,
            strike,
            time,
            rate,
            scaled_hi / volatility_scale,
            is_call,
            dividend_yield,
        )
        .map_err(String::from)?;
        iterations += 1;
    }
    if hi_price < option_price {
        return Err(
            "Option price is outside the no-arbitrage bounds; implied volatility does not exist"
                .to_string(),
        );
    }

    let problem = ImpliedVolProblem {
        target: option_price,
        volatility_scale,
        spot,
        strike,
        time,
        rate,
        is_call,
        dividend_yield,
    };

    let solver = BrentRoot::new(0.0_f64, scaled_hi, tolerance * volatility_scale);
    let result = Executor::new(problem, solver)
        .configure(|state| state.max_iters(200))
        .run()
        .map_err(|e| format!("Implied volatility root finding failed: {}", e))?;

    let sigma = result
        .state()
        .get_best_param()
        .ok_or_else(|| "Implied volatility root finding failed: no root found".to_string())?;

    Ok(*sigma / volatility_scale)
}

/// Recovers the volatility implied by a market option price under the
/// Black-Scholes-Merton model.
///
/// - `option_price`: the observed market price (must be >= 0)
/// - `spot`, `strike`, `time`, `rate`: same conventions as
///   `pgquant_bs_price` (`time > 0`; at expiry implied volatility is
///   undefined)
/// - `option_type`: `'call'` or `'put'` (case-insensitive, trimmed)
/// - `dividend_yield`: continuous dividend yield `q` (default 0.0)
/// - `tolerance`: target absolute accuracy in annualized volatility,
///   subject to floating-point resolution (default 1e-8; must be > 0)
///
/// The price must lie strictly between the deterministic zero-volatility
/// value and the volatility-∞ bound of the option, otherwise an error is
/// raised. Returns the volatility as a decimal (0.20 = 20%).
#[allow(clippy::too_many_arguments)]
#[pg_extern]
pub fn pgquant_implied_volatility(
    option_price: f64,
    spot: f64,
    strike: f64,
    time: f64,
    rate: f64,
    option_type: &str,
    dividend_yield: default!(f64, 0.0),
    tolerance: default!(f64, 1e-8),
) -> f64 {
    let is_call = match option_type.trim().to_ascii_lowercase().as_str() {
        "call" => true,
        "put" => false,
        _ => pgrx::error!("Option type must be 'call' or 'put'"),
    };

    compute_implied_volatility(
        option_price,
        spot,
        strike,
        time,
        rate,
        is_call,
        dividend_yield,
        tolerance,
    )
    .unwrap_or_else(|e| pgrx::error!("{}", e))
}

#[cfg(test)]
mod unit_tests {
    use super::*;

    fn round_trip(spot: f64, strike: f64, time: f64, rate: f64, sigma: f64, is_call: bool, q: f64) {
        let price = compute_bs_price(spot, strike, time, rate, sigma, is_call, q).unwrap();
        let iv =
            compute_implied_volatility(price, spot, strike, time, rate, is_call, q, 1e-8).unwrap();
        assert!(
            (iv - sigma).abs() < 1e-6,
            "sigma = {}, iv = {} (price {})",
            sigma,
            iv,
            price
        );
    }

    #[test]
    fn test_implied_volatility_extreme_maturity() {
        let price = 38.29249225480262;
        let expected = 1e50;

        for is_call in [true, false] {
            let iv =
                compute_implied_volatility(price, 100.0, 100.0, 1e-100, 0.0, is_call, 0.0, 1e-8)
                    .unwrap();

            assert!((iv / expected - 1.0).abs() < 1e-8);
        }
    }

    #[test]
    fn test_implied_volatility_short_maturity_reference() {
        for time in [1e-64_f64, 1e-100, 1e-300, f64::from_bits(1)] {
            for (spot, strike, v, call, put) in [
                (100.0, 100.0, 0.2, 7.965567455405796, 7.965567455405796),
                (100.0, 100.0, 1.0, 38.29249225480262, 38.29249225480262),
                (100.0, 100.0, 3.0, 86.63855974622838, 86.63855974622838),
                (100.0, 105.0, 0.3, 9.881655682215353, 14.881655682215346),
                (100.0, 70.0, 0.8, 43.838221805958455, 13.838221805958451),
            ] {
                let expected = v / time.sqrt();

                for (price, is_call) in [(call, true), (put, false)] {
                    let iv = compute_implied_volatility(
                        price, spot, strike, time, 0.0, is_call, 0.0, 1e-8,
                    )
                    .unwrap();

                    assert!(
                        (iv / expected - 1.0).abs() < 1e-12,
                        "time={time:e}, expected={expected:e}, iv={iv:e}"
                    );
                }
            }
        }
    }

    #[test]
    fn test_implied_volatility_short_maturity_small_total_volatility() {
        for (time, price) in [
            (1e-100, 7.978845608028654e-50),
            (1e-300, 7.978845608028654e-150),
        ] {
            let iv = compute_implied_volatility(price, 100.0, 100.0, time, 0.0, true, 0.0, 1e-8)
                .unwrap();

            assert!((iv - 0.2).abs() < 1e-8, "iv={iv:e}");
        }
    }

    #[test]
    fn test_implied_volatility_scaling_boundary() {
        for time in [0.99, 1.01] {
            for sigma in [0.2, 0.8] {
                round_trip(100.0, 105.0, time, 0.03, sigma, true, 0.02);
                round_trip(105.0, 100.0, time, 0.03, sigma, false, 0.02);
            }
        }
    }

    #[test]
    fn test_round_trips_call_and_put() {
        for sigma in [0.05, 0.2, 0.5, 2.0] {
            round_trip(100.0, 100.0, 1.0, 0.05, sigma, true, 0.0);
            round_trip(100.0, 100.0, 1.0, 0.05, sigma, false, 0.0);
            round_trip(100.0, 105.0, 0.5, 0.03, sigma, true, 0.02);
            round_trip(105.0, 100.0, 0.5, 0.03, sigma, false, 0.02);
        }
    }

    #[test]
    fn test_round_trips_deep_moneyness() {
        // Tiny vega at deep ITM/OTM still converges because Brent is
        // bracketing.
        round_trip(100.0, 50.0, 1.0, 0.05, 0.3, true, 0.0);
        round_trip(100.0, 200.0, 1.0, 0.05, 0.3, true, 0.0);
        round_trip(100.0, 50.0, 1.0, 0.05, 0.3, false, 0.0);
        round_trip(100.0, 200.0, 1.0, 0.05, 0.3, false, 0.0);
    }

    #[test]
    fn test_zero_volatility_price_returns_zero() {
        // Market price equal to the deterministic value: the root is sigma=0.
        // q = 0.02 discounts the spot, r = 0.05 discounts the strike.
        let deterministic = 100.0 * (-0.02_f64).exp() - 90.0 * (-0.05_f64).exp();
        let iv =
            compute_implied_volatility(deterministic, 100.0, 90.0, 1.0, 0.05, true, 0.02, 1e-8)
                .unwrap();
        assert_eq!(iv, 0.0);

        // Deep OTM with zero deterministic value: price 0 also maps to 0.
        let iv = compute_implied_volatility(0.0, 90.0, 100.0, 1.0, 0.05, true, 0.02, 1e-8).unwrap();
        assert_eq!(iv, 0.0);
    }

    #[test]
    fn test_no_arbitrage_errors() {
        let below =
            compute_implied_volatility(0.5, 100.0, 90.0, 1.0, 0.05, true, 0.0, 1e-8).unwrap_err();
        assert_eq!(
            below,
            "Option price is outside the no-arbitrage bounds; implied volatility does not exist"
        );

        // Above the volatility-infinity bound (S·e^-qT for a call).
        let above =
            compute_implied_volatility(100.1, 100.0, 90.0, 1.0, 0.05, true, 0.0, 1e-8).unwrap_err();
        assert_eq!(
            above,
            "Option price is outside the no-arbitrage bounds; implied volatility does not exist"
        );

        // Exactly at the upper bound: the root is at infinity.
        let at_upper =
            compute_implied_volatility(100.0, 100.0, 90.0, 1.0, 0.05, true, 0.0, 1e-8).unwrap_err();
        assert_eq!(
            at_upper,
            "Option price is outside the no-arbitrage bounds; implied volatility does not exist"
        );
    }

    #[test]
    fn test_expiry_error() {
        let err =
            compute_implied_volatility(5.0, 105.0, 100.0, 0.0, 0.05, true, 0.0, 1e-8).unwrap_err();
        assert_eq!(err, "Implied volatility is undefined at expiry");
    }

    #[test]
    fn test_validation_errors() {
        let err = compute_implied_volatility(f64::NAN, 100.0, 100.0, 1.0, 0.05, true, 0.0, 1e-8)
            .unwrap_err();
        assert_eq!(err, "Option price must be finite");

        let err =
            compute_implied_volatility(-1.0, 100.0, 100.0, 1.0, 0.05, true, 0.0, 1e-8).unwrap_err();
        assert_eq!(err, "Option price must be greater than or equal to 0");

        let err =
            compute_implied_volatility(5.0, 100.0, 100.0, 1.0, 0.05, true, 0.0, 0.0).unwrap_err();
        assert_eq!(err, "Tolerance must be greater than 0");

        let err = compute_implied_volatility(5.0, 100.0, 100.0, 1.0, 0.05, true, 0.0, f64::NAN)
            .unwrap_err();
        assert_eq!(err, "Tolerance must be finite");

        let err =
            compute_implied_volatility(5.0, 0.0, 100.0, 1.0, 0.05, true, 0.0, 1e-8).unwrap_err();
        assert_eq!(err, "Spot price must be greater than 0");
    }
}

#[cfg(feature = "pg_test")]
#[pg_schema]
mod tests {
    use super::{compute_bs_price, compute_implied_volatility, pgquant_implied_volatility};
    use pgrx::prelude::*;

    #[pg_test]
    fn test_pgquant_implied_volatility_extreme_maturity() {
        let iv = Spi::get_one::<f64>(
            "SELECT pgquant_implied_volatility(
                38.29249225480262, 100, 100, 1e-100, 0, 'call'
            )",
        )
        .unwrap()
        .unwrap();

        assert!((iv / 1e50 - 1.0).abs() < 1e-12);
    }

    #[pg_test]
    fn test_pgquant_implied_volatility_round_trip_sql() {
        // Price computed in SQL, implied volatility recovered in SQL.
        let iv: f64 = Spi::get_one::<f64>(
            "SELECT pgquant_implied_volatility(
                 pgquant_bs_price(100.0, 105.0, 0.5, 0.03, 0.22, 'call', 0.02),
                 100.0, 105.0, 0.5, 0.03, 'call', 0.02)",
        )
        .unwrap()
        .unwrap();
        assert!((iv - 0.22).abs() < 1e-6, "iv = {}", iv);

        let iv_put: f64 = Spi::get_one::<f64>(
            "SELECT pgquant_implied_volatility(
                 pgquant_bs_price(105.0, 100.0, 0.5, 0.03, 0.22, 'put', 0.02),
                 105.0, 100.0, 0.5, 0.03, 'put', 0.02)",
        )
        .unwrap()
        .unwrap();
        assert!((iv_put - 0.22).abs() < 1e-6, "iv_put = {}", iv_put);
    }

    #[pg_test]
    fn test_pgquant_implied_volatility_default_tolerance() {
        // Defaulted tolerance matches the explicit one.
        let price = compute_bs_price(42.0, 40.0, 0.5, 0.10, 0.20, true, 0.0).unwrap();
        let defaulted: f64 = Spi::get_one::<f64>(&format!(
            "SELECT pgquant_implied_volatility({price}, 42.0, 40.0, 0.5, 0.10, 'call')"
        ))
        .unwrap()
        .unwrap();
        let explicit: f64 = Spi::get_one::<f64>(&format!(
            "SELECT pgquant_implied_volatility({price}, 42.0, 40.0, 0.5, 0.10, 'call', 0.0, 1e-8)"
        ))
        .unwrap()
        .unwrap();
        assert_eq!(defaulted, explicit);
        assert!((defaulted - 0.20).abs() < 1e-6);
    }

    #[pg_test]
    fn test_pgquant_implied_volatility_trims_option_type() {
        let iv: f64 = Spi::get_one::<f64>(
            "SELECT pgquant_implied_volatility(
                 pgquant_bs_price(100.0, 100.0, 1.0, 0.05, 0.20, 'call'),
                 100.0, 100.0, 1.0, 0.05, ' CALL ')",
        )
        .unwrap()
        .unwrap();
        assert!((iv - 0.20).abs() < 1e-6);
    }

    #[pg_test]
    fn test_pgquant_implied_volatility_zero_volatility_price() {
        // Price computed by pgquant_bs_price at sigma = 0 lands exactly on
        // the deterministic bound, so the implied volatility is 0.
        let iv: f64 = Spi::get_one::<f64>(
            "SELECT pgquant_implied_volatility(
                 pgquant_bs_price(100.0, 90.0, 1.0, 0.05, 0.0, 'call'),
                 100.0, 90.0, 1.0, 0.05, 'call')",
        )
        .unwrap()
        .unwrap();
        assert_eq!(iv, 0.0);
    }

    #[pg_test]
    fn test_pgquant_implied_volatility_independent_reference() {
        // Prices computed by an independent erf-based implementation; the
        // SQL function must recover the volatilities they were priced with.
        let iv_call: f64 = Spi::get_one::<f64>(
            "SELECT pgquant_implied_volatility(8.465348524454015, 100.0, 105.0, 0.5, 0.03, 'call', 0.02)",
        )
        .unwrap()
        .unwrap();
        assert!((iv_call - 0.37).abs() < 1e-6, "iv_call = {}", iv_call);

        let iv_put: f64 = Spi::get_one::<f64>(
            "SELECT pgquant_implied_volatility(26.269757586684470, 105.0, 100.0, 0.75, 0.01, 'put', 0.015)",
        )
        .unwrap()
        .unwrap();
        assert!((iv_put - 0.83).abs() < 1e-6, "iv_put = {}", iv_put);
    }

    #[pg_test]
    fn test_pgquant_implied_volatility_strict_null() {
        // Non-optional arguments are STRICT: a NULL input yields NULL.
        let n: Option<f64> = Spi::get_one::<f64>(
            "SELECT pgquant_implied_volatility(NULL, 100.0, 100.0, 1.0, 0.05, 'call')",
        )
        .unwrap();
        assert_eq!(n, None);
    }

    #[pg_test(error = "Implied volatility is undefined at expiry")]
    fn test_pgquant_implied_volatility_expiry() {
        pgquant_implied_volatility(5.0, 105.0, 100.0, 0.0, 0.05, "call", 0.0, 1e-8);
    }

    #[pg_test(
        error = "Option price is outside the no-arbitrage bounds; implied volatility does not exist"
    )]
    fn test_pgquant_implied_volatility_below_intrinsic() {
        pgquant_implied_volatility(0.5, 100.0, 90.0, 1.0, 0.05, "call", 0.0, 1e-8);
    }

    #[pg_test(
        error = "Option price is outside the no-arbitrage bounds; implied volatility does not exist"
    )]
    fn test_pgquant_implied_volatility_above_upper_bound() {
        pgquant_implied_volatility(100.1, 100.0, 90.0, 1.0, 0.05, "call", 0.0, 1e-8);
    }

    #[pg_test(error = "Option price must be greater than or equal to 0")]
    fn test_pgquant_implied_volatility_negative_price() {
        pgquant_implied_volatility(-1.0, 100.0, 90.0, 1.0, 0.05, "call", 0.0, 1e-8);
    }

    #[pg_test(error = "Tolerance must be greater than 0")]
    fn test_pgquant_implied_volatility_bad_tolerance() {
        pgquant_implied_volatility(5.0, 100.0, 90.0, 1.0, 0.05, "call", 0.0, 0.0);
    }

    #[pg_test(error = "Option type must be 'call' or 'put'")]
    fn test_pgquant_implied_volatility_bad_option_type() {
        pgquant_implied_volatility(5.0, 100.0, 90.0, 1.0, 0.05, "straddle", 0.0, 1e-8);
    }
}
