use pgrx::prelude::*;

use super::black_scholes::{bs_d1_d2, validate_bs_inputs};
use super::{norm_cdf, norm_pdf};

/// The five first-order Black-Scholes-Merton Greeks.
///
/// `None` marks a Greek that is undefined for the given inputs (expiry, or
/// zero volatility for gamma/vega); the SQL function exposes these as NULL.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BsGreeks {
    pub delta: Option<f64>,
    pub gamma: Option<f64>,
    pub vega: Option<f64>,
    pub theta: Option<f64>,
    pub rho: Option<f64>,
}

/// Standalone mathematical computation for the Black-Scholes-Merton Greeks
/// of a European option with continuous dividend yield `q`.
///
/// Units are raw partial derivatives:
/// - `delta` per 1.0 unit of the spot
/// - `gamma` per 1.0 unit² of the spot
/// - `vega` per 1.0 unit of volatility
/// - `theta` per 1.0 year in the time-decay convention
///   (`theta = -∂price/∂T`; negative for long options unless the
///   rate/dividend terms dominate)
/// - `rho` per 1.0 unit of the risk-free rate
///
/// Edge cases:
/// - `time = 0` (expiry): every Greek is undefined -> all `None`.
/// - `volatility = 0` with `time > 0`: `gamma` and `vega` diverge -> `None`;
///   `delta`, `theta` and `rho` take their deterministic step-function
///   limits, with ITM meaning `S·e^-qT > K·e^-rT` for a call and the mirror
///   for a put.
///
/// Inputs follow the [`validate_bs_inputs`] conventions.
pub fn compute_bs_greeks(
    spot: f64,
    strike: f64,
    time: f64,
    rate: f64,
    volatility: f64,
    is_call: bool,
    dividend_yield: f64,
) -> Result<BsGreeks, &'static str> {
    validate_bs_inputs(spot, strike, time, rate, volatility, dividend_yield)?;

    // At expiry every Greek is undefined.
    if time == 0.0 {
        return Ok(BsGreeks {
            delta: None,
            gamma: None,
            vega: None,
            theta: None,
            rho: None,
        });
    }

    let sqrt_t = time.sqrt();
    let df_q = (-dividend_yield * time).exp();
    let df_r = (-rate * time).exp();

    // Zero volatility: the price is the discounted intrinsic value, so the
    // Greeks are step functions in moneyness. gamma and vega diverge.
    if volatility == 0.0 {
        let forward_intrinsic = if is_call {
            spot * df_q - strike * df_r
        } else {
            strike * df_r - spot * df_q
        };
        let itm = forward_intrinsic > 0.0;

        let delta = if itm {
            if is_call {
                df_q
            } else {
                -df_q
            }
        } else {
            0.0
        };
        let theta = if itm {
            let carry = dividend_yield * spot * df_q - rate * strike * df_r;
            if is_call {
                carry
            } else {
                -carry
            }
        } else {
            0.0
        };
        let rho = if itm {
            if is_call {
                time * strike * df_r
            } else {
                -time * strike * df_r
            }
        } else {
            0.0
        };

        return Ok(BsGreeks {
            delta: Some(delta),
            gamma: None,
            vega: None,
            theta: Some(theta),
            rho: Some(rho),
        });
    }

    // Extreme inputs: the quadratic term of d1 (or sigma·sqrt(T)) overflows.
    // At the sigma -> infinity limit the Greeks are
    //   call: delta = e^-qT, gamma = 0, vega = 0, theta = q·S·e^-qT, rho = 0
    //   put:  delta = 0,       gamma = 0, vega = 0, theta = r·K·e^-rT,
    //         rho = -T·K·e^-rT
    // Non-finite discount factors have no meaningful limit and error.
    let total = (rate - dividend_yield + 0.5 * volatility * volatility) * time;
    let denom = volatility * sqrt_t;
    if !denom.is_finite() || total.is_infinite() {
        if total > 0.0 && df_q.is_finite() && df_r.is_finite() {
            return Ok(BsGreeks {
                delta: Some(if is_call { df_q } else { 0.0 }),
                gamma: Some(0.0),
                vega: Some(0.0),
                theta: Some(if is_call {
                    dividend_yield * spot * df_q
                } else {
                    rate * strike * df_r
                }),
                rho: Some(if is_call { 0.0 } else { -time * strike * df_r }),
            });
        }
        return Err("Option price overflowed: inputs are too extreme");
    }

    let (d1, d2) = bs_d1_d2(spot, strike, time, rate, volatility, dividend_yield);
    let nd1 = norm_cdf(d1);
    let nd2 = norm_cdf(d2);
    let pdf_d1 = norm_pdf(d1);

    let delta = if is_call {
        df_q * nd1
    } else {
        df_q * (nd1 - 1.0)
    };
    let gamma = df_q * pdf_d1 / (spot * volatility * sqrt_t);
    let vega = spot * df_q * pdf_d1 * sqrt_t;

    let common_theta = -spot * df_q * pdf_d1 * volatility / (2.0 * sqrt_t);
    let theta = if is_call {
        common_theta - rate * strike * df_r * nd2 + dividend_yield * spot * df_q * nd1
    } else {
        common_theta + rate * strike * df_r * norm_cdf(-d2)
            - dividend_yield * spot * df_q * norm_cdf(-d1)
    };

    let rho = if is_call {
        time * strike * df_r * nd2
    } else {
        -time * strike * df_r * norm_cdf(-d2)
    };

    if !delta.is_finite()
        || !gamma.is_finite()
        || !vega.is_finite()
        || !theta.is_finite()
        || !rho.is_finite()
    {
        return Err("Option price overflowed: inputs are too extreme");
    }

    Ok(BsGreeks {
        delta: Some(delta),
        gamma: Some(gamma),
        vega: Some(vega),
        theta: Some(theta),
        rho: Some(rho),
    })
}

/// Computes the five first-order Black-Scholes-Merton Greeks of a European
/// call or put option.
///
/// - `spot`: current underlying price (must be > 0)
/// - `strike`: option strike price (must be > 0)
/// - `time`: time to maturity in years (must be >= 0; at `0` every Greek
///   is NULL because Greeks are undefined at expiry)
/// - `rate`: risk-free rate as a decimal (0.05 = 5%; may be negative)
/// - `volatility`: annualized volatility as a decimal (must be >= 0; at `0`
///   gamma and vega are NULL and delta/theta/rho take their step-function
///   limits)
/// - `option_type`: `'call'` or `'put'` (case-insensitive, surrounding
///   whitespace is ignored)
/// - `dividend_yield`: continuous dividend yield `q` as a decimal (default 0.0)
///
/// Returns one row of `(delta, gamma, vega, theta, rho)` in raw units:
/// delta per $1 spot, gamma per $1², vega per 1.0 vol, rho per 1.0 rate.
/// theta uses the time-decay convention (`theta = -∂price/∂T`, per year).
/// Divide vega/rho by 100 for per-1% sensitivity and theta by 365 for a
/// daily value.
#[allow(clippy::type_complexity)]
#[pg_extern]
pub fn pgquant_bs_greeks(
    spot: f64,
    strike: f64,
    time: f64,
    rate: f64,
    volatility: f64,
    option_type: &str,
    dividend_yield: default!(f64, 0.0),
) -> TableIterator<
    'static,
    (
        name!(delta, Option<f64>),
        name!(gamma, Option<f64>),
        name!(vega, Option<f64>),
        name!(theta, Option<f64>),
        name!(rho, Option<f64>),
    ),
> {
    let is_call = match option_type.trim().to_ascii_lowercase().as_str() {
        "call" => true,
        "put" => false,
        _ => pgrx::error!("Option type must be 'call' or 'put'"),
    };

    let greeks = compute_bs_greeks(
        spot,
        strike,
        time,
        rate,
        volatility,
        is_call,
        dividend_yield,
    )
    .unwrap_or_else(|e| pgrx::error!("{}", e));

    TableIterator::once((
        greeks.delta,
        greeks.gamma,
        greeks.vega,
        greeks.theta,
        greeks.rho,
    ))
}

#[cfg(test)]
mod unit_tests {
    use super::*;
    use crate::derivatives::black_scholes::compute_bs_price;

    #[test]
    fn test_finite_differences_match_price_function() {
        // The strongest independent check: every Greek must match the
        // central difference of compute_bs_price with the same parameters.
        let spot = 42.0;
        let strike = 40.0;
        let time = 0.5;
        let rate = 0.10;
        let volatility = 0.20;
        let q = 0.03;

        let g = compute_bs_greeks(spot, strike, time, rate, volatility, true, q).unwrap();

        let price =
            |s: f64, t: f64, r: f64, v: f64| compute_bs_price(s, strike, t, r, v, true, q).unwrap();

        let h = 1e-6;
        let delta_fd = (price(spot + h, time, rate, volatility)
            - price(spot - h, time, rate, volatility))
            / (2.0 * h);

        // A wider step for the second difference keeps cancellation error
        // small (gamma ~ 0.05, so h^2 ~ 1e-12 would drown in float dust).
        let hg = 1e-3;
        let gamma_fd = (price(spot + hg, time, rate, volatility)
            - 2.0 * price(spot, time, rate, volatility)
            + price(spot - hg, time, rate, volatility))
            / (hg * hg);

        let hv = 1e-6;
        let vega_fd = (price(spot, time, rate, volatility + hv)
            - price(spot, time, rate, volatility - hv))
            / (2.0 * hv);

        let ht = 1e-6;
        // theta follows the time-decay convention (negative of the partial
        // derivative with respect to time), so the finite difference is
        // negated.
        let theta_fd = (price(spot, time - ht, rate, volatility)
            - price(spot, time + ht, rate, volatility))
            / (2.0 * ht);

        let hr = 1e-6;
        let rho_fd = (price(spot, time, rate + hr, volatility)
            - price(spot, time, rate - hr, volatility))
            / (2.0 * hr);

        assert!((g.delta.unwrap() - delta_fd).abs() < 1e-5, "delta");
        assert!((g.gamma.unwrap() - gamma_fd).abs() < 1e-4, "gamma");
        assert!((g.vega.unwrap() - vega_fd).abs() < 1e-4, "vega");
        assert!(
            (g.theta.unwrap() - theta_fd).abs() < 1e-4,
            "theta: analytic = {}, fd = {}",
            g.theta.unwrap(),
            theta_fd
        );
        assert!((g.rho.unwrap() - rho_fd).abs() < 1e-5, "rho");
    }

    #[test]
    fn test_put_call_greek_identities() {
        let spot = 100.0;
        let strike = 105.0;
        let time = 0.75;
        let rate = 0.03;
        let volatility = 0.25;
        let q = 0.02;

        let call = compute_bs_greeks(spot, strike, time, rate, volatility, true, q).unwrap();
        let put = compute_bs_greeks(spot, strike, time, rate, volatility, false, q).unwrap();

        let df_q = (-q * time).exp();
        let df_r = (-rate * time).exp();

        // gamma and vega are identical for calls and puts.
        assert_eq!(call.gamma, put.gamma);
        assert_eq!(call.vega, put.vega);

        // delta_put = delta_call - e^-qT
        assert!(
            (put.delta.unwrap() - (call.delta.unwrap() - df_q)).abs() < 1e-14,
            "delta identity"
        );

        // rho_put = rho_call - T·K·e^-rT
        assert!(
            (put.rho.unwrap() - (call.rho.unwrap() - time * strike * df_r)).abs() < 1e-12,
            "rho identity"
        );

        // theta_call - theta_put = q·S·e^-qT - r·K·e^-rT (derivative of
        // put-call parity with respect to time).
        let theta_parity = q * spot * df_q - rate * strike * df_r;
        assert!(
            (call.theta.unwrap() - put.theta.unwrap() - theta_parity).abs() < 1e-12,
            "theta identity"
        );
    }

    #[test]
    fn test_expiry_all_none() {
        let g = compute_bs_greeks(105.0, 100.0, 0.0, 0.10, 0.30, true, 0.05).unwrap();
        assert_eq!(
            g,
            BsGreeks {
                delta: None,
                gamma: None,
                vega: None,
                theta: None,
                rho: None,
            }
        );
    }

    #[test]
    fn test_zero_volatility_limits() {
        // ITM call: S·e^-qT > K·e^-rT holds (100·e^-0.02 > 90·e^-0.05).
        let call_itm = compute_bs_greeks(100.0, 90.0, 1.0, 0.05, 0.0, true, 0.02).unwrap();
        let df_q = (-0.02_f64).exp();
        let df_r = (-0.05_f64).exp();
        assert_eq!(call_itm.delta, Some(df_q));
        assert_eq!(call_itm.gamma, None);
        assert_eq!(call_itm.vega, None);
        assert_eq!(
            call_itm.theta,
            Some(0.02 * 100.0 * df_q - 0.05 * 90.0 * df_r)
        );
        assert_eq!(call_itm.rho, Some(1.0 * 90.0 * df_r));

        // OTM call: delta/theta/rho are all 0.
        let call_otm = compute_bs_greeks(90.0, 100.0, 1.0, 0.05, 0.0, true, 0.02).unwrap();
        assert_eq!(call_otm.delta, Some(0.0));
        assert_eq!(call_otm.gamma, None);
        assert_eq!(call_otm.vega, None);
        assert_eq!(call_otm.theta, Some(0.0));
        assert_eq!(call_otm.rho, Some(0.0));

        // ITM put mirrors the call with flipped signs on delta and rho, and
        // theta = r·K·e^-rT - q·S·e^-qT.
        let put_itm = compute_bs_greeks(90.0, 100.0, 1.0, 0.05, 0.0, false, 0.02).unwrap();
        assert_eq!(put_itm.delta, Some(-df_q));
        assert_eq!(
            put_itm.theta,
            Some(0.05 * 100.0 * df_r - 0.02 * 90.0 * df_q)
        );
        assert_eq!(put_itm.rho, Some(-100.0 * df_r));
    }

    #[test]
    fn test_hull_greek_values() {
        // Independently derived with an erf-based reference implementation.
        // theta uses the time-decay convention (negative of dPrice/dT).
        let g = compute_bs_greeks(42.0, 40.0, 0.5, 0.10, 0.20, true, 0.0).unwrap();
        assert!((g.delta.unwrap() - 0.779131290943).abs() < 1e-9, "delta");
        assert!((g.gamma.unwrap() - 0.049962670406).abs() < 1e-9, "gamma");
        assert!((g.vega.unwrap() - 8.813415059603).abs() < 1e-8, "vega");
        assert!((g.theta.unwrap() - -4.559092194593).abs() < 1e-8, "theta");
        assert!((g.rho.unwrap() - 13.982045913360).abs() < 1e-9, "rho");

        let p = compute_bs_greeks(42.0, 40.0, 0.5, 0.10, 0.20, false, 0.0).unwrap();
        assert!(
            (p.delta.unwrap() - -0.220868709057).abs() < 1e-9,
            "put delta"
        );
        assert_eq!(p.gamma, g.gamma);
        assert_eq!(p.vega, g.vega);
        assert!(
            (p.theta.unwrap() - -0.754174496590).abs() < 1e-8,
            "put theta"
        );
        assert!((p.rho.unwrap() - -5.042542576654).abs() < 1e-9, "put rho");
    }

    #[test]
    fn test_dividend_greek_values() {
        // S=K=100, T=1, r=0.05, sigma=0.20, q=0.03: d1 = 0.2, d2 = 0.
        // Reference values from the same independent erf implementation.
        let g = compute_bs_greeks(100.0, 100.0, 1.0, 0.05, 0.20, true, 0.03).unwrap();
        assert!((g.delta.unwrap() - 0.562139997790).abs() < 1e-9, "delta");
        assert!((g.gamma.unwrap() - 0.018974281790).abs() < 1e-9, "gamma");
        assert!((g.vega.unwrap() - 37.948563579526).abs() < 1e-8, "vega");
        assert!((g.theta.unwrap() - -4.486509925835).abs() < 1e-8, "theta");
        assert!((g.rho.unwrap() - 47.561471225036).abs() < 1e-9, "rho");

        let p = compute_bs_greeks(100.0, 100.0, 1.0, 0.05, 0.20, false, 0.03).unwrap();
        assert!(
            (p.delta.unwrap() - -0.408305535759).abs() < 1e-9,
            "put delta"
        );
        assert!(
            (p.theta.unwrap() - -2.641699403977).abs() < 1e-8,
            "put theta"
        );
        assert!((p.rho.unwrap() - -47.561471225036).abs() < 1e-9, "put rho");
    }

    #[test]
    fn test_extreme_volatility_sigma_infinity_limits() {
        // sigma -> infinity Greek limits for call and put.
        let call = compute_bs_greeks(100.0, 90.0, 4.0, 0.05, 1e308, true, 0.02).unwrap();
        let df_q = (-0.08_f64).exp();
        assert_eq!(call.delta, Some(df_q));
        assert_eq!(call.gamma, Some(0.0));
        assert_eq!(call.vega, Some(0.0));
        assert_eq!(call.theta, Some(0.02 * 100.0 * df_q));
        assert_eq!(call.rho, Some(0.0));

        let put = compute_bs_greeks(100.0, 90.0, 4.0, 0.05, 1e308, false, 0.02).unwrap();
        let df_r = (-0.20_f64).exp();
        assert_eq!(put.delta, Some(0.0));
        assert_eq!(put.gamma, Some(0.0));
        assert_eq!(put.vega, Some(0.0));
        assert_eq!(put.theta, Some(0.05 * 90.0 * df_r));
        assert_eq!(put.rho, Some(-4.0 * 90.0 * df_r));
    }

    #[test]
    fn test_extreme_rate_overflows_to_error() {
        let err = compute_bs_greeks(100.0, 100.0, 1.0, -1000.0, 0.2, true, 0.0).unwrap_err();
        assert_eq!(err, "Option price overflowed: inputs are too extreme");
    }

    #[test]
    fn test_validation_errors() {
        let err = compute_bs_greeks(0.0, 100.0, 1.0, 0.05, 0.2, true, 0.0).unwrap_err();
        assert_eq!(err, "Spot price must be greater than 0");

        let err = compute_bs_greeks(100.0, 100.0, -1.0, 0.05, 0.2, true, 0.0).unwrap_err();
        assert_eq!(err, "Time to maturity must be greater than or equal to 0");

        let err = compute_bs_greeks(100.0, 100.0, 1.0, 0.05, -0.2, true, 0.0).unwrap_err();
        assert_eq!(err, "Volatility must be greater than or equal to 0");
    }
}

#[cfg(feature = "pg_test")]
#[pg_schema]
mod tests {
    use super::{compute_bs_greeks, pgquant_bs_greeks};
    use pgrx::prelude::*;

    #[pg_test]
    fn test_pgquant_bs_greeks_matches_rust_computation() {
        // SQL wiring: the returned row must equal the pure-Rust computation.
        let expected = compute_bs_greeks(42.0, 40.0, 0.5, 0.10, 0.20, true, 0.03).unwrap();

        let row = Spi::connect(|client| {
            let mut table = client.select(
                "SELECT * FROM pgquant_bs_greeks(42.0, 40.0, 0.5, 0.10, 0.20, 'call', 0.03)",
                None,
                None,
            )?;
            let row = table.next().expect("one row expected");
            let delta: Option<f64> = row.get(1)?;
            let gamma: Option<f64> = row.get(2)?;
            let vega: Option<f64> = row.get(3)?;
            let theta: Option<f64> = row.get(4)?;
            let rho: Option<f64> = row.get(5)?;
            Ok::<_, pgrx::spi::Error>((delta, gamma, vega, theta, rho))
        })
        .expect("greek query failed");

        assert_eq!(row.0, expected.delta);
        assert_eq!(row.1, expected.gamma);
        assert_eq!(row.2, expected.vega);
        assert_eq!(row.3, expected.theta);
        assert_eq!(row.4, expected.rho);
    }

    #[pg_test]
    fn test_pgquant_bs_greeks_expiry_nulls() {
        // At expiry every Greek is NULL.
        let delta: Option<f64> = Spi::get_one::<f64>(
            "SELECT delta FROM pgquant_bs_greeks(105.0, 100.0, 0.0, 0.10, 0.30, 'call')",
        )
        .unwrap();
        assert_eq!(delta, None);

        let vega: Option<f64> = Spi::get_one::<f64>(
            "SELECT vega FROM pgquant_bs_greeks(105.0, 100.0, 0.0, 0.10, 0.30, 'call')",
        )
        .unwrap();
        assert_eq!(vega, None);
    }

    #[pg_test]
    fn test_pgquant_bs_greeks_zero_volatility_nulls() {
        // Zero volatility: gamma and vega are NULL, delta is the discounted
        // step function.
        let gamma: Option<f64> = Spi::get_one::<f64>(
            "SELECT gamma FROM pgquant_bs_greeks(100.0, 90.0, 1.0, 0.05, 0.0, 'call', 0.02)",
        )
        .unwrap();
        assert_eq!(gamma, None);

        let delta: f64 = Spi::get_one::<f64>(
            "SELECT delta FROM pgquant_bs_greeks(100.0, 90.0, 1.0, 0.05, 0.0, 'call', 0.02)",
        )
        .unwrap()
        .unwrap();
        assert!((delta - (-0.02_f64).exp()).abs() < 1e-14);
    }

    #[pg_test]
    fn test_pgquant_bs_greeks_put_call_relations_sql() {
        // Evaluated in SQL: gamma and vega must match for call and put, and
        // delta_put = delta_call - exp(-q*T).
        let diff: f64 = Spi::get_one::<f64>(
            "SELECT abs(
                 (SELECT gamma FROM pgquant_bs_greeks(100.0, 105.0, 0.75, 0.03, 0.25, 'call', 0.02))
               - (SELECT gamma FROM pgquant_bs_greeks(100.0, 105.0, 0.75, 0.03, 0.25, 'put', 0.02)))",
        )
        .unwrap()
        .unwrap();
        assert_eq!(diff, 0.0);

        let delta_identity: f64 = Spi::get_one::<f64>(
            "SELECT (SELECT delta FROM pgquant_bs_greeks(100.0, 105.0, 0.75, 0.03, 0.25, 'put', 0.02))
                  - ((SELECT delta FROM pgquant_bs_greeks(100.0, 105.0, 0.75, 0.03, 0.25, 'call', 0.02)) - exp(-0.02 * 0.75))",
        )
        .unwrap()
        .unwrap();
        assert!(delta_identity.abs() < 1e-12);
    }

    #[pg_test]
    fn test_pgquant_bs_greeks_trims_option_type() {
        let trimmed = Spi::connect(|client| {
            let mut table = client.select(
                "SELECT * FROM pgquant_bs_greeks(42.0, 40.0, 0.5, 0.10, 0.20, ' CALL ')",
                None,
                None,
            )?;
            let row = table.next().expect("one row expected");
            let delta: Option<f64> = row.get(1)?;
            Ok::<_, pgrx::spi::Error>(delta)
        })
        .expect("trimmed option type query failed");
        assert!(trimmed.is_some());
    }

    #[pg_test]
    fn test_pgquant_bs_greeks_strict_null() {
        // Non-optional arguments are STRICT: a NULL input yields no rows
        // from the set-returning function.
        let count: i64 = Spi::get_one::<i64>(
            "SELECT count(*) FROM pgquant_bs_greeks(NULL, 100.0, 1.0, 0.05, 0.20, 'call')",
        )
        .unwrap()
        .unwrap();
        assert_eq!(count, 0);
    }

    #[pg_test(error = "Option type must be 'call' or 'put'")]
    fn test_pgquant_bs_greeks_bad_option_type() {
        pgquant_bs_greeks(100.0, 100.0, 1.0, 0.05, 0.20, "straddle", 0.0);
    }

    #[pg_test(error = "Time to maturity must be greater than or equal to 0")]
    fn test_pgquant_bs_greeks_negative_time() {
        pgquant_bs_greeks(100.0, 100.0, -1.0, 0.05, 0.20, "call", 0.0);
    }

    #[pg_test(error = "Volatility must be greater than or equal to 0")]
    fn test_pgquant_bs_greeks_negative_volatility() {
        pgquant_bs_greeks(100.0, 100.0, 1.0, 0.05, -0.5, "call", 0.0);
    }
}
