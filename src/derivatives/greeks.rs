use pgrx::prelude::*;

use super::black_scholes::{
    forward_moneyness, price_cdf, scaled_product_ratio, validate_bs_inputs,
};
use super::norm_pdf;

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

const LOG_SQRT_2PI: f64 = 0.9189385332046727;

fn log_cdf(x: f64, probability: f64) -> f64 {
    if probability.is_normal() {
        return probability.ln();
    }

    // Recover the normal tail with a Mills-ratio continued fraction
    // when the CDF is no longer representable as a normal float.
    let a = -x;
    let mut fraction = 0.0;

    for n in (1..=16).rev() {
        fraction = n as f64 / (a + fraction);
    }

    -0.5 * a * a - LOG_SQRT_2PI - (a + fraction).ln()
}

fn log_weighted_ratio(discount: f64, weight: f64, factors: [f64; 2], denominators: &[f64]) -> f64 {
    if factors.contains(&0.0) {
        return f64::NEG_INFINITY;
    }

    let numerator = factors[0].ln() + factors[1].ln();
    let denominator: f64 = denominators.iter().map(|x| x.ln()).sum();

    discount + weight + numerator - denominator
}

// Each pair contains the ordinary value and its logarithm.
fn weighted_ratio(
    discount: (f64, f64),
    weight: (f64, f64),
    factors: [f64; 2],
    denominators: &[f64],
) -> f64 {
    if discount.0.is_normal() && weight.0.is_normal() {
        return scaled_product_ratio(
            &[factors[0], factors[1], discount.0, weight.0],
            denominators,
        );
    }

    log_weighted_ratio(discount.1, weight.1, factors, denominators).exp()
}

// Sum signed theta terms without materializing overflowing magnitudes.
fn sum_theta(terms: [(f64, f64); 3]) -> f64 {
    if terms.iter().any(|term| term.1.is_nan()) {
        return f64::NAN;
    }

    let scale = terms
        .iter()
        .map(|term| term.1)
        .fold(f64::NEG_INFINITY, f64::max);

    if scale == f64::NEG_INFINITY {
        return 0.0;
    }

    if !scale.is_finite() {
        return f64::NAN;
    }

    let sum: f64 = terms
        .iter()
        .map(|&(sign, magnitude)| sign * (magnitude - scale).exp())
        .sum();

    (scale + sum.abs().ln()).exp().copysign(sum)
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
/// - `theta` overflow is intentionally asymmetric: a negative overflow
///   saturates to `-∞`, while a positive overflow returns an error instead
///   of returning `+∞`.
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

    let v = volatility * sqrt_t;

    if !df_q.is_finite() || !df_r.is_finite() {
        return Err("Option price overflowed: inputs are too extreme");
    }

    let (d1, d2) = if v.is_infinite() {
        (f64::INFINITY, f64::NEG_INFINITY)
    } else {
        let m = forward_moneyness(spot, strike, rate, dividend_yield, time);
        let carry = rate - dividend_yield;

        if m.is_nan() {
            return Err("Option price overflowed: inputs are too extreme");
        }

        let x = if v.is_normal() || m.is_infinite() {
            m / v
        } else if spot == strike && carry.is_finite() {
            scaled_product_ratio(&[carry.abs(), sqrt_t], &[volatility]).copysign(carry)
        } else {
            scaled_product_ratio(&[m.abs()], &[volatility, sqrt_t]).copysign(m)
        };

        (x + 0.5 * v, x - 0.5 * v)
    };

    let sign = if is_call { 1.0 } else { -1.0 };

    let nd1 = price_cdf(sign * d1);
    let nd2 = price_cdf(sign * d2);

    let cdf1 = (nd1, log_cdf(sign * d1, nd1));
    let cdf2 = (nd2, log_cdf(sign * d2, nd2));

    let pdf = (norm_pdf(d1), -0.5 * d1 * d1 - LOG_SQRT_2PI);

    let discount_q = (df_q, -dividend_yield * time);
    let discount_r = (df_r, -rate * time);

    let delta = sign * weighted_ratio(discount_q, cdf1, [1.0, 1.0], &[]);

    let gamma = weighted_ratio(discount_q, pdf, [1.0, 1.0], &[spot, volatility, sqrt_t]);

    let vega = weighted_ratio(discount_q, pdf, [spot, sqrt_t], &[]);

    let decay = weighted_ratio(discount_q, pdf, [spot, volatility], &[2.0, sqrt_t]);

    let interest = weighted_ratio(discount_r, cdf2, [strike, rate.abs()], &[]);

    let dividend = weighted_ratio(discount_q, cdf1, [spot, dividend_yield.abs()], &[]);

    let interest_sign = -sign * rate.signum();
    let dividend_sign = sign * dividend_yield.signum();

    let mut theta = -decay + interest_sign * interest + dividend_sign * dividend;

    if !theta.is_finite() {
        theta = sum_theta([
            (
                -1.0,
                log_weighted_ratio(discount_q.1, pdf.1, [spot, volatility], &[2.0, sqrt_t]),
            ),
            (
                interest_sign,
                log_weighted_ratio(discount_r.1, cdf2.1, [strike, rate.abs()], &[]),
            ),
            (
                dividend_sign,
                log_weighted_ratio(discount_q.1, cdf1.1, [spot, dividend_yield.abs()], &[]),
            ),
        ]);
    }

    let rho = sign * weighted_ratio(discount_r, cdf2, [strike, time], &[]);

    if !delta.is_finite()
        || !gamma.is_finite()
        || !vega.is_finite()
        || theta.is_nan()
        || theta == f64::INFINITY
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
/// daily value. Theta overflow is asymmetric: negative infinity is returned
/// when its magnitude exceeds the double range, while positive infinity
/// raises an overflow error.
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

    // Expected values come from a high-precision evaluation of the formulas.
    fn check_extreme_greeks(inputs: [f64; 6], is_call: bool, expected: [f64; 5]) {
        let [spot, strike, time, rate, volatility, dividend_yield] = inputs;

        let g = compute_bs_greeks(
            spot,
            strike,
            time,
            rate,
            volatility,
            is_call,
            dividend_yield,
        )
        .unwrap();

        for (name, actual, expected) in [
            ("delta", g.delta.unwrap(), expected[0]),
            ("gamma", g.gamma.unwrap(), expected[1]),
            ("vega", g.vega.unwrap(), expected[2]),
            ("theta", g.theta.unwrap(), expected[3]),
            ("rho", g.rho.unwrap(), expected[4]),
        ] {
            if expected == 0.0 {
                assert_eq!(actual, 0.0, "{name}");
            } else {
                assert!(
                    actual.is_finite() && (actual / expected - 1.0).abs() <= 1e-10,
                    "{name}: expected {expected:e}, got {actual:e}"
                );
            }
        }
    }

    #[test]
    fn test_greeks_adversarial_large_discounted_spot() {
        check_extreme_greeks(
            [1e308, 1e308, 1.0, 10.0, 0.2, 10.0],
            true,
            [
                2.450814589621122e-5,
                9.01080888724535e-313,
                1.802161777449577e303,
                3.436145852192626e303,
                2.089178386627364e303,
            ],
        );
    }

    #[test]
    fn test_greeks_adversarial_total_vol_underflow() {
        check_extreme_greeks(
            [1e308, 1e308, 1e-300, 0.0, 1e-200, 0.0],
            true,
            [
                0.5,
                3.989422804014326e41,
                3.989422804014327e157,
                -1.994711402007163e257,
                5e7,
            ],
        );
    }

    #[test]
    fn test_greeks_adversarial_carry_underflow() {
        check_extreme_greeks(
            [1e308, 1e308, 1e-310, 1e-155, 1e-310, 0.0],
            true,
            [
                0.8413447460685434,
                2.419707245191441e156,
                2.419707245191426e152,
                -9.623301083281147e152,
                0.008413447460685407,
            ],
        );
    }

    #[test]
    fn test_greeks_adversarial_scaled_density_tail() {
        check_extreme_greeks(
            [1e308, 3.422394225150394e304, 1.0, 0.0, 0.2, 0.0],
            false,
            [
                0.0,
                0.0,
                1.463270250838285e-40,
                -1.463270250838286e-41,
                -3.674241800104878e-42,
            ],
        );
    }

    #[test]
    fn test_greeks_adversarial_discount_underflow() {
        check_extreme_greeks(
            [1e308, 1e308, 1.0, 750.0, 0.2, 750.0],
            true,
            [
                0.0,
                0.0,
                7.548786907501319e-19,
                1.135_345_110_471_08e-16,
                8.751_024_824_600_48e-19,
            ],
        );
    }

    #[test]
    fn test_greeks_adversarial_opposite_carry() {
        check_extreme_greeks(
            [100.0, 100.0, 1e-308, 1e308, 1e154, -1e308],
            false,
            [
                -0.01687962041586949,
                4.764686071543709e-4,
                4.764686071543708e-154,
                1.763318592716653e308,
                -2.457699586901558e-308,
            ],
        );
    }

    #[test]
    fn test_greeks_extreme_finite_total_volatility() {
        for (is_call, delta, rho) in [
            (true, 0.6914624612740128, 3.083e-321),
            (false, -0.3085375387259872, -6.917e-321),
        ] {
            let g = compute_bs_greeks(1e-10, 1e-10, 1e-310, 0.0, 1e155, is_call, 0.0).unwrap();

            for (actual, expected) in [
                (g.delta.unwrap(), delta),
                (g.gamma.unwrap(), 3.520_653_267_643_001e9),
                (g.vega.unwrap(), 3.520653267642991e-166),
                (g.theta.unwrap(), -1.7603266338215008e299),
            ] {
                assert!((actual / expected - 1.0).abs() < 1e-12);
            }

            assert!((g.rho.unwrap() - rho).abs() <= f64::from_bits(1));
        }
    }

    #[test]
    fn test_greeks_extreme_theta_overflow() {
        let g = compute_bs_greeks(100.0, 100.0, 1e-310, 0.0, 1e155, true, 0.0).unwrap();

        assert!((g.delta.unwrap() - 0.6914624612740128).abs() < 1e-14);
        assert!((g.gamma.unwrap() - 0.0035206532676430015).abs() < 1e-15);
        assert_eq!(g.theta, Some(f64::NEG_INFINITY));
    }

    #[test]
    fn test_greeks_extreme_put_delta_tail() {
        let g = compute_bs_greeks(1000.0, 100.0, 1.0, 0.0, 0.2, false, 0.0).unwrap();

        let expected = -1.77141606889134e-31;
        assert!((g.delta.unwrap() / expected - 1.0).abs() < 1e-10);
    }

    #[test]
    fn test_greeks_deep_tail_does_not_collapse_to_zero() {
        // d1 = -12: the normal CDF is about 1.78e-33, well within the
        // representable range, so the call's deep-tail Greeks must stay nonzero.
        let strike = 100.0 * 2.42_f64.exp();
        let g = compute_bs_greeks(100.0, strike, 1.0, 0.0, 0.2, true, 0.0).unwrap();

        for (name, actual, expected) in [
            ("delta", g.delta.unwrap(), 1.7764821120777016e-33),
            ("gamma", g.gamma.unwrap(), 1.0731918678315303e-33),
            ("vega", g.vega.unwrap(), 2.1463837356630605e-30),
            ("theta", g.theta.unwrap(), -2.1463837356630604e-31),
            ("rho", g.rho.unwrap(), 1.7477412476211904e-31),
        ] {
            assert!(actual != 0.0, "{name} collapsed to zero");
            assert!(
                (actual / expected - 1.0).abs() < 1e-10,
                "{name}: expected {expected:e}, got {actual:e}"
            );
        }
    }

    #[test]
    fn test_greeks_theta_overflow_asymmetry() {
        // Positive theta overflow is rejected while the mirror-image put
        // saturates to negative infinity and returns its other Greeks.
        let err = compute_bs_greeks(100.0, 100.0, 1e-310, 0.0, 1e153, true, 1e308).unwrap_err();
        assert_eq!(err, "Option price overflowed: inputs are too extreme");

        let put = compute_bs_greeks(100.0, 100.0, 1e-310, 0.0, 1e153, false, 1e308).unwrap();
        assert_eq!(put.theta, Some(f64::NEG_INFINITY));
        assert!(put.delta.unwrap().is_finite());
        assert!(put.gamma.unwrap().is_finite());
        assert!(put.vega.unwrap().is_finite());
        assert!(put.rho.unwrap().is_finite());
    }

    #[test]
    fn test_finite_differences_small_volatility_and_deep_tail() {
        for (strike, volatility, h, hv, hr) in [
            (100.0, 1e-8, 1e-8, 1e-10, 1e-10),
            (1000.0, 0.2, 1e-3, 1e-6, 1e-6),
        ] {
            let spot = 100.0;
            let time = 1.0;
            let rate = 0.0;
            let q = 0.0;

            let g = compute_bs_greeks(spot, strike, time, rate, volatility, true, q).unwrap();

            let price = |s, t, r, v| compute_bs_price(s, strike, t, r, v, true, q).unwrap();

            let h = (spot + h) - spot;
            let p = price(spot, time, rate, volatility);
            let up = price(spot + h, time, rate, volatility);
            let down = price(spot - h, time, rate, volatility);

            let delta = (up - down) / (2.0 * h);
            let gamma = (up - 2.0 * p + down) / (h * h);

            let vega = (price(spot, time, rate, volatility + hv)
                - price(spot, time, rate, volatility - hv))
                / (2.0 * hv);

            let ht = 1e-4;
            let theta = (price(spot, time - ht, rate, volatility)
                - price(spot, time + ht, rate, volatility))
                / (2.0 * ht);

            let rho = (price(spot, time, rate + hr, volatility)
                - price(spot, time, rate - hr, volatility))
                / (2.0 * hr);

            for (name, actual, numerical) in [
                ("delta", g.delta.unwrap(), delta),
                ("gamma", g.gamma.unwrap(), gamma),
                ("vega", g.vega.unwrap(), vega),
                ("theta", g.theta.unwrap(), theta),
                ("rho", g.rho.unwrap(), rho),
            ] {
                assert!(
                    (numerical / actual - 1.0).abs() < 1e-4,
                    "{name}: strike={strike}, analytic={actual:e}, numerical={numerical:e}"
                );
            }
        }
    }

    #[test]
    fn test_finite_differences_extreme_volatility() {
        let spot = 100.0;
        let strike = 100.0;
        let time = 1e-310;
        let volatility = 1e155;

        let g = compute_bs_greeks(spot, strike, time, 0.0, volatility, true, 0.0).unwrap();

        let price = |s| compute_bs_price(s, strike, time, 0.0, volatility, true, 0.0).unwrap();

        let h = (spot + 0.01) - spot;
        let p = price(spot);
        let up = price(spot + h);
        let down = price(spot - h);

        let delta = (up - down) / (2.0 * h);
        let gamma = (up - 2.0 * p + down) / (h * h);

        assert!((delta / g.delta.unwrap() - 1.0).abs() < 1e-5);
        assert!((gamma / g.gamma.unwrap() - 1.0).abs() < 1e-5);
    }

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
    fn test_greeks_extreme_total_volatility_sql() {
        let delta = Spi::get_one::<f64>(
            "SELECT delta FROM pgquant_bs_greeks(
                1e-10, 1e-10, 1e-310, 0, 1e155, 'call'
            )",
        )
        .unwrap()
        .unwrap();

        assert!((delta - 0.6914624612740128).abs() < 1e-14);
    }

    #[pg_test]
    fn test_pgquant_bs_greeks_matches_rust_computation() {
        // SQL wiring: the returned row must equal the pure-Rust computation.
        let expected = compute_bs_greeks(42.0, 40.0, 0.5, 0.10, 0.20, true, 0.03).unwrap();

        let row = Spi::connect(|client| {
            let mut table = client.select(
                "SELECT * FROM pgquant_bs_greeks(42.0, 40.0, 0.5, 0.10, 0.20, 'call', 0.03)",
                None,
                &[],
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
                &[],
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
