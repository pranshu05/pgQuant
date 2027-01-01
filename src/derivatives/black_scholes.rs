use pgrx::prelude::*;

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

// A high/low floating-point pair for cancellation-sensitive arithmetic.
#[derive(Clone, Copy)]
struct DoubleDouble(f64, f64);

fn two_sum(a: f64, b: f64) -> DoubleDouble {
    let s = a + b;
    let v = s - a;
    DoubleDouble(s, (a - (s - v)) + (b - v))
}

impl DoubleDouble {
    fn add(self, rhs: Self) -> Self {
        let DoubleDouble(s, e) = two_sum(self.0, rhs.0);
        two_sum(s, e + self.1 + rhs.1)
    }

    fn sub(self, rhs: Self) -> Self {
        self.add(Self(-rhs.0, -rhs.1))
    }

    fn mul(self, rhs: Self) -> Self {
        let p = self.0 * rhs.0;

        let e = self.0.mul_add(rhs.0, -p) + self.0 * rhs.1 + self.1 * rhs.0;

        two_sum(p, e)
    }

    fn div(self, rhs: Self) -> Self {
        let q = self.0 / rhs.0;
        let rem = self.sub(rhs.mul(Self(q, 0.0)));

        two_sum(q, (rem.0 + rem.1) / rhs.0)
    }

    fn value(self) -> f64 {
        self.0 + self.1
    }
}

fn log_ratio(s: f64, k: f64) -> DoubleDouble {
    // The atanh expansion avoids rounding s/k
    // before evaluating its logarithm.
    let z = two_sum(s, -k).div(two_sum(s, k));
    let z2 = z.mul(z);

    debug_assert!(z.value().abs() <= 1.0 / 3.0);

    let mut term = z;
    let mut sum = z;

    for n in 1..48 {
        term = term.mul(z2);
        let next = sum.add(term.div(DoubleDouble((2 * n + 1) as f64, 0.0)));

        if next.0 == sum.0 && next.1 == sum.1 {
            break;
        }

        sum = next;
    }

    sum.mul(DoubleDouble(2.0, 0.0))
}

// Decompose a strictly positive, finite value into a mantissa and exponent.
fn split_positive(x: f64) -> (f64, i32) {
    let bits = x.to_bits();
    let exponent = ((bits >> 52) & 0x7ff) as i32;

    if exponent == 0 {
        let (mantissa, e) = split_positive(x * 18014398509481984.0);
        return (mantissa, e - 54);
    }

    let fraction = bits & ((1_u64 << 52) - 1);
    let mantissa = f64::from_bits(fraction | (1023_u64 << 52));

    (mantissa, exponent - 1023)
}

fn wide_log_ratio(s: f64, k: f64) -> DoubleDouble {
    if s == k {
        return DoubleDouble(0.0, 0.0);
    }

    let (a, ea) = split_positive(s);
    let (b, eb) = split_positive(k);
    let e = ea - eb;

    // Preserve accuracy across adjacent exponent boundaries.
    if e == 1 && a <= b {
        return log_ratio(2.0 * a, b);
    }

    if e == -1 && b <= a {
        return log_ratio(a, 2.0 * b);
    }

    let ln2 = DoubleDouble(std::f64::consts::LN_2, 2.3190468138462996e-17);

    log_ratio(a, b).add(ln2.mul(DoubleDouble(e as f64, 0.0)))
}

fn wide_carry(r: f64, q: f64, t: f64) -> DoubleDouble {
    let time = DoubleDouble(t, 0.0);

    if (r - q).is_finite() {
        two_sum(r, -q).mul(time)
    } else {
        DoubleDouble(r, 0.0)
            .mul(time)
            .sub(DoubleDouble(q, 0.0).mul(time))
    }
}

fn compensated_moneyness(s: f64, k: f64, r: f64, q: f64, t: f64) -> f64 {
    wide_log_ratio(s, k).add(wide_carry(r, q, t)).value()
}

// Pricing requires an accurate CDF because the difference between
// nearby probabilities can amplify approximation error.
pub(super) fn price_cdf(x: f64) -> f64 {
    0.5 * libm::erfc(-x * std::f64::consts::FRAC_1_SQRT_2)
}

const INV_SQRT_2PI: f64 = 0.3989422804014327;

fn pow2(exponent: i32) -> f64 {
    debug_assert!((-1022..=1023).contains(&exponent));
    f64::from_bits(((exponent + 1023) as u64) << 52)
}

// Scale a positive value without prematurely overflowing or
// rounding a power of two to zero in the subnormal range.
fn scale_pow2(x: f64, exponent: i32) -> f64 {
    if x == 0.0 {
        return 0.0;
    }

    let (mantissa, e) = split_positive(x);
    let e = e + exponent;

    if e > 1023 {
        f64::INFINITY
    } else if e < -1075 {
        0.0
    } else if e < -1022 {
        (mantissa * pow2(e + 1022)) * f64::MIN_POSITIVE
    } else {
        mantissa * pow2(e)
    }
}

fn scaled_product(values: &[f64]) -> f64 {
    scaled_product_ratio(values, &[])
}

// Numerators must be finite and nonnegative;
// denominators must be finite and strictly positive.
pub(super) fn scaled_product_ratio(numerators: &[f64], denominators: &[f64]) -> f64 {
    let mut mantissa = 1.0;
    let mut exponent = 0;

    for &value in numerators {
        if value == 0.0 {
            return 0.0;
        }

        let (m, e) = split_positive(value);
        mantissa *= m;
        exponent += e;
    }

    for &value in denominators {
        let (m, e) = split_positive(value);
        mantissa /= m;
        exponent -= e;
    }

    scale_pow2(mantissa, exponent)
}

fn discounted_price(price: f64, rate: f64, time: f64) -> f64 {
    let exponent = -rate * time;
    let factor = exponent.exp();

    if factor.is_normal() {
        return price * factor;
    }

    if exponent > 1500.0 {
        return f64::INFINITY;
    }

    if exponent < -1500.0 {
        return 0.0;
    }

    // Split ln(2) to retain precision during range reduction.
    const LN2_HI: f64 = 0.6931471803691238;
    const LN2_LO: f64 = 1.9082149292705877e-10;

    let n = (exponent / std::f64::consts::LN_2).round() as i32;
    let residual = (exponent - n as f64 * LN2_HI) - n as f64 * LN2_LO;

    let (mantissa, e) = split_positive(price);

    scale_pow2(mantissa * residual.exp(), e + n)
}

pub(super) fn forward_moneyness(
    spot: f64,
    strike: f64,
    rate: f64,
    dividend: f64,
    time: f64,
) -> f64 {
    let ratio = spot / strike;

    let log = if (0.5..=2.0).contains(&ratio) {
        ((spot - strike) / strike).ln_1p()
    } else if ratio.is_normal() {
        ratio.ln()
    } else {
        spot.ln() - strike.ln()
    };

    let diff = rate - dividend;
    let carry = if diff.is_finite() {
        diff * time
    } else {
        rate * time - dividend * time
    };

    let m = log + carry;

    // Recover the residual when log-moneyness and carry cancel.
    if carry.is_finite()
        && log != 0.0
        && carry != 0.0
        && log.is_sign_positive() != carry.is_sign_positive()
        && m.abs() <= 0.125 * (log.abs() + carry.abs())
    {
        compensated_moneyness(spot, strike, rate, dividend, time)
    } else {
        m
    }
}

fn discounted_intrinsic(a: f64, b: f64, m: f64, is_call: bool) -> f64 {
    if (is_call && m > 0.0) || (!is_call && m < 0.0) {
        a.max(b) * (-(-m.abs()).exp_m1())
    } else {
        0.0
    }
}

// When forward moneyness and total volatility are subnormal,
// retain their scale until the final payoff is evaluated.
fn tiny_forward_price(
    a: f64,
    b: f64,
    carry: f64,
    time: f64,
    volatility: f64,
    is_call: bool,
) -> f64 {
    let scale = a.max(b);
    let bound = if is_call { a } else { b };

    // In this regime, expm1(m) and m agree to floating-point
    // precision. Scale the factors before multiplying them.
    let intrinsic = if (carry > 0.0) == is_call {
        scaled_product(&[scale, carry.abs(), time])
    } else {
        0.0
    };

    if volatility == 0.0 {
        return intrinsic.min(bound);
    }

    let root_t = time.sqrt();

    // x = |r - q| sqrt(T) / sigma. Decompose the factors so
    // neither the numerator nor total volatility underflows.
    let (c, ec) = split_positive(carry.abs());
    let (h, eh) = split_positive(root_t);
    let (v, ev) = split_positive(volatility);
    let x = scale_pow2(c * h / v, ec + eh - ev);

    if !x.is_finite() {
        return intrinsic.min(bound);
    }

    let ratio = if x >= 6.99 {
        mills_difference_ratio(x, 0.0)
    } else {
        small_volatility_ratio(x, 0.0)
    };

    let time_value = (scale.ln() + volatility.ln() + root_t.ln() + INV_SQRT_2PI.ln() - 0.5 * x * x
        + ratio.ln())
    .exp();

    (intrinsic + time_value).min(bound)
}

fn mills_difference_ratio(x: f64, v: f64) -> f64 {
    let left = x - 0.5 * v;
    let right = x + 0.5 * v;

    let (mut a, mut b, mut delta) = (0.0, 0.0, 0.0);

    // Evaluate the difference divided by v directly instead of
    // subtracting two nearly equal continued fractions.
    for n in (1..=16).rev() {
        let n = n as f64;

        let next_a = 1.0 / (left + n * a);
        let next_b = 1.0 / (right + n * b);

        delta = next_a * next_b * (1.0 - n * delta);
        a = next_a;
        b = next_b;
    }

    delta
}

fn small_volatility_ratio(x: f64, v: f64) -> f64 {
    let x2 = x * x;
    let mills = price_cdf(-x) * (0.5 * x2).exp() / INV_SQRT_2PI;

    let first = 1.0 - x * mills;

    let third = x2 + 2.0 - x * (x2 + 3.0) * mills;

    let fifth = x2 * (x2 + 9.0) + 8.0 - x * (x2 * (x2 + 10.0) + 15.0) * mills;

    let v2 = v * v;

    first + v2 * third / 24.0 + v2 * v2 * fifth / 1920.0
}

fn analytical_time_value(log_scale: f64, x: f64, v: f64, ratio: f64) -> f64 {
    (log_scale + INV_SQRT_2PI.ln() + v.ln() - 0.5 * x * x - 0.125 * v * v + ratio.ln()).exp()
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
/// ## Numerical behaviour
///
/// Pricing uses total volatility and forward log-moneyness to avoid
/// unnecessary intermediate overflow. In-the-money prices are recovered
/// from the corresponding out-of-the-money time value and discounted
/// intrinsic value.
///
/// The calculation uses compensated arithmetic near forward cancellation,
/// an error-function expression at the money, a small-volatility expansion,
/// and continued fractions for extreme normal tails. Binary scaling
/// preserves very small or very large intermediate factors.
///
/// These regime thresholds are validated numerically rather than providing
/// a guarantee of correctly rounded results for every possible input.
/// For positive volatility, an unrepresentable discounted spot or strike
/// retains the existing overflow error behaviour. Values below the
/// representable floating-point range may round to zero.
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

    if time == 0.0 {
        return Ok(if is_call {
            (spot - strike).max(0.0)
        } else {
            (strike - spot).max(0.0)
        });
    }

    let a = discounted_price(spot, dividend_yield, time);
    let b = discounted_price(strike, rate, time);

    if volatility == 0.0 {
        // Recover the forward residual when discounted prices
        // are close enough for direct subtraction to lose accuracy.
        if a.is_finite() && b.is_finite() && a > 0.0 && b > 0.0 && (a - b).abs() <= a.max(b) / 32.0
        {
            let m = forward_moneyness(spot, strike, rate, dividend_yield, time);

            if spot == strike && m.abs() < f64::MIN_POSITIVE {
                let carry = rate - dividend_yield;

                if carry != 0.0 && carry.is_finite() {
                    return Ok(tiny_forward_price(a, b, carry, time, 0.0, is_call));
                }
            }

            return Ok(discounted_intrinsic(a, b, m, is_call));
        }

        return Ok(if is_call {
            (a - b).max(0.0)
        } else {
            (b - a).max(0.0)
        });
    }

    if !a.is_finite() || !b.is_finite() {
        return Err("Option price overflowed: inputs are too extreme");
    }

    let bound = if is_call { a } else { b };

    let root_t = time.sqrt();
    let v = volatility * root_t;

    if v.is_infinite() {
        return Ok(bound);
    }

    if a == 0.0 || b == 0.0 {
        return Ok(if is_call {
            (a - b).max(0.0)
        } else {
            (b - a).max(0.0)
        });
    }

    let m = forward_moneyness(spot, strike, rate, dividend_yield, time);

    if spot == strike && v < f64::MIN_POSITIVE && m.abs() < f64::MIN_POSITIVE {
        let carry = rate - dividend_yield;

        if carry != 0.0 && carry.is_finite() {
            return Ok(tiny_forward_price(a, b, carry, time, volatility, is_call));
        }
    }

    if m == 0.0 {
        let price = if v < 1e-8 {
            scaled_product(&[a, volatility, root_t, INV_SQRT_2PI])
        } else {
            a * libm::erf(v / (8.0_f64).sqrt())
        };

        return Ok(price.min(bound));
    }

    let intrinsic = discounted_intrinsic(a, b, m, is_call);

    if v == 0.0 {
        return Ok(intrinsic.min(bound));
    }

    let x = m.abs() / v;

    if !x.is_finite() {
        return Ok(intrinsic.min(bound));
    }

    let log_scale =
        || 0.5 * (spot.ln() - dividend_yield * time) + 0.5 * (strike.ln() - rate * time);

    let time_value = if x - 0.5 * v >= 6.99 {
        analytical_time_value(log_scale(), x, v, mills_difference_ratio(x, v))
    } else if v <= 0.01 {
        analytical_time_value(log_scale(), x, v, small_volatility_ratio(x, v))
    } else {
        a.min(b) * price_cdf(0.5 * v - x) - a.max(b) * price_cdf(-0.5 * v - x)
    };

    if !time_value.is_finite() {
        return Err("Option price overflowed: inputs are too extreme");
    }

    Ok((intrinsic + time_value.max(0.0)).min(bound))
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
    fn test_price_invariants_across_regimes() {
        let vols = [0.0, 1e-16, 1e-8, 0.01, 0.2, 1.0, 10.0];

        let le = |a: f64, b: f64| a <= b + 5e-12 * a.abs().max(b.abs()) + 2.0 * f64::from_bits(1);

        for scale in [1e-200, 100.0, 1e200] {
            for t in [1e-12, 0.25, 1.0, 10.0] {
                for r in [-0.1, 0.0, 0.1] {
                    for q in [-0.05, 0.0, 0.05] {
                        for sm in [0.25, 0.75, 1.0, 1.25, 4.0] {
                            for km in [0.5, 1.0, 2.0] {
                                let s = scale * sm;
                                let k = scale * km;

                                let price = |s, k, v, call| {
                                    compute_bs_price(s, k, t, r, v, call, q).unwrap()
                                };

                                let a = s * (-q * t).exp();
                                let b = k * (-r * t).exp();
                                let tol = 5e-12 * a.max(b);

                                for (i, &v) in vols.iter().enumerate() {
                                    let call = price(s, k, v, true);
                                    let put = price(s, k, v, false);

                                    assert!(call.is_finite() && call >= 0.0);
                                    assert!(put.is_finite() && put >= 0.0);

                                    assert!(call <= a + tol);
                                    assert!(put <= b + tol);
                                    assert!(call + tol >= (a - b).max(0.0));
                                    assert!(put + tol >= (b - a).max(0.0));

                                    assert!(((call - put) - (a - b)).abs() <= tol);

                                    assert!(le(call, price(s * 1.01, k, v, true)));
                                    assert!(le(price(s * 1.01, k, v, false), put));
                                    assert!(le(price(s, k * 1.01, v, true), call));
                                    assert!(le(put, price(s, k * 1.01, v, false)));

                                    if i > 0 {
                                        assert!(le(price(s, k, vols[i - 1], true), call));

                                        assert!(le(price(s, k, vols[i - 1], false), put));
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn test_joint_forward_and_volatility_underflow() {
        let u = f64::from_bits(1);

        let cases = [
            (
                1e308,
                0.25,
                u,
                0.0,
                u,
                1.7237865339913737e-16,
                4.886224193882573e-17,
            ),
            (
                1e308,
                0.25,
                -u,
                0.0,
                u,
                4.886224193882573e-17,
                1.7237865339913737e-16,
            ),
            (1e308, 0.25, u, 0.0, 0.0, 1.2351641146031164e-16, 0.0),
            (1e308, 0.25, -u, 0.0, 0.0, 0.0, 1.2351641146031164e-16),
            (
                1e300,
                0.0625,
                3.0 * u,
                u,
                5.0 * u,
                2.7848956955536724e-24,
                2.167313638252114e-24,
            ),
            (
                1e308,
                1.0,
                u,
                0.0,
                3.0 * u,
                8.708936358632664e-16,
                3.768279900220199e-16,
            ),
            (1e308, 0.25, 80.0 * u, 0.0, u, 9.881312916824931e-15, 0.0),
            (
                1e308,
                0.25,
                u,
                u,
                u,
                9.855183770995676e-17,
                9.855183770995676e-17,
            ),
        ];

        for (s, t, r, q, v, call, put) in cases {
            for (is_call, expected) in [(true, call), (false, put)] {
                let actual = compute_bs_price(s, s, t, r, v, is_call, q).unwrap();

                if expected == 0.0 {
                    assert_eq!(actual, 0.0);
                } else {
                    assert!(
                        ((actual - expected) / expected).abs() <= 5e-11,
                        "expected {expected:.17e}, got {actual:.17e}"
                    );
                }
            }
        }
    }

    #[test]
    fn test_zero_volatility_forward_cancellation() {
        let cases = [
            (
                100.0,
                101.0,
                0.009950330853168092,
                true,
                9.167488292077823e-16,
            ),
            (
                50.0,
                100.0,
                std::f64::consts::LN_2,
                false,
                1.1595234069231497e-15,
            ),
        ];

        for (s, k, r, call, expected) in cases {
            let actual = compute_bs_price(s, k, 1.0, r, 0.0, call, 0.0).unwrap();

            assert!(
                ((actual - expected) / expected).abs() <= 5e-11,
                "expected {expected:.17e}, got {actual:.17e}"
            );

            assert_eq!(
                compute_bs_price(s, k, 1.0, r, 0.0, !call, 0.0).unwrap(),
                0.0
            );
        }
    }

    #[test]
    fn test_small_volatility_cdf_precision() {
        let actual = compute_bs_price(100.0, 100.0000000004, 1.0, 0.0, 1e-12, true, 0.0).unwrap();

        let expected = 7.147498662520598e-16;

        assert!(
            ((actual - expected) / expected).abs() <= 5e-11,
            "expected {expected:.17e}, got {actual:.17e}"
        );
    }

    #[test]
    fn test_moderate_volatility_cdf_precision() {
        let actual = compute_bs_price(100.0, 122.14027581601698, 1.0, 0.0, 0.2, true, 0.0).unwrap();

        let expected = 1.8357224318121994;

        assert!(
            ((actual - expected) / expected).abs() <= 5e-11,
            "expected {expected:.17e}, got {actual:.17e}"
        );
    }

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

    fn assert_stable_price(sql: &str, expected: f64) {
        let actual = Spi::get_one::<f64>(sql).unwrap().unwrap();

        assert!(
            actual.is_finite() && actual > 0.0 && ((actual - expected) / expected).abs() <= 5e-11,
            "expected {expected:.17e}, got {actual:.17e}"
        );
    }

    #[pg_test]
    fn test_pgquant_bs_price_stability_small_atm_volatility() {
        assert_stable_price(
            "SELECT pgquant_bs_price(
                100.0, 100.0, 1.0, 0.0, 1e-16, 'call', 0.0
            )",
            3.9894228040143265e-15,
        );

        assert_stable_price(
            "SELECT pgquant_bs_price(
                100.0, 100.0, 1.0, 0.0, 1e-16, 'put', 0.0
            )",
            3.9894228040143265e-15,
        );
    }

    #[pg_test]
    fn test_pgquant_bs_price_stability_volatility_square_overflow() {
        assert_stable_price(
            "SELECT pgquant_bs_price(
                100.0, 100.0, '1e-310'::float8,
                0.0, 1e155, 'call', 0.0
            )",
            38.29249225480257,
        );
    }

    #[pg_test]
    fn test_pgquant_bs_price_stability_forward_cancellation() {
        assert_stable_price(
            "SELECT pgquant_bs_price(
                100.0, 101.0, 1.0,
                0.009950330853168092, 1e-16, 'call', 0.0
            )",
            4.464549609044905e-15,
        );

        assert_stable_price(
            "SELECT pgquant_bs_price(
                100.0, 101.0, 1.0,
                0.009950330853168092, 1e-16, 'put', 0.0
            )",
            3.547800779837123e-15,
        );
    }

    #[pg_test]
    fn test_pgquant_bs_price_stability_extreme_otm_tail() {
        assert_stable_price(
            "SELECT pgquant_bs_price(
                1e200, 2.9809579870417283e203, 1.0,
                0.0, 0.2, 'call', 0.0
            )",
            9.918161730492917e-151,
        );
    }

    #[pg_test]
    fn test_pgquant_bs_price_stability_discount_intermediate_overflow() {
        assert_stable_price(
            "SELECT pgquant_bs_price(
                1e-300, 1e-300, 1.0,
                -750.0, 0.2, 'call', -750.0
            )",
            4.1886892983841415e24,
        );
    }

    #[pg_test]
    fn test_pgquant_bs_price_zero_volatility_forward_cancellation() {
        assert_stable_price(
            "SELECT pgquant_bs_price(
                100.0, 101.0, 1.0,
                0.009950330853168092, 0.0, 'call', 0.0
            )",
            9.167488292077823e-16,
        );
    }
}
