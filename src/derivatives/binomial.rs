use pgrx::prelude::*;

use super::black_scholes::validate_bs_inputs;

/// Standalone mathematical computation for the price of an American call or
/// put option with the Cox-Ross-Rubinstein binomial tree.
///
/// - `dt = time / steps`, `u = e^(σ·√dt)`, `d = 1/u`,
///   `p = (e^((r−q)·dt) − d) / (u − d)`
/// - Backward induction with early exercise at every node:
///   `V = max(intrinsic, e^(−r·dt)·(p·V_up + (1−p)·V_down))`
///
/// Edge cases:
/// - `time = 0`: intrinsic value (American equals European at expiry).
/// - `volatility = 0`: the underlying follows the deterministic path
///   `S(t) = spot · e^((rate − dividend_yield)·t)`. Early exercise is still
///   checked along that path, so the price is the maximum discounted intrinsic
///   value over `t ∈ [0, time]` and is never below immediate intrinsic value.
///
/// `steps` must be between 1 and 100000. Inputs that make `u`/`d` non-finite
/// or the risk-neutral probability fall outside `[0, 1]` are rejected.
#[allow(clippy::too_many_arguments)]
pub fn compute_binomial_american(
    spot: f64,
    strike: f64,
    time: f64,
    rate: f64,
    volatility: f64,
    is_call: bool,
    dividend_yield: f64,
    steps: i32,
) -> Result<f64, &'static str> {
    validate_bs_inputs(spot, strike, time, rate, volatility, dividend_yield)?;

    if steps < 1 {
        return Err("Number of steps must be at least 1");
    }
    if steps > 100_000 {
        return Err("Number of steps must be at most 100000");
    }

    // At expiry the option is worth its intrinsic value.
    if time == 0.0 {
        return Ok(if is_call {
            (spot - strike).max(0.0)
        } else {
            (strike - spot).max(0.0)
        });
    }

    let df_q = (-dividend_yield * time).exp();
    let df_r = (-rate * time).exp();

    if volatility == 0.0 {
        let european = if is_call {
            spot * df_q - strike * df_r
        } else {
            strike * df_r - spot * df_q
        };
        let intrinsic = if is_call {
            (spot - strike).max(0.0)
        } else {
            (strike - spot).max(0.0)
        };

        // With zero volatility the path is deterministic, but early exercise
        // can still be optimal. Discounted intrinsic value as a function of
        // exercise time t is maximized at t = 0, t = time, or a stationary
        // point satisfying
        // rate·K·e^(−rate·t) = dividend_yield·S·e^(−dividend_yield·t).
        let mut best = european.max(intrinsic);
        if rate != 0.0 && dividend_yield != 0.0 && rate != dividend_yield {
            let ratio = (rate * strike) / (dividend_yield * spot);
            if ratio > 0.0 {
                let t_star = ratio.ln() / (rate - dividend_yield);
                if t_star > 0.0 && t_star < time {
                    let price_at_t = spot * ((rate - dividend_yield) * t_star).exp();
                    let intrinsic_at_t = if is_call {
                        (price_at_t - strike).max(0.0)
                    } else {
                        (strike - price_at_t).max(0.0)
                    };
                    best = best.max((-rate * t_star).exp() * intrinsic_at_t);
                }
            }
        }
        return Ok(best);
    }

    let dt = time / steps as f64;
    let sqrt_dt = dt.sqrt();
    let log_u = volatility * sqrt_dt;
    let u = log_u.exp();
    let d = 1.0 / u;
    if !log_u.is_finite() || !u.is_finite() || !d.is_finite() {
        return Err("Option price overflowed: inputs are too extreme");
    }

    let log_growth = (rate - dividend_yield) * dt;
    if !(-log_u..=log_u).contains(&log_growth) {
        return Err("Risk-neutral probability is outside [0, 1]: inputs are too extreme for the number of steps");
    }

    // Scale by u and use exp_m1 to avoid cancellation when u and d approach 1.
    let p = (log_growth - log_u).exp() * -(-log_u - log_growth).exp_m1() / -(-2.0 * log_u).exp_m1();
    if !(0.0..=1.0).contains(&p) {
        return Err("Risk-neutral probability is outside [0, 1]: inputs are too extreme for the number of steps");
    }

    let discount = (-rate * dt).exp();
    let log_spot = spot.ln();
    let intrinsic = |log_move: f64| -> Result<f64, &'static str> {
        let payoff = if log_move.abs() <= 0.5 {
            // Preserve small price changes without subtracting rounded node prices.
            let change = log_move.exp_m1();
            if !spot.mul_add(change, spot).is_finite() {
                return Err("Option price overflowed: inputs are too extreme");
            }
            spot.mul_add(change, spot - strike)
        } else {
            let price = (log_spot + log_move).exp();
            if !price.is_finite() {
                return Err("Option price overflowed: inputs are too extreme");
            }
            price - strike
        };

        Ok(if is_call {
            payoff.max(0.0)
        } else {
            (-payoff).max(0.0)
        })
    };

    // Terminal payoffs across the last level of the tree.
    let n = steps as usize;
    let n_f64 = n as f64;
    let mut values: Vec<f64> = Vec::with_capacity(n + 1);
    for j in 0..=n {
        let log_move = (n_f64 - 2.0 * j as f64) * log_u;
        values.push(intrinsic(log_move)?);
    }

    // Walk backwards with early exercise at every node. Node (level, j) has
    // j down-moves; its children are (level+1, j) on an up-move (index j)
    // and (level+1, j+1) on a down-move (index j+1).
    for level in (0..n).rev() {
        #[cfg(not(test))]
        pgrx::check_for_interrupts!();
        let level_f64 = level as f64;
        for j in 0..=level {
            let log_move = (level_f64 - 2.0 * j as f64) * log_u;
            let continuation = discount * (p * values[j] + (1.0 - p) * values[j + 1]);
            values[j] = continuation.max(intrinsic(log_move)?);
        }
    }
    Ok(values[0])
}

/// Prices an American call or put option with the Cox-Ross-Rubinstein
/// binomial tree and early exercise at every node.
///
/// - `spot`: current underlying price (must be > 0)
/// - `strike`: option strike price (must be > 0)
/// - `time`: time to maturity in years (>= 0; `0` prices at expiry)
/// - `rate`: risk-free rate as a decimal (may be negative)
/// - `volatility`: annualized volatility as a decimal (>= 0)
/// - `option_type`: `'call'` or `'put'` (case-insensitive, trimmed)
/// - `dividend_yield`: continuous dividend yield `q` (default 0.0)
/// - `steps`: number of tree steps (default 500; 1..=100000 — more steps
///   means a more accurate but slower price)
///
/// A no-dividend American call never exercises early, so its price
/// converges to `pgquant_bs_price` as `steps` grows; puts and dividend-paying
/// calls can carry an early-exercise premium.
#[allow(clippy::too_many_arguments)]
#[pg_extern]
pub fn pgquant_binomial_american(
    spot: f64,
    strike: f64,
    time: f64,
    rate: f64,
    volatility: f64,
    option_type: &str,
    dividend_yield: default!(f64, 0.0),
    steps: default!(i32, 500),
) -> f64 {
    let is_call = match option_type.trim().to_ascii_lowercase().as_str() {
        "call" => true,
        "put" => false,
        _ => pgrx::error!("Option type must be 'call' or 'put'"),
    };

    compute_binomial_american(
        spot,
        strike,
        time,
        rate,
        volatility,
        is_call,
        dividend_yield,
        steps,
    )
    .unwrap_or_else(|e| pgrx::error!("{}", e))
}

#[cfg(test)]
mod unit_tests {
    use super::*;
    use crate::derivatives::black_scholes::compute_bs_price;

    #[test]
    fn test_no_dividend_call_converges_to_black_scholes() {
        // A no-dividend American call never exercises early, so a fine tree
        // must match the closed-form European price.
        let american =
            compute_binomial_american(100.0, 100.0, 1.0, 0.05, 0.20, true, 0.0, 1000).unwrap();
        let european = compute_bs_price(100.0, 100.0, 1.0, 0.05, 0.20, true, 0.0).unwrap();
        assert!(
            (american - european).abs() < 1e-2,
            "american = {}, european = {}",
            american,
            european
        );
    }

    #[test]
    fn test_put_has_early_exercise_premium() {
        // With positive rates an American put is strictly worth more than
        // the European one.
        let american =
            compute_binomial_american(90.0, 100.0, 1.0, 0.05, 0.20, false, 0.0, 1000).unwrap();
        let european = compute_bs_price(90.0, 100.0, 1.0, 0.05, 0.20, false, 0.0).unwrap();
        assert!(
            american > european,
            "american = {}, european = {}",
            american,
            european
        );
    }

    #[test]
    fn test_dividend_call_has_early_exercise_premium() {
        // A large dividend makes early exercise of the call valuable.
        let american =
            compute_binomial_american(100.0, 100.0, 1.0, 0.05, 0.20, true, 0.10, 1000).unwrap();
        let european = compute_bs_price(100.0, 100.0, 1.0, 0.05, 0.20, true, 0.10).unwrap();
        assert!(
            american > european,
            "american = {}, european = {}",
            american,
            european
        );
    }

    #[test]
    fn test_american_put_never_below_intrinsic() {
        let price =
            compute_binomial_american(80.0, 100.0, 1.0, 0.05, 0.30, false, 0.0, 500).unwrap();
        assert!(price >= 20.0, "price = {}", price);
    }

    #[test]
    fn test_step_count_stability() {
        // CRR converges with an oscillating sawtooth between even/odd step
        // counts, so compare two even counts.
        let coarse =
            compute_binomial_american(100.0, 100.0, 1.0, 0.05, 0.20, true, 0.02, 500).unwrap();
        let fine =
            compute_binomial_american(100.0, 100.0, 1.0, 0.05, 0.20, true, 0.02, 5000).unwrap();
        assert!(
            (coarse - fine).abs() < 1e-2,
            "coarse = {}, fine = {}",
            coarse,
            fine
        );
    }

    #[test]
    fn test_expiry_and_zero_volatility() {
        let at_expiry =
            compute_binomial_american(105.0, 100.0, 0.0, 0.05, 0.20, true, 0.0, 500).unwrap();
        assert_eq!(at_expiry, 5.0);

        let otm_at_expiry =
            compute_binomial_american(95.0, 100.0, 0.0, 0.05, 0.20, false, 0.0, 500).unwrap();
        assert_eq!(otm_at_expiry, 5.0);

        let deterministic =
            compute_binomial_american(100.0, 90.0, 1.0, 0.05, 0.0, true, 0.02, 500).unwrap();
        let expected = 100.0 * (-0.02_f64).exp() - 90.0 * (-0.05_f64).exp();
        assert_eq!(deterministic, expected);
    }

    #[test]
    fn test_zero_volatility_early_exercise_put() {
        // Deep in-the-money put: immediate exercise is worth 50, more than
        // holding to expiry (100·e^-0.05 - 50 = 45.12).
        let price =
            compute_binomial_american(50.0, 100.0, 1.0, 0.05, 0.0, false, 0.0, 1000).unwrap();
        assert_eq!(price, 50.0);
    }

    #[test]
    fn test_zero_volatility_early_exercise_dividend_call() {
        // Deep in-the-money call with a dividend yield: immediate exercise is
        // worth 50, more than the European value 41.47.
        let price =
            compute_binomial_american(100.0, 50.0, 1.0, 0.02, 0.0, true, 0.10, 1000).unwrap();
        assert_eq!(price, 50.0);
    }

    #[test]
    fn test_zero_volatility_otm_matches_european() {
        let call = compute_binomial_american(80.0, 100.0, 1.0, 0.05, 0.0, true, 0.0, 500).unwrap();
        let call_european = compute_bs_price(80.0, 100.0, 1.0, 0.05, 0.0, true, 0.0).unwrap();
        assert_eq!(call, call_european);
        assert_eq!(call, 0.0);

        let put = compute_binomial_american(120.0, 100.0, 1.0, 0.05, 0.0, false, 0.0, 500).unwrap();
        let put_european = compute_bs_price(120.0, 100.0, 1.0, 0.05, 0.0, false, 0.0).unwrap();
        assert_eq!(put, put_european);
        assert_eq!(put, 0.0);

        // In-the-money no-dividend call: waiting beats immediate exercise, so
        // the zero-volatility price matches the European value.
        let itm_call =
            compute_binomial_american(120.0, 100.0, 1.0, 0.05, 0.0, true, 0.0, 500).unwrap();
        let itm_european = compute_bs_price(120.0, 100.0, 1.0, 0.05, 0.0, true, 0.0).unwrap();
        assert_eq!(itm_call, itm_european);
        assert!(itm_call > 20.0);
    }

    #[test]
    fn test_zero_volatility_interior_early_exercise() {
        // With q > r a put can be optimally exercised strictly inside (0, T).
        let price =
            compute_binomial_american(100.0, 150.0, 10.0, 0.05, 0.0, false, 0.20, 500).unwrap();
        let european = compute_bs_price(100.0, 150.0, 10.0, 0.05, 0.0, false, 0.20).unwrap();
        assert!(
            price > european,
            "price = {}, european = {}",
            price,
            european
        );
        assert!((price - 81.1265383298).abs() < 1e-9, "price = {}", price);
    }

    #[test]
    fn test_independent_reference_values() {
        // Reference values from an independent Python CRR implementation
        // (1000 steps): locks the tree against silent drift.
        let call =
            compute_binomial_american(100.0, 100.0, 1.0, 0.05, 0.20, true, 0.0, 1000).unwrap();
        assert!((call - 10.4485841038).abs() < 1e-9, "call = {}", call);

        let put =
            compute_binomial_american(90.0, 100.0, 1.0, 0.05, 0.20, false, 0.0, 1000).unwrap();
        assert!((put - 11.4933510208).abs() < 1e-9, "put = {}", put);

        let div_call =
            compute_binomial_american(100.0, 100.0, 1.0, 0.05, 0.20, true, 0.10, 1000).unwrap();
        assert!(
            (div_call - 5.9275020194).abs() < 1e-9,
            "div_call = {}",
            div_call
        );
    }

    #[test]
    fn test_small_positive_volatility() {
        for (sigma, expected) in [(1e-16, 5e-15), (1e-17, 5e-16)] {
            for is_call in [true, false] {
                let price =
                    compute_binomial_american(100.0, 100.0, 1.0, 0.0, sigma, is_call, 0.0, 1)
                        .unwrap();

                assert!(
                    (price - expected).abs() <= expected * 1e-10,
                    "sigma = {sigma}, is_call = {is_call}, price = {price}, expected = {expected}"
                );
            }
        }
    }

    #[test]
    fn test_small_volatility_payoff_precision() {
        let expected = 5e-11;

        for is_call in [true, false] {
            let price =
                compute_binomial_american(100.0, 100.0, 1.0, 0.0, 1e-12, is_call, 0.0, 1).unwrap();

            assert!(
                (price - expected).abs() <= expected * 1e-10,
                "is_call = {is_call}, price = {price}, expected = {expected}"
            );
        }
    }

    #[test]
    fn test_small_volatility_probability_boundaries() {
        let sigma = 1e-16;

        let call =
            compute_binomial_american(100.0, 100.0, 1.0, sigma, sigma, true, 0.0, 1).unwrap();
        let put =
            compute_binomial_american(100.0, 100.0, 1.0, -sigma, sigma, false, 0.0, 1).unwrap();

        assert!((call - 1e-14).abs() <= 1e-24);
        assert!((put - 1e-14).abs() <= 1e-24);

        for rate in [2.0 * sigma, -2.0 * sigma] {
            assert!(
                compute_binomial_american(100.0, 100.0, 1.0, rate, sigma, true, 0.0, 1).is_err()
            );
        }
    }

    #[test]
    fn test_small_volatility_multiple_steps() {
        let expected = 3.5355339059327375e-15;

        for is_call in [true, false] {
            let price =
                compute_binomial_american(100.0, 100.0, 1.0, 0.0, 1e-16, is_call, 0.0, 2).unwrap();
            assert!((price - expected).abs() <= expected * 1e-10);
        }
    }

    #[test]
    fn test_small_volatility_near_the_money() {
        let strike = 1.0 + f64::EPSILON;

        for (is_call, expected) in [
            (true, 3.8897769753748444e-16),
            (false, 6.110_223_024_625_158e-16),
        ] {
            let price =
                compute_binomial_american(1.0, strike, 1.0, 0.0, 1e-15, is_call, 0.0, 1).unwrap();
            assert!((price - expected).abs() <= expected * 1e-10);
        }
    }

    #[test]
    fn test_validation_errors() {
        let err =
            compute_binomial_american(100.0, 100.0, 1.0, 0.05, 0.20, true, 0.0, 0).unwrap_err();
        assert_eq!(err, "Number of steps must be at least 1");

        let err = compute_binomial_american(100.0, 100.0, 1.0, 0.05, 0.20, true, 0.0, 100_001)
            .unwrap_err();
        assert_eq!(err, "Number of steps must be at most 100000");

        // Extreme volatility makes u overflow.
        let err =
            compute_binomial_american(100.0, 100.0, 1.0, 0.05, 1e308, true, 0.0, 500).unwrap_err();
        assert_eq!(err, "Option price overflowed: inputs are too extreme");
    }

    #[test]
    fn test_terminal_overflow_convergence_threshold() {
        let overflow_6000 =
            compute_binomial_american(100.0, 100.0, 10.0, 0.05, 3.0, true, 0.0, 6000);
        assert!(
            overflow_6000.is_err(),
            "expected overflow error at 6000 steps, got {:?}",
            overflow_6000
        );

        let steps_2000 =
            compute_binomial_american(100.0, 100.0, 10.0, 0.05, 3.0, true, 0.0, 2000).unwrap();
        let steps_5000 =
            compute_binomial_american(100.0, 100.0, 10.0, 0.05, 3.0, true, 0.0, 5000).unwrap();
        assert!(steps_2000.is_finite() && steps_5000.is_finite());
        assert!(
            (steps_5000 - steps_2000).abs() < 1e-1,
            "steps_5000 = {}, steps_2000 = {}",
            steps_5000,
            steps_2000
        );
    }
}

#[cfg(feature = "pg_test")]
#[pg_schema]
mod tests {
    use super::pgquant_binomial_american;
    use pgrx::prelude::*;

    #[pg_test]
    fn test_pgquant_binomial_american_matches_black_scholes_call() {
        // No-dividend call: American == European, tree converges.
        let american: f64 = Spi::get_one::<f64>(
            "SELECT pgquant_binomial_american(100.0, 100.0, 1.0, 0.05, 0.20, 'call', 0.0, 1000)",
        )
        .unwrap()
        .unwrap();
        let european: f64 = Spi::get_one::<f64>(
            "SELECT pgquant_bs_price(100.0, 100.0, 1.0, 0.05, 0.20, 'call', 0.0)",
        )
        .unwrap()
        .unwrap();
        assert!((american - european).abs() < 1e-2);
    }

    #[pg_test]
    fn test_pgquant_binomial_american_put_premium_sql() {
        // American put must be worth at least the European put.
        let american: f64 = Spi::get_one::<f64>(
            "SELECT pgquant_binomial_american(90.0, 100.0, 1.0, 0.05, 0.20, 'put', 0.0, 1000)",
        )
        .unwrap()
        .unwrap();
        let european: f64 = Spi::get_one::<f64>(
            "SELECT pgquant_bs_price(90.0, 100.0, 1.0, 0.05, 0.20, 'put', 0.0)",
        )
        .unwrap()
        .unwrap();
        assert!(american >= european);
    }

    #[pg_test]
    fn test_pgquant_binomial_american_zero_vol_sql() {
        let put: f64 = Spi::get_one::<f64>(
            "SELECT pgquant_binomial_american(50.0, 100.0, 1.0, 0.05, 0.0, 'put', 0.0, 1000)",
        )
        .unwrap()
        .unwrap();
        assert_eq!(put, 50.0);

        let call: f64 = Spi::get_one::<f64>(
            "SELECT pgquant_binomial_american(100.0, 50.0, 1.0, 0.02, 0.0, 'call', 0.10, 1000)",
        )
        .unwrap()
        .unwrap();
        assert_eq!(call, 50.0);

        let otm: f64 = Spi::get_one::<f64>(
            "SELECT pgquant_binomial_american(80.0, 100.0, 1.0, 0.05, 0.0, 'call', 0.0, 1000)",
        )
        .unwrap()
        .unwrap();
        let otm_european: f64 = Spi::get_one::<f64>(
            "SELECT pgquant_bs_price(80.0, 100.0, 1.0, 0.05, 0.0, 'call', 0.0)",
        )
        .unwrap()
        .unwrap();
        assert_eq!(otm, otm_european);
    }

    #[pg_test]
    fn test_pgquant_binomial_american_small_vol_sql() {
        for (sql, expected) in [
            (
                "SELECT pgquant_binomial_american(100, 100, 1, 0, 1e-16, 'call', 0, 1)",
                5e-15,
            ),
            (
                "SELECT pgquant_binomial_american(100, 100, 1, 0, 1e-17, 'put', 0, 1)",
                5e-16,
            ),
        ] {
            let price = Spi::get_one::<f64>(sql).unwrap().unwrap();
            assert!((price - expected).abs() <= expected * 1e-10);
        }
    }

    #[pg_test]
    fn test_pgquant_binomial_american_defaults_and_trim() {
        // Default steps and trimmed ' PUT ' must work.
        let defaulted: f64 = Spi::get_one::<f64>(
            "SELECT pgquant_binomial_american(90.0, 100.0, 1.0, 0.05, 0.20, ' PUT ')",
        )
        .unwrap()
        .unwrap();
        let explicit: f64 = Spi::get_one::<f64>(
            "SELECT pgquant_binomial_american(90.0, 100.0, 1.0, 0.05, 0.20, 'put', 0.0, 500)",
        )
        .unwrap()
        .unwrap();
        assert_eq!(defaulted, explicit);
    }

    #[pg_test]
    fn test_pgquant_binomial_american_strict_null() {
        let n: Option<f64> = Spi::get_one::<f64>(
            "SELECT pgquant_binomial_american(NULL, 100.0, 1.0, 0.05, 0.20, 'call')",
        )
        .unwrap();
        assert_eq!(n, None);
    }

    #[pg_test(error = "Number of steps must be at least 1")]
    fn test_pgquant_binomial_american_zero_steps() {
        pgquant_binomial_american(100.0, 100.0, 1.0, 0.05, 0.20, "call", 0.0, 0);
    }

    #[pg_test(error = "Number of steps must be at most 100000")]
    fn test_pgquant_binomial_american_too_many_steps() {
        pgquant_binomial_american(100.0, 100.0, 1.0, 0.05, 0.20, "call", 0.0, 100_001);
    }

    #[pg_test(error = "Option price overflowed: inputs are too extreme")]
    fn test_pgquant_binomial_american_overflow() {
        pgquant_binomial_american(100.0, 100.0, 1.0, 0.05, 1e308, "call", 0.0, 500);
    }

    #[pg_test(error = "Option type must be 'call' or 'put'")]
    fn test_pgquant_binomial_american_bad_option_type() {
        pgquant_binomial_american(100.0, 100.0, 1.0, 0.05, 0.20, "straddle", 0.0, 500);
    }
}
