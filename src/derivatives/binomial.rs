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
/// Edge cases match `compute_bs_price`:
/// - `time = 0`: intrinsic value (American equals European at expiry).
/// - `volatility = 0`: deterministic discounted intrinsic value (no
///   uncertainty, hence no early-exercise premium).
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

    // At expiry the option is worth its intrinsic value, and with zero
    // volatility the price is deterministic — in both cases American equals
    // European, so reuse the closed form.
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
        let deterministic = if is_call {
            spot * df_q - strike * df_r
        } else {
            strike * df_r - spot * df_q
        };
        return Ok(deterministic.max(0.0));
    }

    let dt = time / steps as f64;
    let u = (volatility * dt.sqrt()).exp();
    let d = 1.0 / u;
    if !u.is_finite() || !d.is_finite() {
        return Err("Option price overflowed: inputs are too extreme");
    }

    let growth = ((rate - dividend_yield) * dt).exp();
    let p = (growth - d) / (u - d);
    if !(0.0..=1.0).contains(&p) {
        return Err("Risk-neutral probability is outside [0, 1]: inputs are too extreme for the number of steps");
    }

    let discount = (-rate * dt).exp();
    let intrinsic = |price: f64| -> f64 {
        if is_call {
            (price - strike).max(0.0)
        } else {
            (strike - price).max(0.0)
        }
    };

    // Terminal payoffs across the last level of the tree.
    let n = steps as usize;
    let mut values: Vec<f64> = (0..=n)
        .map(|j| {
            let price = spot * u.powi(n as i32 - 2 * j as i32);
            intrinsic(price)
        })
        .collect();

    // Walk backwards with early exercise at every node. Node (level, j) has
    // j down-moves; its children are (level+1, j) on an up-move (index j)
    // and (level+1, j+1) on a down-move (index j+1).
    for level in (0..n).rev() {
        #[cfg(not(test))]
        pgrx::check_for_interrupts!();
        for j in 0..=level {
            let price = spot * u.powi(level as i32 - 2 * j as i32);
            let continuation = discount * (p * values[j] + (1.0 - p) * values[j + 1]);
            values[j] = continuation.max(intrinsic(price));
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
