use pgrx::prelude::*;

/// Validates a return series for maximum drawdown.
pub fn validate_returns(returns: &[f64]) -> Result<(), &'static str> {
    if returns.is_empty() {
        return Err("Returns array cannot be empty");
    }
    if returns.iter().any(|&r| r.is_nan() || r.is_infinite()) {
        return Err("Returns array cannot contain NaN or infinite values");
    }
    if returns.iter().any(|&r| r < -1.0) {
        return Err("Returns must be >= -1.0 (a loss of more than 100% is not possible)");
    }
    Ok(())
}

/// Tracks log wealth, its running peak, and the worst drawdown.
///
/// Log wealth avoids overflow while compounding returns. `exp_m1` keeps
/// drawdown calculations precise when wealth is close to its peak.
pub struct DrawdownTracker {
    log_wealth: f64,
    log_peak: f64,
    max_dd: f64,
}

impl DrawdownTracker {
    pub fn new() -> Self {
        Self {
            log_wealth: 0.0,
            log_peak: 0.0,
            max_dd: 0.0,
        }
    }

    pub fn update(&mut self, r: f64) {
        self.log_wealth += r.ln_1p();

        if self.log_wealth > self.log_peak {
            self.log_peak = self.log_wealth;
        }

        let drawdown = -(self.log_wealth - self.log_peak).exp_m1();
        if drawdown > self.max_dd {
            self.max_dd = drawdown;
        }
    }

    pub fn max_drawdown(&self) -> f64 {
        self.max_dd
    }
}

impl Default for DrawdownTracker {
    fn default() -> Self {
        Self::new()
    }
}

/// Pure-Rust core of `pgquant_max_drawdown`, free of Postgres calls so it can be unit tested.
pub fn compute_max_drawdown(returns: &[f64]) -> Result<f64, &'static str> {
    validate_returns(returns)?;
    let mut tracker = DrawdownTracker::new();
    for &r in returns {
        tracker.update(r);
    }
    Ok(tracker.max_drawdown())
}

/// Computes the maximum drawdown of a simple-return series.
///
/// Builds a wealth index `W_i = W_{i-1} * (1 + r_i)` with `W_0 = 1`, tracks the
/// running peak `P_i = max(W_0..=W_i)`, and returns `max_i (1 - W_i / P_i)`,
/// a value in `[0, 1]` (0.202 means a 20.2% peak-to-trough loss).
///
/// Edge cases:
/// - Empty array raises an error (consistent with the historical VaR/ES functions).
/// - NaN, infinite, or below `-1.0` returns raise an error.
/// - All gains (no loss from any peak) returns `0.0`.
/// - A single return `r` gives `max(0, -r)`.
#[pg_extern]
pub fn pgquant_max_drawdown(returns: Vec<f64>) -> f64 {
    if let Err(e) = validate_returns(&returns) {
        pgrx::error!("{}", e);
    }
    let mut tracker = DrawdownTracker::new();
    for &r in &returns {
        pgrx::check_for_interrupts!();
        tracker.update(r);
    }
    tracker.max_drawdown()
}

#[cfg(test)]
mod unit_tests {
    use super::*;

    #[test]
    fn test_max_drawdown_worked_example() {
        let dd = compute_max_drawdown(&[0.10, -0.20, 0.05, -0.05]).unwrap();
        assert!((dd - 0.202).abs() < 1e-9);
    }

    #[test]
    fn test_max_drawdown_all_gains() {
        assert_eq!(compute_max_drawdown(&[0.01, 0.02, 0.03]).unwrap(), 0.0);
    }

    #[test]
    fn test_max_drawdown_single_return() {
        assert!((compute_max_drawdown(&[-0.15]).unwrap() - 0.15).abs() < 1e-12);
        assert_eq!(compute_max_drawdown(&[0.10]).unwrap(), 0.0);
    }

    #[test]
    fn test_max_drawdown_total_loss() {
        assert_eq!(compute_max_drawdown(&[-1.0, 0.5]).unwrap(), 1.0);
    }
    #[test]
    fn test_max_drawdown_large_wealth_does_not_overflow() {
    let drawdown = compute_max_drawdown(&[1e200, 1e200, -0.5]).unwrap();
    assert!((drawdown - 0.5).abs() < 1e-12);
    }

    #[test]
    fn test_max_drawdown_validation() {
        assert!(compute_max_drawdown(&[]).is_err());
        assert!(compute_max_drawdown(&[0.01, f64::NAN]).is_err());
        assert!(compute_max_drawdown(&[f64::INFINITY]).is_err());
        assert!(compute_max_drawdown(&[-1.5]).is_err());
    }
}

#[cfg(feature = "pg_test")]
#[pg_schema]
mod tests {
    use super::*;

    #[pg_test]
    fn test_pg_max_drawdown_worked_example() {
        let dd = pgquant_max_drawdown(vec![0.10, -0.20, 0.05, -0.05]);
        assert!((dd - 0.202).abs() < 1e-9);
    }

    #[pg_test]
    fn test_pg_max_drawdown_all_gains() {
        assert_eq!(pgquant_max_drawdown(vec![0.01, 0.02, 0.03]), 0.0);
    }

    #[pg_test]
    fn test_pg_max_drawdown_single_return() {
        assert!((pgquant_max_drawdown(vec![-0.15]) - 0.15).abs() < 1e-12);
    }
    
    #[pg_test]
    fn test_pg_max_drawdown_large_wealth_does_not_overflow() {
    let drawdown = pgquant_max_drawdown(vec![1e200, 1e200, -0.5]);
    assert!((drawdown - 0.5).abs() < 1e-12);
    }

    #[pg_test(error = "Returns array cannot be empty")]
    fn test_pg_max_drawdown_empty_errors() {
        pgquant_max_drawdown(vec![]);
    }
}
