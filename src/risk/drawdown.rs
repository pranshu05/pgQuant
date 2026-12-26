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

/// Running state for maximum drawdown, tracked as a log ratio to the running peak.
pub struct DrawdownTracker {
    log_ratio: f64,
    max_dd: f64,
}

impl DrawdownTracker {
    pub fn new() -> Self {
        Self {
            log_ratio: 0.0,
            max_dd: 0.0,
        }
    }

    pub fn update(&mut self, r: f64) {
        self.log_ratio = (self.log_ratio + r.ln_1p()).min(0.0);
        let dd = -self.log_ratio.exp_m1();

        if dd > self.max_dd {
            self.max_dd = dd;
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

/// How far below the running peak the log ratio may end and still count as back at the peak.
///
/// `ln_1p` rounds every return, so a path that regains its peak on paper can end a few
/// ulps below it. It also keeps the first of several equally deep drawdowns as the worst.
/// Used for the positions, durations and underwater time, never for `max_drawdown`.
const RECOVERY_TOLERANCE: f64 = 1e-12;

/// Depth, position and duration of the drawdowns of a return series.
///
/// Indices are 1-based positions in the return series; `0` is the starting wealth `W_0`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DrawdownStats {
    pub max_drawdown: f64,
    pub peak_index: Option<i32>,
    pub trough_index: Option<i32>,
    pub recovery_index: Option<i32>,
    pub max_drawdown_duration: i32,
    pub time_underwater: f64,
}

/// Running state for [`DrawdownStats`], built on [`DrawdownTracker`] so the depth is identical.
#[derive(Default)]
pub struct DrawdownStatsTracker {
    depth: DrawdownTracker,
    /// Number of returns seen, which is also the index of the latest one.
    n: i32,
    /// Latest index at the running peak, and the log ratio there (zero up to rounding).
    peak: i32,
    peak_log_ratio: f64,
    underwater: bool,
    periods_underwater: i32,
    longest: i32,
    /// Log ratio at the worst trough, and its peak, trough and recovery.
    worst_log_ratio: f64,
    worst: Option<(i32, i32, Option<i32>)>,
}

impl DrawdownStatsTracker {
    pub fn update(&mut self, r: f64) {
        self.depth.update(r);
        self.n += 1;
        let log_ratio = self.depth.log_ratio;

        if log_ratio < -RECOVERY_TOLERANCE {
            self.underwater = true;
            self.periods_underwater += 1;
            if log_ratio < self.worst_log_ratio - RECOVERY_TOLERANCE {
                self.worst_log_ratio = log_ratio;
                self.worst = Some((self.peak, self.n, None));
            }
        } else if self.underwater {
            self.underwater = false;
            self.longest = self.longest.max(self.n - self.peak);
            // Only the worst drawdown that is still open started at the current peak.
            if let Some((peak, _, recovery @ None)) = &mut self.worst {
                if *peak == self.peak {
                    *recovery = Some(self.n);
                }
            }
            self.peak = self.n;
            self.peak_log_ratio = log_ratio;
        } else if log_ratio >= self.peak_log_ratio {
            // A new high, or a flat stretch at the peak: a later fall starts from here.
            self.peak = self.n;
            self.peak_log_ratio = log_ratio;
        }
    }

    /// Statistics of the returns seen so far. Expects at least one return.
    pub fn stats(&self) -> DrawdownStats {
        let open = if self.underwater {
            self.n - self.peak
        } else {
            0
        };
        DrawdownStats {
            max_drawdown: self.depth.max_drawdown(),
            peak_index: self.worst.map(|w| w.0),
            trough_index: self.worst.map(|w| w.1),
            recovery_index: self.worst.and_then(|w| w.2),
            max_drawdown_duration: self.longest.max(open),
            time_underwater: f64::from(self.periods_underwater) / f64::from(self.n),
        }
    }
}

/// Pure-Rust core of `pgquant_drawdown_stats`, free of Postgres calls so it can be unit tested.
pub fn compute_drawdown_stats(returns: &[f64]) -> Result<DrawdownStats, &'static str> {
    validate_returns(returns)?;
    let mut tracker = DrawdownStatsTracker::default();
    for &r in returns {
        tracker.update(r);
    }
    Ok(tracker.stats())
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

/// Computes the depth, position and duration of the drawdowns of a simple-return series.
///
/// Uses the wealth index and running peak of [`pgquant_max_drawdown`], and `max_drawdown`
/// is the same value. One row is returned:
/// - `peak_index`, `trough_index`: 1-based positions of the worst drawdown's peak and trough.
///   A peak at the starting wealth `W_0`, before the first return, is `0`.
/// - `recovery_index`: where wealth first regains that peak, NULL if it never does.
/// - `max_drawdown_duration`: longest peak-to-recovery span in periods over every drawdown.
///   One that never recovers runs to the end of the series.
/// - `time_underwater`: fraction of periods below a previous peak.
///
/// Edge cases:
/// - The indices are NULL and the other columns `0` if the path never falls below a peak.
/// - Wealth within a relative `1e-12` of the peak counts as recovered, so rounding cannot
///   decide it. `max_drawdown` stays exact.
/// - The first of several equally deep drawdowns is the worst one.
/// - Raises the same errors as [`pgquant_max_drawdown`].
#[pg_extern]
#[allow(clippy::type_complexity)]
pub fn pgquant_drawdown_stats(
    returns: Vec<f64>,
) -> TableIterator<
    'static,
    (
        name!(max_drawdown, f64),
        name!(peak_index, Option<i32>),
        name!(trough_index, Option<i32>),
        name!(recovery_index, Option<i32>),
        name!(max_drawdown_duration, i32),
        name!(time_underwater, f64),
    ),
> {
    if let Err(e) = validate_returns(&returns) {
        pgrx::error!("{}", e);
    }
    let mut tracker = DrawdownStatsTracker::default();
    for &r in &returns {
        pgrx::check_for_interrupts!();
        tracker.update(r);
    }
    let s = tracker.stats();
    TableIterator::once((
        s.max_drawdown,
        s.peak_index,
        s.trough_index,
        s.recovery_index,
        s.max_drawdown_duration,
        s.time_underwater,
    ))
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
    fn test_max_drawdown_preserves_tiny_drop_after_large_gain() {
        let drawdown = compute_max_drawdown(&[1e200, -1e-15]).unwrap();
        assert!((drawdown - 1e-15).abs() < 1e-20);
    }

    #[test]
    fn test_max_drawdown_validation() {
        assert!(compute_max_drawdown(&[]).is_err());
        assert!(compute_max_drawdown(&[0.01, f64::NAN]).is_err());
        assert!(compute_max_drawdown(&[f64::INFINITY]).is_err());
        assert!(compute_max_drawdown(&[-1.5]).is_err());
    }

    fn indices(s: &DrawdownStats) -> (Option<i32>, Option<i32>, Option<i32>) {
        (s.peak_index, s.trough_index, s.recovery_index)
    }

    #[test]
    fn test_drawdown_stats_hand_computed() {
        // Wealth: 1.1, 0.88, 0.968, 1.21, 1.089, 1.21, 1.331
        let s = compute_drawdown_stats(&[0.10, -0.20, 0.10, 0.25, -0.10, 1.0 / 9.0, 0.10]).unwrap();
        assert!((s.max_drawdown - 0.20).abs() < 1e-12);
        assert_eq!(indices(&s), (Some(1), Some(2), Some(4)));
        assert_eq!(s.max_drawdown_duration, 3);
        assert_eq!(s.time_underwater, 3.0 / 7.0);
    }

    #[test]
    fn test_drawdown_stats_never_recovers() {
        // Wealth: 1.1, 0.88, 0.924, 0.8778
        let s = compute_drawdown_stats(&[0.10, -0.20, 0.05, -0.05]).unwrap();
        assert!((s.max_drawdown - 0.202).abs() < 1e-12);
        assert_eq!(indices(&s), (Some(1), Some(4), None));
        assert_eq!(s.max_drawdown_duration, 3);
        assert_eq!(s.time_underwater, 0.75);
    }

    #[test]
    fn test_drawdown_stats_no_drawdown() {
        let s = compute_drawdown_stats(&[0.01, 0.0, 0.03]).unwrap();
        assert_eq!(s.max_drawdown, 0.0);
        assert_eq!(indices(&s), (None, None, None));
        assert_eq!(s.max_drawdown_duration, 0);
        assert_eq!(s.time_underwater, 0.0);
    }

    #[test]
    fn test_drawdown_stats_peak_at_starting_wealth() {
        let s = compute_drawdown_stats(&[-0.15]).unwrap();
        assert_eq!(indices(&s), (Some(0), Some(1), None));
        assert_eq!(s.max_drawdown_duration, 1);
        assert_eq!(s.time_underwater, 1.0);
    }

    #[test]
    fn test_drawdown_stats_longest_is_not_the_worst() {
        // A shallow four-period drawdown, then a deep one that recovers in two.
        let s = compute_drawdown_stats(&[-0.10, 0.0, 0.0, 0.2, -0.5, 1.0]).unwrap();
        assert_eq!(s.max_drawdown, 0.5);
        assert_eq!(indices(&s), (Some(4), Some(5), Some(6)));
        assert_eq!(s.max_drawdown_duration, 4);
    }

    #[test]
    fn test_drawdown_stats_later_recovery_does_not_move_the_worst() {
        let s = compute_drawdown_stats(&[-0.5, 1.0, -0.1, 0.2]).unwrap();
        assert_eq!(indices(&s), (Some(0), Some(1), Some(2)));
    }

    #[test]
    fn test_drawdown_stats_rounding_does_not_block_recovery() {
        // Each pair is a round trip on paper; some end just below the peak in log space.
        for k in 1..100 {
            let d = f64::from(k) / 100.0;
            let s = compute_drawdown_stats(&[-d, d / (1.0 - d), 0.0]).unwrap();
            assert_eq!(indices(&s), (Some(0), Some(1), Some(2)), "drop of {d}");
            assert_eq!(s.max_drawdown_duration, 2, "drop of {d}");
            assert_eq!(s.time_underwater, 1.0 / 3.0, "drop of {d}");
            // The flat last period is still at the peak, so a new fall starts there.
            let s = compute_drawdown_stats(&[-d, d / (1.0 - d), 0.0, -0.995]).unwrap();
            assert_eq!(indices(&s), (Some(3), Some(4), None), "drop of {d}");
        }
    }

    #[test]
    fn test_drawdown_stats_first_of_equal_drawdowns_is_the_worst() {
        for k in 1..100 {
            let d = f64::from(k) / 100.0;
            let up = d / (1.0 - d);
            let s = compute_drawdown_stats(&[-d, up, 0.07, -d, up]).unwrap();
            assert_eq!(indices(&s), (Some(0), Some(1), Some(2)), "drop of {d}");
        }
    }

    #[test]
    fn test_drawdown_stats_total_loss_and_large_wealth() {
        let s = compute_drawdown_stats(&[0.1, -1.0, 0.5]).unwrap();
        assert_eq!(s.max_drawdown, 1.0);
        assert_eq!(indices(&s), (Some(1), Some(2), None));

        let s = compute_drawdown_stats(&[1e200, 1e200, -0.5, 1.0]).unwrap();
        assert_eq!(indices(&s), (Some(2), Some(3), Some(4)));
    }

    #[test]
    fn test_drawdown_stats_depth_equals_max_drawdown() {
        // Includes drops below the recovery tolerance, which still count for the depth.
        let mut x = 0.5_f64;
        let returns: Vec<f64> = (0..500)
            .map(|_| {
                x = 3.99 * x * (1.0 - x);
                0.1 * (x - 0.5)
            })
            .collect();
        for r in [&returns[..], &[1e200, -1e-15], &[-0.15], &[0.1]] {
            let s = compute_drawdown_stats(r).unwrap();
            assert_eq!(s.max_drawdown, compute_max_drawdown(r).unwrap());
        }
    }

    #[test]
    fn test_drawdown_stats_validation() {
        assert!(compute_drawdown_stats(&[]).is_err());
        assert!(compute_drawdown_stats(&[f64::NAN]).is_err());
        assert!(compute_drawdown_stats(&[-1.5]).is_err());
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

    #[pg_test]
    fn test_pg_drawdown_stats_sql() {
        for f in ["pgquant_drawdown_stats", "pgq_drawdown_stats"] {
            let ok = Spi::get_one::<bool>(&format!(
                "SELECT s.max_drawdown = pgquant_max_drawdown(r)
                    AND (peak_index, trough_index, recovery_index) = (1, 2, 4)
                    AND max_drawdown_duration = 3
                    AND time_underwater = 0.6::float8
                 FROM (VALUES (ARRAY[0.1, -0.2, 0.1, 0.25, -0.1]::float8[])) v(r), {f}(r) s"
            ));
            assert_eq!(ok, Ok(Some(true)));
        }
    }

    #[pg_test]
    fn test_pg_drawdown_stats_nulls() {
        let ok = Spi::get_one::<bool>(
            "SELECT s.peak_index = 0 AND s.trough_index = 1 AND s.recovery_index IS NULL
                AND n.max_drawdown = 0 AND n.peak_index IS NULL AND n.trough_index IS NULL
                AND n.recovery_index IS NULL AND n.max_drawdown_duration = 0
                AND n.time_underwater = 0
             FROM pgquant_drawdown_stats(ARRAY[-0.15]::float8[]) s,
                  pgquant_drawdown_stats(ARRAY[0.01, 0.02]::float8[]) n",
        );
        assert_eq!(ok, Ok(Some(true)));
    }

    #[pg_test(error = "Returns array cannot be empty")]
    fn test_pg_drawdown_stats_empty_errors() {
        let _ = pgquant_drawdown_stats(vec![]);
    }
}
