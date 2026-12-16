//! Derivatives: European option pricing with the Black-Scholes-Merton model.
//!
//! Roadmap:
//! 1. [`black_scholes::pgquant_bs_price`] — European call/put pricing.
//! 2. `pgquant_bs_greeks` — delta, gamma, vega, theta, rho.
//! 3. `pgquant_implied_volatility` — invert the price for volatility.

pub mod black_scholes;

use statrs::distribution::{ContinuousCDF, Normal};

/// Standard normal CDF Φ(x).
pub(crate) fn norm_cdf(x: f64) -> f64 {
    Normal::standard().cdf(x)
}
