//! Derivatives: European option pricing with the Black-Scholes-Merton model.
//!
//! Roadmap:
//! 1. [`black_scholes::pgquant_bs_price`] — European call/put pricing.
//! 2. [`greeks::pgquant_bs_greeks`] — delta, gamma, vega, theta, rho.
//! 3. `pgquant_implied_volatility` — invert the price for volatility.

pub mod black_scholes;
pub mod greeks;

use statrs::distribution::{Continuous, ContinuousCDF, Normal};

/// Standard normal CDF Φ(x).
pub(crate) fn norm_cdf(x: f64) -> f64 {
    Normal::standard().cdf(x)
}

/// Standard normal PDF φ(x).
pub(crate) fn norm_pdf(x: f64) -> f64 {
    Normal::standard().pdf(x)
}
