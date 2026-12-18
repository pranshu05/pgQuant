//! Derivatives: European option pricing with the Black-Scholes-Merton model.
//!
//! Roadmap:
//! 1. [`black_scholes::pgquant_bs_price`] — European call/put pricing.
//! 2. [`greeks::pgquant_bs_greeks`] — delta, gamma, vega, theta, rho.
//! 3. [`implied_volatility::pgquant_implied_volatility`] — invert the price
//!    for volatility.
//! 4. [`binomial::pgquant_binomial_american`] — American call/put pricing
//!    (CRR binomial tree).
//!
//! Backlog: Black-76 futures options, intrinsic-value/payoff helpers,
//! second-order Greeks.

pub mod binomial;
pub mod black_scholes;
pub mod greeks;
pub mod implied_volatility;

use statrs::distribution::{Continuous, ContinuousCDF, Normal};

/// Standard normal CDF Φ(x).
pub(crate) fn norm_cdf(x: f64) -> f64 {
    Normal::standard().cdf(x)
}

/// Standard normal PDF φ(x).
pub(crate) fn norm_pdf(x: f64) -> f64 {
    Normal::standard().pdf(x)
}
