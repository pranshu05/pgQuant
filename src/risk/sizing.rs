use pgrx::prelude::*;

pub fn compute_kelly_fraction(returns: &[f64], cap: f64, floor: f64) -> Result<f64, &'static str> {
    if cap < floor { return Err("cap must be greater than or equal to floor"); }
    if returns.is_empty() { return Ok(0.0_f64.clamp(floor, cap)); }
    if returns.iter().any(|r| !r.is_finite()) { return Err("Returns array cannot contain NaN or infinite values"); }
    let mean = returns.iter().sum::<f64>() / returns.len() as f64;
    let variance = returns.iter().map(|r| (r - mean).powi(2)).sum::<f64>() / returns.len() as f64;
    if variance == 0.0 { return Ok(0.0_f64.clamp(floor, cap)); }
    Ok((mean / variance).clamp(floor, cap))
}

#[pg_extern]
pub fn pgquant_kelly_fraction(returns: Vec<f64>, cap: default!(f64, 1.0), floor: default!(f64, 0.0)) -> f64 {
    compute_kelly_fraction(&returns, cap, floor).unwrap_or_else(|e| pgrx::error!("{}", e))
}

#[pg_extern]
pub fn pgquant_half_kelly(returns: Vec<f64>, cap: default!(f64, 1.0), floor: default!(f64, 0.0)) -> f64 {
    compute_kelly_fraction(&returns, cap, floor).unwrap_or_else(|e| pgrx::error!("{}", e)) / 2.0
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test] fn kelly_cases() {
        assert_eq!(compute_kelly_fraction(&[], 1.0, 0.0).unwrap(), 0.0);
        assert_eq!(compute_kelly_fraction(&[0.01, 0.01], 1.0, 0.0).unwrap(), 0.0);
        assert!(compute_kelly_fraction(&[0.01], 0.0, 1.0).is_err());
    }
}
