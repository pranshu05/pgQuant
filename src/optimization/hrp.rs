use nalgebra::DMatrix;
use pgrx::prelude::*;

/// Computes the distance matrix `d_ij = sqrt(0.5 * (1 - rho_ij))` from a
/// validated symmetric covariance matrix with strictly positive diagonal.
fn correlation_distance_matrix(cov: &DMatrix<f64>) -> Vec<Vec<f64>> {
    let n = cov.nrows();
    let stds: Vec<f64> = (0..n).map(|i| cov[(i, i)].sqrt()).collect();
    let mut dist = vec![vec![0.0; n]; n];

    for i in 0..n {
        for j in (i + 1)..n {
            let rho = (cov[(i, j)] / (stds[i] * stds[j])).clamp(-1.0, 1.0);
            let d = (0.5 * (1.0 - rho)).max(0.0).sqrt();
            dist[i][j] = d;
            dist[j][i] = d;
        }
    }

    dist
}

/// Runs agglomerative hierarchical clustering with average linkage (UPGMA)
/// and returns the quasi-diagonalized asset ordering (left-to-right dendrogram
/// leaf order).
fn quasi_diagonalize_average_linkage(dist: &[Vec<f64>]) -> Vec<usize> {
    let n = dist.len();
    let total_nodes = 2 * n - 1;
    let mut children: Vec<Option<(usize, usize)>> = vec![None; total_nodes];
    let mut cluster_size = vec![1usize; total_nodes];
    let mut cluster_dist = vec![vec![0.0; total_nodes]; total_nodes];

    for i in 0..n {
        for j in 0..n {
            cluster_dist[i][j] = dist[i][j];
        }
    }

    // Active cluster IDs are kept strictly ascending so tie-breaking and
    // left/right child ordering match standard UPGMA (e.g. scipy linkage).
    let mut active: Vec<usize> = (0..n).collect();

    for step in 0..(n - 1) {
        let mut best_pos_a = 0;
        let mut best_pos_b = 1;
        let mut best_d = f64::INFINITY;

        for (pos_a, &a) in active.iter().enumerate() {
            for (pos_b, &b) in active.iter().enumerate().skip(pos_a + 1) {
                let d = cluster_dist[a][b];
                if d < best_d {
                    best_d = d;
                    best_pos_a = pos_a;
                    best_pos_b = pos_b;
                }
            }
        }

        let left = active[best_pos_a];
        let right = active[best_pos_b];
        let new_id = n + step;
        let size_left = cluster_size[left];
        let size_right = cluster_size[right];
        let new_size = size_left + size_right;

        children[new_id] = Some((left, right));
        cluster_size[new_id] = new_size;

        for &c in &active {
            if c != left && c != right {
                let d = (size_left as f64 * cluster_dist[left][c]
                    + size_right as f64 * cluster_dist[right][c])
                    / (new_size as f64);
                cluster_dist[new_id][c] = d;
                cluster_dist[c][new_id] = d;
            }
        }

        active.remove(best_pos_b);
        active.remove(best_pos_a);
        active.push(new_id);
    }

    // Iterative DFS left-to-right traversal of the dendrogram leaves.
    let mut order = Vec::with_capacity(n);
    let mut stack = vec![total_nodes - 1];
    while let Some(node) = stack.pop() {
        match children[node] {
            Some((left, right)) => {
                stack.push(right);
                stack.push(left);
            }
            None => order.push(node),
        }
    }

    order
}

/// Computes the variance `w^T Sigma_SS w` of the inverse-variance portfolio
/// formed over the asset subset `items`.
fn cluster_ivp_variance(cov: &DMatrix<f64>, items: &[usize]) -> f64 {
    let inv_vars: Vec<f64> = items.iter().map(|&i| 1.0 / cov[(i, i)]).collect();
    let inv_sum: f64 = inv_vars.iter().sum();
    let w: Vec<f64> = inv_vars.iter().map(|&v| v / inv_sum).collect();

    let mut var = 0.0;
    for (a_pos, &a) in items.iter().enumerate() {
        for (b_pos, &b) in items.iter().enumerate() {
            var += w[a_pos] * cov[(a, b)] * w[b_pos];
        }
    }
    var
}

/// Recursively bisects `items` and scales weights by inverse cluster variance.
fn recursive_bisection(
    cov: &DMatrix<f64>,
    items: &[usize],
    weights: &mut [f64],
) -> Result<(), String> {
    if items.len() <= 1 {
        return Ok(());
    }

    let mid = items.len() / 2;
    let (left, right) = items.split_at(mid);
    let var_left = cluster_ivp_variance(cov, left);
    let var_right = cluster_ivp_variance(cov, right);
    let denom = var_left + var_right;

    if !denom.is_finite() || denom <= 0.0 || var_left < 0.0 || var_right < 0.0 {
        return Err("Covariance matrix produced non-positive cluster variance.".to_string());
    }

    let alpha = 1.0 - var_left / denom;
    for &idx in left {
        weights[idx] *= alpha;
    }
    for &idx in right {
        weights[idx] *= 1.0 - alpha;
    }

    recursive_bisection(cov, left, weights)?;
    recursive_bisection(cov, right, weights)
}

/// Standalone mathematical computation for Hierarchical Risk Parity (HRP).
///
/// Implements Lopez de Prado (2016), "Building Diversified Portfolios that
/// Outperform Out of Sample", *Journal of Portfolio Management*:
/// 1. Compute correlation matrix from `cov_matrix`.
/// 2. Compute correlation distance `d_ij = sqrt(0.5 * (1 - rho_ij))`.
/// 3. Cluster assets using agglomerative clustering with average linkage.
/// 4. Quasi-diagonalize the asset ordering from the resulting dendrogram.
/// 5. Recursively bisect the ordered assets using inverse-variance cluster
///    variances (`alpha = 1 - var_left / (var_left + var_right)`).
///
/// Output ordering: `weights[i]` belongs to row and column `i` of the input
/// covariance matrix.
pub fn compute_hrp(cov_matrix: &[f64]) -> Result<Vec<f64>, String> {
    let total = cov_matrix.len();
    let n = (total as f64).sqrt() as usize;

    if total == 0 || n * n != total {
        return Err("Covariance matrix length must be a perfect square (N^2).".to_string());
    }
    if total < 4 {
        return Err("Covariance matrix must have at least 2 assets (length >= 4).".to_string());
    }
    if cov_matrix.iter().any(|c| !c.is_finite()) {
        return Err("Covariance matrix cannot contain NaN or infinite values.".to_string());
    }

    let cov = DMatrix::from_row_slice(n, n, cov_matrix);

    for i in 0..n {
        for j in (i + 1)..n {
            if (cov[(i, j)] - cov[(j, i)]).abs() > 1e-10 {
                return Err("Covariance matrix must be symmetric.".to_string());
            }
        }
    }

    for i in 0..n {
        if cov[(i, i)] <= 0.0 || !cov[(i, i)].is_finite() {
            return Err("Covariance matrix diagonal elements must be positive.".to_string());
        }
    }

    let dist = correlation_distance_matrix(&cov);
    let ordered = quasi_diagonalize_average_linkage(&dist);

    let mut weights = vec![1.0; n];
    recursive_bisection(&cov, &ordered, &mut weights)?;

    Ok(weights)
}

/// Calculates Hierarchical Risk Parity (HRP) portfolio weights from a
/// flattened row-major `N x N` covariance matrix (`N >= 2`).
///
/// Reference: M. Lopez de Prado (2016), "Building Diversified Portfolios that
/// Outperform Out of Sample", *Journal of Portfolio Management*, 42(4), 59–69.
///
/// Output ordering: `weights[i]` corresponds to row and column `i` of the input
/// covariance matrix.
#[pg_extern]
pub fn pgquant_hrp_optimize(cov_matrix: Vec<f64>) -> Result<Vec<f64>, pgrx::spi::Error> {
    let weights = compute_hrp(&cov_matrix).unwrap_or_else(|e| {
        pgrx::error!("{}", e);
    });
    Ok(weights)
}

#[cfg(test)]
mod unit_tests {
    use super::*;

    #[test]
    fn test_hrp_two_asset_closed_form() {
        // Regardless of off-diagonal correlation, 2-asset HRP splits purely
        // by inverse variance: w_0 = sigma_1^2 / (sigma_0^2 + sigma_1^2).
        let cov = vec![0.04, 0.03, 0.03, 0.09];
        let w = compute_hrp(&cov).unwrap();

        assert_eq!(w.len(), 2);
        let sum: f64 = w.iter().sum();
        assert!((sum - 1.0).abs() < 1e-12);
        assert!(w.iter().all(|&wi| wi > 0.0));

        let expected_w0 = 0.09 / (0.04 + 0.09);
        let expected_w1 = 0.04 / (0.04 + 0.09);
        assert!((w[0] - expected_w0).abs() < 1e-12);
        assert!((w[1] - expected_w1).abs() < 1e-12);
    }

    #[test]
    fn test_hrp_block_diagonal_two_blocks() {
        // Two independent 2-asset blocks:
        // Block A (assets 0, 1): var = [0.04, 0.09], corr = 0.5 -> cov_01 = 0.03
        // Block B (assets 2, 3): var = [0.01, 0.04], corr = 0.5 -> cov_23 = 0.01
        // Cross-block covariance = 0.0 -> d_AB = sqrt(0.5) > d_01 = d_23 = 0.5,
        // so clustering merges {0, 1} and {2, 3} before merging the blocks.
        #[rustfmt::skip]
        let cov = vec![
            0.04, 0.03, 0.00, 0.00,
            0.03, 0.09, 0.00, 0.00,
            0.00, 0.00, 0.01, 0.01,
            0.00, 0.00, 0.01, 0.04,
        ];
        let w = compute_hrp(&cov).unwrap();

        assert_eq!(w.len(), 4);
        assert!((w.iter().sum::<f64>() - 1.0).abs() < 1e-12);
        assert!(w.iter().all(|&wi| wi > 0.0));

        // Within each block, weights follow the closed-form inverse-variance ratio:
        assert!((w[0] / w[1] - (0.09 / 0.04)).abs() < 1e-12);
        assert!((w[2] / w[3] - (0.04 / 0.01)).abs() < 1e-12);

        // Between blocks, allocation equals inverse of each block's IVP variance:
        // Block A IVP weights: [9/13, 4/13] -> var_A = (81*0.04 + 72*0.03 + 16*0.09) / 169 = 6.84 / 169
        // Block B IVP weights: [4/5, 1/5]  -> var_B = (16*0.01 + 8*0.01 + 1*0.04) / 25   = 0.28 / 25
        let var_a = (81.0 * 0.04 + 72.0 * 0.03 + 16.0 * 0.09) / 169.0;
        let var_b = (16.0 * 0.01 + 8.0 * 0.01 + 0.04) / 25.0;
        let expected_block_a = var_b / (var_a + var_b);
        let expected_block_b = var_a / (var_a + var_b);

        assert!((w[0] + w[1] - expected_block_a).abs() < 1e-12);
        assert!((w[2] + w[3] - expected_block_b).abs() < 1e-12);
    }

    #[test]
    fn test_hrp_seven_asset_matches_scipy_reference() {
        // 7-asset covariance matrix with 3 interleaved sectors:
        //   0: Tech-A, 1: Bond-A, 2: Tech-B, 3: Staple-A, 4: Bond-B, 5: Tech-C, 6: Staple-B
        // Reference output from Python scipy.cluster.hierarchy.linkage(method="average")
        // + recursive bisection:
        //   Quasi-diag order: [1, 4, 5, 0, 2, 3, 6]
        //   w[0] = 0.0206018847173407
        //   w[1] = 0.4618806761578413
        //   w[2] = 0.0151360785678421
        //   w[3] = 0.0639616982422709
        //   w[4] = 0.3536459845317367
        //   w[5] = 0.0358030025662296
        //   w[6] = 0.0489706752167387
        #[rustfmt::skip]
        let cov = vec![
             0.057600, -0.001440,  0.055104, 0.011760, -0.001344,  0.041184, 0.012288,
            -0.001440,  0.003600, -0.002016, 0.000420,  0.003150, -0.001188, 0.000384,
             0.055104, -0.002016,  0.078400, 0.011760, -0.001960,  0.049280, 0.012544,
             0.011760,  0.000420,  0.011760, 0.019600,  0.000588,  0.010164, 0.016128,
            -0.001344,  0.003150, -0.001960, 0.000588,  0.004900, -0.001078, 0.000560,
             0.041184, -0.001188,  0.049280, 0.010164, -0.001078,  0.048400, 0.010560,
             0.012288,  0.000384,  0.012544, 0.016128,  0.000560,  0.010560, 0.025600,
        ];

        let w = compute_hrp(&cov).unwrap();
        let expected = [
            0.020_601_884_717_340_7,
            0.461_880_676_157_841_3,
            0.015_136_078_567_842_1,
            0.063_961_698_242_270_9,
            0.353_645_984_531_736_7,
            0.035_803_002_566_229_6,
            0.048_970_675_216_738_7,
        ];

        assert_eq!(w.len(), 7);
        assert!((w.iter().sum::<f64>() - 1.0).abs() < 1e-9);
        assert!(w.iter().all(|&wi| wi > 0.0));
        for (i, (&got, &exp)) in w.iter().zip(expected.iter()).enumerate() {
            assert!(
                (got - exp).abs() < 1e-12,
                "weight[{i}] mismatch: got {got}, expected {exp}"
            );
        }
    }

    #[test]
    fn test_hrp_validation() {
        assert_eq!(
            compute_hrp(&[]).unwrap_err(),
            "Covariance matrix length must be a perfect square (N^2)."
        );
        assert_eq!(
            compute_hrp(&[0.04, 0.01]).unwrap_err(),
            "Covariance matrix length must be a perfect square (N^2)."
        );
        assert_eq!(
            compute_hrp(&[0.04]).unwrap_err(),
            "Covariance matrix must have at least 2 assets (length >= 4)."
        );
        assert_eq!(
            compute_hrp(&[0.04, f64::NAN, 0.0, 0.04]).unwrap_err(),
            "Covariance matrix cannot contain NaN or infinite values."
        );
        assert_eq!(
            compute_hrp(&[0.04, 0.02, 0.01, 0.04]).unwrap_err(),
            "Covariance matrix must be symmetric."
        );
        assert_eq!(
            compute_hrp(&[-0.04, 0.0, 0.0, 0.04]).unwrap_err(),
            "Covariance matrix diagonal elements must be positive."
        );
    }
}

#[cfg(feature = "pg_test")]
#[pg_schema]
mod tests {
    use super::*;

    #[pg_test]
    fn test_pg_hrp_optimize_and_shrinkage_pipeline() {
        let weights: Vec<f64> = Spi::get_one::<Vec<f64>>(
            "WITH cov AS (
                 SELECT cov_matrix
                 FROM pgquant_shrinkage_cov_lw_matrix($$
                     SELECT symbol, date, ret
                     FROM (VALUES
                         ('A', DATE '2026-01-01',  0.02::double precision),
                         ('A', DATE '2026-01-02',  0.01),
                         ('A', DATE '2026-01-03', -0.015),
                         ('A', DATE '2026-01-04',  0.012),
                         ('B', DATE '2026-01-01',  0.03),
                         ('B', DATE '2026-01-02',  0.015),
                         ('B', DATE '2026-01-03', -0.02),
                         ('B', DATE '2026-01-04',  0.018),
                         ('C', DATE '2026-01-01', -0.005),
                         ('C', DATE '2026-01-02',  0.004),
                         ('C', DATE '2026-01-03',  0.006),
                         ('C', DATE '2026-01-04', -0.002)
                     ) AS returns(symbol, date, ret)
                 $$)
             )
             SELECT pgquant_hrp_optimize(cov_matrix) FROM cov",
        )
        .unwrap()
        .unwrap();

        assert_eq!(weights.len(), 3);
        assert!((weights.iter().sum::<f64>() - 1.0).abs() < 1e-9);
        assert!(weights.iter().all(|&w| w > 0.0 && w.is_finite()));
        // Asset C has lowest volatility and negative/low correlation with A/B, so highest weight.
        assert!(weights[2] > weights[0] && weights[0] > weights[1]);
    }

    #[pg_test(error = "Covariance matrix must have at least 2 assets (length >= 4).")]
    fn test_pg_hrp_optimize_too_small_errors() {
        let _ = pgquant_hrp_optimize(vec![0.04]);
    }

    #[pg_test(error = "Covariance matrix must be symmetric.")]
    fn test_pg_hrp_optimize_asymmetric_errors() {
        let _ = pgquant_hrp_optimize(vec![0.04, 0.02, 0.0, 0.04]);
    }
}
