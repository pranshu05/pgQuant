use nalgebra::DMatrix;
use pgrx::prelude::*;

struct CondensedDistances {
    data: Vec<f64>,
}

impl CondensedDistances {
    // Keep the upstream upper-triangle convention for inputs accepted
    // within the symmetry tolerance. Store one distance per unordered pair.
    fn from_covariance(cov: &DMatrix<f64>) -> Self {
        let n = cov.nrows();
        let stds: Vec<_> = (0..n).map(|i| cov[(i, i)].sqrt()).collect();
        let mut data = Vec::with_capacity(n * (n - 1) / 2);
        for hi in 1..n {
            for lo in 0..hi {
                let rho = (cov[(lo, hi)] / (stds[lo] * stds[hi])).clamp(-1.0, 1.0);
                data.push((0.5 * (1.0 - rho)).max(0.0).sqrt());
            }
        }
        Self { data }
    }

    fn index(a: usize, b: usize) -> usize {
        assert_ne!(a, b);

        let hi = a.max(b);
        let lo = a.min(b);

        hi * (hi - 1) / 2 + lo
    }

    fn get(&self, a: usize, b: usize) -> f64 {
        self.data[Self::index(a, b)]
    }

    fn set(&mut self, a: usize, b: usize, value: f64) {
        let index = Self::index(a, b);

        self.data[index] = value;
    }
}

fn gamma(k: usize) -> f64 {
    let u = f64::EPSILON / 2.0;
    let ku = k as f64 * u;

    if ku >= 1.0 {
        return f64::INFINITY;
    }

    ku / (1.0 - ku)
}

// Estimate absolute error under round-to-nearest with normal intermediates.
// The covariance is supplied. Two roots, a product and a division enter
// normalization, with a spare rounding term for the reciprocal. For valid
// correlations |rho| <= 1, gamma(5) bounds this contribution in absolute units.
// Rationalizing the difference of roots gives |delta rho| / (2 * (d + d')).
// Use the smallest observed distance and cap by sqrt(|delta rho| / 2)
// to cover zero. Budget three operations for the distance transform.
// Each leaf-to-root path has at most n-1 weighted averages, with one
// multiply, add and divide per term. Nonnegative weights sum to one.
fn distance_error_bound(n: usize, distances: &[f64]) -> f64 {
    let min_distance = distances.iter().copied().fold(f64::INFINITY, f64::min);
    let rho_error = gamma(5);

    let distance_error = if min_distance > 0.0 {
        (rho_error / (2.0 * min_distance)).min((rho_error / 2.0).sqrt())
    } else {
        (rho_error / 2.0).sqrt()
    };

    let transform_error = gamma(3);

    let merge_error = gamma(3usize.saturating_mul(n.saturating_sub(1)));

    distance_error + transform_error + merge_error
}

// A reciprocal nearest-neighbor chain finds average-linkage merges in
// O(n²) time. Return None when rounding could affect the selected order.
fn try_chain(n: usize, mut dist: CondensedDistances) -> Option<Vec<usize>> {
    // Both distances in a comparison can carry rounding error.
    let height_base = distance_error_bound(1, &dist.data);
    let error_bound = height_base + gamma(3usize.saturating_mul(n.saturating_sub(1)));
    let guarded_tie = |a: f64, b: f64| -> bool {
        a.is_finite() && b.is_finite() && (a - b).abs() <= 2.0 * error_bound
    };

    let mut active = vec![true; n];
    let mut sizes = vec![1usize; n];
    let mut depths = vec![0usize; n];
    let mut nodes: Vec<usize> = (0..n).collect();

    let mut chain: Vec<usize> = Vec::with_capacity(n);

    let mut merges: Vec<(f64, usize, usize, usize, f64)> = Vec::with_capacity(n - 1);

    while merges.len() < n - 1 {
        if chain.is_empty() {
            chain.push(active.iter().position(|&x| x)?);
        }

        let a = *chain.last()?;

        let mut best = f64::INFINITY;
        let mut nearest = None;
        let mut ambiguous = false;

        for (b, &live) in active.iter().enumerate() {
            if a == b || !live {
                continue;
            }

            let d = dist.get(a, b);

            if !d.is_finite() {
                return None;
            }

            if d < best {
                ambiguous = guarded_tie(d, best);
                best = d;
                nearest = Some(b);
            } else if guarded_tie(d, best) {
                ambiguous = true;
            }
        }

        if ambiguous {
            return None;
        }

        let b = nearest?;

        if chain.len() < 2 || b != chain[chain.len() - 2] {
            if chain.contains(&b) {
                return None;
            }

            chain.push(b);
            continue;
        }

        chain.truncate(chain.len() - 2);

        let new_node = n + merges.len();

        let path = depths[a].saturating_add(depths[b]);
        let height_error = height_base + gamma(3usize.saturating_mul(path));

        merges.push((best, nodes[a], nodes[b], new_node, height_error));

        depths[a] = 1 + depths[a].max(depths[b]);

        let size_a = sizes[a];
        let size_b = sizes[b];
        let new_size = size_a + size_b;

        for (c, &live) in active.iter().enumerate() {
            if !live || c == a || c == b {
                continue;
            }

            let updated =
                (size_a as f64 * dist.get(a, c) + size_b as f64 * dist.get(b, c)) / new_size as f64;

            dist.set(a, c, updated);
        }

        sizes[a] = new_size;
        nodes[a] = new_node;
        active[b] = false;
    }

    // Independent merges may be discovered out of height order. Assign
    // logical IDs by height before choosing left and right children.
    merges.sort_by(|a, b| a.0.total_cmp(&b.0));

    if merges
        .windows(2)
        .any(|w| w[1].0 - w[0].0 <= w[0].4 + w[1].4)
    {
        return None;
    }

    let mut labels = vec![None; 2 * n - 1];

    for (i, label) in labels.iter_mut().take(n).enumerate() {
        *label = Some(i);
    }

    let mut children = vec![None; 2 * n - 1];

    for (step, &(_, x, y, old_node, _)) in merges.iter().enumerate() {
        let left = labels[x]?;

        let right = labels[y]?;

        let node = n + step;

        children[node] = Some((left.min(right), left.max(right)));

        labels[old_node] = Some(node);
    }

    Some(leaf_order(n, &children))
}

fn leaf_order(n: usize, children: &[Option<(usize, usize)>]) -> Vec<usize> {
    let mut order = Vec::with_capacity(n);
    let mut stack = vec![2 * n - 2];

    while let Some(node) = stack.pop() {
        if let Some((left, right)) = children[node] {
            stack.push(right);
            stack.push(left);
        } else {
            order.push(node);
        }
    }

    order
}

// Preserve the original cubic scan on ambiguous inputs. Active clusters
// stay in logical ID order. Packed rows are scanned in storage order,\n// with equal distances resolved by the original logical pair order.
fn condensed_reference_linkage(n: usize, mut dist: CondensedDistances) -> Vec<usize> {
    // Entries are (storage slot, logical cluster ID, cluster size).
    let mut active: Vec<(usize, usize, usize)> = (0..n).map(|i| (i, i, 1)).collect();

    let mut children = vec![None; 2 * n - 1];

    for step in 0..(n - 1) {
        let mut best_a = 0;
        let mut best_b = 1;
        let mut best = f64::INFINITY;

        let mut slots: Vec<(usize, usize)> = active
            .iter()
            .enumerate()
            .map(|(pos, &(slot, _, _))| (slot, pos))
            .collect();
        slots.sort_unstable_by_key(|&(slot, _)| slot);

        for (hi_pos, &(hi, i)) in slots.iter().enumerate().skip(1) {
            let start = hi * (hi - 1) / 2;
            let row = &dist.data[start..start + hi];
            for &(lo, j) in &slots[..hi_pos] {
                let d = row[lo];
                if d <= best {
                    let pair = (i.min(j), i.max(j));
                    if d < best || pair < (best_a, best_b) {
                        best = d;
                        (best_a, best_b) = pair;
                    }
                }
            }
        }

        let (slot_a, id_a, size_a) = active[best_a];
        let (slot_b, id_b, size_b) = active[best_b];

        let new_id = n + step;
        let new_size = size_a + size_b;

        children[new_id] = Some((id_a, id_b));

        for &(slot_c, _, _) in &active {
            if slot_c == slot_a || slot_c == slot_b {
                continue;
            }

            let updated = (size_a as f64 * dist.get(slot_a, slot_c)
                + size_b as f64 * dist.get(slot_b, slot_c))
                / new_size as f64;

            dist.set(slot_a, slot_c, updated);
        }

        active.remove(best_b);
        active.remove(best_a);

        active.push((slot_a, new_id, new_size));
    }

    leaf_order(n, &children)
}

fn quasi_diagonalize_average_linkage(cov: &DMatrix<f64>) -> Vec<usize> {
    let n = cov.nrows();
    // The chain consumes and drops its buffer before a fallback rebuild.
    try_chain(n, CondensedDistances::from_covariance(cov))
        .unwrap_or_else(|| condensed_reference_linkage(n, CondensedDistances::from_covariance(cov)))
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

    let ordered = quasi_diagonalize_average_linkage(&cov);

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
    fn packed_distances_use_upper_triangle() {
        let cov = DMatrix::from_row_slice(
            3,
            3,
            &[1.0, 0.5, 0.0, 0.50000000001, 1.0, -0.5, 0.0, -0.5, 1.0],
        );
        let dist = CondensedDistances::from_covariance(&cov);
        assert_eq!(dist.data.len(), 3);
        assert_eq!(dist.get(1, 0), 0.5);
        assert_eq!(dist.get(0, 2), 0.5_f64.sqrt());
        assert_eq!(dist.get(2, 1), 0.75_f64.sqrt());
    }

    #[test]
    fn chain_relabels_independent_merges_by_height() {
        // The chain starts at 0 and finds (0,1) before the closer (2,3).
        let dist = CondensedDistances {
            data: vec![0.3, 0.7, 0.8, 0.95, 0.6, 0.1],
        };
        assert_eq!(try_chain(4, dist), Some(vec![2, 3, 0, 1]));
    }

    #[test]
    fn intermediate_tie_uses_compatibility_fallback() {
        let distances = vec![0.3, 0.7, 0.8, 0.9, 0.6, 0.1];

        assert!(try_chain(
            4,
            CondensedDistances {
                data: distances.clone(),
            },
        )
        .is_none());

        assert_eq!(
            condensed_reference_linkage(4, CondensedDistances { data: distances },),
            vec![2, 3, 0, 1]
        );
    }

    fn independent_merge_distances(gap: f64) -> CondensedDistances {
        let n = 20;
        let mut state = 42u64;
        let mut data = Vec::new();

        for hi in 1..n {
            for _ in 0..hi {
                state = state.wrapping_mul(6364136223846793005).wrapping_add(1);

                let x = (state >> 11) as f64 / (1u64 << 53) as f64;
                data.push(0.6 + 0.3 * x);
            }
        }

        let mut dist = CondensedDistances { data };
        dist.set(0, 1, 0.3);
        dist.set(2, 3, 0.3 + gap);
        dist
    }

    #[test]
    fn depth_guard_allows_separated_independent_merges() {
        let expected = condensed_reference_linkage(20, independent_merge_distances(8e-15));

        assert_eq!(
            try_chain(20, independent_merge_distances(8e-15)),
            Some(expected)
        );
    }

    #[test]
    fn depth_guard_preserves_equal_height_fallback() {
        assert!(try_chain(20, independent_merge_distances(0.0)).is_none());
    }

    #[test]
    fn equal_distances_preserve_first_minimum() {
        let cov = DMatrix::identity(5, 5);
        assert!(try_chain(5, CondensedDistances::from_covariance(&cov)).is_none());
        assert_eq!(quasi_diagonalize_average_linkage(&cov), [2, 3, 4, 0, 1]);
    }

    #[test]
    fn near_tie_preserves_order_and_weight_bits() {
        let mut cov = DMatrix::identity(5, 5);
        let mut offsets = [75, 53, 29, 6, 9, 87, 107, 122, 21, 48].into_iter();
        for i in 0..5 {
            for j in i + 1..5 {
                let rho = 0.5 + f64::from(offsets.next().unwrap()) * (f64::EPSILON / 2.0);
                cov[(i, j)] = rho;
                cov[(j, i)] = rho;
            }
        }
        let order = [1, 4, 0, 2, 3];
        assert!(try_chain(5, CondensedDistances::from_covariance(&cov)).is_none());
        assert_eq!(quasi_diagonalize_average_linkage(&cov), order);
        let mut expected = [1.0; 5];
        recursive_bisection(&cov, &order, &mut expected).unwrap();
        let actual = compute_hrp(cov.as_slice()).unwrap();
        assert_eq!(actual.len(), expected.len());
        for (a, b) in actual.into_iter().zip(expected) {
            assert_eq!(a.to_bits(), b.to_bits());
        }
    }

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
    fn test_hrp_alias_matches_on_tied_distances() {
        let matched = Spi::get_one::<bool>(
            "SELECT pgquant_hrp_optimize(c) = pgq_hrp_optimize(c)
             FROM (SELECT ARRAY[1,0,0,0,2,0,0,0,3]::float8[] AS c) AS inputs",
        )
        .unwrap();
        assert_eq!(matched, Some(true));
    }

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
