mod common;
use common::near;
use ql_rates::{
    MarketModelError::{Domain, Numerical, Shape},
    factor_reduced_root,
};

fn corr(root: &[f64], k: usize, i: usize, j: usize, sd: &[f64]) -> f64 {
    (0..k)
        .map(|p| root[i * k + p] / sd[i] * (root[j * k + p] / sd[j]))
        .sum()
}

#[test]
fn principal_components_of_covariance_preserve_quote_variances_after_truncation() {
    // Orthogonal covariance directions (1,-1,1), (1,1,0), (1,-1,-2)
    // have eigenvalues 9,4,1. Standardizing before choosing the principal
    // directions here would give a different rank-two correlation.
    let data: [f64; 9] = [
        31.0 / 6.0,
        -7.0 / 6.0,
        8.0 / 3.0,
        -7.0 / 6.0,
        31.0 / 6.0,
        -8.0 / 3.0,
        8.0 / 3.0,
        -8.0 / 3.0,
        11.0 / 3.0,
    ];
    for scale in [1e-300, 1.0, 1e280] {
        let c = data.map(|x| x * scale);
        let sd = [c[0].sqrt(), c[4].sqrt(), c[8].sqrt()];
        for k in [1, 2, 3] {
            let r = factor_reduced_root(3, k, &c).unwrap();
            assert_eq!(r.len(), 3 * k);
            assert_eq!(factor_reduced_root(3, k, &c).unwrap(), r);
            for j in 0..k {
                let pivot = (0..3)
                    .map(|i| r[i * k + j])
                    .reduce(|a, b| if b.abs() > a.abs() { b } else { a })
                    .unwrap();
                assert!(pivot >= 0.0);
            }
            for i in 0..3 {
                near(corr(&r, k, i, i, &sd), 1.0, 3e-15);
                for j in 0..i {
                    let sign = if i == 1 || j == 1 { -1.0 } else { 1.0 };
                    let expected = match k {
                        1 => sign,
                        2 if i == 1 => -0.2,
                        2 => sign * (3.0_f64 / 5.0).sqrt(),
                        _ => (c[i * 3 + j] / sd[i]) / sd[j],
                    };
                    near(corr(&r, k, i, j, &sd), expected, 3e-14);
                }
            }
        }
    }
}

#[test]
fn full_root_recovers_small_correlations_across_heterogeneous_marginals() {
    let sd = [1e150, 1e-150, 1e-120];
    let expected = [1.0, 0.25, -0.2, 0.25, 1.0, 0.3, -0.2, 0.3, 1.0];
    let c = std::array::from_fn::<_, 9, _>(|ij| sd[ij / 3] * sd[ij % 3] * expected[ij]);
    let root = factor_reduced_root(3, 3, &c).unwrap();
    for i in 0..3 {
        for j in 0..3 {
            near(corr(&root, 3, i, j, &sd), expected[i * 3 + j], 4e-15);
        }
    }
}

#[test]
fn rank_deficient_covariances_pad_with_zero_loadings_but_not_invented_directions() {
    let sd = [0.0, 2.0, 0.5];
    let c = [0.0, 0.0, 0.0, 0.0, 4.0, -1.0, 0.0, -1.0, 0.25];
    for k in [1, 2, 3] {
        let r = factor_reduced_root(3, k, &c).unwrap();
        assert!(r[..k].iter().all(|&x| x == 0.0));
        near(corr(&r, k, 1, 2, &sd), -1.0, 2e-15);
        assert!(
            r.chunks_exact(k)
                .all(|row| row[1..].iter().all(|&x| x == 0.0))
        );
    }
    assert_eq!(factor_reduced_root(2, 1, &[0.0; 4]).unwrap(), vec![0.0; 2]);
    assert_eq!(
        factor_reduced_root(2, 1, &[4.0, 0.0, 0.0, 1.0]),
        Err(Numerical)
    );
    // A small correlation mode between two large assets still has more
    // covariance variance than a tiny independent asset. It cannot be
    // discarded before the covariance PCA merely because it looks small.
    let hi = 1e100;
    let off = (1.0 - 2.0_f64.powi(-48)) * hi;
    assert_eq!(
        factor_reduced_root(3, 2, &[hi, off, 0.0, off, hi, 0.0, 0.0, 0.0, 1e-100]),
        Err(Numerical)
    );
    let v = [-1.0, 1.75, 2.5, -1.5, 2.25, 1.25];
    let exact_rank_one = std::array::from_fn::<_, 36, _>(|ij| v[ij / 6] * v[ij % 6]);
    for k in 1..=6 {
        let r = factor_reduced_root(6, k, &exact_rank_one).unwrap();
        let std = v.map(f64::abs);
        for i in 0..6 {
            for j in 0..i {
                near(corr(&r, k, i, j, &std), (v[i] * v[j]).signum(), 2e-14);
            }
        }
    }
    let tie = [2.0, 1.0, 1.0, 1.0, 2.0, 1.0, 1.0, 1.0, 2.0];
    assert!(factor_reduced_root(3, 1, &tie).is_ok());
    assert_eq!(factor_reduced_root(3, 2, &tie), Err(Numerical));
}

#[test]
fn invalid_local_covariance_cannot_hide_behind_an_unrelated_large_asset() {
    let c = [
        1e180, 0., 0., 0., 0., 1e-150, 0.9e-150, 0.9e-150, 0., 0.9e-150, 1e-150, -0.9e-150, 0.,
        0.9e-150, -0.9e-150, 1e-150,
    ];
    assert_eq!(factor_reduced_root(4, 4, &c), Err(Domain));
    assert_eq!(
        factor_reduced_root(2, 2, &[1., 1e-300, 1e-300, 0.]),
        Err(Domain)
    );
    assert_eq!(
        factor_reduced_root(2, 2, &[1e200, 0.4, 0.5, 1e-200]),
        Err(Domain)
    );
    assert_eq!(factor_reduced_root(1, 1, &[f64::NAN]), Err(Domain));
    assert_eq!(factor_reduced_root(1, 1, &[-1e-315]), Err(Domain));
    assert_eq!(factor_reduced_root(usize::MAX, 1, &[]), Err(Shape));
    assert_eq!(factor_reduced_root(1, 0, &[1.]), Err(Shape));
}
