mod common;
use common::near;
use ql_ad::Dual2;
use ql_rates::{ForwardDynamics as U, TenorCurve};

const T: [f64; 4] = [0.5, 0.25, 0.75, 0.25];
const F: [f64; 4] = [-0.0075, 0.021, 0.039, -0.00225];

fn swaps(f: [f64; 4], span: usize) -> [f64; 4] {
    let mut p = [1.; 5];
    for i in 0..4 {
        p[i + 1] = p[i] / (1. + T[i] * f[i]);
    }
    std::array::from_fn(|i| {
        let end = (i + span).min(4);
        (p[i] - p[end]) / (i..end).map(|k| T[k] * p[k + 1]).sum::<f64>()
    })
}

fn forwards(s: [f64; 4], span: usize) -> [f64; 4] {
    let mut p = [1.; 5];
    for i in (0..4).rev() {
        let end = (i + span).min(4);
        p[i] = p[end] + s[i] * (i..end).map(|k| T[k] * p[k + 1]).sum::<f64>();
    }
    std::array::from_fn(|i| (p[i] / p[i + 1] - 1.) / T[i])
}

fn rotate(x: &[f64]) -> Vec<f64> {
    x.as_chunks::<2>()
        .0
        .iter()
        .flat_map(|r| [0.6 * r[0] + 0.8 * r[1], -0.8 * r[0] + 0.6 * r[1]])
        .collect()
}

#[test]
fn signed_local_strip_maps_and_inverse_match_independent_repricing_and_factor_rotation() {
    let c = TenorCurve::from_forwards(&T, &F).unwrap();
    let roots = [0.13, -0.19, -0.045, 0.21, 0.071, 0.05, 0.13, 0.043];
    let h = 2e-5;
    let d = [0.04, 0.05, 0.06, 0.035];
    let e = [0.09, 0.018, 0.075, 0.06];
    for (fu, su) in [
        (U::DisplacedLognormal(d.to_vec()), U::Normal),
        (U::Normal, U::DisplacedLognormal(e.to_vec())),
        (
            U::DisplacedLognormal(d.to_vec()),
            U::DisplacedLognormal(e.to_vec()),
        ),
    ] {
        for span in [2, 3] {
            let s = swaps(F, span);
            for first in [0, 1] {
                for inverse in [false, true] {
                    let apply = |r: &[f64]| {
                        if inverse {
                            c.constant_maturity_to_forward_factor_root(first, span, 2, r, &su, &fu)
                                .unwrap()
                        } else {
                            c.constant_maturity_factor_root(first, span, 2, r, &fu, &su)
                                .unwrap()
                        }
                    };
                    let values = apply(&roots);
                    let rotated = apply(&rotate(&roots));
                    for (x, y) in rotated.iter().zip(rotate(&values)) {
                        near(*x, y, 1e-14);
                    }
                    assert!(values[..2 * first].iter().all(|&x| x == 0.));
                    let (input, source, target) = if inverse {
                        (s, &su, &fu)
                    } else {
                        (F, &fu, &su)
                    };
                    for j in 0..2 {
                        let price = |b: f64| {
                            let x = std::array::from_fn(|i| {
                                let delta = if i < first { 0. } else { b * roots[2 * i + j] };
                                match source {
                                    U::Normal => input[i] + delta,
                                    U::DisplacedLognormal(d) => {
                                        input[i] + (input[i] + d[i]) * delta.exp_m1()
                                    }
                                }
                            });
                            if inverse {
                                forwards(x, span)
                            } else {
                                swaps(x, span)
                            }
                        };
                        let (up, dn) = (price(h), price(-h));
                        for i in first..4 {
                            let dist = match target {
                                U::Normal => up[i] - dn[i],
                                U::DisplacedLognormal(d) => {
                                    ((up[i] - dn[i]) / (dn[i] + d[i])).ln_1p()
                                }
                            };
                            near(
                                values[2 * i + j],
                                dist / (2. * h),
                                3e-7 * values[2 * i + j].abs() + 2e-9,
                            );
                        }
                    }
                }
            }
        }
    }
}

#[test]
fn local_support_one_period_units_and_small_log_shocks() {
    let c = TenorCurve::from_forwards(&T, &F).unwrap();
    let unit = U::DisplacedLognormal(vec![0.06; 4]);
    let x = [-0.0, 0.3, -1e-110, 1e99];
    let one = c
        .constant_maturity_factor_root(0, 1, 1, &x, &unit, &unit)
        .unwrap();
    assert_eq!(
        one.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
        x.map(f64::to_bits)
    );
    let out = c
        .constant_maturity_factor_root(0, 2, 1, &[0., 0., 0., 1e200], &unit, &unit)
        .unwrap();
    assert_eq!(out[0], 0.);
    assert_eq!(out[1], 0.);
    assert!(
        c.constant_maturity_to_forward_factor_root(0, 0, 1, &x, &unit, &unit)
            .is_err()
    );
    let tiny = TenorCurve::from_forwards(&T, &[1e-290; 4]).unwrap();
    let z = U::DisplacedLognormal(vec![0.; 4]);
    let x = [1e-95; 4];
    for y in [
        tiny.constant_maturity_factor_root(0, 2, 1, &x, &z, &z)
            .unwrap(),
        tiny.constant_maturity_to_forward_factor_root(0, 2, 1, &x, &z, &z)
            .unwrap(),
    ] {
        for v in y {
            near(v / 1e-95, 1., 2e-15);
        }
    }

    // Equal primal shifts need not represent the same risk quote.
    type D = Dual2<1>;
    let c = TenorCurve::from_forwards(&[0.5], &[D::from_value(-0.02)]).unwrap();
    let from = U::DisplacedLognormal(vec![D::variable(0.06, 0)]);
    let to = U::DisplacedLognormal(vec![D::from_value(0.06)]);
    let v = c
        .constant_maturity_factor_root(0, 1, 1, &[D::from_value(0.17)], &from, &to)
        .unwrap();
    near(v[0].d1[0], 0.17 / 0.04, 2e-15);
}

#[test]
fn finite_strip_matches_compiled_cm_swap_zed_matrix() {
    let c = TenorCurve::from_forwards(&T, &F).unwrap();
    let d = U::DisplacedLognormal(vec![0.05; 4]);
    let root: Vec<f64> = (0..4)
        .flat_map(|i| (0..2).map(move |j| (((4 * i + 3 * j) % 11) - 5) as f64 * 0.045))
        .collect();
    near(
        c.constant_maturity_factor_root(0, 2, 2, &root, &d, &d)
            .unwrap()[0],
        -0.1432139340611515,
        3e-15,
    );
    near(
        c.constant_maturity_to_forward_factor_root(0, 2, 2, &root, &d, &d)
            .unwrap()[0],
        0.3382716002089893,
        3e-15,
    );
}
