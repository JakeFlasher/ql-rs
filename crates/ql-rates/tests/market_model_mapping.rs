mod common;
use common::near;
use ql_ad::Dual2;
use ql_rates::{ForwardDynamics as Units, MarketModelError as E, TenorCurve};

const T: [f64; 4] = [0.5, 0.25, 0.75, 0.25];
const F: [f64; 4] = [-0.0075, 0.021, 0.039, -0.00225];

fn bump(x: f64, units: &Units<f64>, i: usize, delta: f64) -> f64 {
    match units {
        Units::Normal => x + delta,
        Units::DisplacedLognormal(d) => x + (x + d[i]) * delta.exp_m1(),
    }
}

fn move_units(up: f64, down: f64, units: &Units<f64>, i: usize, h: f64) -> f64 {
    let v = match units {
        Units::Normal => up - down,
        Units::DisplacedLognormal(d) => ((up - down) / (down + d[i])).ln_1p(),
    };
    v / (2.0 * h)
}

// Independent inversion for ordinary-size bump tests using only the two par
// leg cash values, not the library's rate-direction recursion.
fn forwards_at(swaps: [f64; 4]) -> [f64; 4] {
    let (mut p, mut a) = (1.0, 0.0);
    let mut f = [0.0; 4];
    for i in (0..4).rev() {
        a += T[i] * p;
        let next = 1.0 + swaps[i] * a;
        f[i] = (next / p - 1.0) / T[i];
        p = next;
    }
    f
}

#[test]
fn signed_factor_directions_reprice_both_coordinate_systems() {
    let c = TenorCurve::from_forwards(&T, &F).unwrap();
    let swaps = c.coterminal_swap_rates(0).unwrap();
    let roots = [-0.13, 0.22, 0.07, -0.02, 0.21, 0.13, -0.19, 0.08];
    let h = 2e-6;
    for fu in [
        Units::Normal,
        Units::DisplacedLognormal(vec![0.025, 0.013, 0.05, 0.016]),
    ] {
        for su in [
            Units::Normal,
            Units::DisplacedLognormal(vec![0.09, 0.025, 0.061, 0.03]),
        ] {
            for k in [1, 2] {
                let x = &roots[..4 * k];
                for first in [0, 2, 3] {
                    let mapped = c.coterminal_factor_root(first, k, x, &fu, &su).unwrap();
                    let inverse = c.forward_factor_root(first, k, x, &su, &fu).unwrap();
                    let back = c.forward_factor_root(first, k, &mapped, &su, &fu).unwrap();
                    assert!(
                        mapped[..first * k]
                            .iter()
                            .chain(&inverse[..first * k])
                            .all(|&v| v == 0.0)
                    );
                    for j in 0..k {
                        let sf = |b: f64| {
                            let f: [_; 4] = std::array::from_fn(|i| {
                                bump(F[i], &fu, i, if i < first { 0.0 } else { b * x[i * k + j] })
                            });
                            TenorCurve::from_forwards(&T, &f)
                                .unwrap()
                                .coterminal_swap_rates(first)
                                .unwrap()
                        };
                        let fs = |b: f64| {
                            forwards_at(std::array::from_fn(|i| {
                                bump(
                                    swaps[i],
                                    &su,
                                    i,
                                    if i < first { 0.0 } else { b * x[i * k + j] },
                                )
                            }))
                        };
                        let (sup, sdn, fup, fdn) = (sf(h), sf(-h), fs(h), fs(-h));
                        for i in first..4 {
                            near(
                                mapped[i * k + j],
                                move_units(sup[i - first], sdn[i - first], &su, i, h),
                                3e-9,
                            );
                            near(
                                inverse[i * k + j],
                                move_units(fup[i], fdn[i], &fu, i, h),
                                4e-7,
                            );
                            near(back[i * k + j], x[i * k + j], 8e-15);
                        }
                    }
                    for i in first..4 {
                        let disp = match &su {
                            Units::Normal => None,
                            Units::DisplacedLognormal(d) => Some(d[i]),
                        };
                        let row = c.swap_factor_root(i, 4, k, x, &fu, disp).unwrap();
                        for j in 0..k {
                            near(row[j], mapped[i * k + j], 2e-14);
                        }
                    }
                }
            }
        }
    }
}

#[test]
fn coinitial_lower_triangle_and_shifted_one_coupon_identity() {
    let c = TenorCurve::from_forwards(&T, &F).unwrap();
    let d = Units::DisplacedLognormal(vec![0.05; 4]);
    let row = c
        .swap_factor_root(0, 3, 1, &[1., 0., 0., 0.], &d, Some(0.05))
        .unwrap();
    // In log coordinates the co-initial lower triangle is not the raw dS/dF.
    // QuantLib b6efb790 J[2,0]=0.33931093578138777; apply the chain rule.
    near(row[0], 0.205469556690427, 4e-15);
    let h = 1e-5;
    let s = |h| {
        let mut f = F;
        f[0] = bump(f[0], &d, 0, h);
        TenorCurve::from_forwards(&T, &f)
            .unwrap()
            .swap_rate(0, 3)
            .unwrap()
    };
    near(row[0], move_units(s(h), s(-h), &d, 2, h), 2e-10);

    // The local log loading is representable even when the absolute shock
    // underflows. Two flat small forwards map to the same parallel swap shock.
    let tiny = TenorCurve::from_forwards(&[0.5, 0.5], &[1e-290; 2]).unwrap();
    let relative = Units::DisplacedLognormal(vec![0.0; 2]);
    for x in [
        tiny.coterminal_factor_root(0, 1, &[1e-95; 2], &relative, &relative)
            .unwrap(),
        tiny.forward_factor_root(0, 1, &[1e-95; 2], &relative, &relative)
            .unwrap(),
    ] {
        for v in x {
            near(v, 1e-95, 4e-110);
        }
    }
    // A unit ratio can overflow even though the specified finite shock does not.
    let flat = TenorCurve::from_forwards(&[1.0], &[0.0]).unwrap();
    let from = Units::DisplacedLognormal(vec![1e308]);
    let v = flat
        .swap_factor_root(0, 1, 1, &[1e-308], &from, Some(1e-100))
        .unwrap();
    near(v[0] / 1e100, 1.0, 3e-16);

    type A = Dual2<1>;
    let f = A::variable(-0.02, 0);
    let c = TenorCurve::from_forwards(&[0.4], &[f]).unwrap();
    let d = Units::DisplacedLognormal(vec![A::from_value(0.06)]);
    let t = Units::DisplacedLognormal(vec![A::from_value(0.11)]);
    let v = c
        .coterminal_factor_root(0, 1, &[A::from_value(0.17)], &d, &t)
        .unwrap()[0];
    near(v.val, 0.17 * 0.04 / 0.09, 2e-15);
    near(v.d1[0], 0.17 * 0.05 / 0.09_f64.powi(2), 8e-15);
    near(v.d2[0][0], -2.0 * 0.17 * 0.05 / 0.09_f64.powi(3), 9e-14);
}

#[test]
fn zero_absolute_rate_is_not_a_valid_log_coordinate() {
    let c = TenorCurve::from_forwards(&[1., 0.5], &[0., 0.]).unwrap();
    let abs = Units::Normal;
    let zero = Units::DisplacedLognormal(vec![0., 0.]);
    near(
        c.swap_factor_root(0, 2, 1, &[0.3, -0.15], &abs, None)
            .unwrap()[0],
        0.15,
        5e-16,
    );
    assert_eq!(
        c.swap_factor_root(0, 2, 1, &[0.; 2], &abs, Some(0.)),
        Err(E::Domain)
    );
    assert_eq!(
        c.forward_factor_root(0, 1, &[0.; 2], &zero, &abs),
        Err(E::Domain)
    );
    let inactive = Units::DisplacedLognormal(vec![-1., 0.125]);
    assert_eq!(
        c.coterminal_factor_root(1, 1, &[7., 2.], &inactive, &inactive)
            .unwrap(),
        [0., 2.]
    );
    assert_eq!(
        c.coterminal_factor_root(2, 1, &[0.; 2], &abs, &abs),
        Err(E::Index)
    );
    assert_eq!(
        c.coterminal_factor_root(0, 2, &[0.; 2], &abs, &abs),
        Err(E::Shape)
    );
    assert_eq!(
        c.coterminal_factor_root(0, 1, &[0.; 2], &Units::DisplacedLognormal(vec![1.]), &abs),
        Err(E::Shape)
    );
    assert_eq!(
        c.swap_factor_root(0, 2, 1, &[0., f64::NAN], &abs, None),
        Err(E::Domain)
    );
}
