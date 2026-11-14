#![feature(portable_simd)]

use core::simd::Simd;
use ql_ad::*;

#[test]
fn tail_safe_erfc_and_normal_cdf_match_scalar() {
    let erfc_scalar = Real::erfc(6.0_f64);
    let erfc_dual = Dual::<1>::from_value(6.0).erfc();
    assert!(erfc_scalar > 2e-17);
    assert!((erfc_scalar - erfc_dual.val).abs() < 1e-30);

    let cdf_scalar = (-8.0_f64).norm_cdf();
    let cdf_dual = Dual::<1>::from_value(-8.0).norm_cdf();
    assert!(cdf_scalar > 6e-16);
    assert!((cdf_scalar - cdf_dual.val).abs() < 1e-30);
}

fn composite_fn<T: Real>(x: T) -> T {
    x.exp()
        + x.ln()
        + x.sin()
        + x.cos()
        + x.tan()
        + x.atan()
        + x.sinh()
        + x.cosh()
        + x.tanh()
        + x.powf(1.7)
        + x.erf()
        + x.norm_cdf()
        + x.norm_pdf()
}

#[test]
fn dual_and_tape_match_central_fd() {
    let x0 = 1.2;
    let x_dual = Dual::<4>::variable(x0, 0);
    let y_dual = composite_fn(x_dual);

    TapeScope::start_recording();
    let x_tape = TapeScope::with_active(|t| t.input(x0));
    let y_tape = composite_fn(x_tape);
    let grad = TapeScope::gradient_from(y_tape);
    let d_tape = grad.gradient(x_tape);
    TapeScope::stop_recording();

    let h = 1e-6;
    let fd = (composite_fn(x0 + h) - composite_fn(x0 - h)) / (2.0 * h);

    assert!((y_dual.val - y_tape.val).abs() < 1e-14);
    assert!((y_dual.d[0] - d_tape).abs() < 1e-12);
    assert!((y_dual.d[0] - fd).abs() < 1e-6);

    let s = Dual::<1>::variable(0.2, 0).smooth_heaviside(Dual::<1>::zero(), 1.0);
    assert!((s.d[0] - 0.72).abs() < 1e-12);
}

#[test]
fn dual2_hessian_matches_fd() {
    fn f3<T: Real>(x: T, y: T, z: T) -> T {
        (x * y).exp() * (y * z).sin() + (x - z).norm_cdf()
    }
    let pt = [1.2, 0.7, -0.4];
    let x = Dual2::<3>::variable(pt[0], 0);
    let y = Dual2::<3>::variable(pt[1], 1);
    let z = Dual2::<3>::variable(pt[2], 2);
    let out = f3(x, y, z);

    let h = 1e-5;
    for i in 0..3 {
        let mut p = pt;
        let mut m = pt;
        p[i] += h;
        m[i] -= h;
        let g_fd = (f3(p[0], p[1], p[2]) - f3(m[0], m[1], m[2])) / (2.0 * h);
        assert!((out.d1[i] - g_fd).abs() < 1e-6);
        for j in 0..3 {
            let mut pp = pt;
            let mut pm = pt;
            let mut mp = pt;
            let mut mm = pt;
            pp[i] += h;
            pp[j] += h;
            pm[i] += h;
            pm[j] -= h;
            mp[i] -= h;
            mp[j] += h;
            mm[i] -= h;
            mm[j] -= h;
            let h_fd =
                (f3(pp[0], pp[1], pp[2]) - f3(pm[0], pm[1], pm[2]) - f3(mp[0], mp[1], mp[2])
                    + f3(mm[0], mm[1], mm[2]))
                    / (4.0 * h * h);
            assert!((out.d2[i][j] - h_fd).abs() < 1e-4);
        }
    }
}

#[test]
fn tape_checkpoint_mark_and_rewind() {
    let mut tape = ArenaTape::<f64>::new();
    let r = tape.input(0.05);
    let neg_one = tape.constant(-1.0);
    let neg_r = tape.mul(r, neg_one);
    let df = tape.exp(neg_r);
    tape.set_mark();
    let mark = tape.mark();

    let mut mark_adjoints = vec![0.0; mark];
    for path in 1..=4 {
        let c = tape.constant(path as f64 * 10.0);
        let payoff = tape.mul(df, c);
        let mut adj = vec![0.0; tape.len()];
        adj[payoff.idx as usize] = 1.0;
        tape.propagate_to_mark(&mut adj);
        for i in 0..mark {
            mark_adjoints[i] += adj[i];
        }
        tape.rewind_to_mark();
        assert_eq!(tape.len(), mark);
    }
    tape.propagate_mark_to_start(&mut mark_adjoints);
    let expected = -(1.0 + 2.0 + 3.0 + 4.0) * 10.0 * (-0.05_f64).exp();
    assert!((mark_adjoints[r.idx as usize] - expected).abs() < 1e-12);
}

#[test]
fn tape_gradient_queries_reject_cross_tape_and_rewound_outputs() {
    let mut first = ArenaTape::<f64>::new();
    let cross_tape = first.input(2.0);

    TapeScope::start_recording();
    let active_output = TapeScope::with_active(|tape| {
        let input = tape.input(3.0);
        let constant = tape.constant(2.0);
        tape.mul(input, constant)
    });
    assert!(TapeScope::try_gradient_from(cross_tape).is_none());
    assert!(ql_ad::try_gradient_from(cross_tape).is_none());
    let active_tape = TapeScope::stop_recording().expect("active tape");
    assert!(active_tape.try_gradient_from(cross_tape).is_none());
    assert!(active_tape.try_gradient_from(active_output).is_some());

    let mut rewound = ArenaTape::<f64>::new();
    let output = rewound.input(1.0);
    rewound.rewind_to_mark();
    assert!(rewound.try_gradient_from(output).is_none());

    TapeScope::start_recording();
    assert!(TapeScope::try_gradient_from(output).is_none());
    assert!(ql_ad::try_gradient_from(output).is_none());
    let scoped_tape = TapeScope::stop_recording().expect("active tape");
    assert!(scoped_tape.try_gradient_from(output).is_none());
}

#[test]
fn simd_exp_matches_scalar() {
    let x = Simd::<f64, 4>::from_array([-2.0, -0.1, 1.0, 5.0]);
    let y = <Simd<f64, 4> as SimdReal>::exp(x).to_array();
    for (a, b) in y.into_iter().zip([-2.0, -0.1, 1.0, 5.0]) {
        assert!((a - b.exp()).abs() < 1e-12);
    }
}

#[test]
fn simd_normal_cdf_matches_erfc_tail() {
    let x = Simd::<f64, 8>::from_array([-8.0, -4.0, -2.0, -0.5, 0.0, 0.5, 2.0, 4.0]);
    let y = <Simd<f64, 8> as SimdReal>::norm_cdf(x).to_array();
    for (a, b) in y
        .into_iter()
        .zip([-8.0, -4.0, -2.0, -0.5, 0.0, 0.5, 2.0, 4.0])
    {
        let reference = 0.5 * libm::erfc(-b * std::f64::consts::FRAC_1_SQRT_2);
        assert!((a - reference).abs() < 1e-12, "{b}: {a} vs {reference}");
    }
}

#[test]
fn simd_erfc_extreme_tails_are_finite() {
    let x = Simd::<f64, 8>::from_array([-40.0, -30.0, -8.0, -1.0, 1.0, 8.0, 30.0, f64::INFINITY]);
    let y = <Simd<f64, 8> as SimdReal>::erfc(x).to_array();
    assert_eq!(y[0], 2.0);
    assert_eq!(y[1], 2.0);
    assert_eq!(y[6], 0.0);
    assert_eq!(y[7], 0.0);
}

#[test]
fn stable_elementary_functions_and_lane_capabilities() {
    let mut residual = 0.0_f64;
    for x in [-1e-3_f64, -1e-18, 0.0, 1e-18, 1e-3] {
        let d = Dual2::<1>::variable(x, 0);
        for (got, first, value, slope, curvature) in [
            (
                d.exp_m1(),
                Dual::<1>::variable(x, 0).exp_m1(),
                x.exp_m1(),
                x.exp(),
                x.exp(),
            ),
            (
                d.ln_1p(),
                Dual::<1>::variable(x, 0).ln_1p(),
                x.ln_1p(),
                1.0 / (1.0 + x),
                -1.0 / (1.0 + x).powi(2),
            ),
        ] {
            assert!((got.val - value).abs() <= value.abs() * 3e-16 + 1e-320);
            residual = residual
                .max((got.d1[0] - slope).abs())
                .max((got.d2[0][0] - curvature).abs());
            assert!((first.d[0] - slope).abs() < 5e-16);
        }
        TapeScope::start_recording();
        let t = TapeScope::with_active(|t| t.input(x));
        let e = t.exp_m1();
        let l = t.ln_1p();
        residual = residual
            .max((TapeScope::gradient_from(e).gradient(t) - x.exp()).abs())
            .max((TapeScope::gradient_from(l).gradient(t) - 1.0 / (1.0 + x)).abs());
        assert!(t.all_lanes_finite());
        assert!(!t.has_nonzero_derivative_lanes()); // No forward lanes on TapeVar.
        TapeScope::stop_recording();
    }
    assert!(residual < 1e-15, "elementary jet residual={residual:e}");
    assert!(
        !Dual::<2> {
            val: 1.0,
            d: [0.0, f64::NAN]
        }
        .all_lanes_finite()
    );
    let mut mixed = Dual2::<2>::from_value(1.0);
    assert!(!mixed.has_nonzero_derivative_lanes());
    mixed.d2[0][1] = f64::INFINITY;
    assert!(!mixed.all_lanes_finite());
    assert!(mixed.has_nonzero_derivative_lanes());
    println!("elementary Dual/Dual2/TapeVar maximum jet residual={residual:e}");
}

#[test]
fn quotient_extreme_scales_preserve_cancellation_and_independent_lanes() {
    let mut residual = 0.0_f64;
    for x in [1e200, 1e-200, 1e-310, f64::from_bits(1)] {
        let first = Dual::<1>::variable(x, 0);
        let second = Dual2::<1>::variable(x, 0);
        let y = first / first;
        let z = second / second;
        assert_eq!(
            (y.val, y.d[0], z.val, z.d1[0], z.d2[0][0]),
            (1.0, 0.0, 1.0, 0.0, 0.0)
        );
        let a = Dual2 {
            val: 2.0 * x,
            d1: [3.0 * x, 5.0 * x],
            d2: [[7.0 * x, 11.0 * x], [11.0 * x, 13.0 * x]],
        };
        let b = Dual2 {
            val: x,
            d1: [x, 2.0 * x],
            d2: [[3.0 * x, 4.0 * x], [4.0 * x, 6.0 * x]],
        };
        let q = a / b;
        let q1 = Dual {
            val: a.val,
            d: a.d1,
        } / Dual {
            val: b.val,
            d: b.d1,
        };
        for (got, expected) in [
            (q.val, 2.0),
            (q.d1[0], 1.0),
            (q.d1[1], 1.0),
            (q.d2[0][0], -1.0),
            (q.d2[0][1], 0.0),
            (q.d2[1][0], 0.0),
            (q.d2[1][1], -3.0),
            (q1.d[0], 1.0),
            (q1.d[1], 1.0),
        ] {
            assert!(got.is_finite());
            residual = residual.max((got - expected).abs());
        }
        let scalar = a / x;
        let scalar1 = Dual {
            val: a.val,
            d: a.d1,
        } / x;
        assert!((scalar.d2[1][1] - 13.0).abs() < 1e-12);
        assert!((scalar1.d[1] - 5.0).abs() < 1e-12);
    }
    let a = Dual {
        val: 1e308,
        d: [1e308],
    };
    let b = Dual { val: 1.0, d: [2.0] };
    let q = a / b;
    assert_eq!((q.val, q.d[0]), (1e308, -1e308));
    let q2 = Dual2 {
        val: a.val,
        d1: a.d,
        d2: [[-1e308]],
    } / Dual2 {
        val: b.val,
        d1: b.d,
        d2: [[2.0]],
    };
    assert_eq!(q2.d1[0], -1e308);
    assert!((q2.d2[0][0] / 1e308 - 1.0).abs() < 1e-15);
    assert!(residual < 2e-12, "extreme quotient residual={residual:e}");
    println!("extreme quotient normalized maximum residual={residual:e}");
}

#[test]
fn quotient_safe_box_retains_legacy_bits_and_nonfinite_semantics() {
    for b in [1e-90, 0.3, 1.0, 7.0, 1e90] {
        let a = Dual2 {
            val: 1.3,
            d1: [0.7, -0.2],
            d2: [[0.1, 0.05], [0.05, -0.3]],
        };
        let b = Dual2 {
            val: b,
            d1: [0.03, 0.02],
            d2: [[0.01, 0.04], [0.04, -0.02]],
        };
        let inv = 1.0 / b.val;
        let inv2 = inv * inv;
        let g1 = -inv2;
        let g2 = 2.0 * inv2 * inv;
        let reciprocal = Dual2 {
            val: inv,
            d1: b.d1.map(|x| g1 * x),
            d2: core::array::from_fn(|i| {
                core::array::from_fn(|j| g1 * b.d2[i][j] + g2 * b.d1[i] * b.d1[j])
            }),
        };
        let expected = a * reciprocal;
        let got = a / b;
        assert_eq!(got.val.to_bits(), expected.val.to_bits());
        assert_eq!(got.d1.map(f64::to_bits), expected.d1.map(f64::to_bits));
        assert_eq!(
            got.d2.map(|r| r.map(f64::to_bits)),
            expected.d2.map(|r| r.map(f64::to_bits))
        );
        let a1 = Dual {
            val: a.val,
            d: a.d1,
        };
        let b1 = Dual {
            val: b.val,
            d: b.d1,
        };
        let q = a1 / b1;
        assert_eq!(q.val.to_bits(), (a.val * inv).to_bits());
        for i in 0..2 {
            assert_eq!(
                q.d[i].to_bits(),
                ((a1.d[i] * b.val - a.val * b1.d[i]) * inv * inv).to_bits()
            );
        }
        assert_eq!(
            (a / b.val).d2.map(|r| r.map(f64::to_bits)),
            (a * inv).d2.map(|r| r.map(f64::to_bits))
        );
        assert_eq!(
            (a1 / b.val).d.map(f64::to_bits),
            (a1 * inv).d.map(f64::to_bits)
        );
    }
    for b in [0.0, -0.0, f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        let a = Dual2::<1>::variable(1.0, 0);
        let q = a / Dual2::from_value(b);
        let expected = 1.0 / b;
        assert!(q.val.to_bits() == expected.to_bits() || (q.val.is_nan() && expected.is_nan()));
        let q1 = Dual::<1>::variable(1.0, 0) / b;
        assert!(q1.val.to_bits() == expected.to_bits() || (q1.val.is_nan() && expected.is_nan()));
    }
    for a in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        let first = Dual::<1>::from_value(a) / Dual::from_value(2.0);
        let second = Dual2::<1>::from_value(a) / Dual2::from_value(2.0);
        for value in [first.val, second.val, (Dual2::<1>::from_value(a) / 2.0).val] {
            assert!(value.to_bits() == (a / 2.0).to_bits() || (value.is_nan() && a.is_nan()));
        }
    }
}

#[test]
fn quotient_ieee_box_boundaries_and_scaled_rescue() {
    let lower = f64::from_bits(0x37f0_0000_0000_0000);
    let upper = f64::from_bits(0x47f0_0000_0000_0000);
    let seed = Dual::<5>::variable(1.0, 0);
    assert!(seed.d[1..].iter().all(|&x| x.to_bits() == 0));
    let seed2 = Dual2::<5>::variable(1.0, 0);
    assert!(seed2.d1[1..].iter().all(|&x| x.to_bits() == 0));
    assert!(seed2.d2.iter().flatten().all(|&x| x.to_bits() == 0));

    for value in [lower, upper, lower.next_down(), upper.next_up()] {
        let q = Dual::<5>::from_value(value) / Dual::<5>::from_value(1.0);
        assert_eq!(q.val.to_bits(), value.to_bits());
        let q2 = Dual2::<5>::from_value(value) / Dual2::<5>::from_value(1.0);
        assert_eq!(q2.val.to_bits(), value.to_bits());
    }
    for zero in [0.0_f64, -0.0] {
        let q = Dual::<5>::from_value(zero) / Dual::<5>::from_value(1.0);
        assert_eq!(q.val.to_bits(), zero.to_bits());
        let q2 = Dual2::<5>::from_value(zero) / Dual2::<5>::from_value(1.0);
        assert_eq!(q2.val.to_bits(), zero.to_bits());
    }
    let subnormal = f64::from_bits(1);
    assert_eq!(
        (Dual::<5>::from_value(subnormal) / Dual::<5>::from_value(1.0))
            .val
            .to_bits(),
        subnormal.to_bits()
    );
    for nonfinite in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        let q = Dual::<5>::from_value(nonfinite) / Dual::<5>::from_value(1.0);
        assert!(q.val.is_nan() == nonfinite.is_nan());
        let q2 = Dual2::<5>::from_value(nonfinite) / Dual2::<5>::from_value(1.0);
        assert!(q2.val.is_nan() == nonfinite.is_nan());
    }

    let rescued = Dual::<1> {
        val: 1e-300,
        d: [1e-300],
    } / Dual::<1>::from_value(1e-90);
    assert_eq!(rescued.val, 1e-210);
    assert_eq!(rescued.d[0], 1e-210);
    let rescued2 = Dual2::<1> {
        val: 1e100,
        d1: [0.0],
        d2: [[0.0]],
    } / Dual2::<1> {
        val: 1e90,
        d1: [1e-200],
        d2: [[0.0]],
    };
    assert_eq!(rescued2.val, 1e10);
    assert_eq!(rescued2.d1[0], -1e-280);
}

#[test]
fn quotient_subnormal_intermediate_keeps_full_precision_for_dual_jets() {
    fn scaled_product(x: f64, y: f64, b: f64) -> f64 {
        let (mx, ex) = libm::frexp(x);
        let (my, ey) = libm::frexp(y);
        let (mb, eb) = libm::frexp(b);
        libm::scalbn((mx * my) / mb, ex + ey - eb)
    }
    fn ulps(a: f64, b: f64) -> u64 {
        if a == b {
            return 0;
        }
        let order = |x: f64| {
            let bits = x.to_bits();
            if bits & (1_u64 << 63) == 0 {
                bits | (1_u64 << 63)
            } else {
                !bits
            }
        };
        order(a).abs_diff(order(b))
    }

    let x = 1.2345678901234567e-305;
    let b = 1e10;
    let y = 1e200;
    let numerator = x * b;

    // The first derivative recurrence contains (-a / b, b') / b.  Its
    // divided factor is subnormal, while the final product is normal.
    let dual = Dual::<2> {
        val: numerator,
        d: [0.0, 1e308],
    } / Dual::<2> { val: b, d: [y, y] };
    let expected_dual = scaled_product(-dual.val, y, b);
    assert!(
        ulps(dual.d[0], expected_dual) < 4,
        "Dual quotient lost precision: got={:?}, expected={:?}, ulps={}",
        dual.d[0],
        expected_dual,
        ulps(dual.d[0], expected_dual)
    );

    // The mixed second derivative has the same recurrence term
    // (-q'_0, b'_1) / b, exercising the path through Dual2 as well.
    let dual2 = Dual2::<2> {
        val: numerator,
        d1: [numerator, 1e308],
        d2: [[0.0; 2]; 2],
    } / Dual2::<2> {
        val: b,
        d1: [0.0, y],
        d2: [[0.0; 2]; 2],
    };
    let expected_dual2 = scaled_product(-dual2.d1[0], y, b);
    assert!(
        ulps(dual2.d2[0][1], expected_dual2) < 4,
        "Dual2 quotient lost precision: got={:?}, expected={:?}, ulps={}",
        dual2.d2[0][1],
        expected_dual2,
        ulps(dual2.d2[0][1], expected_dual2)
    );
}

#[test]
fn checked_ift_rejects_poisoned_jets_and_rewinds_tape() {
    for poison in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        for lane in 0..4 {
            let mut p = Dual2::<2>::from_value(0.3);
            match lane {
                0 => p.val = poison,
                1 => p.d1[0] = poison,
                2 => p.d2[0][0] = poison,
                _ => p.d2[0][1] = poison,
            }
            assert!(try_ift_lift_1d(0.3, |x| x - p, Dual2::from_value(1.0), 0.0).is_err());
            assert!(try_ift_lift_1d(0.3, |_| Dual2::zero(), p, 0.0).is_err());
        }
        assert!(try_ift_lift_1d(0.3, |_| 0.0, 1.0, poison).is_err());
        assert!(try_ift_lift_1d(poison, |_| 0.0, 1.0, 0.0).is_err());
    }
    let count = std::cell::Cell::new(0);
    let p = Dual2::<1>::variable(0.3, 0);
    let root = try_ift_lift_1d(
        0.3,
        |x| {
            count.set(count.get() + 1);
            x - p
        },
        Dual2::one(),
        0.0,
    )
    .unwrap();
    assert_eq!(
        (root.val, root.d1[0], root.d2[0][0], count.get()),
        (0.3, 1.0, 0.0, 1)
    );
    let overflow = Dual::<1> {
        val: 0.0,
        d: [1e308],
    };
    assert!(try_ift_lift_1d(0.0, |_| overflow, Dual::from_value(1e-10), 0.0).is_err());
    TapeScope::start_recording();
    let p = TapeScope::with_active(|t| {
        let p = t.input(2.0);
        t.set_mark();
        p
    });
    let slope = TapeVar::from_f64(1.0);
    let saved = TapeScope::with_active(|t| (t.len(), t.mark()));
    for (fx, fxx, scale) in [
        (slope, 0.0, 1e308),
        (slope, f64::INFINITY, 1.0),
        (TapeVar::from_f64(0.0), 0.0, 1.0),
    ] {
        let checkpoint = TapeScope::with_active(|t| (t.len(), t.mark()));
        assert!(try_ift_lift_1d(0.0, |_| p * scale, fx, fxx).is_err());
        assert_eq!(TapeScope::with_active(|t| (t.len(), t.mark())), checkpoint);
    }
    assert!(TapeScope::with_active(|t| t.len()) >= saved.0);
    let lifted = try_ift_lift_1d(2.0, |x| x - p, slope, 0.0).unwrap();
    assert_eq!(TapeScope::gradient_from(lifted).gradient(p), 1.0);
    TapeScope::stop_recording();
}
