//! Bit-exact and IEEE-754 edge-case parity tests for portable-SIMD `Dual<N>` and `Dual2<N>`.
//!
//! Verifies every SIMD chunk path (`N = 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 15, 16, 32` for `Dual<N>`
//! and `N = 0, 1, 2, 3, 4, 5, 6, 8` for `Dual2<N>`) against scalar `Dual<1>` / `Dual2` references
//! across normal, subnormal, division-box boundary, signed-zero, huge-overflow, and `NaN`/`Inf`
//! inputs.

use ql_ad::{Dual, Dual2, Real};

#[test]
fn lanes_above_63_keep_the_support_mask_conservative() {
    let mut x = Dual::<65>::variable(1., 4);
    assert_eq!(x.nonzero_derivative_lane_mask(), 1 << 4);
    x.d[64] = 1.;
    assert_eq!(x.nonzero_derivative_lane_mask(), u64::MAX);

    let mut y = Dual2::<65>::variable(1., 4);
    assert_eq!(y.nonzero_derivative_lane_mask(), 1 << 4);
    y.d2[64][1] = 1.;
    assert_eq!(y.nonzero_derivative_lane_mask(), u64::MAX);
    y.d2[64][1] = 0.;
    y.d2[1][64] = 1.;
    assert_eq!(y.nonzero_derivative_lane_mask(), u64::MAX);
}

#[test]
fn proportional_quotients_keep_one_tick_moves() {
    for a in [1.1_f64, 0.1, 1e-8, 1e-20, 1e-35, 1e-100] {
        let b = -0.3 * a;
        // (a + s t)/(b + b t) has first and second derivatives d and −2d.
        let slopes = [a.next_down(), a, a.next_up()];
        let d = Dual { val: a, d: slopes } / Dual { val: b, d: [b; 3] };
        let q = Dual2 {
            val: a,
            d1: slopes,
            d2: [[0.; 3]; 3],
        } / Dual2 {
            val: b,
            d1: [b; 3],
            d2: [[0.; 3]; 3],
        };
        for (i, slope) in slopes.into_iter().enumerate() {
            let expected = (slope - a) / b;
            for value in [d.d[i], q.d1[i], -0.5 * q.d2[i][i]] {
                assert!(
                    (value - expected).abs() <= 2e-15 * expected.abs(),
                    "{a:e}, {value:e} vs {expected:e}"
                );
            }
        }
        // A common cash scale has zero risk. A separate multiplier stays live.
        let x = Dual2::<2>::variable(a, 0);
        let k = Dual2::variable(2., 1);
        let r = x * k / x;
        assert_eq!(r.d1, [0., 1.]);
        assert_eq!(r.d2, [[0.; 2]; 2]);
    }
}

#[test]
fn a_cancelling_seed_keeps_other_quotient_lanes_bit_exact() {
    let single = Dual2 {
        val: 0.5,
        d1: [0.7],
        d2: [[0.1]],
    } / Dual2 {
        val: 0.1,
        d1: [0.03],
        d2: [[0.01]],
    };
    let pair = Dual2 {
        val: 0.5,
        d1: [0.7, 0.5],
        d2: [[0.1, 0.], [0., 0.]],
    } / Dual2 {
        val: 0.1,
        d1: [0.03, 0.1],
        d2: [[0.01, 0.], [0., 0.]],
    };
    assert_eq!(pair.d1[1], 0.);
    assert_eq!(pair.d2[1][1], 0.);
    assert_eq!(single.d1[0], pair.d1[0]);
    assert_eq!(single.d2[0][0], pair.d2[0][0]);
}

#[test]
fn quotient_mixed_risk_survives_without_cancelling_first_derivatives() {
    for level in [0.95, 1e-8, -1e-15, 1e-20, 1e-100] {
        let x = Dual2::<2>::variable(0., 0);
        let y = Dual2::variable(level, 1);
        // xy/y = x at x=0 has neither a y-delta nor mixed risk.
        let r = x * y / y;
        assert_eq!(r.d2, [[0.; 2]; 2]);
        let x = Dual2::<2>::variable(level, 0);
        let r = x / (x + y);
        assert_eq!(r.d2[0][1], 0.);
        assert_eq!(r.d2[1][0], 0.);
        assert!((r.d2[0][0] * level * level + 0.25).abs() < 5e-16);
    }
}

const DIV_LOWER: f64 = f64::from_bits(0x37f0_0000_0000_0000);
const DIV_UPPER: f64 = f64::from_bits(0x47f0_0000_0000_0000);

fn assert_bits_eq(actual: f64, expected: f64, ctx: &str) {
    if expected.is_nan() {
        assert!(
            actual.is_nan(),
            "{ctx}: expected NaN, got {actual:e} ({:#018x})",
            actual.to_bits()
        );
    } else {
        assert_eq!(
            actual.to_bits(),
            expected.to_bits(),
            "{ctx}: actual={actual:e} ({:#018x}) != expected={expected:e} ({:#018x})",
            actual.to_bits(),
            expected.to_bits()
        );
    }
}

fn lane_in_box(x: f64) -> bool {
    let abs_bits = x.to_bits() & 0x7fff_ffff_ffff_ffff;
    (abs_bits == 0)
        || (abs_bits.wrapping_sub(0x37f0_0000_0000_0000)
            <= (0x47f0_0000_0000_0000 - 0x37f0_0000_0000_0000))
}

fn scalar_ref_mul_lane(av: f64, ad: f64, bv: f64, bd: f64) -> f64 {
    if av.is_finite() && bv.is_finite() {
        (ad * bv + av * bd) + 0.0
    } else {
        let lhs = if ad == 0.0 { 0.0 } else { ad * bv };
        let rhs = if bd == 0.0 { 0.0 } else { av * bd };
        lhs + rhs
    }
}

fn scalar_ref_scale_lane(d: f64, s: f64) -> f64 {
    if s.is_finite() {
        (d * s) + 0.0
    } else if d == 0.0 {
        0.0
    } else {
        d * s
    }
}

fn scalar_ref_mul_scalar_lane(d: f64, s: f64) -> f64 {
    if s.is_finite() {
        (d * s) + 0.0
    } else if d == 0.0 {
        d
    } else {
        d * s
    }
}

fn sample_values() -> Vec<f64> {
    vec![
        0.0,
        -0.0,
        f64::from_bits(1),
        -f64::from_bits(1),
        f64::MIN_POSITIVE.next_down(),
        f64::MIN_POSITIVE,
        -f64::MIN_POSITIVE,
        1e-200,
        -1e-200,
        DIV_LOWER.next_down(),
        DIV_LOWER,
        -DIV_LOWER,
        0.25,
        -0.75,
        1.0,
        -1.0,
        3.5,
        -7.25,
        DIV_UPPER,
        -DIV_UPPER,
        DIV_UPPER.next_up(),
        1e200,
        -1e200,
        1e308,
        f64::MAX,
        -f64::MAX,
        f64::INFINITY,
        f64::NEG_INFINITY,
        f64::NAN,
    ]
}

fn make_dual<const N: usize>(val: f64, pool: &[f64], offset: usize) -> Dual<N> {
    Dual {
        val,
        d: core::array::from_fn(|i| pool[(offset + i * 7) % pool.len()]),
    }
}

fn check_dual_arithmetic_and_predicates<const N: usize>() {
    let pool = sample_values();
    let finite_box_pool = [
        0.0, -0.0, DIV_LOWER, -DIV_LOWER, 1e-12, -0.375, 0.5, 1.25, -4.5, 1e12, DIV_UPPER,
        -DIV_UPPER,
    ];

    // 1. Full matrix across normal, subnormal, signed-zero, huge, Inf, NaN.
    for (ai, &av) in pool.iter().enumerate() {
        let a = make_dual::<N>(av, &pool, ai * 3);
        let b = make_dual::<N>(pool[(ai * 5 + 1) % pool.len()], &pool, ai * 5 + 2);
        let c = make_dual::<N>(pool[(ai * 7 + 3) % pool.len()], &pool, ai * 7 + 4);

        // Add / AddAssign
        let add = a + b;
        let mut add_eq = a;
        add_eq += b;
        assert_bits_eq(add.val, a.val + b.val, "add.val");
        assert_bits_eq(add_eq.val, add.val, "add_assign.val");
        for k in 0..N {
            assert_bits_eq(add.d[k], a.d[k] + b.d[k], "add.d");
            assert_bits_eq(add_eq.d[k], add.d[k], "add_assign.d");
        }

        // Sub / SubAssign
        let sub = a - b;
        let mut sub_eq = a;
        sub_eq -= b;
        assert_bits_eq(sub.val, a.val - b.val, "sub.val");
        assert_bits_eq(sub_eq.val, sub.val, "sub_assign.val");
        for k in 0..N {
            assert_bits_eq(sub.d[k], a.d[k] - b.d[k], "sub.d");
            assert_bits_eq(sub_eq.d[k], sub.d[k], "sub_assign.d");
        }

        // Neg
        let neg = -a;
        assert_bits_eq(neg.val, -a.val, "neg.val");
        for k in 0..N {
            assert_bits_eq(neg.d[k], -a.d[k], "neg.d");
        }

        // Mul / MulAssign
        let mul = a * b;
        let mut mul_eq = a;
        mul_eq *= b;
        assert_bits_eq(mul.val, a.val * b.val, "mul.val");
        assert_bits_eq(mul_eq.val, mul.val, "mul_assign.val");
        for k in 0..N {
            let exp_d = scalar_ref_mul_lane(a.val, a.d[k], b.val, b.d[k]);
            assert_bits_eq(mul.d[k], exp_d, "mul.d");
            assert_bits_eq(mul_eq.d[k], mul.d[k], "mul_assign.d");
        }

        // Scalar ops: +, -, *, / (both sides)
        let s = b.val;
        assert_bits_eq((a + s).val, a.val + s, "add_f64.val");
        assert_bits_eq((s + a).val, a.val + s, "f64_add.val");
        assert_bits_eq((a - s).val, a.val - s, "sub_f64.val");
        let s_minus_a = s - a;
        assert_bits_eq(s_minus_a.val, s - a.val, "f64_sub.val");
        let a_mul_s = a * s;
        let s_mul_a = s * a;
        assert_bits_eq(a_mul_s.val, a.val * s, "mul_f64.val");
        assert_bits_eq(s_mul_a.val, a.val * s, "f64_mul.val");
        for k in 0..N {
            assert_bits_eq((a + s).d[k], a.d[k], "add_f64.d");
            assert_bits_eq((a - s).d[k], a.d[k], "sub_f64.d");
            assert_bits_eq(s_minus_a.d[k], 0.0 - a.d[k], "f64_sub.d");
            let exp_ms = scalar_ref_mul_scalar_lane(a.d[k], s);
            assert_bits_eq(a_mul_s.d[k], exp_ms, "mul_f64.d");
            assert_bits_eq(s_mul_a.d[k], exp_ms, "f64_mul.d");
        }

        // Predicates
        let expected_finite = a.val.is_finite() && a.d.iter().all(|x| x.is_finite());
        let expected_nonzero = a.d.iter().any(|&x| x != 0.0);
        assert_eq!(a.all_lanes_finite(), expected_finite, "all_lanes_finite");
        assert_eq!(
            a.has_nonzero_derivative_lanes(),
            expected_nonzero,
            "has_nonzero_derivative_lanes"
        );

        // mul_add: compare against Dual<1> when all lanes finite (fast path) and
        // check finite rescue when non-finite.
        let ma = a.mul_add(b, c);
        assert_bits_eq(ma.val, a.val.mul_add(b.val, c.val), "mul_add.val");
        if (a.val * b.val).is_finite() && ma.val.is_finite() && ma.all_lanes_finite() {
            for k in 0..N {
                let ref1 = Dual {
                    val: a.val,
                    d: [a.d[k]],
                }
                .mul_add(
                    Dual {
                        val: b.val,
                        d: [b.d[k]],
                    },
                    Dual {
                        val: c.val,
                        d: [c.d[k]],
                    },
                );
                assert_bits_eq(ma.d[k], ref1.d[0], "mul_add.d fast");
            }
        }
    }

    // 2. Division fast-box bit-exact parity across box boundaries and signed zeros.
    for (ai, &av) in finite_box_pool.iter().enumerate() {
        for (bi, &bv) in finite_box_pool.iter().enumerate() {
            if bv == 0.0 {
                continue;
            }
            let a = make_dual::<N>(av, &finite_box_pool, ai * 3);
            let b = make_dual::<N>(bv, &finite_box_pool, bi * 5 + 1);
            let q = a / b;
            let inv = 1.0 / bv;
            assert_bits_eq(q.val, av / bv, "div_fast.val");
            for k in 0..N {
                let (u, v) = (a.d[k] * bv, av * b.d[k]);
                // Even if rounded products coincide, their exact residuals
                // can differ (1e-12 * 1e12 versus 2^128 * 2^-128).
                let numerator = if u == v && u != 0. {
                    a.d[k].mul_add(bv, -u) - av.mul_add(b.d[k], -v)
                } else {
                    u - v
                };
                let exp = (numerator * inv) * inv;
                assert_bits_eq(q.d[k], exp, "div_fast.d");
            }
            let qs = a / bv;
            assert_bits_eq(qs.val, av / bv, "div_f64_fast.val");
            for k in 0..N {
                assert_bits_eq(qs.d[k], (a.d[k] * inv) + 0.0, "div_f64_fast.d");
            }
        }
    }

    // 3. Unary parity vs Dual<1> across normal, subnormal, signed-zero, huge, Inf, NaN.
    let unary_primals = [
        -800.0,
        -500.0,
        -20.0,
        -1.5,
        (-1.0_f64).next_up(),
        -0.5,
        -1e-12,
        -0.0,
        0.0,
        f64::from_bits(1),
        f64::MIN_POSITIVE,
        1e-12,
        0.5,
        1.25,
        20.0,
        500.0,
        720.0,
        1e200,
        f64::MAX,
        f64::INFINITY,
        f64::NEG_INFINITY,
        f64::NAN,
    ];
    for (idx, &v) in unary_primals.iter().enumerate() {
        let x = make_dual::<N>(v, &pool, idx * 3 + 1);
        let check_unary = |name: &str, f_n: fn(Dual<N>) -> Dual<N>, f_1: fn(Dual<1>) -> Dual<1>| {
            let got = f_n(x);
            let r0 = f_1(Dual { val: v, d: [0.0] });
            assert_bits_eq(got.val, r0.val, name);
            for k in 0..N {
                let ref1 = f_1(Dual {
                    val: v,
                    d: [x.d[k]],
                });
                if name == "atan" && !x.all_lanes_finite() {
                    let inv = 1.0 / (1.0 + v * v);
                    assert_bits_eq(
                        got.d[k],
                        scalar_ref_scale_lane(x.d[k], inv),
                        "atan nonfinite sibling",
                    );
                } else if name == "powf(-1)" && !x.all_lanes_finite() {
                    let inv = 1.0 / v;
                    let rhs = if x.d[k] == 0.0 { 0.0 } else { 1.0 * x.d[k] };
                    assert_bits_eq(
                        got.d[k],
                        (0.0 - rhs) * inv * inv,
                        "powf(-1) nonfinite sibling",
                    );
                } else if matches!(name, "ln" | "exp_m1" | "atan" | "powf(-1)") {
                    let all_in_box = x.d.iter().all(|&lane| lane_in_box(lane));
                    if all_in_box || name == "atan" {
                        assert_bits_eq(got.d[k], ref1.d[0], name);
                    } else if ref1.d[0].is_nan() {
                        assert!(got.d[k].is_nan(), "{name} lane {k} expected NaN");
                    } else if ref1.d[0].is_infinite() {
                        assert_bits_eq(got.d[k], ref1.d[0], name);
                    } else if ref1.d[0] == 0.0 {
                        assert_eq!(
                            got.d[k], 0.0,
                            "{name} lane {k}: expected zero, got {:e}",
                            got.d[k]
                        );
                    } else {
                        let rel = (got.d[k] - ref1.d[0]).abs() / ref1.d[0].abs();
                        assert!(
                            rel <= 2e-14,
                            "{name} lane {k}: got={:e} ref={:e} rel={rel:e}",
                            got.d[k],
                            ref1.d[0]
                        );
                    }
                } else {
                    assert_bits_eq(got.d[k], ref1.d[0], name);
                }
            }
        };

        check_unary("abs", Real::abs, Real::abs);
        check_unary("sqrt", Real::sqrt, Real::sqrt);
        check_unary("exp", Real::exp, Real::exp);
        check_unary("exp_m1", Real::exp_m1, Real::exp_m1);
        check_unary("ln", Real::ln, Real::ln);
        check_unary("ln_1p", Real::ln_1p, Real::ln_1p);
        check_unary("sin", Real::sin, Real::sin);
        check_unary("cos", Real::cos, Real::cos);
        check_unary("tan", Real::tan, Real::tan);
        check_unary("atan", Real::atan, Real::atan);
        check_unary("sinh", Real::sinh, Real::sinh);
        check_unary("cosh", Real::cosh, Real::cosh);
        check_unary("tanh", Real::tanh, Real::tanh);
        check_unary("erf", Real::erf, Real::erf);
        check_unary("erfc", Real::erfc, Real::erfc);
        check_unary("norm_cdf", Real::norm_cdf, Real::norm_cdf);
        check_unary("norm_pdf", Real::norm_pdf, Real::norm_pdf);
        check_unary("powf(-1)", |a| a.powf(-1.0), |a| a.powf(-1.0));
        check_unary("powf(0)", |a| a.powf(0.0), |a| a.powf(0.0));
        check_unary("powf(0.5)", |a| a.powf(0.5), |a| a.powf(0.5));
        check_unary("powf(1)", |a| a.powf(1.0), |a| a.powf(1.0));
        check_unary("powf(2)", |a| a.powf(2.0), |a| a.powf(2.0));
        check_unary("powf(2.5)", |a| a.powf(2.5), |a| a.powf(2.5));
    }

    // 3b. All-in-box unary bit-exact parity for fast-box unaries (ln, exp_m1, atan, powf(-1)).
    for (idx, &v) in [0.25_f64, 1.5, 4.0, -0.5, -3.25].iter().enumerate() {
        let x = make_dual::<N>(v, &finite_box_pool, idx * 3 + 1);
        for (name, f_n, f_1) in [
            (
                "box exp_m1",
                Real::exp_m1 as fn(Dual<N>) -> Dual<N>,
                Real::exp_m1 as fn(Dual<1>) -> Dual<1>,
            ),
            ("box atan", Real::atan, Real::atan),
            ("box powf(-1)", |a| a.powf(-1.0), |a| a.powf(-1.0)),
            ("box ln", Real::ln, Real::ln),
        ] {
            let got = f_n(x);
            for k in 0..N {
                let ref1 = f_1(Dual {
                    val: v,
                    d: [x.d[k]],
                });
                assert_bits_eq(got.val, ref1.val, name);
                assert_bits_eq(got.d[k], ref1.d[0], name);
            }
        }
    }

    // 4. Dual::pow(Dual) parity across active & inactive exponents.
    for &xv in &[
        0.0,
        -0.0,
        -2.0,
        1e-310,
        0.5,
        2.5,
        1e100,
        f64::INFINITY,
        f64::NAN,
    ] {
        for &pv in &[0.0, 1.0, 2.0, 0.5, -1.5, 3.25, f64::INFINITY, f64::NAN] {
            let x = make_dual::<N>(xv, &finite_box_pool, 1);
            let p = make_dual::<N>(pv, &finite_box_pool, 3);
            let got = x.pow(p);
            let active_p = p.has_nonzero_derivative_lanes();
            for k in 0..N {
                if active_p && p.d[k] == 0.0 && xv <= 0.0 {
                    // When Dual<1> has inactive p lane it routes to powf; skip that mismatch.
                    continue;
                }
                let ref1 = Dual {
                    val: xv,
                    d: [x.d[k]],
                }
                .pow(Dual {
                    val: pv,
                    d: [p.d[k]],
                });
                if !active_p || p.d[k] != 0.0 {
                    assert_bits_eq(got.val, ref1.val, "pow.val");
                    assert_bits_eq(got.d[k], ref1.d[0], "pow.d");
                }
            }
        }
    }

    // 5. Verify single-lane NaN / Inf / out-of-box poisoning does not corrupt inactive lanes.
    if N > 0 {
        for poison_lane in [0, N / 2, N - 1] {
            for poison in [
                f64::NAN,
                f64::INFINITY,
                f64::NEG_INFINITY,
                f64::from_bits(1),
                1e308,
            ] {
                let mut d = [0.0; N];
                d[poison_lane] = poison;
                let a = Dual { val: 2.0, d };
                let b = Dual {
                    val: 3.0,
                    d: [0.0; N],
                };
                assert_eq!(a.all_lanes_finite(), poison.is_finite());
                assert!(a.has_nonzero_derivative_lanes());

                let prod = a * b;
                let quot = a / b;
                let scaled = a * 4.0;
                let exp_a = a.exp();
                let ln_a = a.ln();
                let ma = a.mul_add(b, Dual::from_value(1.0));
                for k in 0..N {
                    if k != poison_lane {
                        assert_bits_eq(prod.d[k], 0.0, "poison mul inactive");
                        assert_bits_eq(quot.d[k], 0.0, "poison div inactive");
                        assert_bits_eq(scaled.d[k], 0.0, "poison mul_f64 inactive");
                        assert_bits_eq(exp_a.d[k], 0.0, "poison exp inactive");
                        assert_bits_eq(ln_a.d[k], 0.0, "poison ln inactive");
                        assert_bits_eq(ma.d[k], 0.0, "poison mul_add inactive");
                    } else {
                        assert_bits_eq(
                            prod.d[k],
                            scalar_ref_mul_lane(2.0, poison, 3.0, 0.0),
                            "poison mul",
                        );
                        assert_bits_eq(
                            scaled.d[k],
                            scalar_ref_scale_lane(poison, 4.0),
                            "poison scale",
                        );
                    }
                }
            }
        }

        // 6. Extreme cancellation rescue in mul_add and div across arbitrary lane positions.
        let mut d_huge = [0.0; N];
        d_huge[0] = 1e308;
        if N > 1 {
            d_huge[N - 1] = -1e308;
        }
        let big = Dual {
            val: 1e308,
            d: d_huge,
        };
        let ma_rescued = big.mul_add(Dual::from_value(2.0), -big);
        assert_bits_eq(ma_rescued.val, 1e308, "mul_add rescue val");
        assert_bits_eq(ma_rescued.d[0], 1e308, "mul_add rescue d[0]");
        if N > 1 {
            assert_bits_eq(ma_rescued.d[N - 1], -1e308, "mul_add rescue d[N-1]");
        }

        let mut d_div = [0.0; N];
        d_div[0] = 1e-300;
        if N > 1 {
            d_div[N - 1] = -1e-300;
        }
        let q_rescued = Dual {
            val: 1e-300,
            d: d_div,
        } / Dual::from_value(1e-90);
        assert_eq!(q_rescued.val, 1e-210);
        assert_eq!(q_rescued.d[0], 1e-210);
        if N > 1 {
            assert_eq!(q_rescued.d[N - 1], -1e-210);
        }
    }
}

#[test]
fn dual_simd_parity_across_all_chunk_shapes() {
    check_dual_arithmetic_and_predicates::<0>();
    check_dual_arithmetic_and_predicates::<1>();
    check_dual_arithmetic_and_predicates::<2>();
    check_dual_arithmetic_and_predicates::<3>();
    check_dual_arithmetic_and_predicates::<4>();
    check_dual_arithmetic_and_predicates::<5>();
    check_dual_arithmetic_and_predicates::<6>();
    check_dual_arithmetic_and_predicates::<7>();
    check_dual_arithmetic_and_predicates::<8>();
    check_dual_arithmetic_and_predicates::<9>();
    check_dual_arithmetic_and_predicates::<15>();
    check_dual_arithmetic_and_predicates::<16>();
    check_dual_arithmetic_and_predicates::<32>();
}

fn ref_norm_cdf(x: f64) -> f64 {
    0.5 * libm::erfc(-x * std::f64::consts::FRAC_1_SQRT_2)
}

fn ref_norm_pdf(x: f64) -> f64 {
    (-0.5 * x * x).exp() / (2.0 * std::f64::consts::PI).sqrt()
}

fn scalar_ref_dual2_unary<const N: usize>(x: Dual2<N>, g: f64, g1: f64, g2: f64) -> Dual2<N> {
    let mut d1 = [0.0; N];
    let mut d2 = [[0.0; N]; N];
    for i in 0..N {
        d1[i] = if x.d1[i] == 0.0 {
            0.0
        } else {
            (g1 * x.d1[i]) + 0.0
        };
        for j in 0..N {
            let first = if x.d2[i][j] == 0.0 {
                0.0
            } else {
                g1 * x.d2[i][j]
            };
            let second = if x.d1[i] == 0.0 || x.d1[j] == 0.0 {
                0.0
            } else {
                g2 * x.d1[i] * x.d1[j]
            };
            d2[i][j] = (first + second) + 0.0;
        }
    }
    Dual2 { val: g, d1, d2 }
}

fn scalar_ref_dual2_mul<const N: usize>(a: Dual2<N>, b: Dual2<N>) -> Dual2<N> {
    let mut d1 = [0.0; N];
    let mut d2 = [[0.0; N]; N];
    for i in 0..N {
        let lhs = if a.d1[i] == 0.0 { 0.0 } else { a.d1[i] * b.val };
        let rhs = if b.d1[i] == 0.0 { 0.0 } else { a.val * b.d1[i] };
        d1[i] = (lhs + rhs) + 0.0;
        for j in 0..N {
            let t0 = if a.d2[i][j] == 0.0 {
                0.0
            } else {
                a.d2[i][j] * b.val
            };
            let t1 = if a.d1[i] == 0.0 || b.d1[j] == 0.0 {
                0.0
            } else {
                a.d1[i] * b.d1[j]
            };
            let t2 = if a.d1[j] == 0.0 || b.d1[i] == 0.0 {
                0.0
            } else {
                a.d1[j] * b.d1[i]
            };
            let t3 = if b.d2[i][j] == 0.0 {
                0.0
            } else {
                a.val * b.d2[i][j]
            };
            d2[i][j] = (t0 + t1 + t2 + t3) + 0.0;
        }
    }
    Dual2 {
        val: a.val * b.val,
        d1,
        d2,
    }
}

fn assert_dual2_bits_eq<const N: usize>(actual: Dual2<N>, expected: Dual2<N>, ctx: &str) {
    assert_bits_eq(actual.val, expected.val, ctx);
    for i in 0..N {
        assert_bits_eq(actual.d1[i], expected.d1[i], ctx);
        for j in 0..N {
            assert_bits_eq(actual.d2[i][j], expected.d2[i][j], ctx);
        }
    }
}

fn check_dual2_parity<const N: usize>() {
    let box_vals = [0.0, -0.0, DIV_LOWER, -0.5, 0.25, 1.5, -3.25, DIV_UPPER];
    let edge_vals = [
        0.0,
        -0.0,
        f64::from_bits(1),
        -1.25,
        2.5,
        1e200,
        f64::INFINITY,
        f64::NEG_INFINITY,
        f64::NAN,
    ];

    let make = |val: f64, vals: &[f64], off: usize| Dual2::<N> {
        val,
        d1: core::array::from_fn(|i| vals[(off + i * 3) % vals.len()]),
        d2: core::array::from_fn(|i| {
            core::array::from_fn(|j| vals[(off + (i + j) * 5 + 1) % vals.len()])
        }),
    };

    // Normal/box bit-exact parity for add, sub, neg, mul, mul_f64, div, div_f64, ln, exp, sqrt,
    // sin, cos, norm_cdf, norm_pdf (including av = ±0.0).
    for (idx, &av) in [0.5_f64, 1.75, 4.25, -2.5, 0.0, -0.0].iter().enumerate() {
        let a = make(av, &box_vals, idx * 2);
        let b = make(2.25 + idx as f64 * 0.5, &box_vals, idx * 3 + 1);
        let s = b.val;
        let inv_s = 1.0 / s;

        let sum = a + b;
        let mut sum_eq = a;
        sum_eq += b;
        let diff = a - b;
        let mut diff_eq = a;
        diff_eq -= b;
        let neg = -a;
        let prod = a * b;
        let prod_ref = scalar_ref_dual2_mul(a, b);
        let mul_s = a * s;
        let s_mul = s * a;
        let div = a / b;
        let div_s = a / s;
        let inv_b = 1.0 / b.val;
        let inv_b2 = inv_b * inv_b;
        let div_ref = scalar_ref_dual2_mul(
            a,
            scalar_ref_dual2_unary(b, inv_b, -inv_b2, 2.0 * inv_b2 * inv_b),
        );

        assert_bits_eq(sum.val, a.val + b.val, "d2 add.val");
        assert_bits_eq(sum_eq.val, sum.val, "d2 add_assign.val");
        assert_bits_eq(diff.val, a.val - b.val, "d2 sub.val");
        assert_bits_eq(diff_eq.val, diff.val, "d2 sub_assign.val");
        assert_bits_eq(neg.val, -a.val, "d2 neg.val");
        assert_bits_eq(prod.val, prod_ref.val, "d2 mul.val");
        assert_bits_eq(mul_s.val, a.val * s, "d2 mul_f64.val");
        assert_bits_eq(s_mul.val, a.val * s, "d2 f64_mul.val");
        assert_bits_eq(div.val, a.val / b.val, "d2 div.val");
        assert_bits_eq(div_s.val, a.val / s, "d2 div_f64.val");
        for i in 0..N {
            assert_bits_eq(sum.d1[i], a.d1[i] + b.d1[i], "d2 add.d1");
            assert_bits_eq(sum_eq.d1[i], sum.d1[i], "d2 add_assign.d1");
            assert_bits_eq(diff.d1[i], a.d1[i] - b.d1[i], "d2 sub.d1");
            assert_bits_eq(diff_eq.d1[i], diff.d1[i], "d2 sub_assign.d1");
            assert_bits_eq(neg.d1[i], -a.d1[i], "d2 neg.d1");
            assert_bits_eq(prod.d1[i], prod_ref.d1[i], "d2 mul.d1");
            assert_bits_eq(
                mul_s.d1[i],
                scalar_ref_mul_scalar_lane(a.d1[i], s),
                "d2 mul_f64.d1",
            );
            assert_bits_eq(s_mul.d1[i], mul_s.d1[i], "d2 f64_mul.d1");
            assert_bits_eq(div.d1[i], div_ref.d1[i], "d2 div.d1");
            assert_bits_eq(div_s.d1[i], (a.d1[i] * inv_s) + 0.0, "d2 div_f64.d1");
            for j in 0..N {
                assert_bits_eq(sum.d2[i][j], a.d2[i][j] + b.d2[i][j], "d2 add.d2");
                assert_bits_eq(sum_eq.d2[i][j], sum.d2[i][j], "d2 add_assign.d2");
                assert_bits_eq(diff.d2[i][j], a.d2[i][j] - b.d2[i][j], "d2 sub.d2");
                assert_bits_eq(diff_eq.d2[i][j], diff.d2[i][j], "d2 sub_assign.d2");
                assert_bits_eq(neg.d2[i][j], -a.d2[i][j], "d2 neg.d2");
                assert_bits_eq(prod.d2[i][j], prod_ref.d2[i][j], "d2 mul.d2");
                assert_bits_eq(
                    mul_s.d2[i][j],
                    scalar_ref_mul_scalar_lane(a.d2[i][j], s),
                    "d2 mul_f64.d2",
                );
                assert_bits_eq(s_mul.d2[i][j], mul_s.d2[i][j], "d2 f64_mul.d2");
                assert_bits_eq(div.d2[i][j], div_ref.d2[i][j], "d2 div.d2");
                assert_bits_eq(div_s.d2[i][j], (a.d2[i][j] * inv_s) + 0.0, "d2 div_f64.d2");
            }
        }

        // ln fast-box parity vs analytic d1/u and d2/u - d1_i*d1_j/u^2
        if av > 0.0 {
            let l = a.ln();
            assert_bits_eq(l.val, av.ln(), "d2 ln.val");
            for i in 0..N {
                let exp_d1 = (a.d1[i] / av) + 0.0;
                assert_bits_eq(l.d1[i], exp_d1, "d2 ln.d1");
                for j in 0..N {
                    let first = a.d2[i][j] / av;
                    let second = if a.d1[i] == 0.0 || a.d1[j] == 0.0 {
                        0.0
                    } else {
                        exp_d1 * ((a.d1[j] / av) + 0.0)
                    };
                    assert_bits_eq(l.d2[i][j], (first - second) + 0.0, "d2 ln.d2");
                }
            }
        }

        // sqrt parity (positive box values and av = ±0.0)
        if av >= 0.0 {
            let g = av.sqrt();
            let (g1, g2) = if g == 0.0 {
                (0.0, 0.0)
            } else {
                (0.5 / g, -0.25 / (g * g * g))
            };
            assert_dual2_bits_eq(a.sqrt(), scalar_ref_dual2_unary(a, g, g1, g2), "d2 sqrt");
        }

        // exp, sin, cos, cosh, norm_cdf, norm_pdf parity vs scalar_ref_dual2_unary
        let g = av.exp();
        assert_dual2_bits_eq(a.exp(), scalar_ref_dual2_unary(a, g, g, g), "d2 exp");
        assert_dual2_bits_eq(
            a.sin(),
            scalar_ref_dual2_unary(a, av.sin(), av.cos(), -av.sin()),
            "d2 sin",
        );
        assert_dual2_bits_eq(
            a.cos(),
            scalar_ref_dual2_unary(a, av.cos(), -av.sin(), -av.cos()),
            "d2 cos",
        );
        assert_dual2_bits_eq(
            a.cosh(),
            scalar_ref_dual2_unary(a, av.cosh(), av.sinh(), av.cosh()),
            "d2 cosh",
        );
        let cdf = ref_norm_cdf(av);
        let pdf = ref_norm_pdf(av);
        assert_dual2_bits_eq(
            a.norm_cdf(),
            scalar_ref_dual2_unary(a, cdf, pdf, -av * pdf),
            "d2 norm_cdf",
        );
        let pdf_g2 = if pdf == 0.0 && av.is_finite() {
            0.0
        } else {
            (av * av - 1.0) * pdf
        };
        assert_dual2_bits_eq(
            a.norm_pdf(),
            scalar_ref_dual2_unary(a, pdf, -av * pdf, pdf_g2),
            "d2 norm_pdf",
        );
    }

    // Edge cases: single-lane overflow / NaN / Inf sibling isolation in Dual2<N>.
    if N >= 2 {
        // Test unary directly via sinh at a point where g2 = sinh(450) ~ 1e195,
        // so g2 * d1[0] overflows to +Inf while d1[N-1] == 0.0.
        let mut y = Dual2::<N>::from_value(450.0);
        y.d1[0] = 1e200;
        y.d1[N - 1] = 0.0;
        let sh = y.sinh();
        assert_bits_eq(sh.d2[0][N - 1], 0.0, "d2 overflow rank1 inactive col");
        assert_bits_eq(sh.d2[N - 1][0], 0.0, "d2 overflow rank1 inactive row");
        assert_bits_eq(sh.d2[N - 1][N - 1], 0.0, "d2 overflow rank1 inactive diag");

        // 100%-finite-input overflow sibling isolation: g2 * d1[N-1] overflows to +Inf,
        // routing to dual2_unary_slow, while clean lane 0 must still canonicalize -0.0 -> +0.0.
        let mut pow_in = Dual2::<N>::from_value(0.01);
        pow_in.d1[0] = -f64::from_bits(1);
        pow_in.d1[N - 1] = 1e308;
        let pow_out = pow_in.powf(1.5);
        let pow_ref1 = Dual2::<1> {
            val: 0.01,
            d1: [-f64::from_bits(1)],
            d2: [[0.0]],
        }
        .powf(1.5);
        assert_bits_eq(pow_out.val, pow_ref1.val, "d2 powf overflow val");
        assert_bits_eq(pow_out.d1[0], pow_ref1.d1[0], "d2 powf overflow d1[0]");
        assert_bits_eq(pow_out.d1[0], 0.0, "d2 powf overflow d1[0] +0.0");
        assert_bits_eq(
            pow_out.d2[0][0],
            pow_ref1.d2[0][0],
            "d2 powf overflow d2[0][0]",
        );
        assert_bits_eq(pow_out.d2[0][0], 0.0, "d2 powf overflow d2[0][0] +0.0");

        // Sibling NaN / Inf isolation for ATM ±0.0 unaries (g1 = -0.0 or g2 = -0.0),
        // deep-tail norm_cdf(40.0), and Dual2::mul underflowing signed zeros.
        for poison_lane in [0, N / 2, N - 1] {
            let clean_lane = if poison_lane == 0 { N - 1 } else { 0 };
            for poison in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
                for (name, val, d1_clean, d2_clean, f) in [
                    (
                        "cos(0.0)",
                        0.0_f64,
                        1.0_f64,
                        0.0_f64,
                        Real::cos as fn(Dual2<N>) -> Dual2<N>,
                    ),
                    ("cos(-0.0)", -0.0, 1.0, 0.0, Real::cos),
                    ("norm_pdf(0.0)", 0.0, 1.0, 0.0, Real::norm_pdf),
                    ("norm_pdf(-0.0)", -0.0, 1.0, 0.0, Real::norm_pdf),
                    ("cosh(-0.0)", -0.0, 1.0, 0.0, Real::cosh),
                    ("norm_cdf(0.0)", 0.0, 1.0, -1.0, Real::norm_cdf),
                    ("norm_cdf(40.0)", 40.0, 1.0, -1.0, Real::norm_cdf),
                ] {
                    let mut clean = Dual2::<N>::from_value(val);
                    clean.d1[clean_lane] = d1_clean;
                    clean.d2[clean_lane][clean_lane] = d2_clean;
                    let mut poisoned = clean;
                    poisoned.d1[poison_lane] = poison;

                    let got_clean = f(clean);
                    let got_poison = f(poisoned);
                    assert_bits_eq(got_poison.val, got_clean.val, name);
                    for i in 0..N {
                        if i == poison_lane {
                            continue;
                        }
                        assert_bits_eq(got_poison.d1[i], got_clean.d1[i], name);
                        for j in 0..N {
                            if j == poison_lane {
                                continue;
                            }
                            assert_bits_eq(got_poison.d2[i][j], got_clean.d2[i][j], name);
                        }
                    }
                }

                // Dual2::mul sibling poisoning: stress both d1 (-0.0 + -0.0) and
                // d2 (-0.0 + -0.0 + -0.0 + -0.0) signed-zero canonicalization.
                for b_d1_clean in [1e-200_f64, -1e-200] {
                    let mut a = Dual2::<N>::from_value(-1e-200);
                    a.d1[clean_lane] = 1e-200;
                    a.d2[clean_lane][clean_lane] = 1e-200;
                    let mut b_clean = Dual2::<N>::from_value(-1e-200);
                    b_clean.d1[clean_lane] = b_d1_clean;
                    b_clean.d2[clean_lane][clean_lane] = 1e-200;
                    let mut b_poison = b_clean;
                    b_poison.d1[poison_lane] = poison;

                    let prod_clean = a * b_clean;
                    let prod_poison = a * b_poison;
                    assert_bits_eq(prod_poison.val, prod_clean.val, "d2 mul poison val");
                    assert_bits_eq(
                        prod_poison.d1[clean_lane],
                        0.0,
                        "d2 mul poison clean d1 +0.0",
                    );
                    assert_bits_eq(
                        prod_poison.d2[clean_lane][clean_lane],
                        0.0,
                        "d2 mul poison clean d2 +0.0",
                    );
                    for i in 0..N {
                        if i == poison_lane {
                            continue;
                        }
                        assert_bits_eq(prod_poison.d1[i], prod_clean.d1[i], "d2 mul poison d1");
                        for j in 0..N {
                            if j == poison_lane {
                                continue;
                            }
                            assert_bits_eq(
                                prod_poison.d2[i][j],
                                prod_clean.d2[i][j],
                                "d2 mul poison d2",
                            );
                        }
                    }
                }
            }
        }
    }

    // Edge cases: NaN/Inf in Dual2 mul, mul_f64, and unary match scalar reference bit-for-bit.
    for (idx, &av) in edge_vals.iter().enumerate() {
        let a = make(av, &edge_vals, idx * 2);
        let b = make(
            edge_vals[(idx * 3 + 1) % edge_vals.len()],
            &edge_vals,
            idx * 5,
        );
        let prod = a * b;
        let prod_ref = scalar_ref_dual2_mul(a, b);
        assert_dual2_bits_eq(prod, prod_ref, "d2 edge mul");

        let s = b.val;
        let mul_s = a * s;
        let s_mul = s * a;
        assert_bits_eq(mul_s.val, a.val * s, "d2 edge mul_f64.val");
        assert_bits_eq(s_mul.val, a.val * s, "d2 edge f64_mul.val");
        for i in 0..N {
            assert_bits_eq(
                mul_s.d1[i],
                scalar_ref_mul_scalar_lane(a.d1[i], s),
                "d2 edge mul_f64.d1",
            );
            assert_bits_eq(s_mul.d1[i], mul_s.d1[i], "d2 edge f64_mul.d1");
            for j in 0..N {
                assert_bits_eq(
                    mul_s.d2[i][j],
                    scalar_ref_mul_scalar_lane(a.d2[i][j], s),
                    "d2 edge mul_f64.d2",
                );
                assert_bits_eq(s_mul.d2[i][j], mul_s.d2[i][j], "d2 edge f64_mul.d2");
            }
        }

        assert_eq!(
            a.all_lanes_finite(),
            a.val.is_finite()
                && a.d1
                    .iter()
                    .chain(a.d2.iter().flatten())
                    .all(|v| v.is_finite())
        );
        assert_eq!(
            a.has_nonzero_derivative_lanes(),
            a.d1.iter().chain(a.d2.iter().flatten()).any(|&v| v != 0.0)
        );
    }
}

#[test]
fn dual2_simd_parity_across_dimensions() {
    check_dual2_parity::<0>();
    check_dual2_parity::<1>();
    check_dual2_parity::<2>();
    check_dual2_parity::<3>();
    check_dual2_parity::<4>();
    check_dual2_parity::<5>();
    check_dual2_parity::<6>();
    check_dual2_parity::<8>();
}

#[test]
fn dual2_pow_sibling_overflow_isolation_and_signed_zero_canonicalization() {
    // 100%-finite inputs where lane 1 overflows d2[1][1] must not corrupt clean lane 0.
    let x = Dual2::<2> {
        val: 1e-200,
        d1: [1.0, 1e200],
        d2: [[0.0; 2]; 2],
    };
    let p = Dual2::<2> {
        val: 2.0,
        d1: [0.0, 1e200],
        d2: [[0.0; 2]; 2],
    };
    let got = x.pow(p);
    let ref1 = Dual2::<1> {
        val: 1e-200,
        d1: [1.0],
        d2: [[0.0]],
    }
    .pow(Dual2::<1>::from_value(2.0));
    assert_bits_eq(got.val, ref1.val, "d2 pow sibling val");
    assert_bits_eq(got.d1[0], ref1.d1[0], "d2 pow sibling d1[0]");
    assert_bits_eq(got.d2[0][0], ref1.d2[0][0], "d2 pow sibling d2[0][0]");
    assert_bits_eq(got.d2[0][0], 2.0, "d2 pow sibling exact d2[0][0]");

    // Underflowing primal g = (1e-200)^2 = 0.0 canonicalizes fp = 0.0 (not -0.0) and d1/d2 to +0.0.
    let z = Dual2::<1> {
        val: 1e-200,
        d1: [0.0],
        d2: [[0.0]],
    }
    .pow(Dual2::<1>::variable(2.0, 0));
    assert_bits_eq(z.val, 0.0, "d2 pow underflow val");
    assert_bits_eq(z.d1[0], 0.0, "d2 pow underflow d1 +0.0");
    assert_bits_eq(z.d2[0][0], 0.0, "d2 pow underflow d2 +0.0");

    // Genuine overflow in an active entry still gets rescued via (p * ln(x)).exp().
    let x_big = Dual2::<2> {
        val: 1e50,
        d1: [1e-250, 0.0],
        d2: [[0.0; 2]; 2],
    };
    let p_big = Dual2::<2> {
        val: 7.0,
        d1: [0.0, 1e-250],
        d2: [[0.0; 2]; 2],
    };
    let rescued = x_big.pow(p_big);
    assert!(rescued.d1[0].is_finite() && rescued.d1[0] > 0.0);
    assert!(rescued.d1[1].is_finite() && rescued.d1[1] > 0.0);
    assert!((rescued.d1[0] / 7e50 - 1.0).abs() < 1e-12);
    let expected_d1_1 = 1e100 * (1e50_f64).ln();
    assert!((rescued.d1[1] / expected_d1_1 - 1.0).abs() < 1e-12);
}

#[test]
fn dual_exp_and_exp_m1_extreme_negative_nan_lane_consistency() {
    for val in [f64::NEG_INFINITY, -1e150, -5000.0, -800.0, -500.0] {
        let x = Dual::<3> {
            val,
            d: [f64::NAN, 0.0, 1.0],
        };
        let e = x.exp();
        let em1 = x.exp_m1();
        assert!(e.d[0].is_nan(), "exp must preserve NaN lane at val={val:e}");
        assert!(
            em1.d[0].is_nan(),
            "exp_m1 must preserve NaN lane at val={val:e}"
        );
        assert_bits_eq(e.d[1], 0.0, "exp inactive lane");
        assert_bits_eq(em1.d[1], 0.0, "exp_m1 inactive lane");
        assert_bits_eq(e.d[2], em1.d[2], "exp vs exp_m1 finite lane");
    }

    // Non-finite primals (+Inf, -Inf, NaN) produce identical derivative lanes for exp and exp_m1.
    for val in [f64::NEG_INFINITY, f64::INFINITY, f64::NAN] {
        for seed in [
            0.0,
            -0.0,
            1.0,
            -2.5,
            f64::INFINITY,
            f64::NEG_INFINITY,
            f64::NAN,
        ] {
            let x = Dual::<1> { val, d: [seed] };
            let e = x.exp();
            let em1 = x.exp_m1();
            assert_bits_eq(e.d[0], em1.d[0], "exp vs exp_m1 nonfinite primal");
        }
    }
}

fn black_scholes_call<T: Real>(s: T, k: T, r: T, t: T, vol: T) -> T {
    let sqrt_t = t.sqrt();
    let v_sqrt_t = vol * sqrt_t;
    let d1 = ((s / k).ln() + (r + vol * vol * 0.5) * t) / v_sqrt_t;
    let d2 = d1 - v_sqrt_t;
    let df = (-r * t).exp();
    s * d1.norm_cdf() - k * df * d2.norm_cdf()
}

#[test]
fn black_scholes_dual_and_dual2_simd_match_scalar_reference() {
    let (s0, k0, r0, t0, v0) = (100.0, 102.0, 0.04, 1.5, 0.22);
    let price_f64 = black_scholes_call(s0, k0, r0, t0, v0);

    let d1_s = black_scholes_call(
        Dual::<1>::variable(s0, 0),
        Dual::from_value(k0),
        Dual::from_value(r0),
        Dual::from_value(t0),
        Dual::from_value(v0),
    );
    let d1_r = black_scholes_call(
        Dual::<1>::from_value(s0),
        Dual::from_value(k0),
        Dual::variable(r0, 0),
        Dual::from_value(t0),
        Dual::from_value(v0),
    );
    let d1_t = black_scholes_call(
        Dual::<1>::from_value(s0),
        Dual::from_value(k0),
        Dual::from_value(r0),
        Dual::variable(t0, 0),
        Dual::from_value(v0),
    );
    let d1_v = black_scholes_call(
        Dual::<1>::from_value(s0),
        Dual::from_value(k0),
        Dual::from_value(r0),
        Dual::from_value(t0),
        Dual::variable(v0, 0),
    );
    let expected = [d1_s.d[0], d1_r.d[0], d1_t.d[0], d1_v.d[0]];
    assert_bits_eq(d1_s.val, price_f64, "bs f64 vs dual1");

    fn check_bs_dual<const N: usize>(
        s0: f64,
        k0: f64,
        r0: f64,
        t0: f64,
        v0: f64,
        price_f64: f64,
        expected: [f64; 4],
    ) {
        let out = black_scholes_call(
            Dual::<N>::variable(s0, 0),
            Dual::from_value(k0),
            Dual::variable(r0, 1),
            Dual::variable(t0, 2),
            Dual::variable(v0, 3),
        );
        assert_bits_eq(out.val, price_f64, "bs dual<N>.val");
        for (k, &exp) in expected.iter().enumerate() {
            assert_bits_eq(out.d[k], exp, "bs dual<N>.d");
        }
        for &lane in out.d.iter().skip(4) {
            assert_bits_eq(lane, 0.0, "bs dual<N> inactive");
        }
    }

    check_bs_dual::<4>(s0, k0, r0, t0, v0, price_f64, expected);
    check_bs_dual::<5>(s0, k0, r0, t0, v0, price_f64, expected);
    check_bs_dual::<8>(s0, k0, r0, t0, v0, price_f64, expected);
    check_bs_dual::<32>(s0, k0, r0, t0, v0, price_f64, expected);

    let h4 = black_scholes_call(
        Dual2::<4>::variable(s0, 0),
        Dual2::from_value(k0),
        Dual2::variable(r0, 1),
        Dual2::variable(t0, 2),
        Dual2::variable(v0, 3),
    );
    assert_bits_eq(h4.val, price_f64, "bs dual2<4>.val");
    for (k, &exp) in expected.iter().enumerate() {
        assert!(
            (h4.d1[k] - exp).abs() <= 1e-13 * exp.abs().max(1.0),
            "bs dual2 d1[{k}]: got={} exp={exp}",
            h4.d1[k]
        );
    }
    // Check Hessian symmetry and central FD on gamma (d2P/dS^2) and vanna (d2P/dS dVol).
    for i in 0..4 {
        for j in 0..4 {
            assert!(
                (h4.d2[i][j] - h4.d2[j][i]).abs() <= 1e-12 * h4.d2[i][j].abs().max(1.0),
                "bs dual2 symmetry ({i},{j})"
            );
        }
    }
    let hs = 1e-3;
    let hv = 1e-5;
    let gamma_fd = (black_scholes_call(s0 + hs, k0, r0, t0, v0) - 2.0 * price_f64
        + black_scholes_call(s0 - hs, k0, r0, t0, v0))
        / (hs * hs);
    let vanna_fd = (black_scholes_call(s0 + hs, k0, r0, t0, v0 + hv)
        - black_scholes_call(s0 + hs, k0, r0, t0, v0 - hv)
        - black_scholes_call(s0 - hs, k0, r0, t0, v0 + hv)
        + black_scholes_call(s0 - hs, k0, r0, t0, v0 - hv))
        / (4.0 * hs * hv);
    assert!((h4.d2[0][0] - gamma_fd).abs() < 1e-7);
    assert!((h4.d2[0][3] - vanna_fd).abs() < 1e-6);
}
