#![feature(portable_simd)]

use core::simd::Simd;
use ql_ad::*;

// Hidden Vec moves rely on a bounded process-wide quarantine. Keep the
// deliberate eviction loops out of those handoffs, including across tests.
static TAPE_QUARANTINE: std::sync::RwLock<()> = std::sync::RwLock::new(());

#[test]
fn arena_tape_four_field_literal_moves_and_borrowed_scalars() {
    let t = ArenaTape {
        ops: Vec::new(),
        mark: 0,
        active: true,
        tape_id: 999_999,
    };
    let moved_ops: Vec<OpRecord<f64>> = t.clone().ops;
    let ArenaTape {
        ops,
        mark,
        active,
        tape_id,
    } = t;
    assert!(ops.is_empty() && moved_ops.is_empty() && active);
    assert_eq!((mark, tape_id), (0, 999_999));

    fn borrowed(value: &str) -> ArenaTape<&str> {
        let mut tape = ArenaTape::new();
        let x = tape.input(value);
        tape.set_mark();
        tape.record_unary(x, value, "");
        tape.rewind_to_mark();
        tape.record_binary(x, x, value, "", "");
        tape.truncate_to(1, 0);
        tape
    }
    let value = String::from("borrowed scalar");
    let mut tape = borrowed(&value);
    assert_eq!(tape.len(), 1);
    tape.clear();
    assert!(tape.is_empty());
}

#[test]
fn hessian_guard_drop_stop_and_clear_lifetimes() {
    let guard = TapeScope::guard_with_hessian();
    let x = TapeScope::with_active(|t| t.input(0.4));
    let dropped = {
        let _nested = TapeScope::guard_with_hessian();
        TapeScope::with_active(|t| {
            t.input(0.7);
            t.clone()
        })
    };
    assert!(dropped.hessian_enabled());
    assert_eq!(dropped.ops.len(), 1);
    let out = x * x;
    let mut tape = guard.stop().unwrap();
    assert_eq!(
        tape.value_grad_and_hessian(&out, &[x]),
        (out.val, vec![0.8], vec![vec![2.0]])
    );
    tape.clear();
    assert!(tape.is_empty() && !tape.hessian_enabled());
    assert_eq!(tape.mark(), 0);
    tape.enable_hessian();
    let y = tape.input(2.0);
    let out = tape.mul(y, y);
    assert_eq!(
        tape.value_grad_and_hessian(&out, &[y]),
        (4.0, vec![4.0], vec![vec![2.0]])
    );
    tape.clear();
}

#[test]
fn detached_hessian_buffers_retain_all_live_tapes_and_scopes() {
    let outer = TapeScope::guard_with_hessian();
    let x = TapeScope::with_active(|t| t.input(0.4));
    let suspended = TapeScope::with_active(|t| t.clone());
    let inner = TapeScope::guard_with_hessian();
    let y = TapeScope::with_active(|t| t.input(0.7));
    let detached = (0..260)
        .map(|i| match i % 3 {
            0 => {
                let mut tape = ArenaTape::new();
                tape.enable_hessian();
                tape
            }
            1 => TapeScope::guard_with_hessian().stop().unwrap(),
            _ => {
                let guard = TapeScope::guard_with_hessian();
                let tape = TapeScope::stop_recording().unwrap();
                drop(guard);
                tape
            }
        })
        .map(|mut tape| {
            let x = tape.input(2.0);
            let out = tape.mul(x, x);
            (tape, x, out)
        })
        .collect::<Vec<_>>();
    assert_eq!(
        detached
            .iter()
            .filter(|(t, _, _)| t.hessian_enabled())
            .count(),
        260
    );
    for (tape, x, out) in &detached {
        assert_eq!(
            tape.value_grad_and_hessian(out, &[*x]),
            (4.0, vec![4.0], vec![vec![2.0]])
        );
    }
    assert!(suspended.hessian_enabled());
    let out = y * y;
    let tape = inner.stop().unwrap();
    assert_eq!(tape.value_grad_and_hessian(&out, &[y]).2, [vec![2.0]]);
    let out = x * x;
    let tape = outer.stop().unwrap();
    assert_eq!(tape.value_grad_and_hessian(&out, &[x]).2, [vec![2.0]]);
}

#[test]
fn hessian_records_follow_public_truncation_and_ift_rollback() {
    let mut tape = ArenaTape::new();
    tape.enable_hessian();
    let x = tape.input(0.4);
    tape.exp(x);
    tape.ops.truncate(1);
    let y = tape.input(0.7);
    let out = tape.mul(x, y);
    assert_eq!(
        tape.value_grad_and_hessian(&out, &[x, y]).2,
        [vec![0.0, 1.0], vec![1.0, 0.0]]
    );
    tape.ops.truncate(2);
    let out = tape.exp(x);
    assert_eq!(
        tape.value_grad_and_hessian(&out, &[x, y]).2,
        [vec![x.val.exp(), 0.0], vec![0.0, 0.0]]
    );
    tape.ops.truncate(2);
    let out = tape.mul(x, y);
    assert_eq!(
        tape.value_grad_and_hessian(&out, &[x, y]).2,
        [vec![0.0, 1.0], vec![1.0, 0.0]]
    );
    tape.ops.truncate(2);
    assert_eq!(
        tape.value_grad_and_hessian(&x, &[x, y]).2,
        [vec![0.0; 2], vec![0.0; 2]]
    );
    tape.truncate_to(1, 0);
    assert_eq!((tape.len(), tape.mark()), (1, 0));
    tape.clear();

    let guard = TapeScope::guard_with_hessian();
    let p = TapeScope::with_active(|t| {
        let p = t.input(4.0);
        t.set_mark();
        p
    });
    assert!(
        try_ift_lift_1d(
            2.0,
            |_| (p * p) * f64::INFINITY,
            TapeVar::from_f64(4.0),
            2.0
        )
        .is_err()
    );
    assert_eq!(TapeScope::with_active(|t| (t.len(), t.mark())), (1, 1));
    let out = try_ift_lift_1d(2.0, |x| x * x - p, TapeVar::from_f64(4.0), 2.0).unwrap();
    assert_eq!(
        guard.stop().unwrap().value_grad_and_hessian(&out, &[p]),
        (2.0, vec![0.25], vec![vec![-0.03125]])
    );
}

#[test]
fn mul_add_matches_the_fused_primal_with_all_three_inputs_active() {
    for (x, y, z) in [(-1. / 3., 3., 1.), (f64::MAX, 2., -f64::MAX)] {
        let expected = x.mul_add(y, z);
        let a = Dual::<3>::variable(x, 0).mul_add(Dual::variable(y, 1), Dual::variable(z, 2));
        let b = Dual2::<3>::variable(x, 0).mul_add(Dual2::variable(y, 1), Dual2::variable(z, 2));
        let _guard = TapeScope::guard_with_hessian_capacity(5);
        let vars = TapeScope::with_active(|t| [x, y, z].map(|v| t.input(v)));
        let out = vars[0].mul_add(vars[1], vars[2]);
        let (_, grad, hess) = TapeScope::with_active(|t| t.value_grad_and_hessian(&out, &vars));
        assert_eq!([a.val, b.val, out.val], [expected; 3]);
        assert_eq!(a.d, [y, x, 1.]);
        assert_eq!(b.d1, a.d);
        assert_eq!(grad, a.d);
        assert_eq!(b.d2, [[0., 1., 0.], [1., 0., 0.], [0.; 3]]);
        assert_eq!(hess, b.d2);
    }
    let a = Dual2::<1>::variable(1., 0) * 1e308;
    let y = a.mul_add(Dual2::from_value(2.), -a);
    assert_eq!((y.val, y.d1[0]), (1e308, 1e308));
}

#[test]
fn elementary_tail_jets_remain_finite_after_primal_saturation() {
    let _guard = TapeScope::guard_with_hessian();
    for value in [-20., 18., 20., 100., 360.] {
        let x = Dual2::<1>::variable(value, 0);
        let t = TapeScope::with_active(|tape| tape.input(value));
        let out = t.tanh();
        let (_, g, h) = TapeScope::with_active(|tape| tape.value_grad_and_hessian(&out, &[t]));
        let e = (-value.abs()).exp();
        let slope = (2. * e / (1. + e * e)).powi(2);
        let d = x.tanh();
        assert!((d.d1[0] - slope).abs() <= 5e-15 * slope + f64::from_bits(1));
        assert_eq!(d.d1, Dual::<1>::variable(value, 0).tanh().d);
        assert_eq!(g, d.d1);
        if value == 360. {
            // Round -2 tanh(x) sech²(x) independently. At 360 the exact
            // curvature rounds to an odd multiple of the smallest subnormal.
            assert_eq!(d.d2[0][0], -f64::from_bits(329_062_474_921));
        } else {
            assert_eq!(d.d2[0][0], -2. * d.val * d.d1[0]);
        }
        assert_eq!(h, d.d2);
    }
    for value in [1e200, -f64::MAX, f64::MAX] {
        let x = Dual2::<1>::variable(value, 0);
        let t = TapeScope::with_active(|tape| tape.input(value));
        for (f, out) in [
            (x.norm_pdf(), t.norm_pdf()),
            (x.erf(), t.erf()),
            (x.erfc(), t.erfc()),
        ] {
            let (_, g, h) = TapeScope::with_active(|tape| tape.value_grad_and_hessian(&out, &[t]));
            assert_eq!((f.d1, f.d2), ([0.], [[0.]]));
            assert_eq!(g, f.d1);
            assert_eq!(h, f.d2);
        }
    }
}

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
fn scalar_checkpoint_masks_inactive_partials_like_a_full_sweep() {
    for seed in [f64::INFINITY, f64::NEG_INFINITY, f64::NAN] {
        let mut tape = ArenaTape::new();
        let x = tape.input(2.);
        let y = tape.input(3.);
        let left = tape.record_binary(x, y, 0., 0., 1.);
        let right = tape.record_binary(y, x, 0., 1., 0.);
        tape.set_mark();
        let both = tape.record_binary(left, right, 0., seed, seed);
        let output = tape.record_binary(x, both, 0., 3., 1.);
        let full = tape.gradient_from(output);
        let mut split = vec![0.; tape.len()];
        split[output.idx as usize] = 1.;
        tape.propagate_to_mark(&mut split);
        tape.propagate_mark_to_start(&mut split);
        assert_eq!(full.gradient(x), 3.);
        assert_eq!(split[x.idx as usize], full.gradient(x));
        if seed.is_nan() {
            assert!(split[y.idx as usize].is_nan());
        } else {
            assert_eq!(split[y.idx as usize], seed);
        }
    }
}

#[test]
fn unused_jet_does_not_change_the_requested_output_or_its_rounding() {
    let measure = |at| {
        let guard = TapeScope::guard_with_hessian();
        let x = TapeScope::with_active(|tx| tx.input(0.5));
        let extra = || sum_products(&[(ScaledJetCoeff::from_f64(0.7), [x, x])]);
        if at == 1 {
            let _ = extra();
        }
        let mut y = x;
        for _ in 0..50 {
            y = y * 0.99999997 + 1e-8;
        }
        if at == 2 {
            let _ = extra();
        }
        let out = y * y;
        if at == 3 {
            let _ = extra();
        }
        let mut tape = guard.stop().unwrap();
        let g = tape.gradient_from(out).gradient(x);
        let (_, v, h) = tape.value_grad_and_hessian(&out, &[x]);
        let mut bars = vec![0.; tape.len()];
        bars[out.idx as usize] = 1.;
        tape.propagate_range(&mut bars, tape.len(), 0);
        assert_eq!(g, v[0]);
        assert_eq!(g, bars[x.idx as usize]);
        tape.clear();
        (g, h[0][0])
    };
    let plain = measure(0);
    for insertion in 1..=3 {
        assert_eq!(measure(insertion), plain);
    }
}

#[test]
fn only_a_live_scaled_product_requests_exact_contraction() {
    // Ordinary tape edges preserve the recorded binary64 reduction order.
    // The local jet explicitly requests wide contraction through its parents.
    let guard = TapeScope::guard_with_hessian();
    let x = TapeScope::with_active(|tx| tx.input(0.5));
    let z = x * x;
    let plain = (z * 1e16 + z) - z * 1e16;
    let tagged = sum_products(&[(ScaledJetCoeff::from_f64(1.), [plain])]);
    let mut tape = guard.stop().unwrap();
    for (out, expected) in [(plain, 0.), (tagged, 1.)] {
        assert_eq!(tape.gradient_from(out).gradient(x), expected);
        let (_, v, h) = tape.value_grad_and_hessian(&out, &[x]);
        assert_eq!((v[0], h[0][0]), (expected, 2. * expected));
        let mut bars = vec![0.; tape.len()];
        bars[out.idx as usize] = 1.;
        tape.propagate_range(&mut bars, tape.len(), 0);
        assert_eq!(bars[x.idx as usize], expected);
    }
    tape.clear();
}

#[test]
fn generic_tape_propagates_dual_weights_with_zero_primal() {
    fn propagate<T: Real>(weight: T) -> T {
        let mut tape = ArenaTape::new();
        let x = tape.input(T::one());
        let y = tape.record_unary(x, T::one(), T::from_f64(3.));
        tape.set_mark();
        let out = tape.record_unary(y, T::zero(), weight);
        let mut adjoints = vec![T::zero(); tape.len()];
        adjoints[out.idx as usize] = T::one();
        tape.propagate_to_mark(&mut adjoints);
        tape.propagate_mark_to_start(&mut adjoints);
        adjoints[0]
    }
    assert_eq!(propagate(Dual::<1>::variable(0., 0)).d, [3.]);
    assert_eq!(propagate(Jet1::<f64>::variable(0.)).dv, 3.);
    let slope = Dual2::<1>::variable(0., 0);
    assert_eq!(propagate(slope).d1, [3.]);
    assert_eq!(propagate(slope * slope).d2, [[6.]]);
    let (_, gradient) = TapeScope::value_and_gradient(&[0.], |v| propagate(v[0]));
    assert_eq!(gradient, [3.]);
}

#[test]
fn repeated_parents_do_not_erase_an_existing_adjoint() {
    let guard = TapeScope::guard_with_hessian();
    let (x, y) = TapeScope::with_active(|t| (t.input(0.1), t.input(0.1)));
    let same = x;
    let out = x + (x - same) * 1e17;
    let different = x - y;
    let tape = guard.stop().unwrap();
    assert_eq!(tape.gradient_from(different).gradient(y), -1.);
    assert_eq!(tape.gradient_from(out).gradient(x), 1.);
    assert_eq!(
        tape.value_grad_and_hessian(&out, &[x]),
        (0.1, vec![1.], vec![vec![0.]])
    );

    let mut t = ArenaTape::new();
    t.enable_hessian();
    let x = t.input(0.1);
    // d²/dx² of f(x,x) still includes both mixed partials.
    let z = t.record_binary_with_hessian(x, x, 0., 1e17, -1e17, [3., 2., -3.]);
    let out = t.add(x, z);
    assert_eq!(
        t.value_grad_and_hessian(&out, &[x]),
        (0.1, vec![1.], vec![vec![4.]])
    );
    let z = t.record_binary_with_hessian(x, x, 0., 0., 0., [1e17, 0., -1e17]);
    let square = t.mul(x, x);
    let out = t.add(square, z);
    assert_eq!(t.value_grad_and_hessian(&out, &[x]).2, [vec![2.]]);
}

#[test]
fn repeated_parent_combines_near_opposites_and_both_cross_partials() {
    let mut t = ArenaTape::new();
    t.enable_hessian();
    let x = t.input(0.);
    let y = t.input(0.);
    let z = t.record_binary(x, x, 0., 1e17 + 16., -1e17);
    let out = t.add(x, z);
    assert_eq!(t.gradient_from(out).gradient(x), 17.);
    assert_eq!(t.value_grad_and_hessian(&out, &[x]).1, [17.]);

    // d²/dx² of f(x,x) is ll + 2lr + rr. Large opposite pieces
    // must cancel before either touches the curvature of x².
    for (partials, expected) in [
        ([2e17, -1e17, 0.], 2.),
        ([0., -1e17, 2e17], 2.),
        ([2e17 + 32., -1e17, 0.], 34.),
        ([f64::MAX, -f64::MAX, f64::MAX], 2.),
    ] {
        let z = t.record_binary_with_hessian(x, x, 0., 0., 0., partials);
        let square = t.mul(x, x);
        let out = t.add(square, z);
        assert_eq!(t.value_grad_and_hessian(&out, &[x]).2, [vec![expected]]);
    }
    // A genuinely out-of-range local sum can become representable downstream.
    let m = f64::MAX;
    let z = t.record_binary_with_hessian(x, x, 0., m, m, [m, m, m]);
    let out = t.record_unary(z, 0., 0.125);
    let (_, g, h) = t.value_grad_and_hessian(&out, &[x]);
    assert_eq!(g, [m * 0.25]);
    assert_eq!(h, [vec![m * 0.5]]);
    let z = t.record_binary_with_hessian(x, y, 0., 1e17 + 16., -1e17, [2e17, -1e17, 0.]);
    let (_, g, h) = t.value_grad_and_hessian(&z, &[x, y]);
    assert_eq!(g, [1e17 + 16., -1e17]);
    assert_eq!(h, [vec![2e17, -1e17], vec![-1e17, 0.]]);
    t.clear();
}

#[test]
fn repeated_parents_preserve_partial_cancellation_in_each_lane() {
    let mut t = ArenaTape::<F64x8>::new();
    let x = t.input_splat(1.);
    let one = F64x8::splat(1.);
    let a = F64x8::from_array([1e17 + 16., -1e17 - 16., 1e17, 0., 3., 1., -1., 1e17 + 32.]);
    let b = F64x8::from_array([-1e17, 1e17, -1e17, 1., 2., -3., 1., -1e17]);
    let z = t.record_binary(x.0, x.0, F64x8::splat(0.), a, b);
    let out = t.record_binary(x.0, z, one, one, one);
    assert_eq!(t.gradient_from(out).gradient(x), one + (a + b));

    let mut t = ArenaTape::new();
    let c = Dual2::<1>::from_value;
    let x = t.input(c(1.));
    let risk = Dual2::variable(0., 0);
    let basis = c(1.) + risk + risk * risk;
    let z = t.record_binary(x, x, c(0.), basis * (1e17 + 16.), basis * (-1e17));
    let out = t.record_binary(x, z, x.val, basis, c(1.));
    let mut adjoints = vec![c(0.); t.len()];
    adjoints[out.idx as usize] = c(1.);
    t.propagate_range(&mut adjoints, t.len(), 0);
    assert_eq!(adjoints[x.idx as usize].into_parts(), (17., [17.], [[34.]]));
}

#[test]
fn opposite_primal_weights_keep_the_uncancelled_forward_lanes() {
    let mut tape = ArenaTape::new();
    let c = Dual2::<1>::from_value;
    let x = tape.input(c(1.));
    let seed = Dual2::variable(0., 0);
    let z = tape.record_binary(x, x, c(0.), seed + 1e17, seed * seed - 1e17);
    tape.set_mark();
    let out = tape.record_binary(x, z, x.val, c(1.), c(1.));
    let mut adjoints = vec![c(0.); tape.len()];
    adjoints[out.idx as usize] = c(1.);
    tape.propagate_to_mark(&mut adjoints);
    tape.propagate_mark_to_start(&mut adjoints);
    assert_eq!(adjoints[x.idx as usize].into_parts(), (1., [1.], [[2.]]));
}

#[test]
fn a_rewound_parent_cannot_create_a_cycle_or_forward_reference() {
    use std::panic::catch_unwind;
    let _guard = TapeScope::guard_with_hessian_capacity(16);
    let x = TapeScope::with_active(|t| t.input(1.5));
    TapeScope::set_mark();
    let first = x + 1.;
    let second = first * x;
    TapeScope::rewind_to_mark();
    assert!(catch_unwind(|| x * first).is_err());
    assert!(catch_unwind(|| x.mul_add(x, first)).is_err());
    assert!(catch_unwind(|| second.exp()).is_err());
    assert!(catch_unwind(|| TapeVar::lift_jet2(&[second], 0., &Jet2Term::zero())).is_err());
    let c = ScaledJetCoeff::from_f64(1.);
    assert!(catch_unwind(|| sum_products(&[(c, [x]), (c, [second])])).is_err());
    let square = x * x;
    assert_eq!(square.idx, first.idx);
    assert!(catch_unwind(|| second + square).is_err());
    let cube = square * x;
    assert_eq!(cube.idx, second.idx);
    let (_, g, h) = TapeScope::with_active(|t| t.value_grad_and_hessian(&cube, &[x]));
    assert_eq!((g[0], h[0][0]), (6.75, 9.));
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
fn simd_exp_matches_scalar_including_extreme_ranges() {
    let check = |xs: [f64; 4]| {
        let ys = SimdReal::exp(Simd::from_array(xs)).to_array();
        for (x, y) in xs.into_iter().zip(ys) {
            let expected = x.exp();
            let dual = Dual::<1>::variable(x, 0).exp();
            for actual in [y, dual.val, dual.d[0]] {
                if expected.is_nan() {
                    assert!(actual.is_nan());
                } else if expected.is_infinite() || expected == 0.0 {
                    assert_eq!(actual, expected, "x={x}");
                } else {
                    assert!(actual > 0.0 && actual.is_finite(), "x={x}, exp={actual}");
                    assert!(
                        actual.to_bits().abs_diff(expected.to_bits()) <= 2,
                        "x={x}, exp={actual:e}, expected={expected:e}"
                    );
                }
            }
        }
    };
    let upper = f64::MAX.ln();
    let lower = -745.1332191019412_f64;
    for xs in [
        [-2.0, -0.1, 1.0, 5.0],
        [709.0, 709.5, upper.next_down(), upper],
        [upper.next_up(), 710.0, f64::MAX, f64::INFINITY],
        [-708.4, -710.0, -740.0, -745.0],
        [lower.next_up(), lower, lower.next_down(), -745.2],
        [-746.0, -f64::MAX, f64::NEG_INFINITY, f64::NAN],
    ] {
        check(xs);
    }
    for i in 0..=2048 {
        let u = i as f64 / 2048.0;
        check([
            709.0 + (upper - 709.0) * u,
            -745.0 + (745.0 - 708.4) * u,
            -2.0 + 7.0 * u,
            -746.0 - u,
        ]);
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
        assert!(t.has_nonzero_derivative_lanes());
        assert!((t * 0.0).has_nonzero_derivative_lanes());
        assert!(!TapeVar::from_f64(x).has_nonzero_derivative_lanes());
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
fn relative_change_has_no_mixed_scale_exposure_at_par() {
    // d/dy [(x*y - x)/x] = 1 for every nonzero x. At y=1 the
    // numerator is zero, but its cross term cancels the quotient term.
    for level in [(-0.3_f64).exp(), 0.1, 0.3, 1e-40, 1e40] {
        let guard = TapeScope::guard_with_hessian();
        let (x, y) = TapeScope::with_active(|t| (t.input(level), t.input(1.)));
        let relative = (x * y - x) / x;
        let (_, g, h) = guard
            .stop()
            .unwrap()
            .value_grad_and_hessian(&relative, &[x, y]);
        assert_eq!(g[0], 0.);
        assert!((g[1] - 1.).abs() <= 2. * f64::EPSILON);
        assert_eq!(h, [[0.; 2]; 2], "{level:e}");
    }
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
fn division_by_the_same_variable_has_exact_zero_risk() {
    for v in [
        0.95,
        0.1,
        1e-40,
        -1e-85,
        1e-200,
        f64::MAX,
        f64::from_bits(1),
    ] {
        let a = Dual2 {
            val: v,
            d1: [1., -0.5],
            d2: [[0., 0.2], [0.2, 1.]],
        };
        let b = a;
        let q = a / b;
        assert_eq!(q.val, 1.);
        assert_eq!(q.d1, [0.; 2]);
        assert_eq!(q.d2, [[0.; 2]; 2]);
        let g = TapeScope::guard_with_hessian();
        let x = TapeScope::with_active(|t| t.input(v));
        let y = x;
        let explicit = TapeScope::with_active(|t| t.div(x, y));
        let out = x / y;
        let mut tape = g.stop().unwrap();
        for value in [explicit, out] {
            assert_eq!(tape.gradient_from(value).gradient(x), 0.);
            assert_eq!(
                tape.value_grad_and_hessian(&value, &[x]),
                (1., vec![0.], vec![vec![0.]])
            );
        }
        tape.clear();
    }
    // Equal marks on independent inputs still carry both sensitivities.
    let guard = TapeScope::guard();
    let (a, b) = TapeScope::with_active(|t| (t.input(2.), t.input(2.)));
    let grad = TapeScope::gradient_from(a / b);
    assert_eq!((grad.gradient(a), grad.gradient(b)), (0.5, -0.5));
    drop(guard);
}

#[test]
fn quotient_safe_box_retains_legacy_derivative_bits_and_nonfinite_semantics() {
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
        assert_eq!(got.val.to_bits(), (a.val / b.val).to_bits());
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
        assert_eq!(q.val.to_bits(), (a.val / b.val).to_bits());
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
fn quotient_hessian_keeps_precision_when_the_reciprocal_cube_is_subnormal() {
    for v in [1.23456789e104, 1.23456789e107, -1.23456789e107] {
        let x = Dual2::<2>::variable(v, 0);
        let y = Dual2::variable(v, 1);
        let amount = 0.016 * v;
        // A x/(x+y) at x=y=v has Hxx=−A/(4v²), Hyy=−Hxx, Hxy=0.
        for q in [(x * amount) / (x + y), (x / (x + y)) * amount] {
            let h = 0.004 / v;
            assert!((q.d2[0][0] / h + 1.).abs() < 1e-14);
            assert!((q.d2[1][1] / h - 1.).abs() < 1e-14);
            assert!((q.d2[0][1] / h).abs() < 1e-14);
            assert_eq!(q.d2[0][1], q.d2[1][0]);
        }
    }
}

#[test]
fn quotient_mixed_curvature_can_survive_an_underflowed_gradient() {
    let b = Dual2 {
        val: 1.23456789e107,
        d1: [1e-160, 1e300],
        d2: [[0.; 2]; 2],
    };
    let q = 1. / b;
    let expected = 2. * (b.d1[0] / b.val) * (b.d1[1] / b.val) / b.val;
    assert_eq!(q.d1[0], 0.);
    assert!((q.d2[0][1] / expected - 1.).abs() < 1e-14);
    assert_eq!(q.d2[0][1], q.d2[1][0]);
}

#[test]
fn quotient_mixed_curvature_survives_cancelling_large_terms_in_both_orders() {
    let p = |n| 2_f64.powi(n);
    for k in [100, 400] {
        let a = Dual2 {
            val: 0.,
            d1: [p(200), p(-1000)],
            d2: [[0., p(200 + k)], [p(200 + k), 0.]],
        };
        let b = Dual2 {
            val: p(-k),
            d1: [1., 1.],
            d2: [[0.; 2]; 2],
        };
        // a_xy/b cancels a_x/b², leaving only −a_y/b².
        let q = a / b;
        assert_eq!(q.d2[0][1], -p(-1000 + 2 * k));
        assert_eq!(q.d2[1][0], q.d2[0][1]);
    }
}

#[test]
fn quotient_extreme_proportional_moves_retain_the_residual() {
    let a = 1e100_f64;
    for b in [3e99, -3e99] {
        for da in [a, a.next_down(), a.next_up()] {
            // (a + da t) / (b + b t) has derivative (da−a)/b at zero.
            let first = Dual { val: a, d: [da] } / Dual { val: b, d: [b] };
            let jet = |val, slope| Dual2 {
                val,
                d1: [slope],
                d2: [[0.]],
            };
            let second = jet(a, da) / jet(b, b);
            let expected = (da - a) / b;
            for value in [first.d[0], second.d1[0], -0.5 * second.d2[0][0]] {
                assert!((value - expected).abs() <= 2e-15 * expected.abs());
            }
        }
    }
}

#[test]
fn quotient_underflowed_value_keeps_denominator_risk() {
    let first = 1e-300
        / Dual {
            val: 1e100,
            d: [1e300],
        };
    let second = 1e-300
        / Dual2 {
            val: 1e100,
            d1: [1e300],
            d2: [[0.]],
        };
    assert_eq!((first.val, second.val), (0., 0.));
    for derivative in [first.d[0], second.d1[0]] {
        assert!((derivative / -1e-200 - 1.).abs() < 1e-14);
    }
    assert!((second.d2[0][0] - 2.).abs() < 1e-14);
}

#[test]
fn quotient_subnormal_intermediate_keeps_full_precision_for_dual_jets() {
    // dA * B and A * dB are subnormal before dividing by B².
    let b = Dual {
        val: 1e-120,
        d: [0., 1e-200],
    };
    let q = Dual {
        val: b.val,
        d: [1e-200, 0.],
    } / b;
    for (got, expected) in q.d.into_iter().zip([1e-80, -1e-80]) {
        assert!((got / expected - 1.).abs() < 1e-14);
    }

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
fn implicit_system_recovers_unit_determinant_after_pivoting() {
    // det(A) = n² - (n-1)(n+1) = 1. The rounded LU factors alone
    // lose several decimal places of the inverse in both orientations.
    let n = 1_000.0;
    let system = IftSystemSensitivity::from_matrices(
        &[n, n - 1.0, n + 1.0, n],
        2,
        2,
        &[-1.0, 0.0, 0.0, -1.0],
        2,
    );
    let inverse = system.jacobian_dtheta_dq();
    let expected = [[n, 1.0 - n], [-1.0 - n, n]];
    for (i, unit) in [[1.0, 0.0], [0.0, 1.0]].iter().enumerate() {
        let jvp = system.jvp(unit);
        let vjp = system.vjp(unit);
        for j in 0..2 {
            let tol = n * 2.0 * f64::EPSILON;
            assert!((inverse[(i, j)] - expected[i][j]).abs() <= tol);
            assert!((jvp[j] - expected[j][i]).abs() <= tol);
            assert!((vjp[j] - expected[i][j]).abs() <= tol);
        }
    }

    // Singular systems retain the minimum-norm SVD solution.
    let singular = IftSystemSensitivity::from_matrices(&[1., 2., 2., 4.], 2, 2, &[-1., -2.], 1);
    let v = singular.jvp(&[1.]);
    assert!((v[0] - 0.2).abs() < 1e-14 && (v[1] - 0.4).abs() < 1e-14);
}

#[test]
fn implicit_system_products_cancel_before_rounding_overflowing_terms() {
    let s = 1e200;
    let a = IftSystemSensitivity::from_matrices(&[1., 0., 0., 1.], 2, 2, &[s, s, s, s], 2);
    assert_eq!(a.jvp(&[s, -s]), [0., 0.]);
    assert_eq!(a.vjp(&[s, -s]), [0., 0.]);
}

#[test]
fn implicit_products_can_fit_even_when_the_jacobian_does_not() {
    let s = 1e-310;
    let one = IftSystemSensitivity::from_matrices(&[s], 1, 1, &[1., s], 2);
    assert_eq!(one.jvp(&[s, 0.]), [-1.]);
    assert_eq!(one.jvp(&[0., 1.]), [-1.]);
    assert_eq!(one.vjp(&[s]), [-1., -s]);

    // Equal and opposite sensitivities cancel before division by s.
    for scale in [s, 1e-120, 1e120, 1e308] {
        let system = IftSystemSensitivity::from_matrices(
            &[0., scale, scale, 0.],
            2,
            2,
            &[1., 1., 1., 1.],
            2,
        );
        assert_eq!(system.jvp(&[1., -1.]), [0., 0.]);
        assert_eq!(system.vjp(&[1., -1.]), [0., 0.]);
        assert_eq!(system.jvp(&[scale, 0.]), [-1., -1.]);
        assert_eq!(system.vjp(&[scale, 0.]), [-1., -1.]);
    }

    // A small seed can underflow when multiplied by Jq or divided by
    // Jtheta alone. The scale of the composed map here is always one.
    for scale in [s, 1e-120, 1e120, 1e308] {
        let system = IftSystemSensitivity::from_matrices(&[scale], 1, 1, &[scale], 1);
        assert_eq!(system.jvp(&[1e-250]), [-1e-250]);
        assert_eq!(system.vjp(&[1e-250]), [-1e-250]);
    }

    // Both the row and parameter scales can be smaller than the
    // reciprocal range. A shared shift would erase the first component.
    let m = IftSystemSensitivity::from_matrices(&[1., s, 1., -s], 2, 2, &[s, -s], 1);
    assert_eq!(m.jvp(&[1e-250]), [0., -1e-250]);
    assert_eq!(m.vjp(&[0., 1.]), [-1.]);
    let a = [1., 0., 0., s];
    let m = IftSystemSensitivity::from_matrices(&a, 2, 2, &a, 2);
    assert_eq!(m.vjp(&[s, 1e308]), [-s, -1e308]);
    let m = IftSystemSensitivity::from_matrices(
        &[1., -1., -1., 0., 1., 0., 0., 0., 1.],
        3,
        3,
        &[-1., 0., 0., 0., -1., 0., 0., 0., -1.],
        3,
    );
    assert_eq!(m.jvp(&[s, 1e308, -1e308]), [s, 1e308, -1e308]);
}

#[test]
fn implicit_system_combines_extreme_row_and_column_units_before_rounding() {
    // J = diag(r) A diag(c). For a well-conditioned central matrix A,
    // A⁻¹ = [[40,−4],[−8,40]] / 49.
    for (r, c) in [
        (1e50, 1e200),
        (1e-50, 1e-200),
        (1e250, 1e50),
        (1e-200, 1e-100),
    ] {
        let rows = [r, 1. / r];
        let cols = [c, 1. / c];
        let j = [1.25 * r * c, 0.125 * r / c, 0.25 / r * c, 1.25 / r / c];
        let system = IftSystemSensitivity::from_matrices(&j, 2, 2, &[-1., 0., 0., -1.], 2);
        let matrix = system.jacobian_dtheta_dq();
        let (forward, reverse) = (system.jvp(&rows), system.vjp(&cols));
        for i in 0..2 {
            for j in 0..2 {
                let expected = [[40., -4.], [-8., 40.]][i][j] / 49.;
                assert!(
                    (matrix[(i, j)] * cols[i] * rows[j] - expected).abs() < 2e-14,
                    "{r:e}, {c:e}, {matrix:?}"
                );
            }
            assert!((forward[i] * cols[i] - [36., 32.][i] / 49.).abs() < 2e-14);
            assert!((reverse[i] * rows[i] - [32., 36.][i] / 49.).abs() < 2e-14);
        }
    }
}

#[test]
fn sparse_curve_chain_retains_all_three_independent_pillars() {
    // Each quote beyond the first touches two neighboring pillars.
    // Independent row and column maxima can leave the middle diagonal
    // arbitrarily small even though the dimensionless inverse is benign.
    for c in [1e30, 1e100, 1e250] {
        let system = IftSystemSensitivity::from_matrices(
            &[c, 0., 0., 0.5 * c, 1., 0., 0., 0.5, 1. / c],
            3,
            3,
            &[-1., 0., 0., 0., -1., 0., 0., 0., -1.],
            3,
        );
        let scale = [c, 1., 1. / c];
        let expected = [[1., 0., 0.], [-0.5, 1., 0.], [0.25, -0.5, 1.]];
        let jac = system.jacobian_dtheta_dq();
        let x = system.jvp(&[1.; 3]);
        let y = system.vjp(&scale);
        for i in 0..3 {
            for j in 0..3 {
                assert!(
                    (jac[(i, j)] * scale[i] - expected[i][j]).abs() < 5e-15,
                    "{c:e}, {jac:?}"
                );
            }
            assert!((x[i] * scale[i] - [1., 0.5, 0.75][i]).abs() < 5e-15);
            assert!((y[i] - [0.75, 0.5, 1.][i]).abs() < 5e-15);
        }
    }
}

#[test]
fn equilibrated_triangular_system_keeps_a_subnormal_coupling_in_both_directions() {
    // The second row can also be subtracted from the first without
    // scaling. In row units that coupling would round to zero.
    for (a, b) in [(1e200, 1e-200), (1e150, 1e-170), (1e300, 1e-300)] {
        let system =
            IftSystemSensitivity::from_matrices(&[a, b, 0., b], 2, 2, &[-1., 0., 0., -1.], 2);
        let jac = system.jacobian_dtheta_dq();
        let y = system.jvp(&[0., 1.]);
        let x = system.vjp(&[1., 0.]);
        for value in [jac[(0, 1)], y[0], x[1]] {
            assert!((value * a + 1.).abs() < 5e-15, "{a:e}, {b:e}, {value:e}");
        }
    }
    // The adjoint of the second equation underflows in isolation.
    let s =
        IftSystemSensitivity::from_matrices(&[1e100, 1e-300, 0., 1e100], 2, 2, &[0., -1e300], 1);
    assert!((s.vjp(&[1., 0.])[0] * 1e200 + 1.).abs() < 1e-14);
    assert!((s.jvp(&[1.])[0] * 1e200 + 1.).abs() < 1e-14);
}

#[test]
fn empty_implicit_system_retains_the_supplied_quote_dimension() {
    use nalgebra::DMatrix;
    for (n, m) in [(0, 0), (0, 3), (3, 0)] {
        let system = IftSystemSensitivity::new(DMatrix::identity(n, n), DMatrix::zeros(n, m));
        assert_eq!(system.jvp(&vec![1.; m]), vec![0.; n]);
        assert_eq!(system.vjp(&vec![1.; n]), vec![0.; m]);
        assert_eq!(system.jacobian_dtheta_dq().shape(), (n, m));
    }
}

#[test]
fn invalid_implicit_equations_do_not_publish_zero_risk() {
    for poison in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        let mut s = IftSystemSensitivity::from_matrices(&[1., 0., 0., 1.], 2, 2, &[-1., -1.], 1);
        s.j_theta[(1, 1)] = poison;
        assert!(s.jvp(&[1.]).iter().all(|v| v.is_nan()));
        assert!(s.vjp(&[1., 0.])[0].is_nan());
        assert!(s.jacobian_dtheta_dq().iter().all(|v| v.is_nan()));
        s.j_theta.fill(0.);
        assert!(s.vjp(&[1., poison])[0].is_nan());
        assert!(s.jvp(&[poison]).iter().all(|v| v.is_nan()));
        s.j_q[(0, 0)] = poison;
        assert!(s.jacobian_dtheta_dq().iter().all(|v| v.is_nan()));
    }
}

#[test]
fn cached_system_factors_follow_the_public_equations_after_a_change() {
    let mut system = IftSystemSensitivity::from_matrices(&[1., 0., 0., 1.], 2, 2, &[-1., -1.], 1);
    system.j_theta[(0, 0)] = 2.;
    assert_eq!(system.jvp(&[1.]), [0.5, 1.]);
    assert_eq!(system.vjp(&[1., 1.]), [1.5]);
    assert_eq!(system.jacobian_dtheta_dq().as_slice(), [0.5, 1.]);
    system.j_theta.fill(0.);
    assert_eq!(system.jvp(&[1.]), [0., 0.]);
    assert_eq!(system.vjp(&[1., 1.]), [0.]);
}

#[test]
fn implicit_direction_preserves_a_small_component_of_a_large_book() {
    use nalgebra::DMatrix;
    let a = DMatrix::from_row_slice(3, 3, &[1., 1., 1., 0., 1., 0., 0., 0., 1.]);
    let direct = IftSystemSensitivity::new(a.clone(), -DMatrix::identity(3, 3));
    let reverse = IftSystemSensitivity::new(a.transpose(), -DMatrix::identity(3, 3));
    for seed in [[1e20, 1e20, -1.], [1e20, -1., 1e20]] {
        assert_eq!(direct.jvp(&seed), [1., seed[1], seed[2]]);
        assert_eq!(reverse.vjp(&seed), [1., seed[1], seed[2]]);
    }

    let u = DMatrix::from_row_slice(1, 3, &[-1., -1., -1.]);
    let direct = IftSystemSensitivity::new(DMatrix::identity(1, 1), u.clone());
    let reverse = IftSystemSensitivity::new(DMatrix::identity(3, 3), u.transpose());
    let seed = [1e20, 1., -1e20];
    assert_eq!(direct.jvp(&seed), [1.]);
    assert_eq!(reverse.vjp(&seed), [1.]);
}

#[test]
fn jacobian_and_both_system_products_use_the_same_residual_units() {
    // Both rows of the first system are identical. Its least-norm
    // solution must not change when the residuals are re-denominated.
    for scale in [1., 1e-60, 1e-120, 1e-310, 1e120, 1e307] {
        for (a, expected) in [
            ([1., 1., 1., 1.], [-0.5, -0.5]),
            ([1., 2., 2., 3.], [1., -1.]),
        ] {
            let system = IftSystemSensitivity::from_matrices(
                &a.map(|x| x * scale),
                2,
                2,
                &[scale, scale],
                1,
            );
            let matrix = system.jacobian_dtheta_dq();
            let tangent = system.jvp(&[1.]);
            for i in 0..2 {
                let mut seed = [0.; 2];
                seed[i] = 1.;
                let adjoint = system.vjp(&seed)[0];
                for actual in [matrix[(i, 0)], tangent[i], adjoint] {
                    assert!(
                        (actual - expected[i]).abs() < 1e-13,
                        "scale={scale}, matrix={a:?}, actual={actual}, target={}",
                        expected[i]
                    );
                }
            }
        }
    }
}

#[test]
fn a_dependent_third_row_does_not_create_a_pivot_after_equilibration() {
    // Row three is the sum of rows one and two. For this rank-two A,
    // A⁺=(tr(AᵀA)I−AᵀA)Aᵀ divided by the sum of squared 2×2 minors.
    for (a, inverse, denominator) in [
        (
            [1., 2., 3., 4., 5., 7., 5., 7., 10.],
            [[-121., 92., -29.], [10., -5., 5.], [57., -39., 18.]],
            105.,
        ),
        (
            [7., -4., -4., -6., 4., -6., 1., 0., -10.],
            [
                [1072., -908., 164.],
                [-620., 592., -28.],
                [-490., -688., -1178.],
            ],
            17916.,
        ),
    ] {
        for scale in [1., 2_f64.powi(-740), 2_f64.powi(690)] {
            let system = IftSystemSensitivity::from_matrices(
                &a.map(|v| v * scale),
                3,
                3,
                &[-scale, 0., 0., 0., -scale, 0., 0., 0., -scale],
                3,
            );
            let jac = system.jacobian_dtheta_dq();
            for i in 0..3 {
                let mut seed = [0.; 3];
                seed[i] = 1.;
                let adj = system.vjp(&seed);
                let tangent = system.jvp(&seed);
                for j in 0..3 {
                    let expected = inverse[i][j] / denominator;
                    assert!((jac[(i, j)] - expected).abs() < 5e-14);
                    assert!((adj[j] - expected).abs() < 5e-14);
                    assert!((tangent[j] - inverse[j][i] / denominator).abs() < 5e-14);
                }
            }
        }
    }
}

#[test]
fn nearly_dependent_and_unequal_columns_still_have_full_rank() {
    for h in [2_f64.powi(-40), 2_f64.powi(-44)] {
        let system = IftSystemSensitivity::from_matrices(&[1., 1., 1., 1. + h], 2, 2, &[0., -h], 1);
        assert_eq!(system.jvp(&[1.]), [-1., 1.]);
        assert_eq!(system.vjp(&[0., 1.]), [1.]);
    }
    let h = 2_f64.powi(-750);
    let system = IftSystemSensitivity::from_matrices(&[1., h, 1., -h], 2, 2, &[-h, h], 1);
    assert_eq!(system.jvp(&[1.]), [0., 1.]);
    assert_eq!(system.vjp(&[0., 1.]), [1.]);
}

#[test]
fn checked_ift_keeps_curvature_across_residual_and_seed_units() {
    // At u=v=0, apply the lift to residual a(ku−h) and slope a(1+v).
    // For h != 0 the second Newton correction affects both mixed terms.
    for (a_bits, k_bits) in [(-600, -300), (600, 300), (-50, -500), (50, 500)] {
        let a = 2.0_f64.powi(a_bits);
        let k = 2.0_f64.powi(k_bits);
        for h in [0., 0.125] {
            let lift = |u: Dual2<2>, v: Dual2<2>| {
                try_ift_lift_1d(0., |_| (u * k - h) * a, (v + 1.) * a, a).unwrap()
            };
            let y = lift(Dual2::variable(0., 0), Dual2::variable(0., 1));
            let guard = TapeScope::guard_with_hessian();
            let [u, v] = TapeScope::with_active(|tx| [tx.input(0.), tx.input(0.)]);
            let out = try_ift_lift_1d(0., |_| (u * k - h) * a, (v + 1.) * a, a).unwrap();
            let mut tape = guard.stop().unwrap();
            let (value, g, hess) = tape.value_grad_and_hessian(&out, &[u, v]);
            let mixed = k * (1. - 3. * h);
            assert_eq!(y.val, h);
            assert_eq!(y.d1, [k * (h - 1.), h * (1.5 * h - 1.)]);
            assert_eq!(y.d2, [[-k * k, mixed], [mixed, 2. * h * (1. - 3. * h)]]);
            assert_eq!(
                (value, g, hess),
                (h, y.d1.to_vec(), y.d2.map(Vec::from).to_vec())
            );
            tape.clear();
        }
    }
}

#[test]
fn reverse_exponentials_retain_extreme_composed_derivatives() {
    for (x, seed) in [(-800.0_f64, 1e200), (720.0, 1e-200)] {
        let half = (0.5 * x).exp();
        let grad = (half * seed) * half;
        let hess = (half * seed).powi(2);
        let guard = TapeScope::guard_with_hessian();
        let z = TapeScope::with_active(|tx| tx.input(0.));
        let arg = z * seed + x;
        let values = [
            arg.exp(),
            arg.exp_m1(),
            TapeScope::with_active(|tx| tx.exp(arg)),
        ];
        let mut tape = guard.stop().unwrap();
        for (out, expected) in values.iter().zip([x.exp(), x.exp_m1(), x.exp()]) {
            let (price, g, h) = tape.value_grad_and_hessian(out, &[z]);
            assert_eq!(price, expected);
            assert!((g[0] / grad - 1.).abs() <= 2e-14);
            assert!((h[0][0] / hess - 1.).abs() <= 2e-14);
        }
        tape.clear();
    }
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

mod scaled_jet {
    use super::*;

    fn coeff(x: f64) -> ScaledJetCoeff {
        ScaledJetCoeff::from_f64(x)
    }

    fn assert_ulps(actual: f64, expected: f64) {
        assert!(actual.is_finite(), "{actual:?} != {expected:?}");
        if expected == 0.0 {
            assert_eq!(actual, 0.0);
        } else {
            assert_ne!(actual, 0.0, "lost {expected:?}");
            assert_eq!(actual.is_sign_negative(), expected.is_sign_negative());
            assert!(
                actual.to_bits().abs_diff(expected.to_bits()) <= 2,
                "{actual:?} != {expected:?} ({} ULP)",
                actual.to_bits().abs_diff(expected.to_bits())
            );
        }
    }

    fn inputs<T: Real>(z: [T; 3], case: usize) -> [T; 3] {
        match case {
            0 => [
                T::one(),
                (T::one() + z[1] + z[1] * z[1] * 0.25) * 1e-310,
                T::zero(),
            ],
            1 => [(T::one() + z[0]) * 1e300, T::from_f64(1e150), T::zero()],
            2 => [
                T::from_f64(1e150) + z[0],
                (T::one() + z[1]) * 1e150,
                T::zero(),
            ],
            3 => [z[0] * z[0] * 0.5, T::zero(), T::zero()],
            5 => [z[0] * z[0] * (9.0 / 16.0), T::zero(), T::zero()],
            4 => [
                T::from_f64(1e150) + z[2] * 0.25,
                T::from_f64(1e150) + z[2] * 0.25,
                T::from_f64(f64::from_bits(1)) + z[2] * 1.25,
            ],
            _ => unreachable!(),
        }
    }

    fn check(case: usize, terms: &[Jet2Term<3>], grad: [f64; 3], hess: [[f64; 3]; 3]) {
        let value = -0.0;
        assert_eq!(
            f64::lift_jet2_terms(&inputs([0.0; 3], case), value, terms).to_bits(),
            value.to_bits()
        );
        let d = Dual::<3>::lift_jet2_terms(
            &inputs(core::array::from_fn(|i| Dual::variable(0.0, i)), case),
            value,
            terms,
        );
        let dd = Dual2::<3>::lift_jet2_terms(
            &inputs(core::array::from_fn(|i| Dual2::variable(0.0, i)), case),
            value,
            terms,
        );
        let guard = TapeScope::guard_with_hessian();
        let z = TapeScope::with_active(|t| core::array::from_fn(|_| t.input(0.0)));
        let args = inputs(z, case);
        let len = TapeScope::with_active(|t| t.len());
        let out = TapeVar::lift_jet2_terms(&args, value, terms);
        assert_eq!(TapeScope::with_active(|t| t.len()), len + 1);
        let tape = guard.stop().unwrap();
        let reverse = tape.gradient_from(out);
        let (v, g, h) = tape.value_grad_and_hessian(&out, &z);
        for actual in [d.val, dd.val, out.val, v] {
            assert_eq!(actual.to_bits(), value.to_bits());
        }
        for i in 0..3 {
            for actual in [d.d[i], dd.d1[i], reverse.gradient(z[i]), g[i]] {
                assert_ulps(actual, grad[i]);
            }
            for j in 0..3 {
                assert_ulps(dd.d2[i][j], hess[i][j]);
                assert_ulps(h[i][j], hess[i][j]);
            }
        }
    }

    #[test]
    fn tiny_slope_square_and_huge_curvature() {
        let mut term = Jet2Term::zero();
        term.grad[1] = coeff(2e-3);
        term.hess[1][1] = coeff(2e307);
        let mut h = [[0.0; 3]; 3];
        h[1][1] = 3e-313; // Exactly 2.9999999999999816e-313 in binary64.
        check(0, &[term], [0.0, 2e-313, 0.0], h);
    }

    #[test]
    fn huge_slope_square_and_sub_float_partials() {
        let mut term = Jet2Term::zero();
        term.grad[0] = coeff(-2e-300);
        term.hess[0][0] =
            ScaledJetCoeff::from_dd_exp2(0.6727328292622585, -1.4556795837714008e-17, -1990); // 6e-600
        let mut h = [[0.0; 3]; 3];
        h[0][0] = 6.0;
        check(1, &[term], [-2.0, 0.0, 0.0], h);
        term.grad[0] =
            ScaledJetCoeff::from_dd_exp2(-0.8969771056830114, 1.940906111695201e-17, -1992); // -2e-600
        term.hess[0][0] =
            ScaledJetCoeff::from_dd_exp2(0.9010487711140995, -3.889598064006505e-17, -2987); // 6e-900
        h[0][0] = 6e-300;
        check(1, &[term], [-2e-300, 0.0, 0.0], h);
    }

    #[test]
    fn asymmetric_scale_mixed_partial() {
        let mut term = Jet2Term::zero();
        term.hess[0][1] =
            ScaledJetCoeff::from_dd_exp2(-0.5480415954755319, 2.8709026399604154e-17, -1495); // -5e-451
        term.hess[1][0] = term.hess[0][1];
        let mut h = [[0.0; 3]; 3];
        h[0][1] = -5e-301;
        h[1][0] = -5e-301;
        check(2, &[term], [0.0; 3], h);
    }

    #[test]
    fn subnormal_curvature_rounding_and_middle_limb() {
        for (c, expected) in [
            (
                ScaledJetCoeff::from_dd_exp2(0.6666666666666666, 4.486527147619578e-17, -1074),
                f64::from_bits(1),
            ),
            (
                ScaledJetCoeff::from_dd_exp2(0.8096090132292425, -2.8930828619113956e-17, -1075),
                0.0,
            ),
        ] {
            // Curvature-only seeds exercise gradient-times-upstream-curvature.
            let mut term = Jet2Term::zero();
            term.grad[0] = c;
            let mut h = [[0.0; 3]; 3];
            h[0][0] = expected;
            check(3, &[term], [0.0; 3], h);
        }
        for (c, expected) in [
            (coeff(1.0).scale_exp2(-1075), 0.0),
            (coeff(3.0).scale_exp2(-1075), f64::from_bits(2)),
        ] {
            let mut term = Jet2Term::zero();
            term.grad[0] = c;
            let mut h = [[0.0; 3]; 3];
            h[0][0] = expected;
            check(3, &[term], [0.0; 3], h);
        }
        let mut curvature = Jet2Term::zero();
        curvature.grad[0] =
            ScaledJetCoeff::from_dd_exp2(0.5925925925925926, 3.988024131217402e-17, -1074);
        let mut h = [[0.0; 3]; 3];
        h[0][0] = f64::from_bits(1);
        check(5, &[curvature], [0.0; 3], h); // 9/8 seed: true curvature 3.293770972274977e-324.
        let mut term = Jet2Term::zero();
        term.grad = [
            coeff(-2e-150),
            coeff(2e-150),
            coeff(4.940_656_458_412_465e-174),
        ];
        check(
            4,
            &[term],
            [0.0, 0.0, 6.175820573015582e-174],
            [[0.0; 3]; 3],
        );
    }

    #[test]
    fn additive_euler_cancellation_preserves_transient() {
        let mut stationary = Jet2Term::zero();
        stationary.grad = [coeff(-2e-150), coeff(2e-150), ScaledJetCoeff::ZERO];
        // Exact binary multiples make the stationary Euler identity exact.
        let base = coeff(2e-300);
        stationary.hess[0][0] = ScaledJetCoeff::from_dd_exp2(
            3.0 * base.hi,
            base.hi.mul_add(3.0, -3.0 * base.hi),
            base.exp2,
        );
        stationary.hess[0][1] = coeff(-4e-300);
        stationary.hess[1][0] = stationary.hess[0][1];
        stationary.hess[1][1] = coeff(2e-300);
        let mut transient = Jet2Term::zero();
        transient.grad = [coeff(4.5e-300), coeff(-3e-300), ScaledJetCoeff::ZERO];
        transient.hess[0][0] =
            ScaledJetCoeff::from_dd_exp2(-0.6165467949099733, -9.335708723888695e-18, -1490); // -18e-450
        transient.hess[0][1] =
            ScaledJetCoeff::from_dd_exp2(0.6165467949099733, 9.335708723888695e-18, -1491); // 9e-450
        transient.hess[1][0] = transient.hess[0][1];
        transient.hess[1][1] =
            ScaledJetCoeff::from_dd_exp2(-0.8220623932132978, -1.2447611631851593e-17, -1493); // -3e-450
        check(
            4,
            &[stationary, transient],
            [0.0, 0.0, 3.75e-301],
            [[0.0; 3]; 3],
        );
        check(
            4,
            &[transient, stationary],
            [0.0, 0.0, 3.75e-301],
            [[0.0; 3]; 3],
        );
    }

    #[test]
    fn single_op_inactive_nonfinite_and_rewind_clear() {
        assert_eq!(core::mem::size_of::<OpRecord<f64>>(), 24);
        assert_eq!(core::mem::size_of::<TapeVar<f64>>(), 16);
        for poison in [f64::INFINITY, f64::NAN] {
            let mut term = Jet2Term::zero();
            term.grad = [coeff(2.0), coeff(poison), coeff(poison)];
            term.hess = [
                [coeff(3.0), coeff(poison), coeff(poison)],
                [coeff(poison); 3],
                [coeff(poison); 3],
            ];
            let z = [Dual::<3>::variable(0.0, 0), Dual::zero(), Dual::zero()];
            let d = Dual::lift_jet2(&z, 7.0, &term);
            assert_eq!(d.d, [2.0, 0.0, 0.0]);
            let z = [Dual2::<3>::variable(0.0, 0), Dual2::zero(), Dual2::zero()];
            let d = Dual2::lift_jet2(&z, 7.0, &term);
            assert_eq!(d.d1, [2.0, 0.0, 0.0]);
            assert_eq!(d.d2, [[3.0, 0.0, 0.0], [0.0; 3], [0.0; 3]]);
            let guard = TapeScope::guard_with_hessian();
            let x = TapeScope::with_active(|t| {
                let x = t.input(0.0);
                t.set_mark();
                x
            });
            let args = [x, TapeVar::zero(), TapeVar::zero()];
            let out = TapeVar::lift_jet2(&args, 7.0, &term);
            TapeScope::with_active(|t| {
                assert_eq!(t.len(), 2);
                assert_eq!(t.gradient_from(out).gradient(x), 2.0);
                assert_eq!(
                    t.value_grad_and_hessian(&out, &args),
                    (
                        7.0,
                        vec![2.0, 0.0, 0.0],
                        vec![vec![3.0, 0.0, 0.0], vec![0.0; 3], vec![0.0; 3]]
                    )
                );
            });
            TapeScope::rewind_to_mark();
            let plain = x * x;
            TapeScope::with_active(|t| {
                assert_eq!(
                    t.value_grad_and_hessian(&plain, &[x]),
                    (0.0, vec![0.0], vec![vec![2.0]])
                );
                t.rewind_to_mark();
            });
            let out = TapeVar::lift_jet2(&args, 7.0, &term);
            let mut tape = guard.stop().unwrap();
            assert_eq!(tape.gradient_from(out).gradient(x), 2.0);
            tape.ops.truncate(1);
            let y = tape.input(4.0); // Reuse a removed jet index for an ordinary input.
            assert_eq!(tape.value_grad_and_hessian(&y, &[x, y]).1, [0.0, 1.0]);
            tape.clear();
            tape.enable_hessian();
            let x = tape.input(3.0);
            let out = tape.mul(x, x);
            assert_eq!(
                tape.value_grad_and_hessian(&out, &[x]),
                (9.0, vec![6.0], vec![vec![2.0]])
            );
            tape.clear();
        }
    }

    #[test]
    fn coefficient_extraction_rounds_once_at_normal_and_subnormal_boundaries() {
        let min = f64::MIN_POSITIVE;
        let tiny = f64::from_bits(1);
        for (hi, lo, exp2, expected) in [
            // Pre-rounding hi + lo, then scaling, gives MIN_POSITIVE.
            (1_f64.next_down(), -tiny, -1022, min.next_down()),
            (1_f64.next_down(), 0., -1022, min),
            (1_f64.next_up(), 0., -1022, min.next_up()),
            (f64::MAX, f64::MAX, -1, f64::MAX),
            (tiny, tiny, 1023, 2_f64.powi(-50)),
            (0.5, 0., i64::MAX, f64::INFINITY),
            (0.5, 0., i64::MIN, 0.),
        ] {
            for sign in [1., -1.] {
                let raw = ScaledJetCoeff {
                    hi: sign * hi,
                    lo: sign * lo,
                    exp2,
                };
                assert_eq!(
                    raw.to_f64().to_bits(),
                    (sign * expected).to_bits(),
                    "{raw:?}"
                );
            }
        }
        for (hi, lo) in [(-0., -0.), (0., -0.), (1., -1.)] {
            let raw = ScaledJetCoeff { hi, lo, exp2: 8 };
            assert_eq!(raw.to_f64().to_bits(), 0);
        }
        for (hi, exp2) in [(tiny, 1074), (-tiny, i64::MIN), (f64::MAX, i64::MAX)] {
            assert_eq!(
                ScaledJetCoeff::from_dd_exp2(hi, -0., exp2),
                coeff(hi).scale_exp2(exp2)
            );
        }
    }

    #[test]
    fn coefficient_normalization_and_ieee_rounding() {
        assert_eq!(ScaledJetCoeff::from_f64(-0.0), ScaledJetCoeff::ZERO);
        for x in [
            1.0,
            -1.0,
            f64::MAX,
            -f64::MAX,
            f64::MIN_POSITIVE,
            f64::from_bits(1),
            -f64::from_bits(1),
        ] {
            let c = coeff(x);
            assert!((0.5..1.0).contains(&c.hi.abs()));
            assert_eq!(c.to_f64().to_bits(), x.to_bits());
            assert_eq!((-c).to_f64().to_bits(), (-x).to_bits());
        }
        for (hi, lo, exponent, expected) in [
            (f64::MAX, f64::MAX, -1, f64::MAX),
            (f64::MAX, -f64::MAX, i64::MAX, 0.0),
            (f64::from_bits(1), f64::from_bits(1), 1073, 1.0),
            (f64::MAX, -f64::from_bits(f64::MAX.to_bits() - 1), -971, 1.0),
            (0.5, 0.0, -1074, 0.0),
            (0.75, 0.0, -1073, f64::from_bits(2)),
            (0.5, -libm::scalbn(1.0, -55), 1, 1.0),
            (
                0.5,
                -libm::scalbn(1.0, -54),
                1,
                f64::from_bits(1.0f64.to_bits() - 1),
            ),
            (0.5, -libm::scalbn(1.0, -54), -1021, f64::MIN_POSITIVE),
            (
                0.5,
                -libm::scalbn(1.0, -53),
                -1021,
                f64::from_bits(f64::MIN_POSITIVE.to_bits() - 1),
            ),
            (0.5, -libm::scalbn(1.0, -55), 1025, f64::INFINITY),
            (0.5, -libm::scalbn(1.0, -54), 1025, f64::MAX),
        ] {
            let c = ScaledJetCoeff::from_dd_exp2(hi, lo, exponent);
            if !c.is_zero() {
                assert!((0.5..1.0).contains(&c.hi.abs()));
                assert!(c.lo.abs() <= libm::scalbn(1.0, -54));
            }
            assert_eq!(
                c.to_f64(),
                expected,
                "{hi} + {lo}, exponent {exponent}: {c:?}"
            );
        }
        assert_eq!(coeff(1.0).scale_exp2(i64::MAX).exp2, i64::MAX);
        assert_eq!(
            coeff(1.0).scale_exp2(i64::MIN).scale_exp2(-1).exp2,
            i64::MIN
        );
        assert_eq!(
            ScaledJetCoeff::ZERO.scale_exp2(i64::MAX),
            ScaledJetCoeff::ZERO
        );
        assert_eq!(coeff(f64::INFINITY).scale_exp2(i64::MAX).exp2, 0);
        assert!(
            ScaledJetCoeff::from_dd_exp2(f64::INFINITY, f64::NEG_INFINITY, 9)
                .to_f64()
                .is_nan()
        );
    }

    #[test]
    fn exact_halfway_sticky_bits_binade_borrow_and_spill() {
        fn sum(coefficients: &[ScaledJetCoeff]) -> f64 {
            let terms = coefficients
                .iter()
                .map(|&c| Jet2Term {
                    grad: [c],
                    hess: [[ScaledJetCoeff::ZERO]],
                })
                .collect::<Vec<_>>();
            Dual::<1>::lift_jet2_terms(&[Dual::variable(0.0, 0)], 0.0, &terms).d[0]
        }
        for (head, half, expected_tie, above, below) in [
            (
                coeff(1.0),
                coeff(1.0).scale_exp2(-53),
                1.0,
                1.0f64.next_up(),
                1.0,
            ),
            (
                coeff(1.0f64.next_up()),
                coeff(1.0).scale_exp2(-53),
                1.0f64.next_up().next_up(),
                1.0f64.next_up().next_up(),
                1.0f64.next_up(),
            ),
            (
                coeff(1.0),
                coeff(-1.0).scale_exp2(-54),
                1.0,
                1.0,
                1.0f64.next_down(),
            ),
            (
                ScaledJetCoeff::ZERO,
                coeff(1.0).scale_exp2(-1075),
                0.0,
                f64::from_bits(1),
                0.0,
            ),
            (
                coeff(f64::from_bits(1)),
                coeff(1.0).scale_exp2(-1075),
                f64::from_bits(2),
                f64::from_bits(2),
                f64::from_bits(1),
            ),
            (
                coeff(f64::MAX),
                coeff(1.0).scale_exp2(970),
                f64::INFINITY,
                f64::INFINITY,
                f64::MAX,
            ),
        ] {
            assert_eq!(sum(&[head, half]), expected_tie);
            let sticky = coeff(1.0).scale_exp2(-10000);
            assert_eq!(sum(&[head, half, sticky]), above);
            assert_eq!(sum(&[head, half, -sticky]), below);
            assert_eq!(sum(&[-head, -half, -sticky]), -above);
        }
        // More than eight separated limbs must spill without dropping any, and
        // return to the inline representation after their large parts cancel.
        let limbs = (0..12)
            .map(|i| coeff(1.0).scale_exp2(i * 1000))
            .collect::<Vec<_>>();
        let mut terms = limbs.clone();
        terms.extend(limbs[1..].iter().rev().map(|&x| -x));
        assert_eq!(sum(&terms), 1.0);
        terms.push(-limbs[0]);
        assert_eq!(sum(&terms), 0.0);
    }

    #[test]
    fn asymmetric_upstream_curvature_and_exact_product_residuals() {
        let mut term = Jet2Term::<1>::zero();
        term.grad[0] = coeff(2.0);
        let input = Dual2::<3> {
            val: 0.0,
            d1: [0.0; 3],
            d2: [[0.0, 3.0, 0.0], [5.0, 0.0, 0.0], [0.0; 3]],
        };
        let out = Dual2::lift_jet2(&[input], 0.0, &term);
        assert_eq!(out.d2, [[0.0, 6.0, 0.0], [10.0, 0.0, 0.0], [0.0; 3]]);
        // (1+2^-52)(1-2^-52)-1 is entirely a TwoProd residual.
        let up = 1.0f64.next_up();
        let down = 1.0 - libm::scalbn(1.0, -52);
        term.grad[0] = coeff(up);
        let out = Dual::<1>::lift_jet2_terms(
            &[Dual {
                val: 0.0,
                d: [down],
            }],
            0.0,
            &[term],
        );
        assert_eq!(out.d[0], 1.0);
        let terms = [Jet2Term {
            grad: [coeff(up), coeff(-1.0)],
            hess: [[ScaledJetCoeff::ZERO; 2]; 2],
        }];
        let out = Dual::<1>::lift_jet2_terms(
            &[
                Dual {
                    val: 0.0,
                    d: [down],
                },
                Dual::variable(0.0, 0),
            ],
            0.0,
            &terms,
        );
        assert_eq!(out.d[0], -libm::scalbn(1.0, -104));
        let mut term = Jet2Term::<1>::zero();
        term.hess[0][0] = coeff(up);
        let d = Dual2::<1> {
            val: 0.0,
            d1: [down],
            d2: [[0.0]],
        };
        assert_ulps(Dual2::lift_jet2(&[d], 0.0, &term).d2[0][0], down);
    }

    #[test]
    fn chained_tape_keeps_wide_bar_dot_and_dbar() {
        let guard = TapeScope::guard_with_hessian();
        let x = TapeScope::with_active(|t| t.input(0.0));
        let tiny = Jet2Term {
            grad: [coeff(1.0).scale_exp2(-1500)],
            hess: [[ScaledJetCoeff::ZERO]],
        };
        let huge = Jet2Term {
            grad: [coeff(1.0).scale_exp2(1500)],
            hess: [[coeff(1.0).scale_exp2(3000)]],
        };
        let a = TapeVar::lift_jet2(&[x], 0.0, &tiny);
        let b = TapeVar::lift_jet2(&[a], 0.0, &huge);
        let out = b.exp();
        let tape = guard.stop().unwrap();
        assert_eq!(tape.gradient_from(out).gradient(x), 1.0);
        assert_eq!(
            tape.value_grad_and_hessian(&out, &[x]),
            (1.0, vec![1.0], vec![vec![2.0]])
        );

        // A regular nonlinear node also needs an unrounded bar * h_dot product.
        let guard = TapeScope::guard_with_hessian();
        let x = TapeScope::with_active(|t| t.input(0.0));
        let a = TapeVar::lift_jet2(&[x], 0.0, &tiny);
        let b = a.exp();
        let out = TapeVar::lift_jet2(&[b], 1.0, &huge);
        let tape = guard.stop().unwrap();
        assert_eq!(tape.gradient_from(out).gradient(x), 1.0);
        assert_eq!(
            tape.value_grad_and_hessian(&out, &[x]),
            (1.0, vec![1.0], vec![vec![1.0]])
        );
    }

    #[test]
    fn eight_argument_lifts_and_active_nonfinite_semantics() {
        let mut term = Jet2Term::<8>::zero();
        let args = core::array::from_fn(|i| Dual2::<3> {
            val: i as f64,
            d1: [1.0, 0.0, 0.0],
            d2: [[0.0; 3]; 3],
        });
        for (i, grad) in term.grad.iter_mut().enumerate() {
            *grad = coeff((i + 1) as f64);
        }
        for row in &mut term.hess {
            row.fill(coeff(1.0));
        }
        let expected = Dual2::lift_jet2(&args, 123.0, &term);
        assert_eq!(expected.d1, [36.0, 0.0, 0.0]);
        assert_eq!(expected.d2, [[64.0, 0.0, 0.0], [0.0; 3], [0.0; 3]]);
        let guard = TapeScope::guard_with_hessian();
        let x = TapeScope::with_active(|t| t.input(0.0));
        let args = core::array::from_fn(|i| x + i as f64);
        let out = TapeVar::lift_jet2(&args, 123.0, &term);
        let tape = guard.stop().unwrap();
        assert_eq!(
            tape.value_grad_and_hessian(&out, &[x]),
            (123.0, vec![36.0], vec![vec![64.0]])
        );
        for poison in [f64::INFINITY, f64::NEG_INFINITY, f64::NAN] {
            let term = Jet2Term {
                grad: [coeff(poison)],
                hess: [[coeff(poison)]],
            };
            let x = Dual2::<3> {
                val: 0.0,
                d1: [1e-300, 0.0, 0.0],
                d2: [[0.0; 3]; 3],
            };
            let out = Dual2::lift_jet2(&[x], 5.0, &term);
            if poison.is_nan() {
                assert!(out.d1[0].is_nan() && out.d2[0][0].is_nan());
            } else {
                assert_eq!((out.d1[0], out.d2[0][0]), (poison, poison));
            }
            assert_eq!(out.d1[1..], [0.0; 2]);
            assert_eq!(out.d2[1..], [[0.0; 3]; 2]);
            let constant = TapeVar::lift_jet2(&[TapeVar::zero()], -0.0, &term);
            assert_eq!(
                (constant.idx, constant.tape_id, constant.val.to_bits()),
                (CONST_IDX, 0, (-0.0f64).to_bits())
            );
        }
    }

    #[test]
    fn jet_recording_rejects_late_hessians_foreign_and_inactive_tapes() {
        let term = Jet2Term {
            grad: [coeff(2.0)],
            hess: [[coeff(3.0)]],
        };
        let guard = TapeScope::guard();
        let x = TapeScope::with_active(|t| t.input(1.0));
        let out = TapeVar::lift_jet2(&[x], 2.0, &term);
        let mut tape = guard.stop().unwrap();
        assert_eq!(tape.gradient_from(out).gradient(x), 2.0);
        assert!(
            std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| tape.enable_hessian()))
                .is_err()
        );
        assert!(std::panic::catch_unwind(|| TapeVar::lift_jet2(&[x], 0.0, &term)).is_err());
        let _guard = TapeScope::guard();
        assert!(std::panic::catch_unwind(|| TapeVar::lift_jet2(&[x], 0.0, &term)).is_err());
        tape.ops.truncate(1);
        assert_eq!(tape.gradient_from(x).gradient(x), 1.0);
        tape.enable_hessian();
        assert_eq!(tape.value_grad_and_hessian(&x, &[x]).2, [vec![0.0]]);
        tape.clear();
    }

    #[test]
    fn coefficient_low_and_slope_squares_never_underflow_early() {
        let term = Jet2Term::<2> {
            grad: [
                ScaledJetCoeff::from_dd_exp2(0.5, f64::from_bits(1), 2000),
                ScaledJetCoeff::from_dd_exp2(-0.5, 0.0, 2000),
            ],
            hess: [[ScaledJetCoeff::ZERO; 2]; 2],
        };
        let seed = Dual::<3> {
            val: 0.0,
            d: [f64::from_bits(1), 0.0, 0.0],
        };
        assert_eq!(
            Dual::lift_jet2(&[seed, seed], 0.0, &term).d,
            [libm::scalbn(1.0, -148), 0.0, 0.0]
        );
        for (slope, exponent, expected) in [
            (1e-233, 1500, 3.5074662110434035e-15),
            (8.6e222, -1500, 2.1086446896376034e-6),
        ] {
            let term = Jet2Term {
                grad: [ScaledJetCoeff::ZERO],
                hess: [[coeff(1.0).scale_exp2(exponent)]],
            };
            let seed = Dual2::<3> {
                val: 0.0,
                d1: [slope, 0.0, 0.0],
                d2: [[0.0; 3]; 3],
            };
            assert_ulps(Dual2::lift_jet2(&[seed], 0.0, &term).d2[0][0], expected);
            let guard = TapeScope::guard_with_hessian();
            let x = TapeScope::with_active(|t| t.input(0.0));
            let out = TapeVar::lift_jet2(&[x * slope], 0.0, &term);
            let tape = guard.stop().unwrap();
            assert_ulps(tape.value_grad_and_hessian(&out, &[x]).2[0][0], expected);
        }
    }
}

mod tape_metadata_regressions {
    use super::*;

    const SLOPE: f64 = 0.336_182_481_449_156_6;

    fn term(grad: f64, hess: f64) -> Jet2Term<1> {
        Jet2Term {
            grad: [ScaledJetCoeff::from_f64(grad)],
            hess: [[ScaledJetCoeff::from_f64(hess)]],
        }
    }

    fn cancelling_terms(grad: f64, hess: f64) -> [Jet2Term<1>; 3] {
        let huge = ScaledJetCoeff::from_f64(1.0).scale_exp2(1500);
        [
            Jet2Term {
                grad: [huge],
                hess: [[huge]],
            },
            term(grad, hess),
            Jet2Term {
                grad: [-huge],
                hess: [[-huge]],
            },
        ]
    }

    fn check_reverse(tape: &ArenaTape, out: TapeVar, x: TapeVar, expected: f64) {
        let gradient = tape.gradient_from(out);
        assert_eq!(gradient.gradient(x).to_bits(), expected.to_bits());
        let mut full = vec![0.0; tape.len()];
        full[out.idx as usize] = 1.0;
        tape.propagate_range(&mut full, usize::MAX, 0);
        assert_eq!(full, gradient.adjoints);
        let mut split = vec![0.0; tape.len()];
        split[out.idx as usize] = 1.0;
        tape.propagate_to_mark(&mut split);
        tape.propagate_mark_to_start(&mut split);
        assert_eq!(split, full);
    }

    fn recorded(hessian: bool) -> (ArenaTape, TapeVar, TapeVar) {
        let guard = if hessian {
            TapeScope::guard_with_hessian()
        } else {
            TapeScope::guard()
        };
        let x = TapeScope::with_active(|t| t.input(2.0));
        TapeScope::set_mark();
        let jet = TapeVar::lift_jet2_terms(&[x], 4.0, &cancelling_terms(4.0, 2.0));
        (guard.stop().unwrap(), x, jet)
    }

    #[test]
    fn long_tagged_gradient_matches_the_exact_recurrence_and_checkpoint() {
        let mut tape = ArenaTape::new();
        let x = tape.input(0.);
        tape.set_mark();
        let (mut prev, mut cur) = (x, x);
        for _ in 0..576 {
            let next = tape.record_binary(cur, prev, 0., 0.96875, -0.125);
            (prev, cur) = (cur, next);
        }
        let out = tape.record_jet2_terms(&[cur], 0., &[term(-1., 0.)]);
        // Evaluate p_n = (31 p_{n-1} - 4 p_{n-2})/32 with exact fractions.
        check_reverse(&tape, out, x, -9.704298792541561e-52);

        // A tiny positive tail breaks the midpoint tie upward. Both the
        // positive and negative derivative must round away from one.
        for sign in [1., -1.] {
            let midpoint = tape.record_binary(x, x, 0., 1., 2f64.powi(-53));
            let sum = tape.add(midpoint, cur);
            let out = tape.record_jet2_terms(&[sum], 0., &[term(sign, 0.)]);
            check_reverse(&tape, out, x, sign * 1f64.next_up());
        }
        tape.clear();
    }

    #[test]
    fn long_scaled_recurrence_recovers_mixed_curvature() {
        let mut tape = ArenaTape::new();
        tape.enable_hessian();
        let (x, y) = (tape.input(2.), tape.input(0.5));
        let mut value = tape.mul(x, y);
        for _ in 0..1024 {
            value = tape.record_unary_with_hessian(value, 1., 0.99927, 0.0071);
        }
        let out = tape.record_jet2_terms(&[value], 1., &[term(-1., 0.375)]);
        let (_, g, h) = tape.value_grad_and_hessian(&out, &[x, y]);
        // At the fixed point with slope a and curvature b the nth iterate
        // has slope a^n and curvature b*a^(n-1)*(1-a^n)/(1-a).
        // Apply the terminal jet, then the product rule, at 160 digits.
        assert_eq!(g, [-0.23670511378003892, -0.9468204551201557]);
        assert_eq!(
            h,
            [
                [-0.5855894248064154, -2.8157679267857394],
                [-2.8157679267857394, -9.369430796902646]
            ]
        );
        tape.clear();
    }

    fn check_square(tape: &ArenaTape, x: TapeVar, out: TapeVar, hessian: bool) {
        check_reverse(tape, out, x, 4.0);
        if hessian {
            assert_eq!(
                tape.value_grad_and_hessian(&out, &[x]),
                (4.0, vec![4.0], vec![vec![2.0]])
            );
        }
    }

    #[test]
    fn wide_hessian_preserves_requested_intermediates_and_repeated_rows() {
        let (mut tape, x, square) = recorded(true);
        let fourth = tape.mul(square, square);
        let _unused = tape.mul(fourth, x);
        let vars = [square, tape.constant(0.), x, square];
        // Differentiate (x² + shift)² at x = 2 and zero intermediate shift.
        let (value, g, h) = tape.value_grad_and_hessian(&fourth, &vars);
        assert_eq!(value, 16.);
        assert_eq!(g, [8., 0., 32., 8.]);
        assert_eq!(h[0], [2., 0., 8., 2.]);
        assert_eq!(h[1], [0.; 4]);
        assert_eq!(h[2], [8., 0., 48., 8.]);
        assert_eq!(h[3], h[0]);
    }

    #[test]
    fn checkpoint_single_jet_and_seeded_clamped_ranges() {
        let guard = TapeScope::guard();
        let x = TapeScope::with_active(|t| t.input(1.0));
        TapeScope::set_mark();
        let out = TapeVar::lift_jet2(&[x], 0.0, &term(SLOPE, 0.0));
        let mut tape = guard.stop().unwrap();
        check_reverse(&tape, out, x, SLOPE);
        assert_eq!(std::mem::size_of::<OpRecord<f64>>(), 24);
        assert_eq!(std::mem::align_of::<OpRecord<f64>>(), 8);
        assert_eq!(std::mem::size_of::<TapeVar<f64>>(), 16);
        assert_eq!(std::mem::align_of::<Dual<3>>(), 32);
        assert_eq!(std::mem::offset_of!(OpRecord<f64>, lhs), 0);
        assert_eq!(std::mem::offset_of!(OpRecord<f64>, rhs), 4);
        assert_eq!(std::mem::offset_of!(OpRecord<f64>, w_lhs), 8);
        assert_eq!(std::mem::offset_of!(OpRecord<f64>, w_rhs), 16);
        assert_eq!(tape, tape);
        assert!(tape.ops[out.idx as usize].w_lhs.is_finite());
        assert!(tape.ops[out.idx as usize].w_rhs.is_finite());
        let mut adj = [7.0, -2.0, 99.0];
        tape.propagate_range(&mut adj, usize::MAX, 1);
        assert_eq!(adj, [7.0 - 2.0 * SLOPE, -2.0, 99.0]);
        let unchanged = adj;
        tape.propagate_range(&mut adj, 0, usize::MAX);
        assert_eq!(adj, unchanged);
        tape.propagate_range(&mut [], usize::MAX, 0);
        let mut short = [3.0];
        tape.propagate_range(&mut short, usize::MAX, 0);
        assert_eq!(short, [3.0]);
        let mut copy = tape.clone();
        copy.clear();
        check_reverse(&tape, out, x, SLOPE);
        tape.clear();
    }

    fn scaled_term(hi: f64, lo: f64, exp2: i64) -> Jet2Term<1> {
        Jet2Term {
            grad: [ScaledJetCoeff::from_dd_exp2(hi, lo, exp2)],
            hess: [[ScaledJetCoeff::ZERO]],
        }
    }

    #[test]
    fn wide_checkpoint_overflow_and_rewound_path_accumulation() {
        let expected = 3.361_824_814_491_566_5e299;
        // The local coefficient is expected / 1e-300, far above f64::MAX.
        let jet = scaled_term(0.749_589_882_103_328_4, 2.563_520_825_853_076e-17, 1992);
        for hessian in [false, true] {
            let mut tape = ArenaTape::new();
            if hessian {
                tape.enable_hessian();
            }
            let x = tape.input(1.0);
            let v = tape.record_unary(x, 1e-300, 1e-300);
            tape.set_mark();
            let out = tape.record_jet2_terms(&[v], 0.0, &[jet]);
            check_reverse(&tape, out, x, expected);
            let mut split = vec![0.0; tape.len()];
            split[out.idx as usize] = 1.0;
            tape.propagate_to_mark(&mut split);
            assert_eq!(split[v.idx as usize], f64::INFINITY);
            tape.propagate_mark_to_start(&mut split);
            assert_eq!(split[x.idx as usize], expected);

            tape.rewind_to_mark();
            tape.set_mark();
            let mut mark_adj = vec![0.0; tape.mark()];
            for path in 0..16 {
                let weight = [0.5, 0.5, 1.0, 2.0][path % 4];
                let out = tape.record_jet2_terms(&[v], 0.0, &[jet]);
                let out = tape.record_unary(out, 0.0, weight);
                assert_eq!(tape.gradient_from(out).gradient(x), expected * weight);
                let mut scratch = vec![0.0; tape.len()];
                scratch[out.idx as usize] = 1.0;
                tape.propagate_to_mark(&mut scratch);
                for (sum, &value) in mark_adj.iter_mut().zip(&scratch) {
                    *sum += value;
                }
                tape.rewind_to_mark();
            }
            assert_eq!(mark_adj[v.idx as usize], f64::INFINITY);
            tape.propagate_mark_to_start(&mut mark_adj);
            assert_eq!(mark_adj[x.idx as usize] / 16.0, expected);
            tape.clear();
        }
    }

    fn reallocate_ops(tape: &mut ArenaTape, shrink: bool) {
        let old = tape.ops.as_ptr();
        if shrink {
            tape.ops.shrink_to_fit();
        } else {
            tape.ops.reserve(256);
        }
        // Allocators may grow/shrink in place; still exercise a hidden address change.
        if tape.ops.as_ptr() == old {
            tape.ops = tape.ops.clone();
        }
        assert_ne!(tape.ops.as_ptr(), old);
    }

    fn checkpoint_prefix(
        hessian: bool,
        tiny_seed: bool,
    ) -> (ArenaTape, TapeVar, TapeVar, Jet2Term<1>) {
        let mut tape = ArenaTape::with_capacity(16);
        if hessian {
            tape.enable_hessian();
        }
        let x = tape.input(1e-300);
        let (u, jet) = if tiny_seed {
            (
                tape.record_unary(x, 1.0, 1e300),
                scaled_term(1.0, 0.0, -1992),
            )
        } else {
            let u = tape.mul(x, x);
            assert_eq!(u.val, 0.0);
            (u, scaled_term(1.0, 0.0, 1992))
        };
        tape.set_mark();
        (tape, x, u, jet)
    }

    #[test]
    fn public_reserve_foreign_reuse_preserves_hessians_and_wide_checkpoints() {
        let _handoff = TAPE_QUARANTINE.write().unwrap();
        for hessian in [false, true] {
            for tiny_seed in [false, true] {
                for pending in [false, true] {
                    for clone_first in [false, true] {
                        let (mut tape, x, u, jet) = checkpoint_prefix(hessian, tiny_seed);
                        let out = tape.record_jet2_terms(&[u], 0.0, &[jet]);
                        let hessian_bits = |tape: &ArenaTape| {
                            let (value, grad, hess) = tape.value_grad_and_hessian(&out, &[x]);
                            [value.to_bits(), grad[0].to_bits(), hess[0][0].to_bits()]
                        };
                        let expected_hessian = hessian.then(|| hessian_bits(&tape));
                        let mut reference = vec![0.0; tape.len()];
                        reference[out.idx as usize] = 1.0;
                        let mut adj = reference.clone();
                        tape.propagate_range(&mut reference, tape.len(), 0);
                        assert!(reference[x.idx as usize].is_finite());
                        assert_ne!(reference[x.idx as usize], 0.0);
                        if pending {
                            tape.propagate_to_mark(&mut adj);
                        }

                        let old_address = tape.ops.as_ptr() as usize;
                        // Retain the old allocation while reserving a replacement,
                        // then transfer it: exact address reuse without allocator luck.
                        let mut old_ops = std::mem::take(&mut tape.ops);
                        tape.ops = old_ops.clone();
                        tape.ops.reserve(256);
                        assert_ne!(tape.ops.as_ptr() as usize, old_address);
                        old_ops.clear();
                        let mut foreign = std::thread::spawn(move || {
                            let mut foreign = ArenaTape::new();
                            foreign.ops = old_ops;
                            foreign.enable_hessian();
                            foreign.input(3.0);
                            foreign.set_mark();
                            assert_eq!(foreign.ops.as_ptr() as usize, old_address);
                            foreign
                        })
                        .join()
                        .unwrap();

                        if !clone_first {
                            if hessian {
                                assert_eq!(Some(hessian_bits(&tape)), expected_hessian);
                            } else {
                                assert_eq!(
                                    tape.gradient_from(out).gradient(x).to_bits(),
                                    reference[x.idx as usize].to_bits()
                                );
                            }
                        }
                        let mut copy = tape.clone();
                        for branch in [&mut tape, &mut copy] {
                            if hessian {
                                assert_eq!(Some(hessian_bits(branch)), expected_hessian);
                            }
                            let mut resumed = adj.clone();
                            if !pending {
                                branch.propagate_to_mark(&mut resumed);
                            }
                            branch.propagate_mark_to_start(&mut resumed);
                            assert_eq!(
                                resumed.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
                                reference.iter().map(|x| x.to_bits()).collect::<Vec<_>>()
                            );
                            branch.clear();
                            assert!(branch.is_empty() && !branch.hessian_enabled());
                            assert_eq!(branch.mark(), 0);
                        }
                        assert!(foreign.hessian_enabled());
                        foreign.clear();
                    }
                }
            }
        }
    }

    #[test]
    fn wide_checkpoints_survive_public_reserve_shrink_and_clone() {
        for hessian in [false, true] {
            for tiny_seed in [false, true] {
                for shrink in [false, true] {
                    let (mut tape, x, u, jet) = checkpoint_prefix(hessian, tiny_seed);
                    let out = tape.record_jet2_terms(&[u], 0.0, &[jet]);
                    let expected = tape.gradient_from(out).gradient(x);
                    assert!(expected.is_finite() && expected != 0.0);
                    let mut reference = vec![0.0; tape.len()];
                    reference[out.idx as usize] = 1.0;
                    tape.propagate_to_mark(&mut reference);
                    tape.propagate_mark_to_start(&mut reference);
                    assert_eq!(reference[x.idx as usize].to_bits(), expected.to_bits());
                    let mut adj = vec![0.0; tape.len()];
                    adj[out.idx as usize] = 1.0;
                    tape.propagate_to_mark(&mut adj);
                    assert_eq!(
                        adj[u.idx as usize],
                        if tiny_seed { 0.0 } else { f64::INFINITY }
                    );
                    let mut before_move = tape.clone();
                    reallocate_ops(&mut tape, shrink);
                    let mut after_move = tape.clone();
                    for (branch_index, branch) in [&mut after_move, &mut before_move, &mut tape]
                        .into_iter()
                        .enumerate()
                    {
                        let mut resumed = adj.clone();
                        branch.propagate_mark_to_start(&mut resumed);
                        assert_eq!(
                            resumed.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
                            reference.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
                            "hessian={hessian}, tiny_seed={tiny_seed}, shrink={shrink}, branch={branch_index}"
                        );
                    }
                    before_move.clear();
                    after_move.clear();
                    tape.clear();
                }
            }
        }
    }

    #[test]
    fn rewound_wide_checkpoint_sums_and_prefix_only_clones_survive_reserve() {
        for hessian in [false, true] {
            for tiny_seed in [false, true] {
                let (mut tape, x, u, jet) = checkpoint_prefix(hessian, tiny_seed);
                let mut sum = vec![0.0; tape.mark()];
                let mut expected = 0.0;
                for weight in [0.5, 1.5] {
                    let out = tape.record_jet2_terms(&[u], 0.0, &[jet]);
                    let out = tape.record_unary(out, 0.0, weight);
                    expected += tape.gradient_from(out).gradient(x);
                    let mut adj = vec![0.0; tape.len()];
                    adj[out.idx as usize] = 1.0;
                    tape.propagate_to_mark(&mut adj);
                    for (sum, value) in sum.iter_mut().zip(adj) {
                        *sum += value;
                    }
                    reallocate_ops(&mut tape, false);
                    tape.rewind_to_mark();
                    reallocate_ops(&mut tape, false);
                }
                let mut branch = tape.clone();
                let mut resumed = sum.clone();
                tape.propagate_mark_to_start(&mut resumed);
                assert_eq!(resumed[x.idx as usize].to_bits(), expected.to_bits());
                tape.clear();
                reallocate_ops(&mut branch, false);
                branch.propagate_mark_to_start(&mut sum);
                assert_eq!(sum[x.idx as usize].to_bits(), expected.to_bits());
                branch.clear();
            }
        }
    }

    #[test]
    fn clearing_a_rewound_checkpoint_clone_preserves_the_original_seed() {
        for hessian in [false, true] {
            let (mut tape, x, u, jet) = checkpoint_prefix(hessian, true);
            let out = tape.record_jet2_terms(&[u], 0.0, &[jet]);
            let expected = tape.gradient_from(out).gradient(x);
            let mut adj = vec![0.0; tape.len()];
            adj[out.idx as usize] = 1.0;
            tape.propagate_to_mark(&mut adj);
            let mut discarded = tape.clone();
            discarded.rewind_to_mark();
            discarded.clear();
            tape.propagate_mark_to_start(&mut adj);
            assert_eq!(adj[x.idx as usize].to_bits(), expected.to_bits());
            tape.clear();
        }
    }

    #[test]
    fn clearing_a_publicly_reallocated_checkpoint_resets_derivative_state() {
        for hessian in [false, true] {
            let (mut tape, _, u, jet) = checkpoint_prefix(hessian, true);
            let out = tape.record_jet2_terms(&[u], 0.0, &[jet]);
            let mut adj = vec![0.0; tape.len()];
            adj[out.idx as usize] = 1.0;
            tape.propagate_to_mark(&mut adj);
            reallocate_ops(&mut tape, false);
            tape.clear();
            assert!(tape.is_empty() && !tape.hessian_enabled());
            assert_eq!(tape.mark(), 0);
            tape.enable_hessian();
            let x = tape.input(3.0);
            let out = tape.mul(x, x);
            assert_eq!(
                tape.value_grad_and_hessian(&out, &[x]),
                (9.0, vec![6.0], vec![vec![2.0]])
            );
            tape.clear();
        }
    }

    #[test]
    fn wide_checkpoint_preserves_subnormal_halfway_sticky_bit() {
        let tiny = f64::from_bits(1);
        let mut tape = ArenaTape::new();
        let root = tape.input(0.0);
        let sigma = tape.record_unary(root, 3.0 * tiny, 0.25);
        tape.set_mark();
        let out = tape.record_jet2_terms(
            &[sigma],
            0.0,
            &[term(2.0 * tiny, 0.0), scaled_term(1.0, 0.0, -1100)],
        );
        check_reverse(&tape, out, root, tiny);
        let mut adj = vec![0.0; tape.len()];
        adj[out.idx as usize] = 1.0;
        tape.propagate_to_mark(&mut adj);
        assert_eq!(adj[sigma.idx as usize], 2.0 * tiny);
        tape.propagate_mark_to_start(&mut adj);
        assert_eq!(adj[root.idx as usize].to_bits(), 1);
        tape.clear();
    }

    #[test]
    fn wide_checkpoint_preserves_spilled_expansions_and_ieee_specials() {
        let mut tape = ArenaTape::new();
        let x = tape.input(0.0);
        let y = tape.record_unary(x, 0.0, 1.0);
        tape.set_mark();
        let mut terms = (1..=10)
            .map(|i| {
                let huge = ScaledJetCoeff::from_f64(1.0).scale_exp2(i * 900);
                Jet2Term {
                    grad: [-huge, huge],
                    hess: [[ScaledJetCoeff::ZERO; 2]; 2],
                }
            })
            .collect::<Vec<_>>();
        terms.push(Jet2Term {
            grad: [ScaledJetCoeff::from_f64(2.0), ScaledJetCoeff::ZERO],
            hess: [[ScaledJetCoeff::ZERO; 2]; 2],
        });
        let out = tape.record_jet2_terms(&[x, y], 0.0, &terms);
        check_reverse(&tape, out, x, 2.0);
        for special in [f64::INFINITY, f64::NEG_INFINITY, f64::NAN] {
            tape.rewind_to_mark();
            tape.set_mark();
            let out = tape.record_jet2_terms(&[y], 0.0, &[term(special, 0.0)]);
            let mut adj = vec![0.0; tape.len()];
            adj[out.idx as usize] = 1.0;
            tape.propagate_to_mark(&mut adj);
            tape.propagate_mark_to_start(&mut adj);
            if special.is_nan() {
                assert!(adj[x.idx as usize].is_nan());
            } else {
                assert_eq!(adj[x.idx as usize], special);
            }
        }
        tape.clear();
    }

    #[test]
    fn wide_checkpoint_below_subnormal_survives_every_split_and_nodewise_sweep() {
        let expected = 1.008_715_630_127_236_1e-225;
        let mut tape = ArenaTape::new();
        let root = tape.input(0.0);
        let rebate = tape.record_unary(root, 0.0, 1e100);
        for _ in 2..24 {
            tape.input(0.0);
        }
        tape.set_mark();
        assert_eq!(tape.mark(), 24);
        // Physical rebate partial is approximately 1.0087156301272361e-325.
        let out = tape.record_jet2_terms(
            &[rebate],
            0.0,
            &[scaled_term(
                1.306_664_425_497_960_2,
                -4.218_229_921_211_188e-17,
                -1080,
            )],
        );
        check_reverse(&tape, out, root, expected);
        for split in 1..tape.len() {
            let mut adj = vec![0.0; tape.len()];
            adj[out.idx as usize] = 1.0;
            tape.propagate_range(&mut adj, tape.len(), split);
            tape.propagate_range(&mut adj, split, 0);
            assert_eq!(adj[root.idx as usize], expected, "split={split}");
        }
        let mut adj = vec![0.0; tape.len()];
        adj[out.idx as usize] = 1.0;
        for i in (0..tape.len()).rev() {
            tape.propagate_range(&mut adj, i + 1, i);
        }
        assert_eq!(adj[root.idx as usize], expected);
        tape.clear();
    }

    #[test]
    fn wide_checkpoint_invalidated_seeds_and_clones_do_not_reuse_stale_state() {
        let mut tape = ArenaTape::new();
        let x = tape.input(0.0);
        let v = tape.record_unary(x, 0.0, 1e-300);
        tape.set_mark();
        let out = tape.record_jet2_terms(
            &[v],
            0.0,
            &[scaled_term(
                0.749_589_882_103_328_4,
                2.563_520_825_853_076e-17,
                1992,
            )],
        );
        let mut branch = tape.clone();
        let mut adj = vec![0.0; tape.len()];
        adj[out.idx as usize] = 1.0;
        tape.propagate_to_mark(&mut adj);
        let mut other = adj.clone();
        // An unrelated clone has no continuation, despite sharing its tape ID.
        branch.propagate_mark_to_start(&mut other);
        assert_eq!(other[x.idx as usize], f64::INFINITY);
        branch.clear();
        tape.propagate_mark_to_start(&mut adj);
        assert_eq!(adj[x.idx as usize], 3.361_824_814_491_566_5e299);

        adj.fill(0.0);
        adj[out.idx as usize] = 1.0;
        tape.propagate_to_mark(&mut adj);
        adj[v.idx as usize] = 2.0;
        tape.propagate_mark_to_start(&mut adj);
        assert_eq!(adj[x.idx as usize], 2e-300);
        tape.clear();
    }

    #[test]
    fn checkpoint_multiterm_cancellation_on_both_sides_of_mark() {
        for reverse_terms in [false, true] {
            let guard = TapeScope::guard();
            let x = TapeScope::with_active(|t| t.input(0.0));
            let mut terms = cancelling_terms(3.0, 0.0);
            if reverse_terms {
                terms.reverse();
            }
            let y = TapeVar::lift_jet2_terms(&[x], 0.0, &terms);
            TapeScope::set_mark();
            let huge = ScaledJetCoeff::from_f64(1.0).scale_exp2(1600);
            let positive = TapeVar::lift_jet2(
                &[y],
                0.0,
                &Jet2Term {
                    grad: [huge],
                    hess: [[ScaledJetCoeff::ZERO]],
                },
            );
            let middle = TapeVar::lift_jet2_terms(
                &[y, x],
                0.0,
                &[Jet2Term {
                    grad: [
                        ScaledJetCoeff::from_f64(2.0),
                        ScaledJetCoeff::from_f64(SLOPE),
                    ],
                    hess: [[ScaledJetCoeff::ZERO; 2]; 2],
                }],
            );
            let negative = TapeVar::lift_jet2(
                &[y],
                0.0,
                &Jet2Term {
                    grad: [-huge],
                    hess: [[ScaledJetCoeff::ZERO]],
                },
            );
            let out = positive + middle + negative;
            let mut tape = guard.stop().unwrap();
            check_reverse(&tape, out, x, 6.0 + SLOPE);
            let mut adj = vec![0.0; tape.len()];
            adj[out.idx as usize] = 1.0;
            tape.propagate_to_mark(&mut adj);
            assert_eq!((adj[x.idx as usize], adj[y.idx as usize]), (SLOPE, 2.0));
            // A separately retained prefix must also be a valid checkpoint seed.
            adj.truncate(tape.mark());
            tape.propagate_mark_to_start(&mut adj);
            assert_eq!(adj[x.idx as usize], 6.0 + SLOPE);
            for mark in [0, 1, tape.len(), usize::MAX] {
                tape.mark = mark;
                check_reverse(&tape, out, x, 6.0 + SLOPE);
            }
            tape.clear();
        }
    }

    #[test]
    fn retained_jet_tapes_and_clones_survive_churn_and_320_live_branches() {
        let _churn = TAPE_QUARANTINE.read().unwrap();
        let originals = [recorded(false), recorded(true)];
        let copies = originals.each_ref().map(|(tape, _, _)| tape.clone());
        let mut retained = (0..320)
            .map(|_| [recorded(false), recorded(true)])
            .collect::<Vec<_>>();
        // Originals, clones and all 320 branches of each kind outlive the churn.
        for _ in 0..1_000 {
            drop(recorded(false));
            drop(recorded(true));
        }
        for (hessian, ((tape, x, out), copy)) in
            [false, true].into_iter().zip(originals.iter().zip(&copies))
        {
            check_square(tape, *x, *out, hessian);
            check_square(copy, *x, *out, hessian);
        }
        for pair in &retained {
            for (hessian, (tape, x, out)) in [false, true].into_iter().zip(pair) {
                check_square(tape, *x, *out, hessian);
            }
        }
        for pair in &mut retained {
            for (tape, _, _) in pair {
                tape.clear();
                assert_eq!(tape.ops.capacity(), 0);
            }
        }
        for ((mut tape, _, _), mut copy) in originals.into_iter().zip(copies) {
            tape.clear();
            copy.clear();
        }
    }

    #[test]
    fn empty_hessian_clones_and_aborted_scopes_keep_independent_slots() {
        let mut original = ArenaTape::new();
        original.enable_hessian();
        let mut copy = original.clone();
        assert!(original.ops.capacity() > 0 && copy.ops.capacity() > 0);
        assert_ne!(original.ops.as_ptr(), copy.ops.as_ptr());
        assert!(copy.hessian_enabled());
        original.clear();
        assert_ne!(original.tape_id, copy.tape_id);
        assert_eq!(original.ops.capacity(), 0);
        let x = copy.input(2.0);
        let out = copy.mul(x, x);
        check_square(&copy, x, out, true);
        copy.clear();

        for overwrite in [false, true] {
            let guard = TapeScope::guard_with_hessian();
            let x = TapeScope::with_active(|t| t.input(2.0));
            TapeScope::set_mark();
            let out = TapeVar::lift_jet2_terms(&[x], 4.0, &cancelling_terms(4.0, 2.0));
            let mut retained = TapeScope::with_active(|t| t.clone());
            if overwrite {
                TapeScope::start_recording_with_capacity(4);
            }
            drop(guard);
            check_square(&retained, x, out, true);
            retained.clear();
        }
    }

    #[test]
    fn static_slabs_copy_and_recycle_multiblock_hessians_jets_and_inputs() {
        let mut tape = ArenaTape::new();
        tape.enable_hessian();
        let x = tape.input(2.0);
        let inputs: [_; 49] = core::array::from_fn(|_| tape.record_unary(x, x.val, 1.0));
        for _ in 0..16 {
            tape.input(0.0);
        }
        tape.set_mark();
        let mut term = Jet2Term::<49>::zero();
        for i in 0..49 {
            term.grad[i] = ScaledJetCoeff::from_f64((i + 1) as f64);
            term.hess[i][i] = ScaledJetCoeff::from_f64(1.0);
        }
        let out = tape.record_jet2_terms(&inputs, 4.0, &[term]);
        let mut copy = tape.clone();
        tape.ops.reserve(256);
        check_reverse(&tape, out, x, 1225.0);
        assert_eq!(tape.value_grad_and_hessian(&out, &[x]).2, [vec![49.0]]);
        for _ in 0..4 {
            tape.truncate_to(1, 1);
            let replacement = tape.record_jet2_terms(&[x; 49], 4.0, &[term]);
            assert_eq!(
                tape.value_grad_and_hessian(&replacement, &[x]).2,
                [vec![49.0]]
            );
            check_reverse(&copy, out, x, 1225.0);
            assert_eq!(copy.value_grad_and_hessian(&out, &[x]).2, [vec![49.0]]);
        }
        tape.clear();
        check_reverse(&copy, out, x, 1225.0);
        copy.clear();
    }

    #[test]
    fn stopped_jet_tapes_survive_recording_thread_exit_and_transfer() {
        for hessian in [false, true] {
            let (tape, x, out) = std::thread::spawn(move || recorded(hessian))
                .join()
                .unwrap();
            std::thread::spawn(move || {
                check_square(&tape, x, out, hessian);
                let mut tape = tape;
                tape.clear();
            })
            .join()
            .unwrap();
        }
    }

    #[test]
    fn clone_clear_preserves_either_surviving_copy_and_metadata() {
        for hessian in [false, true] {
            for clear_original in [false, true] {
                let (mut original, x, jet) = recorded(hessian);
                let mut copy = original.clone();
                assert_eq!(original, copy);
                let (cleared, retained) = if clear_original {
                    (&mut original, &mut copy)
                } else {
                    (&mut copy, &mut original)
                };
                cleared.clear();
                assert!(cleared.is_empty() && !cleared.hessian_enabled());
                assert_eq!(cleared.mark(), 0);
                assert_ne!(cleared.tape_id, retained.tape_id);
                check_square(retained, x, jet, hessian);
                cleared.enable_hessian();
                let z = cleared.input(1.0);
                let out = cleared.exp(z);
                assert_eq!(
                    cleared.value_grad_and_hessian(&out, &[z]),
                    (1.0f64.exp(), vec![1.0f64.exp()], vec![vec![1.0f64.exp()]])
                );
                check_square(retained, x, jet, hessian);
                cleared.clear();
                retained.clear();
                assert!(!retained.hessian_enabled());
            }
        }
    }

    #[test]
    fn cloned_branches_keep_jet_uids_and_hessians_after_all_truncation_apis() {
        for hessian in [false, true] {
            for truncation in 0..3 {
                let (mut tape, x, jet) = recorded(hessian);
                let mut branch = tape.clone();
                match truncation {
                    0 => branch.truncate_to(1, 0),
                    1 => branch.rewind_to_mark(),
                    _ => branch.ops.truncate(1),
                }
                let z = branch.exp(x);
                check_reverse(&branch, z, x, x.val.exp());
                if hessian {
                    assert_eq!(
                        branch.value_grad_and_hessian(&z, &[x]),
                        (x.val.exp(), vec![x.val.exp()], vec![vec![x.val.exp()]])
                    );
                }
                check_square(&tape, x, jet, hessian);
                let mut retained_branch = branch.clone();
                branch.ops.truncate(1);
                let replacement = branch.record_jet2_terms(&[x], 8.0, &[term(12.0, 12.0)]);
                check_reverse(&branch, replacement, x, 12.0);
                if hessian {
                    assert_eq!(
                        branch.value_grad_and_hessian(&replacement, &[x]),
                        (8.0, vec![12.0], vec![vec![12.0]])
                    );
                    assert_eq!(
                        retained_branch.value_grad_and_hessian(&z, &[x]).2,
                        [vec![x.val.exp()]]
                    );
                }
                check_square(&tape, x, jet, hessian);
                tape.clear();
                check_reverse(&retained_branch, z, x, x.val.exp());
                branch.clear();
                check_reverse(&retained_branch, z, x, x.val.exp());
                retained_branch.clear();
            }
        }
    }

    #[test]
    fn cloned_hessians_distinguish_equal_op_keys_and_follow_vec_reallocation() {
        let mut original = ArenaTape::new();
        original.enable_hessian();
        let x = original.input(1.0);
        original.set_mark();
        let product = original.mul(x, x);
        let mut branch = original.clone();
        branch.rewind_to_mark();
        let sum = branch.add(x, x);
        // Both nodes have lhs=rhs=x and weights (1,1), but curvature differs.
        assert_eq!(original.ops, branch.ops);
        assert_eq!(
            original.value_grad_and_hessian(&product, &[x]).2,
            [vec![2.0]]
        );
        assert_eq!(branch.value_grad_and_hessian(&sum, &[x]).2, [vec![0.0]]);
        let replaced = ArenaTape {
            ops: original.ops.clone(),
            mark: original.mark,
            active: original.active,
            tape_id: original.tape_id,
        };
        let error = std::panic::catch_unwind(|| replaced.value_grad_and_hessian(&product, &[x]))
            .expect_err("conflicting public-Vec recovery must not guess curvature");
        let message = error
            .downcast_ref::<String>()
            .map(String::as_str)
            .or_else(|| error.downcast_ref::<&str>().copied())
            .unwrap();
        assert_eq!(
            message,
            "Ambiguous Hessian records after replacing public tape operations"
        );
        let mut retained = branch.clone();
        for _ in 0..32 {
            let out = branch.exp(x);
            assert_eq!(
                branch.value_grad_and_hessian(&out, &[x]).2,
                [vec![x.val.exp()]]
            );
        }
        assert_eq!(retained.value_grad_and_hessian(&sum, &[x]).2, [vec![0.0]]);
        branch.clear();
        original.clear();
        assert_eq!(retained.value_grad_and_hessian(&sum, &[x]).2, [vec![0.0]]);
        retained.clear();

        let (mut tape, x, jet) = recorded(true);
        tape.ops.reserve(256); // Recover a public reallocation by exact op keys.
        let mut branch = tape.clone();
        check_square(&tape, x, jet, true);
        branch.ops.truncate(1);
        let out = branch.exp(x);
        assert_eq!(
            branch.value_grad_and_hessian(&out, &[x]).2,
            [vec![x.val.exp()]]
        );
        check_square(&tape, x, jet, true);
        branch.clear();
        tape.clear();
    }

    #[test]
    fn adding_jets_to_a_clone_preserves_ordinary_branch_rounding() {
        let mut tape = ArenaTape::new();
        tape.enable_hessian();
        let x = tape.input(1.0);
        let large = tape.record_unary(x, 1e16, 1e16);
        let small = tape.record_unary(x, 1.0, 1.0);
        let negative = tape.record_unary(x, -1e16, -1e16);
        let sum = tape.add(large, small);
        let out = tape.add(sum, negative);
        check_reverse(&tape, out, x, 0.0);
        let expected = tape.value_grad_and_hessian(&out, &[x]);
        let mut branch = tape.clone();
        branch.ops.truncate(1);
        let jet = branch.record_jet2_terms(&[x], 4.0, &cancelling_terms(4.0, 2.0));
        check_square(&branch, x, jet, true);
        check_reverse(&tape, out, x, 0.0);
        assert_eq!(tape.value_grad_and_hessian(&out, &[x]), expected);
        branch.clear();
        tape.clear();
    }

    #[test]
    fn active_scopes_and_clones_survive_concurrent_detached_eviction() {
        let _churn = TAPE_QUARANTINE.read().unwrap();
        let outer = TapeScope::guard_with_hessian();
        let x = TapeScope::with_active(|t| t.input(2.0));
        let out = TapeVar::lift_jet2_terms(&[x], 4.0, &cancelling_terms(4.0, 2.0));
        let suspended = TapeScope::with_active(|t| t.clone());
        let inner = TapeScope::guard_with_hessian();
        let y = TapeScope::with_active(|t| t.input(2.0));
        let inner_out = TapeVar::lift_jet2_terms(&[y], 4.0, &cancelling_terms(4.0, 2.0));
        let reader = std::thread::spawn(move || {
            for _ in 0..8 {
                check_square(&suspended, x, out, true);
            }
        });
        let churn = std::thread::spawn(|| {
            for _ in 0..260 {
                let _ = recorded(true);
            }
        });
        for _ in 0..260 {
            let _ = recorded(true);
        }
        reader.join().unwrap();
        churn.join().unwrap();
        let mut inner_tape = inner.stop().unwrap();
        check_square(&inner_tape, y, inner_out, true);
        let mut outer_tape = outer.stop().unwrap();
        check_square(&outer_tape, x, out, true);
        inner_tape.clear();
        outer_tape.clear();
    }

    #[test]
    fn clearing_active_clone_or_active_original_preserves_other_owner() {
        let _churn = TAPE_QUARANTINE.read().unwrap();
        for clear_active in [false, true] {
            let guard = TapeScope::guard_with_hessian();
            let x = TapeScope::with_active(|t| t.input(2.0));
            let out = TapeVar::lift_jet2_terms(&[x], 4.0, &cancelling_terms(4.0, 2.0));
            let mut copy = TapeScope::with_active(|t| t.clone());
            if clear_active {
                TapeScope::with_active(|t| {
                    t.clear();
                    t.enable_hessian();
                });
                check_square(&copy, x, out, true);
            } else {
                copy.clear();
            }
            for _ in 0..260 {
                let guard = TapeScope::guard_with_hessian();
                let _ = guard.stop();
            }
            if clear_active {
                assert!(TapeScope::with_active(|t| t.hessian_enabled()));
            } else {
                TapeScope::with_active(|t| check_square(t, x, out, true));
            }
            let mut stopped = guard.stop().unwrap();
            stopped.clear();
            copy.clear();
        }
    }

    #[test]
    fn generic_reverse_dispatch_rejects_same_layout_tape_id_spoofing() {
        let (mut tape, x, out) = recorded(false);
        let integer = ArenaTape::<u64> {
            ops: vec![
                OpRecord {
                    lhs: CONST_IDX,
                    rhs: CONST_IDX,
                    w_lhs: 0,
                    w_rhs: 0,
                },
                OpRecord {
                    lhs: 0,
                    rhs: CONST_IDX,
                    w_lhs: 7,
                    w_rhs: 0,
                },
            ],
            mark: 1,
            active: false,
            tape_id: tape.tape_id,
        };
        let mut adj = [0, 3];
        integer.propagate_range(&mut adj, 2, 0);
        assert_eq!(adj, [21, 3]);
        check_square(&tape, x, out, false);

        #[derive(Copy, Clone, Default, PartialEq)]
        struct Borrowed<'a> {
            value: u64,
            borrow: &'a [u8],
        }
        impl std::ops::AddAssign for Borrowed<'_> {
            fn add_assign(&mut self, rhs: Self) {
                self.value += rhs.value;
            }
        }
        impl std::ops::Mul for Borrowed<'_> {
            type Output = Self;
            fn mul(self, rhs: Self) -> Self {
                Self {
                    value: self.value * rhs.value,
                    ..self
                }
            }
        }
        let local = [1];
        let scalar = |value| Borrowed {
            value,
            borrow: &local,
        };
        let mut borrowed = ArenaTape::new();
        let a = borrowed.input(scalar(5));
        borrowed.record_unary(a, scalar(10), scalar(2));
        let mut adj = [scalar(0), scalar(3)];
        borrowed.propagate_to_mark(&mut adj);
        assert_eq!(adj[0].value, 6);
        tape.clear();
    }
}

mod unbounded_tape_regressions {
    use super::*;

    fn coeff(value: f64) -> ScaledJetCoeff {
        ScaledJetCoeff::from_f64(value)
    }

    fn assert_reverse(tape: &ArenaTape, x: TapeVar, out: TapeVar, expected: f64) {
        assert_eq!(
            tape.gradient_from(out).gradient(x).to_bits(),
            expected.to_bits()
        );
        let mut adj = vec![0.0; tape.len()];
        adj[out.idx as usize] = 1.0;
        tape.propagate_range(&mut adj, tape.len(), 0);
        assert_eq!(adj[x.idx as usize].to_bits(), expected.to_bits());
        adj.fill(0.0);
        adj[out.idx as usize] = 1.0;
        tape.propagate_to_mark(&mut adj);
        tape.propagate_mark_to_start(&mut adj);
        assert_eq!(adj[x.idx as usize].to_bits(), expected.to_bits());
    }

    #[test]
    fn plain_prefix_clone_clear_preserves_live_owner_jet2_hessian_and_checkpoints() {
        const EXPECTED: f64 = 3.5e299;

        fn terms(expected: f64) -> [Jet2Term<1>; 3] {
            let slope = coeff(1e-300);
            // Undo the tiny slope without rounding the roughly 1e300 scale.
            let unscale = |c: ScaledJetCoeff| {
                let hi = c.hi / slope.hi;
                let lo = ((-hi).mul_add(slope.hi, c.hi) + c.lo) / slope.hi;
                ScaledJetCoeff::from_dd_exp2(hi, lo, c.exp2 - slope.exp2)
            };
            let grad = unscale(coeff(expected));
            let hess = unscale(unscale(coeff(2.0)));
            // The +/-2^600 terms must cancel before the finite residual rounds.
            [
                Jet2Term {
                    grad: [grad.scale_exp2(600)],
                    hess: [[hess.scale_exp2(600)]],
                },
                Jet2Term {
                    grad: [grad],
                    hess: [[hess]],
                },
                Jet2Term {
                    grad: [-grad.scale_exp2(600)],
                    hess: [[-hess.scale_exp2(600)]],
                },
            ]
        }

        fn plain_prefix() -> (ArenaTape, TapeVar, TapeVar) {
            let mut orig = ArenaTape::new();
            let x = orig.input(1.0);
            let v = orig.mul(x, TapeVar::from_f64(1e-300));
            orig.set_mark();
            (orig, x, v)
        }

        fn pending(tape: &ArenaTape, out: TapeVar) -> Vec<f64> {
            let mut adj = vec![0.0; tape.len()];
            adj[out.idx as usize] = 1.0;
            tape.propagate_to_mark(&mut adj);
            assert_eq!(adj[tape.mark() - 1], f64::INFINITY);
            adj
        }

        let jet = terms(EXPECTED);
        for hessian in [false, true] {
            for clear_before_stop in [true, false] {
                let guard = if hessian {
                    TapeScope::guard_with_hessian()
                } else {
                    TapeScope::guard()
                };
                let x = TapeScope::with_active(|t| t.input(1.0));
                let v = x * 1e-300;
                TapeScope::set_mark();
                let mut prefix = TapeScope::with_active(|t| t.clone());
                let out = TapeVar::lift_jet2_terms(&[v], 0.0, &jet);
                if clear_before_stop {
                    prefix.clear();
                }
                let mut orig = guard.stop().unwrap();
                if !clear_before_stop {
                    prefix.clear();
                }
                assert_reverse(&orig, x, out, EXPECTED);
                if hessian {
                    assert_eq!(
                        orig.value_grad_and_hessian(&out, &[x]),
                        (0.0, vec![EXPECTED], vec![vec![2.0]])
                    );
                }
                orig.clear();
            }
        }

        let (mut orig, x, v) = plain_prefix();
        let mut branch = orig.clone();
        let out = branch.record_jet2_terms(&[v], 0.0, &jet);
        orig.clear();
        assert_reverse(&branch, x, out, EXPECTED);
        branch.clear();

        let mut orig = ArenaTape::new();
        let x = orig.input(2.0);
        let mut prefix = orig.clone();
        orig.enable_hessian();
        assert_eq!(prefix.len(), orig.len());
        prefix.clear();
        let y = orig.mul(x, x);
        assert_eq!(
            orig.value_grad_and_hessian(&y, &[x]),
            (4.0, vec![4.0], vec![vec![2.0]])
        );
        orig.clear();

        for mutate in [
            ArenaTape::set_mark as fn(&mut ArenaTape),
            ArenaTape::rewind_to_mark,
            ArenaTape::clear,
        ] {
            let (mut orig, x, v) = plain_prefix();
            let mut prefix = orig.clone();
            let out = orig.record_jet2_terms(&[v], 0.0, &terms(1e300));
            let mut adj = pending(&orig, out);
            let old = prefix.ops.as_ptr();
            prefix.ops.reserve(256);
            // Some allocators grow in place; force the hidden move in that case.
            if prefix.ops.as_ptr() == old {
                prefix.ops = prefix.ops.clone();
            }
            assert_ne!(prefix.ops.as_ptr(), old);
            mutate(&mut prefix);
            orig.propagate_mark_to_start(&mut adj);
            assert_eq!(adj[x.idx as usize].to_bits(), 1e300_f64.to_bits());
            assert_reverse(&orig, x, out, 1e300);
            orig.clear();
            prefix.clear();
        }

        let (mut orig, x, v) = plain_prefix();
        let mut prefix = orig.clone();
        prefix.add(x, v);
        prefix.mul(x, v);
        let out = orig.record_jet2_terms(&[v], 0.0, &jet);
        assert!(prefix.len() > orig.len());
        let mut adj = pending(&orig, out);
        prefix.clear();
        assert_eq!(
            orig.gradient_from(out).gradient(x).to_bits(),
            EXPECTED.to_bits()
        );
        orig.propagate_mark_to_start(&mut adj);
        assert_eq!(adj[x.idx as usize].to_bits(), EXPECTED.to_bits());

        let mut adj = pending(&orig, out);
        let mut manual = ArenaTape {
            ops: orig.ops[..orig.mark()].to_vec(),
            mark: orig.mark(),
            active: false,
            tape_id: orig.tape_id,
        };
        manual.clear();
        assert_eq!(
            orig.gradient_from(out).gradient(x).to_bits(),
            EXPECTED.to_bits()
        );
        orig.propagate_mark_to_start(&mut adj);
        assert_eq!(adj[x.idx as usize].to_bits(), EXPECTED.to_bits());
        orig.clear();
    }

    #[test]
    fn same_tape_id_clone_quarantine_tickets_never_evict_recycled_checkpoints() {
        let _handoff = TAPE_QUARANTINE.write().unwrap();
        const EXPECTED: f64 = 3.361_824_814_491_566_5e299;

        fn record(hessian: bool) -> (ArenaTape, TapeVar, TapeVar) {
            let guard = if hessian {
                TapeScope::guard_with_hessian()
            } else {
                TapeScope::guard()
            };
            let x = TapeScope::with_active(|tape| tape.input(1.0));
            let v = x * 1e-300;
            TapeScope::set_mark();
            let out = TapeVar::lift_jet2_terms(
                &[v],
                0.0,
                &[Jet2Term {
                    grad: [ScaledJetCoeff::from_dd_exp2(
                        0.749_589_882_103_328_4,
                        2.563_520_825_853_076e-17,
                        1992,
                    )],
                    // 2 / (1e-300)^2, so the composed curvature rounds to 2.
                    hess: [[ScaledJetCoeff::from_dd_exp2(
                        0.557_427_828_237_901_8,
                        0.0,
                        1995,
                    )]],
                }],
            );
            (guard.stop().unwrap(), x, out)
        }

        fn pending(tape: &ArenaTape, out: TapeVar) -> Vec<f64> {
            let mut adj = vec![0.0; tape.len()];
            adj[out.idx as usize] = 1.0;
            tape.propagate_to_mark(&mut adj);
            assert_eq!(adj[tape.mark() - 1], f64::INFINITY);
            adj
        }

        let results = std::thread::scope(|scope| {
            let (requests, sources) = std::sync::mpsc::channel::<Vec<OpRecord<f64>>>();
            let (responses, foreigns) = std::sync::mpsc::channel();
            // Reuse one worker, but transfer the real allocation on every cycle.
            scope.spawn(move || {
                for ops in sources {
                    let address = ops.as_ptr();
                    let mut foreign = ArenaTape::new();
                    foreign.ops = ops;
                    foreign.enable_hessian();
                    foreign.input(3.0);
                    foreign.set_mark();
                    assert_eq!(foreign.ops.as_ptr(), address);
                    responses.send(foreign).unwrap();
                }
            });
            let foreign = |tape: &mut ArenaTape| {
                let mut old = std::mem::take(&mut tape.ops);
                tape.ops = old.clone();
                tape.ops.reserve(256);
                assert_ne!(tape.ops.as_ptr(), old.as_ptr());
                old.clear();
                requests.send(old).unwrap();
                foreigns.recv().unwrap()
            };
            let burn = || {
                let (mut tape, x, out) = record(true);
                let mut adj = pending(&tape, out);
                let mut displaced = foreign(&mut tape);
                tape.propagate_mark_to_start(&mut adj);
                tape.clear();
                displaced.clear();
                assert_eq!(adj[x.idx as usize].to_bits(), EXPECTED.to_bits());
            };

            let mut results = Vec::with_capacity(8);
            for noise in 61..=64 {
                for hessian in [false, true] {
                    let (mut base, x, out) = record(hessian);
                    assert_eq!(
                        base.gradient_from(out).gradient(x).to_bits(),
                        EXPECTED.to_bits()
                    );
                    let mut first = base.clone();
                    assert_eq!(first.tape_id, base.tape_id);
                    let mut adj = pending(&first, out);
                    let mut displaced = foreign(&mut first);
                    first.propagate_mark_to_start(&mut adj);
                    // The quarantine ticket outlives this freed checkpoint slot.
                    first.clear();
                    displaced.clear();
                    assert_eq!(adj[x.idx as usize].to_bits(), EXPECTED.to_bits());
                    for _ in 0..noise {
                        burn();
                    }

                    let mut second = base.clone();
                    assert_eq!(second.tape_id, base.tape_id);
                    let mut adj = pending(&second, out);
                    let mut displaced = foreign(&mut second);
                    // Only one later displacement; the old ticket wraps at 62/63.
                    burn();
                    let mut copy = second.clone();
                    let mut copied_adj = adj.clone();
                    let full = second.gradient_from(out).gradient(x);
                    assert_eq!(full.to_bits(), EXPECTED.to_bits());
                    if hessian {
                        let (value, gradient, curvature) =
                            second.value_grad_and_hessian(&out, &[x]);
                        assert_eq!(value.to_bits(), 0.0_f64.to_bits());
                        assert_eq!(gradient[0].to_bits(), EXPECTED.to_bits());
                        assert_eq!(curvature[0][0].to_bits(), 2.0_f64.to_bits());
                    }
                    second.propagate_mark_to_start(&mut adj);
                    copy.propagate_mark_to_start(&mut copied_adj);
                    let split = adj[x.idx as usize];
                    let cloned = copied_adj[x.idx as usize];
                    second.clear();
                    copy.clear();
                    displaced.clear();
                    base.clear();
                    results.push((noise, hessian, full, split, cloned));
                }
            }
            drop(requests);
            results
        });
        for (noise, hessian, full, split, cloned) in results {
            for (owner, actual) in [("second", split), ("copy", cloned)] {
                assert_eq!(
                    actual.to_bits(),
                    EXPECTED.to_bits(),
                    "noise={noise}, hessian={hessian}, owner={owner}, \
                     full={full:e}, split={split:e}, clone={cloned:e}"
                );
            }
        }
    }

    #[test]
    fn sixty_four_limb_checkpoints_long_prefix_and_twenty_four_pending_owners() {
        let mut terms = (0..65)
            .map(|i| {
                let exp2 = match i {
                    0 => i64::MIN + 128,
                    64 => i64::MAX - 128,
                    _ => (i - 32) * 1000,
                };
                let wide = ScaledJetCoeff {
                    hi: 0.5,
                    lo: 0.0,
                    exp2,
                };
                Jet2Term {
                    grad: [-wide, wide],
                    hess: [[ScaledJetCoeff::ZERO; 2]; 2],
                }
            })
            .collect::<Vec<_>>();
        terms.push(Jet2Term {
            grad: [coeff(2.0), ScaledJetCoeff::ZERO],
            hess: [[ScaledJetCoeff::ZERO; 2]; 2],
        });
        let mut pending = Vec::new();
        for _ in 0..24 {
            let mut tape = ArenaTape::with_capacity(320);
            let x = tape.input(0.0);
            let y = tape.record_unary(x, 0.0, 1.0);
            for _ in 2..304 {
                tape.input(0.0);
            }
            tape.set_mark();
            let out = tape.record_jet2_terms(&[x, y], 0.0, &terms);
            let mut adj = vec![0.0; tape.len()];
            adj[out.idx as usize] = 1.0;
            tape.propagate_to_mark(&mut adj);
            assert_eq!((adj[0], adj[1]), (f64::NEG_INFINITY, f64::INFINITY));
            pending.push((tape, x, y, out, adj));
        }
        assert_eq!(pending.len(), 24);
        for (tape, x, _, _, adj) in &mut pending {
            tape.propagate_mark_to_start(adj);
            assert_eq!(adj[x.idx as usize], 2.0);
        }
        let (tape, x, y, out, adj) = &mut pending[0];
        assert_reverse(tape, *x, *out, 2.0);
        adj.fill(0.0);
        adj[out.idx as usize] = 1.0;
        for i in (0..tape.len()).rev() {
            tape.propagate_range(adj, i + 1, i);
        }
        assert_eq!(adj[x.idx as usize], 2.0);
        tape.rewind_to_mark();
        tape.set_mark();
        let mut sum = vec![0.0; tape.mark()];
        for _ in 0..4 {
            let out = tape.record_jet2_terms(&[*x, *y], 0.0, &terms);
            adj.resize(tape.len(), 0.0);
            adj.fill(0.0);
            adj[out.idx as usize] = 1.0;
            tape.propagate_to_mark(adj);
            for (sum, &value) in sum.iter_mut().zip(adj.iter()) {
                *sum += value;
            }
            tape.rewind_to_mark();
        }
        tape.propagate_mark_to_start(&mut sum);
        assert_eq!(sum[x.idx as usize], 8.0);
        for (tape, ..) in &mut pending {
            tape.clear();
        }
    }

    #[test]
    fn two_thousand_live_multiterm_tapes_and_clones_keep_all_derivatives() {
        let terms = (0..256)
            .map(|i| {
                let c = coeff(if i % 2 == 0 { 3.0 } else { -1.0 });
                Jet2Term {
                    grad: [c, c, coeff(f64::NAN)],
                    hess: [
                        [c, -c, coeff(f64::NAN)],
                        [c, c, coeff(f64::NAN)],
                        [coeff(f64::NAN); 3],
                    ],
                }
            })
            .collect::<Vec<_>>();
        let mut retained = Vec::with_capacity(2000);
        // Each group retains a distinct stopped recording and its independent clones.
        for group in 0..32 {
            let hessian = group % 2 == 0;
            let guard = if hessian {
                TapeScope::guard_with_hessian()
            } else {
                TapeScope::guard()
            };
            let x = TapeScope::with_active(|t| t.input(1.0));
            TapeScope::set_mark();
            let out = TapeVar::lift_jet2_terms(&[x, x, TapeVar::zero()], 7.0, &terms);
            let tape = guard.stop().unwrap();
            let count = if group < 16 { 63 } else { 62 };
            for _ in 1..count {
                retained.push((tape.clone(), x, out, hessian));
            }
            retained.push((tape, x, out, hessian));
        }
        assert_eq!(retained.len(), 2000);
        for (tape, x, out, hessian) in &retained {
            assert_reverse(tape, *x, *out, 512.0);
            if *hessian {
                assert_eq!(
                    tape.value_grad_and_hessian(out, &[*x]),
                    (7.0, vec![512.0], vec![vec![512.0]])
                );
            }
        }
        for (tape, ..) in &mut retained {
            tape.clear();
        }
    }

    #[test]
    fn twenty_thousand_hessian_appends_are_linear() {
        let mut tape = ArenaTape::with_capacity(20_001);
        tape.enable_hessian();
        let x = tape.input(2.0);
        let mut out = tape.mul(x, x);
        let start = std::time::Instant::now();
        for _ in 2..20_000 {
            out = tape.record_unary(out, out.val, 1.0);
        }
        let elapsed = start.elapsed();
        assert_eq!(tape.len(), 20_000);
        assert_eq!(
            tape.value_grad_and_hessian(&out, &[x]),
            (4.0, vec![4.0], vec![vec![2.0]])
        );
        println!("20,000-op Hessian recording: {elapsed:?}");
        tape.clear();
    }

    #[test]
    fn sixteen_concurrent_32769_op_hessian_scopes_stay_exact_under_barriers() {
        let before_recording = std::sync::Barrier::new(16);
        let after_recording = std::sync::Barrier::new(16);
        std::thread::scope(|scope| {
            for _ in 0..16 {
                scope.spawn(|| {
                    before_recording.wait();
                    let guard = TapeScope::guard_with_hessian();
                    let x = TapeScope::with_active(|tape| tape.input(2.0));
                    let prod = x * x;
                    let out = TapeScope::with_active(|tape| {
                        let mut out = prod;
                        for _ in 0..32_767 {
                            out = tape.record_unary(out, out.val, 1.0);
                        }
                        out
                    });
                    // All 524,304 operations are live before any guard stops.
                    after_recording.wait();
                    let mut tape = guard.stop().unwrap();
                    assert_eq!(tape.len(), 32_769);
                    assert_eq!(
                        tape.value_grad_and_hessian(&out, &[x]),
                        (4.0, vec![4.0], vec![vec![2.0]])
                    );
                    tape.clear();
                });
            }
        });
    }

    #[test]
    fn sixteen_concurrent_hessian_scopes_spill_without_evicting_live_chunks() {
        let barrier = std::sync::Barrier::new(16);
        std::thread::scope(|scope| {
            for _ in 0..16 {
                let barrier = &barrier;
                scope.spawn(move || {
                    let guard = TapeScope::guard_with_hessian_capacity(4097);
                    let (x, out, mut copies) = TapeScope::with_active(|tape| {
                        let x = tape.input(2.0);
                        let mut out = tape.mul(x, x);
                        for _ in 2..4097 {
                            out = tape.record_unary(out, out.val, 1.0);
                        }
                        (x, out, (0..8).map(|_| tape.clone()).collect::<Vec<_>>())
                    });
                    // 16 * 9 * ceil(4097/64) = 9,360 simultaneously live chunks.
                    barrier.wait();
                    let mut tape = guard.stop().unwrap();
                    for tape in std::iter::once(&tape).chain(copies.iter()) {
                        assert_eq!(
                            tape.value_grad_and_hessian(&out, &[x]),
                            (4.0, vec![4.0], vec![vec![2.0]])
                        );
                    }
                    tape.clear();
                    for tape in &mut copies {
                        tape.clear();
                    }
                });
            }
        });
    }

    #[test]
    fn exceptional_hessian_adjoints_preserve_term_and_row_grouping() {
        for correlated in [false, true] {
            for grouping in 0..3 {
                for weight in [0.0, 1.0, f64::INFINITY, f64::NEG_INFINITY, f64::NAN] {
                    let mut tape = ArenaTape::new();
                    tape.enable_hessian();
                    let x = tape.input(0.0);
                    let inputs = if correlated {
                        [
                            tape.record_unary(x, 0.0, 1.0),
                            tape.record_unary(x, 0.0, 1.0),
                        ]
                    } else {
                        [x, x]
                    };
                    let mut terms = [Jet2Term::<2>::zero(); 2];
                    terms[0].hess[0][0] = coeff(1.0);
                    match grouping {
                        0 => terms[0].hess[0][1] = coeff(-1.0),
                        1 => terms[1].hess[0][1] = coeff(-1.0),
                        _ => terms[0].hess[1][1] = coeff(-1.0),
                    }
                    let jet = tape.record_jet2_terms(
                        &inputs,
                        0.0,
                        &terms[..if grouping == 1 { 2 } else { 1 }],
                    );
                    let out = tape.record_unary(jet, 0.0, weight);
                    let mut copy = tape.clone();
                    let check = |tape: &ArenaTape| {
                        let (_, gradient, hessian) = tape.value_grad_and_hessian(&out, &[x]);
                        assert_eq!(gradient, [0.0]);
                        if grouping != 0 && !weight.is_finite() {
                            assert!(
                                hessian[0][0].is_nan(),
                                "grouping={grouping}, correlated={correlated}, weight={weight}"
                            );
                        } else {
                            assert_eq!(
                                hessian,
                                [vec![0.0]],
                                "grouping={grouping}, correlated={correlated}, weight={weight}"
                            );
                        }
                    };
                    check(&tape);
                    tape.clear();
                    check(&copy);
                    copy.clear();
                }
            }
        }
    }

    #[test]
    fn unique_input_contraction_keeps_ieee_signs_and_off_path_zeros() {
        for incoming in [f64::INFINITY, f64::NEG_INFINITY, f64::NAN] {
            for weights in [
                [1.0, -1.0],
                [2.0, -1.0],
                [0.0, 0.0],
                [1.0, 1.0],
                [f64::INFINITY, -1.0],
            ] {
                let mut tape = ArenaTape::new();
                tape.enable_hessian();
                let x = tape.input(0.0);
                tape.set_mark();
                let jet = tape.record_jet2_terms(
                    &[x, x],
                    0.0,
                    &[Jet2Term {
                        grad: weights.map(coeff),
                        hess: [[ScaledJetCoeff::ZERO; 2]; 2],
                    }],
                );
                let out = tape.record_unary(jet, 0.0, incoming);
                let mut expected = 0.0;
                for weight in weights {
                    if weight != 0.0 {
                        expected += incoming * weight;
                    }
                }
                let mut adj = vec![0.0; tape.len()];
                adj[out.idx as usize] = 1.0;
                tape.propagate_to_mark(&mut adj);
                tape.propagate_mark_to_start(&mut adj);
                for actual in [tape.gradient_from(out).gradient(x), adj[x.idx as usize]] {
                    if expected.is_nan() {
                        assert!(actual.is_nan());
                    } else {
                        assert_eq!(actual, expected);
                    }
                }
                tape.clear();
            }
        }
        let mut tape = ArenaTape::new();
        tape.enable_hessian();
        let x = tape.input(0.0);
        let dead = tape.input(0.0);
        let out = tape.record_jet2_terms(
            &[x, dead, x],
            0.0,
            &[Jet2Term {
                grad: [coeff(2.0), ScaledJetCoeff::ZERO, coeff(-1.0)],
                hess: [
                    [coeff(2.0), coeff(f64::NAN), coeff(1.0)],
                    [ScaledJetCoeff::ZERO; 3],
                    [coeff(3.0), coeff(f64::INFINITY), coeff(4.0)],
                ],
            }],
        );
        assert_eq!(
            tape.value_grad_and_hessian(&out, &[x]),
            (0.0, vec![1.0], vec![vec![10.0]])
        );
        tape.clear();
    }
}

mod rational_jet {
    use super::*;

    fn coeff(hi: f64, lo: f64, exp2: i64, denom: u64) -> RationalJetCoeff {
        RationalJetCoeff {
            num: ScaledJetCoeff { hi, lo, exp2 },
            denom,
        }
    }

    fn assert_same(actual: f64, expected: f64) {
        if expected.is_nan() {
            assert!(actual.is_nan(), "{actual:?} != NaN");
        } else {
            assert_eq!(
                actual.to_bits(),
                expected.to_bits(),
                "{actual:?} != {expected:?}"
            );
        }
    }

    fn reverse_paths(tape: &ArenaTape, out: TapeVar) -> [Vec<f64>; 3] {
        let mut range = vec![0.0; tape.len()];
        range[out.idx as usize] = 1.0;
        let mut split = range.clone();
        tape.propagate_range(&mut range, tape.len(), 0);
        tape.propagate_to_mark(&mut split);
        tape.propagate_mark_to_start(&mut split);
        [tape.gradient_from(out).adjoints, range, split]
    }

    fn upstream<T: Real>(z: [T; 3], scale: f64, curved: bool) -> [T; 1] {
        let x = z[0] + z[1];
        let x = if curved { x + x * x * 0.5 } else { x };
        [x * scale]
    }

    fn check_rounding(coefficients: &[RationalJetCoeff], expected: f64) {
        if let [c] = coefficients {
            assert_same(c.to_f64(), expected);
        }
        for curved in [false, true] {
            for exp2 in [0, 64] {
                let scale = libm::scalbn(1.0, exp2);
                let terms = coefficients
                    .iter()
                    .map(|c| RationalJet2Term {
                        grad: [c.scale_exp2(-i64::from(exp2))],
                        hess: [[if curved {
                            RationalJetCoeff::ZERO
                        } else {
                            c.scale_exp2(-2 * i64::from(exp2))
                        }]],
                    })
                    .collect::<Vec<_>>();
                // f64 forwards the supplied primal; derivatives round only at extraction.
                assert_same(
                    f64::lift_jet2_rational_terms(
                        &upstream([0.0; 3], scale, curved),
                        expected,
                        &terms,
                    ),
                    expected,
                );
                let d = Dual::<3>::lift_jet2_rational_terms(
                    &upstream(
                        core::array::from_fn(|i| Dual::variable(0.0, i)),
                        scale,
                        curved,
                    ),
                    expected,
                    &terms,
                );
                let dd = Dual2::<3>::lift_jet2_rational_terms(
                    &upstream(
                        core::array::from_fn(|i| Dual2::variable(0.0, i)),
                        scale,
                        curved,
                    ),
                    expected,
                    &terms,
                );
                let guard = TapeScope::guard_with_hessian();
                let z = TapeScope::with_active(|t| core::array::from_fn(|_| t.input(0.0)));
                let inputs = upstream(z, scale, curved);
                TapeScope::set_mark();
                let out = TapeVar::lift_jet2_rational_terms(&inputs, expected, &terms);
                let mut tape = guard.stop().unwrap();
                let reverse = reverse_paths(&tape, out);
                let (value, grad, hess) = tape.value_grad_and_hessian(&out, &z);
                for actual in [d.val, dd.val, out.val, value] {
                    assert_same(actual, expected);
                }
                for i in 0..3 {
                    let g = if i < 2 { expected } else { 0.0 };
                    for actual in [d.d[i], dd.d1[i], grad[i]] {
                        assert_same(actual, g);
                    }
                    for adjoints in &reverse {
                        assert_same(adjoints[z[i].idx as usize], g);
                    }
                    for j in 0..3 {
                        let h = if i < 2 && j < 2 { expected } else { 0.0 };
                        assert_same(dd.d2[i][j], h);
                        assert_same(hess[i][j], h);
                    }
                }
                tape.clear();
            }
        }
    }

    #[test]
    fn subnormal_ties_are_bit_exact_in_every_extraction() {
        let eps = f64::from_bits(1);
        for (num, bits) in [
            (1.0, 0x0000_0000_0000_0000),
            (-1.0, 0x8000_0000_0000_0000),
            (3.0, 0x0000_0000_0000_0002),
            (-3.0, 0x8000_0000_0000_0002),
            (5.0, 0x0000_0000_0000_0002),
            (15.0, 0x0000_0000_0000_0008),
        ] {
            check_rounding(&[coeff(3.0 * num * eps, 0.0, -1, 3)], f64::from_bits(bits));
        }
    }

    #[test]
    fn normal_midpoints_keep_tiny_signed_tails() {
        let half_ulp = libm::scalbn(1.0, -53);
        for (low, tail, bits) in [
            (3.0, 0.0, 0x3ff0_0000_0000_0000),
            (3.0, 1.0, 0x3ff0_0000_0000_0001),
            (3.0, -1.0, 0x3ff0_0000_0000_0000),
            // Strictly below the odd-ULP midpoint must round down, not to the even upper ULP.
            (9.0, -1.0, 0x3ff0_0000_0000_0001),
        ] {
            let terms = [coeff(3.0, low * half_ulp, 0, 3), coeff(tail, 0.0, -5000, 3)];
            check_rounding(
                &terms[..if tail == 0.0 { 1 } else { 2 }],
                f64::from_bits(bits),
            );
        }
    }

    #[test]
    fn large_denominators_survive_checkpoint_reserve_clone_and_clear() {
        let denoms = [u64::MAX, u64::MAX - 2, u64::MAX - 4];
        // These odd neighbors are pairwise coprime, so their product is the LCM.
        assert!(
            (u128::from(denoms[0]) * u128::from(denoms[1]))
                .checked_mul(u128::from(denoms[2]))
                .is_none()
        );
        let scale = libm::scalbn(1.0, 64);
        let terms: [RationalJet2Term<2>; 3] = core::array::from_fn(|i| {
            let c = coeff(1.0, 0.0, 0, denoms[i]);
            let cancel = coeff(-scale, if i == 2 { 1.0 } else { 0.0 }, 0, denoms[i]);
            RationalJet2Term {
                grad: [c, cancel],
                hess: [
                    [c.scale_exp2(-64), RationalJetCoeff::ZERO],
                    [RationalJetCoeff::ZERO, cancel],
                ],
            }
        });
        // Both contractions cancel to exactly 1/d3, whose nearest f64 is 2^-64.
        let expected = f64::from_bits(0x3bf0_0000_0000_0000);
        let x = Dual::<2>::variable(0.0, 0);
        let d = Dual::lift_jet2_rational_terms(&[x * scale, x], 7.0, &terms);
        assert_same(d.d[0], expected);
        assert_same(d.d[1], 0.0);
        let x = Dual2::<2>::variable(0.0, 0);
        let dd = Dual2::lift_jet2_rational_terms(&[x * scale, x], 7.0, &terms);
        assert_same(dd.d1[0], expected);
        assert_same(dd.d1[1], 0.0);
        assert_eq!(
            dd.d2.map(|row| row.map(f64::to_bits)),
            [[expected.to_bits(), 0], [0, 0]]
        );

        for hessian in [false, true] {
            let mut tape = ArenaTape::with_capacity(4);
            if hessian {
                tape.enable_hessian();
            }
            let x = tape.input(0.0);
            let scaled = tape.mul(x, TapeVar::from_f64(scale));
            tape.set_mark();
            let out = tape.record_jet2_rational_terms(&[scaled, x], 7.0, &terms);
            for adjoints in reverse_paths(&tape, out) {
                assert_same(adjoints[x.idx as usize], expected);
            }
            let mut adjoints = vec![0.0; tape.len()];
            adjoints[out.idx as usize] = 1.0;
            tape.propagate_to_mark(&mut adjoints);
            assert_same(adjoints[scaled.idx as usize], 3.0 / scale);
            assert_same(adjoints[x.idx as usize], -3.0);
            // The visible rounded seeds would cancel to zero without the wide continuation.
            assert_same(
                adjoints[scaled.idx as usize] * scale + adjoints[x.idx as usize],
                0.0,
            );
            tape.ops.reserve(256);
            let mut copy = tape.clone();
            tape.clear();
            assert!(tape.is_empty() && !tape.hessian_enabled());
            copy.propagate_mark_to_start(&mut adjoints);
            assert_same(adjoints[x.idx as usize], expected);
            assert_same(copy.gradient_from(out).gradient(x), expected);
            if hessian {
                let (value, grad, hess) = copy.value_grad_and_hessian(&out, &[x]);
                assert_same(value, 7.0);
                assert_same(grad[0], expected);
                assert_same(hess[0][0], expected);
            }
            copy.clear();
            assert!(copy.is_empty() && !copy.hessian_enabled());
        }
    }

    #[test]
    fn struct_literals_keep_constant_and_duplicate_input_footprints() {
        let scaled = ScaledJetCoeff {
            hi: 3.0,
            lo: 0.0,
            exp2: 0,
        };
        let legacy = Jet2Term {
            grad: [scaled; 2],
            hess: [[scaled; 2]; 2],
        };
        let half = RationalJetCoeff {
            num: scaled,
            denom: 6,
        };
        assert_same(half.to_f64(), 0.5);
        let term = RationalJet2Term {
            grad: [half; 2],
            hess: [[half; 2]; 2],
        };
        let terms = [term; 2];
        let x = Dual2::<1>::variable(0.0, 0);
        let old = Dual2::lift_jet2(&[x, x], 7.0, &legacy);
        let converted = Dual2::lift_jet2_rational(&[x, x], 7.0, &legacy.into());
        assert_eq!((old.d1, old.d2), ([6.0], [[12.0]]));
        assert_eq!((converted.d1, converted.d2), (old.d1, old.d2));
        let dd = Dual2::lift_jet2_rational_terms(&[x, x], 7.0, &terms);
        assert_eq!((dd.d1, dd.d2), ([2.0], [[4.0]]));
        let constants = [TapeVar::from_f64(2.0), TapeVar::from_f64(3.0)];
        let out = TapeVar::lift_jet2_rational(&constants, -0.0, &term);
        assert_eq!((out.idx, out.tape_id), (CONST_IDX, 0));
        assert_same(out.val, -0.0);

        for hessian in [false, true] {
            let guard = if hessian {
                TapeScope::guard_with_hessian()
            } else {
                TapeScope::guard()
            };
            let out = TapeVar::lift_jet2_rational_terms(&constants, -0.0, &terms);
            assert_eq!(out.idx, CONST_IDX);
            assert_same(out.val, -0.0);
            assert_eq!(TapeScope::with_active(|t| t.len()), 0);
            let x = TapeScope::with_active(|t| t.input(0.0));
            let before = TapeScope::with_active(|t| t.len());
            let out = TapeVar::lift_jet2_rational_terms(&[x, x], 7.0, &terms);
            assert_eq!(TapeScope::with_active(|t| t.len()), before + 1);
            let mut tape = guard.stop().unwrap();
            for adjoints in reverse_paths(&tape, out) {
                assert_same(adjoints[x.idx as usize], 2.0);
            }
            if hessian {
                assert_eq!(
                    tape.value_grad_and_hessian(&out, &[x]),
                    (7.0, vec![2.0], vec![vec![4.0]])
                );
            }
            tape.clear();
        }
    }

    #[test]
    fn zero_denominator_literals_keep_ieee_results_and_inactive_zeros() {
        for (num, expected) in [
            (0.0, f64::NAN),
            (1.0, f64::INFINITY),
            (-1.0, f64::NEG_INFINITY),
        ] {
            let bad = RationalJetCoeff {
                num: ScaledJetCoeff::from_f64(num),
                denom: 0,
            };
            assert_same(bad.to_f64(), expected);
            let term = RationalJet2Term {
                grad: [bad],
                hess: [[bad]],
            };
            let d = Dual::<3>::lift_jet2_rational(&[Dual::variable(0.0, 0)], 7.0, &term);
            let dd = Dual2::<3>::lift_jet2_rational(&[Dual2::variable(0.0, 0)], 7.0, &term);
            let mut tape = ArenaTape::new();
            tape.enable_hessian();
            let constant = TapeVar::lift_jet2_rational(&[TapeVar::from_f64(0.0)], -0.0, &term);
            assert_eq!(constant.idx, CONST_IDX);
            assert_same(constant.val, -0.0);
            assert_eq!(tape.len(), 0);
            let vars = core::array::from_fn::<_, 3, _>(|_| tape.input(0.0));
            tape.set_mark();
            let out = tape.record_jet2_rational_terms(&[vars[0]], 7.0, &[term]);
            let reverse = reverse_paths(&tape, out);
            let (_, grad, hess) = tape.value_grad_and_hessian(&out, &vars);
            for i in 0..3 {
                let g = if i == 0 { expected } else { 0.0 };
                for actual in [d.d[i], dd.d1[i], grad[i]] {
                    assert_same(actual, g);
                }
                for adjoints in &reverse {
                    assert_same(adjoints[vars[i].idx as usize], g);
                }
                for j in 0..3 {
                    let h = if i == 0 && j == 0 { expected } else { 0.0 };
                    assert_same(dd.d2[i][j], h);
                    assert_same(hess[i][j], h);
                }
            }
            tape.clear();
        }
    }

    #[test]
    fn exceptional_adjoints_keep_rational_row_and_term_grouping() {
        let c = coeff(1.0, 0.0, 0, 3);
        for grouping in 0..3 {
            let mut terms = [RationalJet2Term::<2>::zero(); 2];
            terms[0].hess[0][0] = c;
            if grouping == 2 {
                terms[0].hess[1][1] = -c;
            } else {
                terms[0].hess[1][1] = c;
                let opposite = usize::from(grouping == 1);
                terms[opposite].hess[0][1] = -c;
                terms[opposite].hess[1][0] = -c;
            }
            let terms = &terms[..if grouping == 1 { 2 } else { 1 }];
            for weight in [0.0, 1.0, f64::INFINITY, f64::NEG_INFINITY, f64::NAN] {
                // Unit-curvature seeds contract each row before its outgoing bar;
                // cancelling rows/terms first would hide the required inf - inf -> NaN.
                let x = Dual2::<1>::variable(0.0, 0);
                let curved = x * x * 0.5;
                let mut expected = Dual2::zero();
                for term in terms {
                    for row in term.hess {
                        let row_jet = RationalJet2Term {
                            grad: row,
                            hess: [[RationalJetCoeff::ZERO; 2]; 2],
                        };
                        expected +=
                            Dual2::lift_jet2_rational(&[curved, curved], 0.0, &row_jet) * weight;
                    }
                }
                assert_same(expected.d1[0], 0.0);
                assert_same(
                    expected.d2[0][0],
                    if grouping != 0 && !weight.is_finite() {
                        f64::NAN
                    } else {
                        0.0
                    },
                );
                let mut tape = ArenaTape::new();
                tape.enable_hessian();
                let x = tape.input(0.0);
                tape.set_mark();
                let jet = tape.record_jet2_rational_terms(&[x, x], 0.0, terms);
                let out = tape.record_unary(jet, 0.0, weight);
                for adjoints in reverse_paths(&tape, out) {
                    assert_same(adjoints[x.idx as usize], expected.d1[0]);
                }
                let (_, grad, hess) = tape.value_grad_and_hessian(&out, &[x]);
                assert_same(grad[0], expected.d1[0]);
                assert_same(hess[0][0], expected.d2[0][0]);
                tape.clear();
            }
        }
    }
}

mod core_scalar_repairs {
    use ql_ad::*;
    fn close(x: f64, y: f64, tol: f64) {
        assert!((x - y).abs() <= tol * y.abs().max(1.0), "{x:e} != {y:e}");
    }
    #[test]
    fn quotient_primal_matches_native_division_for_all_seeds() {
        for (a, b) in [
            (1.5_f64, 10.0),
            (5.125, 100.0),
            (-0.055_f64.next_down(), 0.055),
            (7.507922310509861e307, 0.417642041620462),
            (0.1, 7.0),
            (0.1, 3e50),
            (1e-300, 1e-310),
            (1e300, 1e300),
            (0.0, 7.0),
            (-0.0, 7.0),
            (1.0, f64::INFINITY),
            (1.0, 0.0),
            (1.0, 2.0_f64.powi(128).next_up()),
        ] {
            let expected = (a / b).to_bits();
            for seed in [0.0, -0.0, 1.0, 1e308, 1e-310, f64::INFINITY, f64::NAN] {
                let x = Dual { val: a, d: [seed] };
                let y = Dual { val: b, d: [seed] };
                let mut assigned = x;
                assigned /= y;
                for q in [x / y, x / b, a / y, assigned] {
                    assert_eq!(q.val.to_bits(), expected);
                }
                let x2 = Dual2 {
                    val: a,
                    d1: [seed],
                    d2: [[seed]],
                };
                let y2 = Dual2 {
                    val: b,
                    d1: [seed],
                    d2: [[seed]],
                };
                let mut assigned2 = x2;
                assigned2 /= y2;
                for q in [x2 / y2, x2 / b, a / y2, assigned2] {
                    assert_eq!(q.val.to_bits(), expected);
                }
            }
        }
    }

    #[test]
    fn quotient_primal_overflow_preserves_finite_reciprocal_derivatives() {
        let a = Dual2 {
            val: 7.507922310509861e307,
            d1: [1.3],
            d2: [[0.9]],
        };
        let b = 0.417642041620462;
        let expected = a * (1.0 / b);
        assert!(expected.val.is_finite());
        let q = a / Dual2::from_value(b);
        assert_eq!(q.val, f64::INFINITY);
        assert_eq!(q.d1, expected.d1);
        assert_eq!(q.d2, expected.d2);
    }
    #[test]
    fn stable_forward_primitives_match_scalar_and_analytic_jets() {
        for x in [-0.001_f64, 0.001] {
            for x in [x.next_down(), x, x.next_up()] {
                let a = Dual2::<2> {
                    val: x,
                    d1: [2.0, -3.0],
                    d2: [[1.0, 4.0], [4.0, 5.0]],
                };
                let e = a.exp_m1();
                let l = a.ln_1p();
                assert_eq!(e.val.to_bits(), x.exp_m1().to_bits());
                assert_eq!(l.val.to_bits(), x.ln_1p().to_bits());
                for i in 0..2 {
                    for j in 0..2 {
                        close(
                            e.d2[i][j],
                            x.exp() * (a.d2[i][j] + a.d1[i] * a.d1[j]),
                            2e-15,
                        );
                        close(
                            l.d2[i][j],
                            a.d2[i][j] / (1.0 + x) - a.d1[i] * a.d1[j] / (1.0 + x).powi(2),
                            2e-15,
                        );
                    }
                }
            }
        }
        for x in [
            0.0,
            -0.0,
            f64::from_bits(1),
            -f64::from_bits(1),
            f64::INFINITY,
            f64::NEG_INFINITY,
            f64::NAN,
            -1.0,
            -2.0,
        ] {
            let a = Dual::<1>::from_value(x);
            let b = Dual2::<1>::from_value(x);
            for (actual, expected) in [
                (a.exp_m1().val, x.exp_m1()),
                (b.exp_m1().val, x.exp_m1()),
                (a.ln_1p().val, x.ln_1p()),
                (b.ln_1p().val, x.ln_1p()),
            ] {
                if expected.is_nan() {
                    assert!(actual.is_nan());
                } else {
                    assert_eq!(actual.to_bits(), expected.to_bits());
                }
            }
            assert_eq!(a.exp_m1().d, [0.0]);
            assert_eq!(b.exp_m1().d2, [[0.0]]);
        }
    }
    #[test]
    fn forward_primitives_rescue_composed_extreme_lanes() {
        let e = Dual2::<1> {
            val: 720.0,
            d1: [1e-300],
            d2: [[1e-300]],
        }
        .exp_m1();
        let expected = (720.0_f64 - 500.0).exp() * (500.0_f64.exp() * 1e-300);
        close(e.d1[0], expected, 2e-14);
        close(e.d2[0][0], expected, 2e-14);
        let e = Dual2::<1> {
            val: -800.0,
            d1: [1e200],
            d2: [[0.0]],
        }
        .exp_m1();
        close(
            e.d1[0],
            (-400.0_f64).exp() * 1e200 * (-400.0_f64).exp(),
            2e-14,
        );
        close(e.d2[0][0], ((-400.0_f64).exp() * 1e200).powi(2), 2e-14);
        let u = 1.0 + (-1.0_f64).next_up();
        let l = Dual2::<2> {
            val: (-1.0_f64).next_up(),
            d1: [1e308, 1e-308],
            d2: [[0.0; 2]; 2],
        }
        .ln_1p();
        close(l.d2[0][1], -1e308 * 1e-308 / u / u, 2e-14);
        let l = Dual2::<1> {
            val: 1e308,
            d1: [1e308],
            d2: [[1e308]],
        }
        .ln_1p();
        close(l.d1[0], 1.0, 1e-15);
        close(l.d2[0][0], 0.0, 1e-15);
    }
    #[test]
    fn penman_zero_cost_and_immediate_terminal_policy_have_no_singularities() {
        let c = Dual2::<1>::from_value;
        // The first dividend is ten, then a shrinking book pays ten,
        // nine, ... forever. At a zero cost of equity these total 110.
        let mut s = PenmanDamodaranResidualIncomeIerpSpec {
            initial_book_value: c(100.),
            forecast_roe_schedule: vec![c(0.1)],
            payout_ratio_schedule: vec![c(1.)],
            terminal_roe: c(0.),
            terminal_growth_rate: c(-0.1),
            risk_free_rate: c(0.),
            equity_beta: c(1.),
            observed_market_price: Dual2::variable(110., 0),
        };
        let result = try_solve_penman_damodaran_riv_aeg_and_implied_erp_ift(&s).unwrap();
        close(result.implied_cost_of_equity.val, 0., 1e-14);
        for value in [
            result.ohlson_juettner_aeg_value,
            result.ddm_intrinsic_value,
            result.riv_intrinsic_value,
        ] {
            close(value.val, 110., 1e-12);
            close(value.d1[0], 1., 1e-12);
            close(value.d2[0][0], 0., 1e-12);
        }

        s.terminal_roe = c(0.12);
        s.terminal_growth_rate = c(0.02);
        for price in [150., 1e13] {
            s.observed_market_price = Dual2::variable(price, 0);
            s.forecast_roe_schedule.clear();
            s.payout_ratio_schedule.clear();
            let now = try_solve_penman_damodaran_riv_aeg_and_implied_erp_ift(&s).unwrap();
            // Pulling one period of the same perpetuity into the explicit
            // forecast cannot affect either the cost of equity or its jet.
            s.forecast_roe_schedule.push(s.terminal_roe);
            s.payout_ratio_schedule.push(c(1. - 0.02 / 0.12));
            let year = try_solve_penman_damodaran_riv_aeg_and_implied_erp_ift(&s).unwrap();
            for report in [now, year] {
                let r = report.implied_cost_of_equity;
                close(r.val, 0.02 + 10. / price, 2e-15);
                close(r.d1[0] * price * price, -10., 2e-12);
                close(r.d2[0][0] * price.powi(3), 20., 2e-12);
                close(report.riv_intrinsic_value.val / price, 1., 2e-14);
                close(report.ddm_intrinsic_value.val / price, 1., 2e-14);
            }
        }
    }

    #[test]
    fn penman_terminal_growth_uses_the_unrounded_cost_spread() {
        let c = Dual2::<2>::from_value;
        for g in [0.1_f64, -0.5, (-1_f64).next_up()] {
            let growth = Dual2::variable(g, 0);
            let price = Dual2::variable(80., 1);
            let mut s = PenmanDamodaranResidualIncomeIerpSpec {
                initial_book_value: c(100.),
                forecast_roe_schedule: vec![],
                payout_ratio_schedule: vec![],
                terminal_roe: c(g.next_up()),
                terminal_growth_rate: growth,
                risk_free_rate: c(g),
                equity_beta: c(1.),
                observed_market_price: price,
            };
            // r = g + (ROE-g) B/P. The rounded r equals ROE, but
            // the residual income is negative and RIV is below book.
            let r = try_solve_penman_damodaran_riv_aeg_and_implied_erp_ift(&s).unwrap();
            close(r.riv_intrinsic_value.val, 80., 1e-12);
            close(r.riv_ddm_clean_surplus_error.val, 0., 1e-12);
            close(r.implied_erp.val / (g.next_up() - g), 1.25, 1e-14);
            close(r.implied_erp.d1[0], -0.25, 1e-13);
            close(r.implied_erp.d2[0][0], 0., 1e-13);
            let dg = r.d_ierp_d_terminal_growth;
            close(dg.val, -0.25, 1e-13);
            close(dg.d1[0], 0., 1e-13);
            close(dg.d1[1], 100. / 80_f64.powi(2), 1e-13);

            if g < -0.9 {
                // With one forecast and no dividend B1=100δ, δ=1+g.
                // (r-g)(1+r)=100δ(ROE-g)/P. The same spread 5δ/4
                // gives P=1600/45. Differentiation gives −9/56.
                s.forecast_roe_schedule.push(c(g));
                s.payout_ratio_schedule.push(c(0.));
                s.observed_market_price = c(1600. / 45.);
                let r = try_solve_penman_damodaran_riv_aeg_and_implied_erp_ift(&s).unwrap();
                close(r.riv_intrinsic_value.val, 1600. / 45., 1e-13);
                close(r.ddm_intrinsic_value.val, 1600. / 45., 1e-13);
                close(r.implied_erp.val / (1. + g), 1.25, 1e-14);
                close(r.implied_erp.d1[0], -9. / 56., 1e-13);
                close(r.d_ierp_d_terminal_growth.val, -9. / 56., 1e-13);
            }
        }
    }

    #[test]
    fn penman_calibrated_marks_keep_the_observed_quote_jet_near_terminal_growth() {
        let c = Dual2::<2>::from_value;
        let quote = Dual2::variable(3.5e11, 0);
        let growth = Dual2::variable(-0.2, 1);
        let s = PenmanDamodaranResidualIncomeIerpSpec {
            initial_book_value: c(1.),
            forecast_roe_schedule: vec![],
            payout_ratio_schedule: vec![],
            terminal_roe: c(0.15),
            terminal_growth_rate: growth,
            risk_free_rate: c(0.03),
            equity_beta: c(1.2),
            observed_market_price: quote,
        };
        let r = try_solve_penman_damodaran_riv_aeg_and_implied_erp_ift(&s).unwrap();
        for value in [
            r.riv_intrinsic_value,
            r.ddm_intrinsic_value,
            r.ohlson_juettner_aeg_value,
        ] {
            assert_eq!(value.d1, quote.d1);
            assert_eq!(value.d2, quote.d2);
        }
        assert_eq!(
            r.riv_ddm_clean_surplus_error.val,
            (r.riv_intrinsic_value.val - r.ddm_intrinsic_value.val).abs()
        );
    }

    #[test]
    fn penman_checked_root_retains_price_growth_beta_mixed_hessians() {
        let c = Dual2::<3>::from_value;
        let price = Dual2::variable(150.0, 0);
        let growth = Dual2::variable(0.02, 1);
        let beta = Dual2::variable(1.2, 2);
        let spec = PenmanDamodaranResidualIncomeIerpSpec {
            initial_book_value: c(100.0),
            forecast_roe_schedule: vec![c(0.12)],
            payout_ratio_schedule: vec![c(1.0) - growth / 0.12],
            terminal_roe: c(0.12),
            terminal_growth_rate: growth,
            risk_free_rate: c(0.03),
            equity_beta: beta,
            observed_market_price: price,
        };
        let out = try_solve_penman_damodaran_riv_aeg_and_implied_erp_ift(&spec).unwrap();
        let expected = (growth + (c(0.12) - growth) * 100.0 / price - 0.03) / beta;
        close(out.implied_erp.val, expected.val, 2e-13);
        for i in 0..3 {
            close(out.implied_erp.d1[i], expected.d1[i], 2e-12);
            for j in 0..3 {
                close(out.implied_erp.d2[i][j], expected.d2[i][j], 2e-12);
            }
        }
        let mut invalid = spec;
        invalid.equity_beta = c(0.0);
        assert!(try_solve_penman_damodaran_riv_aeg_and_implied_erp_ift(&invalid).is_err());
    }
    #[test]
    fn derivative_order_demand_and_plain_tape_lifetimes() {
        assert!(!f64::needs_second_order());
        assert!(!Dual::<4>::needs_second_order());
        assert!(Dual2::<1>::needs_second_order());
        assert!(TapeVar::needs_second_order());
        let guard = TapeScope::guard();
        let x = TapeScope::with_active(|t| t.input(2.0));
        let y = x * x;
        assert!(!TapeVar::needs_second_order());
        {
            let _nested = TapeScope::guard_with_hessian();
            assert!(TapeVar::needs_second_order());
        }
        let mut tape = guard.stop().unwrap();
        assert_eq!(tape.gradient_from(y).gradient(x), 4.0);
        tape.set_mark();
        tape.rewind_to_mark();
        tape.clear();
        assert_eq!(tape.ops.capacity(), 0);
        assert!(ArenaTape::<f64>::try_new().unwrap().tape_id != 0);
    }
}

#[test]
fn external_jet_tags_never_masquerade_as_plain_inputs() {
    let tag = f64::from_bits(0x3ff0_4a45_5432_0000);
    let tape = ArenaTape {
        ops: vec![OpRecord {
            lhs: CONST_IDX,
            rhs: CONST_IDX,
            w_lhs: tag,
            w_rhs: f64::from_bits(17),
        }],
        mark: 0,
        active: false,
        tape_id: 999_998,
    };
    let out = TapeVar {
        val: 0.0,
        idx: 0,
        tape_id: tape.tape_id,
    };
    assert!(
        std::panic::catch_unwind(|| {
            let mut adjoints = [1.0];
            tape.propagate_range(&mut adjoints, 1, 0);
        })
        .is_err()
    );
    assert!(std::panic::catch_unwind(|| tape.gradient_from(out)).is_err());
    let mut plain = ArenaTape::new();
    let x = plain.input(0.0);
    let y = plain.record_unary(x, 0.0, tag);
    assert_eq!(plain.gradient_from(y).gradient(x), tag);
    plain.clear();
}

mod dynamic_jet {
    use super::*;
    use std::cell::Cell;

    const WIDTH: usize = 80;
    const FINITE: f64 = 1.541_610_359_332_082e308;

    fn grad(a: usize) -> ScaledJetCoeff {
        match a {
            0 => ScaledJetCoeff::from_f64(16.0).scale_exp2(1023),
            32 => ScaledJetCoeff::from_f64(-16.0).scale_exp2(1023),
            79 => ScaledJetCoeff::from_f64(FINITE),
            _ => ScaledJetCoeff::ZERO,
        }
    }

    fn hess(a: usize, b: usize) -> ScaledJetCoeff {
        match (a, b) {
            (0, 0) | (32, 32) => ScaledJetCoeff::from_f64(16.0).scale_exp2(1023),
            (0, 32) | (32, 0) => ScaledJetCoeff::from_f64(-24.0).scale_exp2(1023),
            (79, 79) => ScaledJetCoeff::from_f64(FINITE),
            _ => ScaledJetCoeff::ZERO,
        }
    }

    fn inputs<T: Real>(x: T) -> Vec<T> {
        let mut inputs = vec![x; WIDTH];
        inputs[0] += x * x * 0.5;
        inputs
    }

    #[test]
    fn closing_a_guard_in_a_jet_callback_restores_the_outer_recording() {
        let _outer = TapeScope::guard_with_hessian();
        let x = TapeScope::with_active(|t| t.input(2.0));
        let inner = Cell::new(Some(TapeScope::guard()));
        let y = TapeScope::with_active(|t| t.input(3.0));
        TapeVar::lift_jet2_fn(
            &[y],
            9.0,
            |_| {
                assert!(!TapeVar::needs_second_order());
                drop(inner.take());
                ScaledJetCoeff::from_f64(6.0)
            },
            |_, _| unreachable!(),
        );
        assert!(TapeScope::try_gradient_from(y).is_none());
        assert_eq!(TapeScope::gradient_from(x * x).gradient(x), 4.0);
    }

    #[test]
    fn panicking_jet_callbacks_leave_no_partial_operation() {
        for hessian in [false, true] {
            let _guard = if hessian {
                TapeScope::guard_with_hessian()
            } else {
                TapeScope::guard()
            };
            let x = TapeScope::with_active(|t| t.input(2.0));
            TapeScope::set_mark();
            let failed = std::panic::catch_unwind(|| {
                TapeVar::lift_jet2_fn(
                    &[x],
                    4.0,
                    |_| {
                        assert!(hessian, "gradient failed");
                        ScaledJetCoeff::from_f64(4.0)
                    },
                    |_, _| panic!("Hessian failed"),
                )
            });
            assert!(failed.is_err());
            assert_eq!(TapeScope::with_active(|t| (t.len(), t.mark())), (1, 1));
            assert_eq!(TapeScope::gradient_from(x * x).gradient(x), 4.0);
        }
    }

    #[test]
    fn unbounded_contraction_keeps_gradient_curvature_and_hessian_wide() {
        // Each diagonal tile exceeds 1e309; the cross-tile sum is below -2e309.
        // Input curvature contributes another 16 * 2^1023, leaving FINITE.
        assert_eq!(hess(0, 0).to_f64(), f64::INFINITY);
        assert_eq!(hess(0, 32).to_f64(), f64::NEG_INFINITY);
        assert_eq!(
            f64::lift_jet2_fn(&[f64::NAN; WIDTH], -0.0, |_| panic!(), |_, _| panic!()).to_bits(),
            (-0.0_f64).to_bits()
        );
        let calls = (0..WIDTH).map(|_| Cell::new(0)).collect::<Vec<_>>();
        let gradient = |a: usize| {
            calls[a].set(calls[a].get() + 1);
            grad(a)
        };
        let d = Dual::lift_jet2_fn(
            &inputs(Dual::<2> {
                val: 0.0,
                d: [1.0, 0.5],
            }),
            -0.0,
            gradient,
            |_, _| panic!("first-order lift requested a Hessian"),
        );
        assert_eq!(d.val.to_bits(), (-0.0_f64).to_bits());
        assert_eq!(d.d, [FINITE, FINITE * 0.5]);
        assert!(calls.iter().all(|c| c.replace(0) == 1));
        let pairs = (0..WIDTH * WIDTH).map(|_| Cell::new(0)).collect::<Vec<_>>();
        let dd = Dual2::lift_jet2_fn(
            &inputs(Dual2::<2> {
                val: 0.0,
                d1: [1.0, 0.5],
                d2: [[0.0; 2]; 2],
            }),
            -0.0,
            gradient,
            |a, b| {
                let count = &pairs[a * WIDTH + b];
                count.set(count.get() + 1);
                hess(a, b)
            },
        );
        assert_eq!(dd.val.to_bits(), (-0.0_f64).to_bits());
        assert_eq!(dd.d1, d.d);
        assert_eq!(
            dd.d2,
            [[FINITE, FINITE * 0.5], [FINITE * 0.5, FINITE * 0.25]]
        );
        assert!(calls.iter().all(|c| c.get() == 1));
        assert!(pairs.iter().all(|c| c.get() == 1));
    }

    #[test]
    fn unbounded_tape_single_op_checkpoints_clones_rewind_and_clear() {
        for hessian in [false, true] {
            let guard = if hessian {
                TapeScope::guard_with_hessian()
            } else {
                TapeScope::guard()
            };
            let x = TapeScope::with_active(|t| t.input(0.0));
            let args = inputs(x);
            TapeScope::set_mark();
            let before = TapeScope::with_active(|t| t.len());
            let h = |a, b| {
                assert!(hessian, "plain tape requested a Hessian");
                hess(a, b)
            };
            let out = TapeVar::lift_jet2_fn(&args, -0.0, grad, h);
            let mut tape = guard.stop().unwrap();
            assert_eq!(tape.len(), before + 1);
            assert_eq!(out.val.to_bits(), (-0.0_f64).to_bits());
            assert_eq!(tape.gradient_from(out).gradient(x), FINITE);
            if hessian {
                let (_, g, h) = tape.value_grad_and_hessian(&out, &[x]);
                assert_eq!(g, [FINITE]);
                assert_eq!(h, [vec![FINITE]]);
            }
            let mut adj = vec![0.0; tape.len()];
            adj[out.idx as usize] = 1.0;
            tape.propagate_to_mark(&mut adj);
            assert_eq!(adj[args[0].idx as usize], f64::INFINITY);
            assert_eq!(adj[x.idx as usize], f64::NEG_INFINITY);
            let mut copy = tape.clone();
            let mut copied_adj = adj.clone();
            copy.rewind_to_mark();
            copy.propagate_mark_to_start(&mut copied_adj);
            assert_eq!(copied_adj[x.idx as usize], FINITE);
            copy.clear();
            tape.propagate_mark_to_start(&mut adj);
            assert_eq!(adj[x.idx as usize], FINITE);
            tape.rewind_to_mark();
            let replacement = tape.record_jet2_fn(&args, 7.0, grad, h);
            assert_eq!(tape.len(), before + 1);
            assert_eq!(tape.gradient_from(replacement).gradient(x), FINITE);
            if hessian {
                assert_eq!(
                    tape.value_grad_and_hessian(&replacement, &[x]).2,
                    [vec![FINITE]]
                );
            }
            tape.clear();
            assert!(tape.is_empty() && !tape.hessian_enabled());
        }
    }

    #[test]
    fn callbacks_skip_only_inactive_seeds_and_preserve_nan_lanes() {
        let constants = [TapeVar::from_f64(f64::NAN); WIDTH];
        let out = TapeVar::lift_jet2_fn(&constants, -0.0, |_| panic!(), |_, _| panic!());
        assert_eq!(
            (out.idx, out.val.to_bits()),
            (CONST_IDX, (-0.0_f64).to_bits())
        );
        let mut tape = ArenaTape::new();
        let out = tape.record_jet2_fn(&constants, 7.0, |_| panic!(), |_, _| panic!());
        assert_eq!(
            (out.idx, tape.len(), tape.ops.capacity()),
            (CONST_IDX, 0, 0)
        );
        let args = [
            Dual2::<2>::from_value(0.0),
            Dual2 {
                val: 0.0,
                d1: [1.0, 0.0],
                d2: [[0.0; 2]; 2],
            },
            Dual2 {
                val: 0.0,
                d1: [0.0; 2],
                d2: [[2.0, 0.0], [0.0, 0.0]],
            },
            Dual2 {
                val: 0.0,
                d1: [0.0, f64::NAN],
                d2: [[0.0; 2]; 2],
            },
        ];
        let calls = [const { Cell::new(0) }; 4];
        let gradient = |a: usize| {
            calls[a].set(calls[a].get() + 1);
            ScaledJetCoeff::from_f64(1.0)
        };
        let pairs = [const { Cell::new(0) }; 16];
        let dd = Dual2::lift_jet2_fn(&args, 3.0, gradient, |a, b| {
            assert!([1, 3].contains(&a) && [1, 3].contains(&b));
            pairs[a * 4 + b].set(pairs[a * 4 + b].get() + 1);
            ScaledJetCoeff::from_f64(1.0)
        });
        assert_eq!((dd.d1[0], dd.d2[0][0]), (1.0, 3.0));
        assert!(dd.d1[1].is_nan() && dd.d2[1][1].is_nan());
        assert!(calls.iter().all(|c| c.replace(0) == 1));
        assert_eq!(pairs.iter().map(Cell::get).sum::<usize>(), 4);
        assert!(pairs.iter().all(|c| c.get() <= 1));
        let d = Dual::lift_jet2_fn(
            &args.map(|x| Dual {
                val: x.val,
                d: x.d1,
            }),
            3.0,
            gradient,
            |_, _| panic!(),
        );
        assert_eq!(d.d[0], 1.0);
        assert!(d.d[1].is_nan());
        assert_eq!(calls.map(|c| c.get()), [0, 1, 0, 1]);
        let empty = Dual2::<2>::lift_jet2_fn(&[], -0.0, |_| panic!(), |_, _| panic!());
        assert_eq!(empty.d1, [0.0; 2]);
        assert_eq!(empty.d2, [[0.0; 2]; 2]);
        assert_eq!(empty.val.to_bits(), (-0.0_f64).to_bits());
    }

    #[test]
    fn duplicate_hessian_rows_retain_ieee_special_outgoing_adjoints() {
        for split_rows in [false, true] {
            for weight in [1.0, f64::INFINITY, f64::NEG_INFINITY, f64::NAN] {
                let mut tape = ArenaTape::new();
                tape.enable_hessian();
                let x = tape.input(0.0);
                let out = tape.record_jet2_fn(
                    &[x, x, TapeVar::zero()],
                    0.0,
                    |a| {
                        assert!(a < 2);
                        ScaledJetCoeff::ZERO
                    },
                    |a, b| {
                        assert!(a < 2 && b < 2);
                        ScaledJetCoeff::from_f64(match (a, b) {
                            (0, 0) => 1.0,
                            (0, 1) if !split_rows => -1.0,
                            (1, 1) if split_rows => -1.0,
                            _ => 0.0,
                        })
                    },
                );
                let out = tape.record_unary(out, 0.0, weight);
                let mut copy = tape.clone();
                tape.clear();
                let (_, g, h) = copy.value_grad_and_hessian(&out, &[x]);
                assert_eq!(g, [0.0]);
                if split_rows && !weight.is_finite() {
                    assert!(h[0][0].is_nan());
                } else {
                    assert_eq!(h, [vec![0.0]]);
                }
                copy.clear();
            }
        }
    }
}

fn pow_close(actual: f64, expected: f64) {
    assert!(
        actual == expected || (actual / expected - 1.).abs() < 1e-13,
        "{actual:e} vs {expected:e}"
    );
}

#[test]
fn positive_power_curvature_scales_before_applying_the_seeds() {
    // The last four cases use exact powers of two, including zero and infinite primals.
    for (x, p, seed, grad, hess) in [
        (
            1e-298,
            0.8,
            1e-98,
            3.184857364427882e-39,
            -6.369714728855762e160,
        ),
        (
            2f64.powi(-1000),
            -0.75,
            2f64.powi(-1000),
            -0.75 * 2f64.powi(750),
            1.3125 * 2f64.powi(750),
        ),
        (
            2f64.powi(1000),
            -0.75,
            2f64.powi(1000),
            -0.75 * 2f64.powi(-750),
            1.3125 * 2f64.powi(-750),
        ),
        (
            2f64.powi(-800),
            1.5,
            2f64.powi(100),
            1.5 * 2f64.powi(-300),
            0.75 * 2f64.powi(600),
        ),
        (
            2f64.powi(800),
            1.5,
            2f64.powi(-100),
            1.5 * 2f64.powi(300),
            0.75 * 2f64.powi(-600),
        ),
    ] {
        let first = (Dual::<1>::variable(0., 0) * seed + x).powf(p);
        let second = (Dual2::<1>::variable(0., 0) * seed + x).powf(p);
        let scope = TapeScope::guard_with_hessian();
        let z = TapeScope::with_active(|tx| tx.input(0.));
        let power = (z * seed + x).powf(p);
        let (value, g, h) = scope.stop().unwrap().value_grad_and_hessian(&power, &[z]);
        for v in [first.val, second.val, value] {
            assert_eq!(v, x.powf(p));
        }
        for a in [first.d[0], second.d1[0], g[0]] {
            pow_close(a, grad);
        }
        for a in [second.d2[0][0], h[0][0]] {
            pow_close(a, hess);
        }
    }
}

#[test]
fn active_power_keeps_mixed_curvature_when_the_primal_underflows() {
    let x = 2f64.powi(-800);
    let scale = 2f64.powi(100);
    let p = 1.5;
    let q = 2f64.powi(400);
    let z = Dual2::<2>::variable;
    let y = (z(0., 0) * scale + x).pow(z(0., 1) * q + p);
    let scope = TapeScope::guard_with_hessian();
    let [u, v] = TapeScope::with_active(|t| [t.input(0.), t.input(0.)]);
    let out = (u * scale + x).pow(v * q + p);
    let (price, g, h) = scope.stop().unwrap().value_grad_and_hessian(&out, &[u, v]);
    assert_eq!(price, 0.);
    assert_eq!(y.val, price);
    for (a, b, expected) in [
        (y.d1[0], g[0], p * 2f64.powi(-300)),
        (y.d1[1], g[1], x.ln() * 2f64.powi(-800)),
        (y.d2[0][0], h[0][0], 0.75 * 2f64.powi(600)),
        (y.d2[0][1], h[0][1], p.mul_add(x.ln(), 1.) * 2f64.powi(100)),
        (y.d2[1][1], h[1][1], x.ln().powi(2) * 2f64.powi(-400)),
    ] {
        pow_close(a, expected);
        pow_close(b, expected);
    }
}

#[test]
fn pow_small_base_near_unit_exponent_avoids_second_order_cancellation() {
    let x0 = 1e-20_f64;
    let ln_x = x0.ln();
    for (q, sign) in [
        (1.0, 1.0),
        (1.0 - 1e-7, 1.0),
        (1.0 + 1e-7, 1.0),
        (1e-8, 1.0),
        (1.0, -1.0),
    ] {
        let g = if q == 1.0 { x0 } else { x0.powf(q) };
        let x_pm1 = if q == 1.0 { 1.0 } else { g / x0 };
        let fx = if q == 1.0 { 1.0 } else { q * x_pm1 };
        let fp = g * ln_x;
        let fxx = if q == 1.0 {
            0.0
        } else {
            q * (q - 1.0) * (x_pm1 / x0)
        };
        let fxp = x_pm1 * q.mul_add(ln_x, 1.0);
        let fpp = fp * ln_x;

        let xd = Dual2::<2>::variable(x0, 0);
        let pd = if sign > 0.0 {
            Dual2::<2>::variable(q, 1)
        } else {
            Dual2::<2>::from_value(2.0) - Dual2::<2>::variable(1.0, 1)
        };
        let zd = xd.pow(pd);

        let guard = TapeScope::guard_with_hessian();
        let [xt, yt] =
            TapeScope::with_active(|t| [t.input(x0), t.input(if sign > 0.0 { q } else { 1.0 })]);
        let pt = if sign > 0.0 {
            yt
        } else {
            TapeVar::from_f64(2.0) - yt
        };
        let zt = xt.pow(pt);
        let tape = guard.stop().unwrap();
        let (tv, tg, th) = tape.value_grad_and_hessian(&zt, &[xt, yt]);

        assert_eq!(zd.val, g);
        assert_eq!(tv, g);
        if q == 1.0 {
            assert_eq!(zd.d2[0][0], 0.0);
            assert_eq!(th[0][0], 0.0);
        } else {
            assert!(((zd.d2[0][0] - fxx) / fxx).abs() < 1e-14);
            assert!(((th[0][0] - fxx) / fxx).abs() < 1e-14);
        }
        assert!(((zd.d1[0] - fx) / fx).abs() < 1e-14);
        assert!(((tg[0] - fx) / fx).abs() < 1e-14);
        assert!(((zd.d1[1] - sign * fp) / (sign * fp)).abs() < 1e-14);
        assert!(((tg[1] - sign * fp) / (sign * fp)).abs() < 1e-14);
        assert!(((zd.d2[0][1] - sign * fxp) / (sign * fxp)).abs() < 1e-14);
        assert!(((zd.d2[1][0] - sign * fxp) / (sign * fxp)).abs() < 1e-14);
        assert!(((th[0][1] - sign * fxp) / (sign * fxp)).abs() < 1e-14);
        assert!(((th[1][0] - sign * fxp) / (sign * fxp)).abs() < 1e-14);
        assert!(((zd.d2[1][1] - fpp) / fpp).abs() < 1e-14);
        assert!(((th[1][1] - fpp) / fpp).abs() < 1e-14);
    }
}

#[test]
fn closing_a_suspended_guard_preserves_the_active_tape() {
    let original = TapeScope::guard();
    let first = TapeScope::with_active(|t| t.input(1.0));
    let outer = TapeScope::guard_with_hessian();
    let x = TapeScope::with_active(|t| t.input(3.0));
    let square = x * x;
    let middle = TapeScope::guard();
    let inner = TapeScope::guard();
    let y = TapeScope::with_active(|t| t.input(2.0));
    let mut detached = outer.stop().unwrap();
    TapeScope::with_active(|_| drop(middle));
    assert_eq!(detached.tape_id, x.tape_id);
    let (_, grad, hess) = detached.value_grad_and_hessian(&square, &[x]);
    assert_eq!((grad[0], hess[0][0]), (6.0, 2.0));
    detached.clear();
    assert_eq!(TapeScope::gradient_from(y * y).gradient(y), 4.0);
    assert_eq!(inner.stop().unwrap().tape_id, y.tape_id);
    let borrowed = TapeScope::guard();
    TapeScope::with_active(|t| {
        assert!(borrowed.stop().is_none());
        t.input(4.0);
    });
    assert_eq!(original.stop().unwrap().tape_id, first.tape_id);
    assert!(TapeScope::stop_recording().is_none());
}

#[test]
fn clearing_a_tape_invalidates_old_variables_even_at_reused_indices() {
    let guard = TapeScope::guard_with_hessian();
    let old = TapeScope::with_active(|t| t.input(1.0));
    TapeScope::set_mark();
    let result = TapeScope::rollback_on_err(|| {
        TapeScope::with_active(|t| {
            t.clear();
            t.input(2.0);
            t.input(3.0);
        });
        Err::<(), _>("reset")
    });
    assert_eq!(result, Err("reset"));
    let mut tape = guard.stop().unwrap();
    assert_eq!((tape.len(), tape.mark()), (2, 0));
    assert!(tape.try_gradient_from(old).is_none());
    tape.truncate_to(1, 2);
    assert_eq!(tape.mark(), 1);
}

#[test]
fn value_and_gradient_isolates_nested_prices_and_unwinds() {
    let guard = TapeScope::guard_with_hessian();
    let outer = TapeScope::with_active(|t| t.input(3.));
    let constant = TapeScope::value_and_gradient(&[1., 2.], |_| TapeVar::from_f64(7.));
    assert_eq!(constant, (7., vec![0., 0.]));
    let result = TapeScope::value_and_gradient(&[3., 2., 3.], |v| v[2] * v[0] + v[1] * v[1]);
    assert_eq!(result, (13., vec![3., 4., 3.]));
    TapeScope::set_mark();
    let failed = TapeScope::try_value_and_gradient(&[3., 2.], |v| {
        let trial = v[0] * v[1];
        Err(trial.val)
    });
    assert_eq!(failed, Err(6.));
    assert_eq!(TapeScope::with_active(|t| (t.len(), t.mark())), (1, 1));
    assert!(std::panic::catch_unwind(|| TapeScope::value_and_gradient(&[], |_| panic!())).is_err());
    assert_eq!(TapeScope::with_active(|t| t.len()), 1);
    let out = outer * outer;
    let mut tape = guard.stop().unwrap();
    assert_eq!(
        tape.value_grad_and_hessian(&out, &[outer]),
        (9., vec![6.], vec![vec![2.]])
    );
    tape.clear();
}

#[test]
fn nested_scope_failures_leave_the_right_tape_active() {
    let _guard = TapeScope::guard();
    TapeScope::with_active(|t| t.input(1.0));
    TapeScope::set_mark();
    let state = || TapeScope::try_with_active(|t| (t.len(), t.mark()));
    assert!(std::panic::catch_unwind(|| TapeScope::guard_with_capacity(usize::MAX)).is_err());
    assert_eq!(state(), Some((1, 1)));

    let failed = TapeScope::rollback_on_err(|| {
        TapeScope::start_recording();
        TapeScope::with_active(|t| (t.input(2.0), t.input(3.0)));
        Err::<(), _>("replaced")
    });
    assert_eq!(failed, Err("replaced"));
    assert_eq!(state(), Some((2, 0)));

    TapeScope::set_mark();
    let failed = TapeScope::rollback_on_err(|| {
        TapeScope::with_active(ArenaTape::clear);
        Err::<(), _>("cleared")
    });
    assert_eq!(failed, Err("cleared"));
    assert_eq!(state(), Some((0, 0)));
}

#[test]
fn start_recording_inside_nested_guard_preserves_outer_suspended_guards_and_rejects_reentrant_borrow()
 {
    let outer = TapeScope::guard_with_hessian();
    let x = TapeScope::with_active(|t| t.input(3.0));
    let x2 = x * x;
    TapeScope::set_mark();
    let outer_id = x.tape_id;
    let outer_len = TapeScope::with_active(|t| t.len());

    // Inner guard calls start_recording/stop_recording; outer suspended guard stays intact.
    {
        let inner = TapeScope::guard();
        let _y = TapeScope::with_active(|t| t.input(1.0));
        TapeScope::start_recording_with_capacity(8);
        let z = TapeScope::with_active(|t| t.input(5.0));
        assert_ne!(z.tape_id, outer_id);
        let out_z = z * 4.0;
        assert_eq!(TapeScope::gradient_from(out_z).gradient(z), 4.0);
        let replaced = inner.stop().unwrap();
        assert_eq!(replaced.tape_id, z.tape_id);
    }

    // Outer guard and its Hessian metadata are restored intact.
    assert_eq!(
        TapeScope::with_active(|t| (t.tape_id, t.len(), t.mark())),
        (outer_id, outer_len, outer_len)
    );

    // Unwinding after inner start_recording still restores the outer suspended guard.
    let unwound = std::panic::catch_unwind(|| {
        let _inner = TapeScope::guard();
        TapeScope::start_recording();
        let _ = TapeScope::with_active(|t| t.input(7.0));
        panic!("inner failure after replacement");
    });
    assert!(unwound.is_err());
    assert_eq!(TapeScope::with_active(|t| t.tape_id), outer_id);

    // Closing a suspended outer guard while an inner guard replaced its own tape returns the
    // outer tape without disturbing the inner replacement.
    {
        let inner = TapeScope::guard();
        TapeScope::start_recording();
        let w = TapeScope::with_active(|t| t.input(2.0));
        let outer_tape = outer.stop().unwrap();
        assert_eq!(outer_tape.tape_id, outer_id);
        let (val, grad, hess) = outer_tape.value_grad_and_hessian(&x2, &[x]);
        assert_eq!((val, grad[0], hess[0][0]), (9.0, 6.0, 2.0));
        assert_eq!(TapeScope::with_active(|t| t.tape_id), w.tape_id);
        drop(inner);
    }
    assert!(TapeScope::stop_recording().is_none());

    // Reentrant start_recording / stop_recording inside with_active panics cleanly without
    // corrupting the active tape.
    let guard = TapeScope::guard();
    let keep = TapeScope::with_active(|t| t.input(4.0));
    let reentrant_start = std::panic::catch_unwind(|| {
        TapeScope::with_active(|_| {
            TapeScope::start_recording();
        });
    });
    assert!(reentrant_start.is_err());
    let reentrant_stop = std::panic::catch_unwind(|| {
        TapeScope::with_active(|_| {
            let _ = TapeScope::stop_recording();
        });
    });
    assert!(reentrant_stop.is_err());
    assert_eq!(TapeScope::gradient_from(keep * keep).gradient(keep), 8.0);
    assert_eq!(guard.stop().unwrap().tape_id, keep.tape_id);
    assert!(TapeScope::stop_recording().is_none());
}

#[test]
fn tape_scope_rollback_on_err_restores_len_mark_and_derivatives() {
    assert_eq!(TapeScope::rollback_on_err(|| Ok::<_, &str>(7)), Ok(7));
    assert_eq!(
        TapeScope::rollback_on_err(|| Err::<i32, _>("no tape")),
        Err("no tape")
    );

    let guard = TapeScope::guard_with_hessian();
    let x = TapeScope::with_active(|t| t.input(3.0));
    let y = x * x;
    TapeScope::set_mark();
    let (saved_len, saved_mark) = TapeScope::with_active(|t| (t.len(), t.mark()));

    let trial = TapeScope::probe(|| {
        let value = x * y;
        TapeScope::set_mark();
        value.val()
    });
    assert_eq!(trial, 27.0);
    assert_eq!(
        TapeScope::with_active(|t| (t.len(), t.mark())),
        (saved_len, saved_mark)
    );

    let failed = std::panic::catch_unwind(|| {
        TapeScope::rollback_on_err::<(), (), _>(|| {
            let _ = y * x;
            TapeScope::set_mark();
            panic!("valuation failed");
        })
    });
    assert!(failed.is_err());
    assert_eq!(
        TapeScope::with_active(|t| (t.len(), t.mark())),
        (saved_len, saved_mark)
    );

    let err: Result<TapeVar<f64>, &str> = TapeScope::rollback_on_err(|| {
        let z = y.exp();
        TapeScope::set_mark();
        let _extra = z * x;
        Err("aborted")
    });
    assert_eq!(err, Err("aborted"));
    assert_eq!(
        TapeScope::with_active(|t| (t.len(), t.mark())),
        (saved_len, saved_mark)
    );

    let out = TapeScope::rollback_on_err(|| Ok::<_, &str>(y + x)).unwrap();
    assert!(TapeScope::with_active(|t| t.len()) > saved_len);
    let tape = guard.stop().unwrap();
    let (val, grad, hess) = tape.value_grad_and_hessian(&out, &[x]);
    assert!((val - 12.0).abs() < 1e-12);
    assert!((grad[0] - 7.0).abs() < 1e-12);
    assert!((hess[0][0] - 2.0).abs() < 1e-12);
}

#[test]
fn ln_sqrt_atan_wide_contractions_avoid_intermediate_overflow_and_underflow() {
    let s = Dual2::<1>::variable(1.0, 0);

    // 1. Dual2::ln and Dual::ln on extreme exp(+-400 s) and exp(-715 s)
    let ln_pos = (s * 400.0).exp().ln();
    assert!((ln_pos.d1[0] - 400.0).abs() < 1e-12);
    assert_eq!(ln_pos.d2[0][0], 0.0);

    let ln_neg = (s * -400.0).exp().ln();
    assert!((ln_neg.d1[0] + 400.0).abs() < 1e-12);
    assert_eq!(ln_neg.d2[0][0], 0.0);

    let d_ln_sub = (Dual::<1>::variable(1.0, 0) * -715.0).exp().ln();
    assert!(
        d_ln_sub.d[0].is_finite() && (d_ln_sub.d[0] - (-715.0)).abs() < 1e-9,
        "Dual::ln subnormal d[0] = {}",
        d_ln_sub.d[0]
    );

    // 2. Dual2::sqrt and TapeVar::sqrt on exp(480 s) and exp(-550 s)
    for (a, exact_d2) in [
        (480.0_f64, 240.0_f64.exp() * 240.0 * 240.0),
        (-550.0_f64, (-275.0_f64).exp() * 275.0 * 275.0),
    ] {
        let sq_d2 = (s * a).exp().sqrt();
        assert!(
            ((sq_d2.d2[0][0] - exact_d2) / exact_d2).abs() < 1e-13,
            "Dual2::sqrt a={a}: got {} vs {exact_d2}",
            sq_d2.d2[0][0]
        );
        let guard = TapeScope::guard_with_hessian();
        let st = TapeScope::with_active(|t| t.input(1.0));
        let out = (st * a).exp().sqrt();
        let tape = guard.stop().unwrap();
        let (_, _, hess) = tape.value_grad_and_hessian(&out, &[st]);
        assert!(
            ((hess[0][0] - exact_d2) / exact_d2).abs() < 1e-13,
            "TapeVar::sqrt a={a}: got {} vs {exact_d2}",
            hess[0][0]
        );
    }

    // 3. Dual2::atan and TapeVar::atan on exp(185 s) (exact negative curvature)
    let exact_atan_d2 = -1.548_332_766_808_225_3e-76_f64;
    let at_d2 = (s * 185.0).exp().atan();
    assert!(
        ((at_d2.d2[0][0] - exact_atan_d2) / exact_atan_d2).abs() < 1e-13,
        "Dual2::atan 185: got {} vs {exact_atan_d2}",
        at_d2.d2[0][0]
    );
    let guard = TapeScope::guard_with_hessian();
    let st = TapeScope::with_active(|t| t.input(1.0));
    let out = (st * 185.0).exp().atan();
    let tape = guard.stop().unwrap();
    let (_, _, hess) = tape.value_grad_and_hessian(&out, &[st]);
    assert!(
        ((hess[0][0] - exact_atan_d2) / exact_atan_d2).abs() < 1e-13,
        "TapeVar::atan 185: got {} vs {exact_atan_d2}",
        hess[0][0]
    );

    // Dual::atan on exp(400 s) where 1 + x^2 overflows f64
    let at_d1 = (Dual::<1>::variable(1.0, 0) * 400.0).exp().atan();
    let exact_at_d1 = 400.0 * (-400.0_f64).exp();
    assert!(((at_d1.d[0] - exact_at_d1) / exact_at_d1).abs() < 1e-13);
}

#[test]
fn pow_unifies_negative_base_and_zero_base_active_exponent_across_ad_types() {
    // 1. Constant integer exponent on negative base matches across Dual, Dual2, TapeVar.
    let d1_const = Dual::<1>::variable(-2.0, 0).pow(Dual::<1>::from_f64(2.0));
    let d2_const = Dual2::<1>::variable(-2.0, 0).pow(Dual2::<1>::from_f64(2.0));
    assert_eq!(d1_const.val, 4.0);
    assert_eq!(d1_const.d[0], -4.0);
    assert_eq!(d2_const.val, 4.0);
    assert_eq!(d2_const.d1[0], -4.0);
    assert_eq!(d2_const.d2[0][0], 2.0);
    let d2_pure_const = Dual2::<1>::from_f64(-2.0).pow(Dual2::<1>::from_f64(2.0));
    assert_eq!(d2_pure_const.val, 4.0);

    // 2. Active exponent on negative base: consistent primal (4.0) and NaN derivative lanes.
    let d1_act = Dual::<1>::from_f64(-2.0).pow(Dual::<1>::variable(2.0, 0));
    let d2_act = Dual2::<1>::from_f64(-2.0).pow(Dual2::<1>::variable(2.0, 0));
    assert_eq!(d1_act.val, 4.0);
    assert!(d1_act.d[0].is_nan());
    assert_eq!(d2_act.val, 4.0);
    assert!(d2_act.d1[0].is_nan() && d2_act.d2[0][0].is_nan());
    let guard = TapeScope::guard_with_hessian();
    let p_tv = TapeScope::with_active(|t| t.input(2.0));
    let out_tv = TapeVar::from_f64(-2.0).pow(p_tv);
    let tape = guard.stop().unwrap();
    let (v_tv, g_tv, h_tv) = tape.value_grad_and_hessian(&out_tv, &[p_tv]);
    assert_eq!(v_tv, 4.0);
    assert!(g_tv[0].is_nan() && h_tv[0][0].is_nan());

    // 3. Base == 0 with active exponent p: mixed dx dp at p=1 is singular (-inf), not 0.0.
    let z_d2 = Dual2::<2>::variable(0.0, 0).pow(Dual2::<2>::variable(1.0, 1));
    assert_eq!(z_d2.val, 0.0);
    assert_eq!(z_d2.d1[0], 1.0);
    assert_eq!(z_d2.d1[1], 0.0);
    assert!(z_d2.d2[0][1].is_infinite() && z_d2.d2[0][1].is_sign_negative());
    assert!(z_d2.d2[1][0].is_infinite() && z_d2.d2[1][0].is_sign_negative());

    let guard = TapeScope::guard_with_hessian();
    let (x_tv, p_tv) = TapeScope::with_active(|t| (t.input(0.0), t.input(1.0)));
    let out_tv = x_tv.pow(p_tv);
    let tape = guard.stop().unwrap();
    let (v_tv, g_tv, h_tv) = tape.value_grad_and_hessian(&out_tv, &[x_tv, p_tv]);
    assert_eq!(v_tv, 0.0);
    assert_eq!(g_tv, vec![1.0, 0.0]);
    assert!(h_tv[0][1].is_infinite() && h_tv[0][1].is_sign_negative());
    assert!(h_tv[1][0].is_infinite() && h_tv[1][0].is_sign_negative());

    // At x = 0, p = 0 with active p, dp is singular (-inf), not 0.0.
    let z0_d1 = Dual::<1>::from_f64(0.0).pow(Dual::<1>::variable(0.0, 0));
    assert_eq!(z0_d1.val, 1.0);
    assert!(z0_d1.d[0].is_infinite() && z0_d1.d[0].is_sign_negative());
}

#[test]
fn probing_an_empty_checkpoint_discards_trial_adjoints() {
    let _shared = TAPE_QUARANTINE.read().unwrap();
    let guard = TapeScope::guard_with_hessian();
    let x = TapeScope::with_active(|t| t.input(0.0));
    let y = x * 2.0_f64.powi(600) * 2.0_f64.powi(600);
    TapeScope::set_mark();
    let seed = |scale| {
        TapeScope::with_active(|t| {
            let term = Jet2Term {
                grad: [ScaledJetCoeff::from_f64(scale).scale_exp2(-1200)],
                hess: [[ScaledJetCoeff::ZERO]],
            };
            let out = t.record_jet2_terms(&[y], 0.0, &[term]);
            let mut adjoints = vec![0.0; t.len()];
            adjoints[out.idx as usize] = 1.0;
            t.propagate_to_mark(&mut adjoints);
        });
    };
    seed(7.0);
    TapeScope::rewind_to_mark();
    let mut sibling = TapeScope::with_active(|t| t.clone());
    TapeScope::set_mark();
    // The next operation may need the checkpoint before the callback returns.
    TapeScope::with_active(|t| {
        for _ in 0..2 {
            t.ops = t.ops.clone();
            t.input(1.0);
            t.ops.reserve(256);
            t.rewind_to_mark();
        }
    });
    TapeScope::with_active(|t| t.ops = t.ops.clone());
    TapeScope::probe(|| seed(1.0));
    seed(3.0);
    TapeScope::rewind_to_mark();
    let failed = std::panic::catch_unwind(|| {
        TapeScope::probe(|| {
            seed(2.0);
            panic!("trial failed");
        });
    });
    assert!(failed.is_err());
    assert!(TapeScope::with_active(|t| t.len() == t.mark()));
    TapeScope::with_active(|t| {
        // A foreign recording may reuse the old allocation before the next push.
        let mut foreign = ArenaTape::new();
        let replacement = t.ops.clone();
        foreign.ops = std::mem::replace(&mut t.ops, replacement);
        foreign.ops.clear();
        foreign.input(2.0);
        t.input(1.0);
        t.rewind_to_mark();
        foreign.clear();
    });
    let mut tape = guard.stop().unwrap();
    for (recording, expected) in [(&mut tape, 3.0), (&mut sibling, 7.0)] {
        let mut adjoints = vec![0.0; recording.len()];
        recording.propagate_mark_to_start(&mut adjoints);
        assert_eq!(adjoints[x.idx as usize], expected);
        recording.clear();
    }
}

#[test]
fn rollback_preserves_outer_checkpoint_and_first_order_demand() {
    // Publish optional state first via a Hessian tape so optional_state_published() is true.
    {
        let g = TapeScope::guard_with_hessian();
        let x = TapeScope::with_active(|t| t.input(2.0));
        let _ = x * x;
        if let Some(mut t) = g.stop() {
            t.clear();
        }
    }

    // 1. On a 1st-order tape, rollback_on_err (both Ok and Err) must NOT set SECOND_ORDER_DEMAND.
    let g1 = TapeScope::guard();
    let x1 = TapeScope::with_active(|t| t.input(3.0));
    assert!(!TapeVar::<f64>::needs_second_order());
    let _ = TapeScope::rollback_on_err(|| -> Result<TapeVar<f64>, &str> {
        assert!(!TapeVar::<f64>::needs_second_order());
        let _tmp = x1 * x1;
        Err("fail")
    });
    assert!(!TapeVar::<f64>::needs_second_order());
    let _ = TapeScope::rollback_on_err(|| -> Result<TapeVar<f64>, &str> {
        assert!(!TapeVar::<f64>::needs_second_order());
        Ok(x1 + x1)
    });
    assert!(!TapeVar::<f64>::needs_second_order());
    if let Some(mut t) = g1.stop() {
        t.clear();
    }

    // 2. Outer wide Jet2 checkpoint strictly below ops_len survives inner set_mark() + Err rollback.
    let g2 = TapeScope::guard();
    let x = TapeScope::with_active(|t| t.input(1e-200));
    let y = x * 1e-100; // y.val = 1e-300 (normal), dy/dx = 1e-100
    TapeScope::set_mark();
    let outer_mark = TapeScope::with_active(|t| t.mark());
    // Wide Jet2 op after outer_mark: d(1/y)/dy = -1e600; with seed 1e-200, bar[y] = -1e400
    // (rounds to -inf in f64, so only a surviving wide checkpoint can multiply by 1e-100 -> -1e300).
    let z = TapeVar::from_f64(1.0) / y;
    let mut adj = vec![0.0; TapeScope::with_active(|t| t.len())];
    adj[z.idx as usize] = 1e-200;
    TapeScope::with_active(|t| {
        t.propagate_to_mark(&mut adj);
        t.rewind_to_mark();
    });
    let _extra_outer = y + 1.0; // ops_len is now strictly above outer_mark!
    let pre_len = TapeScope::with_active(|t| t.len());
    assert!(pre_len > outer_mark);

    let res: Result<(), &str> = TapeScope::rollback_on_err(|| {
        let _inner = y * 2.0;
        TapeScope::set_mark(); // Would wipe outer CheckpointTable entry without rollback preservation!
        let _inner2 = y * 3.0;
        Err("inner failure")
    });
    assert_eq!(res, Err("inner failure"));
    assert_eq!(
        TapeScope::with_active(|t| (t.len(), t.mark())),
        (pre_len, outer_mark)
    );

    // Propagate from outer_mark to start: wide checkpoint saved before rollback must still be intact!
    let mut final_adj = adj[..outer_mark].to_vec();
    TapeScope::with_active(|t| t.propagate_mark_to_start(&mut final_adj));
    // d/dx (1 / (1e-100 * x)) * 1e-200 = (-1e600 * 1e-200) * 1e-100 = -1e300.
    assert!(
        ((final_adj[x.idx as usize] - (-1e300)) / (-1e300)).abs() < 1e-12,
        "recovered wide checkpoint grad = {}, expected -1e300",
        final_adj[x.idx as usize]
    );
    if let Some(mut t) = g2.stop() {
        t.clear();
    }
}

#[test]
fn c2_step_preserves_both_tail_risks_and_the_boundary_jet() {
    let variable = Dual2::<1>::variable;
    for width in [1.0, 0.1, 1e-310, 1e200] {
        for u in [
            0.0,
            0.5,
            1.0 - 2f64.powi(-30),
            1.0_f64.next_down(),
            1.0,
            1.25,
        ] {
            for sign in [-1., 1.] {
                let x = variable(u * sign, 0) * width;
                let t = ((width - x.val.abs()) / width * 0.5).max(0.);
                // Integral of the beta(3,3) density from the nearer endpoint.
                let p = t.powi(3) * (10. - 15. * t + 6. * t * t);
                let d = 15. * t.powi(2) * (1. - t).powi(2);
                let d2 = -sign * 15. * t * (1. - t) * (1. - 2. * t);
                let y = x.smooth_heaviside_c2(Dual2::zero(), width);
                let _guard = TapeScope::guard();
                let [a, b] = TapeScope::with_active(|t| [t.input(x.val), t.input(0.)]);
                let z = a.smooth_heaviside_c2(b, width);
                let g = TapeScope::gradient_from(z);
                for (got, want) in [
                    (y.val, if sign < 0. { p } else { 1. - p }),
                    (y.d1[0], d),
                    (y.d2[0][0], d2),
                    (z.val(), y.val),
                    (g.gradient(a), d / width),
                    (g.gradient(b), -d / width),
                ] {
                    assert!(
                        got == want || (got / want - 1.).abs() < 5e-14,
                        "x={:e}, width={width:e}, {got:e} != {want:e}",
                        x.val
                    );
                }
            }
        }
    }
}

#[test]
fn smooth_positive_part_preserves_the_small_tail_and_two_orders_of_risk() {
    let variable = Dual2::<1>::variable;
    for scale in [1e-200, 1., 1e200] {
        let x = variable(-3., 0) * scale;
        let (p, dp) = smooth_positive_part(x, 4. * scale);
        // The radius is 5. The second derivative is w²/(2r³).
        for (got, want) in [
            (p.val / scale, 1.),
            (p.d1[0] / scale, 0.2),
            (p.d2[0][0] / scale, 0.064),
            (dp.val, 0.2),
            (dp.d1[0], 0.064),
            (dp.d2[0][0], 0.02304),
        ] {
            assert!((got / want - 1.).abs() < 5e-14, "{scale:e} {got:e}");
        }
    }
    let (p, dp) = smooth_positive_part(variable(-1., 0) * 1e200, 1.);
    assert!((p.val / 2.5e-201 - 1.).abs() < 1e-14);
    assert!((p.d1[0] / 2.5e-201 - 1.).abs() < 1e-14);
    assert!((p.d2[0][0] / 5e-201 - 1.).abs() < 1e-14);
    assert_eq!(dp.val, 0.);
    assert_eq!(smooth_positive_part(0., 0.), (0., 0.));
    // The slope is point-symmetric around (0, 1/2), also at small widths.
    let (_, slope) = smooth_positive_part(variable(0., 0), 1e-20);
    assert_eq!(slope.d2[0][0], 0.);
    let (_, slope) = smooth_positive_part(variable(1e-36, 0), 1e-20);
    assert!((slope.d2[0][0] / -1.5e24 - 1.).abs() < 1e-14);
    let (p, dp) = smooth_positive_part(variable(-1.024e-7, 0), 1.);
    assert_eq!((p.val, dp.val), smooth_positive_part(-1.024e-7, 1.));
}

#[test]
fn nested_positive_part_recovers_value_and_slope_derivatives_at_every_scale() {
    type J = Jet1<Jet1<Dual2<1>>>;
    let variable = J::variable(Jet1::variable(Dual2::variable(-3., 0)));
    for scale in [1e-200, 1., 1e200] {
        let (p, dp) = smooth_positive_part(variable * scale, 4. * scale);
        // Differentiate the radius sqrt(x² + 16) at x = −3.
        for (got, want) in [
            (p.v.dv.d2[0][0] / scale, 0.02304),
            (p.dv.dv.d2[0][0] / scale, 0.006144),
            (dp.v.dv.d2[0][0], 0.006144),
            (dp.dv.dv.d2[0][0], -0.00221184),
        ] {
            assert!((got / want - 1.).abs() < 5e-14, "{scale:e} {got:e}");
        }
        let x = J::variable(Jet1::variable(Dual2::variable(2., 0)));
        let (p, dp) = smooth_positive_part(x * scale, 4. * scale);
        assert_eq!(p.dv.dv.d2[0][0], 0.);
        assert_eq!(dp.v.dv.d2[0][0], 0.);
    }
}

#[test]
fn nested_soft_minimum_recovers_third_and_fourth_cumulants_at_a_tie() {
    type J = Jet1<Jet1<Dual2<1>>>;
    let z = J::from_f64(0.);
    let x = J::variable(Jet1::variable(Dual2::variable(0., 0)));
    for tau in [1e-200, 1., 1e200] {
        for n in [2, 3, 5] {
            let mut xs = vec![z; n];
            xs[1] = x * tau;
            let f = try_smooth_min_slice(&xs, tau).unwrap();
            // Only one input moves. The log partition has the Bernoulli cumulants.
            let p = 1. / n as f64;
            let v = p * (1. - p);
            assert_eq!(f.val(), 0.);
            assert!((f.v.dv.d2[0][0] / tau - v * (1. - 2. * p)).abs() < 1e-14);
            assert!((f.dv.dv.d2[0][0] / tau + v * (1. - 6. * v)).abs() < 1e-14);
        }
    }
    // A weight can underflow while the cash sensitivity is still observable.
    let tau = 1e250;
    let y = J::variable(Jet1::variable(Dual2::variable(750., 0)));
    let f = smooth_min_slice(&[z, y * tau], tau);
    let tail = tau * (-375_f64).exp() * (-375_f64).exp();
    assert!((f.v.dv.d2[0][0] / tail - 1.).abs() < 5e-13);
    assert!((f.dv.dv.d2[0][0] / tail + 1.).abs() < 5e-13);

    // −τ log cosh(y/τ) is even. Each seed fits, their difference does not.
    let y = x * 9.5e307;
    let f = try_smooth_min_slice(&[y, -y], 1e308).unwrap();
    assert_eq!(f.v.dv.d2[0][0], 0.);
    assert!((f.dv.dv.d2[0][0] / 1e308 - 2. * 0.95_f64.powi(4)).abs() < 2e-14);
}

#[test]
fn smooth_min_preserves_positive_temperatures_and_scaled_curvature() {
    let v = Dual2::<2>::variable;
    let tied = [v(1., 0), v(1., 1)];
    assert_eq!(smooth_min_slice(&tied, 0.).d1, [1., 0.]);
    for tau in [1e-200, 1e-20, 1e-12, 1., 1e200] {
        let y = try_smooth_min_slice(&tied, tau).unwrap();
        assert_eq!(y.val, 1.);
        assert!(y.d1.iter().all(|d| (*d - 0.5).abs() < 2e-15));
        assert!((y.d2[0][1] * tau - 0.25).abs() < 1e-14);

        // A log(3) gap gives weights 3/4 and 1/4 at every scale.
        let z = 3f64.ln();
        let f = |x: Dual2<2>, y| smooth_min_slice(&[x * tau, y * tau], tau);
        let y = f(v(0., 0), v(z, 1));
        let guard = TapeScope::guard_with_hessian();
        let [a, b] = TapeScope::with_active(|tx| [tx.input(0.), tx.input(z)]);
        let out = smooth_min_slice(&[a * tau, b * tau], tau);
        let mut tape = guard.stop().unwrap();
        let (p, g, h) = tape.value_grad_and_hessian(&out, &[a, b]);
        for (fwd, rev, expected) in [
            (y.val, p, 1.5f64.ln()),
            (y.d1[0], g[0], 0.75),
            (y.d1[1], g[1], 0.25),
            (y.d2[0][0], h[0][0], -0.1875),
            (y.d2[0][1], h[0][1], 0.1875),
        ] {
            for got in [fwd, rev] {
                assert!(
                    (got / tau - expected).abs() < 2e-14,
                    "{tau:e} {got:e} {expected}"
                );
            }
        }
        tape.clear();
    }
}

#[test]
fn smooth_min_keeps_the_mean_limit_without_changing_the_hard_min() {
    let xs = [1., 3.];
    assert_eq!(try_smooth_min_slice(&xs, 1e18), Some(2.));
    assert_eq!(smooth_min_slice(&[-1., 1.], 1e18), -0.5e-18);
    assert_eq!(
        smooth_min_slice(&xs, 1e-3),
        1. + 1e-3 * std::f64::consts::LN_2
    );
    assert_eq!(smooth_min_slice(&xs, 0.), 1.);
    let d = [Dual2::<2>::variable(1., 0), Dual2::variable(3., 1)];
    for tau in [1e15, 1e18, 1e170] {
        let out = try_smooth_min_slice(&d, tau).unwrap();
        assert!(out.d1.iter().all(|d| (d - 0.5).abs() < 1e-15));
        assert!((out.d2[0][1] * tau - 0.25).abs() < 1e-15);
    }
    let m = f64::MAX;
    let scaled = try_smooth_min_slice(&[-m, m, m, m], m).unwrap() / m;
    assert!((scaled + 1. + ((1. + 3. * (-2_f64).exp()) / 4.).ln()).abs() < 1e-15);
}

#[test]
fn ql_ad_fallible_kernels_rollback_active_tape_on_error_and_reject_bad_smoothing() {
    let guard = TapeScope::guard_with_capacity(512);
    let x0 = TapeScope::with_active(|t| t.input(100.0));
    let x1 = TapeScope::with_active(|t| t.input(0.12));
    let len_base = TapeScope::with_active(|t| t.len());

    // 1. Penman-Damodaran RIV IFT: tiny equity_beta forces post-lift 1 / (beta * dv)
    // overflow and must roll back all recorded ops on error.
    let spec_overflow = PenmanDamodaranResidualIncomeIerpSpec {
        initial_book_value: x0,
        forecast_roe_schedule: vec![x1, x1],
        payout_ratio_schedule: vec![TapeVar::from_f64(0.4), TapeVar::from_f64(0.4)],
        terminal_roe: x1,
        terminal_growth_rate: TapeVar::from_f64(0.02),
        risk_free_rate: TapeVar::from_f64(0.03),
        equity_beta: TapeVar::from_f64(1e-310),
        observed_market_price: TapeVar::from_f64(150.0),
    };
    assert!(try_solve_penman_damodaran_riv_aeg_and_implied_erp_ift(&spec_overflow).is_err());
    assert_eq!(TapeScope::with_active(|t| t.len()), len_base);

    // 2. try_smooth_min_slice rejects NaN/+Inf/negative temperature without leaking tape ops.
    for bad_temp in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY, -0.1] {
        assert!(try_smooth_min_slice(&[x0, x1], bad_temp).is_none());
        assert_eq!(TapeScope::with_active(|t| t.len()), len_base);
    }
    // Zero temperature remains valid hard-min compatibility path.
    let hard_min = try_smooth_min_slice(&[10.0_f64, 3.5_f64, 7.0_f64], 0.0).unwrap();
    assert_eq!(hard_min, 3.5);

    // 3. smooth_heaviside_c2 handles negative/zero half_width identically to smooth_heaviside.
    for v in [-0.5_f64, 0.0, 0.5] {
        assert_eq!(
            v.smooth_heaviside_c2(0.0, -0.25),
            v.smooth_heaviside(0.0, -0.25)
        );
        assert_eq!(
            v.smooth_heaviside_c2(0.0, 0.0),
            v.smooth_heaviside(0.0, 0.0)
        );
    }

    if let Some(mut t) = guard.stop() {
        t.clear();
    }
}

#[test]
fn real_min_max_match_ieee754_nan_symmetry_across_all_scalar_types() {
    let pairs = [
        (0.0_f64, f64::NAN),
        (f64::NAN, 0.0_f64),
        (-3.5, f64::NAN),
        (f64::NAN, -3.5),
        (f64::NAN, f64::NAN),
        (0.0, 2.5),
        (2.5, 0.0),
    ];

    for (a, b) in pairs {
        let min_ref = a.min(b);
        let max_ref = a.max(b);
        let check_val = |label: &str, got: f64, expected: f64| {
            if expected.is_nan() {
                assert!(got.is_nan(), "{label} ({a}, {b}): expected NaN, got {got}");
            } else {
                assert_eq!(got, expected, "{label} ({a}, {b})");
            }
        };

        // f64
        check_val("f64::min_val", a.min_val(b), min_ref);
        check_val("f64::max_val", a.max_val(b), max_ref);

        // Dual<2>
        let da = Dual::<2>::variable(a, 0);
        let db = Dual::<2>::variable(b, 1);
        let dmin = da.min_val(db);
        let dmax = da.max_val(db);
        check_val("Dual::min_val", dmin.val, min_ref);
        check_val("Dual::max_val", dmax.val, max_ref);
        if a.is_finite() && b.is_nan() {
            assert_eq!(dmin.d, [1.0, 0.0]);
            assert_eq!(dmax.d, [1.0, 0.0]);
        } else if a.is_nan() && b.is_finite() {
            assert_eq!(dmin.d, [0.0, 1.0]);
            assert_eq!(dmax.d, [0.0, 1.0]);
        }

        // Dual2<2>
        let d2a = Dual2::<2>::variable(a, 0);
        let d2b = Dual2::<2>::variable(b, 1);
        let d2min = d2a.min_val(d2b);
        let d2max = d2a.max_val(d2b);
        check_val("Dual2::min_val", d2min.val, min_ref);
        check_val("Dual2::max_val", d2max.val, max_ref);
        if a.is_finite() && b.is_nan() {
            assert_eq!(d2min.d1, [1.0, 0.0]);
            assert_eq!(d2max.d1, [1.0, 0.0]);
        } else if a.is_nan() && b.is_finite() {
            assert_eq!(d2min.d1, [0.0, 1.0]);
            assert_eq!(d2max.d1, [0.0, 1.0]);
        }

        // TapeVar<f64>
        let _guard = TapeScope::guard();
        let ta = TapeScope::with_active(|t| t.input(a));
        let tb = TapeScope::with_active(|t| t.input(b));
        let tmin = ta.min_val(tb);
        let tmax = ta.max_val(tb);
        check_val("TapeVar::min_val", tmin.val, min_ref);
        check_val("TapeVar::max_val", tmax.val, max_ref);
        let g_min = TapeScope::gradient_from(tmin);
        let g_max = TapeScope::gradient_from(tmax);
        if a.is_finite() && b.is_nan() {
            assert_eq!((g_min.gradient(ta), g_min.gradient(tb)), (1.0, 0.0));
            assert_eq!((g_max.gradient(ta), g_max.gradient(tb)), (1.0, 0.0));
        } else if a.is_nan() && b.is_finite() {
            assert_eq!((g_min.gradient(ta), g_min.gradient(tb)), (0.0, 1.0));
            assert_eq!((g_max.gradient(ta), g_max.gradient(tb)), (0.0, 1.0));
        }
    }
}
#[test]
fn reverse_sweep_retains_intermediate_scales_across_an_ordinary_mark() {
    for exponent in [400, -400] {
        let scale = 2.0_f64.powi(exponent);
        let mut tape = ArenaTape::new();
        let x = tape.input(0.);
        let y = tape.input(0.);
        let r = tape.record_unary(x, 0., 1. / scale);
        tape.set_mark();
        // Both parents are updated by the same operation. Retrying its
        // second contribution must leave the first one counted exactly once.
        let z = tape.record_binary(y, r, 0., 1., scale);
        let u = tape.record_unary(z, 0., scale);
        let out = tape.record_unary(u, 0., scale);
        let grad = tape.gradient_from(out);
        let expected = scale * scale;
        assert_eq!(grad.gradient(x), expected);
        assert_eq!(grad.gradient(y), expected);
        let mut adjoints = vec![0.; tape.len()];
        adjoints[out.idx as usize] = 1.;
        tape.propagate_to_mark(&mut adjoints);
        tape.rewind_to_mark();
        tape.propagate_mark_to_start(&mut adjoints);
        assert_eq!(adjoints[x.idx as usize], expected);
        assert_eq!(adjoints[y.idx as usize], expected);
        tape.clear();
    }
}

#[test]
fn mixed_hessian_survives_temporary_overflow_and_underflow_in_either_order() {
    for exponent in [600, -600] {
        let scale = 2.0_f64.powi(exponent);
        let guard = TapeScope::guard_with_hessian();
        let [x, y] = TapeScope::with_active(|tx| [tx.input(0.), tx.input(0.)]);
        let out = (x / scale) * (y * scale) * scale;
        let mut tape = guard.stop().unwrap();
        let (_, g, h) = tape.value_grad_and_hessian(&out, &[x, y]);
        assert_eq!(g, [0., 0.]);
        assert_eq!(h, [vec![0., scale], vec![scale, 0.]]);
        tape.clear();
    }
}

#[test]
fn exponent_only_curvature_at_zero_matches_the_reverse_limit() {
    let v = Dual2::<1>::from_f64(0.).pow(Dual2::variable(0., 0));
    let guard = TapeScope::guard_with_hessian();
    let p = TapeScope::with_active(|tx| tx.input(0.));
    let out = TapeVar::from_f64(0.).pow(p);
    let mut tape = guard.stop().unwrap();
    let (_, g, h) = tape.value_grad_and_hessian(&out, &[p]);
    assert_eq!((v.d1[0], v.d2[0][0]), (f64::NEG_INFINITY, f64::INFINITY));
    assert_eq!((g[0], h[0][0]), (v.d1[0], v.d2[0][0]));
    tape.clear();
}
#[test]
fn hkas32_liability_amortizes_to_face_after_issue_costs() {
    fn settle<T: Real>(coupon: T, rate: T, cost: T, years: usize, units: f64) -> T {
        let cash = |n: f64| T::from_f64(n * units);
        let report = evaluate_beneish_wahlen_forensic_mscore_and_hkas32_bifurcation(
            &BeneishWahlenHkas32ForensicBifurcationSpec {
                dsri: T::one(),
                gmi: T::one(),
                aqi: T::one(),
                sgi: T::one(),
                depi: T::one(),
                sgai: T::one(),
                lvgi: T::one(),
                tata: T::zero(),
                net_income: cash(10.),
                operating_cash_flow: cash(8.),
                average_total_assets: cash(200.),
                convertible_issue_proceeds: cash(100.),
                convertible_face_value: cash(100.),
                contractual_coupon_rate: coupon,
                comparable_straight_debt_yield: rate,
                direct_issuance_transaction_costs: cost * units,
                maturity_years: years,
            },
        );
        let mut debt = report.hkas32_net_liability_carrying_amount / units;
        let interest = report.year1_effective_interest_expense / units;
        let effective = interest / debt;
        assert!((report.sloan_balance_sheet_accrual_ratio.val() - 0.01).abs() < 1e-14);
        assert!(report.hkas32_proceeds_conservation_error.val().abs() < units * 1e-12);
        assert!(
            (debt.val() / report.hkas32_gross_liability_component.val() * units - 0.99).abs()
                < 1e-14
        );
        for _ in 0..years {
            debt = debt * (T::one() + effective) - coupon * 100.;
        }
        assert!(
            (debt.val() - 100.).abs() < 1e-11,
            "remaining principal {}",
            debt.val()
        );
        assert!(effective.val() > rate.val());
        debt
    }
    for years in [1, 2, 5, 20] {
        for units in [1., 2.0_f64.powi(600), 2.0_f64.powi(-600)] {
            let var = Dual2::<3>::variable;
            let x = settle(var(0.03, 0), var(0.08, 1), var(1., 2), years, units);
            let guard = TapeScope::guard_with_hessian();
            let z = TapeScope::with_active(|tx| [tx.input(0.03), tx.input(0.08), tx.input(1.)]);
            let debt = settle(z[0], z[1], z[2], years, units);
            let mut tape = guard.stop().unwrap();
            let (_, g, h) = tape.value_grad_and_hessian(&debt, &z);
            for d in
                x.d1.iter()
                    .chain(x.d2.iter().flatten())
                    .chain(&g)
                    .chain(h.iter().flatten())
            {
                assert!(d.abs() < 1e-8, "principal risk {d:e}");
            }
            tape.clear();
        }
    }
}

#[test]
fn bsb_checkpoint_adjoint_is_stable_and_matches_the_primal_jet() {
    for (time, sigma, rate) in [
        (1., 0.25, 0.03),
        (0.5, 0.25, 0.03),
        (2., 0.5, 0.03),
        (1., 0.15, -0.05),
        (1., 0.01, 0.08),
    ] {
        let var = Dual2::<2>::variable;
        let c = Dual2::from_value;
        let out = evaluate_griewank_revolve_checkpointed_bsb_pde_adjoint(
            &GriewankRevolveBsbAdjointSpec {
                spot_price: c(100.),
                strike_price: c(100.),
                risk_free_rate: var(rate, 1),
                sigma_min: c(0.15_f64.min(sigma)),
                sigma_max: var(sigma, 0),
                bsb_switching_steepness: c(2.),
                maturity_years: c(time),
            },
        );
        let price = out.primal_bsb_option_value;
        assert!(
            price.all_lanes_finite() && (0.0..100.0).contains(&price.val),
            "PV={price}"
        );
        assert_eq!(out.full_tape_vs_revolve_adjoint_error.val, 0.);
        for (i, d) in [
            (0, out.full_tape_adjoint_sigma_max_vega),
            (0, out.revolve_checkpointed_sigma_max_vega),
            (1, out.revolve_checkpointed_rate_rho),
        ] {
            assert!((d.val - price.d1[i]).abs() < 1e-10);
            for j in 0..2 {
                assert!((d.d1[j] - price.d2[i][j]).abs() < 1e-9);
            }
        }
        if time == 0.5 {
            assert!(price.d1[0] > 0.);
        }
    }
}

#[test]
fn bsb_constant_volatility_matches_a_dense_implicit_solve() {
    // At r=0 and constant volatility the spatial operator is time independent.
    let mut system = nalgebra::SMatrix::<f64, 5, 5>::identity();
    for i in 1..4 {
        let w = (0.25 * (18 + i) as f64).powi(2) / 12.;
        system[(i, i)] += 2. * w;
        system[(i, i - 1)] = -w;
        system[(i, i + 1)] = -w;
    }
    let factor = system.lu();
    let mut u = nalgebra::SVector::<f64, 5>::from_fn(|i, _| {
        let d = 5. * i as f64 - 10.;
        0.5 * (d + d.hypot(2.))
    });
    for _ in 0..6 {
        u = factor.solve(&u).unwrap();
    }
    let out =
        evaluate_griewank_revolve_checkpointed_bsb_pde_adjoint(&GriewankRevolveBsbAdjointSpec {
            spot_price: 100.,
            strike_price: 100.,
            risk_free_rate: 0.,
            sigma_min: 0.25,
            sigma_max: 0.25,
            bsb_switching_steepness: 2.,
            maturity_years: 1.,
        });
    assert!((out.primal_bsb_option_value - u[2]).abs() < 1e-12);
}

#[test]
fn savine_checkpoint_tier_respects_binomial_ties_and_replays_every_segment() {
    // First advances of the offline Revolve scheduler, including partial tiers.
    for (n, c, tier, first) in [
        (2, 1, 1, 1),
        (1024, 1, 1023, 1023),
        (6, 2, 2, 3),
        (7, 2, 3, 3),
        (10, 3, 2, 4),
        (11, 3, 3, 4),
        (8, 8, 1, 1),
    ] {
        let var = Dual2::<3>::variable;
        let cst = Dual2::from_value;
        let out = execute_savine_revolve_checkpointed_adjoint(&SavineRevolveCheckpointSpec {
            num_time_steps: n,
            num_checkpoints: c,
            initial_spot: var(100., 0),
            strike: cst(98.),
            drift_rate: var(0.02, 2),
            volatility: var(0.20, 1),
            mean_reversion_kappa: cst(0.5),
            dt: cst(1. / n as f64),
        });
        assert_eq!(
            (
                out.revolve_repetition_tier_t,
                out.first_revolve_checkpoint_step
            ),
            (tier, first)
        );
        assert_eq!(
            out.memory_compression_ratio.val,
            n as f64 / c.min(n - 1) as f64
        );
        assert_eq!(out.max_adjoint_discrepancy.val, 0.);
        let price = out.terminal_option_payoff_value;
        for (i, d) in [
            out.checkpointed_delta,
            out.checkpointed_vega,
            out.checkpointed_rho,
        ]
        .into_iter()
        .enumerate()
        {
            assert!((price.d1[i] - d.val).abs() < 1e-9);
            for j in 0..3 {
                assert!((price.d2[i][j] - d.d1[j]).abs() < 1e-8);
            }
        }
    }
}

#[test]
fn savine_checkpointed_payoff_preserves_deep_tails_and_spot_units() {
    for (spot, strike, value, delta) in [
        (100., 1_000_100., 2.5e-15, 2.5e-21),
        (1e200, 5e199, 5e199, 1.),
        (1e-200, 1e-200, 5e-5, 0.5),
    ] {
        let out = execute_savine_revolve_checkpointed_adjoint(&SavineRevolveCheckpointSpec {
            num_time_steps: 2,
            num_checkpoints: 1,
            initial_spot: spot,
            strike,
            drift_rate: 0.0,
            volatility: 0.0,
            mean_reversion_kappa: 0.5,
            dt: 0.5,
        });
        assert!(
            (out.terminal_option_payoff_value / value - 1.).abs() < 1e-13,
            "{out:?}"
        );
        assert!(
            (out.checkpointed_delta / delta - 1.).abs() < 1e-13,
            "{out:?}"
        );
        assert_eq!(out.max_adjoint_discrepancy, 0.);
    }
}

#[test]
fn product_and_power_keep_finite_derivatives_after_opposite_overflows() {
    // At x=y=2, seed x with m and y with -m. The two terms in
    // d(xy) cancel and d(x^y) = 4m(1-ln(2)) remains representable.
    let m = 1e308;
    let x = Dual { val: 2., d: [m] };
    let y = Dual { val: 2., d: [-m] };
    let expected = 4. * (1. - std::f64::consts::LN_2);
    assert_eq!((x * y).d[0], 0.);
    assert_eq!(x.pow(y).d[0] / m, expected);
    let g = TapeScope::guard();
    let z = TapeScope::with_active(|t| t.input(0.));
    let (a, b) = (z * m + 2., z * (-m) + 2.);
    assert_eq!(TapeScope::gradient_from(a * b).gradient(z), 0.);
    assert_eq!(TapeScope::gradient_from(a.pow(b)).gradient(z) / m, expected);
    drop(g);

    let a = Dual2 {
        val: 1.,
        d1: [m, 0.],
        d2: [[0., -m], [-m, 0.]],
    };
    let b = Dual2 {
        val: 2.,
        d1: [-m, 2.],
        d2: [[0., 3.], [3., 0.]],
    };
    // d(xy) = 2m-m; the mixed derivative is -2m+2m+3.
    let q = a * b;
    assert_eq!(q.d1, [m, 2.]);
    assert_eq!(q.d2[0][1], 3.);
    assert_eq!(q.d2[1][0], 3.);
    assert_eq!(q.d2[0][0], f64::NEG_INFINITY);
}

#[test]
fn normal_tail_with_normal_pdf_keeps_the_ordinary_tape_reduction() {
    // At 35 and 37.5 sigma the local first and second partials are normal.
    // Including them in a price must not switch unrelated ordinary sums to
    // the exact contraction used for subnormal tail coefficients.
    for t in [-37.5, 35., 37.5] {
        let guard = TapeScope::guard_with_hessian();
        let (x, y) = TapeScope::with_active(|tx| (tx.input(0.5), tx.input(t)));
        let z = x * x;
        let plain = (z * 1e16 + z) - z * 1e16;
        let out = plain + y.norm_cdf();
        let mut tape = guard.stop().unwrap();
        let (_, g, h) = tape.value_grad_and_hessian(&out, &[x, y]);
        assert!(t.norm_pdf().is_normal());
        assert_eq!(g, [0., t.norm_pdf()]);
        assert_eq!(h[0], [0., 0.]);
        assert_eq!(h[1], [0., -t * t.norm_pdf()]);
        assert_eq!(tape.gradient_from(out).gradient(x), 0.);
        tape.clear();
    }
}

#[test]
fn scaled_normal_and_hyperbolic_tails_keep_both_directions() {
    let _shared = TAPE_QUARANTINE.read().unwrap();
    let z = 1e200;
    let u = (z * (-400_f64).exp()) * (z * (-400_f64).exp());
    let v = (z * (-450_f64).exp()) * (z * (-450_f64).exp());
    let p = u / std::f64::consts::TAU.sqrt();
    let e = v * std::f64::consts::FRAC_2_SQRT_PI;
    fn eval<T: Real>(x: T, f: usize) -> T {
        match f {
            0 => x.norm_cdf(),
            1 => x.norm_pdf(),
            2 => x.erf(),
            3 => x.erfc(),
            _ => x.tanh(),
        }
    }
    let inputs = [
        (40., p, -40. * p),
        (40., -40. * p, 1599. * p),
        (30., e, -60. * e),
        (30., -e, 60. * e),
        (400., 4. * u, -8. * u),
    ];
    for (i, (x, d, h)) in inputs.into_iter().enumerate() {
        let grad = d / z;
        let check = |v: f64, expected: f64| {
            assert!((v / expected - 1.).abs() < 5e-14, "{i} {v:e} {expected:e}");
        };
        let f = eval(Dual::<1>::variable(0., 0) * z + x, i);
        let b = eval(Dual2::<1>::variable(0., 0) * z + x, i);
        let scope = TapeScope::guard_with_hessian();
        let a = TapeScope::with_active(|t| t.input(0.));
        let out = eval(a * z + x, i);
        let (price, g, gamma) = scope.stop().unwrap().value_grad_and_hessian(&out, &[a]);
        assert_eq!((f.val, b.val, price), (eval(x, i), eval(x, i), eval(x, i)));
        for v in [f.d[0], b.d1[0], g[0]] {
            check(v, grad);
        }
        check(b.d2[0][0], h);
        check(gamma[0][0], h);
    }
}

#[test]
fn negative_integer_powers_keep_the_primal_sign_and_base_sensitivities() {
    // At x = -2^e with seed 2^s, x^p and its derivatives have exact
    // binary exponents, even when a partial alone rounds to zero.
    for (e, s, p) in [
        (-800, 700, 3),
        (-500, 700, 4),
        (800, -700, 3),
        (350, -700, 4),
        (300, 500, -3),
    ] {
        let base = -2_f64.powi(e);
        let seed = 2_f64.powi(s);
        let sign = if p % 2 == 0 { 1. } else { -1. };
        let grad = -sign * f64::from(p) * 2_f64.powi((p - 1) * e + s);
        let hess = sign * f64::from(p * (p - 1)) * 2_f64.powi((p - 2) * e + 2 * s);
        let p = f64::from(p);
        let x = Dual {
            val: base,
            d: [seed, 0.],
        };
        let a = x.powf(p);
        let b = x.pow(Dual::variable(p, 1));
        let y = Dual2 {
            val: base,
            d1: [seed, 0.],
            d2: [[0.; 2]; 2],
        };
        let c = y.powf(p);
        let d = y.pow(Dual2::variable(p, 1));
        let guard = TapeScope::guard_with_hessian();
        let [z, q] = TapeScope::with_active(|t| [t.input(0.), t.input(p)]);
        let t = z * seed + base;
        let constant = t.powf(p);
        let active = t.pow(q);
        let tape = guard.stop().unwrap();
        let (v, g, h) = tape.value_grad_and_hessian(&constant, &[z]);
        let (w, dg, dh) = tape.value_grad_and_hessian(&active, &[z, q]);
        for primal in [a.val, b.val, c.val, d.val, v, w] {
            assert_eq!(primal.to_bits(), base.powf(p).to_bits());
        }
        for r in [a.d[0], b.d[0], c.d1[0], d.d1[0], g[0], dg[0]] {
            pow_close(r, grad);
        }
        for r in [c.d2[0][0], d.d2[0][0], h[0][0], dh[0][0]] {
            pow_close(r, hess);
        }
        for r in [b.d[1], d.d1[1], d.d2[0][1], dg[1], dh[0][1]] {
            assert!(r.is_nan());
        }
    }
}
