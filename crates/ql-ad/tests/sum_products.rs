use ql_ad::{Dual, Dual2, Real, ScaledJetCoeff as W, TapeScope, TapeVar, sum_products};

fn cubic<T: Real>(x: T, y: T) -> T {
    // All products taken separately have rounded away the u³ remainder.
    let u = f64::EPSILON;
    let a = T::from_f64(1. + u);
    let z = T::one();
    sum_products(&[
        (W::from_f64(1.), [a, a, a, x, y]),
        (W::from_f64(-(1. + 3. * u)), [z, z, z, x, y]),
        (W::from_f64(-3. * u * u), [z, z, z, x, y]),
    ])
}

#[test]
fn original_factors_survive_interterm_cancellation_in_every_lane() {
    let eps = f64::EPSILON;
    let low = eps.powi(3);
    assert_eq!(cubic(1., 1.), low);
    let x = Dual::<2>::variable(1., 0);
    let y = Dual::variable(1., 1);
    assert_eq!(cubic(x, y).d, [low, low]);
    let x = Dual2::<2> {
        val: 1.,
        d1: [1., 0.],
        d2: [[0., 0.], [0., 3.]],
    };
    let y = Dual2::variable(1., 1);
    let out = cubic(x, y);
    assert_eq!(out.d1, [low, low]);
    assert_eq!(out.d2, [[0., low], [low, 3. * low]]);
    let g = TapeScope::guard_with_hessian();
    let (a, b) = TapeScope::with_active(|g| (g.input(1.), g.input(1.)));
    let out = cubic(a, b);
    // Duplicate parents: both ordered mixed entries reach the same diagonal.
    let diag = cubic(a, a);
    let combined = a * b;
    let quadratic = sum_products(&[
        (
            W::from_f64(1. + eps),
            [combined, TapeVar::from_f64(1. + eps)],
        ),
        (
            W::from_f64(-(1. + 2. * eps)),
            [combined, TapeVar::from_f64(1.)],
        ),
    ]);
    let tape = g.stop().unwrap();
    let (v, g, h) = tape.value_grad_and_hessian(&out, &[a, b]);
    assert_eq!(v, low);
    assert_eq!(g, [low, low]);
    assert_eq!(h, [vec![0., low], vec![low, 0.]]);
    let (_, g, h) = tape.value_grad_and_hessian(&diag, &[a, b]);
    assert_eq!(g, [2. * low, 0.]);
    assert_eq!(h[0], [2. * low, 0.]);
    let (v, g, h) = tape.value_grad_and_hessian(&quadratic, &[a, b]);
    assert_eq!((v, g, h[0][1]), (eps * eps, vec![eps * eps; 2], eps * eps));
}

#[test]
fn scales_can_be_outside_the_range_of_a_displayed_term_or_partial() {
    let big = W::from_f64(1.).scale_exp2(1500);
    assert_eq!(
        sum_products(&[(big, [1.]), (W::from_f64(2.), [1.]), (-big, [1.])]),
        2.
    );
    assert_eq!(sum_products::<f64, 0>(&[]), 0.);
    assert_eq!(sum_products(&[(W::from_f64(5.), [] as [f64; 0])]), 5.);
    let tiny = W::from_f64(1.).scale_exp2(-1200);
    let a = Dual2::<2> {
        val: 0.,
        d1: [2_f64.powi(600), 0.],
        d2: [[0.; 2]; 2],
    };
    let b = Dual2::<2> {
        val: 0.,
        d1: [0., 2_f64.powi(600)],
        d2: [[0.; 2]; 2],
    };
    let out = sum_products(&[(tiny, [a, b])]);
    assert_eq!(out.val, 0.);
    assert_eq!(out.d2, [[0., 1.], [1., 0.]]);
    let c = Dual::from_value(f64::NAN);
    let z = sum_products(&[(W::ZERO, [c, Dual::<1>::from_value(1.)])]);
    assert!(z.val.is_nan());
    assert_eq!(z.d, [0.]);
}

#[test]
fn exceptional_adjoints_respect_occurrences_zero_masks_and_multi_limb_signs() {
    let guard = TapeScope::guard_with_hessian();
    let (a, b) = TapeScope::with_active(|g| (g.input(0.), g.input(0.)));
    let infinite = |x: TapeVar| {
        TapeVar::lift_jet2_fn(&[x], 0., |_| W::from_f64(f64::INFINITY), |_, _| W::ZERO)
    };
    let no_dependence = infinite(sum_products(&[(W::ZERO, [a])]));
    let opposing = infinite(sum_products(&[
        (W::from_f64(1.), [a]),
        (W::from_f64(-1.), [a]),
    ]));
    let eps = f64::EPSILON;
    // A positive multi-limb weight with a negative tail remains a *single*
    // positive coefficient when it meets a nonfinite tangent.
    let x = infinite(b);
    let factors = [
        a,
        x,
        TapeVar::from_f64(1. + eps),
        TapeVar::from_f64(1. - eps),
        TapeVar::from_f64(1. + eps),
    ];
    let mix = infinite(sum_products(&[(W::from_f64(1.), factors)]));
    let tape = guard.stop().unwrap();
    assert_eq!(tape.gradient_from(no_dependence).gradient(a), 0.);
    assert!(tape.gradient_from(opposing).gradient(a).is_nan());
    let (_, g, h) = tape.value_grad_and_hessian(&mix, &[a, b]);
    assert_eq!(g, [0., 0.]);
    assert_eq!(h[0][1], f64::INFINITY);
    assert_eq!(h[0][0], 0.);
}

#[test]
fn disjoint_live_products_have_only_local_cross_risk_and_reject_foreign_tapes() {
    let guard = TapeScope::guard_with_hessian();
    let rows: Vec<_> = (0..192)
        .map(|i| {
            TapeScope::with_active(|g| (W::from_f64((i + 1) as f64), [g.input(2.), g.input(3.)]))
        })
        .collect();
    let v = sum_products(&rows);
    let tape = guard.stop().unwrap();
    let [x, y] = rows[0].1;
    let [z, w] = rows[191].1;
    let (p, g, h) = tape.value_grad_and_hessian(&v, &[x, y, z, w]);
    assert_eq!(p, 6. * 192. * 193. / 2.);
    assert_eq!(g, [3., 2., 576., 384.]);
    assert_eq!(h[0], [0., 1., 0., 0.]);
    assert_eq!(h[3], [0., 0., 192., 0.]);
    let guard = TapeScope::guard();
    let q = TapeScope::with_active(|g| g.input(3.));
    assert!(
        std::panic::catch_unwind(|| sum_products(&[(W::from_f64(1.), [q]), (W::ZERO, [x])]))
            .is_err()
    );
    let _ = guard.stop();
}

#[test]
fn first_order_checkpoint_keeps_wide_product_weights_for_the_prefix() {
    let guard = TapeScope::guard();
    let x = TapeScope::with_active(|g| g.input(3.));
    let one = W::from_f64(1.);
    let small = sum_products(&[(one.scale_exp2(-1400), [x])]);
    TapeScope::set_mark();
    let out = sum_products(&[(one.scale_exp2(1400), [small])]);
    let tape = guard.stop().unwrap();
    // The local displayed quantity is zero; its derivative is not. The
    // reverse seed at the checkpoint is individually too large for f64.
    assert_eq!(out.val, 0.);
    assert_eq!(tape.gradient_from(out).gradient(x), 1.);
    let mut adj = vec![0.; tape.len()];
    adj[out.idx as usize] = 1.;
    tape.propagate_to_mark(&mut adj);
    assert_eq!(adj[small.idx as usize], f64::INFINITY);
    tape.propagate_mark_to_start(&mut adj);
    assert_eq!(adj[x.idx as usize], 1.);
}
