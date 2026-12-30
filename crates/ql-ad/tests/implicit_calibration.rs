use ql_ad::{
    AdError, Dual2, IftSystemSensitivity, Jet2Term, PenmanDamodaranResidualIncomeIerpSpec, Real,
    ScaledJetCoeff, TapeScope, TapeVar, forward_start_gap, try_ift_lift_1d,
    try_implicit_root_lift_1d, try_solve_penman_damodaran_riv_aeg_and_implied_erp_ift,
};

#[test]
fn the_scalar_root_is_independent_of_residual_units() {
    // At z=p the equation a(z-p) + h(z-z*)²/2 = 0 has z'=1, z''=-h/a.
    for (x, a) in [
        (1e308, 1.),
        (1., 1e-310),
        (0., f64::from_bits(1)),
        (0., 1e280),
    ] {
        for h in [0., a, -a] {
            let p = Dual2::<1>::variable(x, 0);
            let d = try_ift_lift_1d(x, |v| (v - p) * a, Dual2::from_value(a), h).unwrap();
            let guard = TapeScope::guard_with_hessian();
            let p = TapeScope::with_active(|t| t.input(x));
            let out =
                try_implicit_root_lift_1d(x, |v| (v - p) * a, TapeVar::from_f64(a), h).unwrap();
            let mut t = guard.stop().unwrap();
            let (z, g, m) = t.value_grad_and_hessian(&out, &[p]);
            t.clear();
            assert_eq!((d.val, d.d1[0], d.d2[0][0]), (x, 1., -h / a));
            assert_eq!((z, g[0], m[0][0]), (x, 1., -h / a));
        }
    }
}

#[test]
fn iterated_root_propagates_all_orders_and_the_first_pricing_error() {
    use ql_ad::{Jet1, try_ift_lift_1d_fallible, try_ift_lift_1d_iterated};
    type J = Jet1<Jet1<Dual2<1>>>;
    let p = J::variable(Jet1::variable(Dual2::variable(4., 0)));
    let mut calls = 0;
    let x = try_ift_lift_1d_iterated(2., 4., |x: J| {
        calls += 1;
        x * x - p
    })
    .unwrap();
    assert_eq!(calls, 4);
    // d⁴ sqrt(p)/dp⁴ = −15 / (16 p^(7/2)).
    assert_eq!(x.dv.dv.d2[0][0], -15. / 2048.);
    assert_eq!(
        try_ift_lift_1d_iterated(2., 4., |x: f64| x * x - 5.),
        Ok(2.25)
    );

    let _guard = TapeScope::guard_with_hessian();
    let p = TapeScope::with_active(|tx| tx.input(4.));
    let mark = || TapeScope::with_active(|tx| (tx.len(), tx.mark()));
    let before = mark();
    let mut calls = 0;
    let result = try_ift_lift_1d_fallible(
        2.,
        4.,
        |x: TapeVar| {
            calls += 1;
            let y = x * x - p;
            TapeScope::set_mark();
            if calls == 2 { Err("market") } else { Ok(y) }
        },
        |_| "slope",
    );
    assert_eq!(result, Err("market"));
    assert_eq!(calls, 2);
    assert_eq!(mark(), before);
    assert_eq!(
        try_ift_lift_1d_fallible(2., 0., |_: TapeVar| panic!("unreachable"), |_| "slope"),
        Err("slope")
    );
}

#[test]
fn a_rejected_residual_restores_the_pending_prefix_and_mark() {
    for hessian in [false, true] {
        let guard = if hessian {
            TapeScope::guard_with_hessian()
        } else {
            TapeScope::guard()
        };
        let (x, mut adjoints) = TapeScope::with_active(|t| {
            let x = t.input(0.);
            let u = t.record_unary(x, 0., 2f64.powi(600));
            let v = t.record_unary(u, 0., 2f64.powi(600));
            t.set_mark();
            let y = t.record_jet2_terms(
                &[v],
                0.,
                &[Jet2Term {
                    grad: [ScaledJetCoeff::from_f64(1.).scale_exp2(-1200)],
                    hess: [[ScaledJetCoeff::ZERO]],
                }],
            );
            let mut a = vec![0.; t.len()];
            a[y.idx as usize] = 1.;
            t.propagate_to_mark(&mut a);
            t.rewind_to_mark();
            (x, a)
        });
        let saved = TapeScope::with_active(|t| (t.len(), t.mark()));
        for (slope, error) in [
            (0., AdError::SingularJacobian),
            (f64::NAN, AdError::NonFiniteJacobian),
            (1e-310, AdError::NonFiniteJacobian),
        ] {
            let mut calls = 0;
            let y = try_ift_lift_1d(
                0.,
                |_| {
                    calls += 1;
                    let b = x + 1.;
                    TapeScope::set_mark();
                    b * f64::INFINITY
                },
                TapeVar::from_f64(slope),
                0.,
            );
            assert_eq!(y, Err(error));
            assert_eq!(calls, usize::from(slope == 1e-310));
            assert_eq!(TapeScope::with_active(|t| (t.len(), t.mark())), saved);
        }
        let mut t = guard.stop().unwrap();
        t.propagate_mark_to_start(&mut adjoints);
        assert_eq!(adjoints[x.idx as usize], 1.);
        t.clear();
    }
}

#[test]
fn a_coupled_solve_keeps_the_small_quote_before_and_after_contraction() {
    // -J_theta^-1 J_q exchanges the two coordinates. Forming J_q v in
    // ordinary precision first rounds away the unit move at large s.
    for b in [5., 49., 117., 199.] {
        let map =
            IftSystemSensitivity::from_matrices(&[1., 3., 0., b], 2, 2, &[-3., -1., -b, 0.], 2);
        assert!(map.has_reliable_pivots());
        for exponent in [20, 60, 125, 200, 990] {
            let s = 2f64.powi(exponent);
            assert_eq!(map.jvp(&[s, 1.]), [1., s]);
            // Here the sensitivity column is [s, -s, 1]. Rounding
            // 1/3 and 1/b separately can dominate the final unit.
            let paired = IftSystemSensitivity::from_matrices(
                &[3., 0., 0., 0., b, 0., 0., 0., 1.],
                3,
                3,
                &[-3. * s, b * s, -1.],
                1,
            );
            assert_eq!(paired.jacobian_dtheta_dq().as_slice(), [s, -s, 1.]);
            assert_eq!(paired.vjp(&[1., 1., 0.]), [0.]);
            assert_eq!(paired.vjp(&[1., 1., 1.]), [1.]);
        }
    }
}

#[test]
fn an_exactly_zero_sensitivity_and_a_genuine_subnormal_stay_distinct() {
    let a = [
        19., -1., 2., 0., -1., 21., 0., 0., 2., 2., 16., 0., 0., 0., 0., 1.,
    ];
    for exponent in [50, 100, 700] {
        let s = 2f64.powi(exponent);
        for offset in [1., 2f64.powi(-300), f64::from_bits(1)] {
            // J_q = -A[-s,0,s,offset]ᵀ. The uncoupled final row is exact.
            let system =
                IftSystemSensitivity::from_matrices(&a, 4, 4, &[17. * s, -s, -14. * s, -offset], 1);
            assert_eq!(system.jacobian_dtheta_dq().as_slice(), [-s, 0., s, offset]);
            assert_eq!(system.jvp(&[1.]), [-s, 0., s, offset]);
            assert_eq!(system.vjp(&[1.; 4]), [offset]);
        }
    }
}

#[test]
fn a_single_quote_move_keeps_both_zero_and_a_small_nonzero_pillar() {
    // The second right-hand side differs from the first by A [δ,−δ]ᵀ.
    let s = 2_f64.powi(500);
    let delta = 2_f64.powi(450);
    let map = IftSystemSensitivity::from_matrices(
        &[1., 1., 11., 2.],
        2,
        2,
        &[-s, -s, -2. * s, -2. * s - 9. * delta],
        2,
    );
    assert_eq!(
        map.jacobian_dtheta_dq().as_slice(),
        [0., s, delta, s - delta]
    );
    for seed in [1., -1. / s] {
        assert_eq!(map.jvp(&[seed, 0.]), [0., seed * s]);
        assert_eq!(map.jvp(&[0., seed]), [seed * delta, seed * (s - delta)]);
        assert_eq!(map.vjp(&[seed, 0.]), [0., seed * delta]);
        assert_eq!(map.vjp(&[0., seed]), [seed * s, seed * (s - delta)]);
    }
}

#[test]
fn disjoint_quote_columns_can_couple_during_elimination() {
    let a = [
        15., -1., 0., 2., -1., 24., -1., 0., 1., -1., 21., 0., 2., -1., 0., 20.,
    ];
    // The quote columns are the negatives of columns 3 and 4 of A.
    let system =
        IftSystemSensitivity::from_matrices(&a, 4, 4, &[0., -2., 1., 0., -21., 0., 0., -20.], 2);
    for s in [2f64.powi(100), 2f64.powi(900)] {
        assert_eq!(system.jvp(&[1., s]), [0., 0., 1., s]);
    }
}

#[test]
fn a_rounded_column_does_not_replace_the_transposed_solve() {
    // 1/3 and -1/5 cannot both be stored exactly. The seed 5/3 rounds up.
    let map = IftSystemSensitivity::from_matrices(&[3., 0., 0., 5.], 2, 2, &[-1., 1.], 1);
    let b = 5. / 3.;
    let expected = (-3_f64).mul_add(b, 5.) / 15.;
    let got = map.vjp(&[1., b])[0];
    assert!(
        (got / expected - 1.).abs() < 1e-13,
        "{got:e} vs {expected:e}"
    );
}

#[test]
fn the_forward_start_gap_can_fit_after_the_gross_ratio_overflows() {
    let v = Dual2::<2>::variable;
    let z = forward_start_gap(
        v(0., 0) * 0.125 + 0.5,
        Dual2::from_value(1e308),
        v(1e308, 1),
    );
    let guard = TapeScope::guard_with_hessian();
    let [x, k] = TapeScope::with_active(|t| [t.input(0.), t.input(1e308)]);
    let out = forward_start_gap(x * 0.125 + 0.5, TapeVar::from_f64(1e308), k);
    let mut t = guard.stop().unwrap();
    let (price, g, h) = t.value_grad_and_hessian(&out, &[x, k]);
    t.clear();
    assert_eq!(
        (z.val, z.d1, z.d2),
        (1e308, [-5e307, -1.], [[2.5e307, 0.], [0., 0.]])
    );
    assert_eq!(
        (price, g, h),
        (z.val, z.d1.to_vec(), z.d2.map(Vec::from).to_vec())
    );
}

fn equity<T: Real>(book: f64, quote: T, n: usize) -> PenmanDamodaranResidualIncomeIerpSpec<T> {
    PenmanDamodaranResidualIncomeIerpSpec {
        initial_book_value: T::from_f64(book),
        forecast_roe_schedule: vec![T::from_f64(0.125); n],
        payout_ratio_schedule: vec![T::one(); n],
        terminal_roe: T::from_f64(0.125),
        terminal_growth_rate: T::zero(),
        risk_free_rate: T::zero(),
        equity_beta: T::one(),
        observed_market_price: quote,
    }
}

#[test]
fn residual_income_recovers_a_small_equity_value_after_the_book_charge() {
    for book in [1e16, 1e20, 1e100] {
        for n in 0..=2 {
            let price = Dual2::<1>::variable(1., 0);
            let mut spec = equity(book, price, n);
            spec.forecast_roe_schedule.fill(Dual2::zero());
            spec.terminal_roe = Dual2::from_value(0.1 / book);
            let p = try_solve_penman_damodaran_riv_aeg_and_implied_erp_ift(&spec).unwrap();
            // The first dividend of the constant perpetuity arrives in n+1.
            let r = p.implied_cost_of_equity.val;
            assert!((r * (1. + r).powi(n as i32) - 0.1).abs() < 2e-15);
            assert!((p.riv_intrinsic_value.val - 1.).abs() < 2e-14);
            assert!(p.riv_ddm_clean_surplus_error.val < 2e-14);
            assert_eq!(p.riv_intrinsic_value.d1, price.d1);
            assert_eq!(p.riv_intrinsic_value.d2, price.d2);
        }
    }
}

#[test]
fn extending_the_unchanged_dividend_policy_preserves_the_equity_cost_jet() {
    for (book, price) in [
        (1e-300, 1.),
        (1., 1e150),
        (1e200, 1e200),
        (1.72e308, 1.72e308),
    ] {
        let expected = (book * 0.125) / price;
        for n in [0, 1, 5] {
            let p = equity(book, Dual2::<1>::variable(1., 0) * price, n);
            let r = try_solve_penman_damodaran_riv_aeg_and_implied_erp_ift(&p).unwrap();
            let cost = r.implied_cost_of_equity;
            assert!((cost.val / expected - 1.).abs() < 1e-13);
            assert!((cost.d1[0] / expected + 1.).abs() < 1e-13);
            assert!((cost.d2[0][0] / expected - 2.).abs() < 1e-13);
            assert!((r.d_ierp_d_market_price.val * price / expected + 1.).abs() < 1e-13);
        }
    }
}

#[test]
fn forecast_length_leaves_the_perpetuity_price_risk_unchanged() {
    use ql_ad::Jet1;
    type J = Jet1<Jet1<Dual2<1>>>;
    let p = J::variable(Jet1::variable(Dual2::variable(1., 0)));
    for book in [1e-150, 1., 1e150, 1.71e308] {
        for n in [0, 1, 5] {
            let s = equity(book, p * book, n);
            let r = try_solve_penman_damodaran_riv_aeg_and_implied_erp_ift(&s).unwrap();
            // Every year pays one eighth of book. Calibrated ERP is 1/(8p).
            let cost = r.implied_erp;
            let slope = r.d_ierp_d_market_price * book;
            assert!((cost.v.dv.d2[0][0] + 0.75).abs() < 1e-13);
            assert!((cost.dv.dv.d2[0][0] - 3.).abs() < 1e-13);
            assert!((slope.v.dv.d2[0][0] - 3.).abs() < 1e-13);
            assert!((slope.dv.dv.d2[0][0] + 15.).abs() < 1e-12);
            assert_eq!(r.riv_intrinsic_value.dv.dv.d2[0][0], 0.);
            assert_eq!(r.ddm_intrinsic_value.v.v.d1[0], book);
        }
    }

    let guard = TapeScope::guard_with_hessian();
    let price = TapeScope::with_active(|tx| tx.input(1.));
    let spec = equity(1., Jet1::<_>::variable(price), 3);
    let out = try_solve_penman_damodaran_riv_aeg_and_implied_erp_ift(&spec).unwrap();
    let tape = guard.stop().unwrap();
    let (_, _, h) = tape.value_grad_and_hessian(&out.implied_erp.dv, &[price]);
    assert!((h[0][0] + 0.75).abs() < 1e-13);
}

#[test]
fn implicit_lift_keeps_the_mixed_partial_on_a_first_order_base() {
    use ql_ad::{Dual, Jet1};
    // z² = p, hence z'(4) = 1/4 and z''(4) = -1/32.
    let p = Jet1::<Dual<1>>::variable(Dual::variable(4., 0));
    let out = try_ift_lift_1d(2., |z| z * z - p, Jet1::from_f64(4.), 2.).unwrap();
    assert_eq!(
        (out.v.val, out.v.d[0], out.dv.val, out.dv.d[0]),
        (2., 0.25, 0.25, -1. / 32.)
    );

    let guard = TapeScope::guard();
    let x = TapeScope::with_active(|t| t.input(4.));
    let p = Jet1::<TapeVar>::variable(x);
    let out = try_ift_lift_1d(2., |z| z * z - p, Jet1::from_f64(4.), 2.).unwrap();
    assert_eq!(TapeScope::gradient_from(out.dv).gradient(x), -1. / 32.);
    drop(guard);
}
