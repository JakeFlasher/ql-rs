use ql_xva::{
    LcrHqlaSpec, LcrSpec, LiquidityRatioError, NsfrBucket, NsfrSpec, try_evaluate_lcr,
    try_evaluate_nsfr,
};

#[test]
fn lcr_applies_haircuts_and_both_caps() {
    let report = try_evaluate_lcr(&LcrSpec {
        hqla: LcrHqlaSpec::basel(100.0, 100.0, 100.0),
        gross_outflows: 100.0,
        contractual_inflows: 90.0,
        level2_cap: 0.40,
        level2b_cap: 0.15,
        floor: 1.0,
    })
    .unwrap();
    assert_eq!(report.adjusted_level1, 100.0);
    assert_eq!(report.adjusted_level2a, 85.0);
    assert_eq!(report.adjusted_level2b, 50.0);
    assert!(report.capped_level2a + report.capped_level2b <= 100.0 * 2.0 / 3.0 + 1e-12);
    assert!(report.capped_level2b <= 0.15 / 0.85 * (100.0 + 85.0) + 1e-12);
    assert_eq!(report.eligible_inflows, 75.0);
    assert_eq!(report.net_cash_outflows, 25.0);
    assert!(report.ratio >= 1.0);
}

#[test]
fn lcr_rejects_bad_inputs_and_flags_floor() {
    let mut s = LcrSpec::basel(LcrHqlaSpec::basel(10.0, 0.0, 0.0), 100.0, 0.0);
    s.floor = 2.0;
    let r = try_evaluate_lcr(&s).unwrap();
    assert!(r.floor_breached);
    s.hqla.level2a_haircut = 1.1;
    assert_eq!(
        try_evaluate_lcr(&s),
        Err(LiquidityRatioError::InvalidFactor("level2a_haircut"))
    );
    s.hqla.level2a_haircut = 0.15;
    s.level2_cap = 1.0;
    assert_eq!(
        try_evaluate_lcr(&s),
        Err(LiquidityRatioError::InvalidCap("level2_cap"))
    );
}

#[test]
fn nsfr_aggregates_explicit_factors_and_checks_floor() {
    let r = try_evaluate_nsfr(&NsfrSpec {
        available_stable_funding: vec![
            NsfrBucket {
                amount: 50.0,
                factor: 1.0,
            },
            NsfrBucket {
                amount: 100.0,
                factor: 0.5,
            },
        ],
        required_stable_funding: vec![
            NsfrBucket {
                amount: 100.0,
                factor: 1.0,
            },
            NsfrBucket {
                amount: 100.0,
                factor: 0.5,
            },
        ],
        floor: 1.0,
    })
    .unwrap();
    assert_eq!(r.available_stable_funding, 100.0);
    assert_eq!(r.required_stable_funding, 150.0);
    assert!((r.ratio - 2.0 / 3.0).abs() < 1e-14);
    assert!(r.floor_breached);
}

#[test]
fn nsfr_rejects_negative_amount_and_invalid_factor() {
    let mut s = NsfrSpec {
        available_stable_funding: vec![NsfrBucket {
            amount: -1.0,
            factor: 1.0,
        }],
        required_stable_funding: vec![NsfrBucket {
            amount: 1.0,
            factor: 1.0,
        }],
        floor: 1.0,
    };
    assert_eq!(
        try_evaluate_nsfr(&s),
        Err(LiquidityRatioError::Negative("ASF bucket"))
    );
    s.available_stable_funding[0].amount = 1.0;
    s.available_stable_funding[0].factor = 1.2;
    assert_eq!(
        try_evaluate_nsfr(&s),
        Err(LiquidityRatioError::InvalidFactor("ASF bucket"))
    );
}

#[test]
fn rejects_overflowing_finite_inputs_in_outputs() {
    let huge = try_evaluate_lcr(&LcrSpec::basel(
        LcrHqlaSpec::basel(f64::MAX, f64::MAX, 0.0),
        100.0,
        0.0,
    ));
    assert_eq!(huge, Err(LiquidityRatioError::NonFinite("LCR result")));
}

#[test]
fn unbound_small_level_2b_balance_retains_its_own_amount_and_risk() {
    use ql_ad::Dual;
    let c = Dual::<1>::from_value;
    let b = Dual::variable(1e-16, 0);
    let s = LcrSpec::basel(LcrHqlaSpec::basel(c(100.), c(20.), b), c(50.), c(0.));
    let report = try_evaluate_lcr(&s).unwrap();
    assert_eq!(report.capped_level2b.into_parts(), (b * 0.5).into_parts());
    assert_eq!(report.hqla.d[0], 0.5);
}

#[test]
fn aggregate_l2_cap_already_exhausted_by_l2a_has_no_right_l2b_risk() {
    use ql_ad::Dual;
    let c = Dual::<1>::from_value;
    let s = LcrSpec::basel(
        LcrHqlaSpec::basel(c(100.), c(100.), Dual::variable(0., 0)),
        c(50.),
        c(0.),
    );
    let r = try_evaluate_lcr(&s).unwrap();
    assert_eq!(r.hqla.d[0], 0.);
    assert_eq!(r.capped_level2b.d[0], 0.);
}

#[test]
fn nsfr_capital_floor_is_independent_of_funding_bucket_order() {
    use ql_ad::{Dual2, Real, TapeScope, TapeVar};
    let c = Dual2::<2>::from_value;
    let large = NsfrBucket {
        amount: c(1e16),
        factor: c(1.),
    };
    let small = NsfrBucket {
        amount: Dual2::variable(2., 0),
        factor: Dual2::variable(0.5, 1),
    };
    for large_idx in 0..3 {
        let mut asf = vec![small.clone(); 2];
        asf.insert(large_idx, large.clone());
        let r = try_evaluate_nsfr(&NsfrSpec {
            available_stable_funding: asf,
            required_stable_funding: vec![NsfrBucket {
                amount: c(1e16 + 2.),
                factor: c(1.),
            }],
            floor: c(1.),
        })
        .unwrap();
        assert_eq!(r.ratio.val, 1.);
        assert!(!r.floor_breached);
        assert_eq!(r.available_stable_funding.d1, [1., 4.]);
        assert_eq!(r.available_stable_funding.d2[0][1], 2.);
        assert_eq!(r.ratio.d1[0], 1. / (1e16 + 2.));
    }
    let _guard = TapeScope::guard();
    let big = TapeScope::with_active(|t| t.input(f64::MAX));
    let before = TapeScope::with_active(|t| t.len());
    let row = NsfrBucket {
        amount: big,
        factor: TapeVar::<f64>::one(),
    };
    let s = NsfrSpec {
        available_stable_funding: vec![row.clone(); 2],
        required_stable_funding: vec![row],
        floor: TapeVar::one(),
    };
    assert_eq!(
        try_evaluate_nsfr(&s),
        Err(LiquidityRatioError::NonFinite("NSFR result"))
    );
    assert_eq!(TapeScope::with_active(|t| t.len()), before);
}

#[test]
fn lcr30_contacts_keep_uncapped_stock_then_the_aggregate_cap() {
    use ql_ad::Dual2;
    let c = Dual2::<3>::from_value;
    let var = Dual2::<3>::variable;
    for (l1, a) in [(60., 25.), (70., 15.)] {
        // L1 + 2A = 85. LCR30.36 limits 2B to 15. When L1=60 the
        // LCR30.35 cap of 2/3 L1 also leaves exactly 15 available.
        for b in [15_f64.next_down(), 15., 15_f64.next_up(), 16.] {
            let mut s = LcrSpec::basel(LcrHqlaSpec::basel(c(l1), c(a), var(b, 0)), c(100.), c(0.));
            s.hqla.level2a_haircut = c(0.);
            s.hqla.level2b_haircut = c(0.);
            s.level2_cap = var(0.4, 1);
            s.level2b_cap = var(0.15, 2);
            let r = try_evaluate_lcr(&s).unwrap();
            let used = r.capped_level2b;
            assert_eq!(used.val, b.min(15.));
            assert_eq!(used.d1[0], if b <= 15. { 1. } else { 0. });
            let expected = if b <= 15. {
                None
            } else if l1 == 60. {
                Some((1, 60., 0.6))
            } else {
                Some((2, 85., 0.85))
            };
            for i in [1, 2] {
                if let Some((j, stock, rest)) = expected
                    && i == j
                {
                    assert!((used.d1[i] - stock / (rest * rest)).abs() < 1e-12);
                    assert!((used.d2[i][i] - 2. * stock / (rest * rest * rest)).abs() < 1e-11);
                } else {
                    assert_eq!(used.d1[i], 0.);
                    assert_eq!(used.d2[i][i], 0.);
                }
            }
        }
    }
}

#[test]
fn exact_lcr_floor_survives_small_buckets_and_binding_inflows() {
    // At 100% neither small HQLA positions nor the rounding of reported
    // capped inflows may create a breach.
    let stock = try_evaluate_lcr(&LcrSpec::basel(
        LcrHqlaSpec::basel(1e16, 1. / 0.85, 2.),
        1e16 + 2.,
        0.,
    ))
    .unwrap();
    assert_eq!(stock.hqla, 1e16 + 2.);
    assert_eq!(stock.ratio, 1.);
    assert!(!stock.floor_breached);
    let out = 10_000_000_000_000_006.;
    let flows = try_evaluate_lcr(&LcrSpec::basel(
        LcrHqlaSpec::basel(out / 4., 0., 0.),
        out,
        out,
    ))
    .unwrap();
    assert_eq!(flows.eligible_inflows, out * 0.75);
    assert_eq!(flows.net_cash_outflows, out / 4.);
    assert_eq!(flows.ratio, 1.);
    assert!(!flows.floor_breached);
}

#[test]
fn lcr40_percentage_limit_keeps_the_receivable_on_exact_contact() {
    use ql_ad::Dual;
    let c = Dual::<2>::from_value;
    let v = Dual::<2>::variable;
    for (out, incoming, capped) in [
        (100., 75., false),
        (100., 75_f64.next_up(), true),
        // The rounded 75% ceiling lies above the exact ceiling.
        (10_000_000_000_000_002., 7_500_000_000_000_002., true),
    ] {
        let s = LcrSpec::basel(
            LcrHqlaSpec::basel(c(1.), c(0.), c(0.)),
            v(out, 0),
            v(incoming, 1),
        );
        let r = try_evaluate_lcr(&s).unwrap();
        assert_eq!(
            r.net_cash_outflows.d,
            if capped { [0.25, 0.] } else { [1., -1.] }
        );
        assert_eq!(
            r.eligible_inflows.d,
            if capped { [0.75, 0.] } else { [0., 1.] }
        );
    }
}

#[test]
fn active_lcr_caps_preserve_full_order_and_reverse_cross_terms() {
    use ql_ad::{Dual2, Jet1, Real, TapeScope};

    fn stock<T: Real>(l: T, cap: T) -> T {
        let c = T::from_f64;
        let mut s = LcrSpec::basel(LcrHqlaSpec::basel(l, c(0.), c(100.)), c(100.), c(0.));
        s.level2b_cap = cap;
        try_evaluate_lcr(&s).unwrap().hqla
    }
    let guard = TapeScope::guard_with_hessian();
    let x = TapeScope::with_active(|t| [t.input(85.), t.input(0.15)]);
    let y = stock(x[0], x[1]);
    let mut tape = guard.stop().unwrap();
    let (price, grad, hess) = tape.value_grad_and_hessian(&y, &x);
    assert_eq!(price, 100.);
    assert_eq!(grad[0], 20. / 17.);
    assert!((grad[1] - 100. / 0.85).abs() < 1e-12);
    assert!((hess[0][1] - 1. / 0.85_f64.powi(2)).abs() < 1e-13);
    assert!((hess[1][1] - 200. / 0.85_f64.powi(2)).abs() < 1e-12);
    tape.clear();

    let c = Dual2::<1>::from_value;
    let quote: Jet1<_> = Jet1 {
        v: c(85.),
        dv: c(1.),
    };
    let cap = Jet1 {
        v: Dual2::variable(0.15, 0),
        dv: c(0.),
    };
    let mixed = stock(quote, cap);
    assert!((mixed.dv.d2[0][0] - 2. / 0.85_f64.powi(3)).abs() < 1e-13);
}

#[test]
fn cutoffs_remain_stable_with_custom_caps_and_dyadic_changes_of_unit() {
    use ql_ad::Dual;
    let c = Dual::<1>::from_value;
    for scale in [2_f64.powi(-900), 1., 2_f64.powi(1000)] {
        let mut hqla = LcrHqlaSpec::basel(c(7. * scale), c(scale), Dual::variable(scale, 0));
        hqla.level2a_haircut = c(0.);
        let mut spec = LcrSpec::basel(hqla, c(8. * scale), c(0.));
        spec.level2_cap = c(0.125);
        let r = try_evaluate_lcr(&spec).unwrap();
        assert_eq!(r.hqla.val, 8. * scale);
        assert_eq!(r.capped_level2b.into_parts(), (0., [0.]));
        assert!(!r.floor_breached);
    }
}

#[test]
fn subnormal_custom_cap_preserves_a_strict_constraint() {
    use ql_ad::Dual;
    let c = Dual::<1>::from_value;
    let unit = f64::from_bits(1);
    let mut hqla = LcrHqlaSpec::basel(c(3. * unit), c(0.), Dual::variable(unit, 0));
    hqla.level2b_haircut = c(0.);
    let mut spec = LcrSpec::basel(hqla, c(1.), c(0.));
    spec.level2_cap = c(0.125);
    let r = try_evaluate_lcr(&spec).unwrap();
    // At most 3/7 of a unit remains in 2B. The room rounds to zero.
    assert_eq!(r.hqla.val, 3. * unit);
    assert_eq!(r.capped_level2b.into_parts(), (0., [0.]));
}

#[test]
fn custom_limit_preserves_positive_headroom_after_level_2a() {
    use ql_ad::Dual;
    let c = Dual::<1>::from_value;
    for scale in [2_f64.powi(-500), 1., 2_f64.powi(400)] {
        let amount = |x| Dual {
            val: x * scale,
            d: [x * scale],
        };
        let l1 = amount(6_877_165_699_976_104.);
        let a = amount(4_218_331_962_584_741.);
        let mut hqla = LcrHqlaSpec::basel(l1, a, amount(1.));
        hqla.level2a_haircut = c(0.);
        hqla.level2b_haircut = c(0.);
        let mut spec = LcrSpec::basel(hqla, l1, c(0.));
        // c = 6848788159876741 / 2^54. At unit scale, c L1 - (1-c) A
        // is exactly 2^-54, leaving 1 / 11165610349605243 for 2B.
        spec.level2_cap = c(0.3801841152937658);
        let b = try_evaluate_lcr(&spec).unwrap().capped_level2b;
        assert_eq!(b.into_parts(), amount(8.956071085136467e-17).into_parts());
    }
}

#[test]
fn aggregate_limit_wins_an_exact_tie_between_two_custom_caps() {
    use ql_ad::Dual;
    let c = Dual::<1>::from_value;
    // At 2A = 0.21, both limits give exactly 1 even as binary quotes.
    for a in [0.21_f64.next_down(), 0.21, 0.21_f64.next_up()] {
        let mut hqla = LcrHqlaSpec::basel(c(0.63), Dual::variable(a, 0), c(1.));
        hqla.level2a_haircut = c(0.);
        let mut spec = LcrSpec::basel(hqla, c(1.), c(0.));
        spec.level2_cap = c(0.37);
        spec.level2b_cap = c(0.16);
        let stock = try_evaluate_lcr(&spec).unwrap().hqla;
        assert_eq!(stock.d[0], if a < 0.21 { 1. / 0.84 } else { 0. });
    }
}
