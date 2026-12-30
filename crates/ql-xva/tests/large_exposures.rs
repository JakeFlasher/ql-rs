use ql_xva::{
    LargeExposureError, LargeExposureLine, LargeExposureSpec, try_evaluate_large_exposures,
};

fn line(id: &str, exposure: f64, pre: f64, gsib: bool) -> LargeExposureLine {
    LargeExposureLine {
        counterparty_id: id.into(),
        exposure_value: exposure,
        pre_mitigation_exposure: pre,
        counterparty_is_gsib: gsib,
    }
}

#[test]
fn general_limit_and_large_exposure_threshold_are_reported() {
    let report = try_evaluate_large_exposures(&LargeExposureSpec {
        tier1_capital: 100.0,
        lines: vec![
            line("corp-a", 26.0, 30.0, false),
            line("corp-b", 9.0, 12.0, false),
        ],
        ..LargeExposureSpec::default()
    })
    .unwrap();
    let a = &report.entries[0];
    let b = &report.entries[1];
    assert_eq!(a.applicable_limit_ratio, 0.25);
    assert!(a.limit_breached);
    assert_eq!(a.headroom, -1.0);
    assert!(a.requires_reporting);
    assert!(!b.is_large_exposure);
    assert!(b.requires_reporting); // pre-mitigation value crosses 10%.
    assert_eq!(report.largest_exposure_index, Some(0));
}

#[test]
fn gsib_to_gsib_limit_is_fifteen_percent() {
    let report = try_evaluate_large_exposures(&LargeExposureSpec {
        tier1_capital: 100.0,
        reporting_bank_is_gsib: true,
        lines: vec![line("gsib", 16.0, 16.0, true)],
        ..LargeExposureSpec::default()
    })
    .unwrap();
    let entry = &report.entries[0];
    assert_eq!(entry.applicable_limit_ratio, 0.15);
    assert_eq!(entry.limit_amount, 15.0);
    assert!(entry.limit_breached);
}

#[test]
fn gsib_limit_is_inclusive_for_forward_risk_too() {
    use ql_ad::Dual;
    for exposure in [1.5_f64.next_down(), 1.5, 1.5_f64.next_up()] {
        let report = try_evaluate_large_exposures(&LargeExposureSpec {
            tier1_capital: Dual::<1>::from_value(10.),
            reporting_bank_is_gsib: true,
            lines: vec![LargeExposureLine {
                counterparty_id: "gsib".into(),
                exposure_value: Dual::variable(exposure, 0),
                pre_mitigation_exposure: Dual::from_value(2.),
                counterparty_is_gsib: true,
            }],
            ..LargeExposureSpec::default()
        })
        .unwrap();
        let row = &report.entries[0];
        assert_eq!(row.limit_breached, exposure > 1.5);
        assert_eq!(row.exposure_ratio.val, exposure / 10.);
        assert_eq!(row.exposure_ratio.d, [0.1]);
    }
}

#[test]
fn duplicate_connected_lines_preserve_first_order_and_aggregate() {
    let report = try_evaluate_large_exposures(&LargeExposureSpec {
        tier1_capital: 100.0,
        lines: vec![
            line("z", 4.0, 5.0, false),
            line("b", 7.0, 7.0, false),
            line("z", 6.0, 8.0, false),
            line("a", 10.0, 10.0, false),
        ],
        ..LargeExposureSpec::default()
    })
    .unwrap();
    let order: Vec<_> = report
        .entries
        .iter()
        .map(|e| e.counterparty_id.as_str())
        .collect();
    assert_eq!(order, ["z", "b", "a"]);
    assert_eq!(report.largest_exposure_index, Some(2));
    assert_eq!(report.entries[0].exposure_value, 10.0);
    assert_eq!(report.entries[0].pre_mitigation_exposure, 13.0);
}

#[test]
fn invalid_capital_ids_and_classification_are_typed() {
    let mut spec = LargeExposureSpec {
        tier1_capital: 0.0,
        lines: vec![line("a", 1.0, 1.0, false)],
        ..LargeExposureSpec::default()
    };
    assert_eq!(
        try_evaluate_large_exposures(&spec),
        Err(LargeExposureError::InvalidTier1Capital)
    );
    spec.tier1_capital = 100.0;
    for id in ["", "  "] {
        spec.lines = vec![line(id, 1.0, 1.0, false)];
        assert_eq!(
            try_evaluate_large_exposures(&spec),
            Err(LargeExposureError::EmptyCounterpartyId)
        );
    }
    spec.lines = vec![line("a", 1.0, 1.0, false), line("a", 2.0, 2.0, true)];
    assert_eq!(
        try_evaluate_large_exposures(&spec),
        Err(LargeExposureError::InconsistentClassification)
    );
}

#[test]
fn gsib_counterparty_uses_general_limit_for_non_gsib_reporting_bank() {
    let report = try_evaluate_large_exposures(&LargeExposureSpec {
        tier1_capital: 100.0,
        reporting_bank_is_gsib: false,
        lines: vec![line("gsib", 20.0, 20.0, true)],
        ..LargeExposureSpec::default()
    })
    .unwrap();
    assert_eq!(report.entries[0].applicable_limit_ratio, 0.25);
    assert!(!report.entries[0].limit_breached);
}

#[test]
fn lex20_reporting_covers_largest_connected_groups_and_pre_mitigation_threshold() {
    // All post-CRM values are below 10%. Merge the last counterparty before
    // ranking, and retain the same last-maximum tie policy at the cutoff.
    let mut lines = vec![
        line("early tie", 1., 1., false),
        line("later tie", 1., 1., false),
        line("pre", 0.5, 10., false),
        line("small", 0.4, 0.4, false),
        line("split", 0.75, 0.75, false),
    ];
    lines.extend((0..18).map(|i| line(&i.to_string(), 2., 2., false)));
    lines.push(line("split", 0.75, 0.75, false));
    let report = try_evaluate_large_exposures(&LargeExposureSpec {
        tier1_capital: 100.,
        lines,
        ..Default::default()
    })
    .unwrap();
    assert_eq!(report.largest_exposure_index, Some(22));
    for (i, entry) in report.entries.iter().enumerate() {
        assert!(!entry.is_large_exposure);
        assert_eq!(entry.requires_reporting, !matches!(i, 0 | 3), "{entry:?}");
    }
}

#[test]
fn lex20_counts_small_connected_lines_that_jointly_breach_the_limit() {
    for large_idx in 0..3 {
        let mut lines = vec![line("group", 1., 1., false); 2];
        lines.insert(large_idx, line("group", 1e16, 1e16, false));
        let report = try_evaluate_large_exposures(&LargeExposureSpec {
            tier1_capital: 4e16,
            lines,
            ..Default::default()
        })
        .unwrap();
        let entry = &report.entries[0];
        assert_eq!(entry.headroom, -2.);
        assert!(entry.limit_breached);
    }
}

#[test]
fn lex20_limit_breaches_require_reporting_even_under_a_stricter_custom_limit() {
    let mut lines: Vec<_> = (0..20)
        .map(|i| line(&i.to_string(), 9., 9., false))
        .collect();
    lines.push(line("gsib", 6., 6., true));
    let report = try_evaluate_large_exposures(&LargeExposureSpec {
        tier1_capital: 100.,
        reporting_bank_is_gsib: true,
        gsib_limit_ratio: 0.05,
        lines,
        ..Default::default()
    })
    .unwrap();
    let entry = &report.entries[20];
    assert!(entry.limit_breached && !entry.is_large_exposure);
    assert!(entry.requires_reporting);
}

#[test]
fn connected_groups_resolve_rounded_ties_before_rank_and_threshold_tests() {
    for tiny in [1., 1e-200] {
        let mut lines = vec![
            line("first", 1e16, 1e16, false),
            line("second", 1e16, 1e16, false),
            line("first", tiny, tiny, false),
        ];
        let report = try_evaluate_large_exposures(&LargeExposureSpec {
            tier1_capital: 4e16,
            lines: lines.clone(),
            ..Default::default()
        })
        .unwrap();
        assert_eq!(report.largest_exposure_index, Some(0));
        assert_eq!(report.entries[0].headroom, -tiny);
        assert!(report.entries[0].limit_breached);
        assert!(!report.entries[1].limit_breached);

        // Only one slot remains after the nineteen larger groups.
        lines.extend((0..19).map(|i| line(&i.to_string(), 2e16, 2e16, false)));
        let report = try_evaluate_large_exposures(&LargeExposureSpec {
            tier1_capital: 1e18,
            lines,
            ..Default::default()
        })
        .unwrap();
        assert!(report.entries[0].requires_reporting);
        assert!(!report.entries[1].requires_reporting);
    }

    let mut lines: Vec<_> = (0..20)
        .map(|i| line(&i.to_string(), 2e16, 2e16, false))
        .collect();
    lines.extend([
        line("below", 1e16 - 2., 1e16 - 2., false),
        line("below", 1., 1., false),
    ]);
    let report = try_evaluate_large_exposures(&LargeExposureSpec {
        tier1_capital: 1e17,
        lines,
        ..Default::default()
    })
    .unwrap();
    let row = &report.entries[20];
    assert!(!row.is_large_exposure && !row.requires_reporting);
}

#[test]
fn lex_percentages_round_once_in_cash_and_keep_the_active_limit() {
    use ql_ad::Dual2;
    let d = Dual2::<2>::from_value;
    for x in [0.9_f64.next_down(), 0.9, 0.9_f64.next_up()] {
        let report = try_evaluate_large_exposures(&LargeExposureSpec {
            tier1_capital: Dual2::variable(6., 0),
            reporting_bank_is_gsib: true,
            gsib_limit_ratio: Dual2::variable(0.15, 1),
            lines: vec![LargeExposureLine {
                counterparty_id: "gsib".into(),
                exposure_value: d(x),
                pre_mitigation_exposure: d(x),
                counterparty_is_gsib: true,
            }],
            ..Default::default()
        })
        .unwrap();
        let row = &report.entries[0];
        assert_eq!(row.limit_amount.val, 0.9);
        assert_eq!(row.limit_breached, x > 0.9);
        assert_eq!(row.headroom.val, 0.9 - x);
        assert_eq!(row.headroom.d1, [0.15, 6.]);
        assert_eq!(row.headroom.d2, [[0., 1.], [1., 0.]]);
    }
    let report = try_evaluate_large_exposures(&LargeExposureSpec {
        tier1_capital: f64::from_bits(3),
        lines: vec![
            line("zero", 0., 0., false),
            line("one", f64::from_bits(1), 0., false),
        ],
        ..Default::default()
    })
    .unwrap();
    assert!(!report.entries[0].is_large_exposure);
    assert!(report.entries[1].limit_breached);
}

#[test]
fn active_cash_limit_and_ratio_keep_small_offsets_and_roll_back_on_error() {
    use ql_ad::{Dual2, Real, TapeScope, TapeVar};
    fn book<T: Real>(x: T, unit: f64, split: bool) -> LargeExposureSpec<T> {
        let line = |amount| LargeExposureLine {
            counterparty_id: "bank".into(),
            exposure_value: amount,
            pre_mitigation_exposure: amount,
            counterparty_is_gsib: false,
        };
        let mut lines = vec![line((x * 1e16 + 25.) * unit)];
        if split {
            lines.push(line(x * unit));
        }
        LargeExposureSpec {
            tier1_capital: (x * 4e16 + 100.) * unit,
            general_limit_ratio: x * 1e-20 + 0.25,
            lines,
            ..Default::default()
        }
    }
    let close = |x: f64, y: f64| assert!((x / y - 1.).abs() < 1e-13, "{x:e} vs {y:e}");
    for unit in [2_f64.powi(-420), 1., 2_f64.powi(420)] {
        let guard = TapeScope::guard_with_hessian();
        let x = TapeScope::with_active(|t| t.input(0.));
        let mut ys = vec![];
        for split in [true, false] {
            let b = book(Dual2::<1>::variable(0., 0), unit, split);
            let f = try_evaluate_large_exposures(&b).unwrap();
            let t = try_evaluate_large_exposures(&book(x, unit, split)).unwrap();
            let a = &f.entries[0];
            assert!(!a.limit_breached && a.is_large_exposure);
            if split {
                // E/C = 1/4 + x / (100 + 4e16 x).
                close(a.exposure_ratio.d1[0], 0.01);
                close(a.exposure_ratio.d2[0][0], -8e12);
                ys.push((t.entries[0].exposure_ratio, 0.01, -8e12));
            }
            // L C - E = 1e-20 x C less the optional second line.
            let slope = if split { -unit } else { 1e-18 * unit };
            close(a.headroom.d1[0], slope);
            close(a.headroom.d2[0][0], 8e-4 * unit);
            ys.push((t.entries[0].headroom, slope, 8e-4 * unit));
        }
        let mut bad = book(x, unit, true);
        bad.tier1_capital = x + 1e-300;
        bad.lines[0].exposure_value = TapeVar::from_f64(1e300);
        let before = TapeScope::with_active(|t| t.len());
        assert!(matches!(
            try_evaluate_large_exposures(&bad),
            Err(LargeExposureError::NonFiniteResult)
        ));
        assert_eq!(before, TapeScope::with_active(|t| t.len()));
        let tape = guard.stop().unwrap();
        for (y, first, second) in ys {
            let (_, g, h) = tape.value_grad_and_hessian(&y, &[x]);
            close(g[0], first);
            close(h[0][0], second);
        }
    }
}

#[test]
fn shared_high_lanes_keep_capital_exposure_cancellations() {
    use ql_ad::Dual;
    type D = Dual<65>;
    let seed = |v, lane, derivative| {
        let mut x = D::variable(v, lane);
        x.d[64] = derivative;
        x
    };
    let line = |amount| LargeExposureLine {
        counterparty_id: "group".into(),
        exposure_value: amount,
        pre_mitigation_exposure: amount,
        counterparty_is_gsib: false,
    };
    let mut spec = LargeExposureSpec {
        tier1_capital: seed(100., 0, 4e16),
        general_limit_ratio: seed(0.25, 1, 1e-20),
        lines: vec![line(seed(25., 2, 1e16))],
        ..Default::default()
    };
    let first = try_evaluate_large_exposures(&spec).unwrap();
    // (100 + 4e16 x)(1/4 + 1e−20 x) − (25 + 1e16 x)
    assert!((first.entries[0].headroom.d[64] - 1e-18).abs() < 1e-32);
    spec.lines.push(line(seed(0., 3, 1.)));
    let next = try_evaluate_large_exposures(&spec).unwrap();
    // In the shared direction, E/C = 1/4 + x/(100 + 4e16 x).
    assert_eq!(next.entries[0].headroom.d[64], -1.);
    assert_eq!(next.entries[0].exposure_ratio.d[64], 0.01);
    assert_eq!(&next.entries[0].headroom.d[..4], &[0.25, 100., -1., -1.]);
}

#[test]
fn connected_ratio_scales_risk_before_rounding_the_numerator() {
    use ql_ad::{Dual, Dual2, Real, TapeScope};
    fn ratio<T: Real>(capital: T, exposure: T) -> T {
        let line = |x| LargeExposureLine {
            counterparty_id: "bank".into(),
            exposure_value: x,
            pre_mitigation_exposure: x,
            counterparty_is_gsib: false,
        };
        let report = try_evaluate_large_exposures(&LargeExposureSpec {
            tier1_capital: capital,
            lines: vec![line(exposure), line(T::from_f64(exposure.val()))],
            ..Default::default()
        })
        .unwrap();
        report.entries[0].exposure_ratio
    }
    for (c, e, dc, de) in [
        (1e200, 1.5e200, 1e308, 1e250),
        (1e-200, 1.5e-201, 1e-323, 1e-323),
        (4e-298, 5e-299, f64::from_bits(1), f64::from_bits(1)),
        (1e-306, 1e-307, 1e-323, 0.),
    ] {
        // (2e + de x)/(c + dc x).
        let slope = de / c - 2. * (e / c) * (dc / c);
        let gamma = -2. * slope * (dc / c);
        let x = Dual::<1>::variable(0., 0);
        let first = ratio(x * dc + c, x * de + e);
        let x = Dual2::<1>::variable(0., 0);
        let second = ratio(x * dc + c, x * de + e);
        let guard = TapeScope::guard_with_hessian();
        let x = TapeScope::with_active(|t| t.input(0.));
        let y = ratio(x * dc + c, x * de + e);
        let tape = guard.stop().unwrap();
        let (_, g, h) = tape.value_grad_and_hessian(&y, &[x]);
        for v in [first.d[0], second.d1[0], g[0]] {
            assert!((v / slope - 1.).abs() < 2e-14, "{v:e} vs {slope:e}");
        }
        for v in [second.d2[0][0], h[0][0]] {
            assert!((v / gamma - 1.).abs() < 2e-14, "{v:e} vs {gamma:e}");
        }
    }
}

#[test]
fn shared_capital_or_limit_changes_are_netted_before_first_rounding() {
    use ql_ad::Dual;
    let (a, b) = (0.11_f64, 0.3_f64);
    let change = a * b;
    let offset = a.mul_add(b, -change);
    assert_ne!(offset, 0.);
    for vary_capital in [true, false] {
        let c = Dual {
            val: b,
            d: [if vary_capital { b } else { 0. }],
        };
        let l = Dual {
            val: a,
            d: [if vary_capital { 0. } else { a }],
        };
        let e = Dual {
            val: change,
            d: [change],
        };
        let report = try_evaluate_large_exposures(&LargeExposureSpec {
            tier1_capital: c,
            general_limit_ratio: l,
            lines: vec![LargeExposureLine {
                counterparty_id: "bank".into(),
                exposure_value: e,
                pre_mitigation_exposure: e,
                counterparty_is_gsib: false,
            }],
            ..Default::default()
        })
        .unwrap();
        assert_eq!(report.entries[0].headroom.d[0], offset);
    }
}

#[test]
fn connected_ratio_keeps_the_third_rate_derivative() {
    use ql_ad::{Dual2, Jet1};
    let x = Jet1::<Dual2<1>>::variable(Dual2::variable(0., 0));
    let line = |amount| LargeExposureLine {
        counterparty_id: "group".into(),
        exposure_value: amount,
        pre_mitigation_exposure: amount,
        counterparty_is_gsib: false,
    };
    let report = try_evaluate_large_exposures(&LargeExposureSpec {
        tier1_capital: x + 2.,
        lines: vec![line(x + 1.), line(x * 2. + 1.)],
        ..Default::default()
    })
    .unwrap();
    // (2 + 3x)/(2 + x) = 1 + x − x²/2 + x³/4 + ...
    let r = report.entries[0].exposure_ratio;
    assert_eq!(
        (r.v.val, r.dv.val, r.dv.d1[0], r.dv.d2[0][0]),
        (1., 1., -1., 1.5)
    );
}

#[test]
fn connected_ratio_cancels_the_matching_capital_change_before_nesting() {
    use ql_ad::{Dual2, Jet1};
    let x = Jet1::<Dual2<1>>::variable(Dual2::variable(0., 0));
    let slope = 2_f64.powi(515);
    let tiny = 1. / slope / slope;
    let capital = x * slope + 1.;
    let line = |v| LargeExposureLine {
        counterparty_id: "bank".into(),
        exposure_value: v,
        pre_mitigation_exposure: v,
        counterparty_is_gsib: false,
    };
    for delta in [0., tiny] {
        let r = try_evaluate_large_exposures(&LargeExposureSpec {
            tier1_capital: capital,
            lines: vec![line(capital), line(x * delta)],
            ..Default::default()
        })
        .unwrap()
        .entries[0]
            .exposure_ratio;
        // E/C = 1 + delta*x/(1 + slope*x). The reciprocal by itself
        // has unrepresentable curvature, but every reported lane fits.
        assert_eq!(r.v.val, 1.);
        assert_eq!(r.dv.val, delta);
        assert_eq!(r.dv.d1[0], -2. * delta * slope);
        assert_eq!(r.dv.d2[0][0], 6. * delta * slope * slope);
    }
}

fn connected_group<T: ql_ad::Real>(
    tier1_capital: T,
    amounts: impl IntoIterator<Item = T>,
) -> ql_xva::LargeExposureEntry<T> {
    let lines = amounts
        .into_iter()
        .map(|x| LargeExposureLine {
            counterparty_id: "group".into(),
            exposure_value: x,
            pre_mitigation_exposure: x,
            counterparty_is_gsib: false,
        })
        .collect();
    try_evaluate_large_exposures(&LargeExposureSpec {
        tier1_capital,
        lines,
        ..Default::default()
    })
    .unwrap()
    .entries
    .remove(0)
}

#[test]
fn connected_cash_keeps_disjoint_risk_and_cancelling_exposures() {
    use ql_ad::Dual;
    let c = Dual::<6>::from_value;
    let variable = Dual::<6>::variable;
    let amounts = (0..6)
        .map(|i| variable(if i == 0 { 1e16 } else { 1. }, i))
        .chain([c(1.)]);
    let row = connected_group(c(4e16), amounts);
    assert_eq!(row.exposure_value.val, 1e16 + 6.);
    assert_eq!(row.exposure_value.d, [1.; 6]);
    assert_eq!(row.headroom.val, -6.);
    assert_eq!(row.headroom.d, [-1.; 6]);
    assert!(row.limit_breached);

    // The limit and the displayed exposure coincide. The tiny excess still counts.
    let amounts = [1., 1e-16, 1e-16, 1., 1e16]
        .into_iter()
        .enumerate()
        .map(|(i, x)| variable(x, i));
    let row = connected_group(variable(4. * (1e16 + 2.), 5), amounts);
    assert_eq!(row.limit_amount.val, row.exposure_value.val);
    assert_eq!(row.headroom.val, -2e-16);
    assert_eq!(row.headroom.d, [-1., -1., -1., -1., -1., 0.25]);
    assert!(row.limit_breached);

    // Summing these three overlapping seeds in binary64 would lose the middle one.
    let mut pos = c(1e16);
    pos.d[0] = 1e16;
    let mut neg = c(1.);
    neg.d[0] = -1e16;
    let row = connected_group(c(4e16), [pos, variable(1., 0), neg]);
    assert_eq!(row.exposure_value.val, 1e16 + 2.);
    assert_eq!(row.exposure_value.d[0], 1.);
}

#[test]
fn connected_cash_preserves_curvature_and_recorded_inputs() {
    use ql_ad::{Dual2, Real, TapeScope, TapeVar};
    let variable = Dual2::<3>::variable;
    let [x, y, z] = [variable(1e16, 0), variable(1., 1), variable(1., 2)];
    let row = connected_group(Dual2::from_value(4e16), [x, y * y, z * z]);
    assert_eq!(row.exposure_value.val, 1e16 + 2.);
    assert_eq!(row.exposure_value.d1, [1., 2., 2.]);
    assert_eq!(row.exposure_value.d2[1][1], 2.);
    assert_eq!(row.exposure_value.d2[2][2], 2.);

    let guard = TapeScope::guard_with_hessian();
    let tv = TapeScope::with_active(|t| t.input(1.));
    let c = TapeVar::from_f64;
    let row = connected_group(c(4e16), [c(1e16), tv, c(1.)]);
    let tape = guard.stop().unwrap();
    let (val, grad, hess) = tape.value_grad_and_hessian(&row.headroom, &[tv]);
    assert_eq!(val, -2.);
    assert_eq!(grad[0], -1.);
    assert_eq!(hess[0][0], 0.);
}
