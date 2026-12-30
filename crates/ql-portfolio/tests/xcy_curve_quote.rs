use ql_portfolio::{
    XcyCurrencyV15, XcyCurveQuoteSlotV15, XcyCurveQuoteSpecV15, XcyQuoteKindV15,
    cross_currency_forward_v15, try_bootstrap_xcy_curve_quotes_v15,
};
use ql_time::Date;

fn ois_spec() -> XcyCurveQuoteSpecV15 {
    XcyCurveQuoteSpecV15::new(
        Date::EPOCH,
        vec![
            XcyCurveQuoteSlotV15::new(
                "ois-1y",
                XcyQuoteKindV15::OnshoreCnyOis,
                XcyCurrencyV15::Cny,
                0,
                0,
                Date::from_days(365),
                1.0,
            ),
            XcyCurveQuoteSlotV15::new(
                "ois-2y",
                XcyQuoteKindV15::OnshoreCnyOis,
                XcyCurrencyV15::Cny,
                0,
                1,
                Date::from_days(730),
                1.0,
            ),
        ],
    )
}

#[test]
fn triangular_ois_dual2_has_curvature_and_fd_agreement() {
    let spec = ois_spec();
    let q = [0.03, 0.035];
    let pullback = try_bootstrap_xcy_curve_quotes_v15(&spec, q).unwrap();
    assert!(pullback.pillar_jets[0].d2[0][0].abs() > 1e-12);
    assert!(pullback.hessian_symmetric);
    assert!(pullback.max_scaled_solve_residual < 1e-12);
    let eps = 1e-4;
    let mut up = q;
    up[0] += eps;
    let mut down = q;
    down[0] -= eps;
    let up = try_bootstrap_xcy_curve_quotes_v15(&spec, up).unwrap();
    let down = try_bootstrap_xcy_curve_quotes_v15(&spec, down).unwrap();
    let grad = (up.pillar_jets[0].val - down.pillar_jets[0].val) / (2.0 * eps);
    let hess = (up.pillar_jets[0].val - 2.0 * pullback.pillar_jets[0].val
        + down.pillar_jets[0].val)
        / (eps * eps);
    assert!((grad - pullback.pillar_jets[0].d1[0]).abs() < 1e-6);
    assert!((hess - pullback.pillar_jets[0].d2[0][0]).abs() < 1e-6);
}

#[test]
fn cds_fx_basis_triangular_path_is_finite() {
    let mut fx = XcyCurveQuoteSlotV15::new(
        "fx",
        XcyQuoteKindV15::FxForward,
        XcyCurrencyV15::Cny,
        1,
        0,
        Date::from_days(365),
        1.0,
    );
    fx.foreign = Some(XcyCurrencyV15::Usd);
    let mut basis = XcyCurveQuoteSlotV15::new(
        "basis",
        XcyQuoteKindV15::CrossCurrencyBasis,
        XcyCurrencyV15::Cny,
        2,
        0,
        Date::from_days(365),
        1.0,
    );
    basis.foreign = Some(XcyCurrencyV15::Usd);
    let spec = XcyCurveQuoteSpecV15::new(
        Date::EPOCH,
        vec![
            XcyCurveQuoteSlotV15::new(
                "cny",
                XcyQuoteKindV15::OnshoreCnyOis,
                XcyCurrencyV15::Cny,
                0,
                0,
                Date::from_days(365),
                1.0,
            ),
            XcyCurveQuoteSlotV15::new(
                "usd",
                XcyQuoteKindV15::OffshoreUsdOis,
                XcyCurrencyV15::Usd,
                0,
                0,
                Date::from_days(365),
                1.0,
            ),
            fx,
            basis,
        ],
    );
    let result = try_bootstrap_xcy_curve_quotes_v15(&spec, [0.03, 0.02, 7.2, 0.001]).unwrap();
    assert!(result.max_scaled_solve_residual < 1e-12);
    assert!(result.hessian_symmetric);
    assert!(result.pillar_jets[3].d1[3].abs() > 1e-4);
    assert!(result.pillar_jets[3].d2[3][3].abs() > 1e-10);
    assert!(result.pillar_jets[3].d2[3][0].abs() > 1e-10);
    assert!(result.pillar_jets[3].d2[3][1].abs() > 1e-10);
    for (a, b) in [(0, 1), (0, 3), (1, 3)] {
        let fd = mixed_hessian_fd(&spec, [0.03, 0.02, 7.2, 0.001], 3, a, b);
        assert!(
            (fd - result.pillar_jets[3].d2[a][b]).abs() < 1e-7,
            "mixed basis Hessian ({a}, {b}): FD {fd}, IFT {}",
            result.pillar_jets[3].d2[a][b]
        );
    }
}

#[test]
fn multi_year_basis_quote_matches_central_fd_gradient_and_hessian() {
    let mut fx = XcyCurveQuoteSlotV15::new(
        "fx-2y",
        XcyQuoteKindV15::FxForward,
        XcyCurrencyV15::Cny,
        1,
        0,
        Date::from_days(730),
        1.0,
    );
    fx.foreign = Some(XcyCurrencyV15::Usd);
    let mut basis = XcyCurveQuoteSlotV15::new(
        "basis-2y",
        XcyQuoteKindV15::CrossCurrencyBasis,
        XcyCurrencyV15::Cny,
        2,
        0,
        Date::from_days(730),
        1.0,
    );
    basis.foreign = Some(XcyCurrencyV15::Usd);
    let spec = XcyCurveQuoteSpecV15::new(
        Date::EPOCH,
        vec![
            XcyCurveQuoteSlotV15::new(
                "cny-2y",
                XcyQuoteKindV15::OnshoreCnyOis,
                XcyCurrencyV15::Cny,
                0,
                0,
                Date::from_days(730),
                1.0,
            ),
            XcyCurveQuoteSlotV15::new(
                "usd-2y",
                XcyQuoteKindV15::OffshoreUsdOis,
                XcyCurrencyV15::Usd,
                0,
                0,
                Date::from_days(730),
                1.0,
            ),
            fx,
            basis,
        ],
    );
    let quotes = [0.03, 0.02, 7.2, 0.001];
    let center = try_bootstrap_xcy_curve_quotes_v15(&spec, quotes).unwrap();
    assert_eq!(center.parity_residual, 0.0);
    let eps = 1e-5;
    let mut up = quotes;
    up[3] += eps;
    let mut down = quotes;
    down[3] -= eps;
    let up = try_bootstrap_xcy_curve_quotes_v15(&spec, up).unwrap();
    let down = try_bootstrap_xcy_curve_quotes_v15(&spec, down).unwrap();
    let grad = (up.pillar_jets[3].val - down.pillar_jets[3].val) / (2.0 * eps);
    let hess = (up.pillar_jets[3].val - 2.0 * center.pillar_jets[3].val + down.pillar_jets[3].val)
        / (eps * eps);
    assert!((grad - center.pillar_jets[3].d1[3]).abs() < 1e-7);
    assert!((hess - center.pillar_jets[3].d2[3][3]).abs() < 1e-7);
}

#[test]
fn cip_consistent_spot_ois_basis_and_forward_has_zero_parity_residual() {
    let maturity = Date::from_days(730);
    let mut spot = XcyCurveQuoteSlotV15::new(
        "spot",
        XcyQuoteKindV15::FxForward,
        XcyCurrencyV15::Cny,
        1,
        0,
        Date::EPOCH,
        1.0,
    );
    spot.foreign = Some(XcyCurrencyV15::Usd);
    let mut basis = XcyCurveQuoteSlotV15::new(
        "basis-2y",
        XcyQuoteKindV15::CrossCurrencyBasis,
        XcyCurrencyV15::Cny,
        2,
        0,
        maturity,
        1.0,
    );
    basis.foreign = Some(XcyCurrencyV15::Usd);
    let base_spec = XcyCurveQuoteSpecV15::new(
        Date::EPOCH,
        vec![
            XcyCurveQuoteSlotV15::new(
                "cny-2y",
                XcyQuoteKindV15::OnshoreCnyOis,
                XcyCurrencyV15::Cny,
                0,
                0,
                maturity,
                1.0,
            ),
            XcyCurveQuoteSlotV15::new(
                "usd-2y",
                XcyQuoteKindV15::OffshoreUsdOis,
                XcyCurrencyV15::Usd,
                0,
                0,
                maturity,
                1.0,
            ),
            spot.clone(),
            basis.clone(),
        ],
    );
    let base = try_bootstrap_xcy_curve_quotes_v15(&base_spec, [0.03, 0.02, 7.2, 0.001]).unwrap();
    let t = 2.0;
    let domestic_discount = (-base.pillar_jets[0].val * t).exp();
    let foreign_discount = (-base.pillar_jets[1].val * t).exp();
    let forward = cross_currency_forward_v15(
        7.20,
        domestic_discount,
        foreign_discount,
        base.pillar_jets[3].val,
        t,
    )
    .unwrap();

    let mut forward_slot = XcyCurveQuoteSlotV15::new(
        "fx-2y",
        XcyQuoteKindV15::FxForward,
        XcyCurrencyV15::Cny,
        1,
        0,
        maturity,
        1.0,
    );
    forward_slot.foreign = Some(XcyCurrencyV15::Usd);
    let spec = XcyCurveQuoteSpecV15::new(
        Date::EPOCH,
        vec![
            base_spec.slots[0].clone(),
            base_spec.slots[1].clone(),
            spot,
            forward_slot,
            basis,
        ],
    );
    let result =
        try_bootstrap_xcy_curve_quotes_v15(&spec, [0.03, 0.02, 7.20, forward, 0.001]).unwrap();
    assert!(result.parity_residual < 1e-12);
    assert!(result.hessian_symmetric);

    let perturbed =
        try_bootstrap_xcy_curve_quotes_v15(&spec, [0.03, 0.02, 7.20, forward + 0.05, 0.001])
            .unwrap();
    assert!((perturbed.parity_residual - 0.05).abs() < 1e-12);
}

#[test]
fn par_cds_pillar_has_second_order_lift() {
    let spec = XcyCurveQuoteSpecV15::new(
        Date::EPOCH,
        vec![XcyCurveQuoteSlotV15::new(
            "cds",
            XcyQuoteKindV15::ParCds,
            XcyCurrencyV15::Usd,
            0,
            0,
            Date::from_days(365),
            1.0,
        )],
    );
    let result = try_bootstrap_xcy_curve_quotes_v15(&spec, [0.01]).unwrap();
    assert!(result.pillar_jets[0].d2[0][0].abs() > 1e-12);
    assert!(result.max_scaled_solve_residual < 1e-12);
}

#[test]
fn fx_spot_at_as_of_is_accepted() {
    let mut slot = XcyCurveQuoteSlotV15::new(
        "spot",
        XcyQuoteKindV15::FxForward,
        XcyCurrencyV15::Cny,
        0,
        0,
        Date::EPOCH,
        1.0,
    );
    slot.foreign = Some(XcyCurrencyV15::Usd);
    let spec = XcyCurveQuoteSpecV15::new(Date::EPOCH, vec![slot]);
    let result = try_bootstrap_xcy_curve_quotes_v15(&spec, [7.2]).unwrap();
    assert_eq!(result.pillar_jets[0].val, 7.2);
}

// Richardson-extrapolated four-corner primal differences remove the O(h^2)
// truncation error without reusing any AD derivative lanes.
fn mixed_hessian_fd<const Q: usize>(
    spec: &XcyCurveQuoteSpecV15,
    quotes: [f64; Q],
    pillar: usize,
    a: usize,
    b: usize,
) -> f64 {
    let stencil = |h: f64| {
        let value = |da, db| {
            let mut q = quotes;
            q[a] += da * h;
            q[b] += db * h;
            try_bootstrap_xcy_curve_quotes_v15(spec, q)
                .unwrap()
                .pillar_jets[pillar]
                .val
        };
        ((value(1.0, 1.0) - value(1.0, -1.0)) - (value(-1.0, 1.0) - value(-1.0, -1.0)))
            / (4.0 * h * h)
    };
    (4.0 * stencil(2.5e-4) - stencil(5e-4)) / 3.0
}

#[test]
fn exact_ift_mixed_hessians_match_high_accuracy_primal_fd_and_quote_units() {
    let spec = ois_spec();
    let quotes = [0.03, 0.035];
    let base = try_bootstrap_xcy_curve_quotes_v15(&spec, quotes).unwrap();
    let fd = mixed_hessian_fd(&spec, quotes, 1, 0, 1);
    assert!(base.pillar_jets[1].d2[0][1].abs() > 1e-3);
    assert!((fd - base.pillar_jets[1].d2[0][1]).abs() < 1e-7);
    let mut cds = spec.clone();
    for slot in &mut cds.slots {
        slot.kind = XcyQuoteKindV15::ParCds;
    }
    let cds_result = try_bootstrap_xcy_curve_quotes_v15(&cds, quotes).unwrap();
    assert!(
        (mixed_hessian_fd(&cds, quotes, 1, 0, 1) - cds_result.pillar_jets[1].d2[0][1]).abs() < 1e-7
    );
    for units in [[1e-4, 1e-2], [1e-2, 1e-4]] {
        let mut scaled = spec.clone();
        for (slot, unit) in scaled.slots.iter_mut().zip(units) {
            slot.quote_unit = unit;
        }
        let result = try_bootstrap_xcy_curve_quotes_v15::<2>(
            &scaled,
            std::array::from_fn(|i| quotes[i] * units[i]),
        )
        .unwrap();
        for (jet, reference) in result.pillar_jets.iter().zip(&base.pillar_jets) {
            assert!((jet.val - reference.val).abs() < 1e-14);
            for i in 0..2 {
                assert!((jet.d1[i] * units[i] - reference.d1[i]).abs() < 1e-12);
                for j in 0..2 {
                    assert!(
                        (jet.d2[i][j] * units[i] * units[j] - reference.d2[i][j]).abs() < 1e-11
                    );
                }
            }
        }
    }
}

fn scheduled_spec(recovery: f64) -> ql_portfolio::XcyScheduledCurveSpecV16 {
    use ql_portfolio::*;
    let coupon = |year: i32| ConvertibleCurveCouponV14 {
        accrual_start: Date::from_days((year - 1) * 365),
        accrual_end: Date::from_days(year * 365),
        payment_date: Date::from_days(year * 365),
        accrual_fraction: 1.0,
    };
    XcyScheduledCurveSpecV16 {
        currency: XcyCurrencyV15::Cnh,
        calibration: ConvertibleCurveQuoteSpecV14 {
            as_of: Date::EPOCH,
            currency: ccb::Currency::Other("CNH".into()),
            curves: vec![
                ConvertibleCurveBlockV14 {
                    id: "ois".into(),
                    role: ConvertibleCurveRoleV14::Discount,
                    pillar_dates: vec![Date::from_days(365), Date::from_days(730)],
                },
                ConvertibleCurveBlockV14 {
                    id: "credit".into(),
                    role: ConvertibleCurveRoleV14::Credit {
                        issuer_id: "issuer".into(),
                        recovery,
                        discount_curve: 0,
                    },
                    pillar_dates: vec![Date::from_days(365), Date::from_days(730)],
                },
            ],
            quote_ids: vec!["ois1".into(), "ois2".into(), "cds1".into(), "cds2".into()],
            quote_units: vec![1.0; 4],
            slots: vec![
                ConvertibleCurveQuoteSlotV14::Pillar {
                    curve: 0,
                    pillar: 0,
                    helper: ConvertibleCurveHelperV14::Deposit {
                        curve: 0,
                        start: Date::EPOCH,
                        end: Date::from_days(365),
                        accrual: 1.0,
                    },
                },
                ConvertibleCurveQuoteSlotV14::Pillar {
                    curve: 0,
                    pillar: 1,
                    helper: ConvertibleCurveHelperV14::Deposit {
                        curve: 0,
                        start: Date::EPOCH,
                        end: Date::from_days(730),
                        accrual: 2.0,
                    },
                },
                ConvertibleCurveQuoteSlotV14::Pillar {
                    curve: 1,
                    pillar: 0,
                    helper: ConvertibleCurveHelperV14::ParCds {
                        credit_curve: 0,
                        step_in: Date::EPOCH,
                        cash_settlement: Date::EPOCH,
                        coupons: vec![coupon(1)],
                        accrued_rebate: 0.0,
                    },
                },
                ConvertibleCurveQuoteSlotV14::Pillar {
                    curve: 1,
                    pillar: 1,
                    helper: ConvertibleCurveHelperV14::ParCds {
                        credit_curve: 0,
                        step_in: Date::EPOCH,
                        cash_settlement: Date::EPOCH,
                        coupons: vec![coupon(1), coupon(2)],
                        accrued_rebate: 0.0,
                    },
                },
            ],
        },
    }
}
fn scheduled_config() -> ql_portfolio::ConvertibleCurveBootstrapConfigV14 {
    ql_portfolio::ConvertibleCurveBootstrapConfigV14 {
        coordinate_brackets: vec![[0.5, 1.2], [0.5, 1.2], [1e-8, 1.0], [1e-8, 1.0]],
        root_coordinate_tolerance: 1e-10,
        residual_tolerance: 1e-10,
        max_iterations: 100,
        max_scaled_condition: 1e10,
    }
}
#[test]
fn scheduled_cds_recovery_and_discount_binding_preserve_mixed_risk() {
    use ql_portfolio::*;
    let quotes = [0.02, 0.04, 0.01, 0.015];
    let spec = scheduled_spec(0.4);
    let config = scheduled_config();
    let a = try_bootstrap_xcy_scheduled_curve_v16(&spec, quotes, &config).unwrap();
    let b = try_bootstrap_xcy_scheduled_curve_v16(&scheduled_spec(0.2), quotes, &config).unwrap();
    assert!(a.pillar_jets[3].val > b.pillar_jets[3].val);
    assert!(a.pillar_jets[3].d2[0][3].abs() > 1e-8);
    assert!(a.max_scaled_solve_residual < 1e-10 && a.scaled_condition.is_finite());
    let discount = xcy_scheduled_discount_v16(&spec, &a.curves, 0, Date::from_days(500)).unwrap();
    assert!(discount.val > 0.0 && discount.val < 1.0);
    assert!(xcy_scheduled_discount_v16(&spec, &a.curves, 1, Date::from_days(500)).is_err());
    let mut rescaled = spec.clone();
    rescaled.calibration.quote_units = vec![1e4; 4];
    let c =
        try_bootstrap_xcy_scheduled_curve_v16(&rescaled, quotes.map(|x| x * 1e4), &config).unwrap();
    assert!((a.scaled_condition - c.scaled_condition).abs() < 1e-10);
}
fn scheduled_mixed_oracle(i: usize, j: usize) {
    use ql_portfolio::*;
    let quotes = [0.02, 0.04, 0.01, 0.015];
    let spec = scheduled_spec(0.4);
    let config = scheduled_config();
    let base = try_bootstrap_xcy_scheduled_curve_v16(&spec, quotes, &config).unwrap();
    let h = 1e-5;
    let mut fd = 0.0;
    for si in [-1.0, 1.0] {
        for sj in [-1.0, 1.0] {
            let mut q = quotes;
            q[i] += si * h;
            q[j] += sj * h;
            fd += si
                * sj
                * try_bootstrap_xcy_scheduled_curve_v16(&spec, q, &config)
                    .unwrap()
                    .pillar_jets[3]
                    .val;
        }
    }
    assert!((fd / (4.0 * h * h) - base.pillar_jets[3].d2[i][j]).abs() < 2e-6);
}
#[test]
fn scheduled_ois_cds_mixed_rebootstrap_oracle_one() {
    scheduled_mixed_oracle(0, 3);
}
#[test]
fn scheduled_ois_cds_mixed_rebootstrap_oracle_two() {
    scheduled_mixed_oracle(1, 2);
}
#[test]
fn explicit_parity_distinguishes_standalone_and_missing_discount_legs() {
    use ql_portfolio::*;
    assert_eq!(
        check_xcy_parity_v16(7.0, None, None, None, 0.0, 1.0, 1e-12).unwrap(),
        XcyParityCheckV16::NotApplicable
    );
    assert!(check_xcy_parity_v16(7.0, Some(7.0), None, Some(0.98), 0.0, 1.0, 1e-12).is_err());
    let forward = cross_currency_forward_v15(7.0, 0.97, 0.98, 1e-15, 1.0).unwrap();
    assert!(matches!(
        check_xcy_parity_v16(
            forward,
            Some(7.0),
            Some(0.97),
            Some(0.98),
            1e-15,
            1.0,
            1e-12
        )
        .unwrap(),
        XcyParityCheckV16::Checked { .. }
    ));
    assert!(check_xcy_parity_v16(6.0, Some(7.0), Some(0.97), Some(0.98), 0.0, 1.0, 1e-12).is_err());
}

#[test]
fn short_and_small_par_quotes_preserve_rates_and_jets() {
    let mut spec = ois_spec();
    for (days, q) in [(1, 0.03), (365, 1e-18), (365, -1e-18)] {
        let t = f64::from(days) / 365.;
        for (i, s) in spec.slots.iter_mut().enumerate() {
            let date = Date::from_days((i as i32 + 1) * days);
            s.pillar_date = date;
            s.terminal_date = date;
            s.cash_settlement = date;
        }
        let r = try_bootstrap_xcy_curve_quotes_v15(&spec, [q, q]).unwrap();
        // Equal par rates with equal spacing imply a flat continuously
        // compounded zero curve, including its parallel quote derivatives.
        let rate = (q * t).ln_1p() / t;
        for jet in &r.pillar_jets {
            assert!((jet.val / rate - 1.).abs() < 1e-13, "{jet:?} vs {rate}");
            let first = jet.d1.iter().sum::<f64>();
            let second = jet.d2.iter().flatten().sum::<f64>();
            assert!((first - 1. / (1. + q * t)).abs() < 1e-13);
            assert!((second + t / (1. + q * t).powi(2)).abs() < 1e-13);
        }
    }
}

#[test]
fn par_pillars_require_ordered_dates_and_nonincreasing_survival() {
    let mut spec = ois_spec();
    spec.slots[1].pillar_date = Date::from_days(300);
    assert!(matches!(
        try_bootstrap_xcy_curve_quotes_v15(&spec, [0.03, 0.035]),
        Err(ql_portfolio::XcyCurveQuoteErrorV15::InvalidTriangularOrder)
    ));
    let mut cds = ois_spec();
    for s in &mut cds.slots {
        s.kind = XcyQuoteKindV15::ParCds;
    }
    for quotes in [[-0.01, 0.02], [0.05, 0.01]] {
        assert!(try_bootstrap_xcy_curve_quotes_v15(&cds, quotes).is_err());
    }
    for q in [0., 1e-18, 0.05] {
        let r = try_bootstrap_xcy_curve_quotes_v15(&cds, [q, q * 0.5]).unwrap();
        let [first, second] = [r.pillar_jets[0].val, r.pillar_jets[1].val];
        assert!((first - 2. * second).abs() <= 1e-14 * q, "{r:?}");
    }
}

#[test]
fn cross_currency_forwards_keep_positive_representable_levels_and_risk() {
    use ql_ad::Dual2;
    use ql_portfolio::{cross_currency_forward_dual2_v15, cross_currency_forward_from_rates_v15};
    type D = Dual2<2>;
    for (s, dom, for_df, basis) in [
        (1e200, 1e200, 1e200, 0.),
        (1e-200, 1e-200, 1e-200, 0.),
        (1e200, 1., 1e200, -700.),
        (1e-200, 1., 1e-200, 700.),
    ] {
        let exp_half = (0.5_f64 * basis).exp();
        let expected = (s * exp_half) * (for_df / dom * exp_half);
        let got = cross_currency_forward_v15(s, dom, for_df, basis, 1.).unwrap();
        assert!((got / expected - 1.).abs() < 1e-13, "{got} vs {expected}");
        let ad = cross_currency_forward_dual2_v15(
            D::variable(s, 0),
            D::from_value(dom),
            D::from_value(for_df),
            D::variable(basis, 1),
            1.,
        )
        .unwrap();
        for value in [ad.val, ad.d1[0] * s, ad.d1[1], ad.d2[0][1] * s, ad.d2[1][1]] {
            assert!(
                (value / expected - 1.).abs() < 1e-13,
                "{ad:?} vs {expected}"
            );
        }
    }
    assert!(cross_currency_forward_v15(0.25, 1., 1., -745., 1.).is_err());
    assert!(cross_currency_forward_from_rates_v15(0.25, 0., 0., -745., 1.).is_err());
    let tail = cross_currency_forward_from_rates_v15(1e300, 0., 0., -745., 1.).unwrap();
    let expected = (1e300 * (-372.5_f64).exp()) * (-372.5_f64).exp();
    assert!((tail / expected - 1.).abs() < 1e-13);
}

#[test]
fn scheduled_discount_rejects_misaligned_or_missing_data() {
    use ql_portfolio::{try_bootstrap_xcy_scheduled_curve_v16, xcy_scheduled_discount_v16};
    let spec = scheduled_spec(0.4);
    let market = try_bootstrap_xcy_scheduled_curve_v16(
        &spec,
        [0.02, 0.04, 0.01, 0.015],
        &scheduled_config(),
    )
    .unwrap();
    let date = Date::from_days(365);
    let mut stale = market.curves.clone();
    stale.discount_and_projection[0].reference_date = Date::from_days(1000);
    assert!(xcy_scheduled_discount_v16(&spec, &stale, 0, date).is_err());
    let mut missing = market.curves.clone();
    missing.discount_and_projection[0].discounts.clear();
    assert!(xcy_scheduled_discount_v16(&spec, &missing, 0, date).is_err());
    let mut foreign = spec.clone();
    foreign.currency = XcyCurrencyV15::Usd;
    assert!(xcy_scheduled_discount_v16(&foreign, &market.curves, 0, date).is_err());
}

#[test]
fn scheduled_cds_excludes_default_mass_before_step_in() {
    use ql_portfolio::{
        ConvertibleCurveHelperV14, ConvertibleCurveQuoteSlotV14,
        try_bootstrap_xcy_scheduled_curve_v16,
    };
    let h = 0.02_f64;
    let q = |x: f64| (-h * x).exp();
    let mut spec = scheduled_spec(0.4);
    let days = 183;
    for slot in &mut spec.calibration.slots {
        if let ConvertibleCurveQuoteSlotV14::Pillar {
            helper:
                ConvertibleCurveHelperV14::ParCds {
                    step_in,
                    cash_settlement,
                    ..
                },
            ..
        } = slot
        {
            *step_in = Date::from_days(days);
            *cash_settlement = Date::from_days(days + 3);
        }
    }
    // With no rebate, the first coupon accrues from zero. Integrating
    // continuous accrual on default over [t,T] gives the annuity below.
    let t = f64::from(days) / 365.;
    let spread = |end: f64| {
        let mass = q(t) - q(end);
        0.6 * mass / (t * q(t) + mass / h)
    };
    let market = try_bootstrap_xcy_scheduled_curve_v16(
        &spec,
        [0., 0., spread(1.), spread(2.)],
        &scheduled_config(),
    )
    .unwrap();
    for jet in &market.pillar_jets[2..] {
        assert!((jet.val - h).abs() < 2e-14, "{jet:?} vs {h}");
    }
}

#[test]
fn upfront_cds_uses_step_in_and_settled_cash_rebate_on_both_sides() {
    use ql_portfolio::*;
    let r = 0.03_f64;
    let spec = scheduled_spec(0.4);
    let market = try_bootstrap_xcy_scheduled_curve_v16(
        &spec,
        [r.exp_m1(), (2.0 * r).exp_m1() / 2.0, 0.012, 0.012],
        &scheduled_config(),
    )
    .unwrap();
    let coupon = ConvertibleCurveCouponV14 {
        accrual_start: Date::EPOCH,
        accrual_end: Date::from_days(365),
        payment_date: Date::from_days(456),
        accrual_fraction: 1.0,
    };
    let hedge = |buyer| ConvertibleUpfrontHedgeAxisV14 {
        id: format!("CDS-{buyer}"),
        node: 0,
        netting_set_id: "desk".into(),
        currency: spec.calibration.currency.clone(),
        instrument: ConvertibleUpfrontHedgeKindV14::StandardCouponCds {
            credit_curve: 0,
            running_coupon: 0.01,
            step_in: Date::from_days(183),
            coupons: vec![coupon.clone()],
            buyer,
            accrued_rebate: 0.003,
        },
        settlement_date: Date::from_days(186),
        premium_cash_per_long_unit: 0.0,
        quantity_choices: vec![0, 1],
        execution: ConvertibleHedgeExecutionCost::default(),
    };
    let tape = price_upfront_hedge_unit_tapes_v14(&market, &[hedge(true), hedge(false)]).unwrap();
    let mark = tape[0].nodes[0].mark;
    assert_eq!(mark.into_parts(), (-tape[1].nodes[0].mark).into_parts());
    let h = market.pillar_jets[2].val;
    let g = r + h;
    let t = 183.0 / 365.0;
    let protection = 0.6 * h * ((-g * t).exp() - (-g).exp()) / g;
    let premium = (-r * 456.0 / 365.0 - h).exp()
        + h * ((t + 1.0 / g) * (-g * t).exp() - (1.0 + 1.0 / g) * (-g).exp()) / g;
    let rebate = 0.003 * (-r * 186.0 / 365.0).exp();
    assert!((mark.val - (protection - 0.01 * premium + rebate)).abs() < 2e-14);
    // The second discount node affects only the delayed premium.
    let expected = 0.01 * (-r * 456.0 / 365.0 - h).exp() * (91.0 / 365.0) * 2.0 * (-2.0 * r).exp();
    assert!((mark.d1[1] - expected).abs() < 2e-14);
    let mut foreign = hedge(true);
    foreign.currency = ccb::Currency::Usd;
    assert!(price_upfront_hedge_unit_tapes_v14(&market, &[foreign]).is_err());
    let mut invalid = hedge(true);
    invalid.settlement_date = Date::EPOCH;
    assert!(price_upfront_hedge_unit_tapes_v14(&market, &[invalid]).is_err());
}
