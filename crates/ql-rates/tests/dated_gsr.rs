mod common;

use common::{Curve, near, ymd};
use ql_ad::{Dual, Dual2};
use ql_curves::{FlatForwardCurve, RateIndex, YieldTermStructure};
use ql_instruments::{DatedIborSwap, DatedIborSwapTerms, SwapPayment, SwapType};
use ql_models::{HullWhite1F, HwBondCashflow};
use ql_rates::{
    DatedGsrError, DatedGsrModel, GsrSwaptionHelper, HwCalibrationHelper, HwFitObjective,
    HwHelperConvention, HwHelperQuote, OptionletModel, calibrate_dated_gsr_volatilities,
    calibrate_dated_gsr_volatilities_ad,
};
use ql_time::{
    BusinessDayConvention, DateGenerationRule, DayCounter, Period, ScheduleBuilder,
    Thirty360Convention,
};
use std::sync::Arc;

#[test]
fn gsr_rejects_nonfinite_conditional_values_and_preserves_tape() {
    use ql_ad::{Real, TapeScope, TapeVar};
    use ql_curves::IndexFixings;
    use ql_instruments::IndexMarket;
    use ql_rates::{Gaussian1dCapFloorError, Gaussian1dRateModel};
    let _guard = TapeScope::guard();
    let c = TapeVar::from_f64;
    let today = ymd(2025, 1, 15);
    let dc = DayCounter::Act365Fixed;
    let rate = TapeScope::with_active(|t| t.input(0.03));
    let curve = FlatForwardCurve::new(today, rate);
    let index = RateIndex::euribor(Period::Months(6)).unwrap();
    let history = IndexFixings::empty(&index);
    let market = IndexMarket {
        as_of: today,
        history: &history,
        policy: Default::default(),
        forward: &curve,
        curve_clock: &dc,
    };
    let model = DatedGsrModel::constant(today, dc.clone(), c(0.03), c(0.01), 10.).unwrap();
    let expiry = ymd(2026, 1, 15);
    let maturity = ymd(2027, 1, 15);
    let len = TapeScope::with_active(|t| t.len());
    assert!(matches!(
        model.zerobond_at_dates(&curve, &dc, expiry, maturity, c(-1e8)),
        Err(DatedGsrError::Numerical)
    ));
    assert_eq!(TapeScope::with_active(|t| t.len()), len);
    assert!(matches!(
        model.ibor_forward_rate(&index, &market, expiry, expiry, c(1e8)),
        Err(DatedGsrError::Numerical)
    ));
    assert_eq!(TapeScope::with_active(|t| t.len()), len);
    for result in [
        model.zerobond_model(expiry, maturity, c(-1e8)),
        model.numeraire_on_curve(&curve, &dc, expiry, c(1e8)),
    ] {
        assert!(matches!(
            result,
            Err(Gaussian1dCapFloorError::Gsr(DatedGsrError::Numerical))
        ));
    }
    assert_eq!(TapeScope::with_active(|t| t.len()), len);
}

#[test]
fn gsr_single_and_multi_piece_constant_match_hull_white_and_ad_hessians() {
    let ref_date = ymd(2024, 6, 14);
    let clock = DayCounter::Act365Fixed;
    let step_dates = vec![
        ymd(2025, 6, 14),
        ymd(2026, 12, 14),
        ymd(2028, 6, 14),
        ymd(2031, 6, 14),
    ];

    for (a_val, sig_val) in [(0.035, 0.0095), (0.0, 0.011)] {
        let hw = HullWhite1F {
            a: a_val,
            sigma: sig_val,
        };
        let gsr_single =
            DatedGsrModel::from_hull_white(ref_date, clock.clone(), &hw, 30.0).unwrap();
        let gsr_multi = DatedGsrModel::new(
            ref_date,
            clock.clone(),
            step_dates.clone(),
            vec![sig_val; step_dates.len() + 1],
            vec![a_val; step_dates.len() + 1],
            30.0,
        )
        .unwrap();

        let curve = Curve::new(ref_date, 0.028, 0.0012);

        for &(t, big_t) in &[(0.0, 5.0), (0.4, 2.3), (1.7, 6.8), (3.5, 12.0)] {
            let b_hw = hw.b_factor(t, big_t);
            near(gsr_single.g_factor(t, big_t), b_hw, 1e-15);
            near(gsr_multi.g_factor(t, big_t), b_hw, 1e-14);

            for x_t in [-0.04, 0.0, 0.035] {
                let r_t = curve.instantaneous_forward(t) + x_t;
                let p_hw = hw.zcb_price(&curve, t, big_t, r_t);
                let p_s = gsr_single.zcb_price(&curve, t, big_t, x_t);
                let p_m = gsr_multi.zcb_price(&curve, t, big_t, x_t);
                near(p_s, p_hw, 1e-15);
                near(p_m, p_hw, 1e-14);
            }
        }

        // Verify forward_coupon_bond_option primal + Dual2 Hessian identity with HullWhite1F.
        let base_flows = [(2.0, 0.035), (3.0, 0.035), (4.0, 0.035), (5.0, 1.035)];
        for payer in [false, true] {
            let eval_hw = |[a, s]: [Dual2<2>; 2]| {
                let m = HullWhite1F { a, sigma: s };
                let c = Curve::new(ref_date, Dual2::from_value(0.028), 0.0012);
                let flows: Vec<_> = base_flows
                    .iter()
                    .map(|&(pt, amt)| HwBondCashflow {
                        payment_time: pt,
                        discount: c.discount_factor(pt),
                        amount: Dual2::from_value(amt),
                    })
                    .collect();
                m.forward_coupon_bond_option(
                    1.0,
                    1.02,
                    c.discount_factor(1.02),
                    &flows,
                    Dual2::from_value(1.0),
                    !payer,
                )
                .unwrap()
            };
            let eval_gsr = |[a, s]: [Dual2<2>; 2]| {
                let m = DatedGsrModel::new(
                    ref_date,
                    clock.clone(),
                    step_dates.clone(),
                    vec![s; step_dates.len() + 1],
                    vec![a; step_dates.len() + 1],
                    30.0,
                )
                .unwrap();
                let c = Curve::new(ref_date, Dual2::from_value(0.028), 0.0012);
                let flows: Vec<_> = base_flows
                    .iter()
                    .map(|&(pt, amt)| HwBondCashflow {
                        payment_time: pt,
                        discount: c.discount_factor(pt),
                        amount: Dual2::from_value(amt),
                    })
                    .collect();
                m.forward_coupon_bond_option(
                    1.0,
                    1.02,
                    c.discount_factor(1.02),
                    &flows,
                    Dual2::from_value(1.0),
                    !payer,
                )
                .unwrap()
            };

            let inputs = [
                Dual2::<2>::variable(a_val, 0),
                Dual2::<2>::variable(sig_val, 1),
            ];
            let out_hw = eval_hw(inputs);
            let out_gsr = eval_gsr(inputs);
            near(out_gsr.val, out_hw.val, 1e-14);
            for i in 0..2 {
                near(out_gsr.d1[i], out_hw.d1[i], 1e-12);
                for j in 0..2 {
                    near(out_gsr.d2[i][j], out_hw.d2[i][j], 1e-10);
                }
            }
        }
    }
}

#[test]
fn gsr_piecewise_integrals_and_zerobonds_match_cpp_quantlib_2bcbddf_oracle() {
    // Reference values produced directly from compiled C++ QuantLib 2bcbddf Gsr / GsrProcess.
    let ref_date = ymd(2014, 4, 30);
    let dc = DayCounter::Act365Fixed;
    let curve = FlatForwardCurve::new(ref_date, 0.03_f64);
    let step_dates = vec![ymd(2015, 4, 30), ymd(2017, 4, 30)];
    let vols = vec![0.008, 0.012, 0.015];
    let revs = vec![0.02, 0.05, 0.08];
    let gsr = DatedGsrModel::new(ref_date, dc, step_dates, vols, revs, 20.0).unwrap();

    near(gsr.g_factor(0.5, 4.5), 3.648182920814934, 1e-14);
    near(gsr.y(4.5), 0.0005456569096742368, 1e-16);
    near(
        gsr.conditional_variance(0.5, 4.5),
        0.0005256532157447811,
        1e-16,
    );
    near(
        gsr.expectation_forward(0.5, 0.01, 4.5),
        0.003368612179037458,
        1e-15,
    );
    near(
        gsr.zerobond_standardized(
            curve.discount_factor(2.5),
            curve.discount_factor(8.5),
            2.5,
            8.5,
            0.7,
        ),
        0.7983548008519764,
        1e-14,
    );
    near(
        gsr.zerobond_standardized(
            curve.discount_factor(2.5),
            curve.discount_factor(8.5),
            2.5,
            8.5,
            -1.2,
        ),
        0.9243524575042913,
        1e-14,
    );

    // Tower property of expectation_forward & expectation_rn across piecewise step boundaries.
    let m1 = gsr.expectation_forward(0.3, 0.015, 1.8);
    let m2 = gsr.expectation_forward(1.8, m1, 5.2);
    near(m2, gsr.expectation_forward(0.3, 0.015, 5.2), 1e-15);

    let rn1 = gsr.expectation_rn(0.3, 0.015, 1.8);
    let rn2 = gsr.expectation_rn(1.8, rn1, 5.2);
    near(rn2, gsr.expectation_rn(0.3, 0.015, 5.2), 1e-15);
}

#[test]
fn gsr_iterative_step_vol_calibration_matches_cpp_quantlib_and_ad_jacobian() {
    // Exact multi-curve co-terminal calibration from QuantLib Gaussian1dModels.cpp:
    // refDate = 2014-04-30, OIS = 2.0%, Euribor6M = 2.5%, flat 20% Black swaption vol.
    let ref_date = ymd(2014, 4, 30);
    let dc = DayCounter::Act365Fixed;
    let yts_6m = FlatForwardCurve::new(ref_date, 0.025_f64);
    let yts_ois = FlatForwardCurve::new(ref_date, 0.02_f64);
    let euribor6m = Arc::new(RateIndex::euribor(Period::Months(6)).unwrap());
    let cal = Arc::new(euribor6m.fixing_calendar().clone());
    let bdc = BusinessDayConvention::ModifiedFollowing;

    let effective = cal
        .try_advance(
            ref_date,
            Period::Days(2),
            BusinessDayConvention::Following,
            false,
        )
        .unwrap();
    let maturity = cal
        .try_advance(effective, Period::Years(10), bdc, false)
        .unwrap();
    let fixed_sched = ScheduleBuilder::new(effective, maturity, Period::Years(1), cal.clone())
        .rule(DateGenerationRule::Forward)
        .convention(bdc)
        .termination_convention(bdc)
        .try_build()
        .unwrap();

    let mut helpers = Vec::new();
    for i in 1..10 {
        let ex = cal
            .try_advance(
                fixed_sched.dates()[i],
                Period::Days(-2),
                BusinessDayConvention::Preceding,
                false,
            )
            .unwrap();
        let start = euribor6m.value_date(ex).unwrap();
        let f_sched = ScheduleBuilder::new(start, maturity, Period::Years(1), cal.clone())
            .rule(DateGenerationRule::Forward)
            .convention(bdc)
            .termination_convention(bdc)
            .try_build()
            .unwrap();
        let fl_sched = ScheduleBuilder::new(start, maturity, Period::Months(6), cal.clone())
            .rule(DateGenerationRule::Forward)
            .convention(bdc)
            .termination_convention(bdc)
            .try_build()
            .unwrap();
        let pay = SwapPayment {
            calendar: &cal,
            convention: bdc,
            lag_business_days: 0,
        };
        let swap = DatedIborSwap::from_schedules(
            &f_sched,
            &fl_sched,
            DatedIborSwapTerms {
                side: SwapType::Payer,
                notional: 1.0,
                index: euribor6m.clone(),
                fixed_tenor: Period::Years(1),
                float_tenor: Period::Months(6),
                fixed_clock: DayCounter::Thirty360(Thirty360Convention::BondBasis),
                float_clock: DayCounter::Act360,
                fixed_payment: pay,
                float_payment: pay,
                coupon_convention: Default::default(),
            },
        )
        .unwrap();
        helpers.push(
            GsrSwaptionHelper::from_swap(
                &swap,
                ex,
                None,
                1.0,
                None,
                OptionletModel::ShiftedLognormal { shift: 0.0 },
                0.20,
                &yts_6m,
                &dc,
                &yts_ois,
                &dc,
                &dc,
                &dc,
            )
            .unwrap(),
        );
    }

    let fit = calibrate_dated_gsr_volatilities(
        ref_date,
        dc.clone(),
        &helpers,
        None,
        &[0.01],
        Some(60.0),
        HwFitObjective::RelativePrice,
    )
    .unwrap();

    assert!(fit.sum_squared_error < 1e-24);
    // Converged C++ QuantLib 2bcbddf `Gaussian1dSwaptionEngine(gsr, 512, 10.0)` step volatilities:
    let cpp_sigmas = [
        0.005175621035257763,
        0.005162371986798936,
        0.005147249136924146,
        0.005132778269951877,
        0.005116280257186395,
        0.005100048682622649,
        0.005079838596792025,
        0.005064274714706811,
        0.005040752005275988,
    ];
    for (i, &expected) in cpp_sigmas.iter().enumerate() {
        near(fit.model.volatilities()[i], expected, 3e-6);
        near(fit.rows[i].model_implied_vol, 0.20, 1e-13);
    }

    // Verify lower-triangular structure and finite-difference accuracy of `quote_risk` AND `calibrate_dated_gsr_volatilities_ad`.
    let sub_helpers = &helpers[..3];
    let sub_fit = calibrate_dated_gsr_volatilities(
        ref_date,
        dc.clone(),
        sub_helpers,
        None,
        &[0.01],
        Some(60.0),
        HwFitObjective::ImpliedVolatility,
    )
    .unwrap();

    let dual_helpers: Vec<GsrSwaptionHelper<Dual<3>>> = sub_helpers
        .iter()
        .enumerate()
        .map(|(j, h)| {
            h.lift_with_vol(Dual::<3>::variable(h.volatility(), j))
                .unwrap()
        })
        .collect();
    let (dual_model, _) = calibrate_dated_gsr_volatilities_ad(
        ref_date,
        dc.clone(),
        &dual_helpers,
        None,
        &[Dual::<3>::from_value(0.01)],
        Some(60.0),
        HwFitObjective::ImpliedVolatility,
    )
    .unwrap();

    let seeds = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
    let seeded_model = sub_fit.with_quote_seeds(&seeds).unwrap();

    let bump = 1e-6;
    for col in 0..3 {
        let mut up = sub_helpers.to_vec();
        let mut dn = sub_helpers.to_vec();
        up[col] = up[col]
            .with_volatility(up[col].volatility() + bump)
            .unwrap();
        dn[col] = dn[col]
            .with_volatility(dn[col].volatility() - bump)
            .unwrap();
        let fit_up = calibrate_dated_gsr_volatilities(
            ref_date,
            dc.clone(),
            &up,
            None,
            &[0.01],
            Some(60.0),
            HwFitObjective::ImpliedVolatility,
        )
        .unwrap();
        let fit_dn = calibrate_dated_gsr_volatilities(
            ref_date,
            dc.clone(),
            &dn,
            None,
            &[0.01],
            Some(60.0),
            HwFitObjective::ImpliedVolatility,
        )
        .unwrap();

        for (row, risk_row) in sub_fit.quote_risk.iter().enumerate().take(3) {
            if col > row {
                assert_eq!(risk_row[col], 0.0);
            }
            let fd = (fit_up.model.volatilities()[row] - fit_dn.model.volatilities()[row])
                / (2.0 * bump);
            near(risk_row[col], fd, 1e-6);
            near(dual_model.volatilities()[row].d[col], fd, 1e-6);
            near(seeded_model.volatilities()[row].d[col], fd, 1e-6);
        }
    }

    // Calendar arbitrage check: if helper[0] has huge vol and helper[1] has tiny vol on same swap end.
    let conv = HwHelperConvention {
        index: euribor6m,
        fixed_tenor: Period::Years(1),
        fixed_clock: DayCounter::Thirty360(Thirty360Convention::BondBasis),
        float_clock: DayCounter::Act360,
        quote_model: OptionletModel::Normal,
    };
    let h0 = HwCalibrationHelper::resolve(
        &conv,
        HwHelperQuote {
            expiry: Period::Years(2),
            tenor: Period::Years(5),
            strike: None,
            volatility: 0.0200,
        },
        &yts_6m,
        &dc,
    )
    .unwrap();
    let h1 = HwCalibrationHelper::resolve(
        &conv,
        HwHelperQuote {
            expiry: Period::Years(3),
            tenor: Period::Years(5),
            strike: None,
            volatility: 0.0010,
        },
        &yts_6m,
        &dc,
    )
    .unwrap();
    let bad = calibrate_dated_gsr_volatilities(
        ref_date,
        dc.clone(),
        &[GsrSwaptionHelper::from(&h0), GsrSwaptionHelper::from(&h1)],
        None,
        &[0.01],
        Some(30.0),
        HwFitObjective::RelativePrice,
    );
    assert!(matches!(
        bad,
        Err(DatedGsrError::CalendarArbitrage { step: 1 })
    ));

    // ArenaTape rollback when step-1 calibration fails after step-0 records nodes.
    let guard = ql_ad::TapeScope::guard();
    let (v0_tv, v1_tv, rev_tv) =
        ql_ad::TapeScope::with_active(|t| (t.input(0.0200), t.input(0.0010), t.input(0.01)));
    let g0_tv = GsrSwaptionHelper::from(&h0).lift_with_vol(v0_tv).unwrap();
    let g1_tv = GsrSwaptionHelper::from(&h1).lift_with_vol(v1_tv).unwrap();
    let before = ql_ad::TapeScope::with_active(|t| t.len());
    let bad_ad = calibrate_dated_gsr_volatilities_ad(
        ref_date,
        dc,
        &[g0_tv, g1_tv],
        None,
        &[rev_tv],
        Some(30.0),
        HwFitObjective::RelativePrice,
    );
    assert!(matches!(
        bad_ad,
        Err(DatedGsrError::CalendarArbitrage { step: 1 })
    ));
    assert_eq!(ql_ad::TapeScope::with_active(|t| t.len()), before);
    let _ = guard.stop();
}

#[test]
fn gsr_cached_helper_times_require_the_resolved_reference_date_and_clock() {
    let today = ymd(2024, 7, 1);
    let dc = DayCounter::Act365Fixed;
    let curve = FlatForwardCurve::new(today, 0.03);
    let convention = HwHelperConvention {
        index: Arc::new(RateIndex::euribor(Period::Months(6)).unwrap()),
        fixed_tenor: Period::Years(1),
        fixed_clock: DayCounter::Thirty360(Thirty360Convention::BondBasis),
        float_clock: DayCounter::Act360,
        quote_model: OptionletModel::Normal,
    };
    let quote = HwHelperQuote {
        expiry: Period::Years(2),
        tenor: Period::Years(5),
        strike: None,
        volatility: 0.01,
    };
    let hw = HwCalibrationHelper::resolve(&convention, quote, &curve, &dc).unwrap();
    let direct =
        GsrSwaptionHelper::resolve(&convention, quote, &curve, &dc, &curve, &dc, &dc).unwrap();
    for helper in [direct, GsrSwaptionHelper::from(&hw)] {
        assert!(helper.with_volatility(0.).is_err());
        assert!(helper.lift_with_vol(0.).is_err());
        for (reference, clock) in [
            (today, DayCounter::Act360),
            (helper.expiry().add_days(1), dc.clone()),
        ] {
            let model = DatedGsrModel::constant(reference, clock.clone(), 0.03, 0.01, 30.).unwrap();
            assert!(matches!(
                helper.model_value(&model),
                Err(DatedGsrError::InvalidClock)
            ));
            let fit = calibrate_dated_gsr_volatilities_ad(
                reference,
                clock,
                std::slice::from_ref(&helper),
                None,
                &[0.03],
                Some(30.),
                HwFitObjective::AbsolutePrice,
            );
            assert!(matches!(fit, Err(DatedGsrError::InvalidClock)));
        }
    }
}

#[test]
fn conditional_overnight_rate_preserves_locked_out_fixings_before_reset() {
    use ql_ad::Real;
    use ql_curves::{DiscountCurve, IndexFixings};
    use ql_instruments::{IndexMarket, OvernightConvention, OvernightCoupon};
    let d = |day| ymd(2024, 7, day);
    let c = Dual::<1>::from_value;
    let clock = DayCounter::Act365Fixed;
    let knot = 9. / 365.;
    let late = Dual::variable(0.11, 0);
    let curve = DiscountCurve::new(
        d(1),
        vec![knot, 1.],
        vec![
            (-c(0.01) * knot).exp(),
            (-c(0.01) * knot - late * (1. - knot)).exp(),
        ],
    );
    let index = Arc::new(RateIndex::sofr());
    let history = IndexFixings::empty(&index);
    let market = IndexMarket {
        as_of: d(1),
        history: &history,
        policy: Default::default(),
        forward: &curve,
        curve_clock: &clock,
    };
    let coupon = OvernightCoupon::resolve(
        index,
        d(8),
        d(12),
        d(15),
        DayCounter::Act360,
        OvernightConvention {
            lockout_days: 2,
            ..Default::default()
        },
    )
    .unwrap();
    let plain = coupon
        .value(&market, 1., c(1.), c(0.))
        .unwrap()
        .effective_index_rate;
    // The final two observations repeat the July 9 fixing. Neither needs the late curve slope.
    for vol in [0., 0.01] {
        let model = DatedGsrModel::constant(d(1), clock.clone(), c(0.02), c(vol), 10.).unwrap();
        let future = model
            .overnight_compounded_rate(&coupon, &market, d(2), c(0.))
            .unwrap();
        assert_eq!(future.d[0], 0.);
        if vol == 0. {
            assert!((future.val - plain.val).abs() < 1e-12);
        }
    }
}

#[test]
fn the_standardized_process_and_bond_option_retain_representable_extreme_widths() {
    type J = Dual<1>;
    let at = ymd(2025, 1, 1);
    let dc = DayCounter::Act365Fixed;
    let c = J::from_value;
    let amount = |end| HwBondCashflow {
        payment_time: end,
        discount: c(1.),
        amount: c(1.),
    };
    for pieces in [false, true] {
        let dates = if pieces {
            vec![at.add_days(180)]
        } else {
            vec![]
        };
        let model = |a, vol| {
            DatedGsrModel::new(
                at,
                dc.clone(),
                dates.clone(),
                vec![vol; dates.len() + 1],
                vec![c(a)],
                500.,
            )
            .unwrap()
        };
        let sigma = J::variable(1e-200, 0);
        let m = model(0., sigma);
        let value = m
            .forward_coupon_bond_option(1., 1., c(1.), &[amount(2.)], c(1.), true)
            .unwrap();
        let unit = 1. / std::f64::consts::TAU.sqrt();
        near(value.val / 1e-200, unit, 2e-14);
        near(value.d[0], unit, 2e-14);
        let x = m.state_from_standardized(1., c(1.));
        near(x.val / 1e-200, 1., 2e-14);
        near(x.d[0], 1., 2e-14);
        let (rho, sd) = m.standardized_transition(0.5, 1.).unwrap();
        near(rho.val, 0.5_f64.sqrt(), 2e-14);
        near(sd.val, 0.5_f64.sqrt(), 2e-14);
        let m = model(1., c(1e200));
        let v = m
            .forward_coupon_bond_option(1., 461., c(1.), &[amount(462.)], c(1.), true)
            .unwrap();
        let vol =
            1e200 * ((1. - (-2_f64).exp()) * 0.5).sqrt() * (-460_f64).exp() * (1. - (-1_f64).exp());
        near(
            v.val,
            ql_vol::black76_undiscounted(1., 1., vol, 1., true),
            2e-14,
        );
    }
}

fn annual_deposit(lag: u32) -> DatedIborSwap {
    let at = ymd(2025, 1, 1);
    let s = at.add_days(730);
    let end = s.add_days(365);
    let cal = Arc::new(ql_time::BitsetCalendar::null_calendar());
    let tenor = Period::Years(1);
    let clock = DayCounter::Act365Fixed;
    let roll = BusinessDayConvention::Unadjusted;
    let index = Arc::new(
        RateIndex::ibor("annual", tenor, cal.clone(), 0, roll, false, clock.clone()).unwrap(),
    );
    let leg = ScheduleBuilder::new(s, end, tenor, cal.clone())
        .convention(roll)
        .try_build()
        .unwrap();
    let pay = SwapPayment {
        calendar: &cal,
        convention: roll,
        lag_business_days: lag,
    };
    DatedIborSwap::from_schedules(
        &leg,
        &leg,
        DatedIborSwapTerms {
            side: SwapType::Payer,
            notional: 1.,
            index,
            fixed_tenor: tenor,
            float_tenor: tenor,
            fixed_clock: clock.clone(),
            float_clock: clock,
            fixed_payment: pay,
            float_payment: pay,
            coupon_convention: Default::default(),
        },
    )
    .unwrap()
}

fn deposit_helper<T: ql_ad::Real>(lag: u32, f: T, d: T, k: T) -> GsrSwaptionHelper<T> {
    let at = ymd(2025, 1, 1);
    let dc = DayCounter::Act365Fixed;
    let forward = FlatForwardCurve::new(at, f);
    let disc = FlatForwardCurve::new(at, d);
    GsrSwaptionHelper::from_swap(
        &annual_deposit(lag),
        at.add_days(365),
        Some(k),
        T::one(),
        Some(SwapType::Payer),
        OptionletModel::Normal,
        T::from_f64(0.1),
        &forward,
        &dc,
        &disc,
        &dc,
        &dc,
        &dc,
    )
    .unwrap()
}

#[test]
fn small_absolute_discounts_do_not_imply_equal_projection_and_discount_rates() {
    let m = DatedGsrModel::constant(ymd(2025, 1, 1), DayCounter::Act365Fixed, 0., 0., 4.).unwrap();
    let h = deposit_helper(0, 0.03, 20., 0.01);
    let actual = h.model_value(&m).unwrap();
    let expected = (0.03_f64.exp_m1() - 0.01) * (-60_f64).exp();
    near(actual / expected, 1., 2e-14);
}

#[test]
fn a_tiny_forward_growth_survives_the_signed_exercise_portfolio() {
    type J = Dual<1>;
    let c = J::from_value;
    let m = DatedGsrModel::constant(ymd(2025, 1, 1), DayCounter::Act365Fixed, c(0.), c(0.), 4.)
        .unwrap();
    let f = J::variable(1e-18, 0);
    for d in [c(0.), f] {
        let h = deposit_helper(0, f, d, c(0.));
        let pv = h.model_value(&m).unwrap();
        near(pv.val / 1e-18, 1., 2e-14);
        near(pv.d[0], 1., 2e-14);
    }
}

#[test]
fn payment_lag_covariance_runs_through_fixing_even_when_exercise_is_earlier() {
    use ql_ad::Real;
    type J = Dual2<1>;
    let c = J::from_value;
    let sigma = J::variable(0.25, 0);
    let m = DatedGsrModel::constant(ymd(2025, 1, 1), DayCounter::Act365Fixed, c(0.), sigma, 4.)
        .unwrap();
    let h = deposit_helper(30, c(0.03), c(0.02), c(0.02));
    let pv = h.model_value(&m).unwrap();
    // In the payment measure the mean ratio uses the two years to reset.
    // The option volatility only uses the first year to exercise.
    let lag = 30. / 365.;
    let f = (c(0.03) - sigma * sigma * (2. * lag)).exp();
    let expected = ql_vol::black76_price(
        f,
        c(1.02),
        sigma,
        c(1.),
        c((-0.02_f64 * (3. + lag)).exp()),
        true,
    );
    near(pv.val, expected.val, 2e-13);
    near(pv.d1[0], expected.d1[0], 2e-12);
    near(pv.d2[0][0], expected.d2[0][0], 2e-11);
}

#[test]
fn shifted_and_tail_market_quotes_use_the_unshifted_gap_and_paid_annuity() {
    let at = ymd(2025, 1, 1);
    let dc = DayCounter::Act365Fixed;
    let f = FlatForwardCurve::new(at, 0.);
    let q = |k, n, model, v| {
        GsrSwaptionHelper::from_swap(
            &annual_deposit(0),
            at.add_days(365),
            Some(k),
            n,
            Some(SwapType::Payer),
            model,
            v,
            &f,
            &dc,
            &f,
            &dc,
            &dc,
            &dc,
        )
    };
    let h = q(
        0.01,
        1.,
        OptionletModel::ShiftedLognormal { shift: 1e15 },
        1e-17,
    )
    .unwrap();
    near(
        h.implied_volatility(h.market_value()).unwrap() / 1e-17,
        1.,
        1e-11,
    );
    let tail = q(40., 1e200, OptionletModel::Normal, 1.).unwrap();
    let expected = ql_vol::bachelier_price(0., 40., 1., 1., 1e200, true);
    near(tail.market_value() / expected, 1., 2e-13);
}

#[test]
fn swap_rate_at_origin_uses_the_same_deposit_growth_as_the_market_index() {
    use ql_curves::{IndexFixings, TodayFixing};
    use ql_instruments::{IborCouponForecast, IndexMarket};
    use ql_rates::{DatedSwapIndex, DatedSwapIndexMarket, DatedSwapIndexTerms};
    let now = ymd(2025, 1, 1);
    let date = now.add_days(365);
    let dc = DayCounter::Act365Fixed;
    let ibor = annual_deposit(0).floating_leg()[0].index().clone();
    let tenor = Period::Years(1);
    let term = DatedSwapIndexTerms {
        family_name: "annual".into(),
        tenor,
        fixing_days: 0,
        fixing_calendar: Arc::new(ibor.fixing_calendar().clone()),
        fixed_leg_tenor: tenor,
        fixed_leg_convention: BusinessDayConvention::Unadjusted,
        fixed_leg_clock: dc.clone(),
        ibor_index: Arc::new(ibor.clone()),
        forecast: IborCouponForecast::AtPar,
    };
    let index = DatedSwapIndex::new(term, vec![]).unwrap();
    let h = IndexFixings::empty(&ibor);
    let m = DatedGsrModel::constant(now, dc.clone(), 0.05, 0.01, 4.).unwrap();
    for r in [-1e-18, 1e-18] {
        let f = FlatForwardCurve::new(now, r);
        let s = DatedSwapIndexMarket {
            index: &index,
            ibor: IndexMarket {
                as_of: now,
                forward: &f,
                history: &h,
                policy: Default::default(),
                curve_clock: &dc,
            },
            discount: &f,
            discount_clock: &dc,
            today: TodayFixing::Forecast,
        };
        let rate = s.rate(date, tenor).unwrap();
        near(rate / r, 1., 2e-14);
        near(
            m.cms_swap_rate(&s, date, tenor, now, 0.).unwrap() / r,
            1.,
            2e-14,
        );
    }
}

fn lag_quotes(
    lag: u32,
    n: f64,
    days: i32,
    vols: [f64; 2],
    side: SwapType,
    strike: Option<f64>,
) -> [GsrSwaptionHelper; 2] {
    let at = ymd(2025, 1, 1);
    let dc = DayCounter::Act365Fixed;
    let f = FlatForwardCurve::new(at, 0.03);
    let d = FlatForwardCurve::new(at, 0.02);
    let m = DatedGsrModel::new(
        at,
        dc.clone(),
        vec![at.add_days(days)],
        vols.to_vec(),
        vec![0.],
        4.,
    )
    .unwrap();
    [(days, lag), (730, 0)].map(|(days, lag)| {
        let q = GsrSwaptionHelper::from_swap(
            &annual_deposit(lag),
            at.add_days(days),
            strike,
            n,
            Some(side),
            OptionletModel::Normal,
            0.1,
            &f,
            &dc,
            &d,
            &dc,
            &dc,
            &dc,
        )
        .unwrap();
        q.with_volatility(q.implied_volatility(q.model_value(&m).unwrap()).unwrap())
            .unwrap()
    })
}

fn staged_deposit_quotes(lag: u32, n: f64) -> [GsrSwaptionHelper; 2] {
    lag_quotes(lag, n, 365, [0.11, 0.25], SwapType::Payer, Some(0.02))
}

#[test]
fn the_lag_fit_recovers_an_otm_wing_but_rejects_an_unidentified_intrinsic_quote() {
    let fit = |side| {
        calibrate_dated_gsr_volatilities(
            ymd(2025, 1, 1),
            DayCounter::Act365Fixed,
            &lag_quotes(90, 1., 90, [0.005, 0.3], side, None),
            None,
            &[0.],
            Some(4.),
            HwFitObjective::RelativePrice,
        )
    };
    let payer = fit(SwapType::Payer).unwrap();
    near(payer.model.volatilities()[0], 0.005, 1e-12);
    near(payer.model.volatilities()[1], 0.3, 1e-12);
    // The corresponding receiver is intrinsic to floating-point
    // precision. Both premiums then identify the same total variance.
    assert!(matches!(
        fit(SwapType::Receiver),
        Err(DatedGsrError::NoConvergence { .. } | DatedGsrError::Numerical)
    ));
}

#[test]
fn lagged_quotes_reprice_after_all_steps_with_cross_quote_risk() {
    let q = staged_deposit_quotes(30, 1.);
    let at = ymd(2025, 1, 1);
    let dc = DayCounter::Act365Fixed;
    for objective in [
        HwFitObjective::RelativePrice,
        HwFitObjective::AbsolutePrice,
        HwFitObjective::ImpliedVolatility,
    ] {
        let fit = |quotes: &[GsrSwaptionHelper]| {
            calibrate_dated_gsr_volatilities(
                at,
                dc.clone(),
                quotes,
                None,
                &[0.],
                Some(4.),
                objective,
            )
            .unwrap()
        };
        let base = fit(&q);
        for (row, expected) in base.rows.iter().zip([0.11, 0.25]) {
            near(row.model_value, row.market_value, 2e-14);
            near(row.step_volatility, expected, 1e-12);
        }
        let v = q[1].volatility();
        let bumped = |x| {
            fit(&[q[0].clone(), q[1].with_volatility(x).unwrap()])
                .model
                .volatilities()[0]
        };
        let h = 2e-5;
        let delta = (bumped(v + h) - bumped(v - h)) / (2. * h);
        let gamma = (bumped(v + h) + bumped(v - h) - 2. * base.model.volatilities()[0]) / (h * h);
        assert!(delta.abs() > 1e-3);
        near(base.quote_risk[0][1], delta, 1e-9);
        let duals = [
            q[0].lift_with_vol(Dual2::from_value(q[0].volatility()))
                .unwrap(),
            q[1].lift_with_vol(Dual2::<1>::variable(v, 0)).unwrap(),
        ];
        let (m, rows) = calibrate_dated_gsr_volatilities_ad(
            at,
            dc.clone(),
            &duals,
            None,
            &[Dual2::from_value(0.)],
            Some(4.),
            objective,
        )
        .unwrap();
        near(m.volatilities()[0].d1[0], delta, 1e-9);
        near(m.volatilities()[0].d2[0][0], gamma, 1e-5);
        for row in rows {
            near(row.residual.d1[0], 0., 1e-12);
            near(row.residual.d2[0][0], 0., 1e-11);
        }
    }
}

#[test]
fn lagged_and_sequential_gsr_fits_preserve_third_order_quote_risk() {
    use ql_ad::{Jet1, Real};
    type J = Jet1<Dual2<1>>;
    for lag in [0, 30] {
        let q = staged_deposit_quotes(lag, 1.);
        let fit = |v| {
            let quotes = [
                q[0].lift_with_vol(J::from_f64(q[0].volatility())).unwrap(),
                q[1].lift_with_vol(J::variable(Dual2::variable(v, 0)))
                    .unwrap(),
            ];
            calibrate_dated_gsr_volatilities_ad(
                ymd(2025, 1, 1),
                DayCounter::Act365Fixed,
                &quotes,
                None,
                &[J::zero()],
                Some(4.),
                HwFitObjective::AbsolutePrice,
            )
            .unwrap()
            .1
        };
        let v = q[1].volatility();
        let h = 1e-5;
        let (up, down) = (fit(v + h), fit(v - h));
        for (i, row) in fit(v).iter().enumerate() {
            let gamma = |r: &ql_rates::GsrFitRow<J>| r.step_volatility.v.d2[0][0];
            near(row.residual.dv.d2[0][0], 0., 1e-10);
            near(row.model_implied_vol.dv.d2[0][0], 0., 1e-10);
            near(
                row.step_volatility.dv.d2[0][0],
                (gamma(&up[i]) - gamma(&down[i])) / (2. * h),
                1e-6,
            );
        }
    }
}

#[test]
fn step_calibration_and_quote_risk_are_independent_of_cash_units() {
    let fit = |n| {
        calibrate_dated_gsr_volatilities(
            ymd(2025, 1, 1),
            DayCounter::Act365Fixed,
            &staged_deposit_quotes(0, n),
            None,
            &[0.],
            Some(4.),
            HwFitObjective::AbsolutePrice,
        )
        .unwrap()
    };
    let unit = fit(1.);
    let tiny = fit(1e-20);
    for (a, b) in unit
        .quote_risk
        .iter()
        .flatten()
        .zip(tiny.quote_risk.iter().flatten())
    {
        near(*a, *b, 2e-12);
    }
}

#[test]
fn checked_quote_lift_rejects_malformed_risk_dimensions() {
    let mut fit = calibrate_dated_gsr_volatilities(
        ymd(2025, 1, 1),
        DayCounter::Act365Fixed,
        &staged_deposit_quotes(0, 1.),
        None,
        &[0.],
        Some(4.),
        HwFitObjective::AbsolutePrice,
    )
    .unwrap();
    let seeds = [[1.], [0.]];
    fit.quote_risk.pop();
    assert!(matches!(
        fit.with_quote_seeds(&seeds),
        Err(DatedGsrError::InvalidParameters)
    ));
    fit.quote_risk.push(vec![1.]);
    assert!(matches!(
        fit.with_quote_seeds(&seeds),
        Err(DatedGsrError::InvalidParameters)
    ));
}

#[test]
fn coincident_model_times_preserve_the_dated_discount_and_its_risk() {
    let at = ymd(2025, 1, 1);
    let s = ymd(2026, 1, 30);
    let e = s.add_days(1);
    let d = DayCounter::Act365Fixed;
    let c = Dual::<1>::from_value;
    let m = DatedGsrModel::constant(
        at,
        DayCounter::Thirty360(Thirty360Convention::European),
        c(0.02),
        c(0.01),
        4.,
    )
    .unwrap();
    let f = FlatForwardCurve::new(at, Dual::variable(0.03, 0));
    assert_eq!(
        m.time_from_reference(s).unwrap(),
        m.time_from_reference(e).unwrap()
    );
    for z in [-2., 0., 1.] {
        let v = m.zerobond_at_dates(&f, &d, s, e, c(z)).unwrap();
        let pv = (-0.03_f64 / 365.).exp();
        near(v.val, pv, 2e-15);
        near(v.d[0], -pv / 365., 2e-15);
    }
}

#[test]
fn deposit_and_bond_risk_use_the_conditional_width_before_squaring() {
    use ql_curves::IndexFixings;
    use ql_instruments::IndexMarket;
    let at = ymd(2025, 1, 1);
    let ibor = annual_deposit(0).floating_leg()[0].index().clone();
    let d = DayCounter::Act365Fixed;
    let c = Dual::<1>::from_value;
    let m = DatedGsrModel::constant(at, d.clone(), c(0.), Dual::variable(1e-200, 0), 4.).unwrap();
    let f = FlatForwardCurve::new(at, c(0.));
    let history = IndexFixings::empty(&ibor);
    let market = IndexMarket {
        as_of: at,
        history: &history,
        forward: &f,
        policy: Default::default(),
        curve_clock: &d,
    };
    let obs = at.add_days(365);
    let reset = obs.add_days(365);
    let rate = m
        .ibor_forward_rate(&ibor, &market, reset, obs, c(1.5))
        .unwrap();
    near(rate.val / 1e-200, 1.5, 2e-14);
    near(rate.d[0], 1.5, 2e-14);
    let bond = m.zerobond_at_dates(&f, &d, obs, reset, c(1.5)).unwrap();
    near(bond.d[0], -1.5, 2e-14);
}
