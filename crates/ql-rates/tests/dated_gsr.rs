use ql_ad::{Dual, Dual2, Real};
use ql_curves::{FlatForwardCurve, RateIndex, YieldTermStructure};
use ql_instruments::{DatedIborSwap, DatedIborSwapTerms, SwapPayment, SwapType};
use ql_models::{HullWhite1F, HwBondCashflow};
use ql_rates::{
    DatedGsrError, DatedGsrModel, GsrSwaptionHelper, HwCalibrationHelper, HwFitObjective,
    HwHelperConvention, HwHelperQuote, OptionletModel, calibrate_dated_gsr_volatilities,
    calibrate_dated_gsr_volatilities_ad,
};
use ql_time::{
    BusinessDayConvention, Date, DateGenerationRule, DayCounter, Period, ScheduleBuilder,
    Thirty360Convention,
};
use std::sync::Arc;

fn ymd(y: i32, m: u8, d: u8) -> Date {
    Date::from_ymd(y, m, d).unwrap()
}

fn near(actual: f64, expected: f64, tol: f64) {
    assert!(
        (actual - expected).abs() <= tol,
        "actual {actual} != expected {expected} (diff {}, tol {tol})",
        (actual - expected).abs()
    );
}

struct SlopedCurve<T> {
    origin: Date,
    r0: T,
    slope: f64,
}

impl<T: Real> YieldTermStructure<T> for SlopedCurve<T> {
    fn reference_date(&self) -> Date {
        self.origin
    }
    fn discount_factor(&self, t: f64) -> T {
        (-(self.r0 + 0.5 * self.slope * t) * t).exp()
    }
    fn zero_rate(&self, t: f64) -> T {
        self.r0 + 0.5 * self.slope * t
    }
    fn instantaneous_forward(&self, t: f64) -> T {
        self.r0 + self.slope * t
    }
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

        let curve = SlopedCurve {
            origin: ref_date,
            r0: 0.028,
            slope: 0.0012,
        };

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
                let c = SlopedCurve {
                    origin: ref_date,
                    r0: Dual2::from_value(0.028),
                    slope: 0.0012,
                };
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
                let c = SlopedCurve {
                    origin: ref_date,
                    r0: Dual2::from_value(0.028),
                    slope: 0.0012,
                };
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
        dc,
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
}
