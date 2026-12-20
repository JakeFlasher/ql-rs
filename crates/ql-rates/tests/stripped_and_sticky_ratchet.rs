mod common;

use common::{near, ymd};
use ql_ad::{ArenaTape, Dual, TapeScope};
use ql_curves::{
    FixingPolicy, FlatForwardCurve, IndexFixings, RateIndex, SwapValuationDates, TodayFixing,
};
use ql_instruments::{IborCoupon, IborCouponForecast, IndexMarket};
use ql_rates::{
    CmsLinearTsr, CmsPayoff, CmsRateBounds, CmsWingPolicy, DatedCapFloorStrike, DatedCmsCoupon,
    DatedCmsTerms, DatedGsrModel, DatedStickyRatchetLeg, DatedStickyRatchetPeriod, DatedSwapIndex,
    DatedSwapIndexMarket, DatedSwapIndexTerms, DoubleStickyRatchetPayoff, Gaussian1dCapFloorEngine,
    HwSwaptionGrid, OptionletModel, StickyRatchetInitialReset, StickyRatchetSecondState,
    StrippedCappedFlooredCouponLeg, StrippedCappedFlooredIborItem, StrippedOptionSign,
    StrippedStickyError, SwaptionVolQuote,
};
use ql_time::{
    BitsetCalendar, BusinessDayConvention, DateGenerationRule, DayCounter, Period, ScheduleBuilder,
};
use std::sync::Arc;

fn clean_ibor_6m() -> Arc<RateIndex> {
    Arc::new(
        RateIndex::ibor(
            "CleanIbor6M",
            Period::Months(6),
            Arc::new(BitsetCalendar::null_calendar()),
            0,
            BusinessDayConvention::Unadjusted,
            false,
            DayCounter::Act365Fixed,
        )
        .unwrap(),
    )
}

#[test]
fn stripped_ibor_and_cms_legs_and_sticky_ratchet_payoffs_match_cpp_156c70ecb_oracle() {
    let ref_date = ymd(2024, 6, 14);
    let dc = DayCounter::Act365Fixed;
    let flat3 = FlatForwardCurve::new(ref_date, 0.03_f64);
    let ibor = clean_ibor_6m();
    let cal = Arc::new(BitsetCalendar::null_calendar());

    let sched = ScheduleBuilder::new(ymd(2024, 12, 14), ymd(2026, 12, 14), Period::Months(6), cal)
        .convention(BusinessDayConvention::Unadjusted)
        .termination_convention(BusinessDayConvention::Unadjusted)
        .rule(DateGenerationRule::Forward)
        .build();

    let items: Vec<_> = sched
        .dates()
        .windows(2)
        .map(|w| StrippedCappedFlooredIborItem {
            coupon: IborCoupon::resolve(
                ibor.clone(),
                w[0],
                w[1],
                w[1],
                DayCounter::Act365Fixed,
                None,
                Default::default(),
            )
            .unwrap(),
            notional: 1000.0,
            gearing: 1.2,
            spread: 0.003,
            bounds: Some(DatedCapFloorStrike::Collar {
                cap: 0.042,
                floor: 0.032,
            }),
            timing: None,
        })
        .collect();

    let leg_ql =
        StrippedCappedFlooredCouponLeg::from_ibor(items, StrippedOptionSign::QuantLib).unwrap();
    let leg_emb = leg_ql
        .clone()
        .with_sign(StrippedOptionSign::NakedMinusCappedFloored);

    let fix = IndexFixings::empty(&ibor);
    let mkt = IndexMarket {
        as_of: ref_date,
        history: &fix,
        policy: FixingPolicy::default(),
        forward: &flat3,
        curve_clock: &dc,
    };
    let dates = SwapValuationDates::at(ref_date);

    let res_ql = leg_ql
        .price_ibor_optionlet(
            &mkt,
            &flat3,
            &dc,
            dates,
            OptionletModel::ShiftedLognormal { shift: 0.0 },
            ref_date,
            &dc,
            |_fix, _k| Ok(0.22),
        )
        .unwrap();
    let res_emb = leg_emb
        .price_ibor_optionlet(
            &mkt,
            &flat3,
            &dc,
            dates,
            OptionletModel::ShiftedLognormal { shift: 0.0 },
            ref_date,
            &dc,
            |_fix, _k| Ok(0.22),
        )
        .unwrap();

    // Exact C++ QuantLib 156c70ecb StrippedCappedFlooredCouponLeg NPVs
    near(res_ql.naked_leg_npv, 74.53300797821994, 1e-10);
    near(res_ql.capped_floored_leg_npv, 71.4896189320643, 1e-10);
    near(res_ql.stripped_npv, -3.043389046155653, 1e-10);
    near(res_emb.stripped_npv, 3.043389046155653, 1e-10);
    near(
        res_emb.capped_floored_leg_npv + res_emb.stripped_npv,
        res_emb.naked_leg_npv,
        1e-12,
    );

    // Also verify IBOR stripped leg under Gaussian1dCapFloorEngine (`DatedGsrModel`)
    let gsr = DatedGsrModel::new(
        ref_date,
        dc.clone(),
        vec![ymd(2025, 6, 14)],
        vec![0.011, 0.013],
        vec![0.03, 0.03],
        20.0,
    )
    .unwrap();
    let res_g1d = leg_ql
        .price_ibor_gaussian1d(
            &Gaussian1dCapFloorEngine::default(),
            &gsr,
            &mkt,
            &flat3,
            &dc,
            dates,
        )
        .unwrap();
    near(
        res_g1d.capped_floored_leg_npv - res_g1d.naked_leg_npv,
        res_g1d.stripped_npv,
        1e-12,
    );

    // CMS StrippedCappedFlooredCouponLeg under LinearTsrPricer
    let swap_idx = DatedSwapIndex::new(
        DatedSwapIndexTerms {
            family_name: "CleanSwap5Y".into(),
            tenor: Period::Years(5),
            fixing_days: 0,
            fixing_calendar: Arc::new(BitsetCalendar::null_calendar()),
            fixed_leg_tenor: Period::Years(1),
            fixed_leg_convention: BusinessDayConvention::Unadjusted,
            fixed_leg_clock: DayCounter::Act365Fixed,
            ibor_index: ibor,
            forecast: IborCouponForecast::AtPar,
        },
        vec![],
    )
    .unwrap();
    let cms_coupons: Vec<_> = sched
        .dates()
        .windows(2)
        .map(|w| {
            DatedCmsCoupon::new(
                &swap_idx,
                DatedCmsTerms {
                    start: w[0],
                    end: w[1],
                    payment: w[1],
                    reference_period: None,
                    ex_coupon: None,
                    day_counter: DayCounter::Act365Fixed,
                    fixing_days: 0,
                    fixing_convention: BusinessDayConvention::Unadjusted,
                    in_arrears: false,
                    notional: 1000.0,
                    gearing: 1.1,
                    spread: 0.002,
                    payoff: CmsPayoff::Covered(DatedCapFloorStrike::Collar {
                        cap: 0.042,
                        floor: 0.028,
                    }),
                },
            )
            .unwrap()
        })
        .collect();
    let cms_strip =
        StrippedCappedFlooredCouponLeg::from_cms(cms_coupons, StrippedOptionSign::QuantLib)
            .unwrap();
    let cms_mkt = DatedSwapIndexMarket {
        index: &swap_idx,
        ibor: IndexMarket {
            as_of: ref_date,
            history: &fix,
            policy: FixingPolicy::default(),
            forward: &flat3,
            curve_clock: &dc,
        },
        discount: &flat3,
        discount_clock: &dc,
        today: TodayFixing::UseIfKnown,
    };
    let tsr = CmsLinearTsr {
        vol_reference: ref_date,
        vol_clock: &dc,
        mean_reversion: 0.02,
        smile_forward: None,
        bounds: CmsRateBounds {
            lower: 0.0001,
            upper: 0.25,
            outside: CmsWingPolicy::QuantLibRateBound,
        },
        quadrature_order: 32,
    };
    let cms_val = cms_strip
        .price_cms_linear_tsr(&cms_mkt, &flat3, &dc, dates, tsr, |_q| {
            Ok(SwaptionVolQuote {
                model: OptionletModel::ShiftedLognormal { shift: 0.0 },
                volatility: 0.20,
            })
        })
        .unwrap();
    near(
        cms_val.capped_floored_leg_npv - cms_val.naked_leg_npv,
        cms_val.stripped_npv,
        1e-11,
    );
    assert!(cms_val.stripped_npv.abs() > 0.1);

    // Exact C++ QuantLib 156c70ecb DoubleStickyRatchetPayoff family values (accrual = 0.5)
    let ratchet = DoubleStickyRatchetPayoff::ratchet(1.0_f64, 0.8, 0.002, 0.0).unwrap();
    let sticky = DoubleStickyRatchetPayoff::sticky(1.0_f64, 0.8, 0.002, 0.0).unwrap();
    let rmax =
        DoubleStickyRatchetPayoff::ratchet_max(1.0_f64, 0.9, 0.8, 0.002, 0.001, 0.0).unwrap();
    let rmin =
        DoubleStickyRatchetPayoff::ratchet_min(1.0_f64, 0.9, 0.8, 0.002, 0.001, 0.0).unwrap();
    let smax = DoubleStickyRatchetPayoff::sticky_max(1.0_f64, 0.9, 0.8, 0.002, 0.001, 0.0).unwrap();
    let smin = DoubleStickyRatchetPayoff::sticky_min(1.0_f64, 0.9, 0.8, 0.002, 0.001, 0.0).unwrap();

    for (f, exp) in [
        (0.020, [0.016, 0.008, 0.016, 0.016, 0.0131, 0.008]),
        (0.031, [0.016, 0.0124, 0.016, 0.016, 0.0131, 0.0124]),
        (0.045, [0.018, 0.016, 0.018, 0.016, 0.016, 0.0131]),
    ] {
        near(ratchet.evaluate(f, 0.03, 0.0, 0.5), exp[0], 1e-15);
        near(sticky.evaluate(f, 0.03, 0.0, 0.5), exp[1], 1e-15);
        near(rmax.evaluate(f, 0.03, 0.028, 0.5), exp[2], 1e-15);
        near(rmin.evaluate(f, 0.03, 0.028, 0.5), exp[3], 1e-15);
        near(smax.evaluate(f, 0.03, 0.028, 0.5), exp[4], 1e-15);
        near(smin.evaluate(f, 0.03, 0.028, 0.5), exp[5], 1e-15);
    }
}

#[test]
fn ratchet_mc_weights_each_draw_and_estimates_error_from_independent_pairs() {
    let origin = ymd(2024, 6, 14);
    let fix = ymd(2024, 12, 14);
    let pay = ymd(2025, 6, 14);
    let dc = DayCounter::Act365Fixed;
    let ibor = clean_ibor_6m();
    let history = IndexFixings::empty(&ibor);
    let constant = Dual::<1>::from_value;
    let curve = FlatForwardCurve::new(origin, constant(0.03));
    let market = IndexMarket {
        as_of: origin,
        history: &history,
        policy: FixingPolicy::default(),
        forward: &curve,
        curve_clock: &dc,
    };
    let coupon =
        IborCoupon::resolve(ibor, fix, pay, pay, dc.clone(), None, Default::default()).unwrap();
    let tau = coupon.accrual_fraction();
    let payoff =
        DoubleStickyRatchetPayoff::ratchet(constant(1.), constant(1.), constant(0.), constant(0.))
            .unwrap();
    let leg = DatedStickyRatchetLeg::new(
        vec![DatedStickyRatchetPeriod {
            coupon,
            notional: 1000.,
            payoff,
        }],
        StickyRatchetInitialReset::Rate(Dual::variable(0.03, 0)),
        StickyRatchetSecondState::SameAsFirst,
    )
    .unwrap();
    let t = dc.year_fraction(origin, fix, None, None);
    let maturity = dc.year_fraction(origin, pay, None, None);
    let model = DatedGsrModel::new(
        origin,
        dc.clone(),
        vec![],
        vec![constant(0.02)],
        vec![constant(0.)],
        maturity,
    )
    .unwrap();
    let price = |n| {
        leg.price_gsr_mc(
            &model,
            &market,
            &curve,
            &dc,
            SwapValuationDates::at(origin),
            n,
            42,
        )
        .unwrap()
    };

    // At zero reversion under the payment-date measure, 1 + tau * F is lognormal.
    let vol = 0.02 * t.sqrt() * tau;
    let scale = 1000. * tau * (-0.03 * maturity).exp();
    let rng = ql_math::PhiloxRng::new(42);
    let draws: [f64; 5] = std::array::from_fn(|i| {
        let z = rng.normal4((i / 2) as u64, 0)[0] * if i % 2 == 0 { 1. } else { -1. };
        (0.03 * tau - 0.5 * vol * vol + vol * z).exp_m1() / tau
    });
    let pv = draws.map(|f| f.max(0.03) * scale);
    let pair_variance = ((pv[0] + pv[1] - pv[2] - pv[3]) / 2.).powi(2) / 2.;
    let half_diff_sq = ((pv[0] - pv[1]).powi(2) + (pv[2] - pv[3]).powi(2)) / 8.;
    for (n, expected_se) in [
        (5, (9. * pair_variance + half_diff_sq).sqrt() / 5.),
        (4, (pair_variance / 2.).sqrt()),
        (2, 0.),
    ] {
        let (value, se) = price(n);
        let floors = draws[..n].iter().filter(|&&f| f < 0.03).count();
        near(value.val, pv[..n].iter().sum::<f64>() / n as f64, 2e-12);
        near(value.d[0], floors as f64 * scale / n as f64, 2e-12);
        near(se, expected_se, 2e-12);
    }
}

#[test]
fn dated_sticky_ratchet_leg_mc_tree_lsmc_and_ad_sensitivities() {
    let ref_date = ymd(2024, 6, 14);
    let dc = DayCounter::Act365Fixed;
    let ibor = clean_ibor_6m();
    let cal = Arc::new(BitsetCalendar::null_calendar());

    // Include one historical period (2024-06-14 -> 2024-12-14) + 4 live periods -> 2026-12-14
    let sched = ScheduleBuilder::new(ref_date, ymd(2026, 12, 14), Period::Months(6), cal)
        .convention(BusinessDayConvention::Unadjusted)
        .termination_convention(BusinessDayConvention::Unadjusted)
        .rule(DateGenerationRule::Forward)
        .build();

    let build_ratchet = |r0: f64| {
        let payoff = DoubleStickyRatchetPayoff::ratchet(1.0, 1.0, 0.001, 0.0).unwrap();
        let periods: Vec<_> = sched
            .dates()
            .windows(2)
            .map(|w| DatedStickyRatchetPeriod {
                coupon: IborCoupon::resolve(
                    ibor.clone(),
                    w[0],
                    w[1],
                    w[1],
                    DayCounter::Act365Fixed,
                    None,
                    Default::default(),
                )
                .unwrap(),
                notional: 1000.0,
                payoff,
            })
            .collect();
        DatedStickyRatchetLeg::new(
            periods,
            StickyRatchetInitialReset::Rate(r0),
            StickyRatchetSecondState::SameAsFirst,
        )
        .unwrap()
    };

    let leg = build_ratchet(0.029);
    let hist = IndexFixings::try_new(&ibor, vec![(ref_date, 0.031)]).unwrap();
    let curve = FlatForwardCurve::new(ref_date, 0.03_f64);
    let mkt = IndexMarket {
        as_of: ref_date,
        history: &hist,
        policy: FixingPolicy::default(),
        forward: &curve,
        curve_clock: &dc,
    };
    let dates = SwapValuationDates::at(ref_date);

    let det = leg.price_deterministic(&mkt, &curve, &dc, dates).unwrap();
    assert_eq!(det.coupons.len(), 5);
    // First coupon fixed at max(swaplet = 0.031, effStrike1 = 0.029 + 0.001 = 0.030) = 0.031!
    near(det.coupons[0].coupon_rate, 0.031, 1e-15);

    let gsr = DatedGsrModel::new(
        ref_date,
        dc.clone(),
        vec![ymd(2025, 6, 14)],
        vec![0.010, 0.012],
        vec![0.03, 0.03],
        20.0,
    )
    .unwrap();

    // Ratchet is convex in rates -> stochastic GSR value strictly exceeds deterministic intrinsic!
    let (mc_npv, std_err) = leg
        .price_gsr_mc(&gsr, &mkt, &curve, &dc, dates, 16_384, 42)
        .unwrap();
    let tree_npv = leg
        .price_gsr_tree(
            &gsr,
            &mkt,
            &curve,
            &dc,
            dates,
            HwSwaptionGrid {
                points: 81,
                std_devs: 6.0,
            },
            121,
            0.0,
            0.12,
        )
        .unwrap();
    assert!(mc_npv > det.npv + 0.2, "mc={mc_npv} det={}", det.npv);
    assert!(
        (mc_npv - tree_npv).abs() <= 3.5 * std_err.max(0.03),
        "mc={mc_npv} (se={std_err}) vs tree={tree_npv}"
    );

    // LSMC cancellable option bounds
    let lsmc_never = leg
        .price_cancellable_gsr_lsmc(&gsr, &mkt, &curve, &dc, dates, 1e6, 4096, 77)
        .unwrap();
    let lsmc_bonus = leg
        .price_cancellable_gsr_lsmc(&gsr, &mkt, &curve, &dc, dates, -150.0, 4096, 77)
        .unwrap();
    assert!((lsmc_never - tree_npv).abs() < 0.35);
    assert!(lsmc_bonus > lsmc_never + 40.0);

    // Dual sensitivity check on 2D GSR sticky/ratchet lattice
    let eval_tree_ad = |r: Dual<1>| {
        let pay_d = DoubleStickyRatchetPayoff::sticky(
            Dual::from_value(1.0),
            Dual::from_value(1.0),
            Dual::from_value(0.002),
            Dual::from_value(0.0),
        )
        .unwrap();
        let periods_d: Vec<_> = sched
            .dates()
            .windows(2)
            .skip(1)
            .map(|w| DatedStickyRatchetPeriod {
                coupon: IborCoupon::resolve(
                    ibor.clone(),
                    w[0],
                    w[1],
                    w[1],
                    DayCounter::Act365Fixed,
                    None,
                    Default::default(),
                )
                .unwrap(),
                notional: 1000.0,
                payoff: pay_d,
            })
            .collect();
        let leg_d = DatedStickyRatchetLeg::new(
            periods_d,
            StickyRatchetInitialReset::Rate(Dual::from_value(0.03)),
            StickyRatchetSecondState::SameAsFirst,
        )
        .unwrap();
        let c_d = FlatForwardCurve::new(ref_date, r);
        let fix_empty = IndexFixings::empty(&ibor);
        let mkt_d = IndexMarket {
            as_of: ref_date,
            history: &fix_empty,
            policy: FixingPolicy::default(),
            forward: &c_d,
            curve_clock: &dc,
        };
        let gsr_d = DatedGsrModel::new(
            ref_date,
            dc.clone(),
            vec![ymd(2025, 6, 14)],
            vec![Dual::from_value(0.010), Dual::from_value(0.012)],
            vec![Dual::from_value(0.03), Dual::from_value(0.03)],
            20.0,
        )
        .unwrap();
        leg_d
            .price_gsr_tree(
                &gsr_d,
                &mkt_d,
                &c_d,
                &dc,
                dates,
                HwSwaptionGrid {
                    points: 41,
                    std_devs: 5.5,
                },
                81,
                0.0,
                0.10,
            )
            .unwrap()
    };

    let tree_ad = eval_tree_ad(Dual::variable(0.03, 0));
    let eps = 1e-6;
    let tp = eval_tree_ad(Dual::from_value(0.03 + eps)).val;
    let tm = eval_tree_ad(Dual::from_value(0.03 - eps)).val;
    near(tree_ad.d[0], (tp - tm) / (2.0 * eps), 2e-3);

    // ArenaTape rollback_on_err check
    let guard = TapeScope::guard();
    let tv = TapeScope::with_active(|t| t.input(0.03));
    let before = TapeScope::with_active(|t| t.len());
    let err = StrippedCappedFlooredCouponLeg::<ql_ad::TapeVar>::from_ibor(
        vec![],
        StrippedOptionSign::QuantLib,
    );
    assert!(matches!(err, Err(StrippedStickyError::InvalidTerms)));
    let _ = tv;
    assert_eq!(TapeScope::with_active(|t| t.len()), before);
    let mut tape: ArenaTape = guard.stop().unwrap();
    tape.clear();
}

#[test]
fn stripped_gaussian1d_rule_even_tree_and_lsmc_future_basis_regressions() {
    use ql_curves::YieldTermStructure;
    let ref_date = ymd(2024, 6, 14);
    let dc = DayCounter::Act365Fixed;
    let curve = FlatForwardCurve::new(ref_date, 0.03_f64);
    let ibor = clean_ibor_6m();
    let fix = IndexFixings::empty(&ibor);
    let mkt = IndexMarket {
        as_of: ref_date,
        history: &fix,
        policy: FixingPolicy::default(),
        forward: &curve,
        curve_clock: &dc,
    };
    let dates = SwapValuationDates::at(ref_date);
    let gsr = DatedGsrModel::new(
        ref_date,
        dc.clone(),
        vec![ymd(2025, 6, 14)],
        vec![0.011, 0.013],
        vec![0.03, 0.03],
        20.0,
    )
    .unwrap();

    // 1. `price_ibor_gaussian1d` validates `engine.rule` even when `bounds: None`,
    // and integrates `naked_npv` with the exact same quadrature rule as `caplet_npv` / `floorlet_npv`.
    let cpn_lag = IborCoupon::resolve(
        ibor.clone(),
        ymd(2025, 6, 14),
        ymd(2025, 12, 14),
        ymd(2026, 6, 14), // 6M payment lag introduces convexity
        dc.clone(),
        None,
        Default::default(),
    )
    .unwrap();
    let leg_unbound = StrippedCappedFlooredCouponLeg::from_ibor(
        vec![StrippedCappedFlooredIborItem {
            coupon: cpn_lag.clone(),
            notional: 1000.0,
            gearing: 1.0,
            spread: 0.0,
            bounds: None,
            timing: None,
        }],
        StrippedOptionSign::QuantLib,
    )
    .unwrap();
    assert!(
        leg_unbound
            .price_ibor_gaussian1d(
                &Gaussian1dCapFloorEngine::gauss_hermite(1),
                &gsr,
                &mkt,
                &curve,
                &dc,
                dates,
            )
            .is_err()
    );

    let k_lock = 0.032;
    let leg_locked = StrippedCappedFlooredCouponLeg::from_ibor(
        vec![StrippedCappedFlooredIborItem {
            coupon: cpn_lag.clone(),
            notional: 1000.0,
            gearing: 1.0,
            spread: 0.0,
            bounds: Some(DatedCapFloorStrike::Collar {
                cap: k_lock,
                floor: k_lock,
            }),
            timing: None,
        }],
        StrippedOptionSign::NakedMinusCappedFloored,
    )
    .unwrap();
    let res_gh = leg_locked
        .price_ibor_gaussian1d(
            &Gaussian1dCapFloorEngine::gauss_hermite(12),
            &gsr,
            &mkt,
            &curve,
            &dc,
            dates,
        )
        .unwrap();
    let expected_fixed = k_lock
        * 1000.0
        * cpn_lag.accrual_fraction()
        * curve.discount_factor(dc.year_fraction(ref_date, ymd(2026, 6, 14), None, None));
    near(res_gh.capped_floored_leg_npv, expected_fixed, 1e-12);

    // 2. `price_gsr_tree` at `sd0 == 0` with an EVEN `z_grid.points` (`40`) interpolates at `z = 0.0`
    let gsr_zero =
        DatedGsrModel::new(ref_date, dc.clone(), vec![], vec![0.0], vec![0.03], 20.0).unwrap();
    let cal = Arc::new(BitsetCalendar::null_calendar());
    let sched = ScheduleBuilder::new(ymd(2024, 12, 14), ymd(2026, 12, 14), Period::Months(6), cal)
        .convention(BusinessDayConvention::Unadjusted)
        .termination_convention(BusinessDayConvention::Unadjusted)
        .rule(DateGenerationRule::Forward)
        .build();
    let ratchet_payoff = DoubleStickyRatchetPayoff::ratchet(1.0, 1.0, 0.001, 0.0).unwrap();
    let periods: Vec<_> = sched
        .dates()
        .windows(2)
        .map(|w| DatedStickyRatchetPeriod {
            coupon: IborCoupon::resolve(
                ibor.clone(),
                w[0],
                w[1],
                w[1],
                dc.clone(),
                None,
                Default::default(),
            )
            .unwrap(),
            notional: 1000.0,
            payoff: ratchet_payoff,
        })
        .collect();
    let leg_sr = DatedStickyRatchetLeg::new(
        periods.clone(),
        StickyRatchetInitialReset::Rate(0.028),
        StickyRatchetSecondState::SameAsFirst,
    )
    .unwrap();
    let det_val = leg_sr
        .price_deterministic(&mkt, &curve, &dc, dates)
        .unwrap()
        .npv;
    let tree_even_zero = leg_sr
        .price_gsr_tree(
            &gsr_zero,
            &mkt,
            &curve,
            &dc,
            dates,
            HwSwaptionGrid {
                points: 40,
                std_devs: 6.0,
            },
            81,
            0.0,
            0.10,
        )
        .unwrap();
    near(tree_even_zero, det_val, 1e-11);

    // 3. `price_cancellable_gsr_lsmc`: exact zero-bias decision on single-period leg (`rem_after = 0`)
    // and `s2` basis inclusion under `TwoPeriodLag`.
    let leg_1p = DatedStickyRatchetLeg::new(
        vec![periods[0].clone()],
        StickyRatchetInitialReset::Rate(0.025),
        StickyRatchetSecondState::SameAsFirst,
    )
    .unwrap();
    let (mc_1p, _) = leg_1p
        .price_gsr_mc(&gsr, &mkt, &curve, &dc, dates, 4096, 123)
        .unwrap();
    let fee = -15.2;
    let imm_cancel =
        -fee * curve.discount_factor(dc.year_fraction(ref_date, ymd(2024, 12, 14), None, None));
    let lsmc_1p = leg_1p
        .price_cancellable_gsr_lsmc(&gsr, &mkt, &curve, &dc, dates, fee, 4096, 123)
        .unwrap();
    assert!(
        lsmc_1p > mc_1p.max(imm_cancel) + 0.05,
        "lsmc_1p={lsmc_1p} mc_1p={mc_1p} imm_cancel={imm_cancel}"
    );

    // `TwoPeriodLag` double-ratchet whose floor strike `K_2` depends purely on `s2 = R_{k-2}`
    let lag2_payoff =
        DoubleStickyRatchetPayoff::ratchet_max(0.0, 1.0, 1.0, 0.0, 0.002, 0.0).unwrap();
    let lag2_periods: Vec<_> = sched
        .dates()
        .windows(2)
        .map(|w| DatedStickyRatchetPeriod {
            coupon: IborCoupon::resolve(
                ibor.clone(),
                w[0],
                w[1],
                w[1],
                dc.clone(),
                None,
                Default::default(),
            )
            .unwrap(),
            notional: 1000.0,
            payoff: lag2_payoff,
        })
        .collect();
    let leg_lag2 = DatedStickyRatchetLeg::new(
        lag2_periods,
        StickyRatchetInitialReset::Rate(0.028),
        StickyRatchetSecondState::TwoPeriodLag(0.032),
    )
    .unwrap();
    let (mc_lag2, _) = leg_lag2
        .price_gsr_mc(&gsr, &mkt, &curve, &dc, dates, 4096, 99)
        .unwrap();
    let lsmc_lag2_high_fee = leg_lag2
        .price_cancellable_gsr_lsmc(&gsr, &mkt, &curve, &dc, dates, 1e6, 4096, 99)
        .unwrap();
    let lsmc_lag2_atm = leg_lag2
        .price_cancellable_gsr_lsmc(&gsr, &mkt, &curve, &dc, dates, -62.0, 4096, 99)
        .unwrap();
    assert!((lsmc_lag2_high_fee - mc_lag2).abs() < 0.5);
    assert!(lsmc_lag2_atm > lsmc_lag2_high_fee + 0.5);
}
