mod common;

use common::{near, ymd};
use ql_ad::{ArenaTape, Dual, Real, TapeScope};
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

fn stub_market<'a, T: Real>(
    f: &'a FlatForwardCurve<T>,
    history: &'a IndexFixings,
) -> IndexMarket<'a, FlatForwardCurve<T>> {
    IndexMarket {
        as_of: f.reference_date,
        policy: Default::default(),
        history,
        forward: f,
        curve_clock: &f.day_counter,
    }
}

fn stub_coupon() -> IborCoupon {
    let start = ymd(2025, 2, 3);
    let end = start.add_days(30);
    IborCoupon::resolve(
        clean_ibor_6m(),
        start,
        end,
        end,
        DayCounter::Act365Fixed,
        None,
        Default::default(),
    )
    .unwrap()
}

fn stub_leg(gear: f64, spread: f64) -> DatedStickyRatchetLeg {
    let coupon = stub_coupon();
    let payoff = DoubleStickyRatchetPayoff::new(0, 0, 0., 0., gear, 0., 0., spread).unwrap();
    DatedStickyRatchetLeg::new(
        vec![DatedStickyRatchetPeriod {
            coupon,
            notional: 1.,
            payoff,
        }],
        StickyRatchetInitialReset::Rate(0.),
        StickyRatchetSecondState::SameAsFirst,
    )
    .unwrap()
}

fn check_stub_engines(
    leg: &DatedStickyRatchetLeg,
    market: &IndexMarket<'_, FlatForwardCurve>,
    discount: &FlatForwardCurve,
    gsr: &DatedGsrModel,
    expected: f64,
) {
    let dates = SwapValuationDates::at(market.as_of);
    let dc = &discount.day_counter;
    let (price, error) = leg
        .price_gsr_mc(gsr, market, discount, dc, dates, 16, 51)
        .unwrap();
    let tree = leg
        .price_gsr_tree(
            gsr,
            market,
            discount,
            dc,
            dates,
            HwSwaptionGrid::default(),
            3,
            -1.,
            1.,
        )
        .unwrap();
    let cancellable = leg
        .price_cancellable_gsr_lsmc(gsr, market, discount, dc, dates, 1., 16, 51)
        .unwrap();
    let tol = if expected == 0. { 0. } else { 1e-16 };
    for v in [price, tree, cancellable] {
        near(v, expected, tol);
    }
    assert_eq!(error, 0.);
}

#[test]
fn at_par_ratchet_stubs_use_their_own_forecast_end_in_all_engines() {
    let at = ymd(2025, 1, 1);
    let idx = clean_ibor_6m();
    let history = IndexFixings::empty(&idx);
    let f = FlatForwardCurve::new(at, 0.2);
    let disc = FlatForwardCurve::new(at, 0.);
    let dc = DayCounter::Act365Fixed;
    let m = stub_market(&f, &history);
    let dates = SwapValuationDates::at(at);
    let gsr = DatedGsrModel::constant(at, dc.clone(), 0.05, 0., 3.).unwrap();
    let leg = stub_leg(1., 0.);
    let expected = (0.2_f64 * 30. / 365.).exp_m1();
    near(
        leg.price_deterministic(&m, &disc, &dc, dates).unwrap().npv,
        expected,
        1e-16,
    );
    check_stub_engines(&leg, &m, &disc, &gsr, expected);
}

#[test]
fn cancelled_ratchet_replaces_the_obligation_with_the_signed_fee() {
    let at = ymd(2025, 1, 1);
    let h = IndexFixings::empty(&clean_ibor_6m());
    let f = FlatForwardCurve::new(at, 0.);
    let dc = DayCounter::Act365Fixed;
    let m = stub_market(&f, &h);
    let dates = SwapValuationDates::at(at);
    let gsr = DatedGsrModel::constant(at, dc.clone(), 0.05, 0., 3.).unwrap();
    let leg = stub_leg(0., -0.1);
    for fee in [1e-20, -1e-20] {
        near(
            leg.price_cancellable_gsr_lsmc(&gsr, &m, &f, &dc, dates, fee, 16, 51)
                .unwrap(),
            -fee,
            1e-34,
        );
    }
}

#[test]
fn expired_ratchet_pv_needs_no_historical_state_but_live_cash_does() {
    let at = ymd(2025, 4, 1);
    let h = IndexFixings::empty(&clean_ibor_6m());
    let f = FlatForwardCurve::new(at, 0.);
    let dc = DayCounter::Act365Fixed;
    let m = stub_market(&f, &h);
    let dates = SwapValuationDates::at(at);
    let gsr = DatedGsrModel::constant(at, dc.clone(), 0.05, 0.01, 3.).unwrap();
    let leg = stub_leg(1., 0.);
    check_stub_engines(&leg, &m, &f, &gsr, 0.);
    assert!(leg.price_deterministic(&m, &f, &dc, dates).is_err());
}

#[test]
fn tiny_ratchet_strikes_and_ties_keep_their_cash_and_risk() {
    type J = Dual<2>;
    let c = J::from_value;
    for sign in [1, -1] {
        let p = DoubleStickyRatchetPayoff::new(sign, 0, c(1.), c(0.), c(1.), c(0.), c(0.), c(0.))
            .unwrap();
        let k = J::new(f64::from(sign) * 1e-19, 1);
        assert_eq!(
            p.coupon_rate(J::new(f64::from(sign) * 0.1, 0), k, c(0.))
                .into_parts(),
            k.into_parts()
        );
        assert_eq!(
            p.coupon_rate(J::new(k.val, 0), k, c(0.)).into_parts(),
            k.into_parts()
        );
    }
}

#[test]
fn impossible_ratchet_storage_is_a_checked_simulation_error() {
    let at = ymd(2025, 1, 1);
    let h = IndexFixings::empty(&clean_ibor_6m());
    let f = FlatForwardCurve::new(at, 0.);
    let dc = DayCounter::Act365Fixed;
    let m = stub_market(&f, &h);
    let dates = SwapValuationDates::at(at);
    let gsr = DatedGsrModel::constant(at, dc.clone(), 0.05, 0.01, 3.).unwrap();
    let leg = stub_leg(1., 0.);
    assert!(matches!(
        leg.price_gsr_tree(
            &gsr,
            &m,
            &f,
            &dc,
            dates,
            HwSwaptionGrid::default(),
            usize::MAX,
            -1.,
            1.
        ),
        Err(StrippedStickyError::InvalidSimulation)
    ));
    assert!(matches!(
        leg.price_cancellable_gsr_lsmc(&gsr, &m, &f, &dc, dates, 0., usize::MAX, 51),
        Err(StrippedStickyError::InvalidSimulation)
    ));
}

#[test]
fn remote_measure_discount_cancels_before_pricing_ratchet_cash() {
    let at = ymd(2025, 1, 1);
    let h = IndexFixings::empty(&clean_ibor_6m());
    let f = FlatForwardCurve::new(at, 0.03);
    let dc = DayCounter::Act365Fixed;
    let m = stub_market(&f, &h);
    let dates = SwapValuationDates::at(at);
    let gsr = DatedGsrModel::constant(at, dc.clone(), 0.05, 0., 1e5).unwrap();
    let leg = stub_leg(0., 0.03);
    let expected = leg.price_deterministic(&m, &f, &dc, dates).unwrap().npv;
    check_stub_engines(&leg, &m, &f, &gsr, expected);
}

#[test]
fn malformed_ratchet_types_do_not_bypass_the_leg_constructor() {
    let leg = stub_leg(1., 0.);
    let mut periods = leg.periods().to_vec();
    periods[0].payoff.type1 = 2;
    assert!(matches!(
        DatedStickyRatchetLeg::new(
            periods,
            StickyRatchetInitialReset::Rate(0.),
            StickyRatchetSecondState::SameAsFirst
        ),
        Err(StrippedStickyError::InvalidTerms)
    ));
}

#[test]
fn stripped_caps_retain_the_covered_rate_when_the_strike_is_tiny() {
    let at = ymd(2025, 1, 1);
    let dc = DayCounter::Act365Fixed;
    let h = IndexFixings::empty(&clean_ibor_6m());
    let f = FlatForwardCurve::new(at, 0.03);
    let disc = FlatForwardCurve::new(at, 0.);
    let m = stub_market(&f, &h);
    let c = stub_coupon();
    let k = 1e-19;
    let rows = vec![StrippedCappedFlooredIborItem {
        coupon: c.clone(),
        notional: 1e18,
        gearing: 1.,
        spread: 0.,
        bounds: Some(DatedCapFloorStrike::Cap(k)),
        timing: None,
    }];
    let leg =
        StrippedCappedFlooredCouponLeg::from_ibor(rows, StrippedOptionSign::QuantLib).unwrap();
    let mut lookups = 0;
    let v = leg
        .price_ibor_optionlet(
            &m,
            &disc,
            &dc,
            SwapValuationDates::at(at),
            OptionletModel::Normal,
            at,
            &dc,
            |_, strike| {
                assert_eq!(strike, k);
                lookups += 1;
                Ok(1e-6)
            },
        )
        .unwrap();
    assert_eq!(lookups, 1);
    near(v.capped_floored_leg_npv, 0.1 * c.accrual_fraction(), 1e-17);
    for sigma in [0., 1e-6] {
        let model = DatedGsrModel::constant(at, dc.clone(), 0.03, sigma, 3.).unwrap();
        for engine in [
            Gaussian1dCapFloorEngine::gauss_hermite(16),
            Gaussian1dCapFloorEngine::default(),
        ] {
            let v = leg
                .price_ibor_gaussian1d(&engine, &model, &m, &disc, &dc, SwapValuationDates::at(at))
                .unwrap();
            near(v.capped_floored_leg_npv, 0.1 * c.accrual_fraction(), 1e-17);
        }
    }
}

fn price_raw_stripped(
    items: Vec<StrippedCappedFlooredIborItem>,
) -> Result<ql_rates::StrippedCappedFlooredLegValue, StrippedStickyError> {
    let at = ymd(2025, 1, 1);
    let dc = DayCounter::Act365Fixed;
    let h = IndexFixings::empty(&clean_ibor_6m());
    let f = FlatForwardCurve::new(at, 0.);
    let m = stub_market(&f, &h);
    let leg = StrippedCappedFlooredCouponLeg::Ibor {
        items,
        sign: StrippedOptionSign::QuantLib,
    };
    leg.price_ibor_optionlet(
        &m,
        &f,
        &dc,
        SwapValuationDates::at(at),
        OptionletModel::Normal,
        at,
        &dc,
        |_, _| Ok(0.01),
    )
}

#[test]
fn raw_stripped_leg_rejects_empty_or_reversed_bounds() {
    assert!(matches!(
        price_raw_stripped(vec![]),
        Err(StrippedStickyError::InvalidTerms)
    ));
    let item = StrippedCappedFlooredIborItem {
        coupon: stub_coupon(),
        notional: 1.,
        gearing: 1.,
        spread: 0.,
        bounds: Some(DatedCapFloorStrike::Collar {
            cap: 0.01,
            floor: 0.02,
        }),
        timing: None,
    };
    assert!(matches!(
        price_raw_stripped(vec![item]),
        Err(StrippedStickyError::InvalidTerms)
    ));
}

#[test]
fn a_stripped_sum_rejects_overflow_across_finite_payments() {
    let item = StrippedCappedFlooredIborItem {
        coupon: stub_coupon(),
        notional: 1e308,
        gearing: 1.,
        spread: 12.,
        bounds: None,
        timing: None,
    };
    assert!(
        price_raw_stripped(vec![item.clone()])
            .unwrap()
            .stripped_npv
            .is_finite()
    );
    assert!(matches!(
        price_raw_stripped(vec![item.clone(), item]),
        Err(StrippedStickyError::Numerical)
    ));
}

#[test]
fn settled_stripped_rows_are_zero_without_report_discount_or_volatility() {
    let at = ymd(2025, 1, 1);
    let dc = DayCounter::Act365Fixed;
    let h = IndexFixings::empty(&clean_ibor_6m());
    // The chosen reporting discount underflows and would be rejected on a live payment.
    let f = FlatForwardCurve::new(at, 1e5);
    let m = stub_market(&f, &h);
    let c = stub_coupon();
    let dates = SwapValuationDates::at(c.payment_date());
    let item = StrippedCappedFlooredIborItem {
        coupon: c,
        notional: 1.,
        gearing: 1.,
        spread: 0.,
        bounds: Some(DatedCapFloorStrike::Cap(0.03)),
        timing: None,
    };
    let leg = StrippedCappedFlooredCouponLeg::from_ibor(vec![item], StrippedOptionSign::QuantLib)
        .unwrap();
    let a = leg
        .price_ibor_optionlet(
            &m,
            &f,
            &dc,
            dates,
            OptionletModel::Normal,
            at,
            &dc,
            |_, _| panic!("expired"),
        )
        .unwrap();
    let gsr = DatedGsrModel::constant(at, dc.clone(), 0.05, 0.01, 20.).unwrap();
    let b = leg
        .price_ibor_gaussian1d(
            &Gaussian1dCapFloorEngine::default(),
            &gsr,
            &m,
            &f,
            &dc,
            dates,
        )
        .unwrap();
    assert_eq!(a, b);
    assert_eq!(a.coupons.len(), 1);
    assert_eq!(a.coupons[0].stripped_rate, None);
    assert_eq!(a.stripped_npv, 0.);
}

#[test]
fn the_tree_uses_known_ratchet_resets_directly_between_mesh_points() {
    type J = Dual<1>;
    let at = ymd(2025, 1, 1);
    let dc = DayCounter::Act365Fixed;
    let h = IndexFixings::empty(&clean_ibor_6m());
    let f = FlatForwardCurve::new(at, J::from_value(0.));
    let m = stub_market(&f, &h);
    let d = SwapValuationDates::at(at);
    let initial = StickyRatchetInitialReset::Rate(J::new(0.03, 0));
    let mut periods = vec![];
    for (i, k) in [0.07, 0.02].into_iter().enumerate() {
        let start = at.add_days(60 + i as i32 * 30);
        let end = start.add_days(30);
        let c = IborCoupon::resolve(
            clean_ibor_6m(),
            start,
            end,
            end,
            dc.clone(),
            None,
            Default::default(),
        )
        .unwrap();
        let payoff = DoubleStickyRatchetPayoff::sticky(
            J::from_value(1.),
            J::from_value(0.),
            J::from_value(0.),
            J::from_value(k),
        )
        .unwrap();
        periods.push(DatedStickyRatchetPeriod {
            coupon: c,
            notional: 1.,
            payoff,
        });
        let leg = DatedStickyRatchetLeg::new(
            periods.clone(),
            initial,
            StickyRatchetSecondState::SameAsFirst,
        )
        .unwrap();
        let expected = leg.price_deterministic(&m, &f, &dc, d).unwrap().npv;
        let t = dc.year_fraction(at, end, None, None);
        let sigma = if i == 0 { 0.01 } else { 0. };
        let g =
            DatedGsrModel::constant(at, dc.clone(), J::from_value(0.03), J::from_value(sigma), t)
                .unwrap();
        let out = leg
            .price_gsr_tree(&g, &m, &f, &dc, d, HwSwaptionGrid::default(), 2, 0., 0.1)
            .unwrap();
        near(out.val, expected.val, 2e-15);
        near(out.d[0], expected.d[0], 2e-14);
    }
}

#[test]
fn opposite_stripped_coupons_leave_the_middle_payment() {
    let items = [1e30, 1., -1e30].map(|s| StrippedCappedFlooredIborItem {
        coupon: stub_coupon(),
        notional: 1.,
        gearing: 1.,
        spread: s,
        bounds: None,
        timing: None,
    });
    let v = price_raw_stripped(items.to_vec()).unwrap();
    assert_eq!(v.naked_leg_npv, v.capped_floored_leg_npv);
    assert_eq!(v.stripped_npv, v.naked_leg_npv);
    assert_eq!(v.stripped_npv, stub_coupon().accrual_fraction());
}

fn fixed_ratchet(amounts: &[f64], notional: f64, days: i32) -> DatedStickyRatchetLeg {
    fixed_schedule(amounts, notional, days, None)
}

fn fixed_schedule(
    amounts: &[f64],
    notional: f64,
    days: i32,
    payment: Option<ql_time::Date>,
) -> DatedStickyRatchetLeg {
    let periods = amounts
        .iter()
        .enumerate()
        .map(|(i, &s)| {
            let start = ymd(2025, 2, 3).add_days(i as i32 * days);
            let end = start.add_days(days);
            DatedStickyRatchetPeriod {
                coupon: IborCoupon::resolve(
                    clean_ibor_6m(),
                    start,
                    end,
                    payment.unwrap_or(end),
                    DayCounter::Act365Fixed,
                    None,
                    Default::default(),
                )
                .unwrap(),
                payoff: DoubleStickyRatchetPayoff::new(0, 0, 0., 0., 0., 0., 0., s).unwrap(),
                notional,
            }
        })
        .collect();
    DatedStickyRatchetLeg::new(
        periods,
        StickyRatchetInitialReset::Rate(0.),
        StickyRatchetSecondState::SameAsFirst,
    )
    .unwrap()
}
#[test]
fn deterministic_ratchets_preserve_scale_and_exact_cancellation_decisions() {
    let at = ymd(2025, 1, 1);
    let h = IndexFixings::empty(&clean_ibor_6m());
    let f = FlatForwardCurve::new(at, 0.);
    let dc = DayCounter::Act365Fixed;
    let m = stub_market(&f, &h);
    let dates = SwapValuationDates::at(at);
    let gsr = DatedGsrModel::constant(at, dc.clone(), 0.05, 0., 3.).unwrap();
    for (leg, expected, fee) in [
        (fixed_ratchet(&[1e30, 1., -1e30], 1., 365), 1., 1e31),
        (fixed_ratchet(&[0.01], 1e308, 730), 2e306, 1.),
        (fixed_ratchet(&[1.], 1e308, 365), 1e308, 1.),
        (fixed_ratchet(&[-1., 1.], 1e18, 365), 0., 1.),
        (fixed_ratchet(&[-1., 1., 0.5], 1e18, 365), 5e17, 1.),
    ] {
        let a = leg.price_deterministic(&m, &f, &dc, dates).map(|v| v.npv);
        let b = leg
            .price_gsr_mc(&gsr, &m, &f, &dc, dates, 17, 51)
            .map(|v| v.0);
        let c = leg.price_gsr_tree(
            &gsr,
            &m,
            &f,
            &dc,
            dates,
            HwSwaptionGrid::default(),
            3,
            -1.,
            1.,
        );
        let d = leg.price_cancellable_gsr_lsmc(&gsr, &m, &f, &dc, dates, fee, 16, 51);
        for got in [a, b, c, d] {
            near(got.unwrap(), expected, 1e-14 * (1. + expected.abs()));
        }
    }
}

#[test]
fn a_tiny_ratchet_width_retains_cash_and_independent_pair_error() {
    let at = ymd(2025, 1, 1);
    let h = IndexFixings::empty(&clean_ibor_6m());
    let f = FlatForwardCurve::new(at, 0.);
    let dc = DayCounter::Act365Fixed;
    let m = stub_market(&f, &h);
    let dates = SwapValuationDates::at(at);
    // In the zero-width limit the positive part is tau * sqrt(t) * Z+.
    let scale = 30. / 365. * (33f64 / 365.).sqrt();
    let rng = ql_math::PhiloxRng::new(51);
    let sample = (0..17)
        .map(|i| {
            let z = rng.normal4(i / 2, 0)[0] * if i % 2 == 0 { 1. } else { -1. };
            z.max(0.)
        })
        .sum::<f64>()
        * scale
        / 17.;
    let mut errors = Vec::new();
    for sigma in [1e-16, 1e-200] {
        let mut periods = stub_leg(1., 0.).periods().to_vec();
        periods[0].payoff = DoubleStickyRatchetPayoff::ratchet(0., 1., 0., 0.).unwrap();
        periods[0].notional = 1. / sigma;
        let leg = DatedStickyRatchetLeg::new(
            periods,
            StickyRatchetInitialReset::Rate(0.),
            StickyRatchetSecondState::SameAsFirst,
        )
        .unwrap();
        let gsr = DatedGsrModel::constant(at, dc.clone(), 0., sigma, 63. / 365.).unwrap();
        let price = leg.price_gsr_mc(&gsr, &m, &f, &dc, dates, 17, 51);
        let tree = leg.price_gsr_tree(
            &gsr,
            &m,
            &f,
            &dc,
            dates,
            HwSwaptionGrid::default(),
            3,
            -1.,
            1.,
        );
        let (value, se) = price.unwrap();
        near(value, sample, 1e-15);
        near(tree.unwrap(), scale * 0_f64.norm_pdf(), 1e-15);
        assert!(se > 0.);
        errors.push(se);
    }
    near(errors[0], errors[1], 1e-16);
}

#[test]
fn a_weekend_ratchet_reset_can_share_the_valuation_model_time() {
    let at = ymd(2025, 1, 4);
    let h = IndexFixings::empty(&clean_ibor_6m());
    let f = FlatForwardCurve::new(at, 0.);
    let dc = DayCounter::Act365Fixed;
    let m = stub_market(&f, &h);
    let dates = SwapValuationDates::at(at);
    let mut periods = stub_leg(1., 0.).periods().to_vec();
    let start = at.add_days(1);
    let end = start.add_days(30);
    periods[0].coupon = IborCoupon::resolve(
        clean_ibor_6m(),
        start,
        end,
        end,
        dc.clone(),
        None,
        Default::default(),
    )
    .unwrap();
    let leg = DatedStickyRatchetLeg::new(
        periods,
        StickyRatchetInitialReset::Rate(0.),
        StickyRatchetSecondState::SameAsFirst,
    )
    .unwrap();
    let clk = DayCounter::Business252(Arc::new(BitsetCalendar::weekends_only()));
    let gsr = DatedGsrModel::constant(at, clk, 0.05, 0.01, 3.).unwrap();
    assert_eq!(gsr.time_from_reference(start).unwrap(), 0.);
    assert_eq!(
        leg.price_gsr_mc(&gsr, &m, &f, &dc, dates, 17, 51).unwrap(),
        (0., 0.)
    );
}

#[test]
fn common_date_fixed_ratchets_net_before_sampling_or_exercise() {
    let at = ymd(2025, 1, 1);
    let dc = DayCounter::Act365Fixed;
    let h = IndexFixings::empty(&clean_ibor_6m());
    let f = FlatForwardCurve::new(at, 0.);
    let m = stub_market(&f, &h);
    let dates = SwapValuationDates::at(at);
    for horizon in [1., 3.] {
        let gsr = DatedGsrModel::constant(at, dc.clone(), 0.05, 0.01, horizon).unwrap();
        for (rates, hold, exercise) in [
            ([-1., 1., 1e-14], 100., 100.),
            ([1., 1e-20, -1.], 1e-4, 1e16),
            ([-1., 1., 0.], 0., 0.),
            ([-1., 1., -1e-14], -100., 0.),
        ] {
            let leg = fixed_schedule(&rates, 1e16 * 365. / 30., 30, Some(ymd(2026, 1, 1)));
            let (mc, error) = leg.price_gsr_mc(&gsr, &m, &f, &dc, dates, 17, 51).unwrap();
            let tree = leg
                .price_gsr_tree(
                    &gsr,
                    &m,
                    &f,
                    &dc,
                    dates,
                    HwSwaptionGrid::default(),
                    3,
                    -1.,
                    1.,
                )
                .unwrap();
            assert_eq!(error, 0.);
            near(mc, hold, 1e-18);
            near(tree, hold, 1e-18);
            let lsm = |fee| {
                leg.price_cancellable_gsr_lsmc(&gsr, &m, &f, &dc, dates, fee, 16, 51)
                    .unwrap()
            };
            assert_eq!(lsm(0.), exercise);
            if hold == exercise {
                assert_eq!(lsm(1.), hold);
            }
        }
    }
}

#[test]
fn zero_primal_gearing_and_volatility_keep_ratchet_risk() {
    type J = ql_ad::Dual2<3>;
    let at = ymd(2025, 1, 1);
    let h = IndexFixings::empty(&clean_ibor_6m());
    let dc = DayCounter::Act365Fixed;
    let dates = SwapValuationDates::at(at);
    let c = J::from_value;
    let disc = FlatForwardCurve::new(at, c(0.));
    let price = |g, r, v, pay_days| {
        let coupon = fixed_schedule(&[0.], 1., 30, Some(at.add_days(pay_days))).periods()[0]
            .coupon
            .clone();
        let p = DatedStickyRatchetPeriod {
            coupon,
            notional: 1.,
            payoff: DoubleStickyRatchetPayoff::new(
                0,
                0,
                c(0.),
                c(0.),
                J::new(g, 0),
                c(0.),
                c(0.),
                c(0.),
            )
            .unwrap(),
        };
        let leg = DatedStickyRatchetLeg::new(
            vec![p],
            StickyRatchetInitialReset::Rate(c(0.)),
            StickyRatchetSecondState::SameAsFirst,
        )
        .unwrap();
        let f = FlatForwardCurve::new(at, J::new(r, 1));
        let m = stub_market(&f, &h);
        let gsr = DatedGsrModel::constant(
            at,
            dc.clone(),
            c(0.),
            J::new(v, 2),
            f64::from(pay_days) / 365.,
        )
        .unwrap();
        let tree = leg
            .price_gsr_tree(
                &gsr,
                &m,
                &disc,
                &dc,
                dates,
                HwSwaptionGrid::default(),
                3,
                -1.,
                1.,
            )
            .unwrap();
        let mc = leg
            .price_gsr_mc(&gsr, &m, &disc, &dc, dates, 17, 51)
            .unwrap()
            .0;
        (tree, mc)
    };
    let tau = 30. / 365.;
    let t: f64 = 33. / 365.;
    let delay = 302. / 365.;
    let (tree, mc) = price(0., 0.02, 0.01, 365);
    // Payment after the deposit introduces -σ² τ delay t in log growth.
    let growth = (tau * (0.02 - 0.01 * 0.01 * delay * t)).exp();
    assert_eq!(tree.val, 0.);
    near(tree.d1[0], growth - 1., 1e-11);
    near(tree.d2[0][1], tau * growth, 1e-11);
    near(tree.d2[0][2], -0.02 * tau * delay * t * growth, 2e-9);
    near(mc.d2[0][1], tau * (1. + mc.d1[0]), 2e-16);
    let h = 1e-6;
    let up = price(h, 0.02, 0.01, 365).1;
    let down = price(-h, 0.02, 0.01, 365).1;
    near(mc.d2[0][2], (up.d1[2] - down.d1[2]) / (2. * h), 1e-14);

    // In the payment measure a plain deposit has zero volatility gamma.
    // The odd sample retains the final unpaired draw in its right vega.
    let (tree, mc) = price(1., 0., 0., 63);
    near(tree.d2[2][2], 0., 2e-7);
    let unpaired = ql_math::PhiloxRng::new(51).normal4(8, 0)[0];
    near(mc.d1[2], tau * t.sqrt() * unpaired / 17., 1e-16);
}

#[test]
fn stripped_equal_strikes_retain_spread_and_separate_quote_risk() {
    type J = Dual<5>;
    let c = J::from_value;
    let at = ymd(2025, 1, 1);
    let dc = DayCounter::Act365Fixed;
    let h = IndexFixings::empty(&clean_ibor_6m());
    let f = FlatForwardCurve::new(at, c(0.2));
    let disc = FlatForwardCurve::new(at, c(0.));
    let m = stub_market(&f, &h);
    let coupon = stub_coupon();
    let fwd = coupon.value(&m, 1., c(1.), c(0.)).unwrap().fixing.val;
    let tau = coupon.accrual_fraction();
    for g in [-1., 1.] {
        for s in [-1e-18, 1e-18] {
            let row = StrippedCappedFlooredIborItem {
                coupon: coupon.clone(),
                notional: 1e16,
                gearing: c(g),
                spread: J::new(s, 0),
                timing: None,
                bounds: Some(DatedCapFloorStrike::Collar {
                    cap: J::new(g * fwd, 1),
                    floor: J::new(g * fwd, 2),
                }),
            };
            for (sign, side) in [
                (StrippedOptionSign::NakedMinusCappedFloored, 1.),
                (StrippedOptionSign::QuantLib, -1.),
                (StrippedOptionSign::CappedFlooredMinusNaked, -1.),
            ] {
                let leg =
                    StrippedCappedFlooredCouponLeg::from_ibor(vec![row.clone()], sign).unwrap();
                let mut count = 0;
                let value = leg
                    .price_ibor_optionlet(
                        &m,
                        &disc,
                        &dc,
                        SwapValuationDates::at(at),
                        OptionletModel::Normal,
                        at,
                        &dc,
                        |_, _| {
                            count += 1;
                            Ok(J::new(0.01, 2 + count))
                        },
                    )
                    .unwrap();
                assert_eq!(count, 2);
                near(value.stripped_npv.val, side * s * 1e16 * tau, 1e-18);
                let (_, d) = value.coupons[0].stripped_rate.unwrap().into_parts();
                let vega = (33f64 / 365.).sqrt() * 0f64.norm_pdf();
                for (got, reference) in d.into_iter().zip([1., -0.5, -0.5, vega, -vega]) {
                    near(got, side * reference, 1e-15);
                }
            }
        }
    }
}

#[test]
fn singular_piecewise_ratchet_risk_rolls_back_the_tape() {
    use ql_ad::TapeVar;
    let _guard = TapeScope::guard();
    let at = ymd(2025, 1, 1);
    let dc = DayCounter::Act365Fixed;
    let c = TapeVar::from_f64;
    let h = IndexFixings::empty(&clean_ibor_6m());
    let f = FlatForwardCurve::new(at, c(0.));
    let m = stub_market(&f, &h);
    let vols = TapeScope::with_active(|t| vec![t.input(0.), t.input(0.)]);
    let gsr = DatedGsrModel::new(
        at,
        dc.clone(),
        vec![at.add_days(10)],
        vols,
        vec![c(0.05)],
        1.,
    )
    .unwrap();
    let p = DatedStickyRatchetPeriod {
        coupon: stub_coupon(),
        notional: 1.,
        payoff: DoubleStickyRatchetPayoff::new(0, 0, c(0.), c(0.), c(1.), c(0.), c(0.), c(0.))
            .unwrap(),
    };
    let leg = DatedStickyRatchetLeg::new(
        vec![p],
        StickyRatchetInitialReset::Rate(c(0.)),
        StickyRatchetSecondState::SameAsFirst,
    )
    .unwrap();
    let mark = TapeScope::with_active(|t| t.len());
    let err = leg.price_gsr_mc(&gsr, &m, &f, &dc, SwapValuationDates::at(at), 17, 51);
    assert!(matches!(err, Err(StrippedStickyError::InvalidSimulation)));
    assert_eq!(mark, TapeScope::with_active(|t| t.len()));
}

#[test]
fn shared_stripped_bounds_keep_linear_risk_at_zero_variance() {
    type J = Dual<4>;
    let c = J::from_value;
    let k = J::variable(0., 0);
    let coupon = stub_coupon();
    let dc = DayCounter::Act365Fixed;
    let h = IndexFixings::empty(&clean_ibor_6m());
    for days in [365, 0] {
        let at = coupon.fixing_date().add_days(-days);
        let f = FlatForwardCurve::new(at, c(0.));
        let m = stub_market(&f, &h);
        let dates = SwapValuationDates::at(at);
        let model =
            DatedGsrModel::new(at, dc.clone(), vec![], vec![c(0.)], vec![c(0.01)], 20.).unwrap();
        for g in [-1., 1.] {
            let row = StrippedCappedFlooredIborItem {
                coupon: coupon.clone(),
                notional: 1. / coupon.accrual_fraction(),
                gearing: c(g),
                spread: J::variable(0., 1),
                timing: None,
                bounds: Some(DatedCapFloorStrike::Collar { cap: k, floor: k }),
            };
            let leg = StrippedCappedFlooredCouponLeg::from_ibor(
                vec![row],
                StrippedOptionSign::NakedMinusCappedFloored,
            )
            .unwrap();
            let mut count = 0;
            let unit = leg
                .price_ibor_optionlet(
                    &m,
                    &f,
                    &dc,
                    dates,
                    OptionletModel::Normal,
                    at,
                    &dc,
                    |_, _| {
                        count += 1;
                        Ok(J::variable(0., count + 1))
                    },
                )
                .unwrap();
            let gs = leg
                .price_ibor_gaussian1d(
                    &Gaussian1dCapFloorEngine::default(),
                    &model,
                    &m,
                    &f,
                    &dc,
                    dates,
                )
                .unwrap();
            let vega = if days == 0 { 0. } else { 0f64.norm_pdf() };
            assert_eq!(count, if days == 0 { 0 } else { 2 });
            for (p, sensitivity) in [(unit, vega), (gs, 0.)] {
                for (i, want) in [-1., 1., sensitivity, -sensitivity].into_iter().enumerate() {
                    near(p.stripped_npv.d[i], want, 3e-15);
                    near(
                        p.capped_floored_leg_npv.d[i],
                        if i == 1 { 0. } else { -want },
                        3e-15,
                    );
                }
            }
        }
    }
}
