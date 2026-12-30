use ql_ad::{Dual, Dual2, Real};
use ql_credit::*;
use ql_curves::{
    Compounding, DiscountCurve, FlatForwardCurve, IndexFixings, InterestRate, RateIndex,
    SwapValuationDates,
};
use ql_instruments::{
    DatedFixedBond, DatedFixedCoupon, DatedPrincipal, IborCouponConvention, IndexMarket,
};
use ql_time::{
    BitsetCalendar, BusinessDayConvention as Bdc, Date, DateGenerationRule, DayCounter, Period,
    Schedule, ScheduleBuilder,
};
use std::sync::Arc;

fn ref_date() -> Date {
    Date::from_ymd(2024, 5, 15).unwrap()
}

fn cal() -> Arc<BitsetCalendar> {
    Arc::new(BitsetCalendar::weekend_only())
}

fn ibor_3m() -> Arc<RateIndex> {
    Arc::new(
        RateIndex::ibor(
            "3M",
            Period::Months(3),
            cal(),
            0,
            Bdc::Following,
            false,
            DayCounter::Act360,
        )
        .unwrap(),
    )
}

fn build_sched(start: Date, end_unadj: Date, months: i32) -> Schedule {
    ScheduleBuilder::new(start, end_unadj, Period::Months(months), cal())
        .rule(DateGenerationRule::Forward)
        .convention(Bdc::Following)
        .termination_convention(Bdc::Following)
        .try_build()
        .unwrap()
}

fn build_fixed_bond(sched: &Schedule, coupon: f64, dc: DayCounter) -> DatedFixedBond {
    let ds = sched.dates();
    let cs: Vec<_> = ds
        .windows(2)
        .map(|w| DatedFixedCoupon {
            accrual_start: w[0],
            accrual_end: w[1],
            reference_start: w[0],
            reference_end: w[1],
            payment_date: w[1],
            ex_coupon_date: None,
            notional: 100.0,
            rate: InterestRate::try_new(coupon, dc.clone(), Compounding::Simple).unwrap(),
        })
        .collect();
    let end = *ds.last().unwrap();
    DatedFixedBond::try_new(
        ds[0],
        cs,
        vec![DatedPrincipal {
            payment_date: end,
            face_repaid: 100.0,
            amount: 100.0,
        }],
    )
    .unwrap()
}

fn near(a: f64, b: f64, tol: f64) {
    assert!((a - b).abs() <= tol, "got {a} vs expected {b} (tol={tol})");
}

#[test]
fn weekend_break_stops_accrual_before_following_payment() {
    let friday = Date::from_ymd(2025, 1, 3).unwrap();
    let schedule = build_sched(friday, friday.add_days(365), 3);
    let (end, leg) = resolve_asw_floating_leg(
        &schedule,
        ibor_3m(),
        Period::Months(3),
        DayCounter::Act360,
        IborCouponConvention::default(),
        Some(friday.add_days(1)),
    )
    .unwrap();
    assert_eq!(end, friday.add_days(3));
    assert_eq!(leg.len(), 1);
    assert_eq!(leg[0].payment_date(), end);
    near(leg[0].accrual_fraction(), 1.0 / 360.0, 1e-14);
}

#[test]
fn par_struck_and_issued_swaps_share_the_float_end_and_stub() {
    let start = Date::from_ymd(2025, 1, 3).unwrap();
    let ix = ibor_3m();
    let hist = IndexFixings::empty(&ix);
    let fwd = FlatForwardCurve::new(start, 0.05);
    let market = IndexMarket {
        as_of: start,
        history: &hist,
        policy: Default::default(),
        forward: &fwd,
        curve_clock: &DayCounter::Act365Fixed,
    };
    let discount = IsdaDiscount::Flat(fwd.clone());
    let credit = SurvivalProbabilityCurve::new(start, vec![3.0], vec![0.02]);
    let fixed = build_sched(start, Date::from_ymd(2027, 1, 4).unwrap(), 12);
    let float = build_sched(start, Date::from_ymd(2026, 1, 5).unwrap(), 3);
    let terms = DatedAswTerms {
        index: ix,
        float_tenor: Period::Months(3),
        float_clock: DayCounter::Act360,
        coupon_convention: IborCouponConvention::default(),
        side: DatedAswSide::PayBond,
        basis: DatedAswBasis::Par,
        income: DatedAswIncome::BondHolder,
        break_date: None,
    };
    let dates = SwapValuationDates {
        settlement: start,
        npv_date: start,
        include_settlement_payments: true,
    };
    let price = |underlier| {
        price_dated_risky_asw(
            underlier, &float, &terms, &market, &discount, &credit, dates, 1e6, 0.0, 0.4,
        )
        .unwrap()
    };
    let underlier =
        DatedAswUnderlier::par_struck(fixed.clone(), DayCounter::Act365Fixed, Bdc::Following);
    let struck = price(&underlier);
    let issued = price(
        &build_fixed_bond(&fixed, struck.par_coupon.unwrap(), DayCounter::Act365Fixed).into(),
    );
    near(struck.npv, issued.npv, 1e-8);
    let benchmark = DatedAswBenchmark {
        underlier,
        float_schedule: float,
        terms,
        dates,
        spread: issued.fair_spread.unwrap(),
        hazard_bracket: (0.0, 0.5),
    };
    let calibrated = bootstrap_dated_asw(&market, &discount, 0.4, &[benchmark]).unwrap();
    near(calibrated.curve.hazard_rates[0], 0.02, 1e-12);
}

#[test]
fn par_struck_icma_coupon_uses_the_nominal_quarter_for_a_final_stub() {
    let today = Date::from_ymd(2026, 1, 7).unwrap();
    let ix = ibor_3m();
    let dc = DayCounter::Act365Fixed;
    let fwd = FlatForwardCurve::new(today, 0.045);
    let market = IndexMarket {
        as_of: today,
        history: &IndexFixings::empty(&ix),
        policy: Default::default(),
        forward: &fwd,
        curve_clock: &dc,
    };
    let disc = IsdaDiscount::Flat(fwd.clone());
    let credit = SurvivalProbabilityCurve::new(today, vec![2.], vec![0.015]);
    let quote = DatedAswBenchmark::par_helper(
        today,
        2,
        Period::Months(7),
        cal(),
        Period::Months(3),
        Bdc::Following,
        DayCounter::ActActIcma {
            frequency: ql_time::Frequency::Quarterly,
        },
        Period::Months(3),
        Bdc::Following,
        DayCounter::Act360,
        ix.clone(),
        0.012,
        (0., 1.),
    )
    .unwrap();
    let priced = price_dated_risky_asw(
        &quote.underlier,
        &quote.float_schedule,
        &quote.terms,
        &market,
        &disc,
        &credit,
        quote.dates,
        1e7,
        0.012,
        0.4,
    )
    .unwrap();
    // Start Jan 9, first two quarterly payments Apr 9 and Jul 9.
    // The Aug 9 stub pays Aug 10, 32 days into a 92-day nominal quarter.
    let df = |d: f64| (-0.045 * d / 365.).exp();
    let ann = (df(92.) + df(183.) + df(215.) * (32. / 92.)) / 4.;
    near(priced.par_coupon.unwrap(), (df(2.) - df(215.)) / ann, 1e-13);
    near(priced.bond_leg_npv, -1e7 * df(2.), 1e-8);
    let fit = bootstrap_dated_asw(
        &market,
        &disc,
        0.4,
        &[DatedAswBenchmark {
            spread: priced.fair_spread.unwrap(),
            ..quote
        }],
    )
    .unwrap();
    near(fit.curve.hazard_rates[0], 0.015, 1e-13);
}

#[test]
fn spot_asw_vs_cds_and_multicurve_forwarding_separation() {
    let refd = ref_date();
    let end_unadj = refd.add_period(Period::Months(41), false);
    let fixed_sched = build_sched(refd, end_unadj, 12);
    let float_sched = build_sched(refd, end_unadj, 3);
    let bond = build_fixed_bond(&fixed_sched, 0.07, DayCounter::Act365Fixed);
    let ix = ibor_3m();
    let hist = IndexFixings::empty(&ix);

    let r = 0.045;
    let h_act360 = 0.02;
    let h_act365 = h_act360 * (365.0 / 360.0);
    let rec = 0.4;

    let disc = IsdaDiscount::Flat(FlatForwardCurve::new(refd, r));
    let cred = SurvivalProbabilityCurve::new(refd, vec![10.0], vec![h_act365]);
    let terms = DatedAswTerms {
        index: ix.clone(),
        float_tenor: Period::Months(3),
        float_clock: DayCounter::Act360,
        coupon_convention: IborCouponConvention::default(),
        side: DatedAswSide::PayBond,
        basis: DatedAswBasis::Par,
        income: DatedAswIncome::BondHolder,
        break_date: None,
    };
    let dates = SwapValuationDates {
        settlement: refd,
        npv_date: refd,
        include_settlement_payments: true,
    };

    let fwd_base = FlatForwardCurve::new(refd, r);
    let mkt_base = IndexMarket {
        as_of: refd,
        history: &hist,
        policy: Default::default(),
        forward: &fwd_base,
        curve_clock: &DayCounter::Act365Fixed,
    };
    let val = price_dated_risky_asw(
        &DatedAswUnderlier::Issued(bond.clone()),
        &float_sched,
        &terms,
        &mkt_base,
        &disc,
        &cred,
        dates,
        1_000_000.0,
        0.014,
        rec,
    )
    .unwrap();

    // risky-asw-study case 1: P_dirty = 103.28341204270157, fair ASW = 130.68879bp.
    near(val.frp_bond.dirty_per_100, 103.283_412_042_701_57, 2e-12);
    let fair_asw = val.fair_spread.unwrap();
    near(fair_asw, 0.013_068_878_913_562_62, 5e-14);

    // Same-schedule native ISDA CDS: 120.57151bp (distinct from bond-implied ASW).
    let cds = DatedCds::try_new(
        &float_sched,
        &cal(),
        Bdc::Following,
        refd,
        refd,
        refd.add_days(2),
        true,
        false,
    )
    .unwrap();
    let cds_val = price_dated_isda_cds(
        &cds,
        ProtectionSide::Buyer,
        1_000_000.0,
        0.014,
        0.0,
        rec,
        &disc,
        &cred,
    )
    .unwrap();
    near(cds_val.fair_spread.unwrap(), 0.012_057_151_2, 2e-7);

    // Bump ONLY IBOR forwarding by +50bp without changing discount or issuer credit:
    // dirty mark is unchanged and fair ASW moves to 80.79248bp.
    let fwd_bumped = FlatForwardCurve::new(refd, r + 0.005);
    let mkt_bumped = IndexMarket {
        as_of: refd,
        history: &hist,
        policy: Default::default(),
        forward: &fwd_bumped,
        curve_clock: &DayCounter::Act365Fixed,
    };
    let val_bumped = price_dated_risky_asw(
        &DatedAswUnderlier::Issued(bond.clone()),
        &float_sched,
        &terms,
        &mkt_bumped,
        &disc,
        &cred,
        dates,
        1_000_000.0,
        0.014,
        rec,
    )
    .unwrap();
    near(
        val_bumped.frp_bond.dirty_per_100,
        val.frp_bond.dirty_per_100,
        0.0,
    );
    near(val_bumped.fair_spread.unwrap(), 0.008_079_248_1, 2e-7);

    // Verify Dual2 sensitivities wrt (hazard_act360, discount_rate) vs central FD.
    type D = Dual2<2>;
    let h_d = D::variable(h_act360, 0) * (365.0 / 360.0);
    let r_d = D::variable(r, 1);
    let disc_d = IsdaDiscount::Flat(FlatForwardCurve::new(refd, r_d));
    let fwd_d = FlatForwardCurve::new(refd, r_d);
    let mkt_d = IndexMarket {
        as_of: refd,
        history: &hist,
        policy: Default::default(),
        forward: &fwd_d,
        curve_clock: &DayCounter::Act365Fixed,
    };
    let cred_d = SurvivalProbabilityCurve::new(refd, vec![10.0], vec![h_d]);
    let z_d = price_dated_risky_asw(
        &DatedAswUnderlier::Issued(bond.clone()),
        &float_sched,
        &terms,
        &mkt_d,
        &disc_d,
        &cred_d,
        dates,
        1_000_000.0,
        D::from_value(0.014),
        D::from_value(rec),
    )
    .unwrap()
    .fair_spread
    .unwrap();

    let eval_f64 = |dh: f64, dr: f64| {
        let d0 = IsdaDiscount::Flat(FlatForwardCurve::new(refd, r + dr));
        let f0 = FlatForwardCurve::new(refd, r + dr);
        let m0 = IndexMarket {
            as_of: refd,
            history: &hist,
            policy: Default::default(),
            forward: &f0,
            curve_clock: &DayCounter::Act365Fixed,
        };
        let c0 = SurvivalProbabilityCurve::new(
            refd,
            vec![10.0],
            vec![(h_act360 + dh) * (365.0 / 360.0)],
        );
        price_dated_risky_asw(
            &DatedAswUnderlier::Issued(bond.clone()),
            &float_sched,
            &terms,
            &m0,
            &d0,
            &c0,
            dates,
            1_000_000.0,
            0.014,
            rec,
        )
        .unwrap()
        .fair_spread
        .unwrap()
    };
    let eps = 1e-5;
    near(
        z_d.d1[0],
        (eval_f64(eps, 0.0) - eval_f64(-eps, 0.0)) / (2.0 * eps),
        2e-9,
    );
    near(
        z_d.d1[1],
        (eval_f64(0.0, eps) - eval_f64(0.0, -eps)) / (2.0 * eps),
        2e-9,
    );
    near(
        z_d.d2[0][1],
        (eval_f64(eps, eps) - eval_f64(eps, -eps) - eval_f64(-eps, eps) + eval_f64(-eps, -eps))
            / (4.0 * eps * eps),
        2e-6,
    );
}

#[test]
fn pre_delivery_hazard_invariance_and_settled_upfront_guard() {
    let refd = ref_date();
    let start_unadj = refd.add_period(Period::Months(9), false);
    let end_unadj = refd.add_period(Period::Months(50), false);
    let fixed_sched = build_sched(start_unadj, end_unadj, 12);
    let float_sched = build_sched(start_unadj, end_unadj, 3);
    let bond = build_fixed_bond(&fixed_sched, 0.07, DayCounter::Act365Fixed);
    let delivery = float_sched.dates()[0];
    assert_eq!(delivery, Date::from_ymd(2025, 2, 17).unwrap());

    let ix = ibor_3m();
    let hist = IndexFixings::empty(&ix);
    let terms = DatedAswTerms {
        index: ix,
        float_tenor: Period::Months(3),
        float_clock: DayCounter::Act360,
        coupon_convention: IborCouponConvention::default(),
        side: DatedAswSide::PayBond,
        basis: DatedAswBasis::Par,
        income: DatedAswIncome::BondHolder,
        break_date: None,
    };
    let dates = SwapValuationDates {
        settlement: refd,
        npv_date: refd,
        include_settlement_payments: true,
    };

    type D = Dual2<1>;
    let r = D::from_value(0.045);
    let disc = IsdaDiscount::Flat(FlatForwardCurve::new(refd, r));
    let fwd = FlatForwardCurve::new(refd, r);
    let mkt = IndexMarket {
        as_of: refd,
        history: &hist,
        policy: Default::default(),
        forward: &fwd,
        curve_clock: &DayCounter::Act365Fixed,
    };
    let t_deliv = (i64::from(delivery.days()) - i64::from(refd.days())) as f64 / 365.0;
    let t_end = (i64::from(float_sched.dates().last().unwrap().days()) - i64::from(refd.days()))
        as f64
        / 365.0;

    for h_pre in [0.0, 0.02, 0.40] {
        let pre_var = D::variable(h_pre, 0) * (365.0 / 360.0);
        let post_const = D::from_value(0.02 * (365.0 / 360.0));
        let cred =
            SurvivalProbabilityCurve::new(refd, vec![t_deliv, t_end], vec![pre_var, post_const]);
        let val = price_dated_risky_asw(
            &DatedAswUnderlier::Issued(bond.clone()),
            &float_sched,
            &terms,
            &mkt,
            &disc,
            &cred,
            dates,
            1_000_000.0,
            D::from_value(0.014),
            D::from_value(0.4),
        )
        .unwrap();

        // Conditional dirty mark (103.281156) and fair ASW spread (130.65937bp) are invariant
        // to pre-delivery default intensity, with identically zero AD derivatives.
        near(
            val.frp_bond.dirty_per_100.val,
            103.281_155_815_488_87,
            2e-12,
        );
        let z = val.fair_spread.unwrap();
        near(z.val, 0.013_065_937_482_052_15, 5e-14);
        assert_eq!(val.frp_bond.dirty_per_100.d1[0], 0.0);
        assert_eq!(val.frp_bond.dirty_per_100.d2[0][0], 0.0);
        assert_eq!(z.d1[0], 0.0);
        assert_eq!(z.d2[0][0], 0.0);
    }

    // Spot Par ASW with `include_settlement_payments = false` does not resurrect settled upfront
    // and cannot identify a swap-implied clean price for calibration.
    let spot_end = refd.add_period(Period::Months(24), false);
    let spot_fix = build_sched(refd, spot_end, 12);
    let spot_flt = build_sched(refd, spot_end, 3);
    let spot_bond = build_fixed_bond(&spot_fix, 0.05, DayCounter::Act365Fixed);
    let settled_dates = SwapValuationDates {
        settlement: refd,
        npv_date: refd,
        include_settlement_payments: false,
    };
    let disc_f64 = IsdaDiscount::Flat(FlatForwardCurve::new(refd, 0.045));
    let fwd_f64 = FlatForwardCurve::new(refd, 0.045);
    let mkt_f64 = IndexMarket {
        as_of: refd,
        history: &hist,
        policy: Default::default(),
        forward: &fwd_f64,
        curve_clock: &DayCounter::Act365Fixed,
    };
    let bm =
        DatedAswBenchmark::issued_bond(spot_bond, spot_flt, terms, settled_dates, 0.01, (0.0, 1.0));
    assert_eq!(
        bootstrap_dated_asw(&mkt_f64, &disc_f64, 0.4, &[bm]).unwrap_err(),
        DatedAswError::Unidentified
    );
}

fn fit_ladder<T: Real>(quotes: [T; 3], r: T) -> DatedAswCalibration<T> {
    let refd = ref_date();
    let c = cal();
    let ix = ibor_3m();
    let hist = IndexFixings::empty(&ix);
    let disc = IsdaDiscount::Flat(FlatForwardCurve::new(refd, r));
    let fwd = FlatForwardCurve::new(refd, r);
    let mkt = IndexMarket {
        as_of: refd,
        history: &hist,
        policy: Default::default(),
        forward: &fwd,
        curve_clock: &DayCounter::Act365Fixed,
    };
    let bms: Vec<_> = [1, 3, 5]
        .into_iter()
        .zip(quotes)
        .map(|(yrs, q)| {
            DatedAswBenchmark::par_helper(
                refd,
                2,
                Period::Years(yrs),
                c.clone(),
                Period::Years(1),
                Bdc::Following,
                DayCounter::Act365Fixed,
                Period::Months(3),
                Bdc::Following,
                DayCounter::Act360,
                ix.clone(),
                q,
                (0.0, 1.0),
            )
            .unwrap()
        })
        .collect();
    bootstrap_dated_asw(&mkt, &disc, T::from_f64(0.4), &bms).unwrap()
}

#[test]
fn asw_pillar_repricing_includes_coupon_and_quote_curvature() {
    type J = ql_ad::Jet1<Dual2<1>>;
    let quotes = [
        J::variable(Dual2::variable(0.008, 0)),
        J::from_f64(0.016),
        J::from_f64(0.022),
    ];
    for r in [J::from_f64(0.045), J::variable(Dual2::variable(0.045, 0))] {
        let fit = fit_ladder(quotes, r);
        for (fitted, quote) in fit.implied_spreads.iter().zip(quotes) {
            let err = *fitted - quote;
            near(err.dv.val, 0., 1e-12);
            near(err.dv.d1[0], 0., 1e-11);
            near(err.dv.d2[0][0], 0., 1e-10);
        }
    }
}

#[test]
fn three_pillar_par_asw_bootstrap_shocks_relink_and_dual2_hessian() {
    let refd = ref_date();
    let c = cal();
    let ix = ibor_3m();
    let hist = IndexFixings::empty(&ix);

    let base = fit_ladder([0.008, 0.016, 0.022], 0.045);
    assert_eq!(
        base.pillar_dates,
        vec![
            Date::from_ymd(2025, 5, 19).unwrap(),
            Date::from_ymd(2027, 5, 17).unwrap(),
            Date::from_ymd(2029, 5, 17).unwrap(),
        ]
    );
    let base_act360: Vec<f64> = base
        .curve
        .hazard_rates
        .iter()
        .map(|&h| h * (360.0 / 365.0))
        .collect();
    // risky-asw-study corrected economic fit: .01285710 / .03400418 / .05892815 (ACT/360).
    near(base_act360[0], 0.012_857_100_690_722_054, 2e-13);
    near(base_act360[1], 0.034_004_182_154_739_58, 2e-13);
    near(base_act360[2], 0.058_928_152_720_686_32, 2e-13);

    // +1bp 3Y quote shock -> +2.66707 / -2.93593bp on last two ACT/360 nodes.
    let shock_3y = fit_ladder([0.008, 0.0161, 0.022], 0.045);
    let d3: Vec<f64> = shock_3y
        .curve
        .hazard_rates
        .iter()
        .zip(&base.curve.hazard_rates)
        .map(|(a, b)| (a - b) * (360.0 / 365.0))
        .collect();
    near(d3[0], 0.0, 1e-16);
    near(d3[1], 0.000_266_706_627_258_535_3, 2e-13);
    near(d3[2], -0.000_293_592_876_217_933_8, 2e-13);

    // +1bp nominal rate shock -> shifts all three ParStruck nodes negatively.
    let shock_r = fit_ladder([0.008, 0.016, 0.022], 0.0451);
    let dr: Vec<f64> = shock_r
        .curve
        .hazard_rates
        .iter()
        .zip(&base.curve.hazard_rates)
        .map(|(a, b)| (a - b) * (360.0 / 365.0))
        .collect();
    near(dr[0], -1.222_573_824_859_532_5e-6, 2e-13);
    near(dr[1], -2.256_950_748_145_969_4e-6, 2e-13);
    near(dr[2], -1.379_766_547_217_331_5e-6, 2e-13);

    // Dual2 mixed Hessian across (1Y quote, nominal rate r) on the 3-pillar ParStruck ladder.
    type D2 = Dual2<2>;
    let q0_d = D2::variable(0.008, 0);
    let r_d = D2::variable(0.045, 1);
    let quotes = [q0_d, D2::from_value(0.016), D2::from_value(0.022)];
    let cal_d = fit_ladder(quotes, r_d);
    for i in 0..3 {
        near(
            cal_d.implied_spreads[i].val,
            [0.008, 0.016, 0.022][i],
            1e-13,
        );
        let gap = cal_d.implied_spreads[i] - quotes[i];
        near(gap.d1[0], 0.0, 2e-13);
        near(gap.d1[1], 0.0, 2e-13);
        for row in gap.d2 {
            for entry in row {
                near(entry, 0.0, 2e-11);
            }
        }
    }
    let eq = 2e-5;
    let er = 2e-5;
    for (node, &h_ad) in cal_d.curve.hazard_rates.iter().enumerate() {
        let f = |dq: f64, dr0: f64| {
            fit_ladder([0.008 + dq, 0.016, 0.022], 0.045 + dr0)
                .curve
                .hazard_rates[node]
        };
        near(h_ad.d1[0], (f(eq, 0.0) - f(-eq, 0.0)) / (2.0 * eq), 5e-9);
        near(h_ad.d1[1], (f(0.0, er) - f(0.0, -er)) / (2.0 * er), 5e-9);
        let mixed_fd = (f(eq, er) - f(eq, -er) - f(-eq, er) + f(-eq, -er)) / (4.0 * eq * er);
        near(h_ad.d2[0][1], mixed_fd, 5e-6);
    }

    // Issued vs ParStruck behavior under +500bp yield relink (0.045 -> 0.095) at fixed hazard 0.03 ACT/360.
    let bm_5y = DatedAswBenchmark::<f64>::par_helper(
        refd,
        2,
        Period::Years(5),
        c.clone(),
        Period::Years(1),
        Bdc::Following,
        DayCounter::Act365Fixed,
        Period::Months(3),
        Bdc::Following,
        DayCounter::Act360,
        ix.clone(),
        0.012,
        (0.0, 1.0),
    )
    .unwrap();
    let cred_300 = SurvivalProbabilityCurve::new(refd, vec![10.0], vec![0.03 * (365.0 / 360.0)]);
    let d_045 = IsdaDiscount::Flat(FlatForwardCurve::new(refd, 0.045));
    let f_045 = FlatForwardCurve::new(refd, 0.045);
    let m_045 = IndexMarket {
        as_of: refd,
        history: &hist,
        policy: Default::default(),
        forward: &f_045,
        curve_clock: &DayCounter::Act365Fixed,
    };
    let v_045 = price_dated_risky_asw(
        &bm_5y.underlier,
        &bm_5y.float_schedule,
        &bm_5y.terms,
        &m_045,
        &d_045,
        &cred_300,
        bm_5y.dates,
        100.0,
        0.012,
        0.4,
    )
    .unwrap();
    let frozen_coupon = v_045.par_coupon.unwrap();
    let fixed_sched_5y = match &bm_5y.underlier {
        DatedAswUnderlier::ParStruck(spec) => spec.fixed_schedule.clone(),
        DatedAswUnderlier::Issued(_) => unreachable!(),
    };
    let issued_at_045 = build_fixed_bond(&fixed_sched_5y, frozen_coupon, DayCounter::Act365Fixed);

    let d_095 = IsdaDiscount::Flat(FlatForwardCurve::new(refd, 0.095));
    let f_095 = FlatForwardCurve::new(refd, 0.095);
    let m_095 = IndexMarket {
        as_of: refd,
        history: &hist,
        policy: Default::default(),
        forward: &f_095,
        curve_clock: &DayCounter::Act365Fixed,
    };
    let v_issued_095 = price_dated_risky_asw(
        &DatedAswUnderlier::Issued(issued_at_045),
        &bm_5y.float_schedule,
        &bm_5y.terms,
        &m_095,
        &d_095,
        &cred_300,
        bm_5y.dates,
        100.0,
        0.012,
        0.4,
    )
    .unwrap();
    let v_fresh_095 = price_dated_risky_asw(
        &bm_5y.underlier,
        &bm_5y.float_schedule,
        &bm_5y.terms,
        &m_095,
        &d_095,
        &cred_300,
        bm_5y.dates,
        100.0,
        0.012,
        0.4,
    )
    .unwrap();
    assert!(v_issued_095.fair_spread.unwrap() < v_045.fair_spread.unwrap());
    assert!(v_fresh_095.fair_spread.unwrap() > v_045.fair_spread.unwrap());
    assert!(v_fresh_095.par_coupon.unwrap() > frozen_coupon + 0.045);
}

#[test]
fn annuity_measure_asw_spread_option_controls_and_zero_vol_intrinsic() {
    let refd = ref_date();
    let start_unadj = refd.add_period(Period::Months(9), false);
    let end_unadj = refd.add_period(Period::Months(50), false);
    let float_sched = build_sched(start_unadj, end_unadj, 3);
    let (_, flt_leg) = resolve_asw_floating_leg(
        &float_sched,
        ibor_3m(),
        Period::Months(3),
        DayCounter::Act360,
        IborCouponConvention::default(),
        None,
    )
    .unwrap();
    let disc = IsdaDiscount::Flat(FlatForwardCurve::new(refd, 0.045));

    // 64d expiry (2024-07-18 < 2025-02-17 swap start): remaining_only and legacy full-leg agree.
    for remaining_only in [true, false] {
        let call_otm = price_dated_asw_spread_option(
            &flt_leg,
            &disc,
            &DayCounter::Act365Fixed,
            &DatedAswSpreadOption {
                expiry: refd.add_days(64),
                notional: 1_000_000.0,
                fixed_payer: true,
                market_spread: 0.011,
                strike_spread: 0.014,
                spread_volatility: 0.003,
                remaining_only,
            },
        )
        .unwrap();
        near(call_otm.unit_annuity, 3.083_160_050_044_305, 1e-14);
        near(call_otm.npv, 10.919_920_267_469_79, 1e-8);

        let call_itm = price_dated_asw_spread_option(
            &flt_leg,
            &disc,
            &DayCounter::Act365Fixed,
            &DatedAswSpreadOption {
                expiry: refd.add_days(64),
                notional: 1_000_000.0,
                fixed_payer: true,
                market_spread: 0.017,
                strike_spread: 0.014,
                spread_volatility: 0.003,
                remaining_only,
            },
        )
        .unwrap();
        near(call_itm.npv, 9_260.400_070_400_388, 1e-8);

        // Reversing fixed_payer reverses call/put.
        let put_itm = price_dated_asw_spread_option(
            &flt_leg,
            &disc,
            &DayCounter::Act365Fixed,
            &DatedAswSpreadOption {
                expiry: refd.add_days(64),
                notional: 1_000_000.0,
                fixed_payer: false,
                market_spread: 0.011,
                strike_spread: 0.014,
                spread_volatility: 0.003,
                remaining_only,
            },
        )
        .unwrap();
        near(put_itm.npv, call_itm.npv, 1e-12);

        // Zero-vol intrinsic: finite (never NaN).
        for (f, expected_unit) in [(0.011, 0.0), (0.014, 0.0), (0.017, 0.003)] {
            let zv = price_dated_asw_spread_option(
                &flt_leg,
                &disc,
                &DayCounter::Act365Fixed,
                &DatedAswSpreadOption {
                    expiry: refd.add_days(64),
                    notional: 1_000_000.0,
                    fixed_payer: true,
                    market_spread: f,
                    strike_spread: 0.014,
                    spread_volatility: 0.0,
                    remaining_only,
                },
            )
            .unwrap();
            assert!(zv.npv.is_finite());
            near(zv.npv, zv.annuity * expected_unit, 1e-11);
        }
    }

    // 365d expiry (2025-05-15, on first float payment date): legacy includes settled first coupon,
    // while `remaining_only = true` excludes it.
    let legacy_1y = price_dated_asw_spread_option(
        &flt_leg,
        &disc,
        &DayCounter::Act365Fixed,
        &DatedAswSpreadOption {
            expiry: refd.add_days(365),
            notional: 1_000_000.0,
            fixed_payer: true,
            market_spread: 0.017,
            strike_spread: 0.014,
            spread_volatility: 0.003,
            remaining_only: false,
        },
    )
    .unwrap();
    near(legacy_1y.npv, 10_020.104_941_532_705, 1e-8);

    let phys_1y = price_dated_asw_spread_option(
        &flt_leg,
        &disc,
        &DayCounter::Act365Fixed,
        &DatedAswSpreadOption {
            expiry: refd.add_days(365),
            notional: 1_000_000.0,
            fixed_payer: true,
            market_spread: 0.017,
            strike_spread: 0.014,
            spread_volatility: 0.003,
            remaining_only: true,
        },
    )
    .unwrap();
    assert!(phys_1y.unit_annuity < legacy_1y.unit_annuity - 0.2);
    near(
        phys_1y.npv / phys_1y.unit_annuity,
        legacy_1y.npv / legacy_1y.unit_annuity,
        1e-11,
    );

    // Dual AD check on spread option wrt market_spread and spread_volatility.
    let f_dual = Dual::<2>::variable(0.017, 0);
    let v_dual = Dual::<2>::variable(0.003, 1);
    let disc_dual = IsdaDiscount::Flat(FlatForwardCurve::new(refd, Dual::from_value(0.045)));
    let opt_dual = price_dated_asw_spread_option(
        &flt_leg,
        &disc_dual,
        &DayCounter::Act365Fixed,
        &DatedAswSpreadOption {
            expiry: refd.add_days(64),
            notional: 1_000_000.0,
            fixed_payer: true,
            market_spread: f_dual,
            strike_spread: Dual::from_value(0.014),
            spread_volatility: v_dual,
            remaining_only: true,
        },
    )
    .unwrap();
    assert!(opt_dual.npv.d[0] > 0.0 && opt_dual.npv.d[1] > 0.0);

    // DiscountCurve variant check via YieldTermStructure trait on IsdaDiscount::LogLinear.
    let log_lin = IsdaDiscount::LogLinear(
        DiscountCurve::try_new(
            refd,
            vec![1.0, 5.0],
            vec![(-0.045f64).exp(), (-0.225f64).exp()],
        )
        .unwrap(),
    );
    let opt_ll = price_dated_asw_spread_option(
        &flt_leg,
        &log_lin,
        &DayCounter::Act365Fixed,
        &DatedAswSpreadOption {
            expiry: refd.add_days(64),
            notional: 1_000_000.0,
            fixed_payer: true,
            market_spread: 0.017,
            strike_spread: 0.014,
            spread_volatility: 0.003,
            remaining_only: true,
        },
    )
    .unwrap();
    near(opt_ll.npv, 9_260.400_070_400_388, 1e-8);

    // Non-Act365Fixed discount_clock (Act360) must govern expiry_time rather than hardcoded Act365Fixed.
    let opt_360 = price_dated_asw_spread_option(
        &flt_leg,
        &disc,
        &DayCounter::Act360,
        &DatedAswSpreadOption {
            expiry: refd.add_days(64),
            notional: 1_000_000.0,
            fixed_payer: true,
            market_spread: 0.017,
            strike_spread: 0.014,
            spread_volatility: 0.003,
            remaining_only: true,
        },
    )
    .unwrap();
    near(opt_360.expiry_time, 64.0 / 360.0, 1e-15);

    // TapeScope rollback on error in price_dated_asw_spread_option.
    let guard = ql_ad::TapeScope::guard_with_capacity(4_096);
    let f_tv = ql_ad::TapeScope::with_active(|t| t.input(0.017));
    let disc_tv = IsdaDiscount::Flat(FlatForwardCurve::new(refd, ql_ad::TapeVar::from_f64(0.045)));
    let before = ql_ad::TapeScope::with_active(|t| t.len());
    assert!(
        price_dated_asw_spread_option(
            &flt_leg,
            &disc_tv,
            &DayCounter::Act365Fixed,
            &DatedAswSpreadOption {
                expiry: refd.add_days(2000),
                notional: 1_000_000.0,
                fixed_payer: true,
                market_spread: f_tv,
                strike_spread: ql_ad::TapeVar::from_f64(0.014),
                spread_volatility: ql_ad::TapeVar::from_f64(0.003),
                remaining_only: true,
            },
        )
        .is_err()
    );
    assert_eq!(ql_ad::TapeScope::with_active(|t| t.len()), before);
    let _ = guard.stop();
}

#[test]
fn normal_spread_option_tail_survives_in_currency_with_its_delta_and_gamma() {
    let d = ref_date();
    let expiry = d.add_days(365);
    let (_, leg) = resolve_asw_floating_leg(
        &build_sched(expiry, expiry.add_days(365), 3),
        ibor_3m(),
        Period::Months(3),
        DayCounter::Act360,
        IborCouponConvention::default(),
        None,
    )
    .unwrap();
    type J = Dual2<1>;
    let z = J::from_value;
    let disc = FlatForwardCurve::new(d, z(0.));
    for payer in [true, false] {
        let v = price_dated_asw_spread_option(
            &leg,
            &disc,
            &DayCounter::Act365Fixed,
            &DatedAswSpreadOption {
                expiry,
                notional: 1e300,
                fixed_payer: payer,
                market_spread: J::variable(0., 0),
                strike_spread: z(if payer { 0.04 } else { -0.04 }),
                spread_volatility: z(0.001),
                remaining_only: true,
            },
        )
        .unwrap();
        // 100-digit Bachelier values at 40 standard deviations.
        let p = v.npv / v.unit_annuity;
        near(p.val / 9.128344722912973e-55, 1., 2e-13);
        near(
            p.d1[0] / 3.65589354091503e-50,
            if payer { 1. } else { -1. },
            2e-13,
        );
        near(p.d2[0][0] / 1.4632702508383032e-45, 1., 2e-13);
    }
}

#[test]
fn fixed_atm_asw_spread_has_right_vega_on_the_reverse_tape() {
    use ql_ad::{TapeScope, TapeVar};
    let d = ref_date();
    let expiry = d.add_days(365);
    let (_, leg) = resolve_asw_floating_leg(
        &build_sched(expiry, expiry.add_days(365), 3),
        ibor_3m(),
        Period::Months(3),
        DayCounter::Act360,
        IborCouponConvention::default(),
        None,
    )
    .unwrap();
    let guard = TapeScope::guard();
    let [f, k, v] = TapeScope::with_active(|t| [t.input(0.02), t.input(0.02), t.input(0.)]);
    let disc = FlatForwardCurve::new(d, TapeVar::zero());
    let price = |strike| {
        price_dated_asw_spread_option(
            &leg,
            &disc,
            &DayCounter::Act365Fixed,
            &DatedAswSpreadOption {
                expiry,
                notional: 1.,
                fixed_payer: true,
                market_spread: f,
                strike_spread: strike,
                spread_volatility: v,
                remaining_only: true,
            },
        )
        .unwrap()
    };
    let (fixed, independent) = (price(f), price(k));
    let tape = guard.stop().unwrap();
    let moving = tape.gradient_from(independent.npv);
    assert_eq!(moving.gradient(v), 0.);
    assert_eq!(moving.gradient(f), fixed.annuity.val());
    near(
        tape.gradient_from(fixed.npv).gradient(v),
        fixed.annuity.val() / std::f64::consts::TAU.sqrt(),
        1e-13,
    );
}
