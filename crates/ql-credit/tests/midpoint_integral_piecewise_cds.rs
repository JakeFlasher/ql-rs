#![allow(clippy::excessive_precision)]

use ql_ad::{ArenaTape, Dual, Dual2, Real, TapeScope};
use ql_credit::{
    AffineCdsConvention, AffineCondition, AffineTail, CdsBootstrapEngine, CdsSide, CirIntensity,
    CreditError, DatedAffineSurvival, DatedCds, DatedCdsHelper, DatedCdsHelperQuote,
    DatedCdsPricingSpec, DefaultCurveTarget, DefaultProbabilityTermStructure, IntegralCdsEngine,
    IsdaDiscount, MidPointCdsEngine, PiecewiseDefaultCurve, SurvivalProbabilityCurve,
    dated_discount_curve_from_dates, price_dated_affine_cds, price_dated_isda_cds,
    price_dated_isda_cds_on_piecewise,
};
use ql_curves::{FlatForwardCurve, YieldTermStructure};
use ql_time::{
    BitsetCalendar, BusinessDayConvention, Date, DateGenerationRule, DayCounter, Period,
    ScheduleBuilder, Thirty360Convention, cds_maturity,
};
use std::sync::Arc;

fn assert_close(got: f64, want: f64, tol: f64, ctx: &str) {
    assert!(
        (got - want).abs() <= tol,
        "{ctx}: got {got:.16e}, want {want:.16e}, diff {:.3e} > tol {tol:.3e}",
        (got - want).abs()
    );
}

#[test]
fn midpoint_and_integral_match_quantlib_156c70ecb_cached_and_settlement_cases() {
    let today = Date::from_ymd(2006, 6, 9).unwrap();
    let cal = Arc::new(BitsetCalendar::target());
    let bdc = BusinessDayConvention::ModifiedFollowing;

    let issue_date = cal
        .try_advance(today, Period::Years(-1), bdc, false)
        .unwrap();
    let maturity = cal
        .try_advance(issue_date, Period::Years(10), bdc, false)
        .unwrap();
    let schedule = ScheduleBuilder::new(issue_date, maturity, Period::Months(6), cal.clone())
        .convention(bdc)
        .termination_convention(bdc)
        .rule(DateGenerationRule::Forward)
        .end_of_month(false)
        .try_build()
        .unwrap();

    let trade_date = issue_date.add_days(-1);
    let cash_settlement = cal
        .try_advance(trade_date, Period::Days(3), bdc, false)
        .unwrap();
    let cds = DatedCds::try_new_with_day_counters(
        &schedule,
        &cal,
        bdc,
        trade_date,
        issue_date,
        cash_settlement,
        true,
        DayCounter::Act360,
        None,
        Some(Period::Months(6)),
    )
    .unwrap();

    let disc = FlatForwardCurve::with_day_counter(today, 0.06, DayCounter::Act360);
    let credit = SurvivalProbabilityCurve::new(today, vec![20.0], vec![0.01234]);
    let spec = DatedCdsPricingSpec::standard(today, CdsSide::Seller, 10_000.0, 0.0120, 0.4);

    // Exact compiled C++ QuantLib 156c70ecb oracle values:
    let mid = MidPointCdsEngine::new()
        .price(
            &cds,
            &spec,
            &disc,
            &DayCounter::Act360,
            &credit,
            &DayCounter::Act360,
        )
        .unwrap();
    assert_close(mid.npv, 295.01533975642167, 1e-11, "MidPoint NPV");
    assert_close(
        mid.default_leg_npv,
        -494.75897857206098,
        1e-11,
        "MidPoint defaultLegNPV",
    );
    assert_close(
        mid.coupon_leg_npv,
        789.77431832848265,
        1e-11,
        "MidPoint couponLegNPV",
    );
    assert_close(
        mid.fair_spread.unwrap(),
        0.0075174737960969906,
        1e-14,
        "MidPoint fairSpread",
    );
    assert_close(
        mid.coupon_leg_bps.unwrap(),
        6.5814526527373554,
        1e-13,
        "MidPoint couponLegBPS",
    );
    assert!(mid.fair_upfront.is_none());

    let int_1d = IntegralCdsEngine::new(Period::Days(1))
        .price(
            &cds,
            &spec,
            &disc,
            &DayCounter::Act360,
            &credit,
            &DayCounter::Act360,
        )
        .unwrap();
    assert_close(int_1d.npv, 295.04978870917131, 1e-11, "Integral 1D NPV");
    assert_close(
        int_1d.default_leg_npv,
        -494.72824919388466,
        1e-11,
        "Integral 1D defaultLegNPV",
    );
    assert_close(
        int_1d.coupon_leg_npv,
        789.77803790305597,
        1e-11,
        "Integral 1D couponLegNPV",
    );
    assert_close(
        int_1d.fair_spread.unwrap(),
        0.0075169714849114885,
        1e-14,
        "Integral 1D fairSpread",
    );

    let int_1w = IntegralCdsEngine::new(Period::Weeks(1))
        .price(
            &cds,
            &spec,
            &disc,
            &DayCounter::Act360,
            &credit,
            &DayCounter::Act360,
        )
        .unwrap();
    assert_close(int_1w.npv, 295.3773939431764, 1e-11, "Integral 1W NPV");
    assert_close(
        int_1w.fair_spread.unwrap(),
        0.0075124538074156965,
        1e-14,
        "Integral 1W fairSpread",
    );

    // Buyer with upfront, settles_accrual = false, pays_at_default_time = false:
    let cds_end = DatedCds::try_new_with_day_counters(
        &schedule,
        &cal,
        bdc,
        trade_date,
        issue_date,
        today.add_days(3),
        true,
        DayCounter::Act360,
        None,
        Some(Period::Months(6)),
    )
    .unwrap();
    let spec_end = DatedCdsPricingSpec::standard(today, CdsSide::Buyer, 10_000.0, 0.0120, 0.4)
        .with_upfront(0.005)
        .with_accrual_settlement(false)
        .with_payment_timing(false);
    for (name, res) in [
        (
            "MidPoint end-pay",
            MidPointCdsEngine::new()
                .price(
                    &cds_end,
                    &spec_end,
                    &disc,
                    &DayCounter::Act360,
                    &credit,
                    &DayCounter::Act360,
                )
                .unwrap(),
        ),
        (
            "Integral 1D end-pay",
            IntegralCdsEngine::new(Period::Days(1))
                .price(
                    &cds_end,
                    &spec_end,
                    &disc,
                    &DayCounter::Act360,
                    &credit,
                    &DayCounter::Act360,
                )
                .unwrap(),
        ),
    ] {
        assert_close(res.npv, -349.97548127325797, 1e-11, name);
        assert_close(res.default_leg_npv, 487.26910094436255, 1e-11, name);
        assert_close(res.coupon_leg_npv, -787.26957596866202, 1e-11, name);
        assert_close(res.upfront_npv, -49.975006248958472, 1e-12, name);
        assert_close(
            res.fair_upfront.unwrap(),
            -0.030015051276812175,
            1e-14,
            name,
        );
    }
}

#[test]
fn cached_market_value_mixed_day_counters_matches_quantlib() {
    let eval_date = Date::from_ymd(2006, 6, 9).unwrap();
    let cal = Arc::new(BitsetCalendar::us_government_bond());
    let bdc = BusinessDayConvention::ModifiedFollowing;

    let tenors = [
        Period::Weeks(1),
        Period::Months(1),
        Period::Months(2),
        Period::Months(3),
        Period::Months(6),
        Period::Months(12),
        Period::Years(2),
        Period::Years(3),
        Period::Years(4),
        Period::Years(5),
        Period::Years(6),
        Period::Years(7),
        Period::Years(8),
        Period::Years(9),
        Period::Years(10),
        Period::Years(15),
    ];
    let mut disc_dates = vec![eval_date];
    for p in tenors {
        disc_dates.push(cal.try_advance(eval_date, p, bdc, false).unwrap());
    }
    let dfs = [
        1.0,
        0.9990151375768731,
        0.99570502636871183,
        0.99118260474528685,
        0.98661167950906203,
        0.9732592953359388,
        0.94724424481038083,
        0.89844996737120875,
        0.85216647839921411,
        0.80775477692556874,
        0.76517289234200347,
        0.72401019553182933,
        0.68503909569219212,
        0.64797499814013748,
        0.61263171936255534,
        0.5791942350748791,
        0.43518868769953606,
    ];
    let disc = dated_discount_curve_from_dates(&disc_dates, &dfs, &DayCounter::Act360).unwrap();

    let credit_dc = DayCounter::Thirty360(Thirty360Convention::BondBasis);
    let credit_tenors = [
        Period::Months(6),
        Period::Years(1),
        Period::Years(2),
        Period::Years(3),
        Period::Years(4),
        Period::Years(5),
        Period::Years(7),
        Period::Years(10),
    ];
    let def_probs = [
        0.0000, 0.0047, 0.0093, 0.0286, 0.0619, 0.0953, 0.1508, 0.2288, 0.3666,
    ];
    let mut credit_dates = vec![eval_date];
    for p in credit_tenors {
        credit_dates.push(cal.try_advance(eval_date, p, bdc, false).unwrap());
    }
    let mut hazards = Vec::new();
    for i in 1..credit_dates.len() {
        let t1 = credit_dc.year_fraction(credit_dates[0], credit_dates[i - 1], None, None);
        let t2 = credit_dc.year_fraction(credit_dates[0], credit_dates[i], None, None);
        let s1 = 1.0 - def_probs[i - 1];
        let s2 = 1.0 - def_probs[i];
        hazards.push((s1 / s2).ln() / (t2 - t1));
    }
    let credit = PiecewiseDefaultCurve::try_new(
        eval_date,
        credit_dc.clone(),
        DefaultCurveTarget::BackwardFlatHazard,
        credit_dates[1..].to_vec(),
        hazards,
    )
    .unwrap();

    let issue_date = Date::from_ymd(2006, 3, 20).unwrap();
    let maturity = Date::from_ymd(2013, 6, 20).unwrap();
    let sched = ScheduleBuilder::new(issue_date, maturity, Period::Months(6), cal.clone())
        .convention(bdc)
        .termination_convention(bdc)
        .rule(DateGenerationRule::Forward)
        .end_of_month(false)
        .try_build()
        .unwrap();
    let trade = issue_date.add_days(-1);
    let cash = cal.try_advance(trade, Period::Days(3), bdc, false).unwrap();
    let cds = DatedCds::try_new_with_day_counters(
        &sched,
        &cal,
        bdc,
        trade,
        issue_date,
        cash,
        true,
        DayCounter::Act360,
        None,
        Some(Period::Months(6)),
    )
    .unwrap();

    let spec = DatedCdsPricingSpec::standard(eval_date, CdsSide::Seller, 100.0, 0.0224, 0.25);
    let res = MidPointCdsEngine::new()
        .price(&cds, &spec, &disc, &DayCounter::Act360, &credit, &credit_dc)
        .unwrap();
    assert_close(res.npv, -1.364048777, 1e-9, "cached market NPV");
    assert_close(
        res.fair_spread.unwrap(),
        0.0248429452,
        1e-9,
        "cached market fairSpread",
    );
}

#[test]
fn forward_starting_protection_pr3076_matches_quantlib_oracle_to_1e12() {
    let today = Date::from_ymd(2026, 10, 30).unwrap();
    let dc = DayCounter::Act365Fixed;
    let cal = Arc::new(BitsetCalendar::weekend_only());
    let bdc = BusinessDayConvention::Following;
    let maturity = cds_maturity(today, Period::Years(5), DateGenerationRule::Cds2015)
        .unwrap()
        .unwrap();
    let schedule = ScheduleBuilder::new(today, maturity, Period::Months(3), cal.clone())
        .convention(bdc)
        .termination_convention(BusinessDayConvention::Unadjusted)
        .rule(DateGenerationRule::Cds2015)
        .end_of_month(false)
        .try_build()
        .unwrap();

    let disc = FlatForwardCurve::new(today, 0.03);
    let credit = SurvivalProbabilityCurve::new(today, vec![10.0], vec![0.02]);
    let isda_disc = IsdaDiscount::Flat(disc.clone());

    // Exact compiled C++ QuantLib 156c70ecb (#3076) reference tuples:
    // (fwd_period, mid_npv, mid_def, mid_cpn, mid_rebate, mid_fair, int_npv, int_def, int_cpn, isda_npv)
    let cases = [
        (
            Period::Days(45),
            83.914295576615473,
            529.40332879496884,
            -469.00717715242376,
            23.518143934070391,
            0.011883644474262187,
            83.869727461803336,
            529.374334639832,
            -469.02275111209906,
            84.191336109723522,
        ),
        (
            Period::Years(1),
            67.886928154952045,
            427.099361285437,
            -370.26109645035228,
            11.048663319867334,
            0.011889882473257597,
            67.854400095826009,
            427.07817209879971,
            -370.27243532284103,
            68.163226535509693,
        ),
        (
            Period::Years(2),
            50.405456308908526,
            315.45939865306474,
            -275.7760683146027,
            10.722125970446486,
            0.011901705587289858,
            50.382576273827056,
            315.44448401628773,
            -275.78403371290716,
            50.676727928555636,
        ),
    ];

    for (fwd, mid_npv, mid_def, mid_cpn, mid_reb, mid_fair, int_npv, int_def, int_cpn, isda_npv) in
        cases
    {
        let prot_start = today.add_period(fwd, false);
        let cash = cal
            .try_advance(prot_start, Period::Days(3), bdc, false)
            .unwrap();
        let cds = DatedCds::try_new_with_day_counters(
            &schedule,
            &cal,
            bdc,
            prot_start,
            prot_start,
            cash,
            true,
            DayCounter::Act360,
            Some(DayCounter::Act360IncludeLast),
            Some(Period::Months(3)),
        )
        .unwrap();

        let spec = DatedCdsPricingSpec::standard(today, CdsSide::Buyer, 10_000.0, 0.01, 0.4);
        let mid = MidPointCdsEngine::new()
            .price(&cds, &spec, &disc, &dc, &credit, &dc)
            .unwrap();
        assert_close(mid.npv, mid_npv, 1e-11, "PR3076 MidPoint NPV");
        assert_close(mid.default_leg_npv, mid_def, 1e-11, "PR3076 MidPoint def");
        assert_close(mid.coupon_leg_npv, mid_cpn, 1e-11, "PR3076 MidPoint cpn");
        assert_close(
            mid.accrual_rebate_npv,
            mid_reb,
            1e-12,
            "PR3076 MidPoint rebate",
        );
        assert_close(
            mid.fair_spread.unwrap(),
            mid_fair,
            1e-14,
            "PR3076 MidPoint fairSpread",
        );

        let int_res = IntegralCdsEngine::new(Period::Days(1))
            .price(&cds, &spec, &disc, &dc, &credit, &dc)
            .unwrap();
        assert_close(int_res.npv, int_npv, 1e-11, "PR3076 Integral NPV");
        assert_close(
            int_res.default_leg_npv,
            int_def,
            1e-11,
            "PR3076 Integral def",
        );
        assert_close(
            int_res.coupon_leg_npv,
            int_cpn,
            1e-11,
            "PR3076 Integral cpn",
        );

        let isda_res = price_dated_isda_cds(
            &cds,
            CdsSide::Buyer,
            10_000.0,
            0.01,
            0.0,
            0.4,
            &isda_disc,
            &credit,
        )
        .unwrap();
        assert_close(isda_res.npv, isda_npv, 1e-11, "PR3076 ISDA NPV");
    }

    // Edge case from #3076: coupon accrual ends on Saturday June 20 while payment rolls to
    // Monday June 22, and protection_start is Saturday June 20 -> effective_start_date == end_date
    // on that coupon (`effective_start_date >= end_date`), yet payment_date > protection_start, so
    // the survival-discounted coupon STILL accrues while default leg and accrual-on-default are zero!
    let fri = Date::from_ymd(2026, 6, 12).unwrap();
    let sat = Date::from_ymd(2026, 6, 20).unwrap(); // Saturday -> pays Monday June 22
    let mon = Date::from_ymd(2026, 6, 22).unwrap();
    let one_sched = ScheduleBuilder::new(fri, sat, Period::Months(3), cal.clone())
        .convention(bdc)
        .termination_convention(BusinessDayConvention::Unadjusted)
        .try_build()
        .unwrap();
    let edge_cds = DatedCds::try_new_with_day_counters(
        &one_sched,
        &cal,
        bdc,
        fri,
        sat,
        mon,
        false,
        DayCounter::Act360,
        None,
        None,
    )
    .unwrap();
    let edge_spec = DatedCdsPricingSpec::standard(fri, CdsSide::Buyer, 1_000_000.0, 0.01, 0.4);
    let edge_disc = FlatForwardCurve::new(fri, 0.03);
    let edge_cred = SurvivalProbabilityCurve::new(fri, vec![5.0], vec![0.02]);

    for res in [
        MidPointCdsEngine::new()
            .price(&edge_cds, &edge_spec, &edge_disc, &dc, &edge_cred, &dc)
            .unwrap(),
        IntegralCdsEngine::new(Period::Days(1))
            .price(&edge_cds, &edge_spec, &edge_disc, &dc, &edge_cred, &dc)
            .unwrap(),
    ] {
        assert_eq!(res.default_leg_npv, 0.0);
        assert_eq!(res.accrual_on_default_npv, 0.0);
        let t_pay = dc.year_fraction(fri, mon, None, None);
        let expected_cpn = -1_000_000.0
            * 0.01
            * (8.0 / 360.0)
            * edge_disc.discount_factor(t_pay)
            * edge_cred.survival_probability(t_pay);
        assert_close(
            res.scheduled_premium_npv,
            expected_cpn,
            1e-12,
            "edge survival coupon",
        );
        assert_close(
            res.coupon_leg_npv,
            expected_cpn,
            1e-12,
            "edge coupon_leg_npv",
        );
    }
}

#[test]
fn piecewise_default_curve_all_traits_spread_upfront_isda_and_jacobian_match_quantlib() {
    let today = Date::from_ymd(2024, 5, 15).unwrap();
    let cal = Arc::new(BitsetCalendar::target());
    let disc = FlatForwardCurve::with_day_counter(today, 0.06, DayCounter::Act360);
    let dc = DayCounter::Thirty360(Thirty360Convention::BondBasis);

    let spreads = [0.005, 0.006, 0.007, 0.009];
    let tenors = [1, 2, 3, 5];
    let helpers: Vec<DatedCdsHelper<f64>> = spreads
        .iter()
        .zip(tenors)
        .map(|(&s, y)| {
            DatedCdsHelper::spread_cds(
                today,
                s,
                Period::Years(y),
                1,
                cal.clone(),
                Period::Months(3),
                BusinessDayConvention::Following,
                DateGenerationRule::TwentiethImm,
                dc.clone(),
                None,
                0.4,
                true,
                true,
                true,
                CdsBootstrapEngine::MidPoint,
            )
            .unwrap()
        })
        .collect();

    let probe = today.add_days(900);
    let t_probe = dc.year_fraction(today, probe, None, None);
    assert_close(t_probe, 2.4611111111111112, 1e-15, "probe time");

    // Exact compiled C++ QuantLib 156c70ecb survival probabilities at t_probe across all 5 traits:
    let expected_surv = [
        (DefaultCurveTarget::LogLinearSurvival, 0.97378521242382632),
        (
            DefaultCurveTarget::LinearDefaultDensity,
            0.97370213285761986,
        ),
        (
            DefaultCurveTarget::BackwardFlatDefaultDensity,
            0.97380990476990759,
        ),
        (DefaultCurveTarget::BackwardFlatHazard, 0.97378521242381844),
        (DefaultCurveTarget::LinearHazard, 0.97370370107691784),
    ];

    for (target, want_s) in expected_surv {
        let cal_res = PiecewiseDefaultCurve::bootstrap_with_jacobian(
            today,
            today,
            dc.clone(),
            target,
            &helpers,
            &disc,
            &DayCounter::Act360,
        )
        .unwrap();
        assert_close(
            cal_res.curve.survival_probability(t_probe),
            want_s,
            1e-12,
            "PiecewiseDefaultCurve survival oracle",
        );

        // Exact repricing of every benchmark helper to < 1e-14:
        for (i, &q) in spreads.iter().enumerate() {
            assert_close(cal_res.implied_quotes[i], q, 1e-14, "spread repricing");
            let spec = DatedCdsPricingSpec::standard(today, CdsSide::Buyer, 1.0, q, 0.4);
            let reprice = MidPointCdsEngine::new()
                .price(
                    &helpers[i].cds,
                    &spec,
                    &disc,
                    &DayCounter::Act360,
                    &cal_res.curve,
                    &dc,
                )
                .unwrap();
            assert_close(reprice.npv, 0.0, 1e-14, "helper zero NPV");
        }

        // J * invJ == I to < 1e-13
        let prod = &cal_res.jacobian * &cal_res.inverse_jacobian;
        for r in 0..4 {
            for c in 0..4 {
                let want = if r == c { 1.0 } else { 0.0 };
                assert_close(prod[(r, c)], want, 1e-13, "J * invJ == I");
            }
        }

        if target == DefaultCurveTarget::LogLinearSurvival {
            let want_row3 = [
                0.1362985868723674,
                0.26734702276401479,
                0.62018560698669467,
                -8.8791875209745452,
            ];
            for (k, &w) in want_row3.iter().enumerate() {
                assert_close(
                    cal_res.inverse_jacobian[(3, k)],
                    w,
                    1e-7,
                    "LogLinearSurvival inverseJacobian row 3 vs QuantLib",
                );
            }
        }
    }

    // Upfront bootstrap across LogLinearSurvival & LinearHazard vs C++ QuantLib 156c70ecb:
    let upfronts = [0.01, 0.02, 0.04, 0.06];
    let u_tenors = [2, 3, 5, 7];
    let u_helpers: Vec<DatedCdsHelper<f64>> = upfronts
        .iter()
        .zip(u_tenors)
        .map(|(&u, y)| {
            DatedCdsHelper::upfront_cds(
                today,
                u,
                0.05,
                Period::Years(y),
                1,
                3,
                cal.clone(),
                Period::Months(3),
                BusinessDayConvention::ModifiedFollowing,
                DateGenerationRule::Cds,
                DayCounter::Act360,
                Some(DayCounter::Act360IncludeLast),
                0.4,
                true,
                true,
                true,
                CdsBootstrapEngine::MidPoint,
            )
            .unwrap()
        })
        .collect();

    for (target, want_s) in [
        (DefaultCurveTarget::LogLinearSurvival, 0.79060251201136789),
        (DefaultCurveTarget::LinearHazard, 0.79342503662057651),
    ] {
        let curve = PiecewiseDefaultCurve::bootstrap(
            today,
            today,
            dc.clone(),
            target,
            &u_helpers,
            &disc,
            &DayCounter::Act360,
        )
        .unwrap();
        assert_close(
            curve.survival_probability(t_probe),
            want_s,
            1e-12,
            "Upfront PiecewiseDefaultCurve survival oracle",
        );
        for (i, &u_q) in upfronts.iter().enumerate() {
            let spec = DatedCdsPricingSpec::standard(today, CdsSide::Buyer, 1.0, 0.05, 0.4)
                .with_upfront(u_q);
            let v = MidPointCdsEngine::new()
                .with_include_todays_cash_flows(Some(true))
                .price(
                    &u_helpers[i].cds,
                    &spec,
                    &disc,
                    &DayCounter::Act360,
                    &curve,
                    &dc,
                )
                .unwrap();
            assert_close(v.fair_upfront.unwrap(), u_q, 1e-13, "upfront repricing");
            assert_close(v.npv, 0.0, 1e-13, "upfront helper zero NPV");
        }
    }

    // Integral & ISDA bootstrap engines reprice all mixed spread + upfront helpers cleanly:
    let wk_cal = Arc::new(BitsetCalendar::weekend_only());
    let isda_disc_f64 = IsdaDiscount::Flat(FlatForwardCurve::new(today, 0.03));
    let isda_helpers = vec![
        DatedCdsHelper::upfront_cds(
            today,
            -0.008,
            0.01,
            Period::Years(1),
            0,
            3,
            wk_cal.clone(),
            Period::Months(3),
            BusinessDayConvention::Following,
            DateGenerationRule::Cds2015,
            DayCounter::Act360,
            Some(DayCounter::Act360IncludeLast),
            0.4,
            true,
            true,
            true,
            CdsBootstrapEngine::Isda,
        )
        .unwrap(),
        DatedCdsHelper::spread_cds(
            today,
            0.014,
            Period::Years(3),
            0,
            wk_cal.clone(),
            Period::Months(3),
            BusinessDayConvention::Following,
            DateGenerationRule::Cds2015,
            DayCounter::Act360,
            Some(DayCounter::Act360IncludeLast),
            0.4,
            true,
            true,
            true,
            CdsBootstrapEngine::Isda,
        )
        .unwrap(),
    ];
    let isda_curve = PiecewiseDefaultCurve::bootstrap(
        today,
        today,
        DayCounter::Act365Fixed,
        DefaultCurveTarget::LogLinearSurvival,
        &isda_helpers,
        &isda_disc_f64,
        &DayCounter::Act365Fixed,
    )
    .unwrap();
    let v0 = price_dated_isda_cds_on_piecewise(
        &isda_helpers[0].cds,
        CdsSide::Buyer,
        100.0,
        0.01,
        -0.008,
        0.4,
        &isda_disc_f64,
        &isda_curve,
        true,
    )
    .unwrap();
    assert_close(
        v0.fair_upfront.unwrap(),
        -0.008,
        1e-13,
        "ISDA upfront helper",
    );
    let v1 = price_dated_isda_cds_on_piecewise(
        &isda_helpers[1].cds,
        CdsSide::Buyer,
        100.0,
        0.014,
        0.0,
        0.4,
        &isda_disc_f64,
        &isda_curve,
        false,
    )
    .unwrap();
    assert_close(v1.fair_spread.unwrap(), 0.014, 1e-13, "ISDA spread helper");
}

#[test]
fn dual_dual2_and_tapevar_ift_quote_cs01_and_gamma_match_central_fd() {
    let today = Date::from_ymd(2025, 4, 10).unwrap();
    let cal = Arc::new(BitsetCalendar::weekend_only());
    let dc = DayCounter::Act365Fixed;
    let base_quotes = [0.0080, 0.0115, 0.0155];
    let tenors = [Period::Years(1), Period::Years(3), Period::Years(5)];

    let build_helpers = |qs: [f64; 3]| -> Vec<DatedCdsHelper<f64>> {
        qs.into_iter()
            .zip(tenors)
            .map(|(q, ten)| {
                DatedCdsHelper::spread_cds(
                    today,
                    q,
                    ten,
                    0,
                    cal.clone(),
                    Period::Months(3),
                    BusinessDayConvention::Following,
                    DateGenerationRule::Cds2015,
                    DayCounter::Act360,
                    Some(DayCounter::Act360IncludeLast),
                    0.4,
                    true,
                    true,
                    true,
                    CdsBootstrapEngine::MidPoint,
                )
                .unwrap()
            })
            .collect()
    };

    let base_helpers = build_helpers(base_quotes);
    // Off-pillar 4Y CDS trade for CS01 and quote-Gamma testing:
    let trade_cds = DatedCdsHelper::spread_cds(
        today,
        0.01,
        Period::Years(4),
        0,
        cal.clone(),
        Period::Months(3),
        BusinessDayConvention::Following,
        DateGenerationRule::Cds2015,
        DayCounter::Act360,
        Some(DayCounter::Act360IncludeLast),
        0.4,
        true,
        true,
        true,
        CdsBootstrapEngine::MidPoint,
    )
    .unwrap()
    .cds;

    for target in [
        DefaultCurveTarget::LogLinearSurvival,
        DefaultCurveTarget::LinearDefaultDensity,
        DefaultCurveTarget::BackwardFlatHazard,
        DefaultCurveTarget::LinearHazard,
    ] {
        // 1. Dual2<3>: exact analytical d(S)/dq, CS01, and full 3x3 quote Hessian (Gamma)!
        let d2_helpers: Vec<DatedCdsHelper<Dual2<3>>> = base_helpers
            .iter()
            .enumerate()
            .map(|(idx, h)| {
                DatedCdsHelper::new(
                    h.cds.clone(),
                    DatedCdsHelperQuote::ParSpread(Dual2::variable(base_quotes[idx], idx)),
                    Dual2::from_value(0.4),
                    h.engine,
                )
            })
            .collect();
        let disc_d2 = FlatForwardCurve::new(today, Dual2::<3>::from_value(0.03));
        let curve_d2 = PiecewiseDefaultCurve::bootstrap(
            today,
            today,
            dc.clone(),
            target,
            &d2_helpers,
            &disc_d2,
            &dc,
        )
        .unwrap();
        let surv_d2 = curve_d2.survival_probability(2.25);

        let spec_d2 = DatedCdsPricingSpec::standard(
            today,
            CdsSide::Buyer,
            1_000_000.0,
            Dual2::from_value(0.01),
            Dual2::from_value(0.4),
        );
        let trade_d2 = MidPointCdsEngine::new()
            .price(&trade_cds, &spec_d2, &disc_d2, &dc, &curve_d2, &dc)
            .unwrap();

        // 2. TapeVar<f64> reverse-mode verification + clean tape.clear() before drop!
        let guard = TapeScope::guard_with_capacity(4096);
        let q_vars: Vec<_> = base_quotes
            .iter()
            .map(|&q| TapeScope::with_active(|t| t.input(q)))
            .collect();
        let tv_helpers: Vec<_> = base_helpers
            .iter()
            .enumerate()
            .map(|(idx, h)| {
                DatedCdsHelper::new(
                    h.cds.clone(),
                    DatedCdsHelperQuote::ParSpread(q_vars[idx]),
                    ql_ad::TapeVar::from_f64(0.4),
                    h.engine,
                )
            })
            .collect();
        let disc_tv = FlatForwardCurve::new(today, ql_ad::TapeVar::from_f64(0.03));
        let curve_tv = PiecewiseDefaultCurve::bootstrap(
            today,
            today,
            dc.clone(),
            target,
            &tv_helpers,
            &disc_tv,
            &dc,
        )
        .unwrap();
        let spec_tv = DatedCdsPricingSpec::standard(
            today,
            CdsSide::Buyer,
            1_000_000.0,
            ql_ad::TapeVar::from_f64(0.01),
            ql_ad::TapeVar::from_f64(0.4),
        );
        let trade_tv = MidPointCdsEngine::new()
            .price(&trade_cds, &spec_tv, &disc_tv, &dc, &curve_tv, &dc)
            .unwrap();
        let adj = TapeScope::gradient_from(trade_tv.npv);
        let tv_grad: Vec<f64> = q_vars.iter().map(|&v| adj.gradient(v)).collect();
        let mut stopped: ArenaTape<f64> = guard.stop().expect("tape");
        stopped.clear();
        drop(stopped);

        // 3. Central finite differences for 1st & 2nd derivatives:
        let disc_f64 = FlatForwardCurve::new(today, 0.03);
        let price_for_quotes = |qs: [f64; 3]| -> (f64, f64) {
            let hs = build_helpers(qs);
            let c = PiecewiseDefaultCurve::bootstrap(
                today,
                today,
                dc.clone(),
                target,
                &hs,
                &disc_f64,
                &dc,
            )
            .unwrap();
            let s = c.survival_probability(2.25);
            let sp = DatedCdsPricingSpec::standard(today, CdsSide::Buyer, 1_000_000.0, 0.01, 0.4);
            let npv = MidPointCdsEngine::new()
                .price(&trade_cds, &sp, &disc_f64, &dc, &c, &dc)
                .unwrap()
                .npv;
            (s, npv)
        };

        let (_, npv0) = price_for_quotes(base_quotes);
        let h_fd = 5e-5;
        for i in 0..3 {
            let mut q_up = base_quotes;
            let mut q_dn = base_quotes;
            let mut q_up2 = base_quotes;
            let mut q_dn2 = base_quotes;
            q_up[i] += h_fd;
            q_dn[i] -= h_fd;
            q_up2[i] += 2.0 * h_fd;
            q_dn2[i] -= 2.0 * h_fd;
            let (s_up, npv_up) = price_for_quotes(q_up);
            let (s_dn, npv_dn) = price_for_quotes(q_dn);
            let (s_up2, npv_up2) = price_for_quotes(q_up2);
            let (s_dn2, npv_dn2) = price_for_quotes(q_dn2);
            let ds_fd = (-s_up2 + 8.0 * s_up - 8.0 * s_dn + s_dn2) / (12.0 * h_fd);
            let dnpv_fd = (-npv_up2 + 8.0 * npv_up - 8.0 * npv_dn + npv_dn2) / (12.0 * h_fd);
            let d2npv_ii_fd = (-npv_up2 + 16.0 * npv_up - 30.0 * npv0 + 16.0 * npv_dn - npv_dn2)
                / (12.0 * h_fd * h_fd);

            assert_close(surv_d2.d1[i], ds_fd, 1e-10, "d(survival)/dq_i");
            assert_close(trade_d2.npv.d1[i], dnpv_fd, 1e-4, "CS01 Dual2 vs FD");
            assert_close(
                tv_grad[i],
                trade_d2.npv.d1[i],
                1e-8,
                "CS01 TapeVar vs Dual2",
            );
            assert_close(
                trade_d2.npv.d2[i][i],
                d2npv_ii_fd,
                5e-6 * d2npv_ii_fd.abs().max(1.0),
                "quote Gamma diagonal Dual2 vs FD",
            );

            for j in (i + 1)..3 {
                let mut q_pp = base_quotes;
                let mut q_pm = base_quotes;
                let mut q_mp = base_quotes;
                let mut q_mm = base_quotes;
                q_pp[i] += h_fd;
                q_pp[j] += h_fd;
                q_pm[i] += h_fd;
                q_pm[j] -= h_fd;
                q_mp[i] -= h_fd;
                q_mp[j] += h_fd;
                q_mm[i] -= h_fd;
                q_mm[j] -= h_fd;
                let d2_ij_fd = (price_for_quotes(q_pp).1
                    - price_for_quotes(q_pm).1
                    - price_for_quotes(q_mp).1
                    + price_for_quotes(q_mm).1)
                    / (4.0 * h_fd * h_fd);
                assert_close(
                    trade_d2.npv.d2[i][j],
                    d2_ij_fd,
                    1e-6 * d2_ij_fd.abs().max(1.0),
                    "quote Gamma cross Dual2 vs FD",
                );
            }
        }
    }

    // Verify TapeScope::rollback_on_err leaves active tape clean on invalid input!
    let guard = TapeScope::guard_with_capacity(256);
    let x = TapeScope::with_active(|t| t.input(0.01));
    let ops_before = TapeScope::with_active(|t| t.ops.len());
    let bad_spec = DatedCdsPricingSpec::standard(
        today,
        CdsSide::Buyer,
        1_000_000.0,
        x,
        ql_ad::TapeVar::from_f64(1.5), // invalid recovery > 1
    );
    let disc_tv = FlatForwardCurve::new(today, ql_ad::TapeVar::from_f64(0.03));
    let cred_tv = SurvivalProbabilityCurve::new(today, vec![5.0], vec![x]);
    let err = MidPointCdsEngine::new().price(&trade_cds, &bad_spec, &disc_tv, &dc, &cred_tv, &dc);
    assert_eq!(err, Err(CreditError::InvalidInput));
    let ops_after = TapeScope::with_active(|t| t.ops.len());
    assert_eq!(ops_before, ops_after);
    let mut stopped = guard.stop().expect("tape");
    stopped.clear();
    drop(stopped);
}

#[test]
fn dual_direct_cds_sensitivities_match_analytical_and_fd() {
    let today = Date::from_ymd(2026, 3, 20).unwrap();
    let cal = Arc::new(BitsetCalendar::weekend_only());
    let dc = DayCounter::Act365Fixed;
    let helper = DatedCdsHelper::spread_cds(
        today,
        0.012,
        Period::Years(5),
        0,
        cal,
        Period::Months(3),
        BusinessDayConvention::Following,
        DateGenerationRule::Cds2015,
        DayCounter::Act360,
        Some(DayCounter::Act360IncludeLast),
        0.4,
        true,
        true,
        true,
        CdsBootstrapEngine::MidPoint,
    )
    .unwrap();

    // Dual<2> wrt (rate, hazard)
    let r = Dual::<2>::variable(0.03, 0);
    let h = Dual::<2>::variable(0.02, 1);
    let disc = FlatForwardCurve::new(today, r);
    let cred = SurvivalProbabilityCurve::new(today, vec![10.0], vec![h]);
    let spec = DatedCdsPricingSpec::standard(
        today,
        CdsSide::Buyer,
        1_000_000.0,
        Dual::from_value(0.01),
        Dual::from_value(0.4),
    );
    let int_ad = IntegralCdsEngine::new(Period::Weeks(1))
        .price(&helper.cds, &spec, &disc, &dc, &cred, &dc)
        .unwrap();

    let eps = 1e-6;
    let eval = |rv: f64, hv: f64| {
        let d = FlatForwardCurve::new(today, rv);
        let c = SurvivalProbabilityCurve::new(today, vec![10.0], vec![hv]);
        let s = DatedCdsPricingSpec::standard(today, CdsSide::Buyer, 1_000_000.0, 0.01, 0.4);
        IntegralCdsEngine::new(Period::Weeks(1))
            .price(&helper.cds, &s, &d, &dc, &c, &dc)
            .unwrap()
            .npv
    };
    assert_close(
        int_ad.npv.d[0],
        (eval(0.03 + eps, 0.02) - eval(0.03 - eps, 0.02)) / (2.0 * eps),
        1e-4,
        "Integral dNPV/dr",
    );
    assert_close(
        int_ad.npv.d[1],
        (eval(0.03, 0.02 + eps) - eval(0.03, 0.02 - eps)) / (2.0 * eps),
        1e-4,
        "Integral dNPV/dh",
    );
}

#[test]
fn red_team_default_density_clamping_strict_survival_single_coupon_dc_and_rollback() {
    let today = Date::from_ymd(2026, 3, 20).unwrap();
    let cal = Arc::new(BitsetCalendar::weekend_only());
    let dc = DayCounter::Act365Fixed;
    let p1 = today.add_days(365);
    let p2 = today.add_days(5 * 365);

    // 1. DefaultDensity post-pillar survival clamping to 0.0 + strict (> 0) pillar survival!
    for target in [
        DefaultCurveTarget::BackwardFlatDefaultDensity,
        DefaultCurveTarget::LinearDefaultDensity,
    ] {
        // Exhausting survival at or before last pillar is strictly rejected:
        assert_eq!(
            PiecewiseDefaultCurve::try_new(
                today,
                dc.clone(),
                target,
                vec![p1, p2],
                vec![0.10, 0.45], // cum >= 1.0 by 5Y under both BackwardFlat (1.90) and Linear (1.20)!
            ),
            Err(CreditError::InvalidInput)
        );

        // Valid pillar densities (cum < 1 at 5Y) clamp cleanly to 0.0 past 5Y (e.g. t = 40Y):
        let crv = PiecewiseDefaultCurve::try_new(
            today,
            dc.clone(),
            target,
            vec![p1, p2],
            vec![0.03, 0.04],
        )
        .unwrap();
        assert!(crv.survival_probability(5.0) > 0.0);
        assert_eq!(crv.survival_probability(40.0), 0.0);
        assert_close(
            crv.default_probability(0.0, 40.0),
            1.0,
            1e-15,
            "cum PD -> 1.0",
        );
        assert_eq!(
            crv.survival_probability_at_date(today.add_days(40 * 365))
                .unwrap(),
            0.0
        );
    }

    // 2. LogLinearSurvival strict monotonicity (rejects 1.0 + 5e-15 and non-monotone 5e-15 bumps)!
    assert_eq!(
        PiecewiseDefaultCurve::try_new(
            today,
            dc.clone(),
            DefaultCurveTarget::LogLinearSurvival,
            vec![p1],
            vec![1.0 + 5e-15],
        ),
        Err(CreditError::InvalidInput)
    );
    assert_eq!(
        PiecewiseDefaultCurve::try_new(
            today,
            dc.clone(),
            DefaultCurveTarget::LogLinearSurvival,
            vec![p1, p2],
            vec![0.95, 0.95 * (1.0 + 5e-15)],
        ),
        Err(CreditError::InvalidInput)
    );

    // 3. DatedCds::try_new_with_day_counters single-coupon day counter & Act360IncludeLast ISDA basis!
    let end_1c = today.add_days(90); // June 18, 2026 (Thursday)
    let sched_1c = ScheduleBuilder::new(today, end_1c, Period::Months(3), cal.clone())
        .convention(BusinessDayConvention::Following)
        .termination_convention(BusinessDayConvention::Unadjusted)
        .try_build()
        .unwrap();
    assert_eq!(sched_1c.dates().len(), 2);

    let cds_1c_act360 = DatedCds::try_new_with_day_counters(
        &sched_1c,
        &cal,
        BusinessDayConvention::Following,
        today,
        today,
        today,
        false,
        DayCounter::Act360,
        Some(DayCounter::Act360IncludeLast), // ignored when n_coupons == 1 (matches QuantLib FixedRateLeg!)
        None,
    )
    .unwrap();
    let cds_1c_incl = DatedCds::try_new_with_day_counters(
        &sched_1c,
        &cal,
        BusinessDayConvention::Following,
        today,
        today,
        today,
        false,
        DayCounter::Act360IncludeLast,
        None,
        None,
    )
    .unwrap();
    let cds_1c_unused_last = DatedCds::try_new_with_day_counters(
        &sched_1c,
        &cal,
        BusinessDayConvention::Following,
        today,
        today,
        today,
        false,
        DayCounter::Act360,
        Some(DayCounter::Thirty360(Thirty360Convention::BondBasis)),
        None,
    )
    .unwrap();

    let zero_disc = FlatForwardCurve::new(today, 0.0);
    let zero_cred = SurvivalProbabilityCurve::new(today, vec![5.0], vec![0.0]);
    let unit_spec = DatedCdsPricingSpec::standard(today, CdsSide::Seller, 360.0, 1.0, 0.4);
    let v_act360 = MidPointCdsEngine::new()
        .price(&cds_1c_act360, &unit_spec, &zero_disc, &dc, &zero_cred, &dc)
        .unwrap();
    let v_incl = MidPointCdsEngine::new()
        .price(&cds_1c_incl, &unit_spec, &zero_disc, &dc, &zero_cred, &dc)
        .unwrap();
    assert_close(
        v_act360.coupon_leg_npv,
        90.0,
        1e-12,
        "1-coupon Act360 == 90d",
    );
    assert_close(
        v_incl.coupon_leg_npv,
        91.0,
        1e-12,
        "1-coupon Act360IncludeLast == 91d",
    );

    let isda_zero = IsdaDiscount::Flat(zero_disc);
    assert_close(
        price_dated_isda_cds(
            &cds_1c_incl,
            CdsSide::Seller,
            360.0,
            1.0,
            0.0,
            0.4,
            &isda_zero,
            &zero_cred,
        )
        .unwrap()
        .scheduled_premium,
        91.0,
        1e-12,
        "ISDA 1-coupon Act360IncludeLast basis 360",
    );
    assert_close(
        price_dated_isda_cds(
            &cds_1c_unused_last,
            CdsSide::Seller,
            360.0,
            1.0,
            0.0,
            0.4,
            &isda_zero,
            &zero_cred,
        )
        .unwrap()
        .scheduled_premium,
        90.0,
        1e-12,
        "ISDA 1-coupon ignores unused last_period_day_counter",
    );

    // 4. TapeScope::rollback_on_err on direct <T: Real> helpers in ql-credit!
    let guard = TapeScope::guard_with_capacity(1024);
    let x_tv = TapeScope::with_active(|t| t.input(0.04));

    // 4a. PiecewiseDefaultCurve::try_new mid-loop failure rolls back tape!
    let ops0 = TapeScope::with_active(|t| t.ops.len());
    let bad_pw = PiecewiseDefaultCurve::try_new(
        today,
        dc.clone(),
        DefaultCurveTarget::LinearDefaultDensity,
        vec![p1, p2],
        vec![x_tv, ql_ad::TapeVar::from_f64(0.60)],
    );
    assert_eq!(bad_pw, Err(CreditError::InvalidInput));
    assert_eq!(TapeScope::with_active(|t| t.ops.len()), ops0);

    // 4b. PiecewiseDefaultCurve::to_survival_probability_curve / date queries roll back on error!
    let ok_pw = PiecewiseDefaultCurve::try_new(
        today,
        dc.clone(),
        DefaultCurveTarget::LinearDefaultDensity,
        vec![p1, p2],
        vec![x_tv, x_tv],
    )
    .unwrap();
    let ops1 = TapeScope::with_active(|t| t.ops.len());
    assert_eq!(
        ok_pw.to_survival_probability_curve(),
        Err(CreditError::InvalidInput)
    );
    assert_eq!(
        ok_pw.survival_probability_at_date(today.add_days(-1)),
        Err(CreditError::InvalidInput)
    );
    assert_eq!(
        ok_pw.default_probability_between_dates(p2, p1),
        Err(CreditError::InvalidInput)
    );
    assert_eq!(TapeScope::with_active(|t| t.ops.len()), ops1);

    // 4c. price_dated_isda_cds mid-integration overflow failure rolls back tape!
    let bad_rate = ql_ad::TapeVar::from_f64(-10_000.0) + x_tv;
    let isda_bad_disc = IsdaDiscount::Flat(FlatForwardCurve::new(today, bad_rate));
    let cred_tv = SurvivalProbabilityCurve::new(today, vec![5.0], vec![x_tv]);
    let ops2 = TapeScope::with_active(|t| t.ops.len());
    let bad_isda = price_dated_isda_cds(
        &cds_1c_act360,
        CdsSide::Buyer,
        1_000_000.0,
        ql_ad::TapeVar::from_f64(0.01),
        ql_ad::TapeVar::zero(),
        ql_ad::TapeVar::from_f64(0.4),
        &isda_bad_disc,
        &cred_tv,
    );
    assert_eq!(bad_isda, Err(CreditError::InvalidInput));
    assert_eq!(TapeScope::with_active(|t| t.ops.len()), ops2);

    // 4d. price_dated_affine_cds mid-integration AffineTail::Reject failure rolls back tape!
    let law_short = DatedAffineSurvival::from_shift(
        today,
        dc.clone(),
        CirIntensity {
            x0: x_tv,
            kappa: ql_ad::TapeVar::from_f64(0.3),
            theta: ql_ad::TapeVar::from_f64(0.02),
            sigma: ql_ad::TapeVar::from_f64(0.05),
        },
        vec![
            (today, ql_ad::TapeVar::from_f64(0.005)),
            (today.add_days(30), ql_ad::TapeVar::from_f64(0.005)),
        ],
        AffineTail::Reject,
    )
    .unwrap();
    let isda_ok_disc = IsdaDiscount::Flat(FlatForwardCurve::new(today, x_tv));
    let ops3 = TapeScope::with_active(|t| t.ops.len());
    let bad_aff = price_dated_affine_cds(
        &cds_1c_act360,
        CdsSide::Buyer,
        1_000_000.0,
        ql_ad::TapeVar::from_f64(0.01),
        ql_ad::TapeVar::zero(),
        ql_ad::TapeVar::from_f64(0.4),
        &isda_ok_disc,
        &law_short,
        AffineCondition::Alive,
        AffineCdsConvention::IsdaHalfDay,
        false,
    );
    assert!(bad_aff.is_err());
    assert_eq!(TapeScope::with_active(|t| t.ops.len()), ops3);

    let mut stopped: ArenaTape<f64> = guard.stop().expect("tape");
    stopped.clear();
    drop(stopped);
}
