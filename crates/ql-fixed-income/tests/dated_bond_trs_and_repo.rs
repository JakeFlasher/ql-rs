use ql_ad::{Dual, Dual2, Real, TapeScope, TapeVar};
use ql_curves::{Compounding, DiscountCurve, FlatForwardCurve, YieldTermStructure};
use ql_fixed_income::{
    AccrualBondRepoEngine, BondCreditCurve, BondCreditParams, BondRepoFloatingIndex,
    BondRepoMarket, BondRepoRate, BondTrsFundingLeg, BondTrsFundingNotional, BondTrsFundingPeriod,
    BondTrsFundingRate, BondTrsFxMarket, BondTrsMarket, BondTrsPriceConvention, BondTrsPriceQuote,
    DatedBondRepo, DatedBondTerms, DatedBondTrs, DatedBondTrsRepoError, DatedFixedBondSpec,
    DiscountingBondRepoEngine, DiscountingBondTrsEngine, RepoPurchaseCash,
};
use ql_time::{BitsetCalendar, BusinessDayConvention, Date, DayCounter, Frequency};
use std::collections::BTreeMap;
use std::sync::Arc;

fn d(y: i32, m: u8, day: u8) -> Date {
    Date::from_ymd(y, m, day).unwrap()
}

fn close(actual: f64, expected: f64, tol: f64, label: &str) {
    assert!(
        (actual - expected).abs() <= tol,
        "{label}: got {actual:.16e}, expected {expected:.16e} (diff {:.3e} > tol {tol:.3e})",
        (actual - expected).abs()
    );
}

fn sample_bond_spec() -> DatedFixedBondSpec {
    let cal = Arc::new(BitsetCalendar::us_government_bond());
    DatedFixedBondSpec::new(
        d(2025, 8, 15),
        d(2031, 8, 15),
        0.0475,
        Frequency::Semiannual,
        100.0,
        cal,
        BusinessDayConvention::Following,
        DayCounter::ActActIsda,
    )
}

fn sample_ois_history<T: Real>(
    start: Date,
    end_excl: Date,
    cal: &BitsetCalendar,
    rate: T,
) -> BTreeMap<Date, T> {
    let mut map = BTreeMap::new();
    let mut cur = start;
    while cur < end_excl {
        map.insert(cur, rate);
        cur = cal
            .try_advance(
                cur,
                ql_time::Period::Days(1),
                BusinessDayConvention::Following,
                false,
            )
            .unwrap();
    }
    map
}

#[test]
fn pending_trs_cash_uses_only_economically_active_fixings() {
    type D = Dual<1>;
    let day = |n| d(2025, 1, n);
    let dc = DayCounter::Act360;
    let calendar = Arc::new(BitsetCalendar::weekend_only());
    let curve = FlatForwardCurve::new(day(7), D::zero());
    let bond =
        DatedBondTerms::try_new(vec![], day(6), 100., dc.clone(), Compounding::Continuous).unwrap();
    let empty = BTreeMap::new();
    let friday = BTreeMap::from([(day(3), D::from_value(0.03))]);
    let evaluate = |start, rate, gearing, price_pay, history: &BTreeMap<Date, D>| {
        let leg = BondTrsFundingLeg::from_valuation_schedule(
            &[start, day(6)],
            &[day(8)],
            rate,
            D::from_value(0.018),
            gearing,
            dc.clone(),
            BondTrsFundingNotional::Fixed(D::from_value(100.)),
        )
        .unwrap();
        DatedBondTrs::try_new(
            bond.clone(),
            calendar.clone(),
            D::from_value(100.),
            Some(BondTrsPriceQuote::Dirty(D::from_value(100.))),
            BondTrsPriceConvention::Dirty,
            vec![start, day(6)],
            vec![price_pay],
            false,
            true,
            leg,
        )
        .unwrap()
        .price(&BondTrsMarket {
            bond_discount_curve: &curve,
            bond_curve_dc: &dc,
            bond_income_curve: None,
            funding_discount_curve: &curve,
            funding_discount_dc: &dc,
            funding_projection_curve: None,
            credit: BondCreditParams::default_free(),
            fx: None,
            historical_bond_prices: &empty,
            historical_funding_fixings: history,
        })
    };
    let ibor = |g, pay, hist: &BTreeMap<Date, D>| {
        evaluate(day(3), BondTrsFundingRate::FloatingIbor, g, pay, hist)
    };
    let spread = ibor(D::zero(), day(6), &empty).unwrap();
    close(spread.net_npv.val, -0.015, 1e-14, "spread only");
    let deferred = ibor(D::zero(), day(8), &empty).unwrap();
    assert_eq!(deferred.price_return_npv.val, -100.);
    assert_eq!(deferred.bond_cashflows_npv.val, 0.);
    assert_eq!(
        ibor(D::variable(0., 0), day(6), &empty).unwrap_err(),
        DatedBondTrsRepoError::MissingRateFixing(day(3))
    );
    let risk = ibor(D::variable(0., 0), day(6), &friday).unwrap();
    close(risk.net_npv.d[0], -0.025, 1e-14, "gearing delta");
    // Saturday to Monday uses Friday's overnight index for two calendar days.
    let overnight = BondTrsFundingRate::FloatingOis {
        calendar: calendar.clone(),
        overnight_dc: dc.clone(),
    };
    let funding = evaluate(day(4), overnight.clone(), D::one(), day(6), &friday).unwrap();
    close(
        funding.net_npv.val,
        -100. * 0.048 * 2. / 360.,
        1e-13,
        "weekend OIS",
    );
    let saturday = BTreeMap::from([(day(4), D::from_value(0.03))]);
    assert_eq!(
        evaluate(day(4), overnight, D::one(), day(6), &saturday).unwrap_err(),
        DatedBondTrsRepoError::MissingRateFixing(day(3))
    );
}

#[test]
fn repo_weekend_stub_projects_the_whole_overnight_reset() {
    let friday = d(2025, 1, 3);
    let saturday = friday.add_days(1);
    let monday = friday.add_days(3);
    let dc = DayCounter::Act360;
    let curve = FlatForwardCurve::new(friday, 0.06);
    let bond =
        DatedBondTerms::try_new(vec![], monday, 100., dc.clone(), Compounding::Continuous).unwrap();
    let market = BondRepoMarket {
        bond_discount_curve: &curve,
        bond_curve_dc: &dc,
        repo_discount_curve: &curve,
        repo_curve_dc: &dc,
        ois_discount_curve: None,
        floating_projection_curve: None,
        historical_rate_fixings: &BTreeMap::new(),
    };
    let repo = DatedBondRepo::try_new(
        bond,
        saturday,
        monday,
        1.,
        RepoPurchaseCash::Explicit(100.),
        BondRepoRate::Floating {
            index: BondRepoFloatingIndex::Overnight {
                calendar: Arc::new(BitsetCalendar::weekend_only()),
                overnight_dc: dc.clone(),
            },
            spread: 0.,
            gearing: 1.,
        },
        dc.clone(),
        true,
    )
    .unwrap();
    let value = repo.price_discounting(&market).unwrap();
    let reset = (0.06_f64 * 3. / 360.).exp_m1() * 360. / 3.;
    close(
        value.effective_repo_rate,
        reset,
        1e-13,
        "projected Friday reset",
    );
    let fixed = repo
        .with_repo_rate(BondRepoRate::Floating {
            index: BondRepoFloatingIndex::Ibor {
                fixing_date: friday.add_days(-1),
            },
            spread: 0.018,
            gearing: 0.,
        })
        .unwrap();
    assert_eq!(
        fixed
            .price_discounting(&market)
            .unwrap()
            .effective_repo_rate,
        0.018
    );
}

#[test]
fn trs_zero_arbitrage_domestic_funding_replication() {
    let as_of = d(2026, 2, 18);
    let end_1p = d(2027, 2, 18);
    let curve_dc = DayCounter::Act365Fixed;
    let curve = DiscountCurve::new(
        as_of,
        vec![0.25, 0.75, 1.5, 3.0, 6.0],
        vec![0.990, 0.968, 0.935, 0.874, 0.764],
    );
    let spec = sample_bond_spec();
    let cal = Arc::new(BitsetCalendar::us_government_bond());
    let empty_map = BTreeMap::new();

    let market = BondTrsMarket {
        bond_discount_curve: &curve,
        bond_curve_dc: &curve_dc,
        bond_income_curve: None,
        funding_discount_curve: &curve,
        funding_discount_dc: &curve_dc,
        funding_projection_curve: None,
        credit: BondCreditParams::default_free(),
        fx: None,
        historical_bond_prices: &empty_map,
        historical_funding_fixings: &empty_map,
    };

    // Probe spot clean & dirty prices via an initial price-free TRS.
    let val_dates_1p = vec![as_of, end_1p];
    let pay_dates_1p = vec![end_1p];
    let probe_leg = BondTrsFundingLeg::from_valuation_schedule(
        &val_dates_1p,
        &pay_dates_1p,
        BondTrsFundingRate::FloatingIbor,
        0.0,
        1.0,
        DayCounter::Act360,
        BondTrsFundingNotional::Resetting,
    )
    .unwrap();
    let probe = DatedBondTrs::try_from_spec(
        &spec,
        1_000_000.0,
        None,
        BondTrsPriceConvention::Dirty,
        val_dates_1p.clone(),
        pay_dates_1p.clone(),
        false,
        true,
        probe_leg,
    )
    .unwrap()
    .price(&market)
    .unwrap();
    let spot_dirty = probe.spot_bond_dirty_price;
    let spot_clean = probe.spot_bond_clean_price;
    assert!(spot_dirty > spot_clean);

    // 1. Single-period domestic default-free replication across Ibor & OIS,
    //    Dirty vs Clean initial price quote, and receive vs pay TR leg sign.
    //    Use per-100 notional for strict < 1e-12 absolute error, and also verify $1M scaling.
    let rates = [
        BondTrsFundingRate::FloatingIbor,
        BondTrsFundingRate::FloatingOis {
            calendar: cal.clone(),
            overnight_dc: DayCounter::Act360,
        },
    ];
    for (r_idx, funding_rate) in rates.iter().enumerate() {
        for &init_q in &[
            BondTrsPriceQuote::Dirty(spot_dirty),
            BondTrsPriceQuote::Clean(spot_clean),
        ] {
            let mut prev_npv = None;
            for &pay_tr in &[false, true] {
                let leg = BondTrsFundingLeg::from_valuation_schedule(
                    &val_dates_1p,
                    &pay_dates_1p,
                    funding_rate.clone(),
                    0.0,
                    1.0,
                    DayCounter::Act360,
                    BondTrsFundingNotional::InitialMarketValue,
                )
                .unwrap();
                let trs = DatedBondTrs::try_from_spec(
                    &spec,
                    100.0,
                    Some(init_q),
                    BondTrsPriceConvention::Dirty,
                    val_dates_1p.clone(),
                    pay_dates_1p.clone(),
                    pay_tr,
                    true,
                    leg,
                )
                .unwrap();
                let val = DiscountingBondTrsEngine::default()
                    .price(&trs, &market)
                    .unwrap();
                close(
                    val.net_npv,
                    0.0,
                    1e-12,
                    &format!("1p replication rate={r_idx} init={init_q:?} pay_tr={pay_tr}"),
                );
                close(
                    val.fair_funding_spread.unwrap(),
                    0.0,
                    1e-12,
                    "1p fair_funding_spread == 0",
                );
                close(
                    val.total_return_leg_npv + val.funding_leg_npv,
                    val.net_npv,
                    1e-13,
                    "leg sum == net_npv",
                );
                if let Some((tr_recv, fund_recv)) = prev_npv {
                    close(
                        val.total_return_leg_npv,
                        -tr_recv,
                        1e-12,
                        "pay_tr sign flip on TR leg",
                    );
                    close(
                        val.funding_leg_npv,
                        -fund_recv,
                        1e-12,
                        "pay_tr sign flip on funding leg",
                    );
                } else {
                    prev_npv = Some((val.total_return_leg_npv, val.funding_leg_npv));
                }
            }
        }
    }

    // 2. Multi-period domestic resetting-notional TRS running all the way to bond maturity:
    //    telescopes period-by-period to exact zero NPV (< 1e-12).
    let val_dates_mp = vec![
        as_of,
        d(2027, 2, 18),
        d(2028, 8, 18),
        d(2030, 2, 18),
        d(2031, 8, 15),
    ];
    let pay_dates_mp = val_dates_mp[1..].to_vec();
    let leg_mp = BondTrsFundingLeg::from_valuation_schedule(
        &val_dates_mp,
        &pay_dates_mp,
        BondTrsFundingRate::FloatingIbor,
        0.0,
        1.0,
        DayCounter::Act360,
        BondTrsFundingNotional::Resetting,
    )
    .unwrap();
    let trs_mp = DatedBondTrs::try_from_spec(
        &spec,
        100.0,
        Some(BondTrsPriceQuote::Dirty(spot_dirty)),
        BondTrsPriceConvention::Dirty,
        val_dates_mp.clone(),
        pay_dates_mp.clone(),
        false,
        true,
        leg_mp,
    )
    .unwrap();
    let v_mp = trs_mp.price(&market).unwrap();
    close(
        v_mp.net_npv,
        0.0,
        1e-12,
        "multi-period to-maturity TRS replication",
    );
    close(
        v_mp.fair_funding_spread.unwrap(),
        0.0,
        1e-12,
        "multi-period fair spread == 0",
    );
    // A TRS pass-through can still be outstanding after the bond has redeemed.
    let maturity = trs_mp.bond().redemption_date();
    let rolled_curve = FlatForwardCurve::new(maturity.add_days(1), 0.);
    let rolled = BondTrsMarket {
        bond_discount_curve: &rolled_curve,
        funding_discount_curve: &rolled_curve,
        credit: BondCreditParams::default_free(),
        fx: None,
        ..market
    };
    assert!(matches!(
        trs_mp.price(&rolled),
        Err(DatedBondTrsRepoError::InvalidDates)
    ));
    let last_coupon = trs_mp.bond().coupons().last().unwrap().coupon_per_100;
    let delayed = trs_mp
        .clone()
        .with_bond_cashflow_payment_lag_days(2)
        .unwrap()
        .price(&rolled)
        .unwrap();
    close(
        delayed.net_npv,
        100. + last_coupon,
        1e-13,
        "lagged maturity cash",
    );
    assert_eq!(delayed.spot_bond_dirty_price, 0.);
    assert_eq!(
        (delayed.price_return_npv, delayed.funding_leg_npv),
        (0., 0.)
    );

    // 3. Delayed bond cashflows (paid at period TRS payment date) strictly reduce bond cashflow PV
    //    under positive interest rates, and fair_funding_spread roundtrips net_npv == 0.
    let leg_fixed = BondTrsFundingLeg::from_valuation_schedule(
        &val_dates_mp,
        &pay_dates_mp,
        BondTrsFundingRate::Fixed { fixed_rate: 0.03 },
        0.004,
        1.1,
        DayCounter::Act365Fixed,
        BondTrsFundingNotional::Fixed(100.0),
    )
    .unwrap();
    let trs_imm = DatedBondTrs::try_from_spec(
        &spec,
        100.0,
        Some(BondTrsPriceQuote::Dirty(spot_dirty)),
        BondTrsPriceConvention::Dirty,
        val_dates_mp.clone(),
        pay_dates_mp.clone(),
        false,
        true,
        leg_fixed.clone(),
    )
    .unwrap();
    let trs_delayed = DatedBondTrs::try_from_spec(
        &spec,
        100.0,
        Some(BondTrsPriceQuote::Dirty(spot_dirty)),
        BondTrsPriceConvention::Dirty,
        val_dates_mp,
        pay_dates_mp,
        false,
        false,
        leg_fixed,
    )
    .unwrap();
    let v_imm = trs_imm.price(&market).unwrap();
    let v_del = trs_delayed.price(&market).unwrap();
    assert!(
        v_del.bond_cashflows_npv < v_imm.bond_cashflows_npv,
        "delayed coupon payment must have lower PV than immediate payment"
    );
    let fair_sp = v_del.fair_funding_spread.unwrap();
    let v_par = trs_delayed
        .with_funding_spread(fair_sp)
        .unwrap()
        .price(&market)
        .unwrap();
    close(
        v_par.net_npv,
        0.0,
        1e-12,
        "fixed/delayed TRS fair_funding_spread roundtrip",
    );
}

#[test]
fn trs_credit_survival_curves_replication_and_ad() {
    let as_of = d(2026, 2, 18);
    let end = d(2028, 2, 18);
    let dc = DayCounter::Act365Fixed;
    let curve = FlatForwardCurve::with_day_counter(as_of, 0.038, dc.clone());
    let spec = sample_bond_spec();
    let empty = BTreeMap::new();

    let lam = 0.024;
    let rec = 0.40;
    let times = vec![1.0, 2.0, 4.0, 6.0];
    let survs: Vec<f64> = times.iter().map(|&t| (-lam * t).exp()).collect();

    let c_flat = BondCreditCurve::FlatHazardRate {
        reference_date: as_of,
        hazard_rate: lam,
        day_counter: dc.clone(),
    };
    let c_pw = BondCreditCurve::PiecewiseHazardRate {
        reference_date: as_of,
        times: times.clone(),
        hazard_rates: vec![lam; times.len()],
        day_counter: dc.clone(),
    };
    let c_sp = BondCreditCurve::SurvivalProbabilities {
        reference_date: as_of,
        times,
        survival_probs: survs,
        day_counter: dc.clone(),
    };

    let vals = vec![as_of, end];
    let pays = vec![end];
    let make_trs = |init_dirty: f64, spread: f64| {
        let leg = BondTrsFundingLeg::from_valuation_schedule(
            &vals,
            &pays,
            BondTrsFundingRate::FloatingIbor,
            spread,
            1.0,
            DayCounter::Act360,
            BondTrsFundingNotional::Resetting,
        )
        .unwrap();
        DatedBondTrs::try_from_spec(
            &spec,
            100.0,
            Some(BondTrsPriceQuote::Dirty(init_dirty)),
            BondTrsPriceConvention::Dirty,
            vals.clone(),
            pays.clone(),
            false,
            true,
            leg,
        )
        .unwrap()
    };

    // 1. All 3 credit curve encodings match identically AND risky bond TRS replicates to < 1e-12.
    let probe_m = |cc: BondCreditCurve<f64>, surv_wt: bool| BondTrsMarket {
        bond_discount_curve: &curve,
        bond_curve_dc: &dc,
        bond_income_curve: None,
        funding_discount_curve: &curve,
        funding_discount_dc: &dc,
        funding_projection_curve: None,
        credit: BondCreditParams {
            credit_curve: Some(cc),
            recovery_rate: rec,
            security_spread: 0.0,
            treat_security_spread_as_credit_spread: false,
            survival_weighted_funding_return_cashflows: surv_wt,
        },
        fx: None,
        historical_bond_prices: &empty,
        historical_funding_fixings: &empty,
    };

    let m_flat = probe_m(c_flat, false);
    let risky_spot = make_trs(100.0, 0.0)
        .price(&m_flat)
        .unwrap()
        .spot_bond_dirty_price;
    let trs_at_spot = make_trs(risky_spot, 0.0);

    let v_flat = trs_at_spot.price(&m_flat).unwrap();
    let v_pw = trs_at_spot.price(&probe_m(c_pw, false)).unwrap();
    let v_sp = trs_at_spot.price(&probe_m(c_sp, false)).unwrap();
    close(
        v_flat.net_npv,
        0.0,
        1e-12,
        "risky bond unconditional TRS replication",
    );
    close(
        v_pw.total_return_leg_npv,
        v_flat.total_return_leg_npv,
        1e-12,
        "PiecewiseHazardRate == FlatHazardRate",
    );
    close(
        v_sp.total_return_leg_npv,
        v_flat.total_return_leg_npv,
        1e-12,
        "SurvivalProbabilities == FlatHazardRate",
    );

    // 2. treat_security_spread_as_credit_spread == FlatHazardRate(s / (1 - R))
    let sec_sp = lam * (1.0 - rec);
    let m_sec_as_credit = BondTrsMarket {
        bond_discount_curve: &curve,
        bond_curve_dc: &dc,
        bond_income_curve: None,
        funding_discount_curve: &curve,
        funding_discount_dc: &dc,
        funding_projection_curve: None,
        credit: BondCreditParams {
            credit_curve: None,
            recovery_rate: rec,
            security_spread: sec_sp,
            treat_security_spread_as_credit_spread: true,
            survival_weighted_funding_return_cashflows: false,
        },
        fx: None,
        historical_bond_prices: &empty,
        historical_funding_fixings: &empty,
    };
    let v_sec_credit = trs_at_spot.price(&m_sec_as_credit).unwrap();
    close(
        v_sec_credit.spot_bond_dirty_price,
        v_flat.spot_bond_dirty_price,
        1e-12,
        "security spread as credit spread spot price",
    );
    close(
        v_sec_credit.total_return_leg_npv,
        v_flat.total_return_leg_npv,
        1e-12,
        "security spread as credit spread TR leg",
    );

    // 3. Survival-weighted funding/return cashflows reduce annuity & roundtrip fair spread.
    let m_sw = probe_m(
        BondCreditCurve::FlatHazardRate {
            reference_date: as_of,
            hazard_rate: lam,
            day_counter: dc.clone(),
        },
        true,
    );
    let v_sw = trs_at_spot.price(&m_sw).unwrap();
    assert!(v_sw.funding_annuity < v_flat.funding_annuity);
    let v_sw_par = trs_at_spot
        .with_funding_spread(v_sw.fair_funding_spread.unwrap())
        .unwrap()
        .price(&m_sw)
        .unwrap();
    close(
        v_sw_par.net_npv,
        0.0,
        1e-12,
        "survival-weighted fair spread roundtrip",
    );

    // 4. Dual AD sensitivities w.r.t. hazard_rate, recovery_rate, and security_spread vs central FD.
    let eval_credit = |h: f64, r: f64, s: f64| -> f64 {
        let m = BondTrsMarket {
            bond_discount_curve: &curve,
            bond_curve_dc: &dc,
            bond_income_curve: None,
            funding_discount_curve: &curve,
            funding_discount_dc: &dc,
            funding_projection_curve: None,
            credit: BondCreditParams {
                credit_curve: Some(BondCreditCurve::FlatHazardRate {
                    reference_date: as_of,
                    hazard_rate: h,
                    day_counter: dc.clone(),
                }),
                recovery_rate: r,
                security_spread: s,
                treat_security_spread_as_credit_spread: false,
                survival_weighted_funding_return_cashflows: true,
            },
            fx: None,
            historical_bond_prices: &empty,
            historical_funding_fixings: &empty,
        };
        make_trs(98.5, 0.005).price(&m).unwrap().net_npv
    };

    let curve_d =
        FlatForwardCurve::with_day_counter(as_of, Dual::<3>::from_value(0.038), dc.clone());
    let empty_d: BTreeMap<Date, Dual<3>> = BTreeMap::new();
    let leg_d = BondTrsFundingLeg::from_valuation_schedule(
        &vals,
        &pays,
        BondTrsFundingRate::FloatingIbor,
        Dual::from_value(0.005),
        Dual::one(),
        DayCounter::Act360,
        BondTrsFundingNotional::Resetting,
    )
    .unwrap();
    let trs_d = DatedBondTrs::try_from_spec(
        &spec,
        Dual::from_value(100.0),
        Some(BondTrsPriceQuote::Dirty(Dual::from_value(98.5))),
        BondTrsPriceConvention::Dirty,
        vals.clone(),
        pays.clone(),
        false,
        true,
        leg_d,
    )
    .unwrap();
    let m_d = BondTrsMarket {
        bond_discount_curve: &curve_d,
        bond_curve_dc: &dc,
        bond_income_curve: None,
        funding_discount_curve: &curve_d,
        funding_discount_dc: &dc,
        funding_projection_curve: None,
        credit: BondCreditParams {
            credit_curve: Some(BondCreditCurve::FlatHazardRate {
                reference_date: as_of,
                hazard_rate: Dual::<3>::variable(lam, 0),
                day_counter: dc.clone(),
            }),
            recovery_rate: Dual::<3>::variable(rec, 1),
            security_spread: Dual::<3>::variable(0.006, 2),
            treat_security_spread_as_credit_spread: false,
            survival_weighted_funding_return_cashflows: true,
        },
        fx: None,
        historical_bond_prices: &empty_d,
        historical_funding_fixings: &empty_d,
    };
    let ad = trs_d.price(&m_d).unwrap().net_npv;
    let eps = 1e-6;
    close(
        ad.d[0],
        (eval_credit(lam + eps, rec, 0.006) - eval_credit(lam - eps, rec, 0.006)) / (2.0 * eps),
        1e-7,
        "TRS credit dNPV/d(hazard)",
    );
    close(
        ad.d[1],
        (eval_credit(lam, rec + eps, 0.006) - eval_credit(lam, rec - eps, 0.006)) / (2.0 * eps),
        1e-7,
        "TRS credit dNPV/d(recovery)",
    );
    close(
        ad.d[2],
        (eval_credit(lam, rec, 0.006 + eps) - eval_credit(lam, rec, 0.006 - eps)) / (2.0 * eps),
        1e-7,
        "TRS credit dNPV/d(sec_spread)",
    );
}

#[test]
fn trs_cross_currency_fx_cip_seasoned_and_ad_sensitivities() {
    let as_of = d(2026, 2, 18);
    let dc = DayCounter::Act365Fixed;
    let cal = Arc::new(BitsetCalendar::us_government_bond());
    let spec = sample_bond_spec();

    // Distinct EUR (bond_ccy) and USD (funding_ccy) curves.
    let times = vec![0.25, 0.75, 1.5, 3.0, 6.0];
    let eur_dfs = vec![0.994, 0.980, 0.958, 0.916, 0.840];
    let usd_dfs = vec![0.989, 0.966, 0.931, 0.867, 0.752];
    let eur_curve = DiscountCurve::new(as_of, times.clone(), eur_dfs.clone());
    let usd_curve = DiscountCurve::new(as_of, times.clone(), usd_dfs.clone());
    let fx0 = 1.12; // USD per 1 EUR
    let empty = BTreeMap::new();

    // 1. Spot-starting cross-currency zero-arbitrage replication (< 1e-12)
    let val_spot = vec![as_of, d(2027, 8, 18)];
    let pay_spot = vec![d(2027, 8, 18)];
    let fx_mkt = BondTrsFxMarket {
        spot_fx: fx0,
        bond_ccy_discount_curve: &eur_curve,
        bond_ccy_curve_dc: &dc,
        historical_fx_fixings: &empty,
        fixing_calendar: None,
        initial_fx_override: None,
    };
    let m_xc = BondTrsMarket {
        bond_discount_curve: &eur_curve,
        bond_curve_dc: &dc,
        bond_income_curve: None,
        funding_discount_curve: &usd_curve,
        funding_discount_dc: &dc,
        funding_projection_curve: None,
        credit: BondCreditParams::default_free(),
        fx: Some(fx_mkt),
        historical_bond_prices: &empty,
        historical_funding_fixings: &empty,
    };
    let leg_probe = BondTrsFundingLeg::from_valuation_schedule(
        &val_spot,
        &pay_spot,
        BondTrsFundingRate::FloatingIbor,
        0.0,
        1.0,
        DayCounter::Act360,
        BondTrsFundingNotional::Resetting,
    )
    .unwrap();
    let spot_dirty_eur = DatedBondTrs::try_from_spec(
        &spec,
        200_000.0,
        None,
        BondTrsPriceConvention::Dirty,
        val_spot.clone(),
        pay_spot.clone(),
        false,
        true,
        leg_probe.clone(),
    )
    .unwrap()
    .price(&m_xc)
    .unwrap()
    .spot_bond_dirty_price;

    let v_xc_spot = DatedBondTrs::try_from_spec(
        &spec,
        100.0,
        Some(BondTrsPriceQuote::Dirty(spot_dirty_eur)),
        BondTrsPriceConvention::Dirty,
        val_spot,
        pay_spot,
        false,
        true,
        leg_probe,
    )
    .unwrap()
    .price(&m_xc)
    .unwrap();
    close(
        v_xc_spot.net_npv,
        0.0,
        1e-12,
        "cross-currency CIP TRS zero-arbitrage replication",
    );

    // 2. Seasoned cross-currency TRS (v_0 < as_of < v_1) with historical FX & OIS fixings:
    //    check analytic FX delta, Dual2 1st/2nd derivatives, and TapeVar adjoints + Hessian.
    let v0 = d(2025, 11, 18);
    let v1 = d(2026, 11, 18);
    let vals_s = vec![v0, v1];
    let pays_s = vec![v1];
    let init_dirty_eur = 101.25;
    let hist_fx_v0 = 1.08;
    let spread0 = 0.0045;
    let mut hist_fx = BTreeMap::new();
    hist_fx.insert(v0, hist_fx_v0);
    let hist_ois = sample_ois_history(v0, as_of, &cal, 0.043);

    let eval_seasoned = |spot_fx: f64, sp: f64, eur_df2: f64, usd_df2: f64| -> (f64, f64) {
        let mut e_dfs = eur_dfs.clone();
        let mut u_dfs = usd_dfs.clone();
        e_dfs[2] = eur_df2;
        u_dfs[2] = usd_df2;
        let ec = DiscountCurve::new(as_of, times.clone(), e_dfs);
        let uc = DiscountCurve::new(as_of, times.clone(), u_dfs);
        let m = BondTrsMarket {
            bond_discount_curve: &ec,
            bond_curve_dc: &dc,
            bond_income_curve: None,
            funding_discount_curve: &uc,
            funding_discount_dc: &dc,
            funding_projection_curve: None,
            credit: BondCreditParams::default_free(),
            fx: Some(BondTrsFxMarket {
                spot_fx,
                bond_ccy_discount_curve: &ec,
                bond_ccy_curve_dc: &dc,
                historical_fx_fixings: &hist_fx,
                fixing_calendar: Some(&cal),
                initial_fx_override: None,
            }),
            historical_bond_prices: &empty,
            historical_funding_fixings: &hist_ois,
        };
        let leg = BondTrsFundingLeg::from_valuation_schedule(
            &vals_s,
            &pays_s,
            BondTrsFundingRate::FloatingOis {
                calendar: cal.clone(),
                overnight_dc: DayCounter::Act360,
            },
            sp,
            1.0,
            DayCounter::Act360,
            BondTrsFundingNotional::Resetting,
        )
        .unwrap();
        let val = DatedBondTrs::try_from_spec(
            &spec,
            100_000.0,
            Some(BondTrsPriceQuote::Dirty(init_dirty_eur)),
            BondTrsPriceConvention::Dirty,
            vals_s.clone(),
            pays_s.clone(),
            false,
            true,
            leg,
        )
        .unwrap()
        .price(&m)
        .unwrap();
        (val.net_npv, val.fair_funding_spread.unwrap())
    };

    // Dual2<4>: [spot_fx, spread, eur_df[2], usd_df[2]]
    let mut e_d2: Vec<Dual2<4>> = eur_dfs.iter().copied().map(Dual2::from_value).collect();
    let mut u_d2: Vec<Dual2<4>> = usd_dfs.iter().copied().map(Dual2::from_value).collect();
    e_d2[2] = Dual2::variable(eur_dfs[2], 2);
    u_d2[2] = Dual2::variable(usd_dfs[2], 3);
    let ec_d2 = DiscountCurve::new(as_of, times.clone(), e_d2);
    let uc_d2 = DiscountCurve::new(as_of, times.clone(), u_d2);
    let hist_fx_d2: BTreeMap<Date, Dual2<4>> = hist_fx
        .iter()
        .map(|(&k, &v)| (k, Dual2::from_value(v)))
        .collect();
    let hist_ois_d2: BTreeMap<Date, Dual2<4>> = hist_ois
        .iter()
        .map(|(&k, &v)| (k, Dual2::from_value(v)))
        .collect();
    let empty_d2: BTreeMap<Date, Dual2<4>> = BTreeMap::new();
    let m_d2 = BondTrsMarket {
        bond_discount_curve: &ec_d2,
        bond_curve_dc: &dc,
        bond_income_curve: None,
        funding_discount_curve: &uc_d2,
        funding_discount_dc: &dc,
        funding_projection_curve: None,
        credit: BondCreditParams::default_free(),
        fx: Some(BondTrsFxMarket {
            spot_fx: Dual2::variable(fx0, 0),
            bond_ccy_discount_curve: &ec_d2,
            bond_ccy_curve_dc: &dc,
            historical_fx_fixings: &hist_fx_d2,
            fixing_calendar: Some(&cal),
            initial_fx_override: None,
        }),
        historical_bond_prices: &empty_d2,
        historical_funding_fixings: &hist_ois_d2,
    };
    let leg_d2 = BondTrsFundingLeg::from_valuation_schedule(
        &vals_s,
        &pays_s,
        BondTrsFundingRate::FloatingOis {
            calendar: cal.clone(),
            overnight_dc: DayCounter::Act360,
        },
        Dual2::variable(spread0, 1),
        Dual2::one(),
        DayCounter::Act360,
        BondTrsFundingNotional::Resetting,
    )
    .unwrap();
    let v_d2 = DatedBondTrs::try_from_spec(
        &spec,
        Dual2::from_value(100_000.0),
        Some(BondTrsPriceQuote::Dirty(Dual2::from_value(init_dirty_eur))),
        BondTrsPriceConvention::Dirty,
        vals_s.clone(),
        pays_s.clone(),
        false,
        true,
        leg_d2,
    )
    .unwrap()
    .price(&m_d2)
    .unwrap();

    // Exact analytic FX delta: d(net_npv)/d(X_0) = (bond_notional / 100) * spot_dirty_eur!
    let analytic_fx_delta = 1_000.0 * spot_dirty_eur;
    close(
        v_d2.net_npv.d1[0],
        analytic_fx_delta,
        1e-10,
        "exact analytic seasoned cross-currency FX delta",
    );

    let h = 1e-6;
    let h2 = 1e-4;
    let (base_npv, _) = eval_seasoned(fx0, spread0, eur_dfs[2], usd_dfs[2]);
    close(v_d2.net_npv.val, base_npv, 1e-11, "Dual2 primal match");
    let fd_fx = (eval_seasoned(fx0 + h, spread0, eur_dfs[2], usd_dfs[2]).0
        - eval_seasoned(fx0 - h, spread0, eur_dfs[2], usd_dfs[2]).0)
        / (2.0 * h);
    close(
        v_d2.net_npv.d1[0],
        fd_fx,
        1e-7 * fd_fx.abs().max(1.0),
        "Dual2 dNPV/dFX vs FD",
    );
    let fd_sp = (eval_seasoned(fx0, spread0 + h, eur_dfs[2], usd_dfs[2]).0
        - eval_seasoned(fx0, spread0 - h, eur_dfs[2], usd_dfs[2]).0)
        / (2.0 * h);
    close(
        v_d2.net_npv.d1[1],
        fd_sp,
        1e-7 * fd_sp.abs().max(1.0),
        "Dual2 dNPV/dSpread vs FD",
    );
    let fd_e = (eval_seasoned(fx0, spread0, eur_dfs[2] + h, usd_dfs[2]).0
        - eval_seasoned(fx0, spread0, eur_dfs[2] - h, usd_dfs[2]).0)
        / (2.0 * h);
    close(
        v_d2.net_npv.d1[2],
        fd_e,
        1e-7 * fd_e.abs().max(1.0),
        "Dual2 dNPV/dEurDf vs FD",
    );
    let fd_u = (eval_seasoned(fx0, spread0, eur_dfs[2], usd_dfs[2] + h).0
        - eval_seasoned(fx0, spread0, eur_dfs[2], usd_dfs[2] - h).0)
        / (2.0 * h);
    close(
        v_d2.net_npv.d1[3],
        fd_u,
        1e-7 * fd_u.abs().max(1.0),
        "Dual2 dNPV/dUsdDf vs FD",
    );
    let fd_mixed_fx_eur = (eval_seasoned(fx0 + h2, spread0, eur_dfs[2] + h2, usd_dfs[2]).0
        - eval_seasoned(fx0 + h2, spread0, eur_dfs[2] - h2, usd_dfs[2]).0
        - eval_seasoned(fx0 - h2, spread0, eur_dfs[2] + h2, usd_dfs[2]).0
        + eval_seasoned(fx0 - h2, spread0, eur_dfs[2] - h2, usd_dfs[2]).0)
        / (4.0 * h2 * h2);
    close(
        v_d2.net_npv.d2[0][2],
        fd_mixed_fx_eur,
        1e-4,
        "Dual2 mixed Hessian d2NPV/(dFX dEurDf) vs FD",
    );
    close(
        v_d2.fair_funding_spread.unwrap().d1[0],
        (eval_seasoned(fx0 + h, spread0, eur_dfs[2], usd_dfs[2]).1
            - eval_seasoned(fx0 - h, spread0, eur_dfs[2], usd_dfs[2]).1)
            / (2.0 * h),
        1e-8,
        "Dual2 d(fair_spread)/dFX vs FD",
    );

    // Reverse-mode TapeVar adjoints + Hessian match Dual2 identically!
    let guard = TapeScope::guard_with_hessian();
    let tv_fx = TapeScope::with_active(|t| t.input(fx0));
    let tv_sp = TapeScope::with_active(|t| t.input(spread0));
    let tv_e2 = TapeScope::with_active(|t| t.input(eur_dfs[2]));
    let tv_u2 = TapeScope::with_active(|t| t.input(usd_dfs[2]));
    let mut e_tv: Vec<TapeVar> = eur_dfs.iter().copied().map(TapeVar::from_f64).collect();
    let mut u_tv: Vec<TapeVar> = usd_dfs.iter().copied().map(TapeVar::from_f64).collect();
    e_tv[2] = tv_e2;
    u_tv[2] = tv_u2;
    let ec_tv = DiscountCurve::new(as_of, times, e_tv);
    let uc_tv = DiscountCurve::new(as_of, vec![0.25, 0.75, 1.5, 3.0, 6.0], u_tv);
    let hist_fx_tv: BTreeMap<Date, TapeVar> = hist_fx
        .iter()
        .map(|(&k, &v)| (k, TapeVar::from_f64(v)))
        .collect();
    let hist_ois_tv: BTreeMap<Date, TapeVar> = hist_ois
        .iter()
        .map(|(&k, &v)| (k, TapeVar::from_f64(v)))
        .collect();
    let empty_tv: BTreeMap<Date, TapeVar> = BTreeMap::new();
    let m_tv = BondTrsMarket {
        bond_discount_curve: &ec_tv,
        bond_curve_dc: &dc,
        bond_income_curve: None,
        funding_discount_curve: &uc_tv,
        funding_discount_dc: &dc,
        funding_projection_curve: None,
        credit: BondCreditParams::default_free(),
        fx: Some(BondTrsFxMarket {
            spot_fx: tv_fx,
            bond_ccy_discount_curve: &ec_tv,
            bond_ccy_curve_dc: &dc,
            historical_fx_fixings: &hist_fx_tv,
            fixing_calendar: Some(&cal),
            initial_fx_override: None,
        }),
        historical_bond_prices: &empty_tv,
        historical_funding_fixings: &hist_ois_tv,
    };
    let leg_tv = BondTrsFundingLeg::from_valuation_schedule(
        &vals_s,
        &pays_s,
        BondTrsFundingRate::FloatingOis {
            calendar: cal.clone(),
            overnight_dc: DayCounter::Act360,
        },
        tv_sp,
        TapeVar::one(),
        DayCounter::Act360,
        BondTrsFundingNotional::Resetting,
    )
    .unwrap();
    let out_tv = DatedBondTrs::try_from_spec(
        &spec,
        TapeVar::from_f64(100_000.0),
        Some(BondTrsPriceQuote::Dirty(TapeVar::from_f64(init_dirty_eur))),
        BondTrsPriceConvention::Dirty,
        vals_s,
        pays_s,
        false,
        true,
        leg_tv,
    )
    .unwrap()
    .price(&m_tv)
    .unwrap();
    let mut tape = guard.stop().unwrap();
    let (tv_val, tv_grad, tv_hess) =
        tape.value_grad_and_hessian(&out_tv.net_npv, &[tv_fx, tv_sp, tv_e2, tv_u2]);
    tape.clear();
    close(tv_val, v_d2.net_npv.val, 1e-11, "TapeVar vs Dual2 primal");
    close(
        tv_grad[0],
        v_d2.net_npv.d1[0],
        1e-10,
        "TapeVar vs Dual2 FX delta",
    );
    close(
        tv_grad[1],
        v_d2.net_npv.d1[1],
        1e-10,
        "TapeVar vs Dual2 spread delta",
    );
    close(
        tv_grad[2],
        v_d2.net_npv.d1[2],
        1e-10,
        "TapeVar vs Dual2 EUR DF delta",
    );
    close(
        tv_grad[3],
        v_d2.net_npv.d1[3],
        1e-10,
        "TapeVar vs Dual2 USD DF delta",
    );
    close(
        tv_hess[0][2],
        v_d2.net_npv.d2[0][2],
        1e-8,
        "TapeVar vs Dual2 mixed Hessian H[FX, EurDf]",
    );
}

#[test]
fn repo_engines_implied_repo_rate_roundtrip_specialness_and_ad() {
    let as_of = d(2026, 2, 18);
    let dc = DayCounter::Act365Fixed;
    let repo_dc = DayCounter::Act360;
    let cal = Arc::new(BitsetCalendar::us_government_bond());
    let spec = sample_bond_spec();

    // Issuer curve 4.4%, OIS curve 4.2%, Special repo curve 3.5% (70 bps special!).
    let bond_curve = FlatForwardCurve::with_day_counter(as_of, 0.044, dc.clone());
    let ois_curve = FlatForwardCurve::with_day_counter(as_of, 0.042, dc.clone());
    let repo_curve = FlatForwardCurve::with_day_counter(as_of, 0.035, dc.clone());
    let empty = BTreeMap::new();

    let market_special = BondRepoMarket {
        bond_discount_curve: &bond_curve,
        bond_curve_dc: &dc,
        repo_discount_curve: &repo_curve,
        repo_curve_dc: &dc,
        ois_discount_curve: Some((&ois_curve, &dc)),
        floating_projection_curve: None,
        historical_rate_fixings: &empty,
    };
    let market_gc = BondRepoMarket {
        bond_discount_curve: &bond_curve,
        bond_curve_dc: &dc,
        repo_discount_curve: &ois_curve,
        repo_curve_dc: &dc,
        ois_discount_curve: Some((&ois_curve, &dc)),
        floating_projection_curve: None,
        historical_rate_fixings: &empty,
    };

    // 1. Spot-starting, seasoned, and forward-starting repos across Simple / Continuous / Compounded:
    //    verify exact implied_repo_rate roundtrip (< 1e-12), sign flip, and specialness over OIS.
    let configs = [
        (
            "spot_h0",
            as_of,
            d(2026, 10, 19),
            RepoPurchaseCash::FromCollateralAndHaircut {
                haircut: 0.0,
                historical_start_dirty_price: None,
            },
            true,
        ),
        (
            "spot_h5pct",
            as_of,
            d(2026, 10, 19),
            RepoPurchaseCash::FromCollateralAndHaircut {
                haircut: 0.05,
                historical_start_dirty_price: None,
            },
            true,
        ),
        (
            "seasoned_explicit",
            d(2025, 12, 18),
            d(2026, 10, 19),
            RepoPurchaseCash::Explicit(100.5),
            true,
        ),
        (
            "forward_h4pct_passthrough",
            d(2026, 5, 18),
            d(2026, 11, 18),
            RepoPurchaseCash::FromCollateralAndHaircut {
                haircut: 0.04,
                historical_start_dirty_price: None,
            },
            true,
        ),
        (
            "forward_h0_buysellback",
            d(2026, 5, 18),
            d(2026, 11, 18),
            RepoPurchaseCash::FromCollateralAndHaircut {
                haircut: 0.0,
                historical_start_dirty_price: None,
            },
            false,
        ),
    ];

    for (label, s_date, e_date, cash_spec, pass_through) in configs {
        for &cmp in &[
            Compounding::Simple,
            Compounding::Continuous,
            Compounding::Compounded(Frequency::Semiannual),
        ] {
            let repo_pay = DatedBondRepo::try_from_spec(
                &spec,
                s_date,
                e_date,
                1.0,
                cash_spec,
                BondRepoRate::Fixed(0.041),
                repo_dc.clone(),
                true,
            )
            .unwrap()
            .with_compounding(cmp)
            .unwrap()
            .with_pass_through_coupons(pass_through);

            let repo_rec = DatedBondRepo::try_from_spec(
                &spec,
                s_date,
                e_date,
                1.0,
                cash_spec,
                BondRepoRate::Fixed(0.041),
                repo_dc.clone(),
                false,
            )
            .unwrap()
            .with_compounding(cmp)
            .unwrap()
            .with_pass_through_coupons(pass_through);

            let v_pay = repo_pay.price_discounting(&market_special).unwrap();
            let v_rec = repo_rec.price_discounting(&market_special).unwrap();
            close(
                v_pay.net_npv,
                -v_rec.net_npv,
                1e-12,
                &format!("{label} {cmp:?} cash_leg_pays sign"),
            );
            close(
                v_pay.cash_leg_npv,
                -v_rec.cash_leg_npv,
                1e-12,
                "cash_leg sign",
            );
            close(
                v_pay.security_leg_npv,
                -v_rec.security_leg_npv,
                1e-12,
                "security_leg sign",
            );
            close(
                v_pay.forward_bond_dirty_price - v_pay.end_date_accrued_per_100,
                v_pay.forward_bond_clean_price,
                1e-12,
                "forward clean = dirty - AI",
            );

            let r_imp = v_pay.implied_repo_rate.unwrap();
            close(
                r_imp,
                v_rec.implied_repo_rate.unwrap(),
                1e-14,
                "implied_repo_rate sign invariance",
            );
            let v_rt = repo_pay
                .with_repo_rate(BondRepoRate::Fixed(r_imp))
                .unwrap()
                .price_discounting(&market_special)
                .unwrap();
            close(
                v_rt.net_npv,
                0.0,
                1e-12,
                &format!("{label} {cmp:?} discounting implied_repo_rate roundtrip"),
            );
        }
    }

    // 2. Specialness spread over OIS: zero at GC (repo == OIS, h == 0), negative when special.
    let spot_gc = DatedBondRepo::try_from_spec(
        &spec,
        as_of,
        d(2026, 8, 18),
        1.0,
        RepoPurchaseCash::FromCollateralAndHaircut {
            haircut: 0.0,
            historical_start_dirty_price: None,
        },
        BondRepoRate::Fixed(0.04),
        repo_dc.clone(),
        true,
    )
    .unwrap();
    close(
        spot_gc
            .price_discounting(&market_gc)
            .unwrap()
            .specialness_spread_over_ois
            .unwrap(),
        0.0,
        1e-12,
        "GC repo specialness_spread_over_ois == 0",
    );
    let sp_special = spot_gc
        .price_discounting(&market_special)
        .unwrap()
        .specialness_spread_over_ois
        .unwrap();
    assert!(
        sp_special < -0.0065 && sp_special > -0.0080,
        "expected ~-70 bps specialness over OIS, got {sp_special}"
    );

    // 3. AccrualBondRepoEngine on seasoned fixed & floating-OIS repo + implied_repo_rate roundtrip.
    let s_seas = d(2026, 1, 16);
    let e_seas = d(2026, 7, 16);
    let hist_on = sample_ois_history(s_seas, as_of, &cal, 0.039);
    let m_seas = BondRepoMarket {
        bond_discount_curve: &bond_curve,
        bond_curve_dc: &dc,
        repo_discount_curve: &repo_curve,
        repo_curve_dc: &dc,
        ois_discount_curve: Some((&ois_curve, &dc)),
        floating_projection_curve: Some((&ois_curve, &dc)),
        historical_rate_fixings: &hist_on,
    };
    let repo_acc = DatedBondRepo::try_from_spec(
        &spec,
        s_seas,
        e_seas,
        1.0,
        RepoPurchaseCash::Explicit(99.8),
        BondRepoRate::Fixed(0.039),
        repo_dc.clone(),
        true,
    )
    .unwrap();
    let v_acc = AccrualBondRepoEngine::new(true)
        .price(&repo_acc, &m_seas)
        .unwrap();
    let alpha_acc = repo_dc.year_fraction(s_seas, as_of, None, None);
    close(
        v_acc.cash_leg_nominal,
        -99.8,
        1e-12,
        "accrual cash_leg_nominal",
    );
    close(
        v_acc.cash_leg_accrual,
        -99.8 * 0.039 * alpha_acc,
        1e-12,
        "accrual cash_leg_accrual",
    );
    close(
        v_acc.cash_leg_npv,
        v_acc.cash_leg_nominal + v_acc.cash_leg_accrual,
        1e-12,
        "accrual cash_leg_npv",
    );
    let v_acc_cash_only = AccrualBondRepoEngine::new(false)
        .price(&repo_acc, &m_seas)
        .unwrap();
    close(
        v_acc_cash_only.net_npv,
        v_acc_cash_only.cash_leg_npv,
        1e-12,
        "include_security_leg = false excludes security leg",
    );
    let acc_imp = v_acc.implied_repo_rate.unwrap();
    let v_acc_rt = repo_acc
        .with_repo_rate(BondRepoRate::Fixed(acc_imp))
        .unwrap()
        .price_accrual(&m_seas)
        .unwrap();
    close(
        v_acc_rt.net_npv,
        0.0,
        1e-12,
        "AccrualBondRepoEngine implied_repo_rate roundtrip",
    );

    // Floating overnight repo works under both engines and matches compounding identity.
    let repo_flt = DatedBondRepo::try_from_spec(
        &spec,
        s_seas,
        e_seas,
        1.0,
        RepoPurchaseCash::Explicit(99.8),
        BondRepoRate::Floating {
            index: BondRepoFloatingIndex::Overnight {
                calendar: cal.clone(),
                overnight_dc: DayCounter::Act360,
            },
            spread: 0.001,
            gearing: 1.0,
        },
        repo_dc.clone(),
        true,
    )
    .unwrap();
    let v_flt_acc = repo_flt.price_accrual(&m_seas).unwrap();
    let v_flt_disc = repo_flt.price_discounting(&m_seas).unwrap();
    assert!(v_flt_acc.effective_repo_rate > 0.039 && v_flt_disc.effective_repo_rate > 0.040);

    // Floating Ibor forward-starting repo with explicit projection curve.
    let repo_ibor = DatedBondRepo::try_from_spec(
        &spec,
        d(2026, 4, 20),
        d(2026, 10, 20),
        1.0,
        RepoPurchaseCash::FromCollateralAndHaircut {
            haircut: 0.02,
            historical_start_dirty_price: None,
        },
        BondRepoRate::Floating {
            index: BondRepoFloatingIndex::Ibor {
                fixing_date: d(2026, 4, 16),
            },
            spread: -0.002,
            gearing: 1.0,
        },
        repo_dc.clone(),
        true,
    )
    .unwrap();
    let v_ibor = DiscountingBondRepoEngine::default()
        .price(&repo_ibor, &m_seas)
        .unwrap();
    close(
        repo_ibor
            .with_repo_rate(BondRepoRate::Fixed(v_ibor.implied_repo_rate.unwrap()))
            .unwrap()
            .price_discounting(&m_seas)
            .unwrap()
            .net_npv,
        0.0,
        1e-12,
        "floating Ibor forward repo implied_repo_rate roundtrip",
    );

    // 4. Dual + Dual2 + TapeVar AD verification of implied_repo_rate, net_npv,
    //    forward_bond_clean_price, and specialness_spread_over_ois vs central FD (< 1e-7).
    let r0 = 0.037;
    let hc0 = 0.03;
    let rb0 = 0.044;
    let rr0 = 0.035;
    let ro0 = 0.042;
    let eval_repo = |r: f64, hc: f64, rb: f64, rr: f64, ro: f64| -> (f64, f64, f64, f64) {
        let bc = FlatForwardCurve::with_day_counter(as_of, rb, dc.clone());
        let rc = FlatForwardCurve::with_day_counter(as_of, rr, dc.clone());
        let oc = FlatForwardCurve::with_day_counter(as_of, ro, dc.clone());
        let m = BondRepoMarket {
            bond_discount_curve: &bc,
            bond_curve_dc: &dc,
            repo_discount_curve: &rc,
            repo_curve_dc: &dc,
            ois_discount_curve: Some((&oc, &dc)),
            floating_projection_curve: None,
            historical_rate_fixings: &empty,
        };
        let v = DatedBondRepo::try_from_spec(
            &spec,
            as_of,
            d(2026, 11, 18),
            10.0,
            RepoPurchaseCash::FromCollateralAndHaircut {
                haircut: hc,
                historical_start_dirty_price: None,
            },
            BondRepoRate::Fixed(r),
            repo_dc.clone(),
            true,
        )
        .unwrap()
        .price_discounting(&m)
        .unwrap();
        (
            v.net_npv,
            v.implied_repo_rate.unwrap(),
            v.forward_bond_clean_price,
            v.specialness_spread_over_ois.unwrap(),
        )
    };

    let bc_d = FlatForwardCurve::with_day_counter(as_of, Dual::<5>::variable(rb0, 2), dc.clone());
    let rc_d = FlatForwardCurve::with_day_counter(as_of, Dual::<5>::variable(rr0, 3), dc.clone());
    let oc_d = FlatForwardCurve::with_day_counter(as_of, Dual::<5>::variable(ro0, 4), dc.clone());
    let empty_d: BTreeMap<Date, Dual<5>> = BTreeMap::new();
    let m_d = BondRepoMarket {
        bond_discount_curve: &bc_d,
        bond_curve_dc: &dc,
        repo_discount_curve: &rc_d,
        repo_curve_dc: &dc,
        ois_discount_curve: Some((&oc_d, &dc)),
        floating_projection_curve: None,
        historical_rate_fixings: &empty_d,
    };
    let ad = DatedBondRepo::try_from_spec(
        &spec,
        as_of,
        d(2026, 11, 18),
        Dual::from_value(10.0),
        RepoPurchaseCash::FromCollateralAndHaircut {
            haircut: Dual::variable(hc0, 1),
            historical_start_dirty_price: None,
        },
        BondRepoRate::Fixed(Dual::variable(r0, 0)),
        repo_dc.clone(),
        true,
    )
    .unwrap()
    .price_discounting(&m_d)
    .unwrap();

    let h = 1e-6;
    let params = [r0, hc0, rb0, rr0, ro0];
    for idx in 0..5 {
        let mut p_hi = params;
        let mut p_lo = params;
        p_hi[idx] += h;
        p_lo[idx] -= h;
        let hi = eval_repo(p_hi[0], p_hi[1], p_hi[2], p_hi[3], p_hi[4]);
        let lo = eval_repo(p_lo[0], p_lo[1], p_lo[2], p_lo[3], p_lo[4]);
        let fd_npv = (hi.0 - lo.0) / (2.0 * h);
        close(
            ad.net_npv.d[idx],
            fd_npv,
            1e-7 * fd_npv.abs().max(1.0),
            &format!("Repo Dual d(net_npv)/dp[{idx}]"),
        );
        close(
            ad.implied_repo_rate.unwrap().d[idx],
            (hi.1 - lo.1) / (2.0 * h),
            1e-7,
            &format!("Repo Dual d(implied_repo_rate)/dp[{idx}]"),
        );
        let fd_clean = (hi.2 - lo.2) / (2.0 * h);
        close(
            ad.forward_bond_clean_price.d[idx],
            fd_clean,
            1e-7 * fd_clean.abs().max(1.0),
            &format!("Repo Dual d(fwd_clean)/dp[{idx}]"),
        );
        close(
            ad.specialness_spread_over_ois.unwrap().d[idx],
            (hi.3 - lo.3) / (2.0 * h),
            1e-7,
            &format!("Repo Dual d(specialness)/dp[{idx}]"),
        );
    }

    // Dual2 second derivative of implied_repo_rate w.r.t. haircut & repo curve rate + TapeVar match.
    let bc_2 = FlatForwardCurve::with_day_counter(as_of, Dual2::<2>::from_value(rb0), dc.clone());
    let rc_2 = FlatForwardCurve::with_day_counter(as_of, Dual2::<2>::variable(rr0, 1), dc.clone());
    let oc_2 = FlatForwardCurve::with_day_counter(as_of, Dual2::<2>::from_value(ro0), dc.clone());
    let empty_2: BTreeMap<Date, Dual2<2>> = BTreeMap::new();
    let m_2 = BondRepoMarket {
        bond_discount_curve: &bc_2,
        bond_curve_dc: &dc,
        repo_discount_curve: &rc_2,
        repo_curve_dc: &dc,
        ois_discount_curve: Some((&oc_2, &dc)),
        floating_projection_curve: None,
        historical_rate_fixings: &empty_2,
    };
    let ad2 = DatedBondRepo::try_from_spec(
        &spec,
        as_of,
        d(2026, 11, 18),
        Dual2::from_value(10.0),
        RepoPurchaseCash::FromCollateralAndHaircut {
            haircut: Dual2::variable(hc0, 0),
            historical_start_dirty_price: None,
        },
        BondRepoRate::Fixed(Dual2::from_value(r0)),
        repo_dc.clone(),
        true,
    )
    .unwrap()
    .price_discounting(&m_2)
    .unwrap();
    let h2 = 1e-4;
    let base_imp = eval_repo(r0, hc0, rb0, rr0, ro0).1;
    let fd_hh = (eval_repo(r0, hc0 + h2, rb0, rr0, ro0).1
        + eval_repo(r0, hc0 - h2, rb0, rr0, ro0).1
        - 2.0 * base_imp)
        / (h2 * h2);
    close(
        ad2.implied_repo_rate.unwrap().d2[0][0],
        fd_hh,
        1e-6,
        "Dual2 d2(implied_repo_rate)/d(haircut)^2 vs FD",
    );

    let guard = TapeScope::guard_with_hessian();
    let tv_hc = TapeScope::with_active(|t| t.input(hc0));
    let tv_rr = TapeScope::with_active(|t| t.input(rr0));
    let bc_t = FlatForwardCurve::with_day_counter(as_of, TapeVar::from_f64(rb0), dc.clone());
    let rc_t = FlatForwardCurve::with_day_counter(as_of, tv_rr, dc.clone());
    let oc_t = FlatForwardCurve::with_day_counter(as_of, TapeVar::from_f64(ro0), dc.clone());
    let empty_t: BTreeMap<Date, TapeVar> = BTreeMap::new();
    let m_t = BondRepoMarket {
        bond_discount_curve: &bc_t,
        bond_curve_dc: &dc,
        repo_discount_curve: &rc_t,
        repo_curve_dc: &dc,
        ois_discount_curve: Some((&oc_t, &dc)),
        floating_projection_curve: None,
        historical_rate_fixings: &empty_t,
    };
    let tv_out = DatedBondRepo::try_from_spec(
        &spec,
        as_of,
        d(2026, 11, 18),
        TapeVar::from_f64(10.0),
        RepoPurchaseCash::FromCollateralAndHaircut {
            haircut: tv_hc,
            historical_start_dirty_price: None,
        },
        BondRepoRate::Fixed(TapeVar::from_f64(r0)),
        repo_dc,
        true,
    )
    .unwrap()
    .price_discounting(&m_t)
    .unwrap();
    let mut tape = guard.stop().unwrap();
    let (_, tv_grad, tv_hess) =
        tape.value_grad_and_hessian(&tv_out.implied_repo_rate.unwrap(), &[tv_hc, tv_rr]);
    tape.clear();
    close(
        tv_grad[0],
        ad.implied_repo_rate.unwrap().d[1],
        1e-12,
        "TapeVar vs Dual d(implied_repo_rate)/d(haircut)",
    );
    close(
        tv_grad[1],
        ad.implied_repo_rate.unwrap().d[3],
        1e-12,
        "TapeVar vs Dual d(implied_repo_rate)/d(repo_rate_curve)",
    );
    close(
        tv_hess[0][0],
        ad2.implied_repo_rate.unwrap().d2[0][0],
        1e-10,
        "TapeVar vs Dual2 d2(implied_repo_rate)/d(haircut)^2",
    );
}

#[test]
fn repo_manufactured_coupon_conservation_coupon_vs_zero_coupon() {
    let as_of = d(2026, 2, 18);
    let dc = DayCounter::Act365Fixed;
    let repo_dc = DayCounter::Act360;
    let empty = BTreeMap::new();

    // Two distinct curves (issuer curve 4.6% vs repo curve 3.7% vs OIS 4.1%) to prove
    // conservation holds even under full multi-curve Strata repo valuation!
    let bond_curve = FlatForwardCurve::with_day_counter(as_of, 0.046, dc.clone());
    let repo_curve = FlatForwardCurve::with_day_counter(as_of, 0.037, dc.clone());
    let ois_curve = FlatForwardCurve::with_day_counter(as_of, 0.041, dc.clone());

    // Coupon-bearing bond A with semiannual coupons falling inside the repo window.
    let spec_cpn = sample_bond_spec(); // coupons on 2026-08-17 and 2027-02-15
    let terms_cpn = DatedBondTerms::try_from_spec(&spec_cpn).unwrap();

    // Compute exact spot dirty price of Bond A on `bond_curve`.
    let mut spot_cpn = 0.0;
    for c in terms_cpn.coupons() {
        if c.payment_date > as_of {
            let t = dc.year_fraction(as_of, c.payment_date, None, None);
            spot_cpn += bond_curve.discount_factor(t) * c.coupon_per_100;
        }
    }
    let t_mat = dc.year_fraction(as_of, terms_cpn.redemption_date(), None, None);
    spot_cpn += bond_curve.discount_factor(t_mat) * terms_cpn.redemption_per_100();

    // Zero-coupon bond B with identical maturity and redemption scaled to match `spot_cpn` EXACTLY!
    let zc_redemption = spot_cpn / bond_curve.discount_factor(t_mat);
    let terms_zc = DatedBondTerms::try_new(
        vec![],
        terms_cpn.redemption_date(),
        zc_redemption,
        dc.clone(),
        Compounding::Continuous,
    )
    .unwrap();

    let m_multi = BondRepoMarket {
        bond_discount_curve: &bond_curve,
        bond_curve_dc: &dc,
        repo_discount_curve: &repo_curve,
        repo_curve_dc: &dc,
        ois_discount_curve: Some((&ois_curve, &dc)),
        floating_projection_curve: None,
        historical_rate_fixings: &empty,
    };

    // Test BOTH spot/seasoned AND forward-starting windows spanning 2 coupons (2026-08-17, 2027-02-15).
    for &(label, s_date, e_date) in &[
        ("spot_spanning_2_coupons", as_of, d(2027, 4, 15)),
        ("forward_spanning_2_coupons", d(2026, 4, 15), d(2027, 4, 15)),
    ] {
        let mult = 5.0;
        let repo_cpn = DatedBondRepo::try_new(
            terms_cpn.clone(),
            s_date,
            e_date,
            mult,
            RepoPurchaseCash::Explicit(mult * 100.0),
            BondRepoRate::Fixed(0.039),
            repo_dc.clone(),
            true,
        )
        .unwrap();
        let repo_zc = DatedBondRepo::try_new(
            terms_zc.clone(),
            s_date,
            e_date,
            mult,
            RepoPurchaseCash::Explicit(mult * 100.0),
            BondRepoRate::Fixed(0.039),
            repo_dc.clone(),
            true,
        )
        .unwrap();

        let v_cpn = repo_cpn.price_discounting(&m_multi).unwrap();
        let v_zc = repo_zc.price_discounting(&m_multi).unwrap();

        assert!(
            v_cpn.manufactured_coupons_pv > 20.0,
            "{label}: coupon bond must produce positive manufactured_coupons_pv"
        );
        close(
            v_zc.manufactured_coupons_pv,
            0.0,
            1e-15,
            "zero-coupon manufactured_coupons_pv == 0",
        );

        // Forward dirty price drops by EXACTLY manufactured_coupons_pv / (mult * P_repo(0, end)).
        let df_end = repo_curve.discount_factor(dc.year_fraction(as_of, e_date, None, None));
        let expected_fwd_drop = v_cpn.manufactured_coupons_pv / (mult * df_end);
        close(
            v_zc.forward_bond_dirty_price - v_cpn.forward_bond_dirty_price,
            expected_fwd_drop,
            1e-12,
            &format!("{label}: forward dirty price drop == FV(manufactured coupons)"),
        );

        // Conservation: with manufactured pass-through enabled, security_leg_npv, net_npv,
        // implied_repo_rate, and specialness_spread_over_ois are IDENTICAL (< 1e-12)!
        close(
            v_cpn.security_leg_npv,
            v_zc.security_leg_npv,
            1e-12,
            &format!("{label}: security_leg_npv conservation"),
        );
        close(
            v_cpn.net_npv,
            v_zc.net_npv,
            1e-12,
            &format!("{label}: net_npv conservation"),
        );
        close(
            v_cpn.implied_repo_rate.unwrap(),
            v_zc.implied_repo_rate.unwrap(),
            1e-12,
            &format!("{label}: implied_repo_rate conservation"),
        );
        close(
            v_cpn.specialness_spread_over_ois.unwrap(),
            v_zc.specialness_spread_over_ois.unwrap(),
            1e-12,
            &format!("{label}: specialness conservation"),
        );

        // Without pass-through (buy/sell-back), seller loses exactly manufactured_coupons_pv.
        let v_bsb = repo_cpn
            .with_pass_through_coupons(false)
            .price_discounting(&m_multi)
            .unwrap();
        close(
            v_cpn.security_leg_npv - v_bsb.security_leg_npv,
            v_cpn.manufactured_coupons_pv,
            1e-12,
            &format!("{label}: buy/sell-back coupon retention difference"),
        );
        let v_bsb_rt = DatedBondRepo::try_new(
            terms_cpn.clone(),
            s_date,
            e_date,
            mult,
            RepoPurchaseCash::Explicit(mult * 100.0),
            BondRepoRate::Fixed(v_bsb.implied_repo_rate.unwrap()),
            repo_dc.clone(),
            true,
        )
        .unwrap()
        .with_pass_through_coupons(false)
        .price_discounting(&m_multi)
        .unwrap();
        close(
            v_bsb_rt.net_npv,
            0.0,
            1e-12,
            &format!("{label}: buy/sell-back implied_repo_rate roundtrip"),
        );
    }
}

#[test]
fn trs_and_repo_tape_rollback_on_err_invariance() {
    let as_of = d(2026, 2, 18);
    let dc = DayCounter::Act365Fixed;
    let cal = Arc::new(BitsetCalendar::us_government_bond());
    let spec = sample_bond_spec();

    let guard = TapeScope::guard();
    let v = TapeScope::with_active(|t| t.input(100.0));
    let pos_rate = v * 0.0004;
    let neg_val = -(v * 0.01);
    let bad_hc = v * 0.01; // 1.0 (must be < 1.0)
    let spot_fx_v = v * 0.011;
    let mult_v = v * 0.01;
    let ok_hc_v = v * 0.0002;
    let curve_ok = FlatForwardCurve::with_day_counter(as_of, pos_rate, dc.clone());
    let curve_bad_ref = FlatForwardCurve::with_day_counter(d(2026, 2, 19), pos_rate, dc.clone());
    let empty_tv: BTreeMap<Date, TapeVar> = BTreeMap::new();

    let valid_leg = BondTrsFundingLeg::from_valuation_schedule(
        &[d(2025, 11, 18), d(2026, 11, 18)],
        &[d(2026, 11, 18)],
        BondTrsFundingRate::FloatingIbor,
        TapeVar::zero(),
        TapeVar::one(),
        DayCounter::Act360,
        BondTrsFundingNotional::Resetting,
    )
    .unwrap();
    let seasoned_trs = DatedBondTrs::try_from_spec(
        &spec,
        v * 1000.0,
        None, // forces historical bond fixing lookup on 2025-11-18 AFTER spot bond pricing!
        BondTrsPriceConvention::Dirty,
        vec![d(2025, 11, 18), d(2026, 11, 18)],
        vec![d(2026, 11, 18)],
        false,
        true,
        valid_leg.clone(),
    )
    .unwrap();
    let seasoned_trs_with_init = DatedBondTrs::try_from_spec(
        &spec,
        v * 1000.0,
        Some(BondTrsPriceQuote::Dirty(v)),
        BondTrsPriceConvention::Dirty,
        vec![d(2025, 11, 18), d(2026, 11, 18)],
        vec![d(2026, 11, 18)],
        false,
        true,
        valid_leg,
    )
    .unwrap();

    let ops_before = TapeScope::with_active(|t| t.ops.len());

    // 1. Constructor error rollback on DatedBondTrs (non-positive notional, invalid dates)
    assert_eq!(
        DatedBondTrs::try_from_spec(
            &spec,
            neg_val,
            None,
            BondTrsPriceConvention::Dirty,
            vec![as_of, d(2027, 2, 18)],
            vec![d(2027, 2, 18)],
            false,
            true,
            BondTrsFundingLeg::from_valuation_schedule(
                &[as_of, d(2027, 2, 18)],
                &[d(2027, 2, 18)],
                BondTrsFundingRate::FloatingIbor,
                TapeVar::zero(),
                TapeVar::one(),
                DayCounter::Act360,
                BondTrsFundingNotional::Resetting,
            )
            .unwrap(),
        )
        .unwrap_err(),
        DatedBondTrsRepoError::InvalidInput
    );
    assert_eq!(TapeScope::with_active(|t| t.ops.len()), ops_before);

    // 2. Mid-pricing error rollback on DatedBondTrs: missing historical bond fixing
    //    (occurs AFTER spot_bond_dirty_price has already pushed TapeVar ops!)
    let m_missing_bond = BondTrsMarket {
        bond_discount_curve: &curve_ok,
        bond_curve_dc: &dc,
        bond_income_curve: None,
        funding_discount_curve: &curve_ok,
        funding_discount_dc: &dc,
        funding_projection_curve: None,
        credit: BondCreditParams::default_free(),
        fx: None,
        historical_bond_prices: &empty_tv,
        historical_funding_fixings: &empty_tv,
    };
    assert_eq!(
        seasoned_trs.price(&m_missing_bond).unwrap_err(),
        DatedBondTrsRepoError::MissingBondFixing(d(2025, 11, 18))
    );
    assert_eq!(TapeScope::with_active(|t| t.ops.len()), ops_before);

    // 3. Mid-pricing error rollback on DatedBondTrs: missing historical FX fixing
    let m_missing_fx = BondTrsMarket {
        bond_discount_curve: &curve_ok,
        bond_curve_dc: &dc,
        bond_income_curve: None,
        funding_discount_curve: &curve_ok,
        funding_discount_dc: &dc,
        funding_projection_curve: None,
        credit: BondCreditParams::default_free(),
        fx: Some(BondTrsFxMarket {
            spot_fx: spot_fx_v,
            bond_ccy_discount_curve: &curve_ok,
            bond_ccy_curve_dc: &dc,
            historical_fx_fixings: &empty_tv,
            fixing_calendar: None,
            initial_fx_override: None,
        }),
        historical_bond_prices: &empty_tv,
        historical_funding_fixings: &empty_tv,
    };
    assert_eq!(
        seasoned_trs_with_init.price(&m_missing_fx).unwrap_err(),
        DatedBondTrsRepoError::MissingFxFixing(d(2025, 11, 18))
    );
    assert_eq!(TapeScope::with_active(|t| t.ops.len()), ops_before);

    // 4. Mid-pricing error rollback on DatedBondTrs: missing historical Ibor rate fixing
    //    (occurs AFTER both total-return sub-legs have pushed TapeVar ops!)
    assert_eq!(
        seasoned_trs_with_init.price(&m_missing_bond).unwrap_err(),
        DatedBondTrsRepoError::MissingRateFixing(d(2025, 11, 18))
    );
    assert_eq!(TapeScope::with_active(|t| t.ops.len()), ops_before);

    // 5. Invalid credit curve (negative hazard rate) rolls back tape cleanly.
    let bad_credit = BondCreditCurve::FlatHazardRate {
        reference_date: as_of,
        hazard_rate: neg_val,
        day_counter: dc.clone(),
    };
    assert_eq!(
        bad_credit.survival_probability(d(2027, 2, 18)).unwrap_err(),
        DatedBondTrsRepoError::InvalidCreditCurve
    );
    assert_eq!(TapeScope::with_active(|t| t.ops.len()), ops_before);

    // 6. Constructor error rollback on DatedBondRepo (haircut == 1.0, Ibor fixing > end_date).
    assert_eq!(
        DatedBondRepo::try_from_spec(
            &spec,
            as_of,
            d(2026, 8, 18),
            mult_v,
            RepoPurchaseCash::FromCollateralAndHaircut {
                haircut: bad_hc,
                historical_start_dirty_price: None,
            },
            BondRepoRate::Fixed(pos_rate),
            DayCounter::Act360,
            true,
        )
        .unwrap_err(),
        DatedBondTrsRepoError::InvalidInput
    );
    assert_eq!(TapeScope::with_active(|t| t.ops.len()), ops_before);

    assert_eq!(
        DatedBondRepo::try_from_spec(
            &spec,
            as_of,
            d(2026, 8, 18),
            mult_v,
            RepoPurchaseCash::Explicit(v),
            BondRepoRate::Floating {
                index: BondRepoFloatingIndex::Ibor {
                    fixing_date: d(2026, 9, 1),
                },
                spread: TapeVar::zero(),
                gearing: TapeVar::one(),
            },
            DayCounter::Act360,
            true,
        )
        .unwrap_err(),
        DatedBondTrsRepoError::InvalidDates
    );
    assert_eq!(TapeScope::with_active(|t| t.ops.len()), ops_before);

    // 7. Mid-pricing error rollback on DatedBondRepo:
    //    seasoned repo with missing historical_start_dirty_price & missing OIS rate fixing
    //    (both occur AFTER forward dirty bond pricing has pushed TapeVar ops!).
    let repo_need_hist_px = DatedBondRepo::try_from_spec(
        &spec,
        d(2025, 12, 18),
        d(2026, 8, 18),
        mult_v,
        RepoPurchaseCash::FromCollateralAndHaircut {
            haircut: ok_hc_v,
            historical_start_dirty_price: None,
        },
        BondRepoRate::Fixed(pos_rate),
        DayCounter::Act360,
        true,
    )
    .unwrap();
    let repo_need_ois = DatedBondRepo::try_from_spec(
        &spec,
        d(2026, 2, 10),
        d(2026, 8, 18),
        mult_v,
        RepoPurchaseCash::Explicit(v),
        BondRepoRate::Floating {
            index: BondRepoFloatingIndex::Overnight {
                calendar: cal,
                overnight_dc: DayCounter::Act360,
            },
            spread: TapeVar::zero(),
            gearing: TapeVar::one(),
        },
        DayCounter::Act360,
        true,
    )
    .unwrap();
    let ops_after_setup = TapeScope::with_active(|t| t.ops.len());

    let m_repo_ok = BondRepoMarket {
        bond_discount_curve: &curve_ok,
        bond_curve_dc: &dc,
        repo_discount_curve: &curve_ok,
        repo_curve_dc: &dc,
        ois_discount_curve: None,
        floating_projection_curve: None,
        historical_rate_fixings: &empty_tv,
    };
    let m_repo_bad_ref = BondRepoMarket {
        bond_discount_curve: &curve_bad_ref,
        bond_curve_dc: &dc,
        repo_discount_curve: &curve_ok,
        repo_curve_dc: &dc,
        ois_discount_curve: None,
        floating_projection_curve: None,
        historical_rate_fixings: &empty_tv,
    };

    for frequency in [Frequency::Once, Frequency::NoFrequency] {
        assert_eq!(
            repo_need_hist_px
                .clone()
                .with_compounding(Compounding::Compounded(frequency)),
            Err(DatedBondTrsRepoError::InvalidInput)
        );
    }

    assert_eq!(
        repo_need_hist_px.price_discounting(&m_repo_ok).unwrap_err(),
        DatedBondTrsRepoError::MissingBondFixing(d(2025, 12, 18))
    );
    assert_eq!(TapeScope::with_active(|t| t.ops.len()), ops_after_setup);

    assert_eq!(
        repo_need_ois.price_discounting(&m_repo_ok).unwrap_err(),
        DatedBondTrsRepoError::MissingRateFixing(d(2026, 2, 10))
    );
    assert_eq!(TapeScope::with_active(|t| t.ops.len()), ops_after_setup);

    assert_eq!(
        repo_need_ois.price_accrual(&m_repo_ok).unwrap_err(),
        DatedBondTrsRepoError::MissingRateFixing(d(2026, 2, 10))
    );
    assert_eq!(TapeScope::with_active(|t| t.ops.len()), ops_after_setup);

    assert_eq!(
        repo_need_ois
            .price_discounting(&m_repo_bad_ref)
            .unwrap_err(),
        DatedBondTrsRepoError::InvalidDates
    );
    assert_eq!(TapeScope::with_active(|t| t.ops.len()), ops_after_setup);

    // Check `BondTrsFundingPeriod` validation rollback as well.
    assert_eq!(
        BondTrsFundingLeg::try_new(
            BondTrsFundingRate::FloatingIbor,
            pos_rate,
            TapeVar::one(),
            DayCounter::Act360,
            BondTrsFundingNotional::Resetting,
            vec![BondTrsFundingPeriod {
                accrual_start: as_of,
                accrual_end: d(2026, 8, 18),
                payment_date: d(2026, 8, 18),
                fixing_date: d(2026, 9, 1), // > payment_date
            }],
        )
        .unwrap_err(),
        DatedBondTrsRepoError::InvalidDates
    );
    assert_eq!(TapeScope::with_active(|t| t.ops.len()), ops_after_setup);

    let mut tape = guard.stop().unwrap();
    tape.clear();
}

#[test]
fn repo_to_maturity_excludes_redemption_from_manufactured_coupons() {
    let as_of = d(2026, 2, 18);
    let dc = DayCounter::Act365Fixed;
    let spec = sample_bond_spec();
    let terms = DatedBondTerms::try_from_spec(&spec).unwrap();
    let mat = terms.redemption_date();
    let bond_curve = FlatForwardCurve::with_day_counter(as_of, 0.04, dc.clone());
    let repo_curve = FlatForwardCurve::with_day_counter(as_of, 0.035, dc.clone());
    let empty_fixings: BTreeMap<Date, f64> = BTreeMap::new();
    let mkt = BondRepoMarket {
        bond_discount_curve: &bond_curve,
        bond_curve_dc: &dc,
        repo_discount_curve: &repo_curve,
        repo_curve_dc: &dc,
        ois_discount_curve: None,
        floating_projection_curve: None,
        historical_rate_fixings: &empty_fixings,
    };

    let repo_gmra = DatedBondRepo::try_new(
        terms.clone(),
        as_of,
        mat,
        10_000.0,
        RepoPurchaseCash::FromCollateralAndHaircut {
            haircut: 0.02,
            historical_start_dirty_price: Some(100.0),
        },
        BondRepoRate::Fixed(0.035),
        DayCounter::Act360,
        true,
    )
    .unwrap();
    let v_gmra = repo_gmra.price_discounting(&mkt).unwrap();
    // Redemption principal (100 * 10_000 = 1_000_000) must NOT appear in manufactured_coupons_pv!
    assert!(v_gmra.manufactured_coupons_pv < 300_000.0);
    assert!((v_gmra.forward_bond_clean_price - 100.0).abs() < 5.0);

    // At the close of redemption day, both legs and the collateral have settled.
    let curve = FlatForwardCurve::new(mat, 0.04);
    let matured = BondRepoMarket {
        bond_discount_curve: &curve,
        repo_discount_curve: &curve,
        ..mkt
    };
    for v in [
        repo_gmra.price_accrual(&matured),
        repo_gmra.price_discounting(&matured),
    ] {
        let v = v.unwrap();
        assert_eq!(
            (
                v.cash_leg_npv,
                v.security_leg_npv,
                v.manufactured_coupons_pv
            ),
            (0.0, 0.0, 0.0)
        );
        assert_eq!(v.forward_bond_dirty_price, 0.0);
        assert_eq!(v.implied_repo_rate, None);
    }

    let repo_bsb = repo_gmra.with_pass_through_coupons(false);
    let v_bsb = repo_bsb.price_discounting(&mkt).unwrap();
    let imp = v_bsb
        .implied_repo_rate
        .expect("buy/sell-back repo to maturity must retain collateral principal");
    let v_rt = DatedBondRepo::try_new(
        terms,
        as_of,
        mat,
        10_000.0,
        RepoPurchaseCash::FromCollateralAndHaircut {
            haircut: 0.02,
            historical_start_dirty_price: None,
        },
        BondRepoRate::Fixed(imp),
        DayCounter::Act360,
        true,
    )
    .unwrap()
    .with_pass_through_coupons(false)
    .price_discounting(&mkt)
    .unwrap();
    assert!(v_rt.net_npv.abs() < 1e-9);
}

#[test]
fn matched_security_and_cash_principal_preserve_signed_small_repo_interest() {
    type J = Dual2<1>;
    let a = Date::EPOCH;
    let dc = DayCounter::Act365Fixed;
    let curve = FlatForwardCurve::new(a, J::from_value(0.));
    let m = BondRepoMarket {
        bond_discount_curve: &curve,
        bond_curve_dc: &dc,
        repo_discount_curve: &curve,
        repo_curve_dc: &dc,
        ois_discount_curve: None,
        floating_projection_curve: None,
        historical_rate_fixings: &BTreeMap::new(),
    };
    let terms = DatedBondTerms::try_new(
        vec![],
        a.add_days(730),
        100.,
        dc.clone(),
        Compounding::Continuous,
    )
    .unwrap();
    for start in [a, a.add_days(1)] {
        for pays in [true, false] {
            let sign = if pays { -1. } else { 1. };
            for (cmp, gamma) in [
                (Compounding::Simple, 0.),
                (Compounding::Continuous, 1.),
                (Compounding::Compounded(Frequency::Semiannual), 0.5),
            ] {
                let loan = DatedBondRepo::try_new(
                    terms.clone(),
                    start,
                    start.add_days(365),
                    J::from_value(1e16),
                    RepoPurchaseCash::Explicit(J::from_value(1e18)),
                    BondRepoRate::Fixed(J::variable(1e-18, 0)),
                    dc.clone(),
                    pays,
                )
                .unwrap()
                .with_compounding(cmp)
                .unwrap();
                let mark = loan.price_discounting(&m).unwrap();
                close(
                    mark.net_npv.val,
                    sign,
                    1e-14,
                    "net one unit of repo interest",
                );
                close(mark.net_npv.d1[0] / 1e18, sign, 1e-14, "interest delta");
                close(
                    mark.net_npv.d2[0][0] / 1e18,
                    sign * gamma,
                    1e-14,
                    "interest gamma",
                );
                assert_eq!(mark.implied_repo_rate.unwrap().val, 0.);
            }
        }
    }
}

#[test]
fn repo_and_trs_keep_small_published_overnight_fixings() {
    let a = d(2025, 1, 6);
    let today = a.add_days(1);
    let end = a.add_days(2);
    let curve = FlatForwardCurve::new(today, 0.);
    let dc = DayCounter::Act360;
    let calendar = Arc::new(BitsetCalendar::null_calendar());
    let history = BTreeMap::from([(a, 3.6e-16)]);
    let t = DatedBondTerms::try_new(
        vec![],
        a.add_days(365),
        100.,
        dc.clone(),
        Compounding::Continuous,
    )
    .unwrap();
    let m = BondRepoMarket {
        bond_discount_curve: &curve,
        bond_curve_dc: &dc,
        repo_discount_curve: &curve,
        repo_curve_dc: &dc,
        ois_discount_curve: None,
        floating_projection_curve: None,
        historical_rate_fixings: &history,
    };
    let loan = DatedBondRepo::try_new(
        t.clone(),
        a,
        end,
        1e16,
        RepoPurchaseCash::Explicit(1e18),
        BondRepoRate::Floating {
            index: BondRepoFloatingIndex::Overnight {
                calendar: calendar.clone(),
                overnight_dc: dc.clone(),
            },
            spread: 0.,
            gearing: 1.,
        },
        dc.clone(),
        false,
    )
    .unwrap();
    let accrued = loan.price_accrual(&m).unwrap();
    close(
        accrued.cash_leg_accrual,
        1.,
        1e-14,
        "published one-day carry",
    );
    close(accrued.net_npv, 1., 1e-14, "accrued net");
    let mark = loan.price_discounting(&m).unwrap();
    close(
        mark.net_npv,
        1.,
        1e-14,
        "one published day plus a flat forward",
    );

    let funding = BondTrsFundingLeg::from_valuation_schedule(
        &[a, end],
        &[end],
        BondTrsFundingRate::FloatingOis {
            calendar: calendar.clone(),
            overnight_dc: dc.clone(),
        },
        0.,
        1.,
        dc.clone(),
        BondTrsFundingNotional::Fixed(1e18),
    )
    .unwrap();
    let trs = DatedBondTrs::try_new(
        t,
        calendar,
        100.,
        Some(BondTrsPriceQuote::Dirty(100.)),
        BondTrsPriceConvention::Dirty,
        vec![a, end],
        vec![end],
        false,
        false,
        funding,
    )
    .unwrap();
    let mark = trs
        .price(&BondTrsMarket {
            bond_discount_curve: &curve,
            bond_curve_dc: &dc,
            bond_income_curve: None,
            funding_discount_curve: &curve,
            funding_discount_dc: &dc,
            funding_projection_curve: None,
            credit: BondCreditParams::default_free(),
            fx: None,
            historical_bond_prices: &BTreeMap::new(),
            historical_funding_fixings: &history,
        })
        .unwrap();
    close(
        mark.net_npv,
        -1.,
        1e-14,
        "pay funding on one historical day",
    );
}

#[test]
fn repo_splits_retained_income_before_matching_collateral_against_purchase() {
    let a = Date::EPOCH;
    let dc = DayCounter::Act365Fixed;
    let curve = FlatForwardCurve::new(a, 0.);
    let m = BondRepoMarket {
        bond_discount_curve: &curve,
        bond_curve_dc: &dc,
        repo_discount_curve: &curve,
        repo_curve_dc: &dc,
        ois_discount_curve: None,
        floating_projection_curve: None,
        historical_rate_fixings: &BTreeMap::new(),
    };
    // A very large pre-delivery coupon leaves the entire principal deliverable.
    let start = a.add_days(20);
    let end = a.add_days(100);
    let t = DatedBondTerms::try_from_schedule(
        &[(a, start, start, 1e20), (start, end, end, 0.01)],
        a.add_days(365),
        100.,
        dc.clone(),
        Compounding::Continuous,
    )
    .unwrap();
    let loan = DatedBondRepo::try_new(
        t,
        start,
        end,
        1.,
        RepoPurchaseCash::Explicit(100.01),
        BondRepoRate::Fixed(0.),
        dc.clone(),
        false,
    )
    .unwrap();
    let v = loan.price_discounting(&m).unwrap();
    assert_eq!(v.manufactured_coupons_pv, 0.01);
    assert_eq!(v.forward_bond_dirty_price, 100.);
    assert_eq!(v.security_leg_npv, 0.);
    assert_eq!(v.net_npv, 0.);
    let retained = loan
        .with_pass_through_coupons(false)
        .price_discounting(&m)
        .unwrap();
    assert_eq!(retained.manufactured_coupons_pv, 0.);
    assert_eq!(retained.net_npv, 0.01);
}

#[test]
fn a_rising_survival_grid_would_give_negative_recovery() {
    let c = BondCreditCurve::SurvivalProbabilities {
        reference_date: Date::EPOCH,
        times: vec![1., 2.],
        survival_probs: vec![0.9_f64, 0.9_f64.next_up()],
        day_counter: DayCounter::Act365Fixed,
    };
    assert_eq!(c.validate(), Err(DatedBondTrsRepoError::InvalidCreditCurve));
}

#[test]
fn repo_and_trs_project_small_signed_forwards_on_the_curve_clock() {
    type J = Dual2<1>;
    let a = Date::EPOCH;
    let (start, end) = (a.add_days(10), a.add_days(375));
    let dc = DayCounter::Act365Fixed;
    let alpha = 365. / 360.;
    let cash = J::from_value(1e18);
    let bond = DatedBondTerms::try_new(
        vec![],
        a.add_days(730),
        100.,
        dc.clone(),
        Compounding::Continuous,
    )
    .unwrap();
    let calendar = Arc::new(BitsetCalendar::null_calendar());
    let zero = FlatForwardCurve::new(a, J::zero());
    for r in [-1e-18, 1e-18] {
        let rate = J::variable(r, 0);
        let curve = FlatForwardCurve::new(a, rate);
        let m = BondRepoMarket {
            bond_discount_curve: &zero,
            bond_curve_dc: &dc,
            repo_discount_curve: &curve,
            repo_curve_dc: &dc,
            ois_discount_curve: Some((&curve, &dc)),
            floating_projection_curve: None,
            historical_rate_fixings: &BTreeMap::new(),
        };
        for index in [
            None,
            Some(BondRepoFloatingIndex::Ibor { fixing_date: start }),
            Some(BondRepoFloatingIndex::Overnight {
                calendar: calendar.clone(),
                overnight_dc: dc.clone(),
            }),
        ] {
            let quote = index.map_or(BondRepoRate::Fixed(rate.exp_m1() / alpha), |index| {
                BondRepoRate::Floating {
                    index,
                    spread: J::zero(),
                    gearing: J::one(),
                }
            });
            let mark = DatedBondRepo::try_new(
                bond.clone(),
                start,
                end,
                J::from_value(1e16),
                RepoPurchaseCash::Explicit(cash),
                quote,
                DayCounter::Act360,
                false,
            )
            .unwrap()
            .price_discounting(&m)
            .unwrap();
            let implied = mark.implied_repo_rate.unwrap();
            close(mark.net_npv.val, 0., 1e-14, "matched cash");
            for q in [implied, mark.effective_repo_rate] {
                close(q.val / r * alpha, 1., 1e-14, "Act/360 simple rate");
                close(q.d1[0] * alpha, 1., 1e-14, "rate delta");
                close(q.d2[0][0] * alpha, 1., 1e-14, "rate gamma");
            }
            close(
                mark.specialness_spread_over_ois.unwrap().val,
                0.,
                1e-32,
                "matched OIS",
            );
        }
        for kind in [
            BondTrsFundingRate::FloatingIbor,
            BondTrsFundingRate::FloatingOis {
                calendar: calendar.clone(),
                overnight_dc: dc.clone(),
            },
        ] {
            let leg = BondTrsFundingLeg::from_valuation_schedule(
                &[start, end],
                &[end],
                kind,
                J::zero(),
                J::one(),
                DayCounter::Act360,
                BondTrsFundingNotional::Fixed(cash),
            )
            .unwrap();
            let mark = DatedBondTrs::try_new(
                bond.clone(),
                calendar.clone(),
                J::from_value(100.),
                Some(BondTrsPriceQuote::Dirty(J::from_value(100.))),
                BondTrsPriceConvention::Dirty,
                vec![start, end],
                vec![end],
                false,
                false,
                leg,
            )
            .unwrap()
            .price(&BondTrsMarket {
                bond_discount_curve: &zero,
                bond_curve_dc: &dc,
                bond_income_curve: None,
                funding_discount_curve: &zero,
                funding_discount_dc: &dc,
                funding_projection_curve: Some((&curve, &dc)),
                credit: BondCreditParams::default_free(),
                fx: None,
                historical_bond_prices: &BTreeMap::new(),
                historical_funding_fixings: &BTreeMap::new(),
            })
            .unwrap();
            close(mark.net_npv.val, -r * cash.val, 1e-14, "projected funding");
            close(mark.net_npv.d1[0] / cash.val, -1., 1e-14, "funding delta");
            close(
                mark.net_npv.d2[0][0] / cash.val,
                -1.,
                1e-14,
                "funding gamma",
            );
        }
    }
}
