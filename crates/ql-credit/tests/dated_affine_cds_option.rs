use ql_credit::{
    AffineCdsConvention, AffineCdsOptionAccuracy, AffineCdsOptionError, AffineCondition,
    AffineCondition::{Alive, State},
    AffineSurvivalError, AffineTail, CdsDefaultPayment, CdsDefaultPremium, CdsOptionDefault,
    CdsPremiumEntitlement, CirIntensity, DatedAffineCdsOption, DatedAffineSurvival, DatedCds,
    DefaultProbabilityTermStructure, IsdaDiscount, ProtectionSide,
    ProtectionSide::{Buyer, Seller},
    SurvivalProbabilityCurve, price_dated_affine_cds, price_dated_affine_cds_option,
};
use ql_curves::FlatForwardCurve;
use ql_time::{
    BitsetCalendar,
    BusinessDayConvention::{Following, Unadjusted},
    Date, DayCounter, Schedule,
};
use std::sync::Arc;
fn d(offset: i32) -> Date {
    Date::from_ymd(2025, 1, 2).unwrap().add_days(offset)
}
fn curve(v: f64, clock: bool) -> DatedAffineSurvival {
    let p = CirIntensity {
        x0: 0.035,
        kappa: 0.2,
        theta: 0.045,
        sigma: v,
    };
    let m = SurvivalProbabilityCurve::new(d(0), vec![15.], vec![0.07]);
    if clock {
        DatedAffineSurvival::time_changed_market(DayCounter::Act365Fixed, p, m, AffineTail::Flat)
            .unwrap()
    } else {
        DatedAffineSurvival::fit_market(DayCounter::Act365Fixed, p, m, AffineTail::Flat).unwrap()
    }
}
fn trade(days: &[i32], book: i32, cash: i32) -> DatedCds {
    let c = Arc::new(BitsetCalendar::null_calendar());
    let s = Schedule {
        dates: days.iter().copied().map(d).collect(),
        is_regular: (1..days.len()).map(|_| false).collect(),
        calendar: c.clone(),
        convention: Unadjusted,
        end_of_month: false,
    };
    DatedCds::try_new_with_day_count(
        &s,
        &c,
        Unadjusted,
        d(book),
        d(days[0]),
        d(cash),
        false,
        false,
        DayCounter::Act365Fixed,
    )
    .unwrap()
}
fn option(k: f64, side: ProtectionSide) -> DatedAffineCdsOption {
    DatedAffineCdsOption {
        exercise: d(1095),
        side,
        notional: 100.,
        running_spread: k,
        upfront: 0.,
        recovery: 0.4,
        pre_exercise: CdsOptionDefault::Knockout,
        include_exercise_today: false,
    }
}
fn convention(real: bool) -> AffineCdsConvention {
    AffineCdsConvention::Contract {
        premium_entitlement: CdsPremiumEntitlement::AccrualEnd,
        default_payment: if real {
            CdsDefaultPayment::AtDefault
        } else {
            CdsDefaultPayment::AtCouponPayment
        },
        default_premium: if real {
            CdsDefaultPremium::ProRata
        } else {
            CdsDefaultPremium::None
        },
    }
}
fn price(
    c: &DatedCds,
    l: &DatedAffineSurvival,
    o: DatedAffineCdsOption,
    when: i32,
    cond: AffineCondition,
    real: bool,
    tol: f64,
) -> ql_credit::AffineCdsOptionValue {
    price_dated_affine_cds_option(
        c,
        &o,
        &IsdaDiscount::Flat(FlatForwardCurve::new(d(when), 0.025)),
        l,
        cond,
        convention(real),
        AffineCdsOptionAccuracy {
            absolute_tolerance: tol,
            max_evaluations: 4000,
        },
    )
    .unwrap()
}
fn close(x: f64, y: f64, t: f64) {
    assert!((x - y).abs() <= t, "{x:.17e} vs {y:.17e} ({t})");
}

#[test]
fn same_forward_different_killed_state_option_and_moving_strike_boundary() {
    let b = trade(&[1095, 1825], 0, 1095);
    let tc = curve(0.275, true);
    let shifted = curve(0.275, false);
    let k = 0.3 * (tc.survival_probability(3.) / tc.survival_probability(5.) - 1.);
    let tol = 4e-8;
    for (model, value) in [(&tc, 1.7984989554613042), (&shifted, 1.2450013413198897)] {
        let pay = price(&b, model, option(k, Buyer), 0, Alive, false, tol);
        let rec = price(&b, model, option(k, Seller), 0, Alive, false, tol);
        // One period: actual QL CIR zero-bond PUT (payer) and CALL (receiver);
        // independent truncated noncentral-gamma moments give these targets.
        close(pay.npv, value, tol);
        close(rec.npv, value, tol);
        close(pay.npv - rec.npv, 0., tol);
        assert_eq!(pay.exercise_boundaries.len(), 1);
    }
    let at = price(&b, &tc, option(k, Buyer), 0, Alive, false, tol);
    close(at.spread_delta.unwrap(), -28.88670771136213, 2e-6);
    close(at.spread_gamma.unwrap(), 775.0003838719621, 3e-7);
    // Holding the trigger fixed would give zero gamma. Re-decide both sides.
    let step = 0.0001;
    let down = price(&b, &tc, option(k - step, Buyer), 0, Alive, false, tol).npv;
    let up = price(&b, &tc, option(k + step, Buyer), 0, Alive, false, tol).npv;
    close(
        (down - 2. * at.npv + up) / (step * step),
        at.spread_gamma.unwrap(),
        0.05,
    );
}

#[test]
fn correct_observation_anchor_and_distinct_preexercise_default_cash() {
    let b = trade(&[1095, 1825], 0, 1095);
    let tc = curve(0.275, true);
    let k = 0.04508213965716818;
    let mut o = option(k, Buyer);
    o.pre_exercise = CdsOptionDefault::PayerAtExercise;
    let at = price(&b, &tc, o, 0, Alive, false, 1e-7);
    close(at.front_end_protection_npv, 10.543753920550216, 3e-12);
    o.pre_exercise = CdsOptionDefault::PayerAtDefault;
    let now = price(&b, &tc, o, 0, Alive, false, 1e-7);
    close(now.front_end_protection_npv, 10.963580335353612, 3e-11);
    close(now.knockout_npv, at.knockout_npv, 1e-12);
    o.pre_exercise = CdsOptionDefault::Knockout;
    let unobserved = price(&b, &tc, o, 365, Alive, false, 1e-7);
    let observed = price(&b, &tc, o, 365, State(0.12), false, 1e-7);
    close(unobserved.npv, 1.9777353023080697, 1e-7);
    close(observed.npv, 3.06379606081779, 1e-7);
    close(observed.exercise_probability, 0.4044332912203265, 2e-12);
    assert_eq!(price(&b, &tc, o, 1095, State(0.12), false, 1e-7).npv, 0.);
    o.include_exercise_today = true;
    let immediate = price(&b, &tc, o, 1095, State(0.12), false, 1e-7);
    assert!(immediate.npv > 0.);
    assert_eq!(immediate.exercise_probability, 1.);
}

#[test]
fn forward_protection_and_booked_upfront_can_create_two_exercise_boundaries() {
    let b = trade(&[1825, 2190], 1095, 1825);
    let mut o = option(0.11, Buyer);
    o.upfront = 0.9155720191585812 / 100. * (0.025_f64 * 2.).exp();
    let tc = curve(0.275, true);
    let v = price(&b, &tc, o, 0, Alive, false, 1e-10);
    // Both endpoints are out of the money. Actual linked/native CDS cash is
    // positive only between these two roots, not throughout either tail.
    assert_eq!(v.exercise_boundaries.len(), 2);
    close(v.exercise_boundaries[0], 0.6358231354739644, 2e-12);
    close(v.exercise_boundaries[1], 0.7371971736642323, 2e-12);
    close(v.exercise_probability, 0.000223152037040958, 2e-15);
    close(v.npv, 1.0268000947988073e-6, 1e-11);
    close(v.spread_gamma.unwrap(), 1.2236849726504173, 5e-10);
    assert!(matches!(
        price_dated_affine_cds_option(
            &b,
            &o,
            &IsdaDiscount::Flat(FlatForwardCurve::new(d(0), 0.025)),
            &tc,
            Alive,
            convention(false),
            AffineCdsOptionAccuracy {
                absolute_tolerance: 1e-10,
                max_evaluations: 2
            }
        ),
        Err(AffineCdsOptionError::Unresolved)
    ));
}

#[test]
fn true_atom_and_thin_but_monetarily_relevant_upper_tail() {
    let b = trade(&[1095, 1825], 0, 1095);
    let m = DatedAffineSurvival::from_shift(
        d(0),
        DayCounter::Act365Fixed,
        CirIntensity {
            x0: 0.035,
            kappa: 0.2,
            theta: 0.,
            sigma: 0.275,
        },
        vec![(d(0), 0.)],
        AffineTail::Flat,
    )
    .unwrap();
    let v = price(&b, &m, option(0., Buyer), 0, Alive, false, 3e-8);
    close(v.npv, 1.0057983578233718, 3e-8);
    close(v.exercise_probability, 1. - 0.8302141022582266, 3e-13);
    assert_eq!(v.spread_gamma, None);
    assert_eq!(v.spread_delta, None);
    let mut high = option(0.12, Buyer);
    high.notional = 1e24;
    let tail = price(&b, &curve(0.02, true), high, 0, Alive, false, 1e-6);
    close(tail.npv, 1.6403617820125108, 1e-6);
    close(tail.exercise_probability, 1.3384064904726724e-21, 6e-33);
    close(tail.spread_gamma.unwrap(), 1_131_429.404_186_192_4, 3e-5);
}

#[test]
fn original_multicoupon_immediate_claim_and_pro_rata_premium_are_both_in_the_exercise_cash() {
    let cds = trade(&[1095, 1255, 1495, 1695, 1825], 1095, 1095);
    let value = price(
        &cds,
        &curve(0.275, true),
        option(0.045, Buyer),
        0,
        Alive,
        true,
        2e-5,
    );
    // Independent time integration with truncated Laplace moments vs direct
    // quadrature of actual DatedCds marks under the killed raw-state density.
    close(value.npv, 1.679984331957515, 2e-5);
    close(value.exercise_probability, 0.255766946897633, 2e-10);
    close(value.exercise_boundaries[0], 0.02924228624937912, 2e-11);
}

#[test]
fn deterministic_state_values_the_forward_and_rejects_receiver_front_end_protection() {
    let contract = trade(&[1095, 1825], 0, 1095);
    let law = curve(0., true);
    let mut o = option(0.03, Buyer);
    let v = price(&contract, &law, o, 0, Alive, false, 1e-8);
    let de = (-0.025_f64 * 5.).exp();
    let se = (-0.07_f64 * 3.).exp();
    let st = (-0.07_f64 * 5.).exp();
    close(v.npv, 100. * de * (0.6 * (se - st) - 0.06 * st), 1e-12);
    close(v.spread_delta.unwrap(), -200. * de * st, 1e-12);
    assert_eq!((v.exercise_probability, v.spread_gamma), (1., Some(0.)));
    o.side = Seller;
    o.pre_exercise = CdsOptionDefault::PayerAtDefault;
    assert!(matches!(
        price_dated_affine_cds_option(
            &contract,
            &o,
            &IsdaDiscount::Flat(FlatForwardCurve::new(d(0), 0.025)),
            &law,
            Alive,
            convention(false),
            AffineCdsOptionAccuracy::default()
        ),
        Err(AffineCdsOptionError::Input)
    ));
}

#[test]
fn isda_half_day_rolled_payments_cover_prior_payment_survival_and_saturday_exercise() {
    let cal = Arc::new(BitsetCalendar::target());
    let origin = Date::from_ymd(2025, 1, 2).unwrap();
    // 2025-01-18 is Saturday (rolls to Monday 2025-01-20);
    // 2025-04-18 is Good Friday (rolls across Easter Monday to Tuesday 2025-04-22).
    let sat_ex = Date::from_ymd(2025, 1, 18).unwrap();
    let mon_pay = Date::from_ymd(2025, 1, 20).unwrap();
    let good_fri = Date::from_ymd(2025, 4, 18).unwrap();
    let easter_tue = Date::from_ymd(2025, 4, 22).unwrap();
    let sched = Schedule {
        dates: vec![origin, sat_ex, good_fri].into(),
        is_regular: vec![false, false].into(),
        calendar: cal.clone(),
        convention: Unadjusted,
        end_of_month: false,
    };
    let cds = DatedCds::try_new_with_day_count(
        &sched,
        &cal,
        Following,
        origin,
        sat_ex,
        mon_pay,
        false,
        false,
        DayCounter::Act360,
    )
    .unwrap();
    assert_eq!(cds.first_payment_date(), mon_pay);
    assert_eq!(cds.maturity(), good_fri);
    assert_eq!(cds.latest_payment_date(), easter_tue);

    let cir = CirIntensity {
        x0: 0.035,
        kappa: 0.25,
        theta: 0.045,
        sigma: 0.275,
    };
    let law_to = |end: Date, tail: AffineTail| {
        let yrs = f64::from(end.days() - origin.days()) / 365.;
        DatedAffineSurvival::fit_market(
            DayCounter::Act365Fixed,
            cir,
            SurvivalProbabilityCurve::new(origin, vec![yrs], vec![0.07]),
            tail,
        )
        .unwrap()
    };
    let disc = IsdaDiscount::Flat(FlatForwardCurve::new(origin, 0.025));
    let opt = DatedAffineCdsOption {
        exercise: sat_ex,
        side: Buyer,
        notional: 100.,
        running_spread: 0.05,
        upfront: 0.,
        recovery: 0.4,
        pre_exercise: CdsOptionDefault::Knockout,
        include_exercise_today: false,
    };
    let acc = AffineCdsOptionAccuracy {
        absolute_tolerance: 1e-8,
        max_evaluations: 4096,
    };

    // Reject curve ending at unrolled maturity (2025-04-18) fails IsdaHalfDay
    // because coupon survival and AoD reach latest_payment_date - 1 (2025-04-21),
    // while AccrualEnd contractual convention succeeds on the same curve.
    let reject_at_mat = law_to(cds.maturity(), AffineTail::Reject);
    assert!(matches!(
        price_dated_affine_cds_option(
            &cds,
            &opt,
            &disc,
            &reject_at_mat,
            Alive,
            AffineCdsConvention::IsdaHalfDay,
            acc,
        ),
        Err(AffineCdsOptionError::Survival(AffineSurvivalError::Range))
    ));
    assert!(
        price_dated_affine_cds_option(
            &cds,
            &opt,
            &disc,
            &reject_at_mat,
            Alive,
            convention(true),
            acc,
        )
        .is_ok()
    );

    // Reject curve ending at latest_payment_date - 1 (2025-04-21) succeeds under
    // IsdaHalfDay (funding discount at 2025-04-22 needs no survival past 2025-04-21)
    // and matches AffineTail::Flat with the identical pillar.
    let prior_pay = cds.latest_payment_date().add_days(-1);
    let reject_at_prior = law_to(prior_pay, AffineTail::Reject);
    let flat_at_prior = law_to(prior_pay, AffineTail::Flat);
    let v_reject = price_dated_affine_cds_option(
        &cds,
        &opt,
        &disc,
        &reject_at_prior,
        Alive,
        AffineCdsConvention::IsdaHalfDay,
        acc,
    )
    .unwrap();
    let v_flat = price_dated_affine_cds_option(
        &cds,
        &opt,
        &disc,
        &flat_at_prior,
        Alive,
        AffineCdsConvention::IsdaHalfDay,
        acc,
    )
    .unwrap();
    assert_eq!(v_reject, v_flat);
    assert!(v_reject.npv > 0.);

    // Central finite differences in running strike verify moving-boundary delta
    // on Saturday exercise with Monday rolled coupon payment and 4-day Easter roll.
    let h = 2e-5;
    let mut lo = opt;
    lo.running_spread -= h;
    let mut hi = opt;
    hi.running_spread += h;
    let v_lo = price_dated_affine_cds_option(
        &cds,
        &lo,
        &disc,
        &flat_at_prior,
        Alive,
        AffineCdsConvention::IsdaHalfDay,
        acc,
    )
    .unwrap();
    let v_hi = price_dated_affine_cds_option(
        &cds,
        &hi,
        &disc,
        &flat_at_prior,
        Alive,
        AffineCdsConvention::IsdaHalfDay,
        acc,
    )
    .unwrap();
    close(
        (v_hi.npv - v_lo.npv) / (2. * h),
        v_flat.spread_delta.unwrap(),
        5e-6,
    );

    // With a forward protection gap to a Good Friday maturity rolling 4 days across
    // Easter Monday (2029-03-30 -> 2029-04-03), the upper state tail is resolved and
    // moving-boundary spread_gamma matches central finite differences.
    let gap_ex = Date::from_ymd(2027, 1, 16).unwrap();
    let gap_start = Date::from_ymd(2028, 12, 20).unwrap();
    let gap_good_fri = Date::from_ymd(2029, 3, 30).unwrap();
    let gap_sched = Schedule {
        dates: vec![gap_start, gap_good_fri].into(),
        is_regular: vec![false].into(),
        calendar: cal.clone(),
        convention: Unadjusted,
        end_of_month: false,
    };
    let gap_cds = DatedCds::try_new_with_day_count(
        &gap_sched,
        &cal,
        Following,
        origin,
        gap_start,
        gap_start,
        false,
        false,
        DayCounter::Act360,
    )
    .unwrap();
    assert_eq!(
        gap_cds.latest_payment_date(),
        Date::from_ymd(2029, 4, 3).unwrap()
    );
    let gap_yrs =
        f64::from(gap_cds.latest_payment_date().add_days(-1).days() - origin.days()) / 365.;
    let gap_law = DatedAffineSurvival::time_changed_market(
        DayCounter::Act365Fixed,
        CirIntensity {
            x0: 0.035,
            kappa: 0.2,
            theta: 0.045,
            sigma: 0.275,
        },
        SurvivalProbabilityCurve::new(origin, vec![gap_yrs], vec![0.07]),
        AffineTail::Reject,
    )
    .unwrap();
    let mut gap_opt = opt;
    gap_opt.exercise = gap_ex;
    gap_opt.running_spread = 0.04;
    gap_opt.upfront = 0.005;
    let gap_acc = AffineCdsOptionAccuracy {
        absolute_tolerance: 1e-7,
        max_evaluations: 4096,
    };
    let g_mid = price_dated_affine_cds_option(
        &gap_cds,
        &gap_opt,
        &disc,
        &gap_law,
        Alive,
        AffineCdsConvention::IsdaHalfDay,
        gap_acc,
    )
    .unwrap();
    let hg = 1e-4;
    let mut glo = gap_opt;
    glo.running_spread -= hg;
    let mut ghi = gap_opt;
    ghi.running_spread += hg;
    let g_lo = price_dated_affine_cds_option(
        &gap_cds,
        &glo,
        &disc,
        &gap_law,
        Alive,
        AffineCdsConvention::IsdaHalfDay,
        gap_acc,
    )
    .unwrap();
    let g_hi = price_dated_affine_cds_option(
        &gap_cds,
        &ghi,
        &disc,
        &gap_law,
        Alive,
        AffineCdsConvention::IsdaHalfDay,
        gap_acc,
    )
    .unwrap();
    close(
        (g_lo.npv - 2. * g_mid.npv + g_hi.npv) / (hg * hg),
        g_mid.spread_gamma.unwrap(),
        0.05,
    );

    // Tower-law payer-receiver parity on a forward-starting IsdaHalfDay CDS
    // whose Easter maturity rolls by 4 calendar days.
    let sun_start = sat_ex.add_days(1);
    let fwd_sched = Schedule {
        dates: vec![sun_start, good_fri].into(),
        is_regular: vec![false].into(),
        calendar: cal.clone(),
        convention: Unadjusted,
        end_of_month: false,
    };
    let fwd_cds = DatedCds::try_new_with_day_count(
        &fwd_sched,
        &cal,
        Following,
        origin,
        sun_start,
        mon_pay,
        false,
        false,
        DayCounter::Act360,
    )
    .unwrap();
    let payer = price_dated_affine_cds_option(
        &fwd_cds,
        &opt,
        &disc,
        &reject_at_prior,
        Alive,
        AffineCdsConvention::IsdaHalfDay,
        acc,
    )
    .unwrap();
    let mut rec_opt = opt;
    rec_opt.side = Seller;
    let receiver = price_dated_affine_cds_option(
        &fwd_cds,
        &rec_opt,
        &disc,
        &reject_at_prior,
        Alive,
        AffineCdsConvention::IsdaHalfDay,
        acc,
    )
    .unwrap();
    let fwd = price_dated_affine_cds(
        &fwd_cds,
        Buyer,
        opt.notional,
        opt.running_spread,
        opt.upfront,
        opt.recovery,
        &disc,
        &reject_at_prior,
        Alive,
        AffineCdsConvention::IsdaHalfDay,
        false,
    )
    .unwrap();
    close(payer.npv - receiver.npv, fwd.npv, 2e-8);
}

#[test]
fn forward_gap_controls_the_curvature_bound_before_the_state_tail() {
    // All nonconstant survival terms start after a long protection gap.
    let start = 1095 + 273;
    let end = start + 730;
    let c = trade(&[start, end], 0, start);
    let law = curve(0.75, true);
    let k = 0.04;
    let at = |side| price(&c, &law, option(k, side), 0, Alive, false, 1e-7);
    let (p, r) = (at(Buyer), at(Seller));
    let df = (-0.025 * end as f64 / 365.).exp();
    let q = |day: i32| (-0.07 * day as f64 / 365.).exp();
    // Two annual accrual units, all default cash deferred to the coupon date.
    let fwd = 100. * df * (0.6 * (q(start) - q(end)) - 2. * k * q(end));
    close(p.npv - r.npv, fwd, 2e-7);
    close(
        p.spread_delta.unwrap() - r.spread_delta.unwrap(),
        -200. * df * q(end),
        2e-5,
    );
    close(p.exercise_probability + r.exercise_probability, 1., 5e-14);
}

#[test]
fn short_expiry_keeps_calendar_days_before_and_after_exercise() {
    for n in [548, 7300, 36500] {
        let cds = trade(&[n + 1, n + 2], n, n + 1);
        let disc = IsdaDiscount::Flat(FlatForwardCurve::new(d(n), 0.));
        let law = DatedAffineSurvival::from_shift(
            d(0),
            DayCounter::Act365Fixed,
            CirIntensity {
                x0: 365.,
                kappa: 365.,
                theta: 0.,
                sigma: 0.,
            },
            vec![(d(0), 0.)],
            AffineTail::Flat,
        )
        .unwrap();
        // Conditional hazard is 365 exp(−365t) with t measured from today.
        let s1 = (-1_f64).exp_m1().exp();
        let s2 = (-2_f64).exp_m1().exp();
        for when in [
            CdsOptionDefault::PayerAtDefault,
            CdsOptionDefault::PayerAtExercise,
        ] {
            let mut o = option(0., Buyer);
            o.exercise = d(n + 1);
            o.pre_exercise = when;
            let v = price_dated_affine_cds_option(
                &cds,
                &o,
                &disc,
                &law,
                State(365.),
                convention(false),
                Default::default(),
            )
            .unwrap();
            close(v.front_end_protection_npv, 60. * (1. - s1), 2e-14);
            close(v.knockout_npv, 60. * (s1 - s2), 2e-14);
            close(v.npv, 60. * (1. - s2), 3e-14);
        }
    }
}

#[test]
fn fast_mean_reversion_keeps_the_central_gamma_law_and_the_zero_shape_atom() {
    let cds = trade(&[1095, 1460], 0, 1095);
    let law = |x0, theta| {
        DatedAffineSurvival::from_shift(
            d(0),
            DayCounter::Act365Fixed,
            CirIntensity {
                x0,
                kappa: 256.,
                theta,
                sigma: 1.,
            },
            vec![(d(0), 0.)],
            AffineTail::Flat,
        )
        .unwrap()
    };
    // The survivor Poisson mean is 7.33e−333. Shape one leaves an
    // exponential state. Integrate the one-year affine payoff above the
    // exercise threshold and tilt its tail by the bond loading.
    let gamma = law(0.05, 1. / 512.);
    let k = 0.0011730111965623012;
    let pay = price(&cds, &gamma, option(k, Buyer), 0, Alive, false, 1e-9);
    let rec = price(&cds, &gamma, option(k, Seller), 0, Alive, false, 1e-9);
    close(pay.npv, 0.00015145475983112143, 2e-14);
    close(rec.npv, 0.00015145475982552904, 2e-14);
    close(pay.exercise_probability, 0.36788084449926386, 3e-13);
    close(
        pay.exercise_probability + rec.exercise_probability,
        1.,
        2e-14,
    );
    close(pay.spread_delta.unwrap(), -33.02174385612612, 2e-10);
    close(rec.spread_delta.unwrap(), 56.741_004_821_754_61, 2e-10);
    close(pay.spread_gamma.unwrap(), 7_199_799.383_998_944, 3e-5);
    let discount = (-0.1_f64).exp();
    let s = gamma.survival_probability(3.);
    let t = gamma.survival_probability(4.);
    close(
        pay.npv - rec.npv,
        100. * discount * (0.6 * (s - t) - k * t),
        3e-14,
    );
    let zero = law(0.05, 0.);
    let contract = price(&cds, &zero, option(0.01, Seller), 0, Alive, false, 1e-9);
    close(
        contract.npv,
        discount * zero.survival_probability(3.),
        3e-15,
    );
    assert_eq!(contract.exercise_probability, 1.);
    assert!(contract.omitted_probability_bound > 0. && contract.estimated_error <= 1e-9);
    assert_eq!(contract.spread_gamma, None);
    let tie = price(&cds, &zero, option(0., Buyer), 0, Alive, false, 1e-9);
    assert_eq!((tie.exercise_probability, tie.spread_delta), (0., None));
    let exact = price(
        &cds,
        &law(0., 0.),
        option(0.01, Seller),
        0,
        Alive,
        false,
        1e-9,
    );
    assert_eq!(
        (exact.omitted_probability_bound, exact.spread_gamma),
        (0., Some(0.))
    );
}
