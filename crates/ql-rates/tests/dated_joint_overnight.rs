mod common;

use common::close;
use ql_curves::{FixingBasis, FixingPolicy, FlatForwardCurve, IndexFixings, RateIndex};
use ql_instruments::{
    IndexMarket, OvernightConvention, OvernightCoupon, OvernightLocalBounds,
    OvernightLocalProjection, SwapValuationDates,
};
use ql_rates::{
    DatedJointOvernightCoupon, JointOvernightError, LocalRfrJointModel, OptionletModel,
};
use ql_time::{Date, DayCounter as Dc};
use std::sync::Arc;
fn d(day: u8) -> Date {
    Date::from_ymd(2024, 7, day).unwrap()
}
fn model(rho: f64) -> LocalRfrJointModel {
    LocalRfrJointModel {
        marginal: OptionletModel::Normal,
        correlation: rho,
        floor: 0.021,
        cap: 0.049,
    }
}
fn coupon(idx: &Arc<RateIndex>, cut: usize, inside: bool) -> OvernightCoupon {
    OvernightCoupon::resolve(
        idx.clone(),
        d(11),
        d(16),
        d(17),
        Dc::Act365Fixed,
        OvernightConvention {
            lockout_days: cut,
            daily_spread: inside,
            ..Default::default()
        },
    )
    .unwrap()
}
#[test]
fn actual_lockout_reuses_the_payment_measure_draw_not_just_its_marginal() {
    let idx = Arc::new(RateIndex::sofr());
    let h = IndexFixings::try_new(&idx, vec![(d(11), 0.014), (d(12), 0.08)]).unwrap();
    // Projection is not an input to this model: the marginal means are supplied explicitly.
    let inaccessible = FlatForwardCurve::new(d(31), 0.04);
    let m = IndexMarket {
        as_of: d(10),
        history: &h,
        policy: FixingPolicy::default(),
        forward: &inaccessible,
        curve_clock: &Dc::Act365Fixed,
    };
    let annualizer = 365. / 360.;
    let discount = FlatForwardCurve::new(d(10), -0.982f64.ln() * 365. / 7.);
    for (cut, rho, expected, calls) in [
        (0, 0.65, 66_245.492_572, 3),
        (1, 0.65, 71_488.831_661, 2),
        (1, 0., 71_488.614_460, 2),
    ] {
        let trade =
            DatedJointOvernightCoupon::new(coupon(&idx, cut, false), 1e8, 1.25, 0.0015).unwrap();
        let mut visited = Vec::new();
        let value = trade
            .npv(
                &m,
                &discount,
                &Dc::Act365Fixed,
                SwapValuationDates::at(d(10)),
                model(rho),
                |obs| {
                    visited.push(obs.fixing_date);
                    match obs.fixing_date.day() {
                        11 => Some((0.032, 0.031)),
                        12 => Some((0.054, 0.025)),
                        15 => Some((0.006, 0.036)),
                        _ => None,
                    }
                },
            )
            .unwrap();
        assert_eq!(visited, [d(11), d(12), d(15)][..calls]);
        // Independent oracle uses ACT360 contractual accrual; here the coupon
        // accrues on ACT365F but the index normalization remains 5/360.
        close(value * annualizer, expected, 1e-6);
    }
}
#[test]
fn published_lockout_and_inside_spread_match_exact_contractual_cash() {
    let idx = Arc::new(RateIndex::sofr());
    let h = IndexFixings::try_new(&idx, vec![(d(11), 0.014), (d(12), 0.08)]).unwrap();
    let inaccessible = FlatForwardCurve::new(d(31), 0.04);
    for inside in [false, true] {
        let c = coupon(&idx, 1, inside);
        let trade = DatedJointOvernightCoupon::new(c.clone(), 1e8, -1.25, 0.015).unwrap();
        for (dt, visits) in [(12, 1), (15, 0)] {
            let m = IndexMarket {
                as_of: d(dt),
                history: &h,
                policy: FixingPolicy {
                    basis: FixingBasis::PublicationDate,
                    ..Default::default()
                },
                forward: &inaccessible,
                curve_clock: &Dc::Act365Fixed,
            };
            let mut n = 0;
            let cash = trade
                .cash(&m, model(0.65), |obs| {
                    assert_eq!(obs.fixing_date, d(12));
                    n += 1;
                    Some((0.08, 0.))
                })
                .unwrap();
            assert_eq!(n, visits);
            assert_eq!(cash.all_known, visits == 0);
            let fm = IndexMarket { as_of: d(15), ..m };
            let exact = c
                .local_bounded_value(
                    &fm,
                    1e8,
                    -1.25,
                    0.015,
                    OvernightLocalBounds::Collar {
                        floor: 0.021,
                        cap: 0.049,
                    },
                    OvernightLocalProjection::KnownOnly,
                )
                .unwrap();
            close(cash.amount, exact.bounded_amount, 1e-8);
        }
        let empty = IndexFixings::empty(&idx);
        let m = IndexMarket {
            as_of: d(10),
            history: &empty,
            policy: Default::default(),
            forward: &inaccessible,
            curve_clock: &Dc::Act365Fixed,
        };
        assert_eq!(
            trade.cash(&m, model(0.5), |_| None),
            Err(JointOvernightError::MissingMarginal(d(11)))
        );
        let m = IndexMarket { as_of: d(17), ..m };
        let curve = FlatForwardCurve::new(d(17), 0.);
        assert_eq!(
            trade
                .npv(
                    &m,
                    &curve,
                    &Dc::Act365Fixed,
                    SwapValuationDates::at(d(17)),
                    model(0.5),
                    |_| panic!("settled")
                )
                .unwrap(),
            0.
        );
    }
}

#[test]
fn stochastic_inside_spread_matches_direct_pathwise_integration() {
    let idx = Arc::new(RateIndex::sofr());
    let h = IndexFixings::empty(&idx);
    let yc = FlatForwardCurve::new(d(31), 0.);
    let m = IndexMarket {
        as_of: d(10),
        history: &h,
        policy: Default::default(),
        forward: &yc,
        curve_clock: &Dc::Act365Fixed,
    };
    for (normal, cut, expected) in [
        (true, 1, 76764.78296034066),
        (true, 0, 71489.97031616427),
        (false, 1, 75570.07581415458),
        (false, 0, 69139.89503849903),
    ] {
        let c = DatedJointOvernightCoupon::new(coupon(&idx, cut, true), 1e8, 1.25, 0.015).unwrap();
        let mut modl = model(0.65);
        if !normal {
            modl.marginal = OptionletModel::ShiftedLognormal { shift: 0.03 };
        }
        let cash = c
            .cash(&m, modl, |o| {
                let at = match o.fixing_date.day() {
                    11 => 0,
                    12 => 1,
                    _ => 2,
                };
                Some((
                    [0.032, 0.054, 0.006][at],
                    if normal {
                        [0.031, 0.025, 0.036][at]
                    } else {
                        [0.5, 0.35, 0.69][at]
                    },
                ))
            })
            .unwrap();
        close(cash.amount, expected, 1e-6);
        let fixed = c
            .cash(
                &m,
                LocalRfrJointModel {
                    floor: 0.03,
                    cap: 0.03,
                    ..modl
                },
                |_| panic!("fixed bound"),
            )
            .unwrap();
        let e = (1f64 + 0.03 / 360.).powi(2) * (1. + 0.09 / 360.) - 1.;
        close(
            fixed.amount,
            1.25 * (e / (5. / 360.)) * (5. / 365.) * 1e8,
            1e-7,
        );
    }
}

#[test]
fn structural_bounds_need_no_unused_fixing_or_volatility() {
    use ql_rates::{
        DatedCapFloorStrike, DatedOvernightOption, OvernightOptionPosition, OvernightOptionVol,
        OvernightVolInput,
    };
    let idx = Arc::new(RateIndex::sofr());
    let h = IndexFixings::empty(&idx);
    let f = FlatForwardCurve::new(d(31), 0.04);
    let m = IndexMarket {
        as_of: d(15),
        policy: Default::default(),
        history: &h,
        forward: &f,
        curve_clock: &Dc::Act365Fixed,
    };
    let c = coupon(&idx, 0, false);
    let fixed = DatedOvernightOption::new(
        c.clone(),
        1e8,
        1.25,
        0.003,
        DatedCapFloorStrike::Collar {
            floor: 0.03,
            cap: 0.03,
        },
        OvernightOptionPosition::Covered,
    )
    .unwrap();
    let vs = OvernightOptionVol {
        model: OptionletModel::Normal,
        input: OvernightVolInput::Effective,
        reference_date: d(9),
        clock: &Dc::Act365Fixed,
    };
    let cash = fixed.cash(&m, vs, |_, _| panic!("fixed amount")).unwrap();
    assert!(cash.all_known && cash.underlying_rate.is_none());
    check_fixed(cash.amount, 1e8 * 5. / 365. * 0.03);
    let model = LocalRfrJointModel {
        floor: -0.04,
        cap: -0.012,
        correlation: 0.65,
        marginal: OptionletModel::ShiftedLognormal { shift: 0.02 },
    };
    let joint = DatedJointOvernightCoupon::new(coupon(&idx, 1, true), 1e8, -1.5, 0.009).unwrap();
    let m = IndexMarket { as_of: d(10), ..m };
    let x = joint
        .cash(&m, model, |_| panic!("strike below support"))
        .unwrap();
    let growth = (2. * (-0.012f64 / 360.).ln_1p() + (-0.012f64 * 3. / 360.).ln_1p()).exp_m1();
    check_fixed(x.amount, -1.5 * growth / (5. / 360.) * (5. / 365.) * 1e8);
    fn check_fixed(a: f64, b: f64) {
        assert!((a - b).abs() < 1e-8, "{a} vs {b}");
    }
}

#[test]
fn cdi_clips_effective_annual_quotes_before_business_day_compounding() {
    let index = Arc::new(RateIndex::cdi());
    let c = coupon(&index, 2, true);
    let history = IndexFixings::try_new(&index, vec![(d(11), 0.025)]).unwrap();
    let curve = FlatForwardCurve::new(d(31), 0.);
    let m = IndexMarket {
        as_of: d(17),
        history: &history,
        forward: &curve,
        curve_clock: &Dc::Act365Fixed,
        policy: Default::default(),
    };
    let plain = c
        .local_bounded_value(
            &m,
            1e8,
            -1.25,
            0.015,
            OvernightLocalBounds::Collar {
                floor: 0.021,
                cap: 0.049,
            },
            OvernightLocalProjection::KnownOnly,
        )
        .unwrap();
    let trade = DatedJointOvernightCoupon::new(c, 1e8, -1.25, 0.015).unwrap();
    let known = trade
        .cash(&m, model(0.65), |_| panic!("published"))
        .unwrap();
    let fixed = trade
        .cash(
            &m,
            LocalRfrJointModel {
                floor: 0.04,
                cap: 0.04,
                ..model(0.65)
            },
            |_| panic!("constant"),
        )
        .unwrap();
    assert!(known.all_known && fixed.all_known);
    close(known.amount, plain.bounded_amount, 2e-9);
    close(fixed.amount, plain.bounded_amount, 2e-9);
}

#[test]
fn stochastic_cdi_uses_one_draw_per_anchor_and_the_full_fractional_power() {
    let index = Arc::new(RateIndex::cdi());
    let h = IndexFixings::empty(&index);
    let curve = FlatForwardCurve::new(d(31), 0.);
    let m = IndexMarket {
        as_of: d(10),
        history: &h,
        forward: &curve,
        curve_clock: &Dc::Act365Fixed,
        policy: Default::default(),
    };
    // Direct one- and two-dimensional Gaussian integrations split at
    // both clipping thresholds. Cutoff one reuses the second draw.
    for (marginal, sd, expected) in [
        (
            OptionletModel::Normal,
            [0.031, 0.025],
            [-73463.42148788782, -65560.68407417154],
        ),
        (
            OptionletModel::ShiftedLognormal { shift: 0.003 },
            [0.5, 0.35],
            [-76560.23960932476, -68533.7979907338],
        ),
    ] {
        for cut in [1, 2] {
            let c = DatedJointOvernightCoupon::new(coupon(&index, cut, true), 1e8, -1.25, 0.015)
                .unwrap();
            let mut calls = 0;
            let v = c
                .cash(
                    &m,
                    LocalRfrJointModel {
                        marginal,
                        ..model(0.65)
                    },
                    |_| {
                        let value = ([0.032, 0.054][calls], sd[calls]);
                        calls += 1;
                        Some(value)
                    },
                )
                .unwrap();
            assert_eq!(calls, 3 - cut);
            assert!(!v.all_known);
            close(v.amount, expected[cut - 1], 1e-8);
        }
    }
}

#[test]
fn a_daily_spread_needs_positive_applied_factors_only() {
    let index = Arc::new(RateIndex::sofr());
    let c = DatedJointOvernightCoupon::new(coupon(&index, 0, true), 1e6, 1., -400.).unwrap();
    let curve = FlatForwardCurve::new(d(31), 0.);
    let h = IndexFixings::empty(&index);
    let m = IndexMarket {
        as_of: d(10),
        history: &h,
        forward: &curve,
        curve_clock: &Dc::Act365Fixed,
        policy: Default::default(),
    };
    let v = c
        .cash(
            &m,
            LocalRfrJointModel {
                floor: -0.01,
                cap: 0.01,
                ..model(0.65)
            },
            |_| Some((400., 0.)),
        )
        .unwrap();
    assert_eq!(v.amount, 0.);
    assert!(!v.all_known);
}

#[test]
fn external_spread_leaves_the_second_order_term_of_two_deterministic_resets() {
    let index = Arc::new(
        RateIndex::overnight(
            "ON",
            Arc::new(ql_time::BitsetCalendar::null_calendar()),
            0,
            0,
            Dc::Act365Fixed,
        )
        .unwrap(),
    );
    let c = OvernightCoupon::resolve(
        index.clone(),
        d(11),
        d(13),
        d(14),
        Dc::Act365Fixed,
        OvernightConvention::default(),
    )
    .unwrap();
    let z = FlatForwardCurve::new(d(10), 0.);
    for r in [-1e-16, 1e-16] {
        let h = IndexFixings::try_new(&index, vec![(d(11), r), (d(12), r)]).unwrap();
        let trade = DatedJointOvernightCoupon::new(c.clone(), 1e40, 1., -r).unwrap();
        for as_of in [d(10), d(13)] {
            let m = IndexMarket {
                as_of,
                policy: Default::default(),
                history: &h,
                forward: &z,
                curve_clock: &Dc::Act365Fixed,
            };
            for (floor, cap) in [(r, r), (-0.2, 0.2)] {
                let v = trade
                    .cash(
                        &m,
                        LocalRfrJointModel {
                            floor,
                            cap,
                            ..model(0.5)
                        },
                        |_| Some((r, 0.)),
                    )
                    .unwrap();
                assert_eq!(v.all_known, as_of == d(13) || floor == cap);
                close(v.amount, 1e40 * (r / 365.).powi(2), 1e-9);
            }
        }
    }
}

#[test]
fn repeated_near_deterministic_shifted_fixing_preserves_the_variance_term() {
    let idx = Arc::new(RateIndex::sofr());
    let c = OvernightCoupon::resolve(
        idx.clone(),
        d(11),
        d(15),
        d(15),
        Dc::Act360,
        OvernightConvention {
            lockout_days: 1,
            ..Default::default()
        },
    )
    .unwrap();
    let market = IndexMarket {
        as_of: d(10),
        history: &IndexFixings::empty(&idx),
        policy: Default::default(),
        forward: &(),
        curve_clock: &Dc::Act365Fixed,
    };
    let m = LocalRfrJointModel {
        floor: -0.05,
        cap: 0.05,
        marginal: OptionletModel::ShiftedLognormal { shift: 0.05 },
        correlation: 0.5,
    };
    let trade = DatedJointOvernightCoupon::new(c, 1e24, 1., 0.).unwrap();
    let mut visits = 0;
    let cash = trade
        .cash(&market, m, |obs| {
            visits += 1;
            assert_eq!(obs.fixing_date, d(11));
            Some((0., 1e-8))
        })
        .unwrap();
    assert_eq!(visits, 1);
    // E[(1+w1 X)(1+w2 X)-1] = w1*w2*Var(X). The upper cap is
    // over 69 million standard deviations away in log coordinates.
    let expected = 1e24 * 3. / (360. * 360.) * 0.05 * 0.05 * 1e-16f64.exp_m1();
    close(cash.amount, expected, 1e-13);
}
