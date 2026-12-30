use ql_ad::{Dual, Real};
use ql_credit::{
    DatedSyntheticTranche, ProtectionSide, SyntheticTrancheTerms, TrancheError, TrancheGrid,
    TrancheHistory, TrancheLossEvent, TrancheLossLaw, TranchePremiumTiming,
    TrancheProtectionTiming,
};
use ql_curves::{FixedCouponPeriod, FlatForwardCurve, SwapValuationDates};
use ql_time::{Date, DayCounter};

fn day(i: i32) -> Date {
    Date::from_ymd(2025, 1, 2).unwrap().add_days(i)
}
fn period(a: i32, b: i32, pay: i32) -> FixedCouponPeriod {
    FixedCouponPeriod {
        accrual_start: day(a),
        accrual_end: day(b),
        reference_start: day(a),
        reference_end: day(b),
        payment_date: day(pay),
        fraction: (b - a) as f64 / 360.,
    }
}
fn terms(a: f64, d: f64) -> SyntheticTrancheTerms<f64> {
    SyntheticTrancheTerms {
        attachment: a,
        detachment: d,
        participation: 1.,
        side: ProtectionSide::Buyer,
        protection_start: day(0),
        protection_end: day(365),
        running_spread: 0.015,
        upfront_fraction: 0.04,
        upfront_date: day(0),
        accrual_on_default: false,
    }
}
fn close(x: f64, y: f64, t: f64) {
    assert!(
        (x - y).abs() <= t,
        "{x:.16e} != {y:.16e}, tolerance {t:.3e}"
    );
}
fn dates(t: i32) -> SwapValuationDates {
    SwapValuationDates {
        settlement: day(t),
        npv_date: day(t),
        include_settlement_payments: true,
    }
}
fn event(day_at: i32, paid: i32, loss: f64) -> TrancheLossEvent<f64> {
    TrancheLossEvent {
        event: day(day_at),
        order: 0,
        settlement: day(paid),
        loss,
    }
}

// Exhaustively enumerate exact independent LGDs in original pool units,
// conditional on the supplied survivor set at evaluation.
struct Exact {
    date: Date,
    n: usize,
}
impl TrancheLossLaw<f64> for Exact {
    fn reference_date(&self) -> Date {
        self.date
    }
    fn expected_layer_loss(&self, at: Date, a: f64, d: f64) -> Result<f64, TrancheError> {
        assert!(at >= self.date);
        let t = f64::from(at.days() - self.date.days()) / 365.;
        let mut sum = 0.;
        let loss = [0.12, 0.18, 0.30];
        let hazard = [0.018, 0.041, 0.09];
        for i in 0..1 << self.n {
            let (mut prob, mut l) = (1., 0.);
            for j in 0..self.n {
                let q = -(-hazard[j] * t).exp_m1();
                if i & (1 << j) == 0 {
                    prob *= 1. - q;
                } else {
                    prob *= q;
                    l += loss[j];
                }
            }
            sum += prob * (l - a).clamp(0., d - a);
        }
        Ok(sum)
    }
}

#[test]
fn fresh_cpp_and_paid_versus_pending_historical_tranche_cash() {
    let periods = vec![
        period(0, 90, 90),
        period(90, 181, 181),
        period(181, 300, 300),
        period(300, 365, 365),
    ];
    for (t, settled, expected_pv, remaining, premium, protection) in [
        (
            0,
            None,
            0.44328405917254554,
            30.,
            0.427_323_296_598_375,
            2.0706073557709206,
        ),
        (
            117,
            Some(75),
            0.278594527679,
            10.,
            0.110147890405,
            0.388742418084,
        ),
        (
            117,
            Some(153),
            20.215570748998,
            10.,
            0.110147890405,
            20.3257186394,
        ),
    ] {
        let history = TrancheHistory::new(
            day(t),
            100.,
            settled.map_or_else(Vec::new, |s| vec![event(61, s, 0.30)]),
        )
        .unwrap();
        let nc = Exact {
            date: day(t),
            n: if settled.is_some() { 2 } else { 3 },
        };
        let dcurve = FlatForwardCurve::new(day(t), 0.032);
        for side in [ProtectionSide::Seller, ProtectionSide::Buyer] {
            let tr = DatedSyntheticTranche::from_periods(
                periods.clone(),
                DayCounter::Act360,
                SyntheticTrancheTerms {
                    side,
                    ..terms(0.1, 0.4)
                },
            )
            .unwrap();
            let v = tr
                .price(
                    &history,
                    &nc,
                    &dcurve,
                    &DayCounter::Act365Fixed,
                    dates(t),
                    TrancheGrid::default(),
                )
                .unwrap();
            let signed = if side == ProtectionSide::Buyer {
                expected_pv
            } else {
                -expected_pv
            };
            close(v.npv, signed, 2e-9);
            close(v.remaining_notional, remaining, 9e-15);
            close(
                v.known_protection_pv + v.projected_protection_pv,
                protection,
                2e-9,
            );
            close(v.scheduled_premium_pv, premium, 2e-9);
            close(v.upfront_pv, if t == 0 { 1.2 } else { 0. }, 3e-15);
            close(
                v.known_protection_pv,
                if settled == Some(153) {
                    20. * (-0.032_f64 * 36. / 365.).exp()
                } else {
                    0.
                },
                7e-15,
            );
            close(
                v.fair_running_spread.unwrap() * v.risky_annuity + v.upfront_pv,
                protection,
                2e-9,
            );
            if t == 0 {
                close(
                    v.fair_upfront_fraction.unwrap(),
                    (protection - premium) / 30.,
                    3e-10,
                );
            } else {
                assert_eq!(v.fair_upfront_fraction, None);
            }
        }
    }
}

struct Jump<T> {
    reference: Date,
    hit: Date,
    loss: T,
}
impl<T: Real> TrancheLossLaw<T> for Jump<T> {
    fn reference_date(&self) -> Date {
        self.reference
    }
    fn expected_layer_loss(&self, at: Date, _a: T, _d: T) -> Result<T, TrancheError> {
        Ok(if at >= self.hit { self.loss } else { T::zero() })
    }
}

#[test]
fn installment_dates_do_not_move_with_settlement_and_default_accrues_from_real_installment_start() {
    let tr = DatedSyntheticTranche::from_periods(
        vec![period(0, 90, 90)],
        DayCounter::Act360,
        SyntheticTrancheTerms {
            accrual_on_default: true,
            protection_end: day(90),
            ..terms(0., 1.)
        },
    )
    .unwrap();
    let g = TrancheGrid {
        max_step_days: Some(30),
        premium: TranchePremiumTiming::CellEnd,
        protection: TrancheProtectionTiming::CellEnd,
        ..Default::default()
    };
    for t in [10, 17, 25] {
        let dcurve = FlatForwardCurve::new(day(t), 0.);
        let h = TrancheHistory::new(day(t), 100., vec![]).unwrap();
        let law = Jump {
            reference: day(t),
            hit: day(30),
            loss: 0.1,
        };
        let mut dates = dates(t);
        dates.settlement = day(29);
        let x = tr
            .price(&h, &law, &dcurve, &DayCounter::Act365Fixed, dates, g)
            .unwrap();
        close(x.projected_protection_pv, 10., 1e-14);
        close(x.scheduled_annuity, 90. * 90. / 360., 1e-14);
        close(x.default_accrual_annuity, 10. * 30. / 360., 2e-15);
        dates.settlement = day(30);
        dates.include_settlement_payments = false;
        let y = tr
            .price(&h, &law, &dcurve, &DayCounter::Act365Fixed, dates, g)
            .unwrap();
        assert_eq!(y.projected_protection_pv, 0.);
        close(y.scheduled_annuity, 90. * 60. / 360., 2e-15);
        assert_eq!(y.default_accrual_annuity, 0.);
    }
}

#[test]
fn ended_but_unpaid_coupon_and_pending_default_have_distinct_dates() {
    let t = 95;
    let h =
        TrancheHistory::new(day(t), 100., vec![event(88, 110, 0.1), event(91, 108, 0.5)]).unwrap();
    let tr = DatedSyntheticTranche::from_periods(
        vec![period(0, 90, 105)],
        DayCounter::Act360,
        SyntheticTrancheTerms {
            accrual_on_default: true,
            upfront_date: day(111),
            protection_end: day(90),
            ..terms(0., 1.)
        },
    )
    .unwrap();
    let discount = FlatForwardCurve::new(day(t), -0.032);
    let df = |d: i32| (0.032 * f64::from(d - t) / 365.).exp();
    let law = Jump {
        reference: day(t),
        hit: day(120),
        loss: 0.1,
    };
    let x = tr
        .price(
            &h,
            &law,
            &discount,
            &DayCounter::Act365Fixed,
            dates(t),
            TrancheGrid::default(),
        )
        .unwrap();
    close(x.known_protection_pv, 10. * df(110), 2e-14);
    close(x.scheduled_annuity, 90. * 0.25 * df(105), 2e-14);
    close(x.default_accrual_annuity, 10. * 88. / 360. * df(110), 1e-14);
    close(x.remaining_notional, 40., 1e-14);
    close(x.upfront_pv, 4. * df(111), 2e-14);
    // Compare explicitly to the artificial installment premium (only the
    // delayed final cell from day 60 to 90 is now receivable).
    let cell = TrancheGrid {
        premium: TranchePremiumTiming::CellEnd,
        max_step_days: Some(30),
        ..Default::default()
    };
    let y = tr
        .price(
            &h,
            &law,
            &discount,
            &DayCounter::Act365Fixed,
            dates(t),
            cell,
        )
        .unwrap();
    close(y.scheduled_annuity, 90. * 30. / 360. * df(105), 2e-14);
    close(y.default_accrual_annuity, 10. * 28. / 360. * df(110), 1e-14);
}

#[test]
fn precoverage_loss_erodes_layer_but_is_not_its_claim_even_when_settled_later() {
    let t = 21;
    let tiny = 2.0_f64.powi(-60);
    let events = vec![event(12, 40, 0.5), event(20, 40, tiny)];
    let h = TrancheHistory::new(day(t), 1e18, events).unwrap();
    let tr = DatedSyntheticTranche::from_periods(
        vec![period(0, 20, 20)],
        DayCounter::Act360,
        SyntheticTrancheTerms {
            protection_start: day(20),
            protection_end: day(20),
            running_spread: 0.,
            ..terms(0.5, 0.8)
        },
    )
    .unwrap();
    let x = tr
        .price(
            &h,
            &Jump {
                reference: day(t),
                hit: day(100),
                loss: 0.,
            },
            &FlatForwardCurve::new(day(t), 0.),
            &DayCounter::Act365Fixed,
            dates(t),
            TrancheGrid::default(),
        )
        .unwrap();
    assert_eq!(x.known_protection_pv, 1e18 * tiny);
    assert_eq!(x.npv, x.known_protection_pv);
    assert_eq!(x.fair_running_spread, None);
    assert_eq!(x.fair_upfront_fraction, None);
}

#[test]
fn projected_loss_jets_and_fair_quotes_reprice_separately() {
    type J = Dual<1>;
    let cv = J::from_value;
    let term = SyntheticTrancheTerms {
        attachment: cv(0.),
        detachment: cv(0.4),
        participation: cv(1.),
        side: ProtectionSide::Buyer,
        protection_start: day(0),
        protection_end: day(90),
        running_spread: cv(0.02),
        upfront_fraction: cv(0.01),
        upfront_date: day(3),
        accrual_on_default: false,
    };
    let tr = DatedSyntheticTranche::from_periods(vec![period(0, 90, 93)], DayCounter::Act360, term)
        .unwrap();
    let law = Jump {
        reference: day(0),
        hit: day(90),
        loss: J::variable(0.11, 0),
    };
    let disc = FlatForwardCurve::new(day(0), cv(0.));
    let v = tr
        .price(
            &TrancheHistory::new(day(0), cv(100.), vec![]).unwrap(),
            &law,
            &disc,
            &DayCounter::Act365Fixed,
            dates(0),
            Default::default(),
        )
        .unwrap();
    close(v.projected_protection_pv.d[0], 100., 1e-14);
    close(v.scheduled_annuity.d[0], -25., 1e-14);
    close(v.npv.d[0], 100.5, 3e-14);
    let par =
        v.fair_running_spread.unwrap() * v.risky_annuity + v.upfront_pv - v.projected_protection_pv;
    close(par.val, 0., 1e-14);
    close(par.d[0], 0., 1e-13);
    let bad = Jump {
        reference: day(0),
        hit: day(10),
        loss: cv(0.41),
    };
    assert!(matches!(
        tr.price(
            &TrancheHistory::new(day(0), cv(100.), vec![]).unwrap(),
            &bad,
            &disc,
            &DayCounter::Act365Fixed,
            dates(0),
            Default::default()
        ),
        Err(TrancheError::InconsistentLoss)
    ));
}

#[test]
fn scaled_participation_does_not_change_fair_rates_or_require_full_pool_times_leverage_to_fit() {
    // Pool times participation overflows, but *every* tranche cash amount is representable.
    let dcurve = FlatForwardCurve::new(day(0), 0.);
    let law = Jump {
        reference: day(0),
        hit: day(90),
        loss: 0.01,
    };
    let price = |face, participation| {
        let tr = DatedSyntheticTranche::from_periods(
            vec![period(0, 90, 90)],
            DayCounter::Act360,
            SyntheticTrancheTerms {
                participation,
                protection_end: day(90),
                ..terms(0., 0.1)
            },
        )
        .unwrap();
        tr.price(
            &TrancheHistory::new(day(0), face, vec![]).unwrap(),
            &law,
            &dcurve,
            &DayCounter::Act365Fixed,
            dates(0),
            Default::default(),
        )
        .unwrap()
    };
    let normal = price(100., 1.);
    let huge = price(1e308, 2.);
    close(huge.original_notional / 2e307, 1., 2e-15);
    close(
        huge.fair_running_spread.unwrap(),
        normal.fair_running_spread.unwrap(),
        1e-15,
    );
    close(
        huge.fair_upfront_fraction.unwrap(),
        normal.fair_upfront_fraction.unwrap(),
        1e-15,
    );

    // TapeScope rollback on error in DatedSyntheticTranche::from_periods and price.
    let guard = ql_ad::TapeScope::guard_with_capacity(8_192);
    let tv = |x: f64| ql_ad::TapeScope::with_active(|t| t.input(x));
    let bad_a = tv(0.6);
    let bad_d = tv(0.4);
    let before_new = ql_ad::TapeScope::with_active(|t| t.len());
    assert!(
        DatedSyntheticTranche::from_periods(
            vec![period(0, 90, 93)],
            DayCounter::Act360,
            SyntheticTrancheTerms {
                attachment: bad_a,
                detachment: bad_d,
                participation: ql_ad::TapeVar::from_f64(1.0),
                side: ProtectionSide::Buyer,
                protection_start: day(0),
                protection_end: day(90),
                running_spread: ql_ad::TapeVar::from_f64(0.02),
                upfront_fraction: ql_ad::TapeVar::from_f64(0.01),
                upfront_date: day(3),
                accrual_on_default: false,
            },
        )
        .is_err()
    );
    assert_eq!(ql_ad::TapeScope::with_active(|t| t.len()), before_new);

    let ok_tr = DatedSyntheticTranche::from_periods(
        vec![period(0, 90, 93)],
        DayCounter::Act360,
        SyntheticTrancheTerms {
            attachment: ql_ad::TapeVar::from_f64(0.0),
            detachment: ql_ad::TapeVar::from_f64(0.4),
            participation: ql_ad::TapeVar::from_f64(1.0),
            side: ProtectionSide::Buyer,
            protection_start: day(0),
            protection_end: day(90),
            running_spread: tv(0.02),
            upfront_fraction: tv(0.01),
            upfront_date: day(3),
            accrual_on_default: false,
        },
    )
    .unwrap();
    let bad_law = Jump {
        reference: day(0),
        hit: day(10),
        loss: tv(0.55),
    };
    let disc_tv = FlatForwardCurve::new(day(0), tv(0.02));
    let hist_tv = TrancheHistory::new(day(0), tv(100.0), vec![]).unwrap();
    let before_price = ql_ad::TapeScope::with_active(|t| t.len());
    assert!(
        ok_tr
            .price(
                &hist_tv,
                &bad_law,
                &disc_tv,
                &DayCounter::Act365Fixed,
                dates(0),
                Default::default(),
            )
            .is_err()
    );
    assert_eq!(ql_ad::TapeScope::with_active(|t| t.len()), before_price);
    let _ = guard.stop();
}

#[test]
fn almost_exhausted_layers_retain_conditional_cash_and_hazard_risk() {
    use ql_ad::Dual2;
    use ql_credit::{
        DatedTranchePool, SurvivalProbabilityCurve, TrancheNameStatus, TranchePoolModel,
        TranchePoolName,
    };
    type D = Dual2<1>;
    let c = D::from_value;
    let clock = DayCounter::Act365Fixed;
    let hz = D::variable(40., 0);
    let curve = SurvivalProbabilityCurve::try_new(day(0), vec![1., 2.], vec![hz, c(0.2)]).unwrap();
    let name = TranchePoolName {
        original_face: c(1e18),
        recovery: c(0.),
        status: TrancheNameStatus::Alive {
            curve: &curve,
            clock: &clock,
        },
    };
    // An equity tranche exhausted by any default survives exactly when every name survives.
    for (count, detachment) in [(1, 1.), (1, 0.5), (2, 0.25)] {
        let pool = DatedTranchePool::new(
            day(0),
            &vec![name; count],
            TranchePoolModel::Independent { max_states: 4 },
        )
        .unwrap();
        let deal = DatedSyntheticTranche::from_periods(
            vec![period(365, 730, 731)],
            DayCounter::Act360,
            SyntheticTrancheTerms {
                attachment: c(0.),
                detachment: c(detachment),
                participation: c(1.),
                side: ProtectionSide::Buyer,
                protection_start: day(366),
                protection_end: day(730),
                running_spread: c(0.01),
                upfront_fraction: c(0.),
                upfront_date: day(0),
                accrual_on_default: false,
            },
        )
        .unwrap();
        let v = deal
            .price(
                pool.history(),
                &pool,
                &FlatForwardCurve::new(day(0), c(0.)),
                &clock,
                dates(0),
                TrancheGrid::default(),
            )
            .unwrap();
        let n = count as f64;
        let remaining = 1e18 * n * detachment * (-40. * n).exp();
        let check = |mark: D, value: f64| {
            close(mark.val / value, 1., 2e-14);
            close(mark.d1[0] / value, -n, 2e-14);
            close(mark.d2[0][0] / value, n * n, 2e-14);
        };
        check(
            v.scheduled_annuity,
            remaining * (-0.2 * n).exp() * 365. / 360.,
        );
        check(
            v.projected_protection_pv,
            remaining * (-(-0.2 * n).exp_m1()),
        );
        close(
            v.fair_running_spread.unwrap().val,
            (0.2 * n).exp_m1() * 360. / 365.,
            2e-15,
        );
    }
}

#[test]
fn fees_and_rates_do_not_round_away_before_cash_and_quote_scaling() {
    let tiny = f64::from_bits(1);
    let face = 1e300;
    let h = TrancheHistory::new(day(0), face, vec![]).unwrap();
    let law = Jump {
        reference: day(0),
        hit: day(360),
        loss: 0.,
    };
    let dcurve = FlatForwardCurve::new(day(0), 0.);
    for (width, rate) in [(0.25, tiny), (tiny, 0.25)] {
        let v = DatedSyntheticTranche::from_periods(
            vec![period(0, 360, 360)],
            DayCounter::Act360,
            SyntheticTrancheTerms {
                running_spread: rate,
                upfront_fraction: rate,
                ..terms(0., width)
            },
        )
        .unwrap()
        .price(
            &h,
            &law,
            &dcurve,
            &DayCounter::Act365Fixed,
            dates(0),
            Default::default(),
        )
        .unwrap();
        let fee = (face * width) * rate;
        assert_eq!(v.upfront_pv, fee);
        assert_eq!(v.scheduled_premium_pv, fee);
        assert_eq!(v.npv, -2. * fee);
        assert_eq!(v.fair_running_spread, Some(-rate));
        assert_eq!(v.fair_upfront_fraction, Some(-rate));
    }
}

#[test]
fn projected_loss_survives_cancellation_between_known_protection_and_fee() {
    let tiny = 2f64.powi(-60);
    let face = 1e18;
    let h = TrancheHistory::new(day(0), face, vec![event(0, 0, 0.5)]).unwrap();
    let law = Jump {
        reference: day(0),
        hit: day(360),
        loss: tiny,
    };
    let v = DatedSyntheticTranche::from_periods(
        vec![period(0, 360, 360)],
        DayCounter::Act360,
        SyntheticTrancheTerms {
            running_spread: 0.,
            upfront_fraction: 0.5,
            ..terms(0., 1.)
        },
    )
    .unwrap()
    .price(
        &h,
        &law,
        &FlatForwardCurve::new(day(0), 0.),
        &DayCounter::Act365Fixed,
        dates(0),
        Default::default(),
    )
    .unwrap();
    assert_eq!(v.known_protection_pv, v.upfront_pv);
    assert_eq!(v.projected_protection_pv, tiny * face);
    assert_eq!(v.npv, v.projected_protection_pv);
    assert_eq!(v.fair_running_spread, Some(2. * tiny));
}

#[test]
fn thin_coupon_scales_before_the_quarterly_payment_fraction() {
    let width = f64::from_bits(1);
    let face = 1e300;
    let law = Jump {
        reference: day(0),
        hit: day(90),
        loss: 0.,
    };
    let v = DatedSyntheticTranche::from_periods(
        vec![period(0, 90, 90)],
        DayCounter::Act360,
        SyntheticTrancheTerms {
            running_spread: 0.5,
            upfront_fraction: 0.25,
            protection_end: day(90),
            ..terms(0., width)
        },
    )
    .unwrap()
    .price(
        &TrancheHistory::new(day(0), face, vec![]).unwrap(),
        &law,
        &FlatForwardCurve::new(day(0), 0.),
        &DayCounter::Act365Fixed,
        dates(0),
        Default::default(),
    )
    .unwrap();
    assert_eq!(v.scheduled_annuity, (face * width) * 0.25);
    assert_eq!(v.fair_running_spread, Some(-1.));
    assert_eq!(v.fair_upfront_fraction, Some(-0.125));
}
