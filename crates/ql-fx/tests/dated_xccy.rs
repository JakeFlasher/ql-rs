mod common;
use common::{d, near as close};
use ql_ad::{Dual, Real};
use ql_curves::{
    FixingPolicy, FlatForwardCurve, IndexFixings, RateIndex, SwapPayment, SwapValuationDates,
    TodayFixing,
};
use ql_fx::*;
use ql_instruments::{IborCouponConvention, IndexMarket};
use ql_time::{
    BitsetCalendar,
    BusinessDayConvention::{Following, ModifiedFollowing, Unadjusted},
    Date,
    DateGenerationRule::Backward,
    DayCounter, Period, ScheduleBuilder,
};
use std::sync::Arc;
struct Deal {
    swap: DatedXccySwap,
    base: Arc<RateIndex>,
    quote: Arc<RateIndex>,
    cal: Arc<BitsetCalendar>,
}
fn deal(
    aligned: bool,
    reset: Option<XccyLeg>,
    receive: XccyLeg,
    pay_lag: u32,
    principal_lag: u32,
) -> Deal {
    let cal = Arc::new(if aligned {
        let (lo, hi) = (d(2023, 1, 1), d(2026, 12, 31));
        BitsetCalendar::from_business_day_mask(
            "all",
            lo,
            hi,
            &vec![true; (hi.days() - lo.days() + 1) as usize],
        )
        .unwrap()
    } else {
        BitsetCalendar::target()
    });
    let start = d(2024, 5, if aligned { 15 } else { 17 });
    let end = d(2025, 5, start.day());
    let idx_clock = if aligned {
        DayCounter::Act365Fixed
    } else {
        DayCounter::Act360
    };
    let lag = if aligned { 0 } else { 2 };
    let index = |name, n| {
        Arc::new(
            RateIndex::ibor(
                name,
                Period::Months(n),
                cal.clone(),
                lag,
                ModifiedFollowing,
                false,
                idx_clock.clone(),
            )
            .unwrap(),
        )
    };
    let base = index("EUR-dual", 3);
    let quote = index("USD-dual", if aligned { 3 } else { 6 });
    let schedule = |idx: &RateIndex| {
        let roll = if aligned {
            Unadjusted
        } else {
            ModifiedFollowing
        };
        ScheduleBuilder::new(start, end, idx.tenor(), cal.clone())
            .convention(roll)
            .termination_convention(roll)
            .rule(Backward)
            .try_build()
            .unwrap()
    };
    let leg = |idx: &Arc<RateIndex>| DatedXccyLegTerms {
        tenor: idx.tenor(),
        index: idx.clone(),
        accrual_clock: idx_clock.clone(),
        coupon_convention: IborCouponConvention::default(),
        coupon_payment: SwapPayment {
            calendar: &cal,
            convention: Following,
            lag_business_days: pay_lag,
        },
        principal_payment: SwapPayment {
            calendar: &cal,
            convention: Following,
            lag_business_days: principal_lag,
        },
        gearing: 1.,
    };
    let notionals = match reset {
        None => XccyNotionals::Constant {
            base: 1e6,
            quote: 1.12e6,
        },
        Some(leg) => XccyNotionals::Reset {
            leg,
            constant_notional: if leg == XccyLeg::Quote { 1e6 } else { 1.12e6 },
            fixing_days: lag,
            fixing_calendar: &cal,
        },
    };
    let swap = DatedXccySwap::from_schedules(
        &schedule(&base),
        &schedule(&quote),
        DatedXccyTerms {
            pair: FxPair::new("EUR", "USD").unwrap(),
            receive,
            notionals,
            base: leg(&base),
            quote: leg(&quote),
        },
    )
    .unwrap();
    Deal {
        swap,
        base,
        quote,
        cal,
    }
}
struct History {
    base: IndexFixings,
    quote: IndexFixings,
    fx: FxFixings,
}
impl Deal {
    fn prints(&self, rate: Option<Date>, fx: Option<(Date, f64)>) -> History {
        History {
            base: IndexFixings::try_new(&self.base, rate.map(|d| (d, 0.032)).into_iter().collect())
                .unwrap(),
            quote: IndexFixings::try_new(
                &self.quote,
                rate.map(|d| (d, 0.047)).into_iter().collect(),
            )
            .unwrap(),
            fx: FxFixings::new(self.swap.pair().clone(), fx.into_iter().collect()).unwrap(),
        }
    }
    #[allow(clippy::too_many_arguments)]
    fn val<T: Real>(
        &self,
        today: Date,
        spot_date: Date,
        dates: SwapValuationDates,
        h: &History,
        policy: TodayFixing,
        inputs: [T; 5],
        spreads: [T; 2],
    ) -> Result<DatedXccyValue<T>, DatedXccyError> {
        let [bf, qf, bd, qd, spot] = inputs;
        let (bf, qf, bd, qd) = (
            FlatForwardCurve::new(today, bf),
            FlatForwardCurve::new(today, qf),
            FlatForwardCurve::new(today, bd),
            FlatForwardCurve::new(today, qd),
        );
        let clock = DayCounter::Act365Fixed;
        self.swap.price(
            &DatedXccyMarket {
                base_rates: IndexMarket {
                    as_of: today,
                    history: &h.base,
                    policy: FixingPolicy::default(),
                    forward: &bf,
                    curve_clock: &clock,
                },
                quote_rates: IndexMarket {
                    as_of: today,
                    history: &h.quote,
                    policy: FixingPolicy::default(),
                    forward: &qf,
                    curve_clock: &clock,
                },
                base_discount: &bd,
                quote_discount: &qd,
                base_discount_clock: &clock,
                quote_discount_clock: &clock,
                spot,
                spot_date,
                fx_history: &h.fx,
                fx_today: policy,
            },
            dates,
            spreads[0],
            spreads[1],
        )
    }
}
const SPREAD: [f64; 2] = [-0.0013, 0.0007];

#[test]
fn separated_forecast_and_collateral_curves_reprice_cpp_trades_on_both_sides() {
    // QuantLib deb55dc, USD/EUR=1.12; null calendar, aligned starts and initial principal included.
    let today = d(2024, 5, 15);
    let dates = SwapValuationDates {
        include_settlement_payments: true,
        ..SwapValuationDates::at(today)
    };
    #[rustfmt::skip]
 let cases=[
   (0.043, None, [7820.603299980983, -0.008361594932090627, 8583.867668734863, -763.2643687538803]),
   (0.043, Some(XccyLeg::Quote), [7813.460244365502, -0.008355145127209966, 8583.867668734863, -770.4074243693613]),
   (0.043, Some(XccyLeg::Base), [7741.023768532501, -0.008355149326508748, 8504.288137286381, -763.2643687538803]),
   (0.055, None, [-5425.258972059935, 0.0035987245347773615, 8583.867668734863, -14009.126640794799]),
   (0.055, Some(XccyLeg::Quote), [-5556.351781677222, 0.003717094471790942, 8583.867668734863, -14140.219450412085]),
   (0.055, Some(XccyLeg::Base), [-5504.8385035084175, 0.003717095777233277, 8504.288137286381, -14009.126640794799]),
 ];
    for (qf, reset, target) in cases {
        for side in [XccyLeg::Base, XccyLeg::Quote] {
            let deal = deal(true, reset, side, 0, 0);
            let h = deal.prints(None, None);
            let inputs = [0.027, qf, 0.018, 0.043, 1.12];
            let value = |spreads| {
                deal.val(
                    today,
                    today,
                    dates,
                    &h,
                    TodayFixing::UseIfKnown,
                    inputs,
                    spreads,
                )
                .unwrap()
            };
            let v = value(SPREAD);
            let sign = if side == XccyLeg::Base { 1. } else { -1. };
            close(v.npv, sign * target[0], 2e-7);
            close(v.fair_base_spread.unwrap(), target[1], 2e-13);
            close(v.base_leg_pv, sign * target[2], 2e-7);
            close(v.quote_leg_native, sign * target[3], 2e-7);
            close(v.base_leg_pv, 1.12 * v.base_leg_native, 1e-8);
            close(
                value([v.fair_base_spread.unwrap(), SPREAD[1]]).npv,
                0.,
                2e-7,
            );
            close(
                value([SPREAD[0], v.fair_quote_spread.unwrap()]).npv,
                0.,
                2e-7,
            );
            if let Some(leg) = reset {
                assert_eq!(v.resets.len(), 4);
                close(
                    v.resets[3].notional,
                    if leg == XccyLeg::Quote {
                        1141373.9943825
                    } else {
                        981273.45244618
                    },
                    1e-7,
                );
            } else {
                assert!(v.resets.is_empty());
            }
        }
    }
}
#[test]
fn reset_history_is_pair_oriented_and_only_unsettled_payments_need_fixings() {
    let may = d(2024, 5, 15);
    let june = d(2024, 6, 10);
    // QL: ref, policy, stored FX, spot, base/quote resetting discounted PVs.
    #[rustfmt::skip]
 let cases=[
  (d(2024,5,13), false, 1.12, [-37.78454740390771, -71.23451881840992]),
  (may, false, 1.12, [3717.6454699166097, 3684.1824393795505]),
  (may, true, 1.12, [3596.4087659056277, 3523.679798860916]),
  (june, true, 1.12, [-48543.99788341671, -46383.68151271017]),
  (june, true, 1.13, [-38476.01235044794, -36768.86648313422]),
 ];
    for (now, stored, spot, npvs) in cases {
        for (i, leg) in [XccyLeg::Quote, XccyLeg::Base].into_iter().enumerate() {
            let deal = deal(false, Some(leg), XccyLeg::Base, 0, 0);
            let h = deal.prints(Some(may), stored.then_some((may, 1.17)));
            let spot_date = deal
                .cal
                .try_advance(now, Period::Days(2), Following, false)
                .unwrap();
            let inputs = [0.029, 0.052, 0.018, 0.043, spot];
            let price = |policy, history: &History| {
                deal.val(
                    now,
                    spot_date,
                    SwapValuationDates::at(now),
                    history,
                    policy,
                    inputs,
                    SPREAD,
                )
            };
            let v = price(TodayFixing::UseIfKnown, &h).unwrap();
            close(v.npv, npvs[i], 2e-7);
            assert_eq!(v.resets[0].fixing_date, may);
            if stored {
                close(v.resets[0].quote_per_base, 1.17, 1e-13);
                close(
                    v.resets[0].notional,
                    if leg == XccyLeg::Quote {
                        1.17e6
                    } else {
                        1.12e6 / 1.17
                    },
                    1e-7,
                );
            }
            if now < may {
                let unpublished = deal.prints(Some(may), Some((may, 1.17)));
                close(
                    price(TodayFixing::UseIfKnown, &unpublished).unwrap().npv,
                    v.npv,
                    1e-9,
                );
            }
            if now == may {
                let forced = price(TodayFixing::Forecast, &h).unwrap();
                close(forced.resets[0].quote_per_base, spot, 1e-13);
                if !stored {
                    assert_eq!(
                        price(TodayFixing::Require, &h).unwrap_err(),
                        DatedXccyError::MissingFx(may)
                    );
                }
            }
            if now == june {
                let no_fx = deal.prints(Some(may), None);
                assert_eq!(
                    price(TodayFixing::UseIfKnown, &no_fx).unwrap_err(),
                    DatedXccyError::MissingFx(may)
                );
            }
        }
    }
    // The first-period principal and coupons have settled; only the November fixing survives.
    let deal = deal(false, Some(XccyLeg::Quote), XccyLeg::Base, 0, 0);
    let now = d(2024, 12, 10);
    let fix = d(2024, 11, 14);
    let spot_date = deal
        .cal
        .try_advance(now, Period::Days(2), Following, false)
        .unwrap();
    let calc = |h: &History| {
        deal.val(
            now,
            spot_date,
            SwapValuationDates::at(now),
            h,
            TodayFixing::UseIfKnown,
            [0.029, 0.052, 0.018, 0.043, 1.12],
            SPREAD,
        )
    };
    let v = calc(&deal.prints(Some(fix), Some((fix, 1.17)))).unwrap();
    assert_eq!(v.resets.len(), 1);
    close(v.npv, -48437.433658485534, 2e-7);
    assert_eq!(
        calc(&deal.prints(Some(fix), Some((may, 1.17)))).unwrap_err(),
        DatedXccyError::MissingFx(fix)
    );
}

#[test]
fn reset_pv_risk_keeps_fixings_constant_and_projection_discount_and_spot_live() {
    let deal = deal(false, Some(XccyLeg::Quote), XccyLeg::Base, 0, 0);
    let f = d(2024, 5, 15);
    let asof = d(2024, 6, 10);
    let h = deal.prints(Some(f), Some((f, 1.17)));
    let spot_date = deal
        .cal
        .try_advance(asof, Period::Days(2), Following, false)
        .unwrap();
    let dates = SwapValuationDates::at(asof);
    let nodes = [0.029, 0.052, 0.018, 0.043, 1.12];
    let q = deal
        .val(
            asof,
            spot_date,
            dates,
            &h,
            TodayFixing::UseIfKnown,
            std::array::from_fn(|i| Dual::<5> {
                val: nodes[i],
                d: std::array::from_fn(|j| f64::from(j == i)),
            }),
            SPREAD.map(Dual::from_value),
        )
        .unwrap();
    assert_eq!(q.resets[0].notional.d, [0.; 5]);
    let last = q.resets.last().unwrap().notional;
    assert_eq!(last.d[0], 0.);
    assert_eq!(last.d[1], 0.);
    assert!(last.d[2] < 0. && last.d[3] > 0. && last.d[4] > 1e6);
    for i in 0..5 {
        let bump = |x: f64| {
            let mut a = nodes;
            a[i] += x;
            deal.val(
                asof,
                spot_date,
                dates,
                &h,
                TodayFixing::UseIfKnown,
                a,
                SPREAD,
            )
            .unwrap()
            .npv
        };
        close(q.npv.d[i], (bump(1e-6) - bump(-1e-6)) / 2e-6, 0.002);
        assert!(q.npv.d[i].abs() > 100.);
    }
    // A change in reporting numeraire is a quote-currency DF ratio, not a second spot conversion.
    let rolled = SwapValuationDates {
        npv_date: d(2024, 6, 28),
        ..dates
    };
    let r = deal
        .val(
            asof,
            spot_date,
            rolled,
            &h,
            TodayFixing::UseIfKnown,
            nodes,
            SPREAD,
        )
        .unwrap();
    close(r.npv, q.npv.val * (0.043_f64 * 18. / 365.).exp(), 1e-7);
}
#[test]
fn coupons_and_principal_have_independent_payment_lags_and_entitlement() {
    let now = d(2024, 5, 15);
    let inputs = [0.029, 0.052, 0.018, 0.043, 1.12];
    for (lag, expected) in [(0, -42.0354443555), (2, 120.4424375272)] {
        let x = deal(false, None, XccyLeg::Quote, 2, lag);
        assert_eq!(x.swap.effective_date(), d(2024, 5, 17));
        assert_eq!(x.swap.maturity_date(), d(2025, 5, 19));
        assert_eq!(x.swap.last_payment_date(), d(2025, 5, 21));
        let h = x.prints(None, None);
        let v = x
            .val(
                now,
                now,
                SwapValuationDates::at(now),
                &h,
                TodayFixing::UseIfKnown,
                inputs,
                SPREAD,
            )
            .unwrap();
        close(v.npv, expected, 2e-7);
        let done = d(2025, 5, 21);
        let gone = x
            .val(
                done,
                done,
                SwapValuationDates::at(done),
                &h,
                TodayFixing::Require,
                inputs,
                SPREAD,
            )
            .unwrap();
        assert_eq!(
            (gone.npv, gone.fair_base_spread, gone.fair_quote_spread),
            (0., None, None)
        );
    }
    // A delayed redemption can survive the final coupon. It needs the FX reset,
    // not the already paid historical IBOR fixing; there is no spread annuity.
    let t = deal(false, Some(XccyLeg::Quote), XccyLeg::Base, 0, 2);
    let now = d(2025, 5, 20);
    let fix = d(2024, 11, 14);
    let v = t
        .val(
            now,
            now,
            SwapValuationDates::at(now),
            &t.prints(None, Some((fix, 1.17))),
            TodayFixing::Require,
            inputs,
            SPREAD,
        )
        .unwrap();
    close(
        v.npv,
        1.12e6 * (-0.018_f64 / 365.).exp() - 1.17e6 * (-0.043_f64 / 365.).exp(),
        2e-7,
    );
    assert_eq!((v.fair_base_spread, v.fair_quote_spread), (None, None));
    assert!(v.resets.is_empty());
    assert_eq!(
        t.val(
            now,
            now,
            SwapValuationDates::at(now),
            &t.prints(None, None),
            TodayFixing::Require,
            inputs,
            SPREAD
        )
        .unwrap_err(),
        DatedXccyError::MissingFx(fix)
    );
}
#[test]
fn fx_inputs_require_a_positive_pair_oriented_observation() {
    let x = deal(false, Some(XccyLeg::Base), XccyLeg::Base, 0, 0);
    let now = d(2024, 6, 10);
    let day = d(2024, 5, 15);
    let mut h = x.prints(Some(day), None);
    assert!(FxPair::new("USD", "usd").is_err());
    for q in [-1., 0., f64::INFINITY] {
        assert!(FxFixings::new(x.swap.pair().clone(), vec![(day, q)]).is_err());
    }
    assert!(FxFixings::new(x.swap.pair().clone(), vec![(day, 1.2), (day, 1.2)]).is_err());
    h.fx = FxFixings::new(FxPair::new("USD", "EUR").unwrap(), vec![(day, 1. / 1.17)]).unwrap();
    let calc = |spot, h: &History| {
        x.val(
            now,
            now,
            SwapValuationDates::at(now),
            h,
            TodayFixing::UseIfKnown,
            [0.029, 0.052, 0.018, 0.043, spot],
            SPREAD,
        )
    };
    assert_eq!(calc(1.12, &h).unwrap_err(), DatedXccyError::WrongPair);
    assert_eq!(
        calc(f64::NAN, &x.prints(Some(day), Some((day, 1.17)))).unwrap_err(),
        DatedXccyError::InvalidMarket
    );
}

#[test]
fn short_stub_uses_schedule_roll_and_spread_only_coupons_need_no_rate_history() {
    use ql_time::BusinessDayConvention::Preceding;
    let cal = Arc::new(BitsetCalendar::target());
    let tenor = Period::Months(3);
    let s = ScheduleBuilder::new(d(2024, 7, 1), d(2024, 11, 12), tenor, cal.clone())
        .convention(ModifiedFollowing)
        .termination_convention(ModifiedFollowing)
        .rule(Backward)
        .try_build()
        .unwrap();
    let index = |name| {
        Arc::new(
            RateIndex::ibor(
                name,
                tenor,
                cal.clone(),
                2,
                ModifiedFollowing,
                false,
                DayCounter::Act360,
            )
            .unwrap(),
        )
    };
    let (base, quote) = (index("EURstub"), index("USDstub"));
    let leg = |idx: &Arc<RateIndex>, n| DatedXccyLegTerms {
        index: idx.clone(),
        tenor,
        gearing: 0.,
        accrual_clock: DayCounter::ActActIsma,
        coupon_convention: Default::default(),
        coupon_payment: SwapPayment {
            calendar: &cal,
            convention: Preceding,
            lag_business_days: 0,
        },
        principal_payment: SwapPayment {
            calendar: &cal,
            convention: Following,
            lag_business_days: n,
        },
    };
    let swap = DatedXccySwap::from_schedules(
        &s,
        &s,
        DatedXccyTerms {
            pair: FxPair::new("EUR", "USD").unwrap(),
            receive: XccyLeg::Base,
            notionals: XccyNotionals::Constant {
                base: 1e6,
                quote: 1e6,
            },
            base: leg(&base, 0),
            quote: leg(&quote, 2),
        },
    )
    .unwrap();
    let deal = Deal {
        swap,
        base,
        quote,
        cal,
    };
    let today = d(2024, 8, 1);
    // QuantLib IborLeg: the irregular coupon reference starts May 13, not May 10.
    let v = deal
        .val(
            today,
            today,
            SwapValuationDates::at(today),
            &deal.prints(None, None),
            TodayFixing::Require,
            [0., 0., 0., 0., 1.],
            [0.01, 0.],
        )
        .unwrap();
    close(v.npv, 1153.846153846061 + 2_499.999_999_999_947, 2e-7);
    // Only the quote-currency principal is outstanding; stale/missing spot is irrelevant.
    let today = d(2024, 11, 13);
    let v = deal
        .val(
            today,
            today,
            SwapValuationDates::at(today),
            &deal.prints(None, None),
            TodayFixing::Require,
            [0., 0., 0., 0., f64::NAN],
            [0.01, 0.],
        )
        .unwrap();
    assert_eq!(
        (v.npv, v.fair_base_spread, v.fair_quote_spread),
        (-1e6, None, None)
    );
}

#[test]
fn dated_par_legs_resolve_sub_ulp_coupons_and_curve_spreads() {
    let t = d(2024, 5, 15);
    let dates = SwapValuationDates {
        include_settlement_payments: true,
        ..SwapValuationDates::at(t)
    };
    for reset in [None, Some(XccyLeg::Base), Some(XccyLeg::Quote)] {
        let deal = deal(true, reset, XccyLeg::Base, 0, 0);
        let h = deal.prints(None, None);
        for [bf, bd] in [
            [1e-20, 0.],
            [0., 1e-20],
            [1e-20, 1e-20],
            [1e-14, 0.],
            [0., 1e-14],
        ] {
            let v = deal
                .val(
                    t,
                    t,
                    dates,
                    &h,
                    TodayFixing::Forecast,
                    [bf, 0., bd, 0., 1.12],
                    [0., 0.],
                )
                .unwrap();
            // Unit year, aligned clocks. The quadratic remainder is below 1e-27.
            let e = bf - bd;
            close(v.npv / 1.12e6, e, 1e-27);
            close(v.fair_base_spread.unwrap(), -e, 1e-27);
            close(v.fair_quote_spread.unwrap(), e, 1e-27);
        }
    }
}

#[test]
fn fair_base_spread_survives_extreme_spot_scales() {
    let t = d(2024, 5, 15);
    let dates = SwapValuationDates {
        include_settlement_payments: true,
        ..SwapValuationDates::at(t)
    };
    let deal = deal(true, None, XccyLeg::Base, 0, 0);
    let h = deal.prints(None, None);
    let fair = |rate, spot| {
        deal.val(
            t,
            t,
            dates,
            &h,
            TodayFixing::Forecast,
            [rate, 0., 0., 0., spot],
            [0., 0.],
        )
        .unwrap()
        .fair_base_spread
        .unwrap()
    };
    for rate in [1e-5, 1e-10] {
        let expected = fair(rate, 1.);
        for spot in [1e-320, 1e305] {
            close(fair(rate, spot), expected, rate * 1e-13);
        }
    }
}
