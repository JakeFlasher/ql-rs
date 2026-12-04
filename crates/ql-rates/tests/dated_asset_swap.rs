mod common;

use common::{Curve, d, near};
use ql_ad::{Dual, Real};
use ql_curves::{Compounding, IndexFixings, InterestRate, RateIndex, SwapValuationDates};
use ql_instruments::{DatedFixedBond, DatedFixedCoupon, DatedPrincipal, IndexMarket};
use ql_rates::{
    AssetSwapBasis as Basis, AssetSwapFair as Fair, AssetSwapIncome as Income, AssetSwapQuote,
    AssetSwapRepayment as Repay, AssetSwapSide as Side, AssetSwapTerms, DatedAssetSwap,
    DatedAssetSwapValue,
};
use ql_time::{
    BitsetCalendar, BusinessDayConvention as C, Date, DateGenerationRule, DayCounter as Dc, Period,
    ScheduleBuilder,
};
use std::sync::Arc;
fn root<T: Real>(v: Fair<T>) -> T {
    match v {
        Fair::Value(x) => x,
        _ => panic!("non-identifiable root"),
    }
}
fn build(
    n: f64,
    up: Date,
    cut: Option<Date>,
    amort: bool,
    side: Side,
    basis: Basis,
    income: Income,
) -> (DatedAssetSwap, Arc<RateIndex>) {
    let cal = Arc::new(BitsetCalendar::target());
    let ix = Arc::new(RateIndex::euribor(Period::Months(3)).unwrap());
    let issue = d(2024, 1, 15);
    let mat = d(2027, 1, 15);
    let notionals = if amort {
        [n, n, n * 0.8, n * 0.6, n * 0.4, n * 0.2]
    } else {
        [n; 6]
    };
    let mut coupons = vec![];
    let mut principal = vec![];
    for (i, rate) in [0.036, 0.041, 0.048, 0.051, 0.047, 0.037]
        .into_iter()
        .enumerate()
    {
        let start = issue.add_months(i as i32 * 6, false);
        let end = start.add_months(6, false);
        let pay = cal.try_adjust(end, C::Following).unwrap();
        let ex = cal
            .try_advance(pay, Period::Days(-5), C::Preceding, false)
            .unwrap();
        coupons.push(DatedFixedCoupon {
            accrual_start: start,
            accrual_end: end,
            reference_start: start,
            reference_end: end,
            payment_date: pay,
            ex_coupon_date: Some(ex),
            notional: notionals[i],
            rate: InterestRate::try_new(rate, Dc::Act365Fixed, Compounding::Simple).unwrap(),
        });
        let reduction = notionals[i] - notionals.get(i + 1).copied().unwrap_or(0.);
        if reduction > 0. {
            principal.push(DatedPrincipal {
                payment_date: pay,
                face_repaid: reduction,
                amount: reduction * 1.03,
            });
        }
    }
    let b = DatedFixedBond::try_new(issue, coupons, principal).unwrap();
    let tenor = Period::Months(3);
    let fs = ScheduleBuilder::new(up, mat, tenor, cal)
        .convention(C::ModifiedFollowing)
        .rule(DateGenerationRule::Forward)
        .try_build()
        .unwrap();
    let tr = DatedAssetSwap::resolve(
        &b,
        &fs,
        AssetSwapTerms {
            index: ix.clone(),
            float_tenor: tenor,
            float_clock: Dc::Act360,
            coupon_convention: Default::default(),
            side,
            basis,
            income,
            break_date: cut,
        },
    )
    .unwrap();
    (tr, ix)
}
fn market_h(ix: &RateIndex, as_of: Date) -> IndexFixings {
    let values = (d(2024, 1, 2).days()..=as_of.days())
        .map(Date::from_days)
        .filter(|&d| ix.fixing_calendar().is_business_day(d))
        .map(|f| (f, 0.063 + 0.001 * f64::from(f.day() % 3)))
        .collect();
    IndexFixings::try_new(ix, values).unwrap()
}
fn priced<T: Real>(
    tr: &DatedAssetSwap,
    h: &IndexFixings,
    now: Date,
    include: bool,
    q: AssetSwapQuote<T>,
    f: T,
    dd: T,
) -> DatedAssetSwapValue<T> {
    let origin = d(2024, 1, 2);
    let yc = Curve {
        origin,
        r: f,
        slope: 0.004,
    };
    let disc = Curve {
        origin,
        r: dd,
        slope: 0.002,
    };
    tr.price(
        &IndexMarket {
            as_of: now,
            history: h,
            policy: Default::default(),
            forward: &yc,
            curve_clock: &Dc::Act360,
        },
        &disc,
        &Dc::Act365Fixed,
        SwapValuationDates {
            settlement: now,
            npv_date: now.add_days(4),
            include_settlement_payments: include,
        },
        q,
    )
    .unwrap()
}
fn quote() -> AssetSwapQuote<f64> {
    AssetSwapQuote {
        clean_price: 94.75,
        gearing: 1.17,
        spread: 0.0021,
        repayment: Repay::LastScheduled,
    }
}
#[test]
fn heterogeneous_cash_legs_and_actual_fair_quotes_reprice() {
    let now = d(2024, 5, 15);
    let start = d(2024, 6, 17);
    for (basis, want, clean, spread) in [
        (
            Basis::Par,
            -73170.87854520255,
            102.07746407706,
            0.0308905672424,
        ),
        (
            Basis::Market,
            -75691.13064377,
            101.8496077544,
            0.033036481367,
        ),
    ] {
        let (swap, ix) = build(
            1e6,
            start,
            None,
            false,
            Side::PayBond,
            basis,
            Income::Scheduled,
        );
        let h = market_h(&ix, now);
        let px = |q| priced(&swap, &h, now, false, q, 0.031, 0.017);
        let q = quote();
        let v = px(q);
        near(v.npv, want, 1e-7);
        near(root(v.fair_spread), spread, 2e-12);
        near(root(v.fair_clean_price), clean, 1e-10);
        near(
            px(AssetSwapQuote {
                spread: root(v.fair_spread),
                ..q
            })
            .npv,
            0.,
            1e-7,
        );
        near(
            px(AssetSwapQuote {
                clean_price: root(v.fair_clean_price),
                ..q
            })
            .npv,
            0.,
            1e-7,
        );
        near(
            px(AssetSwapQuote {
                repayment: Repay::Cash(root(v.fair_final_cash)),
                ..q
            })
            .npv,
            0.,
            1e-7,
        );
        near(
            px(AssetSwapQuote {
                spread: q.spread + 0.0001,
                ..q
            })
            .npv - v.npv,
            v.floating_leg_bps,
            1e-7,
        );
        if basis == Basis::Par {
            near(root(v.fair_final_cash), 952745.0626771, 1e-6);
        } // cash, not QL's 92.2745 quote
        let (rev, _) = build(
            1e6,
            start,
            None,
            false,
            Side::ReceiveBond,
            basis,
            Income::Scheduled,
        );
        near(
            priced(&rev, &h, now, false, q, 0.031, 0.017).npv,
            -v.npv,
            1e-8,
        );
    }
}
#[test]
fn same_day_upfront_and_detached_delivered_income_are_different_entitlements() {
    let up = d(2024, 6, 17);
    let (s, ix) = build(
        1e6,
        up,
        None,
        false,
        Side::PayBond,
        Basis::Par,
        Income::Scheduled,
    );
    let h = market_h(&ix, up);
    let ex = priced(&s, &h, up, false, quote(), 0.031, 0.017);
    near(ex.npv, -26893.90568574611, 1e-7);
    assert_eq!(ex.fair_clean_price, Fair::Unidentifiable);
    let cum = priced(&s, &h, up, true, quote(), 0.031, 0.017);
    near(cum.npv, -64212.19503338, 1e-6);
    let future = d(2024, 5, 15);
    let up = d(2024, 7, 10);
    let (holder, ix) = build(
        1e6,
        up,
        None,
        false,
        Side::PayBond,
        Basis::Par,
        Income::BondHolder,
    );
    let h = market_h(&ix, future);
    near(
        priced(&holder, &h, future, false, quote(), 0.031, 0.017).npv,
        -73463.50938757,
        1e-6,
    );
}
#[test]
fn saturday_break_uses_cash_not_price_points_and_does_not_amortize_float_notional() {
    let now = d(2024, 5, 15);
    let up = d(2024, 6, 17);
    let cut = d(2025, 6, 14);
    let (s, ix) = build(
        1e6,
        up,
        Some(cut),
        true,
        Side::PayBond,
        Basis::Market,
        Income::Scheduled,
    );
    assert_eq!(s.final_date(), d(2025, 6, 16));
    assert_eq!(
        s.floating_leg().last().unwrap().accrual_end(),
        s.final_date()
    );
    let h = market_h(&ix, now);
    let pv = |q| priced(&s, &h, now, false, q, 0.031, 0.017);
    let q = quote();
    let last = pv(q);
    let remaining = pv(AssetSwapQuote {
        repayment: Repay::RemainingFace,
        ..q
    });
    near(
        last.npv,
        pv(AssetSwapQuote {
            repayment: Repay::Cash(206000.),
            ..q
        })
        .npv,
        1e-8,
    );
    near(
        remaining.npv,
        pv(AssetSwapQuote {
            repayment: Repay::Cash(800000.),
            ..q
        })
        .npv,
        1e-8,
    );
    near(
        remaining.npv - last.npv,
        last.repayment_slope * 594000.,
        1e-8,
    );
    let expired = priced(
        &s,
        &IndexFixings::empty(&ix),
        s.final_date(),
        false,
        q,
        0.031,
        0.017,
    );
    assert_eq!(
        (
            expired.npv,
            expired.fair_spread,
            expired.fair_clean_price,
            expired.fair_final_cash
        ),
        (
            0.,
            Fair::Unidentifiable,
            Fair::Unidentifiable,
            Fair::Unidentifiable
        )
    );
}
#[test]
fn clean_funding_notional_and_projection_risk_propagate_only_on_owned_cash() {
    let up = d(2024, 6, 17);
    let now = d(2024, 9, 3);
    let (s, idx) = build(
        1e6,
        up,
        Some(d(2025, 6, 14)),
        false,
        Side::PayBond,
        Basis::Market,
        Income::Scheduled,
    );
    let h = market_h(&idx, now);
    type J = Dual<5>;
    let c = J::from_value;
    let v = priced(
        &s,
        &h,
        now,
        false,
        AssetSwapQuote {
            clean_price: J::variable(94.75, 0),
            spread: J::variable(0.0021, 1),
            gearing: c(1.17),
            repayment: Repay::Cash(J::variable(974000., 2)),
        },
        J::variable(0.031, 3),
        J::variable(0.017, 4),
    );
    near(v.npv.d[0], v.clean_price_slope.val, 1e-8);
    near(v.npv.d[1], v.floating_leg_bps.val * 10000., 1e-6);
    near(v.npv.d[2], v.repayment_slope.val, 1e-13);
    let px = |f, nd| {
        priced(
            &s,
            &h,
            now,
            false,
            AssetSwapQuote {
                repayment: Repay::Cash(974000.),
                ..quote()
            },
            f,
            nd,
        )
        .npv
    };
    let eps = 1e-6;
    near(
        v.npv.d[3],
        (px(0.031 + eps, 0.017) - px(0.031 - eps, 0.017)) / (2. * eps),
        0.001,
    );
    near(
        v.npv.d[4],
        (px(0.031, 0.017 + eps) - px(0.031, 0.017 - eps)) / (2. * eps),
        0.001,
    );
}

#[test]
fn mandatory_history_is_not_a_forecast_and_negative_dirty_root_is_not_an_asset_price() {
    let start = d(2024, 6, 17);
    let (s, idx) = build(
        1e6,
        start,
        None,
        false,
        Side::PayBond,
        Basis::Market,
        Income::Scheduled,
    );
    let f = Curve {
        origin: d(2024, 1, 2),
        r: 0.03,
        slope: 0.001,
    };
    let h = IndexFixings::empty(&idx);
    let m = IndexMarket {
        as_of: start,
        history: &h,
        policy: Default::default(),
        forward: &f,
        curve_clock: &Dc::Act360,
    };
    let price = |q| s.price(&m, &f, &Dc::Act365Fixed, SwapValuationDates::at(start), q);
    assert!(matches!(
        price(quote()),
        Err(ql_rates::DatedAssetSwapError::Coupon(
            ql_instruments::IborCouponError::Index(ql_curves::RateIndexError::MissingFixing(_))
        ))
    ));
    // Deterministic external spread owes no index fixing. Still price the
    // actual contract when no economically valid rescaled-notional root exists.
    let v = price(AssetSwapQuote {
        spread: -1.5,
        gearing: 0.,
        ..quote()
    })
    .unwrap();
    assert!(v.npv < 0.);
    assert_eq!(v.fair_clean_price, Fair::Inadmissible);
    assert_eq!(v.fair_final_cash, Fair::Inadmissible);
    assert!(
        price(AssetSwapQuote {
            clean_price: -1000.,
            gearing: 0.,
            ..quote()
        })
        .is_err()
    );
    let early = build(
        1e6,
        start,
        Some(d(2025, 6, 14)),
        true,
        Side::PayBond,
        Basis::Market,
        Income::Scheduled,
    )
    .0;
    let last = early.bond_cashflows().last().unwrap();
    assert_eq!(last.payment_date, d(2025, 6, 16));
    assert_eq!(last.coupon_bps, 0.);
    near(last.amount, 15780.821917808296, 1e-7);
}

#[test]
fn failing_dated_asset_swap_price_rolls_back_active_arena_tape() {
    use ql_ad::{TapeScope, TapeVar};
    use ql_curves::{FixingPolicy, FlatForwardCurve};

    let start = d(2024, 9, 17);
    let as_of = d(2025, 1, 10);
    let (sw, ix) = build(
        1e6,
        start,
        None,
        false,
        Side::PayBond,
        Basis::Market,
        Income::Scheduled,
    );
    let empty_fix = IndexFixings::try_new(&ix, vec![]).unwrap();

    let _guard = TapeScope::guard_with_hessian();
    let [r, p, s] = TapeScope::with_active(|t| [t.input(0.02), t.input(100.0), t.input(0.005)]);
    let curve = FlatForwardCurve::new(as_of, r);
    let market = IndexMarket {
        as_of,
        forward: &curve,
        history: &empty_fix,
        policy: FixingPolicy::default(),
        curve_clock: &Dc::Act365Fixed,
    };
    let q = AssetSwapQuote {
        clean_price: p,
        gearing: TapeVar::one(),
        spread: s,
        repayment: Repay::LastScheduled,
    };
    let before = TapeScope::with_active(|t| (t.ops.len(), t.mark()));
    assert!(
        sw.price(
            &market,
            &curve,
            &Dc::Act365Fixed,
            SwapValuationDates::at(as_of),
            q,
        )
        .is_err()
    );
    assert_eq!(TapeScope::with_active(|t| (t.ops.len(), t.mark())), before);
}
