mod common;

use common::{Curve, d, near};
use ql_ad::{Dual, Real};
use ql_curves::{IndexFixings, RateIndex, YieldTermStructure};
use ql_instruments::{DatedIborSwap, DatedIborSwapTerms, IndexMarket, SwapPayment, SwapType};
use ql_models::HullWhite1F;
use ql_rates::{
    DatedHwSwaption, DatedHwSwaptionError as Error, HwExerciseRight, HwFixingMemoryGrid,
    HwSwaptionGrid,
};
use ql_time::{BusinessDayConvention as Bdc, Date, DayCounter as Dc, Period, ScheduleBuilder};
use std::sync::Arc;
fn curve<T>(r: T) -> Curve<T> {
    Curve::new(d(2024, 3, 4), r, 0.006)
}
fn swap(
    index: &Arc<RateIndex>,
    start: Date,
    end: Date,
    tenor: Period,
    payer: bool,
) -> DatedIborSwap {
    let cal = Arc::new(index.fixing_calendar().clone());
    let sch = ScheduleBuilder::new(start, end, tenor, cal.clone())
        .convention(Bdc::Unadjusted)
        .termination_convention(Bdc::Unadjusted)
        .try_build()
        .unwrap();
    let p = SwapPayment {
        calendar: &cal,
        convention: Bdc::Following,
        lag_business_days: 0,
    };
    DatedIborSwap::from_schedules(
        &sch,
        &sch,
        DatedIborSwapTerms {
            index: index.clone(),
            notional: 1e6,
            side: if payer {
                SwapType::Payer
            } else {
                SwapType::Receiver
            },
            fixed_tenor: tenor,
            float_tenor: tenor,
            fixed_clock: Dc::Act360,
            float_clock: Dc::Act360,
            fixed_payment: p,
            float_payment: p,
            coupon_convention: Default::default(),
        },
    )
    .unwrap()
}
fn grid(n: usize) -> HwFixingMemoryGrid {
    HwFixingMemoryGrid {
        grid: HwSwaptionGrid {
            points: n,
            std_devs: 9.,
        },
        max_node_pairs: 20_000_000,
    }
}
fn scenario<T: Real>(
    periods: usize,
    count: usize,
    notice_days: i32,
    payer: bool,
    basis: T,
    sigma: T,
    control: HwFixingMemoryGrid,
) -> Result<T, Error> {
    let idx = Arc::new(RateIndex::euribor(Period::Months(6)).unwrap());
    let now = d(2024, 3, 4);
    let s = d(2024, 3, 20);
    let p = d(2024, 9, 20);
    let end = if periods == 1 { p } else { d(2025, 3, 20) };
    let h = IndexFixings::empty(&idx);
    let ds = curve(T::from_f64(0.026));
    let fwd = curve(T::from_f64(0.026) + basis);
    let rights = [s, p]
        .iter()
        .take(count)
        .map(|&effective| HwExerciseRight {
            notice: idx
                .fixing_calendar()
                .try_advance(effective, Period::Days(-notice_days), Bdc::Preceding, false)
                .unwrap(),
            effective,
        })
        .collect();
    let k = (fwd.discount_factor(f64::from(s - now) / 365.).val()
        / fwd.discount_factor(f64::from(p - now) / 365.).val()
        - 1.)
        / (f64::from(p - s) / 360.);
    let opt = DatedHwSwaption::new(
        swap(&idx, s, end, Period::Months(6), payer),
        rights,
        T::from_f64(k),
        T::one(),
        T::zero(),
    )?;
    opt.price_with_fixing_memory(
        &HullWhite1F {
            a: T::from_f64(0.08),
            sigma,
        },
        &IndexMarket {
            as_of: now,
            forward: &fwd,
            history: &h,
            policy: Default::default(),
            curve_clock: &Dc::Act365Fixed,
        },
        &ds,
        &Dc::Act365Fixed,
        &Dc::Act365Fixed,
        control,
    )
}

#[test]
fn one_reset_caplet_stops_accumulating_variance_at_fixing_not_later_notice() {
    // Independent Gaussian call on the fixing-date discount-bond ratio.
    let now = d(2024, 3, 4);
    let s = d(2024, 3, 20);
    let f = d(2024, 3, 18);
    let p = d(2024, 9, 20);
    let time = |k| f64::from(k - now) / 365.;
    let b = |a: f64, t: f64| -(-a * t).exp_m1() / a;
    let load = (-0.08_f64 * time(s).mul_add(1., -time(f))).exp()
        * b(0.08, time(p) - time(s))
        * b(0.16, time(f)).sqrt();
    let vol = 0.025;
    let d1 = 0.5 * load * vol;
    let ds = curve(0.026);
    let fwd = curve(0.031);
    let f0 = fwd.discount_factor(time(s)) / fwd.discount_factor(time(p));
    let coeff = 1e6 * ds.discount_factor(time(p)) * f0;
    let pv = coeff * (2. * d1.norm_cdf() - 1.);
    let vega = coeff * d1.norm_pdf() * load;
    for off in [0, 1, 2] {
        let mut control = grid(31);
        control.max_node_pairs = 0; // analytic, not grid-based
        let x = scenario(
            1,
            1,
            off,
            true,
            Dual::<2>::variable(0.005, 0),
            Dual::variable(vol, 1),
            control,
        )
        .unwrap();
        near(x.val, pv, 1e-8);
        near(x.d[1], vega, 2e-7);
        near(x.d[0], coeff * d1.norm_cdf() * (time(p) - time(s)), 2e-6);
    }
}
#[test]
fn stopping_on_observed_fixings_matches_independent_chronological_path_integration() {
    let truth = 4604.558885001131; // independent 1D bridge; direct 800x800 path result 4604.558954
    let pv = |n| scenario(2, 2, 0, true, 0.005, 0.025, grid(n)).unwrap();
    let (coarse, fine) = (pv(201), pv(801));
    assert!((fine - truth).abs() < (coarse - truth).abs());
    near(fine, truth, 0.5);
    // The notice-only reforecast proxy is 4680.488, and averaging the true
    // stored fixing before max gives 4571.0095. Neither is the contract.
    assert!(fine > 4572. && fine < 4678.);
    let mut small = grid(801);
    small.max_node_pairs = 100;
    assert_eq!(
        scenario(2, 2, 0, true, 0.005, 0.025, small),
        Err(Error::WorkLimit)
    );
}
#[test]
fn overlapping_memory_and_an_ambiguous_shortened_stub_are_not_reforecast() {
    let now = d(2024, 3, 4);
    let s = d(2024, 3, 20);
    let end = d(2024, 9, 20);
    let ix = Arc::new(RateIndex::euribor(Period::Months(6)).unwrap());
    let h = IndexFixings::empty(&ix);
    let ds = curve(0.026);
    let market = IndexMarket {
        as_of: now,
        forward: &ds,
        history: &h,
        policy: Default::default(),
        curve_clock: &Dc::Act365Fixed,
    };
    let m = HullWhite1F {
        a: 0.08,
        sigma: 0.025,
    };
    let price = |end, rights| {
        DatedHwSwaption::new(
            swap(&ix, s, end, Period::Months(6), true),
            rights,
            0.03,
            1.,
            0.,
        )
        .unwrap()
        .price_with_fixing_memory(
            &m,
            &market,
            &ds,
            &Dc::Act365Fixed,
            &Dc::Act365Fixed,
            grid(101),
        )
    };
    let ex = |notice| HwExerciseRight {
        notice,
        effective: s,
    };
    assert_eq!(
        price(end, vec![ex(s.add_days(-1)), ex(s)]),
        Err(Error::OverlappingMemory)
    );
    assert_eq!(
        price(d(2024, 6, 20), vec![ex(s)]),
        Err(Error::NonIndexMemory)
    );
    // Already-published observations do not create stochastic memory windows.
    let known = IndexFixings::try_new(&ix, vec![(d(2024, 3, 18), 0.05)]).unwrap();
    let o = DatedHwSwaption::new(
        swap(&ix, s, end, Period::Months(6), true),
        vec![ex(s.add_days(-1)), ex(s)],
        0.03,
        1.,
        0.,
    )
    .unwrap();
    let k = IndexMarket {
        as_of: d(2024, 3, 19),
        history: &known,
        ..market
    };
    let base = o
        .price(
            &m,
            &k,
            &ds,
            &Dc::Act365Fixed,
            &Dc::Act365Fixed,
            grid(101).grid,
        )
        .unwrap();
    near(
        o.price_with_fixing_memory(&m, &k, &ds, &Dc::Act365Fixed, &Dc::Act365Fixed, grid(101))
            .unwrap(),
        base,
        1e-8,
    );
}

#[test]
fn distinct_lagged_weekly_fixings_at_one_notice_need_more_than_one_state() {
    let now = d(2024, 3, 4);
    let s = d(2024, 6, 17);
    let end = d(2024, 7, 1);
    let cal = Arc::new(ql_time::BitsetCalendar::weekend_only());
    let tenor = Period::Weeks(1);
    let idx = Arc::new(
        RateIndex::ibor("weekly", tenor, cal, 10, Bdc::Following, false, Dc::Act360).unwrap(),
    );
    let h = IndexFixings::empty(&idx);
    let ds = curve(0.026);
    let rights = vec![HwExerciseRight {
        notice: d(2024, 6, 14),
        effective: s,
    }];
    let o = DatedHwSwaption::new(swap(&idx, s, end, tenor, true), rights, 0.02, 1., 0.).unwrap();
    let m = IndexMarket {
        as_of: now,
        policy: Default::default(),
        history: &h,
        forward: &ds,
        curve_clock: &Dc::Act365Fixed,
    };
    // Both weekly coupons have fixed (Jun3 and Jun10) by the Jun14 decision.
    assert_eq!(
        o.price_with_fixing_memory(
            &HullWhite1F {
                a: 0.08,
                sigma: 0.025
            },
            &m,
            &ds,
            &Dc::Act365Fixed,
            &Dc::Act365Fixed,
            grid(101)
        ),
        Err(Error::OverlappingMemory)
    );
    near(
        o.price_with_fixing_memory(
            &HullWhite1F { a: 0.08, sigma: 0. },
            &m,
            &ds,
            &Dc::Act365Fixed,
            &Dc::Act365Fixed,
            grid(101),
        )
        .unwrap(),
        o.price(
            &HullWhite1F { a: 0.08, sigma: 0. },
            &m,
            &ds,
            &Dc::Act365Fixed,
            &Dc::Act365Fixed,
            grid(101).grid,
        )
        .unwrap(),
        1e-9,
    );
}
#[test]
fn two_rights_risk_differentiates_the_observed_fixing_and_the_continuation() {
    let vol = 0.025;
    let x = scenario(
        2,
        2,
        0,
        true,
        Dual::<1>::from_value(0.005),
        Dual::variable(vol, 0),
        grid(171),
    )
    .unwrap();
    let eval = |v| scenario(2, 2, 0, true, 0.005, v, grid(171)).unwrap();
    let eps = 1e-7;
    near(
        x.d[0],
        (eval(vol + eps) - eval(vol - eps)) / (2. * eps),
        0.02,
    );
}

#[test]
fn both_hull_white_entries_restore_the_tape_after_a_late_error() {
    use ql_ad::{TapeScope, TapeVar};
    let now = d(2024, 3, 4);
    let s = d(2024, 3, 20);
    let p = d(2025, 3, 20);
    let idx = Arc::new(RateIndex::euribor(Period::Months(6)).unwrap());
    let h = IndexFixings::empty(&idx);
    let dc = Dc::Act365Fixed;
    let guard = TapeScope::guard();
    let x = TapeScope::with_active(|t| t.input(0.03));
    let f = curve(x);
    let market = IndexMarket {
        as_of: now,
        forward: &f,
        history: &h,
        policy: Default::default(),
        curve_clock: &dc,
    };
    let c = TapeVar::from_f64;
    let opt = DatedHwSwaption::new(
        swap(&idx, s, p, Period::Months(6), true),
        vec![HwExerciseRight {
            notice: s,
            effective: s,
        }],
        c(0.04),
        c(1.),
        c(0.),
    )
    .unwrap();
    let m = HullWhite1F {
        a: c(0.05),
        sigma: c(0.02),
    };
    TapeScope::set_mark();
    let state = || TapeScope::with_active(|t| (t.len(), t.mark()));
    let before = state();
    assert!(matches!(
        opt.price(&m, &market, &f, &dc, &dc, grid(21).grid),
        Err(Error::UnresolvedBeforeNotice(..))
    ));
    let after = state();
    let mut budget = grid(21);
    budget.max_node_pairs = 1;
    assert_eq!(
        opt.price_with_fixing_memory(&m, &market, &f, &dc, &dc, budget),
        Err(Error::WorkLimit)
    );
    assert_eq!((after, state()), (before, before));
    guard.stop().unwrap().clear();
}

#[test]
fn a_sub_ulp_deposit_keeps_its_cash_and_delta_in_the_single_reset_law() {
    use ql_curves::FlatForwardCurve;
    let now = d(2024, 3, 4);
    let s = d(2024, 3, 20);
    let p = d(2024, 9, 20);
    let idx = Arc::new(RateIndex::euribor(Period::Months(6)).unwrap());
    let h = IndexFixings::empty(&idx);
    let dc = Dc::Act365Fixed;
    type J = Dual<1>;
    let c = J::from_value;
    let discount = FlatForwardCurve::new(now, c(0.));
    for sign in [1., -1.] {
        let r = J::new(sign * 1e-18, 0);
        let f = FlatForwardCurve::new(now, r);
        let market = IndexMarket {
            as_of: now,
            forward: &f,
            history: &h,
            policy: Default::default(),
            curve_clock: &dc,
        };
        let opt = DatedHwSwaption::new(
            swap(&idx, s, p, Period::Months(6), sign > 0.),
            vec![HwExerciseRight {
                notice: s,
                effective: s,
            }],
            c(0.),
            c(1.),
            c(0.),
        )
        .unwrap();
        let m = HullWhite1F {
            a: c(0.05),
            sigma: c(1e-25),
        };
        let pv = opt
            .price_with_fixing_memory(&m, &market, &discount, &dc, &dc, grid(21))
            .unwrap();
        let expected = (r * (f64::from(p - s) / 365.)).exp_m1() * (sign * 1e6);
        near(pv.val / expected.val, 1., 2e-14);
        near(pv.d[0] / expected.d[0], 1., 2e-14);
    }
}
