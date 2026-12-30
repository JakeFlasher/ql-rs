mod common;

use common::{Curve, d, near};
use ql_ad::{Dual, Real};
use ql_curves::{FixingPolicy, IndexFixings, RateIndex};
use ql_instruments::{DatedIborSwap, DatedIborSwapTerms, IndexMarket, SwapPayment, SwapType};
use ql_models::HullWhite1F;
use ql_rates::{
    BermudanSwaption, DatedHwSwaption, DatedHwSwaptionError, Fd1dHullWhiteBermudanEngine,
    HullWhiteBermudanTreeEngine, HwExerciseRight, HwSwaptionGrid, SwaptionSettlement,
};
use ql_time::{
    BitsetCalendar, BusinessDayConvention as Bdc, Date, DateGenerationRule, DayCounter as Dc,
    Period, ScheduleBuilder,
};
use std::sync::Arc;
fn all_days() -> Arc<BitsetCalendar> {
    let (a, b) = (d(2020, 1, 1), d(2035, 1, 1));
    Arc::new(
        BitsetCalendar::from_business_day_mask("all", a, b, &vec![true; (b - a + 1) as usize])
            .unwrap(),
    )
}
#[allow(clippy::too_many_arguments)]
fn underlying(
    index: &Arc<RateIndex>,
    start: Date,
    end: Date,
    fx: Period,
    fl: Period,
    fixed_dc: Dc,
    float_dc: Dc,
    side: SwapType,
    pay_bdc: Bdc,
    lag: u32,
) -> DatedIborSwap {
    let cal = Arc::new(index.fixing_calendar().clone());
    let schedule = |tenor| {
        ScheduleBuilder::new(start, end, tenor, cal.clone())
            .convention(Bdc::Unadjusted)
            .termination_convention(Bdc::Unadjusted)
            .rule(DateGenerationRule::Backward)
            .try_build()
            .unwrap()
    };
    let pay = SwapPayment {
        calendar: &cal,
        convention: pay_bdc,
        lag_business_days: lag,
    };
    DatedIborSwap::from_schedules(
        &schedule(fx),
        &schedule(fl),
        DatedIborSwapTerms {
            side,
            notional: 1e6,
            index: index.clone(),
            fixed_tenor: fx,
            float_tenor: fl,
            fixed_clock: fixed_dc,
            float_clock: float_dc,
            fixed_payment: pay,
            float_payment: pay,
            coupon_convention: Default::default(),
        },
    )
    .unwrap()
}
fn right(notice: Date) -> HwExerciseRight {
    HwExerciseRight {
        notice,
        effective: notice,
    }
}
fn grid(n: usize) -> HwSwaptionGrid {
    HwSwaptionGrid {
        points: n,
        std_devs: 9.,
    }
}
// Geometry of the compiled single-curve/multicurve FD, Jamshidian and tree controls.
fn fixture(sc: usize, multi: bool, payer: bool, n: usize) -> Result<f64, DatedHwSwaptionError> {
    let now = d(2024, 1, 15);
    let fixed = sc == 5 || sc == 6;
    let start = if fixed {
        now.add_days(4)
    } else {
        d(2025, 1, 15)
    };
    let end = if sc == 4 {
        d(2029, 10, 20)
    } else {
        start.add_months(if fixed { 24 } else { 48 }, false)
    };
    let tenor = if sc == 3 {
        Period::Months(6)
    } else if sc == 4 {
        Period::Months(3)
    } else {
        Period::Years(1)
    };
    let index = Arc::new(
        RateIndex::ibor(
            "test",
            tenor,
            all_days(),
            if fixed { 5 } else { 0 },
            Bdc::Unadjusted,
            false,
            Dc::Act365Fixed,
        )
        .unwrap(),
    );
    let h = IndexFixings::try_new(
        &index,
        if fixed {
            vec![(start.add_days(-5), if sc == 5 { 0.095 } else { 0.002 })]
        } else {
            vec![]
        },
    )
    .unwrap();
    let swap = underlying(
        &index,
        start,
        end,
        Period::Years(1),
        tenor,
        if sc == 4 { Dc::Act360 } else { Dc::Act365Fixed },
        Dc::Act365Fixed,
        if payer {
            SwapType::Payer
        } else {
            SwapType::Receiver
        },
        Bdc::Unadjusted,
        0,
    );
    let mut ex = if fixed {
        vec![start.add_days(-1)]
    } else if sc == 7 {
        vec![start.add_days(-6)]
    } else if sc == 3 {
        vec![start.add_months(6, false)]
    } else {
        vec![start]
    };
    if multi {
        if sc == 3 {
            ex.extend([start.add_months(18, false), start.add_months(30, false)]);
        } else if sc == 4 {
            ex.extend(swap.fixed_leg()[1..3].iter().map(|f| f.accrual_start));
        } else {
            ex.extend((1..=3).map(|i| start.add_months(12 * i, false)));
        }
    }
    let r = if sc == 0 { 0.031 } else { 0.012 };
    let slope = if sc == 0 { 0. } else { 0.006 };
    let disc = Curve {
        origin: now,
        r,
        slope,
    };
    let fwd = Curve {
        origin: now,
        r: r + if sc == 2 { 0.008 } else { 0. },
        slope,
    };
    let m = IndexMarket {
        as_of: now,
        history: &h,
        policy: Default::default(),
        forward: &fwd,
        curve_clock: &Dc::Act365Fixed,
    };
    let product = DatedHwSwaption::new(
        swap,
        ex.into_iter().map(right).collect(),
        if sc == 8 { 0.022 } else { 0.031 },
        1.,
        if sc == 4 { 0.0035 } else { 0. },
    )
    .unwrap();
    product.price(
        &HullWhite1F {
            a: 0.08,
            sigma: if sc == 8 { 1e-6 } else { 0.011 },
        },
        &m,
        &disc,
        &Dc::Act365Fixed,
        &Dc::Act365Fixed,
        grid(n),
    )
}

#[test]
fn separate_dated_legs_and_historical_resets_match_independent_hull_white_values() {
    near(fixture(1, false, true, 801).unwrap(), 12334.8136871383, 1.2); // Jamshidian
    near(fixture(2, true, true, 801).unwrap(), 39150.195, 1.8); // +80bp deterministic basis
    near(fixture(3, true, true, 801).unwrap(), 33560.630, 1.8); // float resets between annual fixed coupons
    near(fixture(4, true, false, 801).unwrap(), 10504.862, 1.8); // stub, independent accrual clock and spread
    near(fixture(5, false, true, 401).unwrap(), 53856.122, 0.02); // already fixed before valuation
    near(fixture(6, false, true, 401).unwrap(), 0., 0.01);
    near(fixture(8, false, true, 401).unwrap(), 30418.595, 0.01);
}

#[test]
fn conditional_state_centering_reprices_existing_hw_engines_on_matched_geometry() {
    let now = d(2024, 1, 15);
    let curve = Curve {
        origin: now,
        r: 0.012,
        slope: 0.006,
    };
    let times = (0..=4)
        .map(|i| f64::from(d(2025 + i, 1, 15) - now) / 365.)
        .collect::<Vec<_>>();
    let s = BermudanSwaption {
        notional: 1e6,
        strike: 0.031,
        exercise_times: times[..4].to_vec(),
        swap_times: times,
        is_payer: true,
        settlement: SwaptionSettlement::Physical,
    };
    let hw = HullWhite1F {
        a: 0.08,
        sigma: 0.011,
    };
    let expected = 22530.409;
    near(
        Fd1dHullWhiteBermudanEngine {
            time_steps: 192,
            state_points: 385,
        }
        .price_single_curve(&hw, &curve, &s),
        expected,
        2.0,
    );
    near(
        HullWhiteBermudanTreeEngine { steps: 300 }.price_single_curve(&hw, &curve, &s),
        expected,
        40.,
    );
}

#[test]
fn actual_euribor_stub_uses_its_own_fixing_span_payment_roll_and_delivery() {
    let now = d(2024, 7, 8);
    let index = Arc::new(RateIndex::euribor(Period::Months(3)).unwrap());
    let start = d(2025, 6, 16);
    let end = d(2029, 9, 22);
    let swap = underlying(
        &index,
        start,
        end,
        Period::Years(1),
        Period::Months(3),
        Dc::Thirty360Us,
        Dc::Act360,
        SwapType::Payer,
        Bdc::Following,
        0,
    );
    let first = &swap.floating_leg()[0];
    assert_eq!(
        (
            first.fixing_date(),
            first.accrual_end(),
            first.fixing_end_date(),
            first.payment_date()
        ),
        (
            d(2025, 6, 12),
            d(2025, 6, 22),
            d(2025, 6, 23),
            d(2025, 6, 23)
        )
    );
    let h = IndexFixings::empty(&index);
    let disc = Curve {
        origin: now,
        r: 0.012,
        slope: 0.006,
    };
    let fwd = Curve {
        origin: now,
        r: 0.020,
        slope: 0.006,
    };
    let m = IndexMarket {
        as_of: now,
        history: &h,
        policy: Default::default(),
        forward: &fwd,
        curve_clock: &Dc::Act365Fixed,
    };
    let rights = [
        (d(2025, 6, 12), start),
        (d(2025, 9, 18), d(2025, 9, 22)),
        (d(2026, 9, 18), d(2026, 9, 22)),
    ]
    .map(|(notice, effective)| HwExerciseRight { notice, effective })
    .to_vec();
    let o = DatedHwSwaption::new(swap, rights, 0.031, 1., 0.002).unwrap();
    let price = |s, n| {
        o.price(
            &HullWhite1F { a: 0.08, sigma: s },
            &m,
            &disc,
            &Dc::Act365Fixed,
            &Dc::Act365Fixed,
            grid(n),
        )
        .unwrap()
    };
    near(price(0.011, 801), 46511.00144, 1.5); // independent payment-numeraire recursion; QL FD160=46510.561
    near(price(0., 3), 39393.5281171934, 1e-7);
}
#[test]
fn lagged_payment_uses_its_measure_and_independent_forward_clock_with_ad() {
    let now = d(2024, 1, 15);
    let start = d(2025, 1, 15);
    let end = d(2025, 7, 15);
    let tenor = Period::Months(6);
    let index = Arc::new(
        RateIndex::ibor(
            "term",
            tenor,
            all_days(),
            0,
            Bdc::Unadjusted,
            false,
            Dc::Act360,
        )
        .unwrap(),
    );
    let h = IndexFixings::empty(&index);
    let swap = underlying(
        &index,
        start,
        end,
        tenor,
        tenor,
        Dc::Act360,
        Dc::Act360,
        SwapType::Payer,
        Bdc::Unadjusted,
        45,
    );
    let r = HwExerciseRight {
        notice: now,
        effective: start,
    };
    type J = Dual<2>;
    let c = J::from_value;
    let o = DatedHwSwaption::new(swap, vec![r], c(0.), c(1.), c(0.001)).unwrap();
    let disc = Curve {
        origin: now,
        r: c(0.025),
        slope: 0.,
    };
    let fwd = Curve {
        origin: now,
        r: J::variable(0.048, 0),
        slope: 0.,
    };
    let m = IndexMarket {
        as_of: now,
        history: &h,
        policy: Default::default(),
        forward: &fwd,
        curve_clock: &Dc::Act360,
    };
    let v = o
        .price(
            &HullWhite1F {
                a: c(0.08),
                sigma: J::variable(0.18, 1),
            },
            &m,
            &disc,
            &Dc::Act365Fixed,
            &Dc::Act365Fixed,
            grid(65),
        )
        .unwrap();
    // Notice is today: exercise embeds the expected future coupon, not a
    // call on that fixing. Independent direct numerical integral under payment measure.
    near(v.val, 22247.79788745769, 1e-7);
    near(v.d[0], 493741.9170601, 1e-3);
    near(v.d[1], -18775.5196457, 1e-3);
}
#[test]
fn unpublished_path_before_notice_cannot_be_inserted_as_a_known_fixing() {
    let now = d(2024, 1, 15);
    let a = now.add_days(10);
    let notice = a.add_days(-1);
    let tenor = Period::Months(6);
    let idx = Arc::new(
        RateIndex::ibor(
            "lag",
            tenor,
            all_days(),
            5,
            Bdc::Unadjusted,
            false,
            Dc::Act360,
        )
        .unwrap(),
    );
    let swap = underlying(
        &idx,
        a,
        a.add_months(6, false),
        tenor,
        tenor,
        Dc::Act360,
        Dc::Act360,
        SwapType::Payer,
        Bdc::Unadjusted,
        0,
    );
    let fix = swap.floating_leg()[0].fixing_date();
    let h = IndexFixings::try_new(&idx, vec![(fix, 0.12)]).unwrap();
    let curve = Curve {
        origin: now,
        r: 0.03,
        slope: 0.,
    };
    let r = HwExerciseRight {
        notice,
        effective: a,
    };
    assert!(DatedHwSwaption::new(swap.clone(), vec![r, r], 0.05, 1., 0.).is_err());
    let o = DatedHwSwaption::new(swap, vec![r], 0.05, 1., 0.).unwrap();
    let p = |as_of, history, policy| {
        o.price(
            &HullWhite1F {
                a: 0.08,
                sigma: 0.011,
            },
            &IndexMarket {
                as_of,
                history,
                policy,
                forward: &curve,
                curve_clock: &Dc::Act360,
            },
            &curve,
            &Dc::Act365Fixed,
            &Dc::Act365Fixed,
            grid(101),
        )
    };
    assert_eq!(
        p(now, &h, Default::default()),
        Err(DatedHwSwaptionError::UnresolvedBeforeNotice(fix, notice))
    );
    assert!(p(fix, &h, Default::default()).unwrap() > 10000.); // today's stored observation is permitted
    assert!(matches!(
        p(
            fix,
            &h,
            FixingPolicy {
                today: ql_curves::TodayFixing::Forecast,
                ..Default::default()
            }
        ),
        Err(DatedHwSwaptionError::UnresolvedBeforeNotice(..))
    ));
    let missing = IndexFixings::empty(&idx);
    assert!(matches!(
        p(notice, &missing, Default::default()),
        Err(DatedHwSwaptionError::Index(_))
    ));
    assert_eq!(
        p(notice.add_days(1), &missing, Default::default()).unwrap(),
        0.
    );
}
#[test]
fn bermudan_risk_propagates_through_curve_volatility_and_gaussian_transition() {
    let now = d(2024, 1, 15);
    let start = d(2025, 1, 15);
    let tenor = Period::Years(1);
    let idx = Arc::new(
        RateIndex::ibor(
            "x",
            tenor,
            all_days(),
            0,
            Bdc::Unadjusted,
            false,
            Dc::Act365Fixed,
        )
        .unwrap(),
    );
    let h = IndexFixings::empty(&idx);
    let swap = underlying(
        &idx,
        start,
        d(2029, 1, 15),
        tenor,
        tenor,
        Dc::Act365Fixed,
        Dc::Act365Fixed,
        SwapType::Receiver,
        Bdc::Unadjusted,
        0,
    );
    fn calc<T: Real>(s: &DatedIborSwap, h: &IndexFixings, now: Date, p: [T; 3]) -> T {
        let [r, sigma, a] = p;
        let disc = Curve {
            origin: now,
            r: T::from_f64(0.012),
            slope: 0.006,
        };
        let fwd = Curve {
            origin: now,
            r,
            slope: 0.006,
        };
        let market = IndexMarket {
            as_of: now,
            history: h,
            policy: Default::default(),
            forward: &fwd,
            curve_clock: &Dc::Act365Fixed,
        };
        DatedHwSwaption::new(
            s.clone(),
            [d(2025, 1, 15), d(2026, 1, 15), d(2027, 1, 15)]
                .map(right)
                .into(),
            T::from_f64(0.031),
            T::one(),
            T::zero(),
        )
        .unwrap()
        .price(
            &HullWhite1F { a, sigma },
            &market,
            &disc,
            &Dc::Act365Fixed,
            &Dc::Act365Fixed,
            grid(151),
        )
        .unwrap()
    }
    let p = [0.013, 0.011, 0.08];
    let x = calc(
        &swap,
        &h,
        now,
        std::array::from_fn(|i| Dual::<3>::variable(p[i], i)),
    );
    for i in 0..3 {
        let mut hi = p;
        let mut lo = p;
        hi[i] += 1e-7;
        lo[i] -= 1e-7;
        let fd = (calc(&swap, &h, now, hi) - calc(&swap, &h, now, lo)) / 2e-7;
        near(x.d[i], fd, 0.01);
    }
}

#[test]
fn zero_volatility_before_notice_fixings_match_the_best_actual_deterministic_swap() {
    let now = d(2024, 1, 15);
    let first = d(2024, 7, 15);
    let later = d(2025, 7, 15);
    let end = d(2027, 7, 15);
    let tenor = Period::Months(6);
    let ix = Arc::new(
        RateIndex::ibor(
            "lag",
            tenor,
            all_days(),
            2,
            Bdc::Unadjusted,
            false,
            Dc::Act360,
        )
        .unwrap(),
    );
    let swap = |s| {
        underlying(
            &ix,
            s,
            end,
            tenor,
            tenor,
            Dc::Act365Fixed,
            Dc::Act360,
            SwapType::Payer,
            Bdc::Unadjusted,
            0,
        )
    };
    let full = swap(first);
    let tail = swap(later);
    let rights = [first, later].map(|s| HwExerciseRight {
        notice: s.add_days(-1),
        effective: s,
    });
    let h = IndexFixings::try_new(&ix, vec![(first.add_days(-2), 0.2)]).unwrap(); // future stored print must be inert
    for bump in [0., 0.0001] {
        type J = Dual<1>;
        let c = J::from_value;
        let f = Curve {
            origin: now,
            r: J::variable(0.008 + bump, 0),
            slope: 0.017,
        };
        let ds = Curve {
            origin: now,
            r: c(0.025),
            slope: 0.,
        };
        let m = IndexMarket {
            as_of: now,
            history: &h,
            policy: Default::default(),
            forward: &f,
            curve_clock: &Dc::Act360,
        };
        let value = |s: &DatedIborSwap| {
            s.price(
                &m,
                &ds,
                &Dc::Act365Fixed,
                ql_curves::SwapValuationDates::at(now),
                c(0.04),
                c(1.),
                c(0.),
            )
            .unwrap()
            .npv
        };
        let expected = value(&tail);
        assert!(expected.val > value(&full).val && expected.val > 0.);
        let option =
            DatedHwSwaption::new(full.clone(), rights.to_vec(), c(0.04), c(1.), c(0.)).unwrap();
        let price = |sigma| {
            option.price(
                &HullWhite1F { a: c(0.08), sigma },
                &m,
                &ds,
                &Dc::Act365Fixed,
                &Dc::Act365Fixed,
                grid(51),
            )
        };
        let p = price(c(0.)).unwrap();
        near(p.val, expected.val, 1e-8);
        near(p.d[0], expected.d[0], 1e-8);
        if bump == 0. {
            let f = Curve {
                origin: now,
                r: 0.008,
                slope: 0.017,
            };
            let ds = Curve {
                origin: now,
                r: 0.025,
                slope: 0.,
            };
            let m = IndexMarket {
                as_of: now,
                history: &h,
                policy: Default::default(),
                forward: &f,
                curve_clock: &Dc::Act360,
            };
            let opt = DatedHwSwaption::new(full.clone(), rights.to_vec(), 0.04, 1., 0.).unwrap();
            for (b, sigma, eta, rho) in [(0.16, 0., 0., 0.3), (0.08, 0.01, 0.01, -1.)] {
                let pv = opt
                    .price_g2(
                        &ql_rates::G2PlusPlus {
                            a: 0.08,
                            b,
                            sigma,
                            eta,
                            rho,
                        },
                        &m,
                        &ds,
                        &Dc::Act365Fixed,
                        &Dc::Act365Fixed,
                        Default::default(),
                    )
                    .unwrap();
                near(pv, expected.val, 1e-8);
            }
        }
        assert!(matches!(
            price(c(0.001)),
            Err(DatedHwSwaptionError::UnresolvedBeforeNotice(..))
        ));
        assert!(matches!(
            price(J::variable(0., 0)),
            Err(DatedHwSwaptionError::InvalidGrid)
        ));
    }
    let now = first.add_days(-1);
    let no_history = IndexFixings::empty(&ix);
    let f = Curve {
        origin: now,
        r: 0.04,
        slope: 0.,
    };
    let option = DatedHwSwaption::new(full, rights.to_vec(), 0.04, 1., 0.).unwrap();
    let no_data = option.price(
        &HullWhite1F { a: 0.08, sigma: 0. },
        &IndexMarket {
            as_of: now,
            history: &no_history,
            policy: Default::default(),
            forward: &f,
            curve_clock: &Dc::Act360,
        },
        &f,
        &Dc::Act365Fixed,
        &Dc::Act365Fixed,
        grid(51),
    );
    assert!(matches!(
        no_data,
        Err(DatedHwSwaptionError::Index(
            ql_curves::RateIndexError::MissingFixing(_)
        ))
    ));
}

#[test]
fn fd1d_hw_bermudan_engine_rejects_nonfinite_ad_lanes_and_returns_nan_not_zero() {
    use ql_ad::{Dual, Real, TapeScope, TapeVar};
    use ql_curves::FlatForwardCurve;
    use ql_rates::{FdHwSwaptionError, SwaptionSettlement};

    let engine = Fd1dHullWhiteBermudanEngine {
        time_steps: 12,
        state_points: 51,
    };
    let s = BermudanSwaption {
        notional: 1000.0,
        strike: 0.03,
        exercise_times: vec![1.0, 2.0],
        swap_times: vec![1.0, 2.0, 3.0],
        is_payer: true,
        settlement: SwaptionSettlement::Physical,
    };
    let curve_d = FlatForwardCurve::new(d(2025, 1, 2), Dual::<1>::from_value(0.03));
    let hw_nan_lane = HullWhite1F {
        a: Dual::from_value(0.05),
        sigma: Dual {
            val: 0.01,
            d: [f64::NAN],
        },
    };
    assert_eq!(
        engine.try_price(&hw_nan_lane, &curve_d, &curve_d, &s),
        Err(FdHwSwaptionError::NonFinite)
    );
    let unchecked = engine.price(&hw_nan_lane, &curve_d, &curve_d, &s);
    assert!(unchecked.val.is_nan(), "expected NaN, got {unchecked:?}");

    // PDE blowup / NaN curve rolls back ArenaTape cleanly.
    let guard = TapeScope::guard();
    let r_tv = TapeScope::with_active(|t| t.input(f64::NAN));
    let before = TapeScope::with_active(|t| t.len());
    let curve_tv = FlatForwardCurve::new(d(2025, 1, 2), r_tv);
    let hw_tv = HullWhite1F {
        a: TapeVar::from_f64(0.05),
        sigma: TapeVar::from_f64(0.01),
    };
    assert_eq!(
        engine.try_price(&hw_tv, &curve_tv, &curve_tv, &s),
        Err(FdHwSwaptionError::NonFinite)
    );
    assert_eq!(TapeScope::with_active(|t| t.len()), before);
    let _ = guard.stop();
}

#[test]
fn same_day_hw_exercise_has_no_remaining_optional_time_with_inclusive_clock() {
    let now = d(2025, 1, 7);
    let start = now.add_days(7);
    let end = start.add_months(12, false);
    let tenor = Period::Years(1);
    let idx = Arc::new(
        RateIndex::ibor(
            "same-day",
            tenor,
            all_days(),
            0,
            Bdc::Unadjusted,
            false,
            Dc::Act365Fixed,
        )
        .unwrap(),
    );
    let swap = underlying(
        &idx,
        start,
        end,
        tenor,
        tenor,
        Dc::Act365Fixed,
        Dc::Act365Fixed,
        SwapType::Payer,
        Bdc::Unadjusted,
        0,
    );
    let opt = DatedHwSwaption::new(
        swap,
        vec![HwExerciseRight {
            notice: now,
            effective: start,
        }],
        0.,
        1.,
        0.,
    )
    .unwrap();
    let curve = Curve {
        origin: now,
        r: 0.,
        slope: 0.,
    };
    let market = IndexMarket {
        as_of: now,
        history: &IndexFixings::empty(&idx),
        policy: Default::default(),
        forward: &curve,
        curve_clock: &Dc::Act365Fixed,
    };
    for clock in [Dc::Act365Fixed, Dc::Act360IncludeLast] {
        let pv = opt
            .price(
                &HullWhite1F {
                    a: 0.1,
                    sigma: 0.03,
                },
                &market,
                &curve,
                &Dc::Act365Fixed,
                &clock,
                grid(101),
            )
            .unwrap();
        assert!(pv.abs() < 1e-9, "{clock:?} {pv}");
    }
}

#[test]
fn the_terminal_numeraire_cancels_before_discounting_a_delivered_cashflow() {
    use ql_curves::DiscountCurve;
    let at = d(2025, 1, 1);
    let s = at.add_days(365);
    let end = s.add_days(730);
    let dc = Dc::Act365Fixed;
    let tenor = Period::Years(1);
    let idx = Arc::new(
        RateIndex::ibor(
            "annual",
            tenor,
            all_days(),
            0,
            Bdc::Unadjusted,
            false,
            dc.clone(),
        )
        .unwrap(),
    );
    let swap = underlying(
        &idx,
        s,
        end,
        tenor,
        tenor,
        dc.clone(),
        dc.clone(),
        SwapType::Payer,
        Bdc::Unadjusted,
        0,
    );
    let option = DatedHwSwaption::new(swap, vec![right(s)], -0.1, 0., 0.).unwrap();
    let f = DiscountCurve::new(at, vec![2., 3.], vec![0.9, 1e-312]);
    let h = IndexFixings::empty(&idx);
    let m = IndexMarket {
        as_of: at,
        policy: Default::default(),
        history: &h,
        forward: &f,
        curve_clock: &dc,
    };
    let pv = option
        .price(
            &HullWhite1F { a: 0.03, sigma: 0. },
            &m,
            &f,
            &dc,
            &dc,
            grid(21),
        )
        .unwrap();
    near(pv, 90000., 1e-8);
}

fn midcurve(strike: f64, payer: bool) -> ql_rates::MidCurveSwaptionSpec {
    ql_rates::MidCurveSwaptionSpec {
        notional: -1_000.,
        strike,
        option_expiry: 1.,
        forward_swap_times: vec![2.5, 4.],
        is_payer: payer,
    }
}

#[test]
fn one_deposit_midcurve_exchanges_two_bonds_and_retains_mixed_risk() {
    use ql_ad::Dual2;
    use ql_rates::{G2PlusPlus, price_midcurve_swaption_g2pp, price_midcurve_swaption_hw1f};
    type J = Dual2<2>;
    let c = J::from_value;
    let f = J::variable(0.03, 0);
    let sigma = J::variable(0.012, 1);
    let at = d(2025, 1, 1);
    let ois = Curve::flat(at, c(0.02));
    let forward = Curve::flat(at, f);
    let hw = HullWhite1F { a: c(0.), sigma };
    let g2 = G2PlusPlus {
        a: c(0.),
        sigma,
        b: c(0.),
        eta: c(0.015),
        rho: c(-0.3),
    };
    for payer in [true, false] {
        let s = midcurve(0.032, payer);
        let expected = |vol| {
            ql_vol::black76_price(
                (f * 1.5).exp(),
                c(1. + s.strike * 1.5),
                vol * 1.5,
                c(1.),
                c((-0.08_f64).exp()),
                payer,
            ) * s.notional
        };
        let compare = |v: J, reference: J| {
            near(v.val, reference.val, 1e-11);
            for i in 0..2 {
                near(v.d1[i], reference.d1[i], 2e-10);
                for j in 0..2 {
                    near(v.d2[i][j], reference.d2[i][j], 1e-8);
                }
            }
        };
        compare(
            price_midcurve_swaption_hw1f(&hw, &ois, &forward, &s),
            expected(sigma),
        );
        let effective = (sigma * sigma + g2.eta * g2.eta + g2.rho * g2.eta * sigma * 2.).sqrt();
        compare(
            price_midcurve_swaption_g2pp(&g2, &ois, &forward, &s, 32),
            expected(effective),
        );
    }
}

#[test]
fn midcurve_with_deferred_start_keeps_the_small_atm_volatility() {
    let curve = Curve::flat(d(2025, 1, 1), 0.);
    let s = midcurve(0., true);
    for sigma in [1e-18, 1e-200] {
        let model = HullWhite1F { a: 0., sigma };
        let pv = ql_rates::price_midcurve_swaption_hw1f(&model, &curve, &curve, &s);
        near(
            pv / (s.notional * sigma),
            1.5 / std::f64::consts::TAU.sqrt(),
            1e-13,
        );
    }
}

#[test]
fn deferred_g2_swaption_reduces_to_the_one_factor_basket() {
    let at = d(2025, 1, 1);
    let ois = Curve::flat(at, 0.02);
    let forward = Curve::flat(at, 0.03);
    let g2 = ql_rates::G2PlusPlus {
        a: 0.03,
        sigma: 0.01,
        b: 0.03,
        eta: 0.012,
        rho: -0.4,
    };
    let hw = HullWhite1F {
        a: 0.03,
        sigma: (0.01_f64.powi(2) + 0.012_f64.powi(2) - 0.8 * 0.01 * 0.012).sqrt(),
    };
    for payer in [true, false] {
        let s = ql_rates::MidCurveSwaptionSpec {
            forward_swap_times: vec![2.5, 3., 4., 5., 6.],
            ..midcurve(0.025, payer)
        };
        let one = ql_rates::price_midcurve_swaption_hw1f(&hw, &ois, &forward, &s);
        let two = ql_rates::price_midcurve_swaption_g2pp(&g2, &ois, &forward, &s, 40);
        assert!(one < 0. && two < 0.);
        near(one, two, 1e-10);
    }
}

#[test]
fn signed_midcurve_coupons_can_have_two_exercise_regions() {
    let at = d(2025, 1, 1);
    let ois = Curve::flat(at, 0.);
    let forward = Curve::flat(at, -2.);
    let hw = HullWhite1F { a: 0., sigma: 0.8 };
    for payer in [true, false] {
        let s = ql_rates::MidCurveSwaptionSpec {
            forward_swap_times: vec![2., 3., 5.],
            notional: 1.,
            ..midcurve(-0.55, payer)
        };
        let v = ql_rates::price_midcurve_swaption_hw1f(&hw, &ois, &forward, &s);
        near(
            v,
            if payer {
                0.03365924994323293
            } else {
                0.23000832781788605
            },
            1e-13,
        );
    }
}

#[test]
fn tree_and_fd_resolve_small_market_widths_without_a_nominal_grid_floor() {
    let c = Dual::<1>::from_value;
    let curve = Curve::flat(d(2025, 1, 1), c(0.));
    let tree = HullWhiteBermudanTreeEngine { steps: 128 };
    let fd = Fd1dHullWhiteBermudanEngine {
        time_steps: 128,
        state_points: 201,
    };
    let s = BermudanSwaption {
        notional: 1.,
        strike: 0.,
        exercise_times: vec![1.],
        swap_times: vec![1., 2.],
        is_payer: true,
        settlement: SwaptionSettlement::Physical,
    };
    let unit = 1. / std::f64::consts::TAU.sqrt();
    for sigma in [1e-12, 1e-200] {
        let hw = HullWhite1F {
            a: c(0.),
            sigma: Dual::variable(sigma, 0),
        };
        for pv in [
            tree.price_single_curve(&hw, &curve, &s),
            fd.price_single_curve(&hw, &curve, &s),
        ] {
            near(pv.val / sigma, unit, 0.001);
            near(pv.d[0], unit, 0.001);
        }
    }
}

#[test]
fn immediate_tree_and_fd_exercise_keep_sub_ulp_interest_and_cash_annuity() {
    let at = d(2025, 1, 1);
    let tree = HullWhiteBermudanTreeEngine { steps: 8 };
    let fd = Fd1dHullWhiteBermudanEngine {
        time_steps: 8,
        state_points: 51,
    };
    let model = HullWhite1F {
        a: 0.03,
        sigma: 0.01,
    };
    for (r, disc, strike) in [(1e-18, 0., 0.), (0.05, 10., 0.03)] {
        let f = Curve::flat(at, r);
        let d = Curve::flat(at, disc);
        for settle in [
            SwaptionSettlement::CashParYield,
            SwaptionSettlement::Physical,
        ] {
            let swap = BermudanSwaption {
                notional: 1.,
                strike,
                exercise_times: vec![0.],
                swap_times: vec![2., 5.],
                is_payer: true,
                settlement: settle,
            };
            let gross = (3_f64 * r).exp();
            let ann = if settle == SwaptionSettlement::Physical {
                (-5_f64 * disc).exp()
            } else {
                (-2_f64 * disc).exp() / gross
            };
            let expected = ann * ((3_f64 * r).exp_m1() - strike * 3.);
            for pv in [
                tree.price(&model, &d, &f, &swap),
                fd.price(&model, &d, &f, &swap),
            ] {
                near(pv / expected, 1., 2e-14);
            }
        }
    }
}

#[test]
fn fd_does_not_hide_an_invalid_forward_in_an_out_of_money_exercise() {
    let curve = Curve::flat(d(2025, 1, 1), 0.);
    let invalid = Curve::flat(d(2025, 1, 1), f64::NAN);
    let fd = Fd1dHullWhiteBermudanEngine {
        time_steps: 8,
        state_points: 51,
    };
    let model = HullWhite1F {
        a: 0.03,
        sigma: 0.01,
    };
    for t in [0., 1.] {
        let s = BermudanSwaption {
            notional: 1.,
            strike: 1.,
            exercise_times: vec![t],
            swap_times: vec![1., 2.],
            is_payer: true,
            settlement: SwaptionSettlement::Physical,
        };
        assert_eq!(
            fd.try_price(&model, &curve, &invalid, &s),
            Err(ql_rates::FdHwSwaptionError::NonFinite)
        );
    }
}
