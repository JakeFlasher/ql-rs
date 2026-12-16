mod common;

use common::{close as near, d};
use ql_ad::{Dual, Real};
use ql_curves::{
    DiscountCurve, FlatForwardCurve, IndexFixings, RateIndex, SwapValuationDates, TodayFixing,
};
use ql_instruments::{IborCouponForecast, IndexMarket};
use ql_rates::*;
use ql_time::{BitsetCalendar as Cal, BusinessDayConvention as B, Date, DayCounter as Dc, Period};
use std::sync::Arc;
fn eval() -> Date {
    d(2024, 5, 15)
}
fn start() -> Date {
    d(2025, 5, 19)
}
fn end() -> Date {
    d(2025, 8, 21)
}
fn index(long: bool, prints: Vec<(Period, Date, f64)>) -> (DatedSwapIndex, RateIndex) {
    let i = RateIndex::euribor(Period::Months(if long { 6 } else { 3 })).unwrap();
    (
        DatedSwapIndex::new(
            DatedSwapIndexTerms {
                family_name: if long { "EUR-long" } else { "EUR-short" }.into(),
                tenor: Period::Years(if long { 7 } else { 1 }),
                fixing_days: 2,
                fixing_calendar: Arc::new(Cal::target()),
                fixed_leg_tenor: Period::Months(if long { 12 } else { 6 }),
                fixed_leg_convention: B::ModifiedFollowing,
                fixed_leg_clock: if long { Dc::Act365Fixed } else { Dc::Act360 },
                ibor_index: Arc::new(i.clone()),
                forecast: IborCouponForecast::AtPar,
            },
            prints,
        )
        .unwrap(),
        i,
    )
}
fn curve<T: Real>(refd: Date, dc: &Dc, dfs: [f64; 3], shift: T) -> DiscountCurve<T> {
    let t = [366, 1000, 4000].map(|i| dc.year_fraction(refd, refd.add_days(i), None, None));
    DiscountCurve::new(
        refd,
        t.to_vec(),
        dfs.into_iter()
            .zip(t)
            .map(|(v, u)| (-shift * u).exp() * v)
            .collect(),
    )
}
fn terms<T: Real>(g: f64, pay: Date, arrears: bool, payoff: CmsPayoff<T>) -> DatedCmsTerms<T> {
    DatedCmsTerms {
        start: start(),
        end: end(),
        payment: pay,
        reference_period: None,
        ex_coupon: None,
        day_counter: Dc::Act365Fixed,
        fixing_days: 2,
        fixing_convention: B::Preceding,
        in_arrears: arrears,
        notional: 1e6,
        gearing: T::from_f64(g),
        spread: T::from_f64(0.002),
        payoff,
    }
}
#[allow(clippy::too_many_arguments)]
fn price<T: Real>(
    long: bool,
    normal: bool,
    arrears: bool,
    late: bool,
    g: f64,
    payoff: CmsPayoff<T>,
    scenario: usize,
    shock: [T; 4],
    policy: CmsWingPolicy,
) -> Result<CmsValue<T>, CmsError> {
    let cal = Cal::target();
    let (idx, i) = index(long, vec![]);
    let h = IndexFixings::empty(&i);
    let e = eval();
    let vref = d(2024, 5, 17);
    let f = curve(
        vref,
        &Dc::Act360,
        if long {
            [0.959, 0.873, 0.606]
        } else {
            [0.975, 0.912, 0.707]
        },
        shock[0],
    );
    let dsc = curve(e, &Dc::Act365Fixed, [0.979, 0.918, 0.702], shock[1]);
    let cp = FlatForwardCurve::new(e, T::from_f64(0.032) + shock[3]);
    let m = DatedSwapIndexMarket {
        index: &idx,
        ibor: IndexMarket {
            as_of: e,
            history: &h,
            forward: &f,
            policy: Default::default(),
            curve_clock: &Dc::Act360,
        },
        discount: &dsc,
        discount_clock: &Dc::Act365Fixed,
        today: TodayFixing::UseIfKnown,
    };
    let pay = cal
        .try_advance(
            end(),
            Period::Days(if late { 36 } else { 2 }),
            B::Following,
            false,
        )
        .unwrap();
    let o = DatedCmsCoupon::new(&idx, terms(g, pay, arrears, payoff))?;
    let cfg = CmsLinearTsr {
        vol_reference: vref,
        vol_clock: &Dc::Act360,
        mean_reversion: T::from_f64(0.027),
        smile_forward: if scenario == 6 {
            Some(m.rate(o.fixing_date(), idx.tenor())? + 0.004)
        } else {
            None
        },
        bounds: CmsRateBounds {
            lower: if normal { -0.075 } else { 0.0001 },
            upper: if scenario == 7 { 0.075 } else { 0.24 },
            outside: policy,
        },
        quadrature_order: 64,
    };
    o.price(
        &m,
        &cp,
        &Dc::Act365Fixed,
        SwapValuationDates::at(e),
        cfg,
        |q| {
            assert_eq!(q.exercise, o.fixing_date());
            assert_eq!(q.swap_length, f64::from(idx.tenor().months()) / 12.);
            let sigma = T::from_f64(if normal { 0.012 } else { 0.30 }) + shock[2];
            let skew = if scenario == 4 { 0. } else { 0.27 };
            Ok(SwaptionVolQuote {
                model: if normal {
                    OptionletModel::Normal
                } else {
                    OptionletModel::ShiftedLognormal {
                        shift: T::from_f64(0.025),
                    }
                },
                volatility: sigma * (T::one() + ((q.strike - q.forward) / 0.018).tanh() * skew),
            })
        },
    )
}
#[test]
fn dated_signed_coupon_and_options_replicate_and_recombine() {
    for (long, normal, arr, late, g, plain, collar) in [
        (
            true,
            true,
            false,
            false,
            1.2,
            0.06019781726416745,
            0.05544705684119908,
        ),
        (
            false,
            false,
            false,
            false,
            1.2,
            0.04821712804062392,
            0.04429666918720966,
        ),
        (
            true,
            true,
            true,
            true,
            -1.2,
            -0.05592088894621597,
            -0.05192625616691055,
        ),
    ] {
        let (cap, floor) = if g > 0. {
            (0.063, 0.033)
        } else {
            (-0.033, -0.063)
        };
        let run = |x| {
            price(
                long,
                normal,
                arr,
                late,
                g,
                x,
                0,
                [0.; 4],
                CmsWingPolicy::Reject,
            )
            .unwrap()
        };
        let raw = run(CmsPayoff::Plain);
        let k = DatedCapFloorStrike::Collar { cap, floor };
        let covered = run(CmsPayoff::Covered(k));
        let naked = run(CmsPayoff::Naked(k));
        near(raw.cash.unwrap().rate, plain, 2e-10);
        near(covered.cash.unwrap().rate, collar, 2e-10);
        near(raw.npv - covered.npv, naked.npv, 1e-8);
        let c = run(CmsPayoff::Naked(DatedCapFloorStrike::Cap(cap)));
        let p = run(CmsPayoff::Naked(DatedCapFloorStrike::Floor(cap)));
        near(
            c.cash.unwrap().rate - p.cash.unwrap().rate,
            plain - cap,
            2e-10,
        );
    }
}
#[test]
fn forward_discount_holder_and_smile_risk_match_revaluation() {
    let cap = DatedCapFloorStrike::Cap(Dual::from_value(0.063));
    let sh = std::array::from_fn(|i| Dual::<4>::variable(0., i));
    let v = price(
        true,
        true,
        false,
        false,
        1.2,
        CmsPayoff::Covered(cap),
        0,
        sh,
        CmsWingPolicy::Reject,
    )
    .unwrap();
    for i in 0..4 {
        let bump = |h| {
            let mut x = [0.; 4];
            x[i] = h;
            price(
                true,
                true,
                false,
                false,
                1.2,
                CmsPayoff::Covered(DatedCapFloorStrike::Cap(0.063)),
                0,
                x,
                CmsWingPolicy::Reject,
            )
            .unwrap()
            .npv
        };
        near(v.npv.d[i], (bump(1e-6) - bump(-1e-6)) / 2e-6, 0.005);
    }
    assert_eq!(v.cash.unwrap().rate.d[3], 0.);
    let cap = CmsPayoff::Naked(DatedCapFloorStrike::Cap(0.063));
    assert!(matches!(
        price(
            true,
            false,
            false,
            false,
            1.2,
            cap,
            7,
            [0.; 4],
            CmsWingPolicy::Reject
        ),
        Err(CmsError::InvalidSmile)
    ));
    assert_eq!(
        price(
            true,
            false,
            false,
            false,
            1.2,
            cap,
            7,
            [0.; 4],
            CmsWingPolicy::QuantLibRateBound
        )
        .unwrap()
        .npv,
        0.
    );
}
#[test]
fn known_or_paid_cash_is_independent_of_volatility() {
    let fixing = d(2025, 5, 15);
    let pay = d(2025, 8, 25);
    let (idx, i) = index(true, vec![(Period::Years(7), fixing, 0.088)]);
    let h = IndexFixings::empty(&i);
    let c = FlatForwardCurve::new(fixing, 0.037);
    let mut t = terms(
        -1.2,
        pay,
        false,
        CmsPayoff::Covered(DatedCapFloorStrike::Collar {
            cap: -0.033,
            floor: -0.063,
        }),
    );
    t.ex_coupon = Some(end());
    let o = DatedCmsCoupon::new(&idx, t).unwrap();
    let m = DatedSwapIndexMarket {
        index: &idx,
        ibor: IndexMarket {
            as_of: fixing,
            history: &h,
            policy: Default::default(),
            forward: &c,
            curve_clock: &Dc::Act365Fixed,
        },
        discount: &c,
        discount_clock: &Dc::Act365Fixed,
        today: TodayFixing::Require,
    };
    let cfg = CmsLinearTsr {
        vol_reference: fixing,
        vol_clock: &Dc::Act360,
        mean_reversion: 0.027,
        smile_forward: None,
        bounds: CmsRateBounds {
            lower: 0.0001,
            upper: 0.24,
            outside: CmsWingPolicy::Reject,
        },
        quadrature_order: 32,
    };
    let no = |_| panic!("no smile on a realized or detached coupon");
    near(o.cash(&m, cfg, no).unwrap().rate, -0.063, 1e-15);
    let (missing, _) = index(true, vec![]);
    let miss = DatedSwapIndexMarket {
        index: &missing,
        ..m
    };
    assert!(matches!(
        o.cash(&miss, cfg, no),
        Err(CmsError::Index(SwapIndexError::MissingFixing { .. }))
    ));
    assert_eq!(
        o.price(
            &miss,
            &c,
            &Dc::Act365Fixed,
            SwapValuationDates::at(end()),
            cfg,
            no
        )
        .unwrap()
        .npv,
        0.
    );
    assert!(
        o.price(
            &miss,
            &c,
            &Dc::Act365Fixed,
            SwapValuationDates::at(pay),
            cfg,
            no
        )
        .unwrap()
        .cash
        .is_none()
    );
}
#[test]
fn legacy_normal_boundary_term_uses_the_volatility_at_the_strike() {
    let c = FlatForwardCurve::new(Date::EPOCH, 0.04);
    let t = [1., 1.5, 2., 2.5, 3.];
    let f = 0.04040268005351162;
    let pricer = LinearTsrCmsPricer {
        mean_reversion: 0.027,
    };
    for (skew, cap, floor) in [
        (0., 1149.39982579, 1108.39903979),
        (0.45, 1598.27255328, 715.77007059),
    ] {
        let smile = |s: f64| 0.012 * (1. + skew * ((s - f) / 0.012).tanh());
        near(
            pricer.cms_caplet_price(&c, 1., 1.25, &t, f + 0.006, smile) * 5e5,
            cap,
            1e-5,
        );
        near(
            pricer.cms_floorlet_price(&c, 1., 1.25, &t, f - 0.006, smile) * 5e5,
            floor,
            1e-5,
        );
    }
}

#[test]
fn live_caplet_at_the_forward_has_the_smooth_smile_strike_delta() {
    let f = price(
        true,
        true,
        false,
        false,
        1.,
        CmsPayoff::Plain,
        0,
        [0.; 4],
        CmsWingPolicy::Reject,
    )
    .unwrap()
    .cash
    .unwrap()
    .index_fixing
    .unwrap();
    let k = f + 0.002;
    let s = Dual::<1>::variable(k, 0);
    let ad = price(
        true,
        true,
        false,
        false,
        1.,
        CmsPayoff::Naked(DatedCapFloorStrike::Cap(s)),
        0,
        [Dual::from_value(0.); 4],
        CmsWingPolicy::Reject,
    )
    .unwrap();
    let pv = |k| {
        price(
            true,
            true,
            false,
            false,
            1.,
            CmsPayoff::Naked(DatedCapFloorStrike::Cap(k)),
            0,
            [0.; 4],
            CmsWingPolicy::Reject,
        )
        .unwrap()
        .npv
    };
    near(ad.npv.d[0], (pv(k + 1e-7) - pv(k - 1e-7)) / 2e-7, 0.002);
}

#[allow(clippy::too_many_arguments)]
fn hagan_collar<T: Real>(
    long: bool,
    norm: bool,
    arrears: bool,
    late: bool,
    g: f64,
    yield_curve: HaganYieldCurve<T>,
    replication: HaganReplication,
    shocks: [T; 4],
) -> Result<CmsValue<T>, CmsError> {
    let (index, i) = index(long, vec![]);
    let h = IndexFixings::empty(&i);
    let refd = d(2024, 5, 17);
    let fwd = curve(
        refd,
        &Dc::Act360,
        if long {
            [0.959, 0.873, 0.606]
        } else {
            [0.975, 0.912, 0.707]
        },
        shocks[0],
    );
    let disc = curve(eval(), &Dc::Act365Fixed, [0.979, 0.918, 0.702], shocks[1]);
    let m = DatedSwapIndexMarket {
        index: &index,
        ibor: IndexMarket {
            as_of: eval(),
            history: &h,
            policy: Default::default(),
            forward: &fwd,
            curve_clock: &Dc::Act360,
        },
        discount: &disc,
        discount_clock: &Dc::Act365Fixed,
        today: Default::default(),
    };
    let pay = Cal::target()
        .try_advance(
            end(),
            Period::Days(if late { 36 } else { 2 }),
            B::Following,
            false,
        )
        .unwrap();
    let (l, u) = if g > 0. {
        (0.033, 0.063)
    } else {
        (-0.063, -0.033)
    };
    let c = DatedCmsCoupon::new(
        &index,
        terms(
            g,
            pay,
            arrears,
            CmsPayoff::Covered(DatedCapFloorStrike::Collar {
                floor: T::from_f64(l),
                cap: T::from_f64(u),
            }),
        ),
    )?;
    let cfg = CmsHagan {
        yield_curve,
        replication,
        vol_reference: refd,
        vol_clock: &Dc::Act360,
    };
    let yc = FlatForwardCurve::new(eval(), shocks[3] + 0.032);
    c.price_hagan(
        &m,
        &yc,
        &Dc::Act365Fixed,
        SwapValuationDates::at(eval()),
        cfg,
        |q| {
            let z = (q.strike - q.forward) / 0.018;
            Ok(SwaptionVolQuote {
                model: if norm {
                    OptionletModel::Normal
                } else {
                    OptionletModel::ShiftedLognormal { shift: T::zero() }
                },
                volatility: (shocks[2] + if norm { 0.012 } else { 0.30 })
                    * (T::one() + z.tanh() * 0.27),
            })
        },
    )
}
#[test]
fn four_hagan_yield_mappings_price_separate_payment_and_strike_conventions() {
    let numeric = HaganReplication::Numerical {
        range: HaganRange::StdDevs {
            count: 8.,
            hard_upper: 3.,
        },
        order: 40,
    };
    for (long, norm, arr, late, g, m, rep, expected) in [
        (
            true,
            false,
            false,
            false,
            1.2,
            HaganYieldCurve::Standard,
            HaganReplication::Analytic,
            0.05420035892941877,
        ),
        (
            true,
            true,
            false,
            false,
            -1.2,
            HaganYieldCurve::ExactYield,
            numeric,
            -0.05277416637279456,
        ),
        (
            false,
            true,
            true,
            false,
            1.2,
            HaganYieldCurve::ParallelShifts,
            numeric,
            0.04670475973085249,
        ),
        (
            true,
            false,
            true,
            true,
            1.2,
            HaganYieldCurve::NonParallelShifts {
                mean_reversion: 0.027,
            },
            HaganReplication::Analytic,
            0.053164020136443974,
        ),
    ] {
        let z = hagan_collar(long, norm, arr, late, g, m, rep, [0.; 4]).unwrap();
        assert!((z.cash.unwrap().rate - expected).abs() < 2e-10);
    }
    type J = Dual<4>;
    let ppv = |s: [f64; 4]| {
        hagan_collar(
            true,
            true,
            false,
            false,
            -1.2,
            HaganYieldCurve::NonParallelShifts {
                mean_reversion: 0.027,
            },
            numeric,
            s,
        )
        .unwrap()
        .npv
    };
    let v = hagan_collar(
        true,
        true,
        false,
        false,
        -1.2,
        HaganYieldCurve::NonParallelShifts {
            mean_reversion: J::from_value(0.027),
        },
        numeric,
        std::array::from_fn(|i| J::variable(0., i)),
    )
    .unwrap()
    .npv;
    for i in 0..4 {
        let mut a = [0.; 4];
        let h = 1e-6;
        a[i] = h;
        let p = ppv(a);
        a[i] = -h;
        assert!(
            (v.d[i] - (p - ppv(a)) / (2. * h)).abs() < 0.01,
            "{i}: {}",
            v.d[i]
        );
    }
}
#[test]
fn zero_yield_has_a_finite_annuity_mapping_and_known_fixed_bound_needs_no_market() {
    let (index, i) = index(false, vec![]);
    let h = IndexFixings::empty(&i);
    type J = Dual<1>;
    let f = FlatForwardCurve::new(eval(), J::from_value(0.));
    let m = DatedSwapIndexMarket {
        index: &index,
        ibor: IndexMarket {
            as_of: eval(),
            history: &h,
            policy: Default::default(),
            forward: &f,
            curve_clock: &Dc::Act365Fixed,
        },
        discount: &f,
        discount_clock: &Dc::Act365Fixed,
        today: Default::default(),
    };
    let fixing = d(2025, 5, 15);
    let s = index.underlying_swap(fixing, Period::Years(1)).unwrap();
    let start = s.fixed_leg()[0].accrual_start;
    let map = HaganRateMapping::resolve(&s, start, &m, HaganYieldCurve::Standard).unwrap();
    // Two half-year cash periods, δ=0: G = (1+x/2)^2 / (1+x/4).
    let (g, g1, g2) = map.value_derivatives(J::variable(0., 0)).unwrap();
    for (x, y) in [
        (g.val, 1.),
        (g.d[0], 0.75),
        (g1.val, 0.75),
        (g2.val, 0.125),
        (g2.d[0], -0.09375),
    ] {
        assert!((x - y).abs() < 5e-14, "{x} vs {y}")
    }
    let c = DatedCmsCoupon::new(
        &index,
        terms(
            1.2,
            end(),
            false,
            CmsPayoff::Covered(DatedCapFloorStrike::Collar {
                cap: J::from_value(0.04),
                floor: J::from_value(0.04),
            }),
        ),
    )
    .unwrap();
    let m = DatedSwapIndexMarket {
        today: TodayFixing::Require,
        ibor: IndexMarket {
            as_of: end(),
            ..m.ibor
        },
        ..m
    };
    let cfg = CmsHagan {
        vol_reference: eval(),
        vol_clock: &Dc::Act360,
        yield_curve: HaganYieldCurve::ExactYield,
        replication: HaganReplication::Analytic,
    };
    let cash = c.cash_hagan(&m, cfg, |_| panic!("inactive")).unwrap();
    assert!(cash.index_fixing.is_none());
    assert_eq!(cash.rate.val, 0.04);
}

#[test]
fn normalized_finite_wing_model_matches_direct_positive_density_not_an_unscaled_pt_expectation() {
    let (index, idx) = index(true, vec![]);
    let vref = d(2024, 5, 17);
    let f = curve(vref, &Dc::Act360, [0.959, 0.873, 0.606], 0.);
    let dc = curve(eval(), &Dc::Act365Fixed, [0.979, 0.918, 0.702], 0.);
    let h = IndexFixings::empty(&idx);
    let m = DatedSwapIndexMarket {
        index: &index,
        ibor: IndexMarket {
            as_of: eval(),
            history: &h,
            policy: Default::default(),
            forward: &f,
            curve_clock: &Dc::Act360,
        },
        discount: &dc,
        discount_clock: &Dc::Act365Fixed,
        today: Default::default(),
    };
    let pay = Cal::target()
        .try_advance(end(), Period::Days(2), B::Following, false)
        .unwrap();
    let cfg = CmsHagan {
        yield_curve: HaganYieldCurve::Standard,
        replication: HaganReplication::Normalized {
            range: HaganRange::Rates {
                lower: 0.031,
                upper: 0.065,
            },
            order: 48,
        },
        vol_reference: vref,
        vol_clock: &Dc::Act360,
    };
    for (black, g, floor, cap, direct) in [
        (false, 1.2, 0.033, 0.063, 0.055838800943730005),
        (
            false,
            1.2,
            0.07758796663621574,
            0.07758796763621574,
            0.07758796674888838,
        ),
        (false, -1.2, -0.063, -0.033, -0.05348157885900766),
        (true, 1.2, 0.033, 0.063, 0.0544880735680985),
    ] {
        let c = DatedCmsCoupon::new(
            &index,
            terms(
                g,
                pay,
                false,
                CmsPayoff::Covered(DatedCapFloorStrike::Collar { cap, floor }),
            ),
        )
        .unwrap();
        let value = c
            .cash_hagan(&m, cfg, |_| {
                Ok(SwaptionVolQuote {
                    model: if black {
                        OptionletModel::ShiftedLognormal { shift: 0. }
                    } else {
                        OptionletModel::Normal
                    },
                    volatility: if black { 0.30 } else { 0.012 },
                })
            })
            .unwrap();
        assert!(
            (value.rate - direct).abs() < 2e-13,
            "{} vs {direct}",
            value.rate
        );
        assert!(floor <= value.rate && value.rate <= cap);
    }
}

#[test]
fn dated_cms_linear_tsr_and_hagan_roll_back_tape_on_err() {
    use ql_ad::{TapeScope, TapeVar};

    let guard = TapeScope::guard();
    let (r_tv, mr_tv) = TapeScope::with_active(|t| (t.input(0.035), t.input(0.02)));
    let (idx, ibor_idx) = index(true, vec![]);
    let h = IndexFixings::empty(&ibor_idx);
    let asof = d(2024, 5, 17);
    let c = FlatForwardCurve::new(asof, r_tv);
    let m = DatedSwapIndexMarket {
        index: &idx,
        ibor: IndexMarket {
            as_of: asof,
            history: &h,
            policy: Default::default(),
            forward: &c,
            curve_clock: &Dc::Act365Fixed,
        },
        discount: &c,
        discount_clock: &Dc::Act365Fixed,
        today: TodayFixing::Forecast,
    };
    let coupon =
        DatedCmsCoupon::<TapeVar>::new(&idx, terms(1.0, end(), false, CmsPayoff::Plain)).unwrap();
    let before = TapeScope::with_active(|t| t.len());
    let tsr_cfg = CmsLinearTsr {
        vol_reference: asof,
        vol_clock: &Dc::Act360,
        mean_reversion: mr_tv,
        smile_forward: None,
        bounds: CmsRateBounds {
            lower: 0.0001,
            upper: 0.24,
            outside: CmsWingPolicy::Reject,
        },
        quadrature_order: 16,
    };
    assert!(
        coupon
            .cash(&m, tsr_cfg, |_| Err(CmsError::InvalidSmile))
            .is_err()
    );
    assert_eq!(TapeScope::with_active(|t| t.len()), before);

    let hagan_cfg = CmsHagan {
        vol_reference: asof,
        vol_clock: &Dc::Act360,
        yield_curve: HaganYieldCurve::Standard,
        replication: HaganReplication::Analytic,
    };
    assert!(
        coupon
            .cash_hagan(&m, hagan_cfg, |_| Err(CmsError::InvalidSmile))
            .is_err()
    );
    assert_eq!(TapeScope::with_active(|t| t.len()), before);

    assert!(
        coupon
            .price_hagan(
                &m,
                &c,
                &Dc::Act365Fixed,
                SwapValuationDates::at(asof),
                hagan_cfg,
                |_| Err(CmsError::InvalidSmile),
            )
            .is_err()
    );
    assert_eq!(TapeScope::with_active(|t| t.len()), before);
    drop(guard.stop());
}
