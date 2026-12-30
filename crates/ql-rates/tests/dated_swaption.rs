mod common;

use common::{d, near};
use ql_ad::{Dual, Real};
use ql_curves::{DiscountCurve, FlatForwardCurve, IndexFixings, RateIndex};
use ql_instruments::{
    DatedIborSwap, DatedIborSwapTerms, IborCouponConvention, IndexMarket, SwapPayment, SwapType,
};
use ql_rates::{
    CashAnnuityModel, DatedEuropeanSwaption, DatedSwaptionError, DatedSwaptionSettlement as Settle,
    DatedSwaptionValue, SwaptionVolQuote,
};
use ql_time::{
    BitsetCalendar, BusinessDayConvention::ModifiedFollowing as Roll, Date, DateGenerationRule,
    DayCounter as Dc, Period, ScheduleBuilder, Thirty360Convention,
};
use ql_vol::OptionletModel;
use std::sync::Arc;
fn now() -> Date {
    d(2024, 5, 15)
}
fn exercise() -> Date {
    d(2024, 10, 15)
}
fn reference() -> Date {
    d(2024, 5, 17)
}
fn ix() -> Arc<RateIndex> {
    Arc::new(RateIndex::euribor(Period::Months(3)).unwrap())
}
fn swap(index: Arc<RateIndex>, start: Date, payer: bool, dc: Dc) -> DatedIborSwap {
    swap_with_notional(index, start, payer, dc, 1e6)
}
fn swap_with_notional(
    index: Arc<RateIndex>,
    start: Date,
    payer: bool,
    dc: Dc,
    notional: f64,
) -> DatedIborSwap {
    let cal = Arc::new(BitsetCalendar::target());
    let end = d(2027, 9, 2);
    let leg = |n| {
        ScheduleBuilder::new(start, end, Period::Months(n), cal.clone())
            .convention(Roll)
            .rule(DateGenerationRule::Forward)
            .try_build()
            .unwrap()
    };
    let payment = SwapPayment {
        calendar: &cal,
        convention: Roll,
        lag_business_days: 0,
    };
    DatedIborSwap::from_schedules(
        &leg(6),
        &leg(3),
        DatedIborSwapTerms {
            side: if payer {
                SwapType::Payer
            } else {
                SwapType::Receiver
            },
            notional,
            index,
            fixed_tenor: Period::Months(6),
            float_tenor: Period::Months(3),
            fixed_clock: dc,
            float_clock: Dc::Act360,
            fixed_payment: payment,
            float_payment: payment,
            coupon_convention: IborCouponConvention::default(),
        },
    )
    .unwrap()
}
fn curve<T: Real>(refd: Date, dc: &Dc, dfs: [f64; 3], shift: T) -> DiscountCurve<T> {
    let t = [200, 711, 1500].map(|n| dc.year_fraction(refd, refd.add_days(n), None, None));
    DiscountCurve::new(
        refd,
        t.to_vec(),
        dfs.into_iter()
            .zip(t)
            .map(|(v, y)| (-shift * y).exp() * v)
            .collect(),
    )
}
#[allow(clippy::too_many_arguments)]
fn price<T: Real>(
    spot: bool,
    spread: f64,
    payer: bool,
    normal: bool,
    settle: Settle,
    df_shift: T,
    ff_shift: T,
    v_shift: T,
    skew: bool,
) -> DatedSwaptionValue<T> {
    let f = curve(reference(), &Dc::Act360, [0.975, 0.911, 0.806], ff_shift);
    let disc = curve(now(), &Dc::Act365Fixed, [0.988, 0.925, 0.84], df_shift);
    let i = ix();
    let h = IndexFixings::empty(&i);
    let underlying = swap(
        i,
        if spot { d(2024, 10, 17) } else { exercise() },
        payer,
        Dc::Thirty360(Thirty360Convention::BondBasis),
    );
    let trade = DatedEuropeanSwaption::new(
        underlying,
        exercise(),
        T::from_f64(0.041),
        T::from_f64(spread),
        settle,
    )
    .unwrap();
    trade
        .price(
            &IndexMarket {
                as_of: now(),
                history: &h,
                policy: Default::default(),
                forward: &f,
                curve_clock: &Dc::Act360,
            },
            &disc,
            &Dc::Act365Fixed,
            reference(),
            &Dc::Act360,
            false,
            |req| {
                assert_eq!(req.exercise, exercise());
                let x = f64::from(exercise() - d(2024, 8, 19))
                    / f64::from(d(2025, 2, 17) - d(2024, 8, 19));
                let y = (req.swap_length - 1.) / 2.;
                let volatility = T::from_f64(if normal {
                    0.007 + 0.0007 * x + 0.0004 * y
                } else {
                    0.22 + 0.023 * x + 0.014 * y
                }) + v_shift
                    + (req.strike - 0.04)
                        * if !skew {
                            0.
                        } else if normal {
                            0.15
                        } else {
                            1.2
                        };
                Ok(SwaptionVolQuote {
                    model: if normal {
                        OptionletModel::Normal
                    } else {
                        OptionletModel::ShiftedLognormal {
                            shift: T::from_f64(0.02 + 0.001 * x + 0.0005 * y),
                        }
                    },
                    volatility,
                })
            },
        )
        .unwrap()
}
#[test]
fn shaped_curve_quotes_match_cash_and_physical_settlement() {
    // Compiled QuantLib deb55dc; the cash annuities use actual BondBasis
    // stub coupons at a semiannual yield. Only payment numeraire differs.
    for (settle, pv, ann, delta, vega) in [
        (
            Settle::Physical,
            36424.29091737029,
            2644539.536757443,
            2637839.153704901,
            13454.001731955741,
        ),
        (
            Settle::CollateralizedCashPrice,
            36424.29091737029,
            2644539.536757443,
            2637839.153704901,
            13454.001731955741,
        ),
        (
            Settle::ParYield(CashAnnuityModel::DiscountCurve),
            35977.62434358002,
            2612109.8755509695,
            2605491.6584669556,
            13289.016972993277,
        ),
        (
            Settle::ParYield(CashAnnuityModel::SwapRate),
            35526.47795669833,
            2579354.9631854706,
            2572819.736148174,
            13122.377510217151,
        ),
    ] {
        let value = price(true, 0.002, true, true, settle, 0., 0., 0., false);
        let v = value.details.unwrap();
        near(value.npv, pv, 2e-8);
        near(v.annuity, ann, 2e-8);
        near(v.delta.unwrap(), delta, 4e-8);
        near(v.vega, vega, 2e-8);
        near(v.swap_length, 34. / 12., 1e-15);
        near(v.expiry_time, 151. / 360., 1e-15);
        near(v.forward, 0.052729584360370264, 2e-15);
        near(v.strike, 0.038959893289891634, 2e-15);
        let put = price(true, 0.002, false, true, settle, 0., 0., 0., false);
        near(value.npv - put.npv, ann * (v.forward - v.strike), 2e-8);
    }
    let r = price(false, 0., false, false, Settle::Physical, 0., 0., 0., false);
    near(r.npv, 1853.4488447800122, 2e-8);
    near(r.details.unwrap().swap_length, 35. / 12., 1e-15);
}

#[test]
fn skew_full_curve_risk_is_not_held_annuity_delta() {
    let s = Settle::ParYield(CashAnnuityModel::DiscountCurve);
    let x = price(
        true,
        0.002,
        true,
        true,
        s,
        Dual::<3>::variable(0., 0),
        Dual::variable(0., 1),
        Dual::variable(0., 2),
        true,
    );
    near(x.npv.val, 35975.71296646451, 2e-8);
    let pv = |dd, ff, v| price(true, 0.002, true, true, s, dd, ff, v, true).npv;
    let h = 1e-7;
    for axis in 0..3 {
        let mut shocks = [0.; 3];
        shocks[axis] = h;
        let hi = pv(shocks[0], shocks[1], shocks[2]);
        let lo = pv(-shocks[0], -shocks[1], -shocks[2]);
        near(x.npv.d[axis], (hi - lo) / (2. * h), 0.003);
    }
    near(x.npv.d[2], x.details.unwrap().vega, 2e-8);
}

#[test]
fn exercise_day_is_an_explicit_event_and_uses_real_fixings() {
    let ex = exercise();
    let idx = ix();
    let f = FlatForwardCurve::new(ex, 0.043);
    let start = ex;
    let missing = IndexFixings::empty(&idx);
    let history = IndexFixings::try_new(&idx, vec![(d(2024, 10, 11), 0.01)]).unwrap();
    let vanilla = swap(idx.clone(), start, true, Dc::Act365Fixed);
    assert!(
        DatedEuropeanSwaption::new(
            vanilla.clone(),
            ex.add_days(1),
            0.041,
            0.002,
            Settle::Physical
        )
        .is_err()
    );
    let o = DatedEuropeanSwaption::new(vanilla, ex, 0.041, 0.002, Settle::Physical).unwrap();
    let run = |as_of, history, include| {
        o.price(
            &IndexMarket {
                as_of,
                history,
                policy: Default::default(),
                forward: &f,
                curve_clock: &Dc::Act365Fixed,
            },
            &f,
            &Dc::Act365Fixed,
            ex,
            &Dc::Act365Fixed,
            include,
            |_| panic!("no smile on/after exercise"),
        )
    };
    assert!(run(ex, &missing, false).unwrap().details.is_none());
    assert!(
        run(ex.add_days(1), &missing, true)
            .unwrap()
            .details
            .is_none()
    );
    assert!(matches!(
        run(ex, &missing, true),
        Err(DatedSwaptionError::Underlying(_))
    ));
    let x = run(ex, &history, true).unwrap();
    near(x.npv, 3792.65286201009, 2e-8);
    assert_eq!(x.details.unwrap().implied_volatility, None);
    assert_eq!(x.details.unwrap().vega, 0.);
}

#[test]
fn negative_rate_short_underlier_keeps_the_one_month_smile_floor() {
    let ex = exercise();
    let cal = Arc::new(BitsetCalendar::target());
    let tenor = Period::Months(6);
    let sc = ScheduleBuilder::new(ex, ex.add_days(7), tenor, cal.clone())
        .rule(DateGenerationRule::Forward)
        .convention(Roll)
        .try_build()
        .unwrap();
    let pay = SwapPayment {
        calendar: &cal,
        convention: Roll,
        lag_business_days: 0,
    };
    let idx = ix();
    let empty = IndexFixings::empty(&idx);
    let underlying = DatedIborSwap::from_schedules(
        &sc,
        &sc,
        DatedIborSwapTerms {
            side: SwapType::Payer,
            notional: 1e6,
            index: idx,
            fixed_tenor: tenor,
            float_tenor: tenor,
            fixed_clock: Dc::Act365Fixed,
            float_clock: Dc::Act360,
            fixed_payment: pay,
            float_payment: pay,
            coupon_convention: Default::default(),
        },
    )
    .unwrap();
    let o = DatedEuropeanSwaption::new(underlying, ex, -0.005, 0., Settle::Physical).unwrap();
    let disc = FlatForwardCurve::new(now(), -0.004);
    let fwd = FlatForwardCurve::new(now(), -0.003);
    let m = IndexMarket {
        as_of: now(),
        history: &empty,
        policy: Default::default(),
        forward: &fwd,
        curve_clock: &Dc::Act365Fixed,
    };
    let price = |model, v| {
        o.price(
            &m,
            &disc,
            &Dc::Act365Fixed,
            now(),
            &Dc::Act365Fixed,
            false,
            |q| {
                assert_eq!(q.swap_length, 1. / 12.);
                Ok(SwaptionVolQuote {
                    model,
                    volatility: v,
                })
            },
        )
    };
    assert!(matches!(
        price(OptionletModel::ShiftedLognormal { shift: 0. }, 0.22),
        Err(DatedSwaptionError::Optionlet(_))
    ));
    near(
        price(OptionletModel::Normal, 0.006).unwrap().npv,
        52.8473,
        1e-4,
    );
    near(
        price(OptionletModel::ShiftedLognormal { shift: 0.02 }, 0.22)
            .unwrap()
            .npv,
        42.9802,
        1e-4,
    );
    assert!(matches!(
        o.price(
            &m,
            &disc,
            &Dc::Act365Fixed,
            ex.add_days(1),
            &Dc::Act365Fixed,
            false,
            |_| panic!()
        ),
        Err(DatedSwaptionError::InvalidDates)
    ));
}

#[test]
fn a_volatility_reference_on_exercise_has_no_remaining_time_even_if_the_clock_includes_today() {
    let i = ix();
    let h = IndexFixings::empty(&i);
    let f = FlatForwardCurve::new(now(), 0.05);
    let m = IndexMarket {
        as_of: now(),
        policy: Default::default(),
        history: &h,
        forward: &f,
        curve_clock: &Dc::Act365Fixed,
    };
    let o = DatedEuropeanSwaption::new(
        swap(i, d(2024, 10, 17), true, Dc::Act360),
        exercise(),
        0.04,
        0.,
        Settle::Physical,
    )
    .unwrap();
    let v = o
        .price(
            &m,
            &f,
            &Dc::Act365Fixed,
            exercise(),
            &Dc::Act360IncludeLast,
            false,
            |_| panic!("expired smile"),
        )
        .unwrap();
    let details = v.details.unwrap();
    assert_eq!(details.expiry_time, 0.);
    assert_eq!(details.implied_volatility, None);
    near(
        v.npv,
        (details.forward - details.strike) * details.annuity,
        1e-10,
    );
}

#[test]
fn the_dated_swaption_scales_a_rare_tail_and_its_risks_in_cash_units() {
    let i = ix();
    let h = IndexFixings::empty(&i);
    let f = FlatForwardCurve::new(now(), 0.);
    let m = IndexMarket {
        as_of: now(),
        policy: Default::default(),
        history: &h,
        forward: &f,
        curve_clock: &Dc::Act365Fixed,
    };
    for payer in [true, false] {
        let k = if payer { 38.6 } else { -38.6 };
        let o = DatedEuropeanSwaption::new(
            swap(i.clone(), d(2024, 10, 17), payer, Dc::Act360),
            exercise(),
            k,
            0.,
            Settle::Physical,
        )
        .unwrap();
        let v = o
            .price(
                &m,
                &f,
                &Dc::Act365Fixed,
                exercise().add_days(-365),
                &Dc::Act365Fixed,
                false,
                |_| {
                    Ok(SwaptionVolQuote {
                        model: OptionletModel::Normal,
                        volatility: 1.,
                    })
                },
            )
            .unwrap();
        let info = v.details.unwrap();
        let reference = ql_vol::bachelier_greeks(0., k, 1., 1., info.annuity, payer);
        assert!(reference.0 > 0.);
        near(v.npv / reference.0, 1., 1e-8);
        near(info.delta.unwrap() / reference.1, 1., 1e-8);
        near(info.vega / reference.3, 1., 1e-8);
    }
}

#[test]
fn sabr_cube_nodes_reproduce_valid_smile_parameters_without_optimizer_bounds() {
    use ql_rates::{SwaptionSabrCube, SwaptionSabrNode};
    let c = Dual::<1>::from_value;
    let node = SwaptionSabrNode {
        expiry: 1.,
        swap_tenor: 3.,
        forward: c(0.03),
        alpha: Dual::variable(1e-10, 0),
        beta: 0.,
        rho: c(0.9998),
        nu: c(0.),
    };
    let cube = SwaptionSabrCube {
        expiries: vec![1.],
        swap_tenors: vec![3.],
        beta: 0.,
        nodes: vec![vec![node]],
        use_normal_vol: true,
    };
    let params = cube.interpolate_params(1., 3.);
    assert_eq!(
        [params.0, params.1, params.2].map(|v| v.into_parts()),
        [node.alpha, node.rho, node.nu].map(|v| v.into_parts())
    );
    let v = cube.implied_vol(1., 3., node.forward, node.forward);
    near(v.val / node.alpha.val, 1., 1e-14);
    near(v.d[0], 1., 1e-14);
}

#[test]
fn calibrated_sabr_cube_requires_a_quote_strip_per_ordered_expiry_and_tenor() {
    use ql_rates::CalibratedSwaptionSabrCube;
    let beta = 0.5;
    let params = (0.04, -0.2, 0.3);
    let forward = 0.03;
    let smile = ql_vol::AdSabrSmile::new(forward, 1., params.0, beta, params.1, params.2);
    let strip = [0.02, 0.03, 0.04].map(|strike| ql_vol::SmileStrikeQuote {
        strike,
        market_vol: smile.vol(strike),
        weight: 1.,
    });
    let row = vec![(forward, strip.to_vec())];
    let fit = |times, tenors, rows: &[Vec<(f64, Vec<ql_vol::SmileStrikeQuote>)>]| {
        CalibratedSwaptionSabrCube::calibrate(times, tenors, beta, params, rows)
    };
    let v = fit(vec![1.], vec![3.], std::slice::from_ref(&row)).unwrap();
    let (atm, risk) = v.vol_and_quote_vega(1., 3., forward, forward);
    near(atm, strip[1].market_vol, 1e-14);
    for (dv, target) in risk.into_iter().zip([0., 1., 0.]) {
        near(dv, target, 1e-12);
    }
    assert!(fit(vec![], vec![], &[]).is_err());
    assert!(fit(vec![1.], vec![f64::NAN], std::slice::from_ref(&row)).is_err());
    assert!(fit(vec![1., 1.], vec![3.], &[row.clone(), row.clone()]).is_err());
    assert!(fit(vec![1.], vec![3.], &[row.clone(), row]).is_err());
}

#[test]
fn a_spread_below_the_strike_tick_remains_in_intrinsic_premium_and_greeks() {
    use ql_ad::Dual2;
    type J = Dual2<1>;
    let c = J::from_value;
    let i = ix();
    let f = FlatForwardCurve::new(now(), c(0.05));
    let discount = FlatForwardCurve::new(now(), c(0.));
    let dc = Dc::Act365Fixed;
    let m = IndexMarket {
        as_of: now(),
        policy: Default::default(),
        history: &IndexFixings::empty(&i),
        forward: &f,
        curve_clock: &dc,
    };
    for payer in [true, false] {
        let underlier =
            swap_with_notional(i.clone(), d(2026, 9, 2), payer, Dc::Act365Fixed, 1_048_576.);
        let u = underlier
            .price(
                &m,
                &discount,
                &dc,
                ql_instruments::SwapValuationDates::at(now()),
                c(0.),
                c(1.),
                c(0.),
            )
            .unwrap();
        let k = u.fair_fixed_rate.unwrap();
        let ratio = u.floating_annuity.val / u.fixed_annuity.val;
        let sign = if payer { 1. } else { -1. };
        let spread = J::variable(sign * 1e-20, 0);
        for settle in [
            Settle::Physical,
            Settle::ParYield(CashAnnuityModel::DiscountCurve),
        ] {
            let opt = DatedEuropeanSwaption::new(underlier.clone(), exercise(), k, spread, settle)
                .unwrap();
            // A unit displaced level at tiny Black width has the same
            // leading price and sensitivities as the normal law.
            let black = OptionletModel::ShiftedLognormal { shift: c(1.) - k };
            for model in [OptionletModel::Normal, black] {
                for (days, sigma) in [(365, 1e-20), (365, 0.), (0, 0.)] {
                    let v = opt
                        .price(
                            &m,
                            &discount,
                            &dc,
                            exercise().add_days(-days),
                            &dc,
                            false,
                            |q| {
                                assert_ne!(days, 0);
                                assert_eq!(q.forward.val, q.strike.val);
                                Ok(SwaptionVolQuote {
                                    model,
                                    volatility: c(sigma),
                                })
                            },
                        )
                        .unwrap();
                    let info = v.details.unwrap();
                    let a = info.annuity.val;
                    // In coupon units the signed gap is the spread times
                    // the floating-to-fixed annuity ratio. The quote rounds to ATM.
                    let d = sign * spread.val * ratio;
                    let (exercise_prob, density, gamma) = if days == 0 || sigma == 0. {
                        (1., 0., 0.)
                    } else {
                        let z = d / sigma;
                        (
                            z.norm_cdf(),
                            z.norm_pdf(),
                            a * ratio * ratio * z.norm_pdf() / sigma,
                        )
                    };
                    let close = |x: f64, y: f64| near(x, y, 2e-12 * y.abs());
                    close(v.npv.val, a * (d * exercise_prob + sigma * density));
                    close(v.npv.d1[0], sign * a * ratio * exercise_prob);
                    close(v.npv.d2[0][0], gamma);
                    close(info.delta.unwrap(), sign * a * exercise_prob);
                    close(info.vega, a * density);
                }
            }
        }
    }
}

#[test]
fn finite_cash_gamma_survives_an_unrepresentable_unit_gamma() {
    type J = ql_ad::Dual2<1>;
    let c = J::from_value;
    let index = ix();
    let flat = FlatForwardCurve::new(now(), c(0.));
    let m = IndexMarket {
        as_of: now(),
        forward: &flat,
        history: &IndexFixings::empty(&index),
        policy: Default::default(),
        curve_clock: &Dc::Act365Fixed,
    };
    let s = swap_with_notional(index, d(2024, 10, 17), true, Dc::Act360, 1e-10);
    let trade =
        DatedEuropeanSwaption::new(s, exercise(), J::variable(0., 0), c(0.), Settle::Physical)
            .unwrap();
    let sigma = 1e-310;
    let v = trade
        .price(
            &m,
            &flat,
            &Dc::Act365Fixed,
            exercise().add_days(-365),
            &Dc::Act365Fixed,
            false,
            |_| {
                Ok(SwaptionVolQuote {
                    model: OptionletModel::Normal,
                    volatility: c(sigma),
                })
            },
        )
        .unwrap();
    let a = v.details.unwrap().annuity.val;
    assert!(v.npv.val > 0.);
    near(v.npv.d1[0] / a, -0.5, 1e-14);
    near(v.npv.d2[0][0] * sigma / a, 0_f64.norm_pdf(), 1e-14);
}

#[test]
fn active_atm_kink_restores_the_tape_but_a_fixed_strike_has_right_vega() {
    use ql_ad::{TapeScope, TapeVar};
    let scope = TapeScope::guard();
    let x = TapeScope::with_active(|t| t.input(0.));
    let zero = TapeVar::from_f64(0.);
    let index = ix();
    let flat = FlatForwardCurve::new(now(), zero);
    let m = IndexMarket {
        as_of: now(),
        forward: &flat,
        history: &IndexFixings::empty(&index),
        policy: Default::default(),
        curve_clock: &Dc::Act365Fixed,
    };
    let underlier = swap(index, d(2024, 10, 17), true, Dc::Act360);
    let price = |strike, days| {
        DatedEuropeanSwaption::new(
            underlier.clone(),
            exercise(),
            strike,
            zero,
            Settle::Physical,
        )
        .unwrap()
        .price(
            &m,
            &flat,
            &Dc::Act365Fixed,
            exercise().add_days(days),
            &Dc::Act365Fixed,
            false,
            |_| {
                Ok(SwaptionVolQuote {
                    model: OptionletModel::Normal,
                    volatility: x,
                })
            },
        )
    };
    let before = TapeScope::with_active(|t| t.len());
    for days in [-365, 0] {
        assert!(matches!(
            price(x, days),
            Err(DatedSwaptionError::UndefinedRisk)
        ));
        assert_eq!(TapeScope::with_active(|t| t.len()), before);
    }
    assert!(matches!(
        price(TapeVar::from_f64(-1e307), -365),
        Err(DatedSwaptionError::InvalidValue)
    ));
    assert_eq!(TapeScope::with_active(|t| t.len()), before);
    let v = price(zero, -365).unwrap();
    let info = v.details.unwrap();
    let gradient = scope.stop().unwrap().gradient_from(v.npv).gradient(x);
    assert!(info.delta.is_none());
    near(info.vega / info.annuity.val, 0_f64.norm_pdf(), 1e-14);
    near(gradient / info.vega, 1., 1e-14);
}

#[test]
fn near_par_exercise_uses_contractual_cash_across_different_leg_clocks() {
    let index = ix();
    let dc = Dc::Act365Fixed;
    let discount = FlatForwardCurve::new(now(), 0.);
    for projection in [0., 0.035] {
        let f = FlatForwardCurve::new(now(), projection);
        let m = IndexMarket {
            as_of: now(),
            forward: &f,
            history: &IndexFixings::empty(&index),
            policy: Default::default(),
            curve_clock: &dc,
        };
        for payer in [true, false] {
            let swap = swap_with_notional(index.clone(), d(2024, 10, 17), payer, dc.clone(), 1e20);
            let pv = |k, s| {
                swap.price(
                    &m,
                    &discount,
                    &dc,
                    ql_instruments::SwapValuationDates::at(now()),
                    k,
                    1.,
                    s,
                )
                .unwrap()
            };
            let base = pv(0., 0.);
            let forward = base.fair_fixed_rate.unwrap();
            for s in [-0.03, 0.01] {
                let k = forward + s * (base.floating_annuity / base.fixed_annuity);
                let actual = pv(k, s).npv;
                for settlement in [
                    Settle::Physical,
                    Settle::CollateralizedCashPrice,
                    Settle::ParYield(CashAnnuityModel::DiscountCurve),
                    Settle::ParYield(CashAnnuityModel::SwapRate),
                ] {
                    let v = DatedEuropeanSwaption::new(swap.clone(), exercise(), k, s, settlement)
                        .unwrap()
                        .price(&m, &discount, &dc, exercise(), &dc, false, |_| {
                            panic!("no time value")
                        })
                        .unwrap();
                    let info = v.details.unwrap();
                    assert_eq!(info.forward, forward);
                    let expected = actual.max(0.) * info.annuity / base.fixed_annuity;
                    near(v.npv, expected, expected.abs() * 1e-14);
                }
            }
        }
    }
}
