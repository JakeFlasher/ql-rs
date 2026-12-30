mod common;
use common::{SlopedCurve as Curve, d, near};
use ql_ad::{Dual, Real, TapeScope, TapeVar};
use ql_curves::FlatForwardCurve;
use ql_fx::*;
use ql_time::{Date, DayCounter as Dc};
fn start() -> Date {
    d(2024, 5, 15)
}
fn quote_date(x: Date) -> FxSmileDate {
    FxSmileDate {
        expiry: x,
        delivery: x,
    }
}
fn regimes() -> (FxSmileConvention, FxSmileConvention) {
    (
        FxSmileConvention {
            delta: FxDeltaConvention::Spot,
            atm: FxAtmConvention::DeltaNeutral,
            atm_delta: None,
        },
        FxSmileConvention {
            delta: FxDeltaConvention::PremiumAdjustedForward,
            atm: FxAtmConvention::Forward,
            atm_delta: None,
        },
    )
}
fn surface<T: Real>(
    method: FxSmileInterpolation,
    flat: bool,
    tail: FxSmileTimeTail,
    wing: T,
) -> DatedFxDeltaSurface<T> {
    let dates = [d(2024, 11, 15), d(2025, 11, 15), d(2027, 5, 15)]
        .map(quote_date)
        .to_vec();
    let (s, l) = regimes();
    let spec = FxSurfaceTerms {
        reference: start(),
        clock: Dc::Act365Fixed,
        short: s,
        switch: Some((d(2025, 5, 15), l)),
        strike_interpolation: method,
        flat_wings: flat,
        time_tail: tail,
    };
    let vols = [
        [0.204, 0.175, 0.154, 0.146, 0.150],
        [0.250, 0.205, 0.169, 0.172, 0.196],
        [0.257, 0.231, 0.201, 0.195, 0.217],
    ];
    let rows = vols
        .into_iter()
        .enumerate()
        .map(|(i, row)| {
            row.into_iter()
                .enumerate()
                .map(|(j, v)| T::from_f64(v) + if i == 1 && j == 1 { wing } else { T::zero() })
                .collect()
        })
        .collect();
    DatedFxDeltaSurface::new(
        spec,
        dates,
        vec![
            FxDeltaBucket::Put(-0.10),
            FxDeltaBucket::Put(-0.25),
            FxDeltaBucket::Atm,
            FxDeltaBucket::Call(0.25),
            FxDeltaBucket::Call(0.10),
        ],
        rows,
    )
    .unwrap()
}
#[test]
fn variance_interpolation_precedes_strike_inversion_and_switches_conventions() {
    let s = surface(
        FxSmileInterpolation::Linear,
        false,
        FxSmileTimeTail::FlatVolatility,
        0.,
    );
    let dom = Curve {
        origin: start(),
        r: 0.036,
        s: 0.004,
    };
    let forgn = Curve {
        origin: start(),
        r: 0.017,
        s: -0.002,
    };
    let vol = |t, k| {
        s.volatility_at_time(t, k, 1.11, &dom, &forgn, true)
            .unwrap()
    };
    near(vol(1.20, Some(1.05)), 0.188_073_997_761_260_4, 2e-9);
    near(vol(1.20, None), 0.167_158_705_544_108_1, 1e-14);
    assert!((vol(1. - 1e-5, Some(1.05)) - vol(1., Some(1.05))).abs() > 0.001);
    near(vol(4.5, Some(1.45)), vol(3., Some(1.45)), 1e-14);
    assert!(
        s.volatility_at_time(4.5, Some(1.45), 1.11, &dom, &forgn, false)
            .is_err()
    );
}
#[test]
fn quote_spot_and_foreign_curve_move_the_strikes_as_well_as_volatility() {
    type J = Dual<3>;
    let f = |r, shift| Curve {
        origin: start(),
        r,
        s: shift,
    };
    let c = surface(
        FxSmileInterpolation::CubicSpline,
        false,
        FxSmileTimeTail::LinearVariance,
        J::variable(0., 2),
    );
    let v = c
        .volatility_at_time(
            1.20,
            Some(J::from_value(1.05)),
            J::variable(1.11, 0),
            &f(J::from_value(0.036), 0.004),
            &f(J::variable(0.017, 1), -0.002),
            true,
        )
        .unwrap();
    let p = |s, r, q| {
        surface(
            FxSmileInterpolation::CubicSpline,
            false,
            FxSmileTimeTail::LinearVariance,
            q,
        )
        .volatility_at_time(
            1.2,
            Some(1.05),
            s,
            &Curve {
                origin: start(),
                r: 0.036,
                s: 0.004,
            },
            &Curve {
                origin: start(),
                r,
                s: -0.002,
            },
            true,
        )
        .unwrap()
    };
    let h = 1e-6;
    for (i, diff) in [
        (0, p(1.11 + h, 0.017, 0.) - p(1.11 - h, 0.017, 0.)),
        (1, p(1.11, 0.017 + h, 0.) - p(1.11, 0.017 - h, 0.)),
        (2, p(1.11, 0.017, h) - p(1.11, 0.017, -h)),
    ] {
        near(v.d[i], diff / (2. * h), 2e-8);
    }
}
#[test]
fn inclusive_clock_counts_no_option_time_at_the_surface_reference_date() {
    let c = DatedFxDeltaSurface::new(
        FxSurfaceTerms {
            reference: start(),
            clock: Dc::Act360IncludeLast,
            short: regimes().0,
            switch: None,
            strike_interpolation: FxSmileInterpolation::Linear,
            flat_wings: true,
            time_tail: FxSmileTimeTail::FlatVolatility,
        },
        vec![
            quote_date(start().add_days(1)),
            quote_date(start().add_days(7)),
        ],
        vec![
            FxDeltaBucket::Put(-0.25),
            FxDeltaBucket::Atm,
            FxDeltaBucket::Call(0.25),
        ],
        vec![vec![0.18, 0.15, 0.16]; 2],
    )
    .unwrap();
    let flat = FlatForwardCurve::new(start(), 0.);
    let m = FxSmileMarket {
        spot: 1.11,
        spot_date: start(),
        domestic: &flat,
        domestic_clock: &Dc::Act365Fixed,
        foreign: &flat,
        foreign_clock: &Dc::Act365Fixed,
    };
    assert_eq!(
        c.volatility(quote_date(start()), None, &m, false).unwrap(),
        0.15
    );
    assert!(c.vv_anchors(quote_date(start()), &m, false).is_err());
    assert!(c.smile(quote_date(start()), &m, false).is_err());
    assert!(
        c.vv_anchors(quote_date(start().add_days(1)), &m, false)
            .is_ok()
    );
}

#[test]
fn dated_delivery_and_holder_curve_origins_are_not_the_volatility_clock() {
    let c = surface(
        FxSmileInterpolation::Linear,
        true,
        FxSmileTimeTail::FlatVolatility,
        0.,
    );
    let spot_date = start().add_days(2);
    let rf = FlatForwardCurve::new(start().add_days(-10), 0.04);
    let q = FlatForwardCurve::new(spot_date, 0.01);
    let m = FxSmileMarket {
        spot: 1.11,
        spot_date,
        domestic: &rf,
        domestic_clock: &Dc::Act365Fixed,
        foreign: &q,
        foreign_clock: &Dc::Act360,
    };
    let expiry = d(2026, 1, 22);
    let delivery = expiry.add_days(4);
    let obs = FxSmileDate { expiry, delivery };
    let fwd = 1.11f64
        * (-0.01 * (f64::from(delivery - spot_date) / 360.)
            + 0.04 * (f64::from(delivery - spot_date) / 365.))
            .exp();
    let atm = c.volatility(obs, None, &m, true).unwrap();
    near(c.volatility(obs, Some(fwd), &m, true).unwrap(), atm, 2e-14);
    let a = c.vv_anchors(obs, &m, true).unwrap();
    near(a.strikes()[1], fwd, 2e-14);
    let last = quote_date(d(2027, 5, 15));
    let out = FxSmileDate {
        expiry: d(2029, 5, 15),
        delivery: d(2029, 5, 18),
    };
    near(
        c.volatility(out, Some(1.3), &m, true).unwrap(),
        c.volatility(last, Some(1.3), &m, false).unwrap(),
        1e-15,
    );
    assert!(
        (c.vv_anchors(out, &m, true).unwrap().strikes()[1]
            - c.vv_anchors(last, &m, false).unwrap().strikes()[1])
            .abs()
            > 0.03
    );
}

fn dated_anchors<T: Real>(shock: [T; 3]) -> FxVvAnchors<T> {
    let s = surface(
        FxSmileInterpolation::Linear,
        true,
        FxSmileTimeTail::FlatVolatility,
        shock[2],
    );
    let dc = Curve {
        origin: start(),
        r: T::from_f64(0.036),
        s: 0.004,
    };
    let fc = Curve {
        origin: start(),
        r: shock[1] + 0.017,
        s: -0.002,
    };
    let market = FxSmileMarket {
        spot: shock[0] + 1.11,
        spot_date: start(),
        domestic: &dc,
        domestic_clock: &Dc::Act365Fixed,
        foreign: &fc,
        foreign_clock: &Dc::Act365Fixed,
    };
    s.vv_anchors(quote_date(start().add_months(15, false)), &market, false)
        .unwrap()
}
fn barrier<T: Real>(shock: [T; 3]) -> T {
    let v = price_fx_vv_barrier(
        &dated_anchors(shock),
        FxVvBarrier {
            strike: T::from_f64(1.12),
            barrier: T::from_f64(0.91),
            direction: FxBarrierDirection::Down,
            side: FxOptionSide::Call,
            already_touched: false,
            foreign_notional: 1.,
            external_vanilla: None,
        },
    )
    .unwrap();
    v.knock_out
}
#[test]
fn dated_barrier_reprices_after_rebuilding_off_grid_pillars() {
    // Exact analytic flat barrier Greeks eliminate the ~7.6e-6 1bp forward-FD bias
    // present in the legacy QuantLib-style FD oracles.
    for (shock, oracle) in [
        ([0.; 3], 0.0866629044429352),
        ([0., 0., 0.001], 0.08653702093907942),
        ([0.001, 0., 0.], 0.0873344147382374),
        ([0., 0.003, 0.], 0.08425393460237351),
    ] {
        near(barrier(shock), oracle, 1e-5);
    }
    let v = barrier::<Dual<3>>(std::array::from_fn(|i| Dual::variable(0., i)));
    for i in 0..3 {
        let h = 1e-4;
        let mut s = [0.; 3];
        s[i] = h;
        let a = barrier(s);
        s[i] = -h;
        near(v.d[i], (a - barrier(s)) / (2. * h), 1e-7);
    }
}

#[test]
fn two_wall_hedge_uses_the_query_date_forward_and_wing_quotes() {
    // 15-month exercise between market pillars. Correctly funded double-VV
    // hedge under separate domestic and foreign curves and an adapted vanilla.
    // Exact analytic flat double-barrier Greeks eliminate the ~1.4e-5 10bp forward-FD
    // vega bias present in the legacy QuantLib-style FD references.
    let eval_ko = |shock: [f64; 3]| {
        price_fx_vv_double_barrier(
            &dated_anchors(shock),
            FxVvDoubleBarrier {
                strike: 1.12,
                lower: 0.91,
                upper: 1.35,
                side: FxOptionSide::Call,
                already_touched: false,
                foreign_notional: 1.,
                external_vanilla: Some(0.36),
            },
        )
        .unwrap()
    };
    for (shock, reference) in [
        ([0.; 3], 0.13045872253313456),
        ([0., 0., 0.001], 0.13055245351264533),
        ([0.001, 0., 0.], 0.13016541111309948),
        ([0., 0.003, 0.], 0.1314162742343127),
    ] {
        let v = eval_ko(shock);
        near(v.knock_out, reference, 2e-5);
        near(v.knock_in + v.knock_out, 0.36, 1e-14);
    }
    let ad = price_fx_vv_double_barrier(
        &dated_anchors::<Dual<3>>(std::array::from_fn(|i| Dual::variable(0., i))),
        FxVvDoubleBarrier {
            strike: Dual::from_value(1.12),
            lower: Dual::from_value(0.91),
            upper: Dual::from_value(1.35),
            side: FxOptionSide::Call,
            already_touched: false,
            foreign_notional: 1.,
            external_vanilla: Some(Dual::from_value(0.36)),
        },
    )
    .unwrap();
    for i in 0..3 {
        let h = 1e-4;
        let mut s = [0.; 3];
        s[i] = h;
        let a = eval_ko(s).knock_out;
        s[i] = -h;
        near(
            ad.knock_out.d[i],
            (a - eval_ko(s).knock_out) / (2. * h),
            1e-6,
        );
    }
}

#[test]
fn dated_delta_surface_rolls_back_tape_on_err() {
    let guard = TapeScope::guard();
    let spot_tv = TapeScope::with_active(|t| t.input(1.11));
    let rd_tv = TapeScope::with_active(|t| t.input(0.036));
    let rf_tv = TapeScope::with_active(|t| t.input(0.017));
    let v_short_tv = TapeScope::with_active(|t| t.input(0.30));
    let v_long_tv = TapeScope::with_active(|t| t.input(0.05));

    let (short_reg, long_reg) = regimes();
    let dom = FlatForwardCurve::new(start(), rd_tv);
    let forgn = FlatForwardCurve::new(start(), rf_tv);
    let market = FxSmileMarket {
        spot: spot_tv,
        spot_date: start(),
        domestic: &dom,
        domestic_clock: &Dc::Act365Fixed,
        foreign: &forgn,
        foreign_clock: &Dc::Act365Fixed,
    };

    // Surface with calendar total-variance inversion on the last bucket:
    // t0 = 0.5Y, v0^2 * t0 = 0.045 > t1 = 1.0Y, v1^2 * t1 = 0.0025 -> fails on LinearVariance extrapolation.
    let inv_surface = DatedFxDeltaSurface::new(
        FxSurfaceTerms {
            reference: start(),
            clock: Dc::Act365Fixed,
            short: short_reg,
            switch: Some((d(2025, 5, 15), long_reg)),
            strike_interpolation: FxSmileInterpolation::Linear,
            flat_wings: true,
            time_tail: FxSmileTimeTail::LinearVariance,
        },
        vec![quote_date(d(2024, 11, 15)), quote_date(d(2025, 5, 15))],
        vec![FxDeltaBucket::Put(-0.25), FxDeltaBucket::Atm],
        vec![
            vec![TapeVar::from_f64(0.18), v_short_tv],
            vec![TapeVar::from_f64(0.18), v_long_tv],
        ],
    )
    .unwrap();

    let past_end = quote_date(d(2026, 5, 15));
    let in_range = quote_date(d(2025, 2, 15));
    let len_before = TapeScope::with_active(|t| t.len());

    // 1. smile records discounts + Put(-0.25) bucket/strike ops before failing on Atm calendar inversion.
    assert!(inv_surface.smile(past_end, &market, true).is_err());
    assert_eq!(TapeScope::with_active(|t| t.len()), len_before);

    // 2. volatility records discounts + section ops before failing on calendar inversion.
    assert!(
        inv_surface
            .volatility(past_end, Some(TapeVar::from_f64(1.10)), &market, true)
            .is_err()
    );
    assert_eq!(TapeScope::with_active(|t| t.len()), len_before);

    // 3. vv_anchors records discounts + Put(-0.25) & Atm bucket vols before failing on missing Call(0.25).
    assert!(inv_surface.vv_anchors(in_range, &market, false).is_err());
    assert_eq!(TapeScope::with_active(|t| t.len()), len_before);

    // 4. volatility_at_time rolls back on calendar inversion.
    assert!(
        inv_surface
            .volatility_at_time(
                1.5,
                Some(TapeVar::from_f64(1.10)),
                spot_tv,
                &dom,
                &forgn,
                true,
            )
            .is_err()
    );
    assert_eq!(TapeScope::with_active(|t| t.len()), len_before);

    if let Some(mut tape) = guard.stop() {
        tape.clear();
    }
}

#[test]
fn dated_conventions_switch_on_the_first_long_date_even_with_equal_curve_times() {
    let (short, long) = regimes();
    let before = d(2025, 1, 30);
    let switch = d(2025, 1, 31);
    let clock = Dc::Thirty360(ql_time::Thirty360Convention::European);
    let t = clock.year_fraction(start(), switch, None, None);
    assert_eq!(t, clock.year_fraction(start(), before, None, None));
    let s = DatedFxDeltaSurface::new(
        FxSurfaceTerms {
            reference: start(),
            clock,
            short,
            switch: Some((switch, long)),
            strike_interpolation: FxSmileInterpolation::Linear,
            flat_wings: true,
            time_tail: FxSmileTimeTail::FlatVolatility,
        },
        vec![
            quote_date(start().add_days(1)),
            quote_date(start().add_days(365)),
        ],
        vec![
            FxDeltaBucket::Put(-0.25),
            FxDeltaBucket::Atm,
            FxDeltaBucket::Call(0.25),
        ],
        vec![vec![0.18, 0.15, 0.16]; 2],
    )
    .unwrap();
    let curve = FlatForwardCurve::new(start(), 0.);
    let m = FxSmileMarket {
        spot: 1.,
        spot_date: start(),
        domestic: &curve,
        domestic_clock: &Dc::Act365Fixed,
        foreign: &curve,
        foreign_clock: &Dc::Act365Fixed,
    };
    for (date, atm) in [(before, (0.5 * 0.15 * 0.15 * t).exp()), (switch, 1.)] {
        let q = quote_date(date);
        let section = s.smile(q, &m, false).unwrap();
        near(section.knots()[1].0, atm, 1e-15);
        near(s.vv_anchors(q, &m, false).unwrap().strikes()[1], atm, 1e-15);
        near(s.volatility(q, Some(atm), &m, false).unwrap(), 0.15, 1e-14);
    }
    near(
        s.volatility_at_time(t, Some(1.), 1., &curve, &curve, false)
            .unwrap(),
        0.15,
        1e-14,
    );
}
fn atm_variance_surface<T: Real>(a: T, b: T) -> DatedFxDeltaSurface<T> {
    DatedFxDeltaSurface::new(
        FxSurfaceTerms {
            reference: start(),
            clock: Dc::Act365Fixed,
            short: regimes().0,
            switch: None,
            strike_interpolation: FxSmileInterpolation::Linear,
            flat_wings: true,
            time_tail: FxSmileTimeTail::LinearVariance,
        },
        vec![
            quote_date(start().add_days(365)),
            quote_date(start().add_days(4 * 365)),
        ],
        vec![FxDeltaBucket::Atm],
        vec![vec![a], vec![b]],
    )
    .unwrap()
}
#[test]
fn annual_volatility_interpolates_across_extreme_scales_and_remote_tails() {
    type D = ql_ad::Dual2<2>;
    let z = FlatForwardCurve::new(start(), D::from_value(0.));
    let one = D::from_value(1.);
    for scale in [1e-200_f64, 1., 1e200] {
        let a = D::variable(1., 0);
        let b = D::variable(0.75, 1);
        let s = atm_variance_surface(a * scale, b * scale);
        for t in [2., 7., 1000.] {
            let v = s.volatility_at_time(t, None, one, &z, &z, true).unwrap();
            let e = ((a * a * (4. - t) + b * b * (4. * (t - 1.))) / (3. * t)).sqrt();
            near(v.val / scale, e.val, 2e-15);
            for i in 0..2 {
                near(v.d1[i] / scale, e.d1[i], 3e-15);
                for j in 0..2 {
                    near(v.d2[i][j] / scale, e.d2[i][j], 2e-14);
                }
            }
        }
        let fall = atm_variance_surface(a * scale, b * (0.5 * scale));
        assert!(matches!(
            fall.volatility_at_time(5., None, one, &z, &z, true),
            Err(FxSurfaceError::InvalidValue)
        ));
    }
    let flat = atm_variance_surface(0.2, 0.1);
    let z = FlatForwardCurve::new(start(), 0.);
    let v = flat
        .volatility_at_time(f64::MAX, None, 1., &z, &z, true)
        .unwrap();
    near(v / (0.2 / f64::MAX.sqrt()), 1., 1e-14);
}
