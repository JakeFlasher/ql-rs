use ql_ad::{Dual, Real};
use ql_curves::{FlatForwardCurve, YieldTermStructure};
use ql_fx::*;
use ql_time::{Date, DayCounter as Dc};
fn d(y: i32, m: u8, k: u8) -> Date {
    Date::from_ymd(y, m, k).unwrap()
}
fn start() -> Date {
    d(2024, 5, 15)
}
fn quote_date(x: Date) -> FxSmileDate {
    FxSmileDate {
        expiry: x,
        delivery: x,
    }
}
struct Curve<T: Real> {
    origin: Date,
    r: T,
    s: f64,
}
impl<T: Real> YieldTermStructure<T> for Curve<T> {
    fn reference_date(&self) -> Date {
        self.origin
    }
    fn discount_factor(&self, t: f64) -> T {
        (-(self.r + self.s * t) * t).exp()
    }
    fn zero_rate(&self, t: f64) -> T {
        self.r + self.s * t
    }
    fn instantaneous_forward(&self, t: f64) -> T {
        self.r + 2. * self.s * t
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
fn near(a: f64, b: f64, t: f64) {
    assert!((a - b).abs() < t, "{a} vs {b}");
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
    for (shock, oracle) in [
        ([0.; 3], 0.0866629044429352),
        ([0., 0., 0.001], 0.08653702093907942),
        ([0.001, 0., 0.], 0.0873344147382374),
        ([0., 0.003, 0.], 0.08425393460237351),
    ] {
        near(barrier(shock), oracle, 2e-8);
    }
    let v = barrier::<Dual<3>>(std::array::from_fn(|i| Dual::variable(0., i)));
    for i in 0..3 {
        let h = 1e-4;
        let mut s = [0.; 3];
        s[i] = h;
        let a = barrier(s);
        s[i] = -h;
        near(v.d[i], (a - barrier(s)) / (2. * h), 8e-6);
    }
}

#[test]
fn two_wall_hedge_uses_the_query_date_forward_and_wing_quotes() {
    // 15-month exercise between market pillars. Correctly funded double-VV
    // hedge under separate domestic and foreign curves and an adapted vanilla.
    for (shock, reference) in [
        ([0.; 3], 0.13045872253313456),
        ([0., 0., 0.001], 0.13055245351264533),
        ([0.001, 0., 0.], 0.13016541111309948),
        ([0., 0.003, 0.], 0.1314162742343127),
    ] {
        let v = price_fx_vv_double_barrier(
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
        .unwrap();
        near(v.knock_out, reference, 1e-9);
        near(v.knock_in + v.knock_out, 0.36, 1e-14);
    }
}
