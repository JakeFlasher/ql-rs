mod common;
use common::near as close;
use ql_ad::{Dual, Dual2};
use ql_fx::{
    FxAtmConvention as A, FxDeltaCalculator as Calc, FxDeltaConvention as D, FxDeltaError as Error,
    FxOptionSide as Side, FxVvAnchors,
};
use ql_vol::black76_price;
const DT: [D; 4] = [
    D::Spot,
    D::Forward,
    D::PremiumAdjustedSpot,
    D::PremiumAdjustedForward,
];
#[test]
fn signed_delta_inversion_and_atms_match_compiled_quantlib() {
    // deb55dc with independent shaped DFs. Rows: 25d put/call for each of the four conventions.
    #[rustfmt::skip]
 let quotes=[
   (0.37, [
     [1.0422313159400722,1.2170946493269146],
     [1.0416594737434406,1.2177628005753052],
     [1.0357545319470194,1.2093012134478252],
     [1.0352155432037038,1.2100036735723319],
   ]),
   (1.4, [
     [1.0055083532818525,1.4151207863954243],
     [1.00141877475322,1.420899834810899],
     [0.9747205957599495,1.3686894172766753],
     [0.9711871251056732,1.3750800055174646],
   ]),
   (3.0, [
     [1.0237274861651382,1.8521695213496188],
     [1.011552094930418,1.8744628749677605],
     [0.9303337191447901,1.6607220488604686],
     [0.9212265739530521,1.686605552520543],
   ]),
 ];
    for (t, values) in quotes {
        let (t, s): (f64, f64) = (t, 1.11);
        let dd = (-(0.036 + 0.004 * t) * t).exp();
        let df = (-(0.017 - 0.002 * t) * t).exp();
        let v = (0.18 + 0.028 * t) * t.sqrt();
        let f = s * df / dd;
        for (j, dt) in DT.iter().copied().enumerate() {
            for (col, (sign, option)) in
                [(-1., Side::Put), (1., Side::Call)].into_iter().enumerate()
            {
                let c = Calc::new(option, dt, s, dd, df, v).unwrap();
                let k = c.strike_from_delta(sign * 0.25).unwrap();
                close(k, values[j][col], 3e-9);
                close(c.delta_from_strike(k).unwrap(), sign * 0.25, 1e-14);
                close(c.atm_strike(A::Spot).unwrap(), s, 1e-14);
                close(c.atm_strike(A::Forward).unwrap(), f, 1e-14);
                let dns = f * ((if j < 2 { 0.5 } else { -0.5 }) * v * v).exp();
                close(c.atm_strike(A::DeltaNeutral).unwrap(), dns, 1e-14);
                for a in [A::VegaMax, A::GammaMax] {
                    close(c.atm_strike(a).unwrap(), f * (v * v / 2.).exp(), 1e-14);
                }
                assert_eq!(c.atm_strike(A::PutCall50).is_ok(), dt == D::Forward);
            }
        }
    }
}
#[test]
fn premium_adjusted_call_chooses_right_of_peak_not_necessarily_otm() {
    let c = |s| Calc::new(Side::Call, D::PremiumAdjustedForward, 1.11, 0.951, 0.982, s).unwrap();
    let x = c(0.65);
    let k = x.strike_from_delta(0.25).unwrap();
    close(k, 1.7563179046784614, 2e-12);
    close(
        x.delta_from_strike(0.29866455175701834).unwrap(),
        0.25,
        1e-14,
    );
    close(
        c(0.2)
            .strike_from_delta(c(0.2).delta_from_strike(0.8).unwrap())
            .unwrap(),
        0.9412705414189172,
        2e-9,
    );
    assert!(0.9412705414189172 < c(0.2).forward());
    assert_eq!(x.strike_from_delta(0.65), Err(Error::UnattainableDelta));
    let critical = 1.355927982514944;
    close(
        c(critical - 1e-8).strike_from_delta(0.25).unwrap(),
        1.325772696530567,
        2e-8,
    );
    assert_eq!(
        c(critical).strike_from_delta(0.25),
        Err(Error::SingularInverse)
    );
    assert_eq!(
        c(critical + 1e-8).strike_from_delta(0.25),
        Err(Error::UnattainableDelta)
    );
    assert_eq!(
        c(1.55).strike_from_delta(0.25),
        Err(Error::UnattainableDelta)
    );
    // Negative premium-adjusted put deltas are not bounded in magnitude by one.
    let p = Calc::new(
        Side::Put,
        D::PremiumAdjustedForward,
        1.11,
        0.951,
        0.982,
        0.2,
    )
    .unwrap();
    let d = p.delta_from_strike(3.).unwrap();
    close(d, -2.6173819806800327, 1e-13);
    close(p.strike_from_delta(d).unwrap(), 3., 1e-12);
}
#[test]
fn zero_time_quote_domains_and_discount_scaling_are_explicit() {
    let f = 1.07;
    for dt in DT {
        let c = Calc::new(Side::Call, dt, f, 1., 1., 0.).unwrap();
        close(c.delta_from_strike(f).unwrap(), 0.5, 1e-14);
        assert_eq!(c.strike_from_delta(0.25), Err(Error::NotIdentified));
        assert!(c.strike_from_delta(-0.25).is_err());
        assert!(c.delta_from_strike(-1.).is_err());
    }
    let p = Calc::new(Side::Put, D::PremiumAdjustedSpot, f, 1., 0.97, 0.).unwrap();
    close(p.strike_from_delta(-1.94).unwrap(), 2. * p.forward(), 1e-14);
    let c = Calc::new(Side::Call, D::Spot, 1., 1., 1.07, 0.23).unwrap();
    close(
        c.delta_from_strike(c.strike_from_delta(1.05).unwrap())
            .unwrap(),
        1.05,
        1e-14,
    );
    assert!(Calc::new(Side::Call, D::Spot, 1., 0., 1., 0.2).is_err());
}
#[test]
fn independent_carry_vol_and_quote_risks_include_the_moving_strike() {
    let v = [1.11, 0.951, 0.982, 0.34, 0.25];
    let e = 1e-5;
    for dt in DT {
        for side in [Side::Put, Side::Call] {
            let sign = if side == Side::Call { 1. } else { -1. };
            let price = |v: [f64; 5]| {
                Calc::new(side, dt, v[0], v[1], v[2], v[3])
                    .unwrap()
                    .strike_from_delta(sign * v[4])
                    .unwrap()
            };
            let u: [Dual2<5>; 5] = std::array::from_fn(|j| Dual2::variable(v[j], j));
            let c = Calc::new(side, dt, u[0], u[1], u[2], u[3]).unwrap();
            let k = c.strike_from_delta(u[4] * sign).unwrap();
            for j in 0..5 {
                let mut a = v;
                let mut b = v;
                a[j] += e;
                b[j] -= e;
                close(k.d1[j], (price(a) - price(b)) / (2. * e), 2e-7);
            }
            let b = |da: f64, db: f64| {
                let mut a = v;
                a[3] += da;
                a[4] += db;
                price(a)
            };
            close(
                k.d2[3][4],
                (b(e, e) - b(e, -e) - b(-e, e) + b(-e, -e)) / (4. * e * e),
                1e-5,
            );
            let round = c.delta_from_strike(k).unwrap();
            for (j, &slope) in round.d1.iter().enumerate() {
                close(slope, if j == 4 { sign } else { 0. }, 1e-12);
            }
        }
    }
    let c = Calc::new(
        Side::Call,
        D::PremiumAdjustedForward,
        Dual::from_value(1.11),
        Dual::from_value(0.951),
        Dual::from_value(0.982),
        Dual::variable(1.355927972514944, 0),
    )
    .unwrap();
    assert!(c.strike_from_delta(Dual::<1>::from_value(0.25)).unwrap().d[0] < -10000.);
}
#[test]
fn nested_delta_and_vol_risk_cancel_at_the_quoted_strike() {
    use ql_ad::{Jet1, Real};
    type J = Jet1<Dual2<2>>;
    let c = J::from_f64;
    for dt in DT {
        for (side, delta) in [(Side::Put, -0.25), (Side::Call, 0.25)] {
            for lane in 0..2 {
                let width = J {
                    v: Dual2::variable(0.2, 0),
                    dv: Dual2::from_value(f64::from(lane == 0)),
                };
                let target = J {
                    v: Dual2::variable(delta, 1),
                    dv: Dual2::from_value(f64::from(lane == 1)),
                };
                let calc = Calc::new(side, dt, c(1.11), c(0.951), c(0.982), width).unwrap();
                let strike = calc.strike_from_delta(target).unwrap();
                let residual = calc.delta_from_strike(strike).unwrap() - target;
                for value in residual.dv.d2.into_iter().flatten() {
                    close(value, 0., 1e-10);
                }
            }
        }
    }
}
#[test]
fn nested_tail_strike_risk_survives_an_underflowing_unit_delta() {
    use ql_ad::{Jet1, Real};
    type J = Jet1<Dual2<1>>;
    let c = J::from_f64;
    let scale = J::variable(Dual2::variable(1., 0));
    // Decimal inverse-function derivatives of K(delta * scale) at z = −40.
    for (dt, delta, d3) in [
        (D::Spot, 3.6558935409150296e-50, -0.274959335495687),
        (
            D::PremiumAdjustedSpot,
            1.9860948984137683e-48,
            -0.27290656029613963,
        ),
    ] {
        let calc = Calc::new(Side::Call, dt, c(1.), c(1e300), c(1e300), c(0.1)).unwrap();
        let strike = calc.strike_from_delta(scale * delta).unwrap();
        close(strike.dv.d2[0][0], d3, 5e-12);
    }
}
#[test]
fn price_space_vanna_volga_recovers_anchors_and_has_an_independent_heldout_price() {
    let s = 1.11;
    let dd = (-0.04_f64).exp();
    let df = (-0.015_f64).exp();
    let vols = [0.195, 0.16, 0.15];
    let t = 1.;
    let vv = FxVvAnchors::new(s, dd, df, t, vols, [D::Spot; 3], A::DeltaNeutral).unwrap();
    for (k, v) in vv.strikes().into_iter().zip(vols) {
        for side in [Side::Put, Side::Call] {
            close(
                vv.vanilla_price(k, side).unwrap(),
                black76_price(vv.forward(), k, v, t, dd, side == Side::Call),
                1e-14,
            );
        }
    }
    // Independent three-Greek replication, not an implied-volatility approximation.
    close(
        vv.vanilla_price(1.12, Side::Call).unwrap(),
        0.08084703111243689,
        2e-12,
    );
    close(
        vv.vanilla_price(1.12, Side::Call).unwrap() - vv.vanilla_price(1.12, Side::Put).unwrap(),
        s * df - 1.12 * dd,
        1e-14,
    );
    assert!(FxVvAnchors::from_strikes(s, dd, df, t, [1., 1., 1.2], vols).is_err());
}

#[test]
fn microscopic_width_may_have_no_representable_quoted_strike() {
    let f = 1.11;
    for dt in DT {
        let c = Calc::new(Side::Call, dt, f, 0.951, 0.982, 1e-17).unwrap();
        assert_eq!(c.strike_from_delta(0.25), Err(Error::Numerical));
    }
    let c = Calc::new(Side::Put, D::PremiumAdjustedForward, f, 0.951, 0.982, 1e-17).unwrap();
    let k = c.strike_from_delta(-2.).unwrap();
    close(c.delta_from_strike(k).unwrap(), -2., 1e-14);
}

#[test]
fn quote_risk_rebuilds_vanna_volga_pillars_before_pricing() {
    let vars = [1.11, 0.195, 0.16, 0.15];
    let dt = [D::Spot, D::Forward, D::PremiumAdjustedForward];
    let jet = vars.map(Dual::<4>::from_value);
    let mut seeded = jet;
    for i in 0..4 {
        seeded[i] = Dual::variable(vars[i], i);
    }
    let av = FxVvAnchors::new(
        seeded[0],
        Dual::from_value((-0.04_f64).exp()),
        Dual::from_value((-0.015_f64).exp()),
        1.,
        [seeded[1], seeded[2], seeded[3]],
        dt,
        A::DeltaNeutral,
    )
    .unwrap();
    let pv = av
        .vanilla_price(Dual::from_value(1.12), Side::Call)
        .unwrap();
    for i in 0..4 {
        let val = |h: f64| {
            let mut a = vars;
            a[i] += h;
            FxVvAnchors::new(
                a[0],
                (-0.04_f64).exp(),
                (-0.015_f64).exp(),
                1.,
                [a[1], a[2], a[3]],
                dt,
                A::DeltaNeutral,
            )
            .unwrap()
            .vanilla_price(1.12, Side::Call)
            .unwrap()
        };
        close(pv.d[i], (val(1e-6) - val(-1e-6)) / 2e-6, 1e-8);
    }
}

#[test]
fn fx_delta_calculator_rolls_back_arena_tape_on_err() {
    use ql_ad::{Real, TapeScope, TapeVar};
    use ql_fx::{FxDeltaCalculator, FxDeltaError};

    let guard = TapeScope::guard();
    let (s, dd, df, sd) =
        TapeScope::with_active(|t| (t.input(1.10), t.input(0.96), t.input(0.98), t.input(0.15)));
    let calc = FxDeltaCalculator::new(Side::Call, D::Spot, s, dd, df, sd).unwrap();
    let before = TapeScope::with_active(|t| t.len());

    // Unattainable delta must not leak tape nodes.
    assert_eq!(
        calc.strike_from_delta(TapeVar::from_f64(0.99)),
        Err(FxDeltaError::UnattainableDelta)
    );
    assert_eq!(TapeScope::with_active(|t| t.len()), before);

    let pa_calc =
        FxDeltaCalculator::new(Side::Call, D::PremiumAdjustedSpot, s, dd, df, sd).unwrap();
    let before_pa = TapeScope::with_active(|t| t.len());
    assert_eq!(
        pa_calc.strike_from_delta(TapeVar::from_f64(0.95)),
        Err(FxDeltaError::UnattainableDelta)
    );
    assert_eq!(TapeScope::with_active(|t| t.len()), before_pa);

    assert_eq!(calc.atm_strike(A::PutCall50), Err(FxDeltaError::InvalidAtm));
    assert_eq!(TapeScope::with_active(|t| t.len()), before_pa);

    assert_eq!(
        calc.delta_from_strike(TapeVar::from_f64(-1.0)),
        Err(FxDeltaError::InvalidInput)
    );
    assert_eq!(TapeScope::with_active(|t| t.len()), before_pa);

    let zero_sd_calc =
        FxDeltaCalculator::new(Side::Call, D::Spot, s, dd, df, TapeVar::zero()).unwrap();
    let before_zero = TapeScope::with_active(|t| t.len());
    assert_eq!(
        zero_sd_calc.delta_from_strike(zero_sd_calc.forward()),
        Err(FxDeltaError::NotIdentified)
    );
    assert_eq!(TapeScope::with_active(|t| t.len()), before_zero);

    assert!(matches!(
        FxDeltaCalculator::new(
            Side::Call,
            D::Spot,
            s,
            TapeVar::from_f64(1e-300),
            TapeVar::from_f64(1e300),
            sd,
        ),
        Err(FxDeltaError::Numerical)
    ));
    assert_eq!(TapeScope::with_active(|t| t.len()), before_zero);
    drop(guard.stop());
}

#[test]
fn fx_vv_anchors_roll_back_arena_tape_on_err() {
    use ql_ad::{Real, TapeScope, TapeVar};
    use ql_fx::FxDeltaError;

    let guard = TapeScope::guard();
    let (s, dd, df, v1, v2, v3) = TapeScope::with_active(|t| {
        (
            t.input(1.10),
            t.input(0.96),
            t.input(0.98),
            t.input(0.12),
            t.input(0.10),
            t.input(0.13),
        )
    });
    let before = TapeScope::with_active(|t| t.len());
    // Fail in `FxVvAnchors::new` (PutCall50 invalid ATM after 25d put strike recorded ops).
    assert_eq!(
        FxVvAnchors::new(s, dd, df, 1.0, [v1, v2, v3], [D::Spot; 3], A::PutCall50).unwrap_err(),
        FxDeltaError::InvalidAtm
    );
    assert_eq!(TapeScope::with_active(|t| t.len()), before);

    // Fail in `FxVvAnchors::from_strikes` (unsorted strikes after forward computed).
    assert_eq!(
        FxVvAnchors::from_strikes(
            s,
            dd,
            df,
            1.0,
            [
                TapeVar::from_f64(1.10),
                TapeVar::from_f64(1.10),
                TapeVar::from_f64(1.20)
            ],
            [v1, v2, v3]
        )
        .unwrap_err(),
        FxDeltaError::SingularAnchors
    );
    assert_eq!(TapeScope::with_active(|t| t.len()), before);

    // Fail in `FxVvAnchors::vanilla_price` (steep negative call wing violates non-negativity bound).
    let skewed_v3 = TapeScope::with_active(|t| t.input(0.03));
    let valid = FxVvAnchors::new(
        s,
        dd,
        df,
        1.0,
        [v1, v2, skewed_v3],
        [D::Spot; 3],
        A::DeltaNeutral,
    )
    .unwrap();
    let before_px = TapeScope::with_active(|t| t.len());
    assert_eq!(
        valid.vanilla_price(TapeVar::from_f64(1.40), Side::Call),
        Err(FxDeltaError::Numerical)
    );
    assert_eq!(TapeScope::with_active(|t| t.len()), before_px);
    drop(guard.stop());
}

#[test]
fn scaled_spot_delta_round_trips_gaussian_tails_beyond_float_range() {
    // Decimal Mills expansion times the discount factor, before rounding.
    for (distance, expected) in [
        (38., 2.8854283600687843e-16),
        (40., 3.65589354091503e-50),
        (52., 5.231265056916667e-290),
    ] {
        for (side, sign) in [(Side::Call, 1.), (Side::Put, -1.)] {
            let k = ((0.05 + distance * sign) * 0.1_f64).exp();
            let calc = Calc::new(side, D::Spot, 1., 1e300, 1e300, 0.1).unwrap();
            let delta = calc.delta_from_strike(k).unwrap();
            close(delta / (sign * expected), 1., 2e-12);
            close(
                calc.strike_from_delta(sign * expected).unwrap() / k,
                1.,
                5e-14,
            );
        }
    }
    type J = Dual2<1>;
    let calc = Calc::new(
        Side::Call,
        D::Spot,
        J::from_value(1.),
        J::from_value(1e300),
        J::from_value(1e300),
        J::from_value(0.1),
    )
    .unwrap();
    let k = J::variable(4.005_f64.exp(), 0);
    let delta = calc.delta_from_strike(k).unwrap();
    let hazard = 40.02496884720726;
    close(delta.d1[0] * k.val / delta.val, -10. * hazard, 2e-10);
    let round = calc.strike_from_delta(delta).unwrap();
    close(round.val / k.val, 1., 5e-14);
    close(round.d1[0], 1., 1e-12);
    close(round.d2[0][0], 0., 1e-12);
}

#[test]
fn wide_vanna_volga_wings_recover_flat_and_pillar_prices() {
    let strikes = [(-5_f64).exp(), 1., 5_f64.exp()];
    for vols in [[0.1; 3], [0.12, 0.1, 0.11]] {
        let anchors = FxVvAnchors::from_strikes(1., 1., 1., 1., strikes, vols).unwrap();
        for (k, v) in strikes.into_iter().zip(vols) {
            for side in [Side::Put, Side::Call] {
                assert_eq!(
                    anchors.vanilla_price(k, side).unwrap(),
                    black76_price(1., k, v, 1., 1., side == Side::Call)
                );
            }
        }
        if vols == [0.1; 3] {
            let k = 1.01;
            assert_eq!(
                anchors.vanilla_price(k, Side::Call).unwrap(),
                black76_price(1., k, 0.1, 1., 1., true)
            );
        }
    }
}

#[test]
fn flat_wing_vega_survives_when_the_pillar_density_underflows() {
    type J = Dual2<1>;
    let d = J::from_value;
    let k = 1.01_f64;
    let strikes = [(-5_f64).exp(), 1., 5_f64.exp()];
    let a = FxVvAnchors::from_strikes(
        d(1.),
        d(1.),
        d(1.),
        1.,
        strikes.map(d),
        [d(0.1), d(0.1), J::variable(0.1, 0)],
    )
    .unwrap();
    let value = a.vanilla_price(d(k), Side::Call).unwrap();
    // At a flat smile the pillar vega cancels its own inverse weight.
    let lagrange = (k.ln() + 5.) * k.ln() / 50.;
    let vega = ql_vol::black76_greeks(1., k, 0.1, 1., 1., true).3;
    close(value.d1[0], lagrange * vega, 1e-15);
    close(
        value.d2[0][0],
        lagrange * vega * (-50. + 0.05) * (-50. - 0.05) / 0.1,
        1e-12,
    );
}

#[test]
fn remote_smile_premium_cancels_the_vega_ratio_before_rounding() {
    type J = Dual2<1>;
    let d = J::from_value;
    let strikes = [(-5_f64).exp(), 1., 5_f64.exp()];
    // 120-digit Black premium differences, times the original VV hedge ratio.
    for (i, k, side, wing, pv, vega, volga) in [
        (
            2,
            1.01,
            Side::Call,
            0.09999,
            0.03527506485544964,
            0.0003093777430775775,
            7.736756640486357,
        ),
        (
            2,
            1.01,
            Side::Call,
            0.10005,
            0.03527510792699288,
            0.0013852863236148944,
            34.580227108742016,
        ),
        (
            0,
            0.99,
            Side::Put,
            0.09999,
            0.0348782760728476,
            0.000309352953447361,
            7.736136714391207,
        ),
        (
            0,
            0.99,
            Side::Put,
            0.10005,
            0.034_878_319_140_939_63,
            0.001385175324241233,
            34.57745628549436,
        ),
    ] {
        let mut vols = [d(0.1); 3];
        vols[i] = J::variable(wing, 0);
        let a = FxVvAnchors::from_strikes(d(1.), d(1.), d(1.), 1., strikes.map(d), vols).unwrap();
        let value = a.vanilla_price(d(k), side).unwrap();
        close(value.val, pv, 1e-15);
        close(value.d1[0] / vega, 1., 1e-10);
        close(value.d2[0][0] / volga, 1., 1e-10);
    }
}
