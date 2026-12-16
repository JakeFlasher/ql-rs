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
