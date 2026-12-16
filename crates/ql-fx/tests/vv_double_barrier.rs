mod common;
use common::near as close;
use ql_ad::{Dual, Real};
use ql_fx::{
    FxAtmConvention as Atm, FxBarrierDirection, FxBarrierState, FxDeltaConvention as Delta,
    FxOptionSide as Side, FxVvAnchors, FxVvBarrier, FxVvBarrierValue, FxVvDoubleBarrier,
    price_fx_vv_barrier, price_fx_vv_double_barrier,
};
const BASE: [f64; 6] = [1.11, 0.047, 0.009, 0.195, 0.16, 0.15];
fn anchors<T: Real>(m: [T; 6]) -> FxVvAnchors<T> {
    let (s, rd, rf) = (m[0], m[1], m[2]);
    FxVvAnchors::new(
        s,
        (-rd).exp(),
        (-rf).exp(),
        1.,
        [m[3], m[4], m[5]],
        [Delta::Spot; 3],
        Atm::DeltaNeutral,
    )
    .unwrap()
}
fn option<T: Real>(
    lower: f64,
    upper: f64,
    strike: f64,
    side: Side,
    external: Option<T>,
) -> FxVvDoubleBarrier<T> {
    FxVvDoubleBarrier {
        strike: T::from_f64(strike),
        lower: T::from_f64(lower),
        upper: T::from_f64(upper),
        side,
        already_touched: false,
        foreign_notional: 1.,
        external_vanilla: external,
    }
}
#[test]
fn joint_survival_and_correctly_discounted_vv_reprice_the_two_wall_corrections() {
    // Independent absorbing-density integration + frozen-strike 3-Greek system. Regular cases
    // also verified by a private QuantLib counterfactual repairing only the VV reference vanilla.
    #[rustfmt::skip]
 let cases=[
    (0, 0, false, false, [0.012454696389301474, 0.04603186163685861, 0.05848655802616008, 0.5163594004627466, 0.01845349033432319]),
    (0, 0, false, true, [0.024885624857737938, 0.06507786830510714, 0.08996349316284508, 0.5163594004627466, 0.019112791684256246]),
    (0, 0, true, false, [0.020981567386489805, 0.05401843261351019, 0.05848655802616008, 0.5163594004627466, 0.01845349033432319]),
    (0, 0, true, true, [0.017159084499342846, 0.05784091550065715, 0.08996349316284508, 0.5163594004627466, 0.019112791684256246]),
    (0, 1, false, true, [0.025068967020336612, 0.06497579569579975, 0.09004476271613637, 0.5163594004627466, 0.019112791684256246]),
    (0, 2, false, true, [0.024892784806800974, 0.065244436951057, 0.09013722175785797, 0.5162586497609628, 0.019115756129635866]),
    (0, 3, false, true, [0.024934559728389233, 0.06571114077002704, 0.09064570049841628, 0.5159816266411009, 0.019152493607400414]),
    (0, 4, false, true, [0.024821569983242506, 0.06437798024657816, 0.08919955022982066, 0.5167225276514203, 0.019053409375374898]),
    (1, 0, false, false, [0.026845546770023248, 0.0684318549436423, 0.09527740171366555, 0.5016786231986644, 0.024391138789826697]),
    (1, 0, false, true, [0.01689117542560237, 0.02745801338774546, 0.04434918881334783, 0.5016786231986644, 0.01411625968912532]),
    (1, 0, true, false, [0.016672807796265274, 0.05832719220373472, 0.09527740171366555, 0.5016786231986644, 0.024391138789826697]),
    (1, 0, true, true, [0.03226803218164425, 0.04273196781835575, 0.04434918881334783, 0.5016786231986644, 0.01411625968912532]),
    (2, 0, false, false, [0.01895905135165561, 0.05407042119999565, 0.07302947255165126, 0.5196867050665641, 0.021367724690810618]),
    (2, 0, false, true, [0.021390548037580382, 0.04209805053816722, 0.0634885985757476, 0.5196867050665641, 0.016548941832310586]),
    (2, 0, true, false, [0.019983108268531186, 0.055016891731468814, 0.07302947255165126, 0.5196867050665641, 0.021367724690810618]),
    (2, 0, true, true, [0.027372870314448666, 0.04762712968555133, 0.0634885985757476, 0.5196867050665641, 0.016548941832310586]),
 ];
    for (r, b, adapt, call, p) in cases {
        let mut m = BASE;
        if r == 1 {
            m[1] = 0.009;
            m[2] = 0.047;
        } else if r == 2 {
            m[2] = 0.047;
        }
        match b {
            1 => m[3] += 0.001,
            2 => m[0] += 0.00025,
            3 => m[1] += 0.001,
            4 => m[2] += 0.001,
            _ => {}
        }
        let mut o = option(
            0.92,
            1.34,
            1.12,
            if call { Side::Call } else { Side::Put },
            adapt.then_some(0.075),
        );
        o.foreign_notional = 1e6;
        let v = price_fx_vv_double_barrier(&anchors(m), o).unwrap();
        let hedge = v.hedge.unwrap();
        close(v.knock_out / 1e6, p[0], 2e-9);
        close(v.knock_in / 1e6, p[1], 2e-9);
        close(v.smile_vanilla, p[2], 5e-12);
        close(v.survival_probability, p[3], 2e-12);
        close(hedge.flat_out, p[4], 3e-12);
        close(v.knock_out + v.knock_in, 1e6 * v.parity_target, 1e-9);
    }
}

#[test]
fn approaching_either_wall_uses_only_live_hedge_observations() {
    // Max error of the numerical hedge, not of the (separately tested) survival kernel.
    #[rustfmt::skip]
 let cases=[
    (1.10998, 1.45, 1.12, [1.0490018894219578e-05, 5.184631501364844e-05, -0.00018458668539991706, -9.311731000986589, 0.0036699619451282975]),
    (0.75, 1.11002, 1.105, [3.5868113073534163e-11, 6.721738153759296e-05, -1.0315642255140824e-09, 5.214102080815078e-05, 2.476815928004162e-08]),
 ];
    for (l, h, k, p) in cases {
        let v =
            price_fx_vv_double_barrier(&anchors(BASE), option(l, h, k, Side::Call, None)).unwrap();
        let g = v.hedge.unwrap().barrier_greeks;
        close(v.knock_out, p[0], 2e-10);
        close(v.survival_probability, p[1], 1e-12);
        for i in 0..3 {
            close(g[i], p[i + 2], 2e-6);
        }
    }
    for switch in [0.92 / (1. - 1e-4_f64), 1.34 / (1. + 1e-4_f64)] {
        let eval = |s| {
            let mut m = BASE;
            m[0] = s;
            price_fx_vv_double_barrier(&anchors(m), option(0.92, 1.34, 1.12, Side::Call, None))
                .unwrap()
        };
        let a = eval(switch.next_down());
        let b = eval(switch.next_up());
        close(a.knock_out, b.knock_out, 1e-9);
        assert!(a.knock_out > 0. && b.knock_out > 0.);
    }
}
#[test]
fn prior_touch_impossible_payoff_and_flat_distant_wall_are_distinct() {
    let regular = anchors(BASE);
    for (k, side) in [(1.4, Side::Call), (0.88, Side::Put)] {
        let v =
            price_fx_vv_double_barrier(&regular, option(0.92, 1.34, k, side, Some(0.075))).unwrap();
        assert_eq!(
            (v.state, v.knock_out, v.knock_in),
            (FxBarrierState::Live, 0., 0.075)
        );
        assert!(v.survival_probability > 0. && v.hedge.is_none());
    }
    let mut hit = option(0.92, 1.34, 1.12, Side::Call, None);
    hit.already_touched = true;
    let h = price_fx_vv_double_barrier(&regular, hit).unwrap();
    assert_eq!(
        (h.state, h.knock_out, h.survival_probability),
        (FxBarrierState::PreviouslyHit, 0., 0.)
    );
    assert_eq!(h.knock_in, h.smile_vanilla);
    for wall in [0.92, 1.34] {
        let mut m = BASE;
        m[0] = wall;
        let h = price_fx_vv_double_barrier(&anchors(m), option(0.92, 1.34, 1.12, Side::Call, None))
            .unwrap();
        assert_eq!(h.state, FxBarrierState::AtOrBeyond);
        assert_eq!(h.knock_out, 0.);
    }
    let flat = anchors([1.11, 0.047, 0.009, 0.16, 0.16, 0.16]);
    let two =
        price_fx_vv_double_barrier(&flat, option(0.16, 1.34, 1.12, Side::Call, None)).unwrap();
    let one = price_fx_vv_barrier(
        &flat,
        FxVvBarrier {
            barrier: 1.34,
            strike: 1.12,
            direction: FxBarrierDirection::Up,
            side: Side::Call,
            already_touched: false,
            external_vanilla: None,
            foreign_notional: 1.,
        },
    )
    .unwrap();
    close(two.survival_probability, one.survival_probability, 2e-12);
    close(two.knock_out, one.knock_out, 2e-12);
    close(two.knock_out, two.hedge.unwrap().flat_out, 1e-14);
}
#[test]
fn live_quote_risk_rebuilds_the_pillars_and_adaptation_is_joint_survival_weighted() {
    let t = |m: [f64; 6]| {
        price_fx_vv_double_barrier(
            &anchors(m),
            option(0.92, 1.34, 1.12, Side::Call, Some(0.075)),
        )
        .unwrap()
        .knock_out
    };
    let m: [Dual<7>; 6] = std::array::from_fn(|i| Dual::variable(BASE[i], i));
    let v: FxVvBarrierValue<Dual<7>> = price_fx_vv_double_barrier(
        &anchors(m),
        option(0.92, 1.34, 1.12, Side::Call, Some(Dual::variable(0.075, 6))),
    )
    .unwrap();
    for i in 0..6 {
        let mut a = BASE;
        let mut b = BASE;
        let h = 1e-4;
        a[i] += h;
        b[i] -= h;
        let bump = (t(a) - t(b)) / (2. * h);
        close(v.knock_out.d[i], bump, 4e-5);
    }
    close(v.knock_out.d[6], v.survival_probability.val, 1e-12);
    close(v.knock_in.d[6], 1. - v.survival_probability.val, 1e-12);
    assert!((v.survival_probability.val - 0.572286552033).abs() > 0.05); // product of two one-wall survivals
}

#[test]
fn vv_double_barrier_rolls_back_arena_tape_on_err() {
    use ql_ad::{Real, TapeScope, TapeVar};
    use ql_fx::FxOptionSide;

    let guard = TapeScope::guard();
    let (s, k_lo, k_mid, k_hi, vol) = TapeScope::with_active(|t| {
        let k = 1.1_f64;
        (
            t.input(1.1),
            t.input(k.next_down()),
            t.input(k),
            t.input(k.next_up()),
            t.input(0.15),
        )
    });
    let tiny = FxVvAnchors::from_strikes(
        s,
        TapeVar::one(),
        TapeVar::one(),
        1.0,
        [k_lo, k_mid, k_hi],
        [vol; 3],
    )
    .unwrap();
    let before = TapeScope::with_active(|t| t.len());
    let res = price_fx_vv_double_barrier(
        &tiny,
        FxVvDoubleBarrier {
            strike: k_mid,
            lower: TapeVar::from_f64(0.95),
            upper: TapeVar::from_f64(1.25),
            side: FxOptionSide::Call,
            already_touched: false,
            foreign_notional: 1.0,
            external_vanilla: None,
        },
    );
    assert!(res.is_err());
    assert_eq!(TapeScope::with_active(|t| t.len()), before);
    drop(guard.stop());
}
