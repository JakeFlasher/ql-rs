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
        // Exact analytic 2D jet flat barrier Greeks eliminate the ~7.4e-5 10bp forward-FD
        // vega bias in the legacy QuantLib reference while keeping parity and flat terms exact.
        close(v.knock_out / 1e6, p[0], 1e-4);
        close(v.knock_in / 1e6, p[1], 1e-4);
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
        close(v.knock_out, p[0], 1e-8);
        close(v.survival_probability, p[1], 1e-12);
        // Verify exact analytic jet (vega, vanna, volga) directly against tight central FD
        // of the flat double-barrier pricer (staying strictly inside the live corridor).
        let flat = |s: f64, vol: f64| {
            ql_fx::FxDoubleBarrier {
                side: Side::Call,
                spot: s,
                strike: k,
                lower: l,
                upper: h,
                time: 1.0,
                domestic_df: (-BASE[1]).exp(),
                foreign_df: (-BASE[2]).exp(),
                volatility: vol,
                previously_touched: false,
            }
            .price()
            .unwrap()
            .knock_out
        };
        let s0 = BASE[0];
        let v0 = BASE[4];
        let ds = 0.25 * (s0 - l).min(h - s0).min(1e-6);
        let dv = 1e-5;
        let vega_fd = (flat(s0, v0 + dv) - flat(s0, v0 - dv)) / (2.0 * dv);
        let vanna_fd = (flat(s0 + ds, v0 + dv) - flat(s0 + ds, v0 - dv) - flat(s0 - ds, v0 + dv)
            + flat(s0 - ds, v0 - dv))
            / (4.0 * ds * dv);
        let volga_fd = (flat(s0, v0 + dv) - 2.0 * flat(s0, v0) + flat(s0, v0 - dv)) / (dv * dv);
        close(g[0], vega_fd, 1e-6 * vega_fd.abs().max(1.0));
        close(g[1], vanna_fd, 1e-4 * vanna_fd.abs().max(1.0));
        close(g[2], volga_fd, 1e-4 * volga_fd.abs().max(1.0));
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

#[test]
fn nested_vv_spot_risk_keeps_the_flat_barrier_curvature() {
    use ql_ad::Jet1;
    fn price<T: Real>(spot: T) -> [T; 2] {
        let mut m = BASE.map(T::from_f64);
        m[0] = spot;
        let option = option(0.92, 1.34, 1.12, Side::Call, None);
        let v = price_fx_vv_double_barrier(&anchors(m), option).unwrap();
        [v.survival_probability, v.knock_out]
    }
    let x = BASE[0];
    let jets = price(Jet1::<Dual<1>>::variable(Dual::variable(x, 0)));
    let h = 1e-4;
    let [lo, mid, hi] = [x - h, x, x + h].map(price);
    for (i, jet) in jets.iter().enumerate() {
        close(jet.dv.d[0], (hi[i] - 2. * mid[i] + lo[i]) / (h * h), 2e-6);
    }
}

#[test]
fn vv_double_barrier_exact_jet_dual2_hessian_tape_and_node_reduction() {
    use ql_ad::{Dual2, Real, TapeScope, TapeVar};
    use ql_fx::FxDoubleBarrier;

    // 1. Flat double-barrier jet Greeks match central FD of FxDoubleBarrier::price().
    let a0 = anchors(BASE);
    let o0 = option(0.92, 1.34, 1.12, Side::Call, None);
    let res0 = price_fx_vv_double_barrier(&a0, o0).unwrap();
    let g = res0.hedge.unwrap().barrier_greeks;
    let flat = |s: f64, vol: f64| {
        FxDoubleBarrier {
            side: Side::Call,
            spot: s,
            strike: 1.12,
            lower: 0.92,
            upper: 1.34,
            time: 1.0,
            domestic_df: (-BASE[1]).exp(),
            foreign_df: (-BASE[2]).exp(),
            volatility: vol,
            previously_touched: false,
        }
        .price()
        .unwrap()
        .knock_out
    };
    let s0 = BASE[0];
    let v0 = BASE[4];
    let ds = 1e-5;
    let dv = 1e-5;
    let vega_fd = (flat(s0, v0 + dv) - flat(s0, v0 - dv)) / (2.0 * dv);
    let vanna_fd = (flat(s0 + ds, v0 + dv) - flat(s0 + ds, v0 - dv) - flat(s0 - ds, v0 + dv)
        + flat(s0 - ds, v0 - dv))
        / (4.0 * ds * dv);
    let volga_fd = (flat(s0, v0 + dv) - 2.0 * flat(s0, v0) + flat(s0, v0 - dv)) / (dv * dv);
    close(g[0], vega_fd, 1e-8);
    close(g[1], vanna_fd, 1e-6);
    close(g[2], volga_fd, 1e-6);

    // 2. Dual2<2> first and second derivatives in (spot, atm_vol) match central FD
    //    without FD-stencil corruption of the Hessian.
    let eval_sv = |s: f64, v_atm: f64| {
        let mut m = BASE;
        m[0] = s;
        m[4] = v_atm;
        price_fx_vv_double_barrier(&anchors(m), o0)
            .unwrap()
            .knock_out
    };
    let m_d2 = [
        Dual2::<2>::variable(BASE[0], 0),
        Dual2::from_value(BASE[1]),
        Dual2::from_value(BASE[2]),
        Dual2::from_value(BASE[3]),
        Dual2::variable(BASE[4], 1),
        Dual2::from_value(BASE[5]),
    ];
    let res_d2 =
        price_fx_vv_double_barrier(&anchors(m_d2), option(0.92, 1.34, 1.12, Side::Call, None))
            .unwrap();
    let p0 = eval_sv(s0, v0);
    let h1 = 1e-5;
    let hs = 1e-4;
    let hv = 1e-4;
    let fd_s = (eval_sv(s0 + h1, v0) - eval_sv(s0 - h1, v0)) / (2.0 * h1);
    let fd_v = (eval_sv(s0, v0 + h1) - eval_sv(s0, v0 - h1)) / (2.0 * h1);
    let fd_ss = (eval_sv(s0 + hs, v0) - 2.0 * p0 + eval_sv(s0 - hs, v0)) / (hs * hs);
    let fd_vv = (eval_sv(s0, v0 + hv) - 2.0 * p0 + eval_sv(s0, v0 - hv)) / (hv * hv);
    let fd_sv = (eval_sv(s0 + hs, v0 + hv) - eval_sv(s0 + hs, v0 - hv) - eval_sv(s0 - hs, v0 + hv)
        + eval_sv(s0 - hs, v0 - hv))
        / (4.0 * hs * hv);
    close(res_d2.knock_out.val, p0, 1e-14);
    close(res_d2.knock_out.d1[0], fd_s, 1e-7);
    close(res_d2.knock_out.d1[1], fd_v, 1e-7);
    close(res_d2.knock_out.d2[0][0], fd_ss, 2e-4);
    close(res_d2.knock_out.d2[1][1], fd_vv, 2e-4);
    close(res_d2.knock_out.d2[0][1], fd_sv, 2e-4);

    // 3. ArenaTape reverse mode matches Dual2 first derivatives and avoids 7x flat evals.
    let guard = TapeScope::guard();
    let (s_tv, v_tv) = TapeScope::with_active(|t| (t.input(BASE[0]), t.input(BASE[4])));
    let m_tv = [
        s_tv,
        TapeVar::from_f64(BASE[1]),
        TapeVar::from_f64(BASE[2]),
        TapeVar::from_f64(BASE[3]),
        v_tv,
        TapeVar::from_f64(BASE[5]),
    ];
    let a_tv = anchors(m_tv);
    let before_vv = TapeScope::with_active(|t| t.len());
    let res_tv =
        price_fx_vv_double_barrier(&a_tv, option(0.92, 1.34, 1.12, Side::Call, None)).unwrap();
    let vv_nodes = TapeScope::with_active(|t| t.len()) - before_vv;
    let tape = guard.stop().expect("active tape");
    let grad = tape.gradient_from(res_tv.knock_out);
    close(grad.gradient(s_tv), res_d2.knock_out.d1[0], 1e-11);
    close(grad.gradient(v_tv), res_d2.knock_out.d1[1], 1e-11);

    // Compare against 7 independent flat double-barrier tape evaluations (the legacy FD stencil).
    let guard_flat = TapeScope::guard();
    let (sf_tv, vf_tv) = TapeScope::with_active(|t| (t.input(BASE[0]), t.input(BASE[4])));
    let before_flat = TapeScope::with_active(|t| t.len());
    let _ = FxDoubleBarrier {
        side: Side::Call,
        spot: sf_tv,
        strike: TapeVar::from_f64(1.12),
        lower: TapeVar::from_f64(0.92),
        upper: TapeVar::from_f64(1.34),
        time: 1.0,
        domestic_df: TapeVar::from_f64((-BASE[1]).exp()),
        foreign_df: TapeVar::from_f64((-BASE[2]).exp()),
        volatility: vf_tv,
        previously_touched: false,
    }
    .price()
    .unwrap();
    let one_flat_nodes = TapeScope::with_active(|t| t.len()) - before_flat;
    drop(guard_flat.stop());
    assert!(
        vv_nodes < 5 * one_flat_nodes,
        "analytic jet tape ({vv_nodes} nodes) should be far smaller than 7 flat evals ({})",
        7 * one_flat_nodes
    );
}

#[test]
fn flat_double_barrier_retains_the_remote_knock_in_and_external_touch_delta() {
    use ql_fx::FxDoubleBarrier;
    let a = FxVvAnchors::from_strikes(1., 1., 1., 1., [0.95, 1., 1.05], [0.1; 3]).unwrap();
    let flat = FxDoubleBarrier {
        side: Side::Call,
        spot: 1.,
        strike: 1.,
        lower: 0.25,
        upper: 3.,
        time: 1.,
        domestic_df: 1.,
        foreign_df: 1.,
        volatility: 0.1,
        previously_touched: false,
    }
    .price()
    .unwrap();
    let value = price_fx_vv_double_barrier(&a, option(0.25, 3., 1., Side::Call, None)).unwrap();
    assert!(flat.knock_in > 0. && flat.touch_cash > 0.);
    close(value.knock_in / flat.knock_in, 1., 1e-11);
    type J = Dual<1>;
    let v = J::from_value;
    let a = FxVvAnchors::from_strikes(
        v(1.),
        v(1.),
        v(1.),
        1.,
        [0.95, 1., 1.05].map(v),
        [v(0.1); 3],
    )
    .unwrap();
    let value = price_fx_vv_double_barrier(
        &a,
        option(0.25, 3., 1., Side::Call, Some(J::variable(flat.vanilla, 0))),
    )
    .unwrap();
    close(value.knock_in.d[0] / flat.touch_cash, 1., 1e-11);
}

#[test]
fn both_vv_barrier_hedges_are_invariant_to_currency_units_including_outer_hessians() {
    type J = ql_ad::Dual2<2>;
    let c = J::from_value;
    let evaluate = |unit: f64, double: bool| {
        let smile = FxVvAnchors::from_strikes(
            J::variable(1.11, 0) * unit,
            c((-0.04_f64).exp()),
            c((-0.015_f64).exp()),
            1.,
            [0.95, 1.14, 1.31].map(|k| c(k * unit)),
            [c(0.195), J::variable(0.16, 1), c(0.15)],
        )
        .unwrap();
        let k = c(1.12 * unit);
        let h = c(1.34 * unit);
        let value = if double {
            price_fx_vv_double_barrier(
                &smile,
                FxVvDoubleBarrier {
                    strike: k,
                    lower: c(0.92 * unit),
                    upper: h,
                    side: Side::Put,
                    already_touched: false,
                    foreign_notional: 1.,
                    external_vanilla: None,
                },
            )
            .unwrap()
        } else {
            price_fx_vv_barrier(
                &smile,
                FxVvBarrier {
                    strike: k,
                    barrier: h,
                    direction: FxBarrierDirection::Up,
                    side: Side::Put,
                    already_touched: false,
                    foreign_notional: 1.,
                    external_vanilla: None,
                },
            )
            .unwrap()
        };
        let hedge = value.hedge.unwrap();
        let [vega, vanna, volga] = hedge.barrier_greeks;
        [
            value.knock_out / unit,
            value.knock_in / unit,
            vega / unit,
            vanna,
            volga / unit,
            hedge.weights[0],
            hedge.weights[1],
            hedge.weights[2],
        ]
    };
    for double in [false, true] {
        let base = evaluate(1., double);
        for unit in [1e-230, 1e-60, 1e190] {
            for (actual, expected) in evaluate(unit, double).into_iter().zip(base) {
                let check = |x: f64, y: f64| close(x, y, 1e-10 * (1. + y.abs()));
                check(actual.val, expected.val);
                for i in 0..2 {
                    check(actual.d1[i], expected.d1[i]);
                    for j in 0..2 {
                        check(actual.d2[i][j], expected.d2[i][j]);
                    }
                }
            }
        }
    }
}
