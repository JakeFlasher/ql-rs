mod common;
use common::near;
use ql_ad::{Dual, Real};
use ql_fx::*;
fn anchors<T: Real>(convention: FxDeltaConvention, wing: T) -> FxVvAnchors<T> {
    FxVvAnchors::new(
        T::from_f64(1.11),
        T::from_f64((-0.04f64).exp()),
        T::from_f64((-0.015f64).exp()),
        1.,
        [wing, T::from_f64(0.16), T::from_f64(0.15)],
        [convention; 3],
        FxAtmConvention::DeltaNeutral,
    )
    .unwrap()
}
fn opt<T: Real>(up: bool, call: bool) -> FxVvBarrier<T> {
    FxVvBarrier {
        strike: T::from_f64(1.12),
        barrier: T::from_f64(if up { 1.34 } else { 0.92 }),
        direction: if up {
            FxBarrierDirection::Up
        } else {
            FxBarrierDirection::Down
        },
        side: if call {
            FxOptionSide::Call
        } else {
            FxOptionSide::Put
        },
        already_touched: false,
        foreign_notional: 1.,
        external_vanilla: None,
    }
}

#[test]
fn compiled_barrier_pairs_and_independent_anchor_bump() {
    // Exact analytic flat barrier Greeks eliminate QuantLib's ~7.5e-6 1bp forward-FD bias
    // while preserving parity, survival probability, and hedge consistency to machine precision.
    for (conv, up, call, adapt, wanted_out, wanted_in) in [
        (
            FxDeltaConvention::Spot,
            false,
            true,
            false,
            0.07526415259653774,
            0.005582816746130162,
        ),
        (
            FxDeltaConvention::Spot,
            true,
            false,
            false,
            0.06113099462380075,
            0.002325893610069428,
        ),
        (
            FxDeltaConvention::PremiumAdjustedForward,
            false,
            true,
            true,
            0.07077568542658122,
            0.004224314573418778,
        ),
    ] {
        let a = anchors(conv, 0.195);
        let o = FxVvBarrier {
            foreign_notional: 1e6,
            external_vanilla: adapt.then_some(0.075),
            ..opt(up, call)
        };
        let v = price_fx_vv_barrier(&a, o).unwrap();
        near(v.knock_out / 1e6, wanted_out, 1e-5);
        near(v.knock_in / 1e6, wanted_in, 1e-5);
        near((v.knock_in + v.knock_out) / 1e6, v.parity_target, 2e-15);
        near(
            v.survival_probability,
            if up {
                0.7387575137183795
            } else {
                0.7803230340809957
            },
            2e-14,
        );
        let hedge = v.hedge.unwrap();
        near(
            hedge.unbounded_out,
            hedge.flat_out
                + v.survival_probability
                    * (hedge.undamped_correction + v.parity_target - v.smile_vanilla),
            2e-15,
        );
        let j = price_fx_vv_barrier(
            &anchors(conv, Dual::<1>::variable(0.195, 0)),
            FxVvBarrier {
                external_vanilla: adapt.then_some(Dual::from_value(0.075)),
                ..opt(up, call)
            },
        )
        .unwrap();
        let pv = |h| {
            price_fx_vv_barrier(&anchors(conv, 0.195 + h), o)
                .unwrap()
                .knock_out
                / 1e6
        };
        let step = 1e-5;
        near(j.knock_out.d[0], (pv(step) - pv(-step)) / (2. * step), 2e-5);
    }
}

// Condition on the Gaussian terminal log spot and integrate the Brownian
// bridge survival probability: an independent check on the reflection kernel.
fn bridge(up: bool, call: bool, h: f64, k: f64, s: f64, v: f64) -> (f64, f64) {
    let drift = 0.025 - 0.5 * v * v;
    let b = (h / s).ln();
    let at = (b - drift) / v;
    let strike = ((k / s).ln() - drift) / v;
    let mut points = if up { vec![-11., at] } else { vec![at, 11.] };
    if points[0] < strike && strike < points[1] {
        points.push(strike);
        points.sort_by(f64::total_cmp);
    }
    let mut ans = [0.; 2];
    for w in points.windows(2) {
        let n = 2048;
        let step = (w[1] - w[0]) / f64::from(n);
        for i in 0..=n {
            let z = w[0] + step * f64::from(i);
            let x = drift + v * z;
            let p = -(-2. * b * (b - x) / (v * v)).exp_m1();
            let payoff = ((if call { 1. } else { -1. }) * (s * x.exp() - k)).max(0.);
            let weight = (if i == 0 || i == n {
                1.
            } else if i % 2 == 0 {
                2.
            } else {
                4.
            }) * step
                / 3.
                * (-0.5 * z * z).exp()
                / std::f64::consts::TAU.sqrt();
            ans[0] += p * weight;
            ans[1] += p * weight * payoff;
        }
    }
    (ans[0], ans[1] * (-0.04f64).exp())
}

#[test]
fn flat_vols_reduce_to_killed_diffusion_and_hedge_replication() {
    let a = FxVvAnchors::new(
        1.11,
        (-0.04f64).exp(),
        (-0.015f64).exp(),
        1.,
        [0.16; 3],
        [FxDeltaConvention::Forward; 3],
        FxAtmConvention::Forward,
    )
    .unwrap();
    for up in [false, true] {
        for call in [false, true] {
            let o = opt(up, call);
            let v = price_fx_vv_barrier(&a, o).unwrap();
            let (p, price) = bridge(up, call, o.barrier, o.strike, 1.11, 0.16);
            near(v.knock_out, price, 8e-10);
            near(v.survival_probability, p, 8e-10);
            let h = v.hedge.unwrap();
            assert_eq!(h.undamped_correction, 0.);
            let p = |s, v| bridge(up, call, o.barrier, o.strike, s, v).1;
            let dv = 1e-5;
            let ds = 1.11 * 1e-5;
            let vega_c = (p(1.11, 0.16 + dv) - p(1.11, 0.16 - dv)) / (2. * dv);
            let delta = |v| (p(1.11 + ds, v) - p(1.11 - ds, v)) / (2. * ds);
            let vanna_c = (delta(0.16 + dv) - delta(0.16 - dv)) / (2. * dv);
            let volga_c =
                (p(1.11, 0.16 + dv) - 2. * p(1.11, 0.16) + p(1.11, 0.16 - dv)) / (dv * dv);
            for (g, expected) in h.barrier_greeks.into_iter().zip([vega_c, vanna_c, volga_c]) {
                near(g, expected, 2e-5);
            }

            let mut hedged = [0.; 3];
            for (w, k) in h.weights.into_iter().zip(a.strikes()) {
                let d1 = (a.forward() / k).ln() / 0.16 + 0.08;
                let d2 = d1 - 0.16;
                let vg = a.spot() * a.foreign_df() * (-d1 * d1 / 2.).exp()
                    / std::f64::consts::TAU.sqrt();
                for (v, g) in
                    hedged
                        .iter_mut()
                        .zip([vg, -vg * d2 / (a.spot() * 0.16), vg * d1 * d2 / 0.16])
                {
                    *v += w * g;
                }
            }
            for (i, v) in hedged.iter().enumerate() {
                near(*v, h.barrier_greeks[i], 2e-12);
            }
        }
    }
}

#[test]
fn touch_history_and_impossible_terminal_payoffs_dominate_adaptation() {
    let a = anchors(FxDeltaConvention::Spot, 0.195);
    for (barrier, hit, state) in [
        (1.11, false, FxBarrierState::AtOrBeyond),
        (0.92, true, FxBarrierState::PreviouslyHit),
    ] {
        let o = FxVvBarrier {
            barrier,
            already_touched: hit,
            external_vanilla: Some(0.075),
            ..opt(false, true)
        };
        let v = price_fx_vv_barrier(&a, o).unwrap();
        assert_eq!(v.state, state);
        assert!(v.hedge.is_none());
        assert_eq!((v.knock_in, v.knock_out), (0.075, 0.));
    }
    for up in [true, false] {
        let o = opt(up, up);
        let base = FxVvBarrier {
            strike: o.barrier,
            ..o
        };
        let target = a.vanilla_price(base.strike, base.side).unwrap() * 1.1;
        let v = price_fx_vv_barrier(
            &a,
            FxVvBarrier {
                external_vanilla: Some(target),
                ..base
            },
        )
        .unwrap();
        let g = v.hedge.unwrap();
        assert!(g.unbounded_out > 0.);
        assert_eq!(g.bound, FxBarrierBound::Unreachable);
        assert_eq!((v.knock_out, v.knock_in), (0., target));
    }
    let flat = FxVvAnchors::new(
        1.11,
        (-0.04f64).exp(),
        (-0.015f64).exp(),
        1.,
        [0.16; 3],
        [FxDeltaConvention::Spot; 3],
        FxAtmConvention::DeltaNeutral,
    )
    .unwrap();
    let upper = price_fx_vv_barrier(
        &flat,
        FxVvBarrier {
            external_vanilla: Some(0.075),
            ..opt(false, true)
        },
    )
    .unwrap();
    let h = upper.hedge.unwrap();
    assert_eq!(h.bound, FxBarrierBound::Vanilla);
    assert!(h.unbounded_out > upper.parity_target);
    let lower = price_fx_vv_barrier(
        &flat,
        FxVvBarrier {
            external_vanilla: Some(0.01),
            ..opt(false, false)
        },
    )
    .unwrap();
    assert_eq!(lower.hedge.unwrap().bound, FxBarrierBound::Zero);
    assert_eq!(lower.knock_out, 0.);
    let k = 1.1f64;
    let tiny =
        FxVvAnchors::from_strikes(1.1, 1., 1., 1., [k.next_down(), k, k.next_up()], [0.15; 3])
            .unwrap();
    assert!(matches!(
        price_fx_vv_barrier(
            &tiny,
            FxVvBarrier {
                strike: k,
                ..opt(true, true)
            }
        ),
        Err(FxVvBarrierError::SingularHedge)
    ));
}

#[test]
fn small_vol_large_image_power_still_has_a_finite_limit() {
    let dd = (-0.05f64).exp();
    let f = 100. / dd;
    let a = FxVvAnchors::from_strikes(
        100.,
        dd,
        1.,
        1.,
        [f * (-0.001f64).exp(), f, f * 0.001f64.exp()],
        [0.001; 3],
    )
    .unwrap();
    let v = price_fx_vv_barrier(
        &a,
        FxVvBarrier {
            strike: f,
            barrier: 115.,
            ..opt(true, true)
        },
    )
    .unwrap();
    near(v.survival_probability, 1., 1e-15);
    near(v.knock_out, v.parity_target, 3e-13);
}

#[test]
fn vv_barrier_rolls_back_arena_tape_on_err() {
    use ql_ad::{Real, TapeScope, TapeVar};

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
    let res = price_fx_vv_barrier(
        &tiny,
        FxVvBarrier {
            strike: k_mid,
            barrier: TapeVar::from_f64(1.25),
            direction: FxBarrierDirection::Up,
            side: FxOptionSide::Call,
            already_touched: false,
            foreign_notional: 1.0,
            external_vanilla: None,
        },
    );
    assert!(matches!(res, Err(FxVvBarrierError::SingularHedge)));
    assert_eq!(TapeScope::with_active(|t| t.len()), before);
    drop(guard.stop());
}

#[test]
fn vv_barrier_exact_jet_ad_dual_dual2_tape_and_near_barrier_stability() {
    use ql_ad::{Dual2, TapeScope, TapeVar};

    let make_anchors = |s: f64, v_atm: f64, v_put: f64| {
        FxVvAnchors::new(
            s,
            (-0.04_f64).exp(),
            (-0.015_f64).exp(),
            1.0,
            [v_put, v_atm, 0.15],
            [FxDeltaConvention::Spot; 3],
            FxAtmConvention::DeltaNeutral,
        )
        .unwrap()
    };
    let o_f64 = opt::<f64>(false, true);
    let eval_f64 = |s: f64, v_atm: f64, v_put: f64| {
        price_fx_vv_barrier(&make_anchors(s, v_atm, v_put), o_f64)
            .unwrap()
            .knock_out
    };

    // Dual<3> first derivatives match central FD accurately.
    let a_d1 = FxVvAnchors::new(
        Dual::<3>::variable(1.11, 0),
        Dual::from_value((-0.04_f64).exp()),
        Dual::from_value((-0.015_f64).exp()),
        1.0,
        [
            Dual::variable(0.195, 2),
            Dual::variable(0.16, 1),
            Dual::from_value(0.15),
        ],
        [FxDeltaConvention::Spot; 3],
        FxAtmConvention::DeltaNeutral,
    )
    .unwrap();
    let v_d1 = price_fx_vv_barrier(&a_d1, opt(false, true)).unwrap();

    // Dual2<2> first AND second derivatives in (spot, atm_vol) have no FD stencil corruption.
    let a_d2 = FxVvAnchors::new(
        Dual2::<2>::variable(1.11, 0),
        Dual2::from_value((-0.04_f64).exp()),
        Dual2::from_value((-0.015_f64).exp()),
        1.0,
        [
            Dual2::from_value(0.195),
            Dual2::variable(0.16, 1),
            Dual2::from_value(0.15),
        ],
        [FxDeltaConvention::Spot; 3],
        FxAtmConvention::DeltaNeutral,
    )
    .unwrap();
    let v_d2 = price_fx_vv_barrier(&a_d2, opt(false, true)).unwrap();

    // ArenaTape reverse mode matches Dual<3> to machine precision.
    let guard = TapeScope::guard();
    let (s_tv, va_tv, vp_tv) =
        TapeScope::with_active(|t| (t.input(1.11), t.input(0.16), t.input(0.195)));
    let a_tv = FxVvAnchors::new(
        s_tv,
        TapeVar::from_f64((-0.04_f64).exp()),
        TapeVar::from_f64((-0.015_f64).exp()),
        1.0,
        [vp_tv, va_tv, TapeVar::from_f64(0.15)],
        [FxDeltaConvention::Spot; 3],
        FxAtmConvention::DeltaNeutral,
    )
    .unwrap();
    let v_tv = price_fx_vv_barrier(&a_tv, opt(false, true)).unwrap();
    let tape = guard.stop().expect("active tape");
    let grad = tape.gradient_from(v_tv.knock_out);

    let p0 = eval_f64(1.11, 0.16, 0.195);
    near(v_d1.knock_out.val, p0, 1e-15);
    near(v_d2.knock_out.val, p0, 1e-15);
    near(v_tv.knock_out.val(), p0, 1e-15);
    near(v_d1.knock_out.d[0], v_d2.knock_out.d1[0], 1e-13);
    near(v_d1.knock_out.d[1], v_d2.knock_out.d1[1], 1e-13);
    near(grad.gradient(s_tv), v_d1.knock_out.d[0], 1e-12);
    near(grad.gradient(va_tv), v_d1.knock_out.d[1], 1e-12);
    near(grad.gradient(vp_tv), v_d1.knock_out.d[2], 1e-12);

    // Check first and second derivatives against central FD of exact pricer.
    let hs = 1e-5;
    let hv = 1e-5;
    let fd_s = (eval_f64(1.11 + hs, 0.16, 0.195) - eval_f64(1.11 - hs, 0.16, 0.195)) / (2.0 * hs);
    let fd_va = (eval_f64(1.11, 0.16 + hv, 0.195) - eval_f64(1.11, 0.16 - hv, 0.195)) / (2.0 * hv);
    let fd_vp = (eval_f64(1.11, 0.16, 0.195 + hv) - eval_f64(1.11, 0.16, 0.195 - hv)) / (2.0 * hv);
    let fd_ss = (eval_f64(1.11 + hs, 0.16, 0.195) - 2.0 * p0 + eval_f64(1.11 - hs, 0.16, 0.195))
        / (hs * hs);
    let fd_vv = (eval_f64(1.11, 0.16 + hv, 0.195) - 2.0 * p0 + eval_f64(1.11, 0.16 - hv, 0.195))
        / (hv * hv);
    let fd_sv = (eval_f64(1.11 + hs, 0.16 + hv, 0.195)
        - eval_f64(1.11 + hs, 0.16 - hv, 0.195)
        - eval_f64(1.11 - hs, 0.16 + hv, 0.195)
        + eval_f64(1.11 - hs, 0.16 - hv, 0.195))
        / (4.0 * hs * hv);
    near(v_d1.knock_out.d[0], fd_s, 1e-8);
    near(v_d1.knock_out.d[1], fd_va, 1e-8);
    near(v_d1.knock_out.d[2], fd_vp, 1e-8);
    near(v_d2.knock_out.d2[0][0], fd_ss, 1e-5);
    near(v_d2.knock_out.d2[1][1], fd_vv, 1e-5);
    near(v_d2.knock_out.d2[0][1], fd_sv, 1e-5);

    // Near-barrier spot (within 2e-5 of barrier, well inside the old 1e-4 FD bump):
    // exact jet stays strictly inside the live region with accurate spot sensitivity.
    fn near_opt<T: Real>(s_t: T, near_bar: f64) -> FxVvBarrierValue<T> {
        price_fx_vv_barrier(
            &FxVvAnchors::new(
                s_t,
                T::from_f64((-0.04_f64).exp()),
                T::from_f64((-0.015_f64).exp()),
                1.0,
                [T::from_f64(0.195), T::from_f64(0.16), T::from_f64(0.15)],
                [FxDeltaConvention::Spot; 3],
                FxAtmConvention::DeltaNeutral,
            )
            .unwrap(),
            FxVvBarrier {
                strike: T::from_f64(1.05),
                barrier: T::from_f64(near_bar),
                direction: FxBarrierDirection::Up,
                side: FxOptionSide::Put,
                already_touched: false,
                foreign_notional: 1.0,
                external_vanilla: None,
            },
        )
        .unwrap()
    }
    let near_bar = 1.11 * (1.0 + 2e-5);
    let nb_ad = near_opt(Dual::<1>::variable(1.11, 0), near_bar);
    let h_nb = 1e-7;
    let nb_fd = (near_opt(1.11 + h_nb, near_bar).knock_out
        - near_opt(1.11 - h_nb, near_bar).knock_out)
        / (2.0 * h_nb);
    assert!(nb_ad.knock_out.val.is_finite() && nb_ad.knock_out.d[0].is_finite());
    near(nb_ad.knock_out.d[0], nb_fd, 1e-5);
}

#[test]
fn remote_single_barrier_preserves_both_the_knock_in_and_external_target_delta() {
    let c = Dual::<1>::from_value;
    let a = FxVvAnchors::from_strikes(
        c(1.),
        c(1.),
        c(1.),
        1.,
        [0.92, 1., 1.08].map(c),
        [c(0.1); 3],
    )
    .unwrap();
    for up in [false, true] {
        let eta = if up { 1. } else { -1. };
        let barrier = f64::exp(eta);
        // Reflection under the domestic measure. The endpoint and its image
        // both contribute to the first-touch probability by expiry.
        let touch = (-10. - eta * 0.05).norm_cdf() + (-eta).exp() * (-10. + eta * 0.05).norm_cdf();
        for call in [true, false] {
            let target = a
                .vanilla_price(
                    c(1.),
                    if call {
                        FxOptionSide::Call
                    } else {
                        FxOptionSide::Put
                    },
                )
                .unwrap()
                .val;
            let value = price_fx_vv_barrier(
                &a,
                FxVvBarrier {
                    strike: c(1.),
                    barrier: c(barrier),
                    external_vanilla: Some(Dual::variable(target, 0)),
                    ..opt(up, call)
                },
            )
            .unwrap();
            // Discounted asset and strike image moments, computed at 95 digits.
            let expected = if up == call {
                1.586321570543987e-23
            } else {
                1.368309454841589e-91
            };
            near(value.knock_in.val / expected, 1., 5e-11);
            near(value.knock_in.d[0] / touch, 1., 2e-12);
            near(value.knock_out.val + value.knock_in.val, target, 1e-15);
        }
    }
}
