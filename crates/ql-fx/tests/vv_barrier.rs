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
    // Pinned QuantLib strike-vol roundtrip has a small vanilla repricing residual.
    // Knock-in/out add exactly to the chosen premium, not always to its VanillaPrice inspector.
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
        near(v.knock_out / 1e6, wanted_out, 2e-7);
        near(v.knock_in / 1e6, wanted_in, 2e-7);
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
            let dv = 0.0001;
            let ds = 1.11 * 0.0001;
            let vega = |v| (p(1.11, v + dv) - p(1.11, v)) / dv;
            let delta = |v| (p(1.11 + ds, v) - p(1.11 - ds, v)) / (2. * ds);
            for (g, expected) in h.barrier_greeks.into_iter().zip([
                vega(0.16),
                (delta(0.16 + dv) - delta(0.16)) / dv,
                (vega(0.16 + dv) - vega(0.16)) / dv,
            ]) {
                near(g, expected, 4e-6);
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
