mod common;
use common::near;
use ql_ad::{Dual, Dual2, Real};
use ql_fx::{
    FxDoubleBarrier, FxDoubleBarrierError,
    FxOptionSide::{Call, Put},
};
fn regular() -> FxDoubleBarrier {
    FxDoubleBarrier {
        side: Call,
        spot: 1.11,
        strike: 1.12,
        lower: 0.92,
        upper: 1.34,
        time: 1.,
        domestic_df: (-0.047f64).exp(),
        foreign_df: (-0.009f64).exp(),
        volatility: 0.16,
        previously_touched: false,
    }
}
fn relative(x: f64, y: f64, t: f64) {
    near(x / y, 1., t);
}

#[test]
fn touched_option_preserves_a_representable_prepaid_forward() {
    let v = FxDoubleBarrier {
        spot: 1e-200,
        domestic_df: 1e-200,
        foreign_df: 1e200,
        previously_touched: true,
        ..regular()
    }
    .price()
    .unwrap();
    near(v.knock_out, 0., 0.);
    near(v.knock_in, 1., 5e-16);
}

#[test]
fn two_wall_terminal_vanilla_and_cash_match_compiled_quantlib_and_analytic_greeks() {
    let p = regular();
    let kind = p.price().unwrap();
    near(kind.knock_out, 0.01911279168425641, 1e-14);
    near(kind.survival_probability, 0.5163594004627466, 1e-14);
    near(kind.no_touch_cash, 0.49265199660882625, 1e-14);
    near(kind.knock_out + kind.knock_in, kind.vanilla, 2e-16);
    near(kind.touch_cash + kind.no_touch_cash, p.domestic_df, 2e-16);
    // The two single-wall survival probabilities multiply to .57228655, not .51636.
    near(
        FxDoubleBarrier { side: Put, ..p }
            .price()
            .unwrap()
            .knock_out,
        0.01845349033432359,
        1e-14,
    );
    type J = Dual2<2>;
    let c = J::from_value;
    let o = FxDoubleBarrier {
        side: Call,
        spot: J::variable(p.spot, 0),
        strike: c(p.strike),
        lower: c(p.lower),
        upper: c(p.upper),
        time: p.time,
        domestic_df: c(p.domestic_df),
        foreign_df: c(p.foreign_df),
        volatility: J::variable(p.volatility, 1),
        previously_touched: false,
    }
    .price()
    .unwrap();
    let carry = FxDoubleBarrier {
        side: Call,
        spot: c(p.spot),
        strike: c(p.strike),
        lower: c(p.lower),
        upper: c(p.upper),
        time: p.time,
        domestic_df: (-J::variable(0.047, 0)).exp(),
        foreign_df: (-J::variable(0.009, 1)).exp(),
        volatility: c(p.volatility),
        previously_touched: false,
    }
    .price()
    .unwrap()
    .knock_out;
    near(carry.d1[0], 0.04001135252358144, 1e-10);
    near(carry.d1[1], -0.05912414420783772, 1e-10);
    near(carry.d2[0][1], 0.577440040900368, 2e-8);
    // 105-digit independent integration of the killed sine-density cash and asset moments.
    for (v, ds, dv, dsv, dvv, dss) in [
        (
            o.knock_out,
            0.011997723474606,
            -0.24244957945395844,
            -0.7998501083531463,
            2.160963098922651,
            -1.119488123210481,
        ),
        (
            o.survival_probability,
            -0.3994390490797081,
            -5.657350577140686,
            10.430487770500992,
            23.753085946128404,
            -28.521998867487262,
        ),
    ] {
        near(v.d1[0], ds, 2e-10);
        near(v.d1[1], dv, 2e-10);
        near(v.d2[0][1], dsv, 3e-8);
        near(v.d2[1][1], dvv, 3e-8);
        near(v.d2[0][0], dss, 3e-8);
    }
}

#[test]
fn rare_tight_survival_and_wide_hit_price_do_not_disappear_in_parity() {
    let p = regular();
    let t = 180. / 365.;
    let tight = FxDoubleBarrier {
        lower: 1.095,
        upper: 1.125,
        time: t,
        domestic_df: (-0.047_f64 * t).exp(),
        foreign_df: (-0.009_f64 * t).exp(),
        ..p
    }
    .price()
    .unwrap();
    relative(tight.survival_probability, 1.1646182301885e-37, 1e-12);
    relative(tight.knock_out, 1.2666128384612e-41, 2e-12);
    let barely = FxDoubleBarrier {
        lower: 1.102,
        upper: 1.118,
        strike: 1.112,
        ..p
    }
    .price()
    .unwrap();
    relative(barely.survival_probability, 1.122619974671005e-264, 2e-12);
    relative(barely.knock_out, 6.897743637703428e-268, 2e-12);
    let t = 28. / 365.;
    let wide = FxDoubleBarrier {
        lower: 0.35,
        upper: 2.4,
        time: t,
        domestic_df: (-0.047_f64 * t).exp(),
        foreign_df: (-0.009_f64 * t).exp(),
        ..p
    }
    .price()
    .unwrap();
    assert_eq!(wide.survival_probability, 1.);
    relative(wide.touch_cash, 1.7376261611487688e-67, 2e-12);
    relative(wide.knock_in, 2.2242404944566546e-67, 2e-12);
    // Near opposite corners and with substantial drift: small terminal payoff interval.
    let corner = FxDoubleBarrier {
        lower: 1.,
        upper: 1.2,
        spot: 1. + 1e-9,
        strike: 1.2 - 1e-7,
        time: 0.25,
        volatility: 0.03,
        domestic_df: (-0.15_f64).exp(),
        foreign_df: 1.,
        ..p
    }
    .price()
    .unwrap();
    relative(corner.knock_out, 6.672934353751367e-25, 1e-10);
}
#[test]
fn boundaries_prior_hits_and_deterministic_paths_are_contractual_states() {
    let p = regular();
    for q in [
        FxDoubleBarrier { spot: p.lower, ..p },
        FxDoubleBarrier { spot: p.upper, ..p },
        FxDoubleBarrier {
            previously_touched: true,
            ..p
        },
    ] {
        let r = q.price().unwrap();
        assert_eq!(r.knock_out, 0.);
        assert_eq!(r.knock_in, r.vanilla);
        assert_eq!(r.touch_cash, p.domestic_df);
        assert_eq!(r.survival_probability, 0.);
    }
    for q in [
        FxDoubleBarrier {
            strike: p.upper,
            ..p
        },
        FxDoubleBarrier {
            strike: p.lower,
            side: Put,
            ..p
        },
    ] {
        let r = q.price().unwrap();
        assert_eq!(r.knock_out, 0.);
        assert!(r.knock_in > 0.);
        assert!(r.survival_probability > 0.);
    }
    let drift = FxDoubleBarrier {
        spot: 100.,
        lower: 80.,
        upper: 125.,
        strike: 100.,
        domestic_df: 0.8,
        foreign_df: 1.,
        volatility: 0.,
        ..p
    };
    let touched = drift.price().unwrap();
    assert_eq!(touched.survival_probability, 0.);
    near(touched.knock_in, 20., 1e-13);
    let lower_carry = FxDoubleBarrier {
        upper: 126.,
        ..drift
    }
    .price()
    .unwrap();
    assert_eq!(lower_carry.survival_probability, 1.);
    near(lower_carry.knock_out, 20., 1e-13);
    let expired = FxDoubleBarrier {
        time: 0.,
        spot: 1.2,
        domestic_df: 1.,
        foreign_df: 1.,
        ..p
    }
    .price()
    .unwrap();
    near(expired.knock_out, 0.08, 1e-15);
    assert_eq!(expired.knock_in, 0.);
    for bad in [
        FxDoubleBarrier {
            lower: p.upper,
            ..p
        },
        FxDoubleBarrier { time: -1., ..p },
        FxDoubleBarrier {
            volatility: f64::NAN,
            ..p
        },
    ] {
        assert_eq!(bad.price(), Err(FxDoubleBarrierError::InvalidTerms));
    }
}

#[test]
fn negative_carry_and_representation_switch_retain_vol_risk() {
    let p = regular();
    let s = (p.upper / p.lower).ln() / 2.;
    let f = |v| {
        FxDoubleBarrier {
            volatility: v,
            domestic_df: (0.05_f64).exp(),
            foreign_df: (-0.08_f64).exp(),
            ..p
        }
        .price()
        .unwrap()
        .knock_out
    };
    let c = Dual::<1>::from_value;
    let val = FxDoubleBarrier {
        side: p.side,
        spot: c(p.spot),
        lower: c(p.lower),
        upper: c(p.upper),
        strike: c(p.strike),
        time: 1.,
        domestic_df: c(0.05_f64.exp()),
        foreign_df: c((-0.08_f64).exp()),
        volatility: Dual::variable(s, 0),
        previously_touched: false,
    }
    .price()
    .unwrap()
    .knock_out;
    let e = 1e-6;
    near((f(s + e) - f(s - e)) / (2. * e), val.d[0], 1e-7);
}

#[test]
fn fx_double_barrier_rolls_back_tape_on_err() {
    use ql_ad::{TapeScope, TapeVar};

    let guard = TapeScope::guard();
    let (s, v) = TapeScope::with_active(|t| (t.input(1.10), t.input(0.0)));
    let before = TapeScope::with_active(|t| t.len());
    let res = FxDoubleBarrier {
        side: Call,
        spot: s,
        strike: TapeVar::from_f64(1.10),
        lower: TapeVar::from_f64(0.95),
        upper: TapeVar::from_f64(1.25),
        time: 1.0,
        domestic_df: TapeVar::from_f64(0.97),
        foreign_df: TapeVar::from_f64(0.99),
        volatility: v,
        previously_touched: false,
    }
    .price();
    assert_eq!(res, Err(FxDoubleBarrierError::Numerical));
    assert_eq!(TapeScope::with_active(|t| t.len()), before);
    drop(guard.stop());
}

#[test]
fn double_barrier_at_the_quoted_forward_retains_tiny_volatility_and_its_risk() {
    type J = Dual2<1>;
    let c = J::from_value;
    let f = ql_fx::fx_forward_rate(1.11, 0.95, 0.98);
    for side in [Call, Put] {
        let v = J::variable(1e-8, 0);
        let x = FxDoubleBarrier {
            side,
            spot: c(1.11),
            strike: c(f),
            lower: c(0.7),
            upper: c(1.6),
            time: 1.,
            domestic_df: c(0.95),
            foreign_df: c(0.98),
            volatility: v,
            previously_touched: false,
        }
        .price()
        .unwrap();
        let vanilla = ql_vol::black76_price(c(f), c(f), v, c(1.), c(0.95), side == Call);
        assert_eq!(
            (x.knock_out + x.knock_in).into_parts(),
            vanilla.into_parts()
        );
        relative(
            x.knock_out.d1[0],
            0.95 * f / (2. * std::f64::consts::PI).sqrt(),
            1e-14,
        );
        assert_eq!(x.knock_in.into_parts(), c(0.).into_parts());
    }
    let tiny = FxDoubleBarrier {
        spot: 1.,
        strike: 1.,
        lower: 0.8,
        upper: 1.2,
        domestic_df: 1.,
        foreign_df: 1.,
        volatility: 1e-200,
        ..regular()
    }
    .price()
    .unwrap();
    relative(
        tiny.knock_out,
        1e-200 / (2. * std::f64::consts::PI).sqrt(),
        2e-14,
    );
}

#[test]
fn double_barrier_cash_and_asset_tails_can_outlive_their_unit_probabilities() {
    // 95-digit Pelsser sine moments for a tight interval, followed by
    // image moments for the far walls. The volatility jets are per unit.
    type J = Dual2<1>;
    let c = J::from_value;
    let tight = FxDoubleBarrier {
        side: Call,
        spot: c(1.),
        strike: c(1.),
        lower: c(0.9920319148370607),
        upper: c(1.0080320855042735),
        time: 1.,
        domestic_df: c(1e150),
        foreign_df: c(1e150),
        volatility: J::variable(0.2, 0),
        previously_touched: false,
    }
    .price()
    .unwrap();
    assert_eq!(tight.survival_probability.val, 0.);
    relative(tight.no_touch_cash.val, 1.7155407012332611e-185, 2e-11);
    relative(tight.no_touch_cash.d1[0], -1.3227982695112936e-181, 2e-11);
    relative(tight.knock_out.val, 2.4935726326151146e-188, 2e-11);
    relative(tight.knock_out.d2[0][0], 1.481581329529147e-180, 2e-11);
    let wide = FxDoubleBarrier {
        side: Call,
        spot: c(1e150),
        strike: c(9.5e149),
        lower: c(6.666666666666666e149),
        upper: c(1.4999999999999999e150),
        time: 1.,
        domestic_df: c(1.),
        foreign_df: c(1.),
        volatility: J::variable(0.0105, 0),
        previously_touched: false,
    }
    .price()
    .unwrap();
    relative(wide.knock_in.val, 1.454_910_085_487_566e-176, 2e-11);
    relative(wide.knock_in.d1[0], 2.0675974154048976e-171, 2e-10);
    relative(wide.knock_in.d2[0][0], 2.932392989473993e-166, 2e-9);
    for out in [tight, wide] {
        let combined = out.knock_out + out.knock_in;
        assert_eq!(combined.val, out.vanilla.val);
        assert_eq!(combined.d1, out.vanilla.d1);
        assert_eq!(combined.d2, out.vanilla.d2);
    }
}

#[test]
fn double_barrier_can_use_prepaid_amounts_when_the_outright_overflows() {
    let x = FxDoubleBarrier {
        spot: 1e200,
        strike: 1.,
        lower: 1e199,
        upper: 1e201,
        domestic_df: 1e-250,
        foreign_df: 1e-100,
        volatility: 0.2,
        ..regular()
    }
    .price()
    .unwrap();
    relative(x.knock_in, 1e100, 2e-14);
    assert_eq!(x.touch_cash, 1e-250);
    assert_eq!(x.no_touch_cash, 0.);
    let c = Dual::<1>::from_value;
    let y = FxDoubleBarrier {
        side: Call,
        spot: Dual::variable(1e-200, 0),
        strike: c(1.),
        lower: c(1e-201),
        upper: c(1e-199),
        time: 1.,
        domestic_df: c(1e-200),
        foreign_df: c(1e200),
        volatility: c(0.1),
        previously_touched: true,
    }
    .price()
    .unwrap();
    relative(y.knock_in.d[0], 1e200, 2e-14);
    assert_eq!(y.knock_out.into_parts(), c(0.).into_parts());
}
