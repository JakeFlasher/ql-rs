use ql_ad::{Dual2, Real};
use ql_fixed_income::{
    CocoBondSpec, CocoTriggerPayoff, DeSpiegeleerCoCoMandatoryConvSpec,
    price_despiegeleer_coco_and_mandatory_convertible, try_price_coco_bond_ds,
};

fn written_down<T: Real>(spot: T) -> CocoBondSpec<T> {
    let c = T::from_f64;
    CocoBondSpec {
        face_value: c(100.),
        coupon_rate: c(0.),
        coupon_times: vec![1.],
        maturity: 1.,
        rate: c(0.),
        credit_spread: c(0.),
        spot,
        trigger_barrier: c(100.),
        div_yield: c(0.),
        eq_vol: c(0.1),
        trigger_payoff: CocoTriggerPayoff::WriteDown {
            recovery_fraction: c(0.),
        },
    }
}

#[test]
fn surviving_principal_uses_the_lower_normal_tail() {
    let mut s = written_down(100.);
    s.coupon_rate = 1e16;
    assert_eq!(try_price_coco_bond_ds(&s).unwrap().dirty_price, 0.);

    s.coupon_rate = 0.;
    s.trigger_barrier = 80.;
    s.rate = -1.05;
    s.face_value = 1e18;
    let mu = s.rate - 0.5 * s.eq_vol * s.eq_vol;
    let ell = (s.trigger_barrier / s.spot).ln();
    let a = (ell - mu) / s.eq_vol;
    let z = (ell + mu) / s.eq_vol;
    let survival = (-a).norm_cdf() - (2. * mu * ell / (s.eq_vol * s.eq_vol)).exp() * z.norm_cdf();
    let expected = s.face_value * (-s.rate).exp() * survival;
    let p = try_price_coco_bond_ds(&s).unwrap();
    assert!(expected > 40.);
    assert!((p.dirty_price - expected).abs() < 1e-10);
}

#[test]
fn a_positive_volatility_keeps_first_passage_and_spot_sensitivities() {
    type D = Dual2<1>;
    for sigma in [1e-13, 0.1] {
        let mut s = written_down(D::variable(100., 0));
        s.trigger_barrier = D::from_value(100_f64.next_down());
        s.eq_vol = D::from_value(sigma);
        s.rate = s.eq_vol * s.eq_vol * 0.5;
        let p = try_price_coco_bond_ds(&s).unwrap();
        // Zero drift of log S gives survival erf(log(S/B) / (sigma sqrt(2T))).
        let log_ratio = ((s.spot - s.trigger_barrier) / s.trigger_barrier).ln_1p();
        let survival = (log_ratio / (sigma * 2_f64.sqrt())).erf();
        let price = s.face_value * (-s.rate).exp() * survival;
        assert!((p.trigger_probability.val - (1. - survival.val)).abs() < 2e-15);
        assert!((p.dirty_price.val / price.val - 1.).abs() < 1e-12);
        assert!((p.dirty_price.d1[0] / price.d1[0] - 1.).abs() < 1e-12);
        assert!((p.dirty_price.d2[0][0] / price.d2[0][0] - 1.).abs() < 1e-10);
    }
}

#[test]
fn deterministic_decs_delta_follows_forward_carry() {
    let mandatory = |spot, rate| {
        price_despiegeleer_coco_and_mandatory_convertible(&DeSpiegeleerCoCoMandatoryConvSpec {
            notional: 100.,
            spot,
            risk_free_rate: rate,
            dividend_yield: 0.,
            credit_spread: 0.,
            maturity: 1.,
            coupon_rate: 0.,
            coupon_freq: 2,
            decs_lower_strike: 100.,
            decs_upper_strike: 120.,
            vol_lower_strike: 0.,
            vol_upper_strike: 0.,
            coco_cet1_trigger_spot: 65.,
            coco_ponv_trigger_spot: 50.,
            coco_conversion_floor_price: 70.,
            coco_equity_vol: 0.2,
        })
    };
    for (spot, rate, slope) in [
        (99., 0.03, 0.),
        (101., -0.03, 1.),
        (119., 0.03, 100. / 120.),
    ] {
        let fd = (mandatory(spot + 0.01, rate).decs_mandatory_convertible_value
            - mandatory(spot - 0.01, rate).decs_mandatory_convertible_value)
            / 0.02;
        let delta = mandatory(spot, rate).decs_equity_delta;
        assert!((delta - slope).abs() < 1e-14);
        assert!((delta - fd).abs() < 1e-10);
    }
    assert_eq!(mandatory(1e20, 0.).percs_capped_convertible_value, 120.);
    // Preserve the deterministic left derivative at both strike ties.
    assert_eq!(mandatory(100., 0.).decs_equity_delta, 1.);
    assert_eq!(mandatory(120., 0.).decs_equity_delta, 0.);
}

#[test]
fn standalone_mandatory_collar_pays_par_at_either_strike() {
    use ql_fixed_income::{
        DeSpiegeleerMandatoryConvertibleDecsSpec,
        evaluate_despiegeleer_mandatory_convertible_decs_and_percs,
    };
    for spot in [100., 120., 1e20] {
        for (maturity, vol) in [(1., 0.), (0., 0.3)] {
            let p = evaluate_despiegeleer_mandatory_convertible_decs_and_percs(
                &DeSpiegeleerMandatoryConvertibleDecsSpec {
                    spot_price: spot,
                    par_amount: 100.,
                    lower_strike_kl: 100.,
                    upper_strike_ku: 120.,
                    decs_coupon_rate: 0.,
                    risk_free_rate: 0.,
                    dividend_yield: 0.,
                    credit_spread: 0.,
                    lower_strike_vol: vol,
                    upper_strike_vol: vol,
                    maturity_years: maturity,
                },
            );
            assert_eq!(p.decs_mandatory_fair_value, (spot / 120.).max(1.) * 100.);
            assert_eq!(p.percs_capped_fair_value, 100.);
            assert_eq!(p.decomposition_conservation_error, 0.);
        }
    }
}

fn dual_trigger<T: Real>(spot: T) -> DeSpiegeleerCoCoMandatoryConvSpec<T> {
    let c = T::from_f64;
    DeSpiegeleerCoCoMandatoryConvSpec {
        notional: c(100.),
        spot,
        risk_free_rate: c(0.035),
        dividend_yield: c(0.01),
        credit_spread: c(0.013),
        maturity: c(2.2),
        coupon_rate: c(0.12),
        coupon_freq: 2,
        decs_lower_strike: c(100.),
        decs_upper_strike: c(120.),
        vol_lower_strike: c(0.25),
        vol_upper_strike: c(0.25),
        coco_cet1_trigger_spot: c(65.),
        coco_ponv_trigger_spot: c(50.),
        coco_conversion_floor_price: c(70.),
        coco_equity_vol: c(0.35),
    }
}

#[test]
fn nested_promised_yield_spread_is_linear_without_trigger_risk() {
    type J = ql_ad::Jet1<Dual2<1>>;
    let mut input = dual_trigger(J::from_f64(100.));
    input.coco_equity_vol = J::zero();
    input.credit_spread = J::variable(Dual2::variable(0.04, 0));
    let report = price_despiegeleer_coco_and_mandatory_convertible(&input);
    let gap = report.coco_implied_yield_spread_bps - input.credit_spread * 10_000.;
    assert!(gap.val().abs() < 1e-10);
    assert!(gap.dv.val.abs() < 1e-10);
    assert!(gap.dv.d1[0].abs() < 1e-9);
    assert!(gap.dv.d2[0][0].abs() < 1e-8);
}

#[test]
fn triggered_price_reprices_with_the_promised_coupon_strip_and_final_stub() {
    let input = dual_trigger(Dual2::<1>::variable(80., 0));
    let report = price_despiegeleer_coco_and_mandatory_convertible(&input);
    let y = input.risk_free_rate + report.coco_implied_yield_spread_bps * 1e-4;
    let mut repriced = (-y * 2.2).exp() * 102.4;
    for t in [0.5, 1., 1.5, 2.] {
        repriced += (-y * t).exp() * 6.;
    }
    let gap = repriced - report.dual_trigger_coco_value;
    assert!(gap.val.abs() < 1e-12, "{gap:?}");
    assert!(gap.d1[0].abs() < 1e-12);
    assert!(gap.d2[0][0].abs() < 1e-12);
}

#[test]
fn nearly_offsetting_drift_and_distance_keep_the_barrier_curvature() {
    type D = Dual2<1>;
    let mut s = written_down(D::variable(100., 0));
    s.trigger_barrier = D::from_value(60.653_065_971_263_345);
    s.face_value = D::one();
    s.eq_vol = D::from_value(1e-4);
    s.div_yield = D::from_value(0.5 - 0.5e-8);
    let price = try_price_coco_bond_ds(&s).unwrap().dirty_price;
    // 75-digit reflection formula with the actual binary64 spot and barrier.
    assert!((price.val - 0.499_960_105_772_179_2).abs() < 1e-14);
    assert!((price.d2[0][0] + 1.416_174_040_883_423_7e-8).abs() < 1e-14);
}

fn trigger<T: Real>(spot: T, barrier: f64, rate: f64, vol: T) -> T {
    let mut s = written_down(spot);
    s.trigger_barrier = T::from_f64(barrier);
    s.rate = T::from_f64(rate);
    s.eq_vol = vol;
    try_price_coco_bond_ds(&s).unwrap().trigger_probability
}

#[test]
fn tiny_volatility_retains_deterministic_hits_in_both_directions() {
    use ql_ad::{TapeScope, TapeVar};
    type D = Dual2<1>;
    for (rate, probability) in [(-0.4, 1.), (-0.1, 0.), (0.1, 0.), (0.4, 0.)] {
        for vol in [1e-100, 1e-200, 1e-310] {
            let p = trigger(D::from_value(100.), 80., rate, D::variable(vol, 0));
            assert_eq!(p.into_parts(), (probability, [0.], [[0.]]));
            let scope = TapeScope::guard_with_hessian();
            let sigma = TapeScope::with_active(|t| t.input(vol));
            let p = trigger(TapeVar::from_f64(100.), 80., rate, sigma);
            let tape = scope.stop().unwrap();
            let (hit, d, h) = tape.value_grad_and_hessian(&p, &[sigma]);
            assert_eq!((hit, d[0], h[0][0]), (probability, 0., 0.));
        }
    }
}

#[test]
fn remote_terminal_tail_keeps_a_material_reflected_hit() {
    type D = Dual2<1>;
    let vol = 2e-7;
    let rate = 0.002 + 0.5 * vol * vol;
    let barrier = (-1e-10_f64).exp();
    let p = trigger(D::variable(1., 0), barrier, rate, D::from_value(vol));
    // The terminal Gaussian is 10,000 standard deviations from the
    // trigger. First passage still has probability (B/S)^(2 mu/sigma²).
    let k = 2. * (rate - 0.5 * vol * vol) / (vol * vol);
    let expected = (barrier.ln() * k).exp();
    assert!((p.val / expected - 1.).abs() < 1e-13);
    assert!((p.d1[0] / (expected * k) + 1.).abs() < 1e-13);
    assert!((p.d2[0][0] / (expected * k * (k + 1.)) - 1.).abs() < 1e-13);
}

#[test]
fn reflected_probability_risk_survives_binary64_underflow() {
    use ql_ad::{TapeScope, TapeVar};
    type D = Dual2<1>;
    // 100-digit reflection formula, varying spot at a fixed barrier.
    for (spot, vol, rate, p, delta, gamma) in [
        (
            100.,
            0.5,
            0.025,
            0.215_840_188_989_458_4,
            -0.007_110_809_003_604_014,
            0.000_233_131_533_154_090_4,
        ),
        (
            1e-100,
            0.017_773_004_629_742_187,
            0.000_157_939_846_784_418_6,
            0.,
            -2.350_854_335_494_071e-229,
            5.160_922_575_564_98e-126,
        ),
        (
            1e-100,
            0.036_481_430_555_786_59,
            0.730_294_058_503_430_2,
            0.,
            -8.078_980_298_361_636e-228,
            8.925_910_715_411_085e-125,
        ),
        (
            1e-100,
            0.036_481_430_555_786_59,
            -2.115_257_524_847_924_4,
            1.,
            -2.827_489_638_014_807e-230,
            -3.022_933_137_183_068_4e-127,
        ),
    ] {
        let check = |value: f64, d: f64, h: f64| {
            assert!((value - p).abs() < 2e-15);
            assert!(
                (d / delta - 1.).abs() < 1e-10,
                "{vol} delta {d:e} vs {delta:e}"
            );
            assert!(
                (h / gamma - 1.).abs() < 1e-10,
                "{vol} gamma {h:e} vs {gamma:e}"
            );
        };
        let hit = trigger(D::variable(spot, 0), spot * 0.5, rate, D::from_value(vol));
        check(hit.val, hit.d1[0], hit.d2[0][0]);
        let scope = TapeScope::guard_with_hessian();
        let x = TapeScope::with_active(|t| t.input(spot));
        let p = trigger(x, spot * 0.5, rate, TapeVar::from_f64(vol));
        let tape = scope.stop().unwrap();
        let (v, d, h) = tape.value_grad_and_hessian(&p, &[x]);
        check(v, d[0], h[0][0]);
    }
}
