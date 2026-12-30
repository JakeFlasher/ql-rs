use ql_ad::{Dual, Dual2, Real, TapeScope, TapeVar};
use ql_fixed_income::{CatBondSpec, CatPerilSpec, NotionalRisk, cat_bond_z_spread_typed};

fn contract<T: Real>(unit: T, lambda: T) -> CatBondSpec<T> {
    CatBondSpec {
        face_amount: T::from_f64(100.),
        coupon_rate: T::zero(),
        payment_times: vec![1.],
        accrual_fractions: vec![1.],
        discount_rate: T::zero(),
        risk: NotionalRisk::Proportional {
            attachment: unit * 0.25,
            exhaustion: unit * 1.75,
        },
        peril: CatPerilSpec::PoissonExponential {
            lambda,
            mean_severity: unit,
        },
    }
}

#[test]
fn notional_loss_and_probability_are_independent_of_severity_units() {
    let price = contract(1., 0.6).try_price_analytical().unwrap();
    let mc = contract(1., 0.6).try_price_mc(8192, 31).unwrap();
    for unit in [1e-15, 1e-12, 1., 1e12, 1e100] {
        let s = contract(unit, 0.6);
        let y = s.try_price_analytical().unwrap();
        assert!((y.price - price.price).abs() < 2e-12);
        assert!((y.expected_loss - price.expected_loss).abs() < 2e-12);
        assert!((y.exhaustion_prob - price.exhaustion_prob).abs() < 2e-13);
        let sample = s.try_price_mc(8192, 31).unwrap();
        assert!((sample.price - mc.price).abs() < 2e-11);
        assert_eq!(sample.exhaustion_prob, mc.exhaustion_prob);
        assert!((cat_bond_z_spread_typed(&s, price.price).unwrap()).abs() < 1e-12);
    }
    let speed = Dual::<1>::variable(1., 0);
    let scaled = contract(speed * 1e-15, Dual::from_value(0.6));
    let v = scaled.try_price_analytical().unwrap();
    assert!(v.price.d[0].abs() < 2e-11);
    assert!(scaled.try_price_mc(128, 31).unwrap().price.d[0].abs() < 2e-11);
}

#[test]
fn zero_threshold_digital_uses_no_event_probability_and_tiny_loss_increments() {
    let c = Dual2::<1>::from_value;
    for lambda in [0., 1e-20, 0.4] {
        let mut s = contract(c(1.), Dual2::variable(lambda, 0));
        s.risk = NotionalRisk::Digital { threshold: c(0.) };
        s.payment_times = vec![0.25, 1.];
        s.discount_rate = c(0.03);
        s.face_amount = c(1e20);
        let v = s.try_price_analytical().unwrap();
        let survival = (-lambda).exp();
        let expected = 1e20
            * (-(-0.25 * lambda).exp_m1() * (-0.0075_f64).exp()
                - (-0.25 * lambda).exp() * (-0.75 * lambda).exp_m1() * (-0.03_f64).exp());
        assert!((v.expected_loss.val - expected).abs() < 2e-13 * expected.abs().max(1.));
        assert!((v.price.val / 1e20 - (-0.03_f64).exp() * survival).abs() < 1e-14);
        assert!((v.attachment_prob.val + (-lambda).exp_m1()).abs() < 1e-14);
        assert!((v.attachment_prob.d1[0] - survival).abs() < 1e-14);
        assert!((v.attachment_prob.d2[0][0] + survival).abs() < 1e-14);
    }
}

#[test]
fn pareto_spread_and_pricing_reject_discontinuous_active_lanes_and_restore_tape() {
    let guard = TapeScope::guard_with_capacity(128);
    let x = TapeScope::with_active(|t| t.input(0.6));
    let c = TapeVar::from_f64;
    let mut s = contract(c(1.), x);
    for digital in [false, true] {
        s.peril = CatPerilSpec::PoissonPareto {
            lambda: if digital { c(0.6) } else { x },
            scale_xm: c(0.3),
            shape_alpha: c(1.4),
        };
        if digital {
            s.risk = NotionalRisk::Digital { threshold: x };
        }
        let before = TapeScope::with_active(|t| t.len());
        assert!(s.try_price_analytical().is_err());
        assert!(cat_bond_z_spread_typed(&s, c(90.)).is_err());
        assert_eq!(TapeScope::with_active(|t| t.len()), before);
    }
    let _ = guard.stop();
}

#[test]
fn validate_rejects_unrepresentable_cumulative_event_counts() {
    for lambda in [f64::MAX, 1e30] {
        let mut s = contract(1., lambda);
        s.payment_times[0] = 10.;
        assert!(s.validate().is_err());
    }
}

#[test]
fn loss_free_z_spread_keeps_single_cash_price_across_face_units() {
    for face in [1e-300, 1., 1e308] {
        let mut s = contract(1., 0.);
        s.face_amount = face;
        assert_eq!(s.try_price_analytical().unwrap().price, face);
        assert_eq!(s.try_price_mc(4, 42).unwrap().price, face);
        let z = cat_bond_z_spread_typed(&s, face * 0.9).unwrap();
        assert!((z + 0.9_f64.ln()).abs() < 1e-12);
    }
}

#[test]
fn rare_digital_survival_matches_independent_poisson_counts() {
    // Conditional on N arrivals, Gamma(N,1) <= x iff a second independent
    // unit-rate Poisson process has at least N arrivals by time x.
    for (lambda, threshold) in [
        (50., 0.001),
        (50., 0.1),
        (50., 0.7),
        (50., 1.),
        (300., 0.1),
        (500., 1.),
    ] {
        let mut s = contract(1., lambda);
        s.risk = NotionalRisk::Digital { threshold };
        let mut mass = (-lambda).exp();
        let mut other = (-threshold).exp();
        let mut cumulative = mass;
        let mut surviving = mass * other;
        for k in 1..=99 {
            mass *= lambda / (k as f64);
            cumulative += mass;
            other *= threshold / (k as f64);
            surviving += other * cumulative;
        }
        let price = s.try_price_analytical().unwrap().price;
        assert!((price / (s.face_amount * surviving) - 1.).abs() < 1e-12);
    }
}

#[test]
fn distant_layer_retains_both_trigger_probabilities_and_loss() {
    // Independent Poisson count comparison P(N(250) > M(x)), integrated
    // over the layer for the fraction lost, using extended precision.
    let mut s = contract(1., 250.);
    s.risk = NotionalRisk::Proportional {
        attachment: 1500.,
        exhaustion: 1600.,
    };
    let v = s.try_price_analytical().unwrap();
    for (v, expected) in [
        (v.attachment_prob, 6.020059294135038e-231),
        (v.exhaustion_prob, 5.804058725891411e-257),
        (v.expected_loss / s.face_amount, 1.0156866110582864e-232),
    ] {
        assert!((v / expected - 1.).abs() < 5e-11, "{v:e} vs {expected:e}");
    }
}

#[test]
fn thin_proportional_layer_keeps_each_endpoint_and_its_own_risk() {
    let c = Dual2::<1>::from_value;
    let mut s = contract(c(1.), c(0.6));
    let x = Dual2::variable(1., 0);
    s.risk = NotionalRisk::Digital { threshold: x };
    let start = s.try_price_analytical().unwrap();
    for width in [1e-10, 1e-7] {
        let end = x + width;
        s.risk = NotionalRisk::Digital { threshold: end };
        let finish = s.try_price_analytical().unwrap();
        s.risk = NotionalRisk::Proportional {
            attachment: c(1.),
            exhaustion: end,
        };
        let layer = s.try_price_analytical().unwrap();
        assert_eq!(layer.attachment_prob.val, start.attachment_prob.val);
        assert_eq!(layer.exhaustion_prob.val, finish.exhaustion_prob.val);
        // Price is the integral of digital price F(1 + u*width) for u in [0,1].
        // The first and second derivatives tend to F'/2 and F''/3.
        assert!((layer.price.val - (start.price.val + finish.price.val) / 2.).abs() < 1e-12);
        assert!((layer.price.d1[0] - start.price.d1[0] / 2.).abs() < 1e-6);
        assert!((layer.price.d2[0][0] - start.price.d2[0][0] / 3.).abs() < 1e-6);
    }
}

#[test]
fn monte_carlo_retains_partial_payments_and_tiny_loss_cash() {
    let seed = 31;
    let rng = ql_mc::PhiloxRng::new(seed);
    // Stop exactly at the first event, with severity in the middle of a thin layer.
    let mut s = contract(1., 1.);
    s.payment_times[0] = -rng.uniform4(0, 0)[0].ln();
    let severity = -rng.uniform4(0, 1)[1].ln();
    s.risk = NotionalRisk::Proportional {
        attachment: severity - 1e-10,
        exhaustion: severity + 1e-10,
    };
    let layer = s.try_price_mc(1, seed).unwrap();
    assert_eq!(layer.price, 50.);
    assert_eq!(layer.expected_loss, 50.);
    s.face_amount = 1e20;
    s.peril = CatPerilSpec::PoissonExponential {
        lambda: 1.,
        mean_severity: 1e-20,
    };
    s.risk = NotionalRisk::Proportional {
        attachment: 0.,
        exhaustion: 1.,
    };
    let tiny = s.try_price_mc(1, seed).unwrap();
    assert!((tiny.expected_loss / severity - 1.).abs() < 1e-14);
}

#[test]
fn pareto_quantile_preserves_representable_loss_and_shape_risk() {
    // At the first event the Pareto multiplier is exp(800). The actual
    // loss after applying scale lies halfway into a proportional layer.
    let seed = 31;
    let rng = ql_mc::PhiloxRng::new(seed);
    let alpha = -rng.uniform4(0, 1)[1].ln() / 800.;
    let c = Dual2::<1>::from_value;
    let mut s = contract(c(1.), c(1.));
    s.payment_times[0] = -rng.uniform4(0, 0)[0].ln();
    s.risk = NotionalRisk::Proportional {
        attachment: c(0.),
        exhaustion: c(2. * 100_f64.exp()),
    };
    s.peril = CatPerilSpec::PoissonPareto {
        lambda: c(1.),
        scale_xm: c((-700_f64).exp()),
        shape_alpha: Dual2::variable(1., 0) * alpha,
    };
    let v = s.try_price_mc(1, seed).unwrap();
    assert_eq!(v.exhaustion_prob.val, 0.);
    assert!((v.price.val - 50.).abs() < 2e-11);
    assert!((v.expected_loss.d1[0] / 50. + 800.).abs() < 1e-9);
    assert!((v.expected_loss.d2[0][0] / 50. - 801. * 801. + 1.).abs() < 1e-6);
}

#[test]
fn price_and_spread_discount_before_rounding_large_payments() {
    let c = Dual::<1>::from_value;
    let mut s = contract(c(1.), c(0.));
    s.face_amount = c(1e308);
    s.coupon_rate = c(1.);
    s.discount_rate = Dual::variable(std::f64::consts::LN_2, 0);
    for p in [
        s.loss_free_price(),
        s.try_price_analytical().unwrap().price,
        s.try_price_mc(4, 42).unwrap().price,
    ] {
        assert_eq!(p.val, 1e308);
        assert_eq!(p.d[0], -1e308);
    }
    let spread = cat_bond_z_spread_typed(&s, c(1e308)).unwrap();
    assert_eq!(spread.val, 0.);
    assert_eq!(spread.d[0], -1.);
}

#[test]
fn face_keeps_discounted_loss_and_survival_representable() {
    let mut s = contract(1., std::f64::consts::LN_2);
    s.face_amount = 1e300;
    s.discount_rate = 800.;
    s.risk = NotionalRisk::Digital { threshold: 0. };
    let v = s.try_price_analytical().unwrap();
    let expected = 1e300 * (-400_f64).exp() * (-400_f64).exp();
    assert!((s.loss_free_price() / expected - 1.).abs() < 2e-15);
    assert!((v.price / expected - 0.5).abs() < 2e-15);
    assert!((v.expected_loss / expected - 0.5).abs() < 2e-15);
}

#[test]
fn tiny_coupon_product_survives_face_scaling() {
    let mut s = contract(1., 0.);
    s.face_amount = 1e300;
    s.coupon_rate = 1e-200;
    s.accrual_fractions = vec![1e-200; 2];
    s.payment_times = vec![1., 2000.];
    s.discount_rate = 1.;
    let market = 1e-100 / std::f64::consts::E;
    let v = s.try_price_analytical().unwrap();
    assert!((v.price / market - 1.).abs() < 1e-14);
    assert!(cat_bond_z_spread_typed(&s, v.price).unwrap().abs() < 1e-13);
}
