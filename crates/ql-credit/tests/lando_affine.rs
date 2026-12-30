use ql_ad::{Dual2, Real};
use ql_credit::{
    LandoCoxAffineDefaultSpec as Spec,
    evaluate_lando_cox_affine_default_and_liquidity_decomposition as legacy,
    try_evaluate_lando_cox_affine_default_and_liquidity_decomposition as price,
};

fn book<T: Real>() -> Spec<T> {
    let c = T::from_f64;
    Spec {
        risk_free_rate: c(0.025),
        base_default_hazard: c(0.012),
        initial_credit_intensity_y0: c(0.035),
        credit_kappa: c(0.65),
        credit_theta: c(0.06),
        credit_sigma: c(0.24),
        initial_liquidity_intensity_z0: c(0.),
        liquidity_kappa: c(0.),
        liquidity_theta: c(0.),
        liquidity_sigma: c(0.),
        recovery_rate: c(0.4),
        maturity: c(5.),
    }
}
fn close(x: f64, y: f64, tol: f64) {
    assert!((x - y).abs() <= tol, "{x:e} vs {y:e} +/- {tol:e}");
}

#[test]
fn flat_hazard_third_order_price_includes_default_time_recovery() {
    use ql_ad::Jet1;
    type J = Jet1<Dual2<1>>;
    for r in [0., 0.025, -0.02] {
        let mut s = book::<J>();
        s.maturity = J::from_f64(3.);
        s.risk_free_rate = J::from_f64(r);
        s.base_default_hazard = J::variable(Dual2::variable(0.02, 0));
        s.initial_credit_intensity_y0 = J::zero();
        s.credit_kappa = J::zero();
        s.credit_sigma = J::zero();
        let v = price(&s).unwrap();
        let h = s.base_default_hazard;
        let q = (-(h + r) * s.maturity).exp();
        let recovery = if r == -0.02 {
            // ∫₀ᵀ h exp(−(h+r)t)dt differentiated at h+r=0.
            0.4 * (27. - 0.02 * 81. / 4.)
        } else {
            (h * s.recovery_rate * (J::one() - q) / (h + r)).dv.d2[0][0]
        };
        close(
            v.survival_probability.dv.d2[0][0],
            -27. * (-0.06_f64).exp(),
            2e-14,
        );
        close(v.recovery_leg_pv.dv.d2[0][0], recovery, 2e-10);
        close(
            v.risky_corporate_bond_price.dv.d2[0][0],
            q.dv.d2[0][0] + recovery,
            2e-10,
        );
    }
}

#[test]
fn positive_credit_kills_mass_and_recovery_uses_the_maturity_density() {
    // Linked CIR bond transform and independent 69-digit integration at default.
    type J = Dual2<2>;
    let mut s = book::<J>();
    s.maturity = J::variable(5., 0);
    s.initial_credit_intensity_y0 = J::variable(0.035, 1);
    let r = price(&s).unwrap();
    let p = r.survival_probability;
    let v = r.recovery_leg_pv;
    close(p.val, 0.7304543547565571, 3e-15);
    close(v.val, 0.1013867384552644, 3e-15);
    close(
        r.defaultable_zero_coupon_price.val,
        0.6446237055520909,
        3e-15,
    );
    close(r.risky_corporate_bond_price.val, 0.7460104440073553, 4e-15);
    close(p.d1[0], -0.049571783422764, 4e-15);
    close(p.d2[0][1], 0.04880436941568061, 9e-15);
    close(v.d1[0], 0.01749877813047345, 3e-15);
    close(v.d2[0][0], -0.001525912195632076, 3e-15);
    close(r.total_yield_spread_bps.val, 628.1770693529842, 8e-12);
    assert_eq!(
        (
            r.liquidity_discount_factor.val,
            r.credit_spread_fraction.val
        ),
        (1., 1.)
    );
    assert_eq!(r.credit_spread_fraction.d2, [[0.; 2]; 2]);
}

#[test]
fn flat_and_rare_legs_recover_before_any_displayed_rate_or_probability_rounds() {
    let mut s = book::<f64>();
    s.credit_kappa = 0.;
    s.credit_sigma = 0.;
    s.initial_credit_intensity_y0 = 1e200;
    s.base_default_hazard = 0.;
    s.risk_free_rate = -1e200;
    s.maturity = 1e150;
    s.recovery_rate = 1e-300;
    let v = price(&s).unwrap();
    assert_eq!(v.survival_probability, 0.);
    assert_eq!(v.defaultable_zero_coupon_price, 1.);
    close(v.recovery_leg_pv, 1e50, 3e34);
    s.credit_sigma = 1.;
    s.initial_credit_intensity_y0 = 1e-16;
    s.risk_free_rate = 0.;
    s.recovery_rate = 0.4;
    s.maturity = 1e308;
    let v = price(&s).unwrap();
    close(
        v.recovery_leg_pv,
        0.4 * std::f64::consts::SQRT_2 * 1e-16,
        3e-31,
    );
    assert!(v.pure_credit_spread_bps > 1.4e-320);
    s.initial_liquidity_intensity_z0 = s.initial_credit_intensity_y0;
    s.liquidity_sigma = s.credit_sigma;
    s.recovery_rate = 0.;
    let v = price(&s).unwrap();
    assert_eq!(v.credit_spread_fraction, 0.5);

    let mut s = book::<f64>();
    s.base_default_hazard = 1e16;
    s.risk_free_rate = -1e16;
    s.initial_credit_intensity_y0 = 0.;
    s.maturity = 2.;
    s.recovery_rate = 0.;
    close(
        price(&s).unwrap().risky_corporate_bond_price,
        0.9490553013567915,
        3e-15,
    );
}
#[test]
fn spread_fraction_has_a_right_limit_if_both_intensities_appear_after_origin() {
    type J = Dual2<1>;
    let z = J::from_value;
    let mut s = book::<J>();
    s.base_default_hazard = z(0.);
    s.initial_credit_intensity_y0 = z(0.);
    s.credit_kappa = z(0.6);
    s.credit_theta = z(0.06);
    s.initial_liquidity_intensity_z0 = z(0.);
    s.liquidity_kappa = z(0.65);
    s.liquidity_theta = z(0.03);
    s.liquidity_sigma = z(0.12);
    for t in [0., 1e-16, 1e-12] {
        s.maturity = J::variable(t, 0);
        let f = price(&s).unwrap().credit_spread_fraction;
        close(f.val, 0.6486486486486487, 6e-15);
        close(f.d1[0], 0.00379839298758, 1e-13);
        assert!(f.d2[0][0].abs() < 0.02);
    }
}
#[test]
fn stiff_default_and_negative_funding_are_not_zero_recovery_or_a_floor() {
    let mut s = book::<f64>();
    s.risk_free_rate = -100.;
    // Independent 110-digit physical-time panel integration.
    s.base_default_hazard = 0.001;
    s.initial_credit_intensity_y0 = 0.002;
    s.credit_kappa = 0.01;
    s.credit_theta = 0.003;
    s.credit_sigma = 0.01;
    s.initial_liquidity_intensity_z0 = 0.002;
    s.liquidity_kappa = 0.12;
    s.liquidity_theta = 0.001;
    s.liquidity_sigma = 0.02;
    let v = price(&s).unwrap();
    close(v.recovery_leg_pv / 1.67003600897e212, 1., 2e-10);
    s.risk_free_rate = 0.03;
    s.base_default_hazard = 400.;
    s.maturity = 5.;
    let v = price(&s).unwrap();
    assert_eq!(v.survival_probability, 0.);
    assert!(v.pure_credit_spread_bps > 4e6);
    assert!(v.recovery_leg_pv > 0.3999 && v.recovery_leg_pv < 0.4);
    s.recovery_rate = 1.1;
    assert!(price(&s).is_err());
    assert!(legacy(&s).survival_probability.is_nan());
}

#[test]
fn full_recovery_identity_preserves_a_risk_under_a_zero_rounded_survival() {
    type J = Dual2<1>;
    let mut s = book::<J>();
    s.risk_free_rate = J::from_value(0.);
    s.credit_kappa = J::from_value(0.);
    s.credit_sigma = J::from_value(0.);
    s.initial_credit_intensity_y0 = J::from_value(0.);
    s.base_default_hazard = J::from_value(800.);
    s.base_default_hazard.d1[0] = 1e150;
    s.maturity = J::from_value(1.);
    s.recovery_rate = J::from_value(1.);
    let r = price(&s).unwrap();
    let (d, dd) = (
        (-800. + 1e150_f64.ln()).exp(),
        (-800. + 2. * 1e150_f64.ln()).exp(),
    );
    assert_eq!(r.survival_probability.val, 0.);
    close(r.survival_probability.d1[0], -d, 1e-13 * d);
    close(r.recovery_leg_pv.d1[0], d, 1e-13 * d);
    close(r.recovery_leg_pv.d2[0][0], -dd, 3e-13 * dd);
    assert_eq!(
        r.risky_corporate_bond_price.into_parts(),
        J::from_value(1.).into_parts()
    );
}

#[test]
fn an_independent_zero_state_seed_does_not_change_the_time_lane_of_the_fraction() {
    type J = Dual2<2>;
    let z = J::from_value;
    let mut s = book::<J>();
    s.base_default_hazard = z(0.);
    s.initial_credit_intensity_y0 = z(0.);
    s.credit_kappa = z(0.6);
    s.credit_theta = z(0.06);
    s.initial_liquidity_intensity_z0 = z(0.);
    s.liquidity_kappa = z(0.65);
    s.liquidity_theta = z(0.03);
    s.liquidity_sigma = z(0.12);
    s.maturity = J::variable(1e-12, 0);
    let at = price(&s).unwrap().credit_spread_fraction;
    s.initial_credit_intensity_y0 = J::variable(0., 1);
    let live = price(&s).unwrap().credit_spread_fraction;
    close(live.val, at.val, 1e-15);
    close(live.d1[0], at.d1[0], 1e-15);
    close(live.d2[0][0], at.d2[0][0], 1e-14);
    assert!(live.d1[1] > 1e12);
    s.maturity = J::from_value(0.);
    assert!(matches!(
        price(&s),
        Err(ql_credit::LandoCoxError::UnidentifiedFraction)
    ));
}

#[test]
fn a_failed_lando_fraction_restores_the_callers_tape() {
    use ql_ad::{TapeScope, TapeVar};
    let guard = TapeScope::guard_with_capacity(1024);
    let mut s = book::<TapeVar>();
    s.maturity = TapeVar::zero();
    s.base_default_hazard = TapeVar::zero();
    s.initial_credit_intensity_y0 = TapeScope::with_active(|t| t.input(0.));
    let before = TapeScope::with_active(|t| t.len());
    assert!(matches!(
        price(&s),
        Err(ql_credit::LandoCoxError::UnidentifiedFraction)
    ));
    assert_eq!(TapeScope::with_active(|t| t.len()), before);
    assert!(legacy(&s).survival_probability.val().is_nan());
    assert_eq!(TapeScope::with_active(|t| t.len()), before);
    let _ = guard.stop();
}

#[test]
fn active_funding_keeps_the_independent_credit_lane_and_duration() {
    type J = Dual2<2>;
    let z = J::from_value;
    let seed = 1e150;
    // At full recovery and zero funding P=1, dP/dr=−∫S and
    // d²P/(dr dψ)=∫tS. CIR moments below use independent 90-digit quadrature.
    for (lambda, stochastic, area, moment) in [
        (0.01, true, 0.982331011897286, 0.488_022_298_452_366_4),
        (800., false, 1. / 800., 1. / 640000.),
        (100_000., false, 1e-5, 1e-10),
        (800., true, 0.0012499687117504514, 1.5624217316037977e-6),
        (100_000., true, 9.9999979999804e-6, 9.9999959999412e-11),
    ] {
        let mut s = book::<J>();
        s.maturity = z(1.);
        s.base_default_hazard = z(lambda);
        s.base_default_hazard.d1[0] = seed;
        s.risk_free_rate = J::variable(0., 1);
        s.initial_credit_intensity_y0 = z(if stochastic { 0.02 } else { 0. });
        s.credit_kappa = z(if stochastic { 0.5 } else { 0. });
        s.credit_sigma = z(if stochastic { 0.3 } else { 0. });
        s.recovery_rate = z(1.);
        let r = price(&s).unwrap();
        let p = r.risky_corporate_bond_price;
        assert_eq!((p.val, p.d1[0], p.d2[0][0]), (1., 0., 0.));
        close(p.d1[1] / area, -1., 2e-13);
        close(p.d2[0][1] / seed / moment, 1., 2e-13);
        s.risk_free_rate = z(0.);
        let ref_leg = price(&s).unwrap().recovery_leg_pv;
        assert_eq!(r.recovery_leg_pv.d1[0], ref_leg.d1[0]);
        assert_eq!(r.recovery_leg_pv.d2[0][0], ref_leg.d2[0][0]);
    }

    // At short maturities the recovery duration itself is only O(T²).
    let mut s = book::<J>();
    s.maturity = z(1e-18);
    s.initial_liquidity_intensity_z0 = z(0.01);
    s.risk_free_rate = J::variable(-0.01, 1);
    let leg = price(&s).unwrap().recovery_leg_pv;
    close(leg.d1[1] / (-0.4 * 0.047 * 0.5e-36), 1., 1e-14);
}

#[test]
fn zero_initial_cir_liquidity_preserves_its_own_sensitivity_at_par() {
    type J = Dual2<2>;
    let c = J::from_value;
    let mut s = book::<J>();
    s.maturity = c(1.);
    s.recovery_rate = c(1.);
    s.base_default_hazard = c(0.01);
    s.base_default_hazard.d1[0] = 1e150;
    s.initial_credit_intensity_y0 = c(0.02);
    s.credit_kappa = c(0.5);
    s.credit_sigma = c(0.3);
    s.risk_free_rate = c(0.);
    s.initial_liquidity_intensity_z0 = J::variable(0., 1);
    s.liquidity_sigma = c(0.2);
    s.liquidity_kappa = c(0.5);
    let p = price(&s).unwrap().risky_corporate_bond_price;
    assert_eq!((p.val, p.d1[0], p.d2[0][0]), (1., 0., 0.));
    // Independent integrals of −B′_liq S and t B′_liq S.
    close(p.d1[1], -0.7703008364391493, 5e-15);
    close(p.d2[0][1] / 1e150, 0.349716327749993, 5e-15);
}

#[test]
fn flat_recovery_matches_the_annuity_across_decay_and_funding_boundaries() {
    type J = Dual2<1>;
    let z = J::from_value;
    for lambda in [0.25, 1., 1f64.next_up(), 10., 10_000., 10_000f64.next_up()] {
        for rate in [
            -lambda,
            -0.75 * lambda,
            0.,
            lambda.next_down(),
            lambda,
            lambda.next_up(),
        ] {
            let mut s = book::<J>();
            s.base_default_hazard = z(lambda);
            s.initial_credit_intensity_y0 = z(0.);
            s.credit_kappa = z(0.);
            s.credit_sigma = z(0.);
            s.maturity = z(1.);
            s.risk_free_rate = J::variable(rate, 0);
            let leg = price(&s).unwrap().recovery_leg_pv;
            let a = lambda + rate;
            let annuity = if a == 0. { 1. } else { -(-a).exp_m1() / a };
            let moment = if a == 0. {
                0.5
            } else {
                (annuity - (-a).exp()) / a
            };
            close(leg.val / (0.4 * lambda * annuity), 1., 2e-14);
            close(leg.d1[0] / (0.4 * lambda * moment), -1., 2e-13);
        }
    }
}

#[test]
fn flat_recovery_maturity_lanes_retain_the_terminal_default_density() {
    use ql_ad::{TapeScope, TapeVar};
    let setup = |psi: f64, r: f64, z: f64| {
        let c = Dual2::<1>::from_value;
        let mut s = book::<Dual2<1>>();
        s.base_default_hazard = c(psi);
        s.initial_credit_intensity_y0 = c(0.);
        s.credit_kappa = c(0.);
        s.credit_sigma = c(0.);
        s.initial_liquidity_intensity_z0 = c(z);
        s.maturity = c(1.);
        s.risk_free_rate = c(r);
        s
    };
    let mut s = setup(800., 0.25, 0.);
    s.maturity.d1[0] = 1e150;
    let leg = price(&s).unwrap().recovery_leg_pv;
    let d = 320. * (-800.25 + 1e150_f64.ln()).exp();
    let dd = -800.25 * 320. * (-800.25 + 2. * 1e150_f64.ln()).exp();
    close(leg.d1[0] / d, 1., 2e-13);
    close(leg.d2[0][0] / dd, 1., 2e-13);

    // High-precision integration on the represented inputs. The first
    // credit derivative almost cancels when λT=2 and total carry is tiny.
    let mut s = setup(2., -2.015, 0.015);
    s.base_default_hazard.d1[0] = 1.;
    let dx = price(&s).unwrap().recovery_leg_pv.d1[0];
    close(dx, -8.326672684688675e-18, 3e-32);

    let _guard = TapeScope::guard_with_hessian();
    let mut s = book::<TapeVar>();
    s.initial_credit_intensity_y0 = TapeVar::zero();
    s.credit_kappa = TapeVar::zero();
    s.credit_sigma = TapeVar::zero();
    s.base_default_hazard = TapeScope::with_active(|a| a.input(2.));
    s.risk_free_rate = TapeScope::with_active(|a| a.input(-2.015));
    s.initial_liquidity_intensity_z0 = TapeVar::from_f64(0.015);
    s.maturity = TapeVar::one();
    let v = price(&s).unwrap().recovery_leg_pv;
    let (_, g, h) = TapeScope::with_active(|a| {
        a.value_grad_and_hessian(&v, &[s.base_default_hazard, s.risk_free_rate])
    });
    close(g[0], dx, 3e-32);
    close(h[0][1], 1. / 15., 2e-16);
}
