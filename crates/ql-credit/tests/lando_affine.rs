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
    assert_eq!(r.risky_corporate_bond_price, J::from_value(1.));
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
