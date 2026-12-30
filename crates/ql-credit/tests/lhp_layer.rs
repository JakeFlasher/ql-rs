use ql_ad::{Dual2, Jet1, Real};
use ql_credit::{
    TrancheError, gaussian_lhp_expected_tranche_loss as legacy,
    gaussian_lhp_expected_tranche_loss_fraction as fraction,
    gaussian_lhp_expected_tranche_loss_notional as cash,
    try_gaussian_lhp_expected_tranche_loss as layer,
    try_gaussian_lhp_expected_tranche_loss_fraction as share,
};

fn relative(x: f64, expected: f64, tol: f64) {
    assert!(
        (x - expected).abs() <= tol * expected.abs() + f64::from_bits(3),
        "{x:.17e} vs {expected:.17e}"
    );
}

#[test]
fn conditional_factor_integrals_range_from_deep_senior_to_nearly_deterministic() {
    // Independent high-precision integration on the two factor cuts.
    for (p, rho, a, d, el) in [
        (0.017, 0.02, 0.04, 0.19, 3.2106004358389415e-7),
        (0.001, 0.81, 0.03, 0.07, 1.401852922238561e-4),
        (0.02, 1_f64.next_down(), 0.04, 0.19, 0.0030000000809031566),
        (1e-92, 0.75, 0.04, 0.19, 1.1016559314994945e-115),
        (
            0.2,
            0.07,
            0.75_f64.next_down(),
            0.75,
            5.959509643081076e-256,
        ),
        (
            0.007,
            1e-32,
            0.00525,
            0.00525_f64.next_up(),
            2.8662440757799385e-19,
        ),
        (1e-280, 0.96, 0.5, 0.5_f64.next_up(), 1.13245946728811e-309),
        (1e-100, 0.5, 1e-222, 1e-201, 5.869786178324281e-202),
        (1e-280, 0.95, 0., 1e-12, 6.380707327569603e-281),
    ] {
        let v = layer(p, 0.25, rho, a, d).unwrap();
        relative(v, el, 2e-12);
        relative(share(p, 0.25, rho, a, d).unwrap(), el / (d - a), 2e-12);
        assert_eq!(v, legacy(p, 0.25, rho, a, d));
    }
}

#[test]
fn layers_partition_the_mean_and_scale_with_pool_severity() {
    let ks = [0., 0.015, 0.03, 0.07, 0.30, 0.75, 0.9, 1.];
    for p in [0.017, 0.45, 0.95] {
        for rho in [0., 1e-12, 0.11, 0.79, 1.] {
            let mut sum = 0.;
            for k in ks.windows(2) {
                let v = layer(p, 0.25, rho, k[0], k[1]).unwrap();
                relative(
                    layer(p, 0.625, rho, k[0] * 0.5, k[1] * 0.5).unwrap(),
                    v * 0.5,
                    4e-13,
                );
                sum += v;
            }
            relative(sum, p * 0.75, 3e-13);
        }
    }
}

#[test]
fn nested_equity_and_senior_risk_match_the_gaussian_quadrant_law() {
    type J = Jet1<Dual2<1>>;
    let c = J::from_f64;
    // At very small rho, sqrt(1 - rho) rounds to one.
    for r in [1e-120_f64, 1e-32, 1e-5, 0.2, 0.75, 0.99] {
        let rho = J::variable(Dual2::variable(r, 0));
        let equity = layer(c(0.5), c(0.4), rho, c(0.), c(0.3)).unwrap();
        let senior = layer(c(0.5), c(0.4), rho, c(0.3), c(1.)).unwrap();
        // E[min(L,0.3)] = 0.6 (1/4 + asin(sqrt(1-rho)) / (2π)).
        let v = r * (1. - r);
        let first = -0.6 / (4. * std::f64::consts::PI * v.sqrt());
        let second = -first * (1. - 2. * r) / (2. * v);
        let third = first * (1. + 0.75 * (1. - 2. * r).powi(2) / v) / v;
        for value in [equity, -senior] {
            relative(value.dv.val, first, 1e-12);
            relative(value.dv.d1[0], second, 1e-12);
            relative(value.dv.d2[0][0], third, 1e-11);
        }
    }
}

#[test]
fn adjacent_strikes_retain_the_risk_of_the_limiting_tail_probability() {
    type J = Jet1<Dual2<1>>;
    let c = J::from_f64;
    let p = J::variable(Dual2::variable(0.1, 0));
    let a = 0.03_f64;
    let value = share(p, c(0.4), c(0.15), c(a), c(a.next_up())).unwrap();
    let b = ql_math::inv_norm_cdf(a / 0.6);
    let tail = ((ql_math::inv_norm_cdf(p) - 0.85_f64.sqrt() * b) / 0.15_f64.sqrt()).norm_cdf();
    relative(value.dv.val, tail.dv.val, 1e-12);
    relative(value.dv.d1[0], tail.dv.d1[0], 1e-11);
    relative(value.dv.d2[0][0], tail.dv.d2[0][0], 1e-10);

    // At PD = rho = 1/2, L is uniform on [0, LGD].
    let recovery = J::variable(Dual2::variable(0.4, 0));
    let flat = share(c(0.5), recovery, c(0.5), c(a), c(a.next_up())).unwrap();
    relative(flat.dv.d2[0][0], -6. * a / 0.6_f64.powi(4), 1e-11);
}

#[test]
fn one_payment_base_correlation_inverts_the_quadrant_quote() {
    use ql_credit::{BaseCorrelationTrancheQuote, try_bootstrap_base_correlation_curve};
    use std::f64::consts::{LN_2, PI};
    type J = Jet1<Dual2<1>>;
    let c = J::from_f64;
    let upfront = J::variable(Dual2::variable(0.8, 0));
    let quote = BaseCorrelationTrancheQuote {
        attachment: 0.,
        detachment: 0.3,
        running_spread: c(0.),
        upfront,
    };
    let fit =
        try_bootstrap_base_correlation_curve(&[quote], c(LN_2), c(0.4), c(0.), &[1.]).unwrap();
    let rho = fit.base_correlations[0];
    // With no premium and no discounting, upfront = 1/2 + asin(sqrt(1-rho))/π.
    let theta = 0.3 * PI;
    relative(rho.v.val, theta.cos().powi(2), 1e-12);
    relative(rho.dv.val, -PI * (2. * theta).sin(), 1e-11);
    relative(rho.dv.d1[0], -2. * PI.powi(2) * (2. * theta).cos(), 1e-10);
    relative(rho.dv.d2[0][0], 4. * PI.powi(3) * (2. * theta).sin(), 1e-9);
}

#[test]
fn fractions_and_currency_do_not_require_representable_raw_loss() {
    let a = 0.03;
    let d = 0.03_f64.next_up();
    assert_eq!(fraction(0.65, 0.4, 0., a, d), 1.);
    assert_eq!(fraction(0.2, 0.4, 1., a, d), 0.2);
    let p = 1e-310;
    for (rho, frac, n, c) in [
        (1., p, 1e20, 3.46944695195360e-308),
        (0.9999, 1.80174673e-310, 1e308, 6.2510646102193e-20),
        (0.51, 0., 1e308, 1.3420317860373e-277),
    ] {
        assert_eq!(legacy(p, 0.25, rho, a, d), 0.);
        relative(fraction(p, 0.25, rho, a, d), frac, 5e-8);
        relative(cash(p, 0.25, rho, a, d, n), c, 3e-12);
        relative(cash(p, 0.25, rho, a, d, -n), -c, 3e-12);
    }
}

#[test]
fn normal_density_and_centered_width_propagate_first_and_second_risk() {
    type J = Dual2<4>;
    let r = J::from_value(0.25);
    for (p, rho, a, d, ep, er, err, epd, era) in [
        (
            0.007,
            1e-32,
            0.00525,
            0.00525_f64.next_up(),
            0.15894905401642068,
            6.693589491868286e12,
            -9.12153072265904e44,
            -2.0248190119046554e17,
            1.1237924511347927e31,
        ),
        (
            0.3,
            1e-32,
            0.225_f64.next_down(),
            0.225,
            0.30405215982865597,
            -0.016168299477850152,
            9.363072219323087e29,
            -9.95895381954322e15,
            9.213883193029607e30,
        ),
    ] {
        let x = layer(J::new(p, 0), r, J::new(rho, 1), J::new(a, 2), J::new(d, 3)).unwrap();
        for (u, w) in [
            (x.d1[0], ep),
            (x.d1[1], er),
            (x.d2[1][1], err),
            (x.d2[0][2], epd),
            (x.d2[1][3], era),
        ] {
            relative(u, w, 5e-13);
        }
    }
    type D = Dual2<1>;
    // Opposite strike shocks move width while leaving the exact center fixed.
    for (p, r, rho, a, d, first, second) in [
        (
            0.15,
            0.55,
            0.3,
            0.2,
            0.2_f64.next_up(),
            -5.892918144407197e-17,
            4.246295033484334,
        ),
        (
            0.3,
            0.25,
            1e-32,
            0.225_f64.next_down(),
            0.225,
            -0.1852887626646131,
            9.57003417149949e15,
        ),
    ] {
        let z = share(
            D::from_value(p),
            D::from_value(r),
            D::from_value(rho),
            D::new(a, 0),
            D {
                val: d,
                d1: [-1.],
                d2: [[0.]],
            },
        )
        .unwrap();
        relative(z.d1[0], first, 5e-13);
        relative(z.d2[0][0], second, 5e-13);
    }
}

#[test]
fn checked_law_distinguishes_invalid_inputs_and_singular_active_risk() {
    assert_eq!(
        layer(0.04, -0.2, 0.31, 0.03, 0.07),
        Err(TrancheError::Domain)
    );
    assert_eq!(share(0.04, 0.2, 0.3, 0.08, 0.07), Err(TrancheError::Domain));
    assert_eq!(layer(0.04, 0.2, 0.3, 0.07, 0.07), Ok(0.));
    assert_eq!(legacy(-0.2, 0.4, 0.3, 0.03, 0.07), 0.);
    type D = Dual2<1>;
    let c = D::from_value;
    assert_eq!(
        layer(c(0.2), c(0.4), D::new(0., 0), c(0.03), c(0.07)),
        Err(TrancheError::UndefinedRisk)
    );
    let full = layer(D::new(0.2, 0), c(0.4), c(0.), c(0.), c(1.)).unwrap();
    assert_eq!(full.d1, [0.6]);
    assert_eq!(full.d2, [[0.]]);
}

#[test]
fn almost_sure_occupancy_retains_shortfall_risk() {
    type J = Dual2<3>;
    let c = J::from_value;
    let v = share(
        c(0.5),
        J::new(0.25, 2),
        c(0.015),
        J::new(0.03, 0),
        J::new(0.07, 1),
    )
    .unwrap();
    // The fraction rounds to one, not its derivatives. Integrate the missing
    // loss on the reflected normal factor to obtain these partials.
    assert_eq!(v.val, 1.);
    for (x, y) in v.d1.into_iter().zip([
        -4.412191240582695e-27,
        -1.2184801541047695e-25,
        -1.1548969087934491e-26,
    ]) {
        relative(x, y, 5e-13);
    }
}

#[test]
fn independent_base_correlation_quotes_reprice() {
    use ql_credit::{
        BaseCorrelationTrancheQuote as Quote, try_bootstrap_base_correlation_curve as boot,
    };
    // Actual GaussianLHPLossModel base legs on nine ACT/365 dates, not quotes
    // manufactured from this implementation or a single mezzanine correlation.
    let times = [31, 98, 221, 365, 487, 706, 905, 1201, 1445].map(|d| f64::from(d) / 365.);
    let quotes = [
        (0., 0.02, 0.035, 0.9659133405610759),
        (0.02, 0.06, 0.047, 0.646897317582059),
        (0.06, 0.12, 0.059, 0.009922246080965268),
        (0.12, 0.30, 0.071, -0.23030727278409266),
    ]
    .map(|(attachment, detachment, running_spread, upfront)| Quote {
        attachment,
        detachment,
        running_spread,
        upfront,
    });
    let book = boot(&quotes, 0.055, 0.4, 0.017, &times).unwrap();
    for (rho, expected) in book
        .base_correlations
        .into_iter()
        .zip([0.13, 0.27, 0.54, 0.956])
    {
        assert!((rho - expected).abs() < 2e-9);
    }
}

#[test]
fn zero_correlation_fraction_does_not_round_through_the_pool_loss() {
    type J = Dual2<1>;
    let c = J::from_value;
    for width in [f64::from_bits(1), f64::from_bits(3), 1e-300, 0.1] {
        let v = share(c(width), J::variable(0.5, 0), c(0.), c(0.), c(width)).unwrap();
        relative(v.val, 0.5, 1e-14);
        relative(v.d1[0], -1., 1e-14);
        assert_eq!(v.d2[0][0], 0.);
    }
    let tiny = f64::from_bits(1);
    let v = share(
        c(3. * tiny),
        J::variable(0.5, 0),
        c(0.),
        c(tiny),
        c(3. * tiny),
    )
    .unwrap();
    assert_eq!((v.val, v.d1[0]), (0.25, -1.5));
    let p = J {
        val: tiny,
        d1: [1e200],
        d2: [[0.]],
    };
    let v = share(p, c(0.5), c(0.), c(0.), c(0.25)).unwrap();
    assert_eq!((v.val, v.d1[0]), (2. * tiny, 2e200));
}

#[test]
fn failed_lhp_risk_rewinds_the_tape() {
    use ql_ad::{Real, TapeScope, TapeVar};
    let _guard = TapeScope::guard_with_hessian();
    let x = TapeScope::with_active(|t| t.input(0.));
    let c = TapeVar::from_f64;
    TapeScope::set_mark();
    let state = || TapeScope::with_active(|t| (t.len(), t.mark()));
    let before = state();
    assert!(matches!(
        layer(c(0.02), c(0.4), c(0.2), x, c(0.1)),
        Err(TrancheError::UndefinedRisk)
    ));
    assert_eq!(state(), before);
    assert!(matches!(
        share(c(0.02), c(0.4), c(0.2), x, c(0.1)),
        Err(TrancheError::UndefinedRisk)
    ));
    assert_eq!(state(), before);
    assert_eq!(share(c(0.02), c(0.4), c(0.2), x, x).unwrap().val, 0.);
    assert_eq!(state(), before);
    // Neither a shared strike nor a rejected quote needs an active LGD.
    assert_eq!(share(c(0.02), x, c(0.2), x, x).unwrap().val, 0.);
    assert_eq!(state(), before);
    let bad = ql_credit::vasicek_lhp_closed_form_base_tranche_loss(c(-0.02), x, c(0.03), c(0.2));
    assert!(bad.val.is_nan());
    assert_eq!(state(), before);
    let v = layer(x + 0.02, c(0.4), c(0.), c(0.), c(1.)).unwrap();
    assert_eq!(TapeScope::gradient_from(v).gradient(x), 0.6);
}

#[test]
fn positive_share_on_first_two_subnormal_loss_units() {
    // Independent high-precision integration of P(loss > strike) over [p,2p].
    let p = f64::from_bits(1);
    for (rho, expected) in [
        (0.1, 1.7849290277513188e-10),
        (0.5, 1.5795262013095026e-57),
        (0.75, 1.233647736475153e-109),
        (0.99, 1.3939367283049902e-265),
    ] {
        relative(share(p, 0., rho, p, 2. * p).unwrap(), expected, 3e-12);
        assert_eq!(layer(p, 0., rho, p, 2. * p).unwrap(), 0.);
    }
}
