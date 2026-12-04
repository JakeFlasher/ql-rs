use ql_ad::Dual2;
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
