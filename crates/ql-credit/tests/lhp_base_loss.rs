use ql_ad::Dual2;
use ql_credit::vasicek_lhp_closed_form_base_tranche_loss as base;
use ql_math::{gauss_kronrod_integrate, inv_norm_cdf, norm_cdf, norm_pdf};

fn close(x: f64, y: f64, tol: f64) {
    assert!((x - y).abs() <= tol, "{x:.17e} vs {y:.17e}, tol {tol:e}");
}
fn relative(x: f64, y: f64, eps: f64) {
    close(x, y, eps * y.abs());
}

#[test]
fn the_base_leg_is_capped_loss_even_in_singular_limits() {
    assert_eq!(base(0.10, 0.40, 0.05, 0.), 0.05);
    assert_eq!(base(1., 0.4, 0.12, 0.26), 0.12);
    for p in [0., 0.03, 0.53, 1.] {
        for r in [0., 0.27, 0.6, 1.] {
            let l = 1. - r;
            for k in [0., 0.03, 0.19, 0.6, 1.] {
                close(base(p, r, k, 0.), f64::min(k, l * p), 1e-16);
                close(base(p, r, k, 1.), p * f64::min(k, l), 1e-16);
            }
            assert_eq!(base(p, r, 1., 0.29), l * p);
        }
    }
    let mut x = [0.35, 0.4, 0.12, 0.25];
    for j in 0..4 {
        for bad in [-0.01, f64::INFINITY, f64::NAN] {
            let v = x[j];
            x[j] = bad;
            assert!(base(x[0], x[1], x[2], x[3]).is_nan());
            x[j] = v;
        }
    }
}

#[test]
fn independent_conditional_factor_quadrature_and_tail_order() {
    let r = 0.4;
    let l = 1. - r;
    for p in [0.02, 0.18, 0.62] {
        for corr in [0.04_f64, 0.41, 0.87] {
            let a = inv_norm_cdf(p);
            let v = corr.sqrt();
            let s = (1. - corr).sqrt();
            let (mut prev_k, mut prev_el, mut slope) = (0., 0., 1.);
            for k in [0.012, 0.065, 0.17, 0.38, 0.57] {
                let z = (a - s * inv_norm_cdf(k / l)) / v;
                let density = |x: f64| l * norm_pdf(x) * norm_cdf((a - v * x) / s);
                let want = k * norm_cdf(z)
                    + gauss_kronrod_integrate(density, z.max(-13.), 13., 2e-14, 4000).unwrap();
                let x = base(p, r, k, corr);
                close(x, want, 2e-12);
                let next = (x - prev_el) / (k - prev_k);
                assert!(next >= 0. && next <= slope + 2e-13);
                (prev_k, prev_el, slope) = (k, x, next);
            }
        }
    }
}

#[test]
fn sparse_loss_and_live_tail_risk_are_not_flattened_by_a_quantile_floor() {
    type J = Dual2<2>;
    // 75-digit independent split E[min(K,LGD p(Z))] integration.
    for (p, k, r, want, dk, dp) in [
        (
            0.1,
            1e-17,
            0.81,
            9.966666193641777e-18,
            0.9961039453452708,
            6.360707795525604e-19,
        ),
        (
            1e-18,
            3e-19,
            0.37,
            1.0715000157692753e-21,
            0.002_064_271_857_572_445,
            0.0005851877928819225,
        ),
        (
            1e-30,
            1e-24,
            0.8,
            7.799752126133316e-39,
            4.87563088879537e-15,
            5.883721539251055e-9,
        ),
    ] {
        let v = base(
            J::variable(p, 0),
            J::from_value(0.4),
            J::variable(k, 1),
            J::from_value(r),
        );
        relative(v.val, want, 2e-12);
        relative(v.d1[0], dp, 2e-12);
        relative(v.d1[1], dk, 2e-12);
        assert!(v.d2[1][1] <= 0. && v.d2[0][1] >= 0.);
    }
    let tiny = base(
        J::variable(1e-306, 0),
        J::from_value(0.),
        J::variable(1e-306, 1),
        J::from_value(0.95),
    );
    assert_eq!(tiny.val, 0.); // both-loss probability underflows, its sensitivities do not
    assert!(tiny.d1.iter().all(|&d| d > 0. && d.is_finite()));
    // Deep in the linear branches to binary64 precision, but not zero.
    relative(base(1e-300, 0.4, 0.06, 0.26), 0.6e-300, 3e-14);
    relative(base(0.1, 0.4, 1e-290, 0.81), 1e-290, 3e-14);
}

#[test]
fn smooth_first_second_and_branch_tangents() {
    type J = Dual2<4>;
    let (p, r, k, rho) = (0.12_f64, 0.34_f64, 0.078_f64, 0.37_f64);
    let l = 1. - r;
    let v = base(
        J::variable(p, 0),
        J::variable(r, 1),
        J::variable(k, 2),
        J::variable(rho, 3),
    );
    let a = inv_norm_cdf(p);
    let b = inv_norm_cdf(k / l);
    let s = (1. - rho).sqrt();
    let u = (b - s * a) / rho.sqrt();
    let z = (a - s * b) / rho.sqrt();
    close(v.d1[0], l * norm_cdf(u), 3e-13);
    close(v.d1[2], norm_cdf(z), 3e-13);
    close(v.d1[1], (k * v.d1[2] - v.val) / l, 3e-13);
    close(
        v.d1[3],
        -l * norm_pdf(a) * norm_pdf(u) / (2. * s * rho.sqrt()),
        3e-13,
    );
    close(v.d2[0][2], norm_pdf(z) / (rho.sqrt() * norm_pdf(a)), 2e-11);
    close(
        v.d2[2][2],
        -s * norm_pdf(z) / (l * rho.sqrt() * norm_pdf(b)),
        2e-11,
    );
    let bump = |j: usize, x: f64| {
        let mut v = [p, r, k, rho];
        v[j] += x;
        base(v[0], v[1], v[2], v[3])
    };
    for j in 0..4 {
        close(v.d1[j], (bump(j, 1e-6) - bump(j, -1e-6)) / 2e-6, 9e-10);
        close(
            v.d2[j][j],
            (bump(j, 1e-4) - 2. * v.val + bump(j, -1e-4)) / 1e-8,
            3e-6,
        );
    }
    let b = base(
        J::variable(0.25, 0),
        J::variable(0.5, 1),
        J::variable(0.2, 2),
        J::variable(0., 3),
    );
    assert_eq!(b.val, 0.125);
    assert_eq!(&b.d1[..3], &[0.5, -0.25, 0.]);
    assert!(b.d1[3].is_nan());
    let p0 = base(
        J::variable(1., 0),
        J::variable(0.4, 1),
        J::variable(0.05, 2),
        J::from_value(0.4),
    );
    assert_eq!(p0.val, 0.05);
    assert!(p0.d1[0].is_nan());
    assert_eq!(p0.d1[2], 1.);
}

#[test]
fn tiny_correlation_at_the_deterministic_kink_retains_its_time_value_and_risk() {
    // With p=K/LGD=1/2, the positive orthant probability is known exactly.
    type J = Dual2<1>;
    for rho in [1e-24_f64, 1e-16, 1e-10, 0.2, 0.8] {
        let v = base(
            J::from_value(0.5),
            J::from_value(0.),
            J::from_value(0.5),
            J::variable(rho, 0),
        );
        let root = (rho * (1. - rho)).sqrt();
        close(
            v.val,
            0.5 - rho.sqrt().asin() / std::f64::consts::TAU,
            2e-15,
        );
        relative(v.d1[0], -0.5 / (std::f64::consts::TAU * root), 5e-14);
        relative(
            v.d2[0][0],
            0.25 * (1. - 2. * rho) / (std::f64::consts::TAU * root.powi(3)),
            6e-14,
        );
    }
    type D = Dual2<2>;
    for rho in [0., 0.26, 0.81] {
        let a = base(
            D::from_value(0.2),
            D::variable(0.4, 0),
            D::variable(0.6, 1),
            D::from_value(rho),
        );
        assert_eq!(a.d1, [-0.2, 0.]); // no atom at full LGD
        assert_eq!(a.d2[1][1].is_nan(), rho > 0.5);
    }
    let missing = base(
        D::from_value(0.2),
        D::from_value(0.4),
        D {
            val: 0.2,
            d1: [0., 0.],
            d2: [[f64::NAN, 0.], [0., 0.]],
        },
        D::from_value(0.26),
    );
    assert!(missing.val.is_nan());
}

#[test]
fn okane_mapping_differences_two_base_legs_not_two_excess_legs() {
    use ql_credit::{
        OKaneBespokeBaseCorrelationSpec, price_okane_bespoke_tranche_and_student_t_basket,
    };
    let spec = OKaneBespokeBaseCorrelationSpec {
        index_detachments: vec![0.03, 0.12],
        index_base_correlations: vec![0.; 2],
        index_expected_loss: 0.06,
        bespoke_hazard_rates: vec![-0.9_f64.ln() / 5.; 3],
        bespoke_recovery_rate: 0.4,
        bespoke_attachment: 0.04,
        bespoke_detachment: 0.09,
        strike_mapping_exponent_gamma: 1.,
        student_t_dof_nu: 6.,
        maturity: 5.,
        risk_free_rate: 0.03,
    };
    let v = price_okane_bespoke_tranche_and_student_t_basket(&spec);
    close(v.bespoke_expected_loss, 0.06, 5e-16);
    close(
        v.bespoke_tranche_expected_loss_lhp,
        (0.06 - 0.04) / (0.09 - 0.04),
        2e-15,
    );
    assert!(v.bespoke_tranche_par_spread_bps > 0.);
}
