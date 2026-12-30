use ql_ad::{Dual, Dual2, Real};
use ql_models::{
    Complex, PiecewiseTimeDependentHestonModel, PtdHestonPiece,
    variance_window_transform::CirVarianceWindow,
};
fn p(kappa: f64, theta: f64, sigma_v: f64) -> PtdHestonPiece<f64> {
    PtdHestonPiece {
        kappa,
        theta,
        sigma_v,
        rho: 0.2,
    }
}
#[test]
fn conditional_piecewise_variance_law_and_centered_moments() {
    let m = PiecewiseTimeDependentHestonModel::new(
        0.8,
        vec![0., 0.45, 0.90, 1.4],
        vec![p(1.2, 0.04, 0.33), p(0.22, 0.06, 0.83), p(2.3, 0.021, 0.11)],
    );
    let w = CirVarianceWindow::new(&m, 0.032, 0.2, 0.3, 1.17).unwrap();
    let u = Complex::from_f64(11., 4.);
    let f = w.log_laplace(u).unwrap();
    let c = w.centered_log_laplace(u).unwrap();
    // Independent high-precision product of 2x2 matrix exponentials, with *no*
    // killing potential in the initial interval [.2,.3).
    for (x, y) in [
        (w.mean(), 0.029708897610591524),
        (w.variance(), 0.002315833194569274),
        (f.re, -0.24462501140643429),
        (f.im, -0.06714190526650465),
        (c.re, 0.08217286231007248),
        (c.im, 0.05169368517586144),
    ] {
        assert!((x - y).abs() < 4e-15, "{x} vs {y}")
    }
    assert!(w.flat_lower_tail());
    assert!(w.log_laplace(Complex::from_f64(-0.2, 0.)).unwrap().re > 0.);
    assert!(matches!(
        w.log_laplace(Complex::from_f64(-1e4, 0.)),
        Err(ql_models::variance_window_transform::VarianceWindowTransformError::MomentExplosion)
    ));
    let zero = CirVarianceWindow::new(&m, 0.032, 0.2, 0.3, 0.3).unwrap();
    assert_eq!(zero.mean(), 0.);
    assert_eq!(zero.standard_deviation(), 0.);
    assert_eq!(zero.log_laplace(u).unwrap(), Complex::zero());
}

#[test]
fn riccati_zero_discriminant_dual2_and_small_sigma_extreme_frequency_centered_laplace() {
    // M1: Smooth Dual and Dual2 derivatives right at d^2 = 0 (psi_z = -1) and d^2 = ±2e-12.
    let eval_f64 = |kappa: f64, u_re: f64, u_im: f64| {
        let m = PiecewiseTimeDependentHestonModel::new(
            0.3,
            vec![0., 1.],
            vec![PtdHestonPiece {
                kappa,
                theta: 0.4,
                sigma_v: 1.0,
                rho: 0.0,
            }],
        );
        let w = CirVarianceWindow::new(&m, 0.3, 0., 0., 1.).unwrap();
        w.log_laplace(Complex::from_f64(u_re, u_im)).unwrap()
    };
    let eps = 1e-4;
    for (u_re, u_im) in [(-0.5, 0.0), (-0.5 + 1e-12, 0.0), (-0.5, 1e-12)] {
        let k_d1 = Dual::<1>::variable(1.0, 0);
        let m_d1 = PiecewiseTimeDependentHestonModel::new(
            Dual::from_f64(0.3),
            vec![0., 1.],
            vec![PtdHestonPiece {
                kappa: k_d1,
                theta: Dual::from_f64(0.4),
                sigma_v: Dual::from_f64(1.0),
                rho: Dual::from_f64(0.0),
            }],
        );
        let w_d1 = CirVarianceWindow::new(&m_d1, Dual::from_f64(0.3), 0., 0., 1.).unwrap();
        let z_d1 = w_d1.log_laplace(Complex::from_f64(u_re, u_im)).unwrap();

        let k_d2 = Dual2::<1>::variable(1.0, 0);
        let m_d2 = PiecewiseTimeDependentHestonModel::new(
            Dual2::from_f64(0.3),
            vec![0., 1.],
            vec![PtdHestonPiece {
                kappa: k_d2,
                theta: Dual2::from_f64(0.4),
                sigma_v: Dual2::from_f64(1.0),
                rho: Dual2::from_f64(0.0),
            }],
        );
        let w_d2 = CirVarianceWindow::new(&m_d2, Dual2::from_f64(0.3), 0., 0., 1.).unwrap();
        let z_d2 = w_d2.log_laplace(Complex::from_f64(u_re, u_im)).unwrap();

        let f0 = eval_f64(1.0, u_re, u_im);
        let fp = eval_f64(1.0 + eps, u_re, u_im);
        let fm = eval_f64(1.0 - eps, u_re, u_im);
        let d1_re_fd = (fp.re - fm.re) / (2.0 * eps);
        let d2_re_fd = (fp.re - 2.0 * f0.re + fm.re) / (eps * eps);
        assert!((z_d1.re.val - f0.re).abs() < 1e-14);
        assert!((z_d1.re.d[0] - d1_re_fd).abs() < 1e-8);
        assert!((z_d2.re.d1[0] - d1_re_fd).abs() < 1e-8);
        assert!(
            (z_d2.re.d2[0][0] - d2_re_fd).abs() < 1e-7,
            "u=({u_re},{u_im}): ad={} vs fd={d2_re_fd}",
            z_d2.re.d2[0][0]
        );
    }

    // M2: sigma_v = 1e-6 near -0.99 * l_crit and at high imaginary frequency.
    let m_small =
        PiecewiseTimeDependentHestonModel::new(0.04, vec![0., 1.], vec![p(1.0, 0.04, 1e-6)]);
    let w_small = CirVarianceWindow::new(&m_small, 0.04, 0., 0., 1.).unwrap();
    let mut lo = 1e12_f64;
    let mut hi = 2e13_f64;
    for _ in 0..60 {
        let mid = 0.5 * (lo + hi);
        if w_small.log_laplace(Complex::from_f64(-mid, 0.0)).is_ok() {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    let u_near_pole = Complex::from_f64(-0.99 * lo, 0.0);
    let c_pole = w_small.centered_log_laplace(u_near_pole).unwrap();
    let ref_pole = w_small.log_laplace(u_near_pole).unwrap() + u_near_pole * w_small.mean();
    assert!((c_pole.re - ref_pole.re).abs() <= 1e-12 * ref_pole.re.abs());

    let u_high_im = Complex::from_f64(0.0, 1e13);
    let c_im = w_small.centered_log_laplace(u_high_im).unwrap();
    let ref_im = w_small.log_laplace(u_high_im).unwrap() + u_high_im * w_small.mean();
    assert!((c_im.re - ref_im.re).abs() <= 1e-12 * ref_im.re.abs().max(1.0));
    assert!((c_im.im - ref_im.im).abs() <= 1e-12 * ref_im.im.abs().max(1.0));
}

#[test]
fn forward_window_keeps_the_random_entry_state_after_fast_reversion() {
    // V is frozen on [1,2], hence I=V_1. Before 1, E[V]=θ and
    // Var(V_1)=θ ξ² (1−exp(−2κ))/(2κ). At these speeds the centered
    // log-Laplace transform at 1 differs from Var(V_1)/2 by O(κ^-2).
    for k in [1e6, 1e16, 1e20, 1e100, 1e200] {
        let model = PiecewiseTimeDependentHestonModel::new(
            0.04,
            vec![0., 1., 2.],
            vec![p(k, 0.04, 0.5), p(0., 0., 0.)],
        );
        let w = CirVarianceWindow::new(&model, 0.04, 0., 1., 2.).unwrap();
        let variance = 0.005 / k;
        assert!(
            (w.variance() / variance - 1.).abs() < 5e-14,
            "k={k} v={}",
            w.variance()
        );
        assert!((w.standard_deviation() / variance.sqrt() - 1.).abs() < 5e-14);
        if k >= 1e16 {
            let z = w.centered_log_laplace(Complex::one()).unwrap();
            assert!(
                (z.re / (variance * 0.5) - 1.).abs() < 1e-12,
                "k={k} z={z:?}"
            );
        }
    }
    let c = Dual2::<1>::from_value;
    let piece = |k, sigma| PtdHestonPiece {
        kappa: k,
        theta: c(0.04),
        sigma_v: c(sigma),
        rho: c(0.),
    };
    let k = Dual2::variable(1., 0) * 1e20;
    let model = PiecewiseTimeDependentHestonModel::new(
        c(0.04),
        vec![0., 1., 2.],
        vec![piece(k, 0.5), piece(c(0.), 0.)],
    );
    let w = CirVarianceWindow::new(&model, c(0.04), 0., 1., 2.).unwrap();
    let v = w.variance();
    assert!((v.d1[0] / 5e-23 + 1.).abs() < 1e-13 && (v.d2[0][0] / 1e-22 - 1.).abs() < 1e-13);
}

#[test]
fn null_windows_ignore_inaccessible_poles_and_keep_active_boundaries() {
    let model = PiecewiseTimeDependentHestonModel::new(0., vec![0., 1.], vec![p(0., 0., 1.)]);
    let w = CirVarianceWindow::new(&model, 0., 0., 0., 1.).unwrap();
    for u in [Complex::from_f64(-10., 0.), Complex::from_f64(0., 1e200)] {
        assert_eq!(w.log_laplace(u).unwrap(), Complex::zero());
        assert_eq!(w.centered_log_laplace(u).unwrap(), Complex::zero());
    }
    let c = Dual::<1>::from_value;
    let active = Dual::variable(0., 0);
    let model = PiecewiseTimeDependentHestonModel::new(
        c(0.),
        vec![0., 1.],
        vec![PtdHestonPiece {
            kappa: c(0.),
            theta: c(0.),
            sigma_v: c(1.),
            rho: c(0.),
        }],
    );
    let w = CirVarianceWindow::new(&model, active, 0., 0., 1.).unwrap();
    assert!(w.active_absorbing_boundary());
    let z = w.log_laplace(Complex::one()).unwrap();
    let slope = -2f64.sqrt() * (0.5 * 2f64.sqrt()).tanh();
    assert!((z.re.d[0] - slope).abs() < 2e-15);
    assert!(w.log_laplace(Complex::from_f64(-10., 0.)).is_err());
}

#[test]
fn laplace_keeps_linear_phase_and_small_diffusion_at_high_frequency() {
    for sigma in [0., 1e-200] {
        let model =
            PiecewiseTimeDependentHestonModel::new(0.04, vec![0., 1.], vec![p(0., 0., sigma)]);
        let w = CirVarianceWindow::new(&model, 0.04, 0., 0., 1.).unwrap();
        let u = Complex::from_f64(0., 1e200);
        let z = w.log_laplace(u).unwrap();
        let target = if sigma > 0. { -0.04 / 6. } else { 0. };
        assert!((z.re - target).abs() < 1e-15);
        assert!((z.im / 1e200 + 0.04).abs() < 1e-15);
        let z = w
            .centered_log_laplace(Complex::from_f64(-1e200, 0.))
            .unwrap();
        assert!((z.re + target).abs() < 1e-15);
    }
}

#[test]
fn failed_cir_window_construction_and_moment_trials_restore_tape() {
    use ql_ad::{TapeScope, TapeVar};
    let _guard = TapeScope::guard_with_hessian();
    let sigma = TapeScope::with_active(|t| t.input(1.));
    let c = TapeVar::from_f64;
    let nodes = || TapeScope::with_active(|t| t.len());
    let model = |s| {
        PiecewiseTimeDependentHestonModel::new(
            c(0.04),
            vec![0., 0.9, 1.],
            vec![
                PtdHestonPiece {
                    kappa: c(0.),
                    theta: c(0.),
                    sigma_v: s,
                    rho: c(0.)
                };
                2
            ],
        )
    };
    let huge = model(sigma * 1e200);
    let before = nodes();
    assert!(CirVarianceWindow::new(&huge, c(0.04), 0., 0., 1.).is_err());
    assert_eq!(nodes(), before);
    let w = CirVarianceWindow::new(&model(sigma), c(0.04), 0., 0., 1.).unwrap();
    let before = nodes();
    let u = Complex::from_f64(-10., 0.);
    assert!(w.log_laplace(u).is_err());
    assert_eq!(nodes(), before);
    assert!(w.centered_log_laplace(u).is_err());
    assert_eq!(nodes(), before);
}

#[test]
fn short_correlation_clock_retains_normalized_integral_and_zero_diffusion_risk() {
    // At stationarity, ξ√θ/κ is the leading standard deviation of
    // ∫₀¹ V dt, with Gaussian limit after this normalization.
    for k in [1e20, 1e155, 1e200, 1e300] {
        let model =
            PiecewiseTimeDependentHestonModel::new(0.04, vec![0., 1.], vec![p(k, 0.04, 0.5)]);
        let w = CirVarianceWindow::new(&model, 0.04, 0., 0., 1.).unwrap();
        let width = 0.1 / k;
        assert!((w.standard_deviation() / width - 1.).abs() < 5e-14);
        let z = w
            .centered_log_laplace(Complex::from_f64(0., 1. / width))
            .unwrap();
        assert!(
            (z.re + 0.5).abs() < 5e-14 && z.im.abs() < 5e-14,
            "{k} {z:?}"
        );
        assert!((w.log_laplace(Complex::one()).unwrap().re + 0.04).abs() < 1e-15);
    }
    let c = Dual2::<1>::from_value;
    let model = PiecewiseTimeDependentHestonModel::new(
        c(0.04),
        vec![0., 1.],
        vec![PtdHestonPiece {
            kappa: c(0.),
            theta: c(0.),
            sigma_v: Dual2::variable(0., 0),
            rho: c(0.),
        }],
    );
    let w = CirVarianceWindow::new(&model, c(0.04), 0., 0., 1.).unwrap();
    assert!(w.active_zero_diffusion());
    for z in [
        w.log_laplace(Complex::one()).unwrap(),
        w.centered_log_laplace(Complex::one()).unwrap(),
    ] {
        assert!((z.re.d2[0][0] - 0.04 / 3.).abs() < 2e-15);
    }
}

#[test]
fn deterministic_pre_window_preserves_the_post_decay_state_for_the_transform() {
    // At time one, V = exp(−800) × 10^300. The second interval has no
    // immigration and its integrated-variance exponent is −√2 tanh(1/√2).
    let model = PiecewiseTimeDependentHestonModel::new(
        1e300,
        vec![0., 1., 2.],
        vec![p(800., 0., 0.), p(0., 0., 1.)],
    );
    let w = CirVarianceWindow::new(&model, model.v0, 0., 1., 2.).unwrap();
    let mean = 3.667_874_584_177_687e-48;
    let d = -2f64.sqrt() * std::f64::consts::FRAC_1_SQRT_2.tanh();
    assert!((w.mean() / mean - 1.).abs() < 1e-14);
    assert!((w.log_laplace(Complex::one()).unwrap().re / mean - d).abs() < 2e-14);
    assert!((w.centered_log_laplace(Complex::one()).unwrap().re / mean - (1. + d)).abs() < 2e-14);
}
