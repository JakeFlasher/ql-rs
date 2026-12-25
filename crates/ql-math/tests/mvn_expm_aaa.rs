use nalgebra::DMatrix;
use ql_math::{
    MvnExpmAaaError, MvnQmcConfig, aaa_rational_approximation, expm_frechet1, expm_pade13,
    mvn_rectangle_cdf, mvt_rectangle_cdf, norm_cdf, student_t_cdf,
};

#[test]
fn normal_rectangle_and_student_t_domain_guards() {
    let corr = DMatrix::from_row_slice(2, 2, &[1.0, 0.0, 0.0, 1.0]);
    let p = mvn_rectangle_cdf(&[-1.0, -1.0], &[1.0, 1.0], &corr, &MvnQmcConfig::default()).unwrap();
    assert!((p - 0.4660649).abs() < 1e-6);
    assert!((student_t_cdf(0.0, 5.0).unwrap() - 0.5).abs() < 1e-8);
    assert!(matches!(
        student_t_cdf(0.0, 0.0),
        Err(MvnExpmAaaError::NonFiniteInput)
    ));
    let t = mvt_rectangle_cdf(
        &[-1.0, -1.0],
        &[1.0, 1.0],
        &corr,
        7.0,
        &MvnQmcConfig::with_samples(2048),
    )
    .unwrap();
    assert!(t.is_finite() && (0.0..=1.0).contains(&t));
}

#[test]
fn expm_frechet_and_aaa_reproduce_scalar_values() {
    let a = DMatrix::from_row_slice(1, 1, &[1.0]);
    let e = expm_pade13(&a).unwrap();
    assert!((e[(0, 0)] - std::f64::consts::E).abs() < 1e-12);
    let (_, l) = expm_frechet1(&a, &DMatrix::from_element(1, 1, 1.0)).unwrap();
    assert!((l[(0, 0)] - std::f64::consts::E).abs() < 1e-8);
    let z = [-1.0, 0.0, 1.0];
    let f = [1.0, 0.0, 1.0];
    let r = aaa_rational_approximation(&z, &f, 1e-12, 2).unwrap();
    assert!((r.eval_f64(0.0)).abs() < 1e-12);
}

#[test]
fn mvn_3d_identity_rectangle_matches_independent_normal_product() {
    let eye3 = DMatrix::identity(3, 3);
    let p = mvn_rectangle_cdf(
        &[f64::NEG_INFINITY, f64::NEG_INFINITY, f64::NEG_INFINITY],
        &[1.0, 1.0, 1.0],
        &eye3,
        &MvnQmcConfig::with_samples(65_536),
    )
    .unwrap();
    let expected = norm_cdf(1.0_f64).powi(3);
    assert!(
        (p - expected).abs() < 5e-3,
        "3D MVN (-inf, 1]^3 = {p}, expected {expected}"
    );
}

#[test]
fn student_t_fat_tails_ad_derivatives_and_mvn_mvt_fast_path_validation() {
    use ql_ad::{Dual, Dual2};

    // 1. Cauchy (nu = 1): exact F(x) = 0.5 + atan(x) / pi even far past |x| = 16.
    for x in [-250.0_f64, -100.0, -16.5, 0.0, 20.0, 100.0, 1_000.0] {
        let p = student_t_cdf(x, 1.0).unwrap();
        let exact = 0.5 + x.atan() / std::f64::consts::PI;
        assert!(
            (p - exact).abs() < 1e-13,
            "nu=1 x={x}: got {p:.16e}, expected {exact:.16e}"
        );
    }

    // 2. nu = 2 closed form F(x) = 0.5 + x / (2 * sqrt(2 + x^2)), symmetry, and large-nu -> Phi.
    for x in [-50.0_f64, -3.5, 1.2, 40.0] {
        let p_pos = student_t_cdf(x, 2.0).unwrap();
        let p_neg = student_t_cdf(-x, 2.0).unwrap();
        let exact = 0.5 + x / (2.0 * (2.0 + x * x).sqrt());
        assert!((p_pos - exact).abs() < 1e-13);
        assert!((p_pos + p_neg - 1.0).abs() < 1e-13);
    }
    assert!((student_t_cdf(2.5, 1e6).unwrap() - norm_cdf(2.5_f64)).abs() < 1e-5);

    // 3. Analytic Student-t PDF & PDF' lift on Dual2<1> (nonzero derivative even at x = 40!).
    let xd = Dual2::<1>::variable(40.0, 0);
    let pd = student_t_cdf(xd, 1.0).unwrap();
    let exact_pdf = 1.0 / (std::f64::consts::PI * (1.0 + 1600.0));
    let exact_dpdf = -2.0 * 40.0 / (std::f64::consts::PI * (1.0 + 1600.0_f64).powi(2));
    assert!((pd.d1[0] - exact_pdf).abs() / exact_pdf < 1e-13);
    assert!((pd.d2[0][0] - exact_dpdf).abs() / exact_dpdf.abs() < 1e-13);

    // Non-finite AD derivative lane rejected.
    let mut bad = Dual::<1>::variable(1.0, 0);
    bad.d[0] = f64::INFINITY;
    assert_eq!(
        student_t_cdf(bad, 3.0),
        Err(MvnExpmAaaError::NonFiniteInput)
    );

    // 4. d = 1 and d = 2 rectangle fast paths validate bounds, unit diagonal, |rho| < 1, and NaN.
    let cfg = MvnQmcConfig::default();
    let empty = DMatrix::<f64>::zeros(0, 0);
    assert_eq!(
        mvn_rectangle_cdf(&[], &[], &empty, &cfg),
        Err(MvnExpmAaaError::InvalidDimension)
    );
    let eye1 = DMatrix::from_element(1, 1, 1.0);
    assert_eq!(
        mvn_rectangle_cdf(&[2.0], &[1.0], &eye1, &cfg),
        Err(MvnExpmAaaError::InvalidBounds)
    );
    assert_eq!(
        mvt_rectangle_cdf(&[2.0], &[1.0], &eye1, 4.0, &cfg),
        Err(MvnExpmAaaError::InvalidBounds)
    );
    let bad_diag = DMatrix::from_row_slice(2, 2, &[2.0, 0.0, 0.0, 1.0]);
    assert_eq!(
        mvn_rectangle_cdf(&[-1.0, -1.0], &[1.0, 1.0], &bad_diag, &cfg),
        Err(MvnExpmAaaError::NonSpdCorrelation)
    );
    let bad_rho = DMatrix::from_row_slice(2, 2, &[1.0, 1.2, 1.2, 1.0]);
    assert_eq!(
        mvn_rectangle_cdf(&[-1.0, -1.0], &[1.0, 1.0], &bad_rho, &cfg),
        Err(MvnExpmAaaError::NonSpdCorrelation)
    );
    assert_eq!(
        mvn_rectangle_cdf(
            &[f64::NAN, -1.0],
            &[1.0, 1.0],
            &DMatrix::identity(2, 2),
            &cfg
        ),
        Err(MvnExpmAaaError::NonFiniteInput)
    );
}

#[test]
fn large_nu_student_t_bivariate_tanh_sinh_origin_jet_aaa_and_amh_regressions() {
    use ql_ad::{Dual, Dual2, Real, TapeScope};
    use ql_math::{AliMikhailHaqCopula, bivariate_student_t_cdf, norm_pdf, tanh_sinh_integrate};

    // 1. Large-nu cancellation-free Student-t CDF and Dual2 PDF/PDF' (nu = 1e4..1e200).
    let p_below = student_t_cdf(1.5, 9_999.999_99).unwrap();
    let p_above = student_t_cdf(1.5, 10_000.000_01).unwrap();
    assert!(
        (p_below - p_above).abs() < 5e-12,
        "nu=1e4 crossover jump: {p_below} vs {p_above}"
    );
    // Verify Hill (1970) accuracy at nu = 1e4 against independent quadrature of the PDF.
    let pdf_integral = tanh_sinh_integrate(
        |u| student_t_cdf(Dual::<1>::variable(u, 0), 1e4).unwrap().d[0],
        0.0,
        1.5,
        1e-14,
        10,
    )
    .unwrap();
    assert!(
        (student_t_cdf(1.5, 1e4).unwrap() - (0.5 + pdf_integral)).abs() < 1e-14,
        "Hill 1970 at nu=1e4 vs PDF integral"
    );
    for nu in [1e6_f64, 1e9, 1e12, 1e200] {
        let xd = Dual2::<1>::variable(1.75, 0);
        let out = student_t_cdf(xd, nu).unwrap();
        assert!(out.all_lanes_finite());
        let expected_cdf = norm_cdf(1.75_f64);
        let expected_pdf = norm_pdf(1.75_f64);
        let expected_dpdf = -1.75 * expected_pdf;
        let tol = (10.0 / nu).max(1e-13);
        assert!(
            (out.val - expected_cdf).abs() < tol,
            "nu={nu}: cdf {} vs {expected_cdf}",
            out.val
        );
        assert!(
            (out.d1[0] - expected_pdf).abs() < tol,
            "nu={nu}: pdf {} vs {expected_pdf}",
            out.d1[0]
        );
        assert!(
            (out.d2[0][0] - expected_dpdf).abs() < tol,
            "nu={nu}: dpdf {} vs {expected_dpdf}",
            out.d2[0][0]
        );
    }

    // 2. Bivariate Student-t CDF for 1 < nu < 2 (nu = 1.1, 1.2, 1.5) achieves < 1e-10 accuracy.
    for nu in [1.1_f64, 1.2, 1.5] {
        for &(h, k, rho) in &[(0.8, 0.3, 0.6), (-0.5, 0.7, -0.4), (1.2, -0.9, 0.25)] {
            let f_hk = bivariate_student_t_cdf(h, k, rho, nu).unwrap();
            let f_kh = bivariate_student_t_cdf(k, h, rho, nu).unwrap();
            assert!(
                (f_hk - f_kh).abs() < 1e-11,
                "symmetry nu={nu}: {f_hk} vs {f_kh}"
            );
            // Exact marginal complement identity: F(h, k; rho) + F(h, -k; -rho) == F_{t_nu}(h).
            let f_comp = bivariate_student_t_cdf(h, -k, -rho, nu).unwrap();
            let marginal = student_t_cdf(h, nu).unwrap();
            assert!(
                (f_hk + f_comp - marginal).abs() < 1e-10,
                "marginal identity nu={nu} ({h},{k},{rho}): {} vs {marginal}",
                f_hk + f_comp
            );
            // Independent high-precision tanh-sinh reference over x = sqrt(nu)*tan(theta).
            let sqrt_nu = nu.sqrt();
            let c_sqrt_nu = (libm::lgamma((nu + 1.0) * 0.5) - libm::lgamma(nu * 0.5)).exp()
                / std::f64::consts::PI.sqrt();
            let denom = ((nu / (nu + 1.0)) * (1.0 - rho * rho)).sqrt();
            let hi = (h / sqrt_nu).atan();
            let ref_val = tanh_sinh_integrate(
                |theta| {
                    let arg = (k * theta.cos() - rho * sqrt_nu * theta.sin()) / denom;
                    c_sqrt_nu * theta.cos().powf(nu - 1.0) * student_t_cdf(arg, nu + 1.0).unwrap()
                },
                -std::f64::consts::FRAC_PI_2,
                hi,
                1e-13,
                10,
            )
            .unwrap();
            assert!(
                (f_hk - ref_val).abs() < 1e-10,
                "bivariate t nu={nu} ({h},{k},{rho}): got {f_hk:.15e}, ref {ref_val:.15e}"
            );
        }
    }

    // 3. Bivariate Student-t exact analytical 2nd-order jet at (0, 0, rho).
    for &(nu, rho) in &[(1.5_f64, 0.4), (5.0, -0.65), (1e6, 0.3)] {
        let hd = Dual2::<3>::variable(0.0, 0);
        let kd = Dual2::<3>::variable(0.0, 1);
        let rd = Dual2::<3>::variable(rho, 2);
        let jet = bivariate_student_t_cdf(hd, kd, rd, nu).unwrap();
        let f0 = student_t_cdf(Dual::<1>::variable(0.0, 0), nu).unwrap().d[0];
        let s = (1.0 - rho * rho).sqrt();
        let inv_2pi_s = 1.0 / (std::f64::consts::TAU * s);
        assert!((jet.val - (0.25 + rho.asin() / std::f64::consts::TAU)).abs() < 1e-15);
        assert!((jet.d1[0] - 0.5 * f0).abs() < 1e-14);
        assert!((jet.d1[1] - 0.5 * f0).abs() < 1e-14);
        assert!((jet.d1[2] - inv_2pi_s).abs() < 1e-14);
        assert!((jet.d2[0][0] - (-rho * inv_2pi_s)).abs() < 1e-14);
        assert!((jet.d2[1][1] - (-rho * inv_2pi_s)).abs() < 1e-14);
        assert!((jet.d2[0][1] - inv_2pi_s).abs() < 1e-14);
        assert!((jet.d2[0][2]).abs() < 1e-14);
        assert!((jet.d2[1][2]).abs() < 1e-14);
        assert!((jet.d2[2][2] - (rho * inv_2pi_s / (1.0 - rho * rho))).abs() < 1e-14);

        // Cross-check against central finite differences off the origin.
        let eps = 1e-4;
        let dh_fd = (bivariate_student_t_cdf(eps, 0.0, rho, nu).unwrap()
            - bivariate_student_t_cdf(-eps, 0.0, rho, nu).unwrap())
            / (2.0 * eps);
        let d2hh_fd = (bivariate_student_t_cdf(eps, 0.0, rho, nu).unwrap() - 2.0 * jet.val
            + bivariate_student_t_cdf(-eps, 0.0, rho, nu).unwrap())
            / (eps * eps);
        let d2hk_fd = (bivariate_student_t_cdf(eps, eps, rho, nu).unwrap()
            - bivariate_student_t_cdf(eps, -eps, rho, nu).unwrap()
            - bivariate_student_t_cdf(-eps, eps, rho, nu).unwrap()
            + bivariate_student_t_cdf(-eps, -eps, rho, nu).unwrap())
            / (4.0 * eps * eps);
        assert!((jet.d1[0] - dh_fd).abs() < 1e-7);
        assert!((jet.d2[0][0] - d2hh_fd).abs() < 1e-5);
        assert!((jet.d2[0][1] - d2hk_fd).abs() < 1e-5);
    }

    // 4. finite_lift / lift_corr_rectangle_cdf with +-inf bounds, tight bounds, and near |rho| -> 1.
    let cfg = MvnQmcConfig::with_samples(4096);
    let corr_d = DMatrix::from_row_slice(
        2,
        2,
        &[
            Dual::<2>::from_value(1.0),
            Dual::<2>::variable(0.999_999, 1),
            Dual::<2>::variable(0.999_999, 1),
            Dual::<2>::from_value(1.0),
        ],
    );
    let mvt_inf = mvt_rectangle_cdf(
        &[
            Dual::<2>::from_value(f64::NEG_INFINITY),
            Dual::<2>::variable(-0.5, 0),
        ],
        &[
            Dual::<2>::from_value(0.5),
            Dual::<2>::from_value(f64::INFINITY),
        ],
        &corr_d,
        4.0,
        &cfg,
    )
    .unwrap();
    assert!(mvt_inf.all_lanes_finite(), "mvt_inf = {mvt_inf:?}");
    let tight_corr = DMatrix::from_row_slice(
        2,
        2,
        &[
            Dual::<2>::from_value(1.0),
            Dual::<2>::from_value(0.3),
            Dual::<2>::from_value(0.3),
            Dual::<2>::from_value(1.0),
        ],
    );
    let mvt_tight = mvt_rectangle_cdf(
        &[Dual::<2>::variable(0.0, 0), Dual::<2>::from_value(0.0)],
        &[Dual::<2>::variable(1e-6, 1), Dual::<2>::from_value(1e-6)],
        &tight_corr,
        5.0,
        &cfg,
    )
    .unwrap();
    assert!(mvt_tight.all_lanes_finite(), "mvt_tight = {mvt_tight:?}");

    let bvt_near_1 = bivariate_student_t_cdf(
        Dual::<2>::variable(0.2, 0),
        Dual::<2>::from_value(0.3),
        Dual::<2>::variable(0.999_999, 1),
        5.0,
    )
    .unwrap();
    assert!(bvt_near_1.all_lanes_finite());

    // 5. AAA smooth desingularized barycentric evaluation preserves exact derivatives at support nodes.
    let z = [-1.0, 0.0, 1.0, 2.0];
    let f_vals: Vec<f64> = z.iter().map(|&x| x * x - 3.0 * x + 2.0).collect();
    let approx = aaa_rational_approximation(&z, &f_vals, 1e-12, 3).unwrap();
    for &zk in &z {
        let y_d2 = approx.evaluate(Dual2::<1>::variable(zk, 0));
        let exact_val = zk * zk - 3.0 * zk + 2.0;
        let exact_d1 = 2.0 * zk - 3.0;
        let exact_d2 = 2.0;
        assert!((y_d2.val - exact_val).abs() < 1e-12);
        assert!(
            (y_d2.d1[0] - exact_d1).abs() < 1e-11,
            "AAA d1 at node {zk}: got {} vs {exact_d1}",
            y_d2.d1[0]
        );
        assert!(
            (y_d2.d2[0][0] - exact_d2).abs() < 1e-10,
            "AAA d2 at node {zk}: got {} vs {exact_d2}",
            y_d2.d2[0][0]
        );
    }
    let guard = TapeScope::guard_with_capacity(256);
    let x_tv = TapeScope::with_active(|t| t.input(0.0));
    let y_tv = approx.evaluate(x_tv);
    let grad_tv = TapeScope::gradient_from(y_tv).gradient(x_tv);
    assert!((grad_tv - (-3.0)).abs() < 1e-11);
    if let Some(mut t) = guard.stop() {
        t.clear();
    }

    // 6. Ali-Mikhail-Haq copula cancellation-free denominator for theta -> 1, small u, v.
    let amh = AliMikhailHaqCopula { theta: 1.0_f64 };
    let u = 1e-12_f64;
    let v = 2e-12_f64;
    let c_amh = amh.try_cdf(u, v).unwrap();
    let expected_amh = (u * v) / (u + v - u * v);
    assert!((c_amh - expected_amh).abs() / expected_amh < 1e-14);
    let c_tiny = amh.try_cdf(1e-18, 1e-18).unwrap();
    assert!((c_tiny - 0.5e-18).abs() / 0.5e-18 < 1e-14);
    let amh_d = AliMikhailHaqCopula {
        theta: Dual::<2>::from_value(1.0),
    };
    let c_dual = amh_d
        .try_cdf(Dual::<2>::variable(1e-12, 0), Dual::<2>::variable(2e-12, 1))
        .unwrap();
    assert!(c_dual.all_lanes_finite());
    assert!((c_dual.d[0] - (4.0 / 9.0)).abs() < 1e-10);
}

#[test]
fn aaa_logspace_weights_zero_weight_nodes_student_t_tail_and_bivariate_t_neg_rho() {
    use ql_math::{AaaRationalApproximant, bivariate_student_t_cdf};

    // 1. AAA rejects duplicate z, handles 200 wide-spaced nodes, and skips zero-weight nodes.
    assert!(AaaRationalApproximant::new(&[0.0, 1.0, 1.0, 2.0], &[1.0, 2.0, 2.0, 3.0]).is_err());
    assert!(
        AaaRationalApproximant::try_new(vec![0.0, 1.0, 1.0], vec![1.0, 2.0, 3.0], vec![1.0; 3])
            .is_err()
    );

    let wide_z: Vec<f64> = (0..200).map(|i| (i as f64) * 1e3).collect();
    let wide_f: Vec<f64> = wide_z.iter().map(|&x| 2.0 * x + 1.0).collect();
    let wide_aaa = AaaRationalApproximant::new(&wide_z, &wide_f).unwrap();
    assert!(wide_aaa.weights.iter().all(|w| w.is_finite()));
    assert!(wide_aaa.weights.iter().all(|w| *w != 0.0));
    let eval_center = wide_aaa.eval_f64(99_500.0);
    assert!(
        eval_center.is_finite()
            && ((eval_center - (2.0 * 99_500.0 + 1.0)) / 199_001.0).abs() < 1e-12,
        "wide equispaced AAA center = {eval_center}"
    );
    assert!(wide_aaa.eval_f64(50_500.0).is_finite());

    let cheb_z: Vec<f64> = (0..200)
        .map(|i| {
            let theta = std::f64::consts::PI * (i as f64) / 199.0;
            100_000.0 * (1.0 - theta.cos())
        })
        .collect();
    let cheb_f: Vec<f64> = cheb_z.iter().map(|&x| 2.0 * x + 1.0).collect();
    let cheb_aaa = AaaRationalApproximant::new(&cheb_z, &cheb_f).unwrap();
    let eval_cheb = cheb_aaa.eval_f64(50_500.0);
    assert!(
        eval_cheb.is_finite() && ((eval_cheb - (2.0 * 50_500.0 + 1.0)) / 101_001.0).abs() < 1e-12,
        "wide Chebyshev AAA eval = {eval_cheb}"
    );

    let zero_w = AaaRationalApproximant::try_new(
        vec![0.0, 1.0, 2.0],
        vec![1.0, 2.0, 3.0],
        vec![1.0, 0.0, -1.0],
    )
    .unwrap();
    assert!((zero_w.eval_f64(1.0) - 2.0).abs() < 1e-13);
    assert!((zero_w.eval_f64(1.0 + 1e-9) - (2.0 + 1e-9)).abs() < 1e-12);

    let all_zero_w = AaaRationalApproximant {
        support_z: vec![0.0, 1.0, 2.0],
        support_f: vec![1.0, 2.0, 3.0],
        weights: vec![0.0, 0.0, 0.0],
    };
    assert_eq!(all_zero_w.eval_f64(1.0), 2.0);

    // 2. student_t_cdf avoids 0.5 - 0.5 * ib cancellation for nu < 1e4 and -sqrt(nu) < x < -6.
    let tail_1000 = student_t_cdf(-10.0_f64, 1000.0).unwrap();
    let expected_tail = 8.335_35e-23_f64;
    assert!(
        tail_1000 > 0.0 && ((tail_1000 - expected_tail) / expected_tail).abs() < 1e-4,
        "student_t_cdf(-10, 1000) = {tail_1000:e}"
    );
    let t_below = student_t_cdf(-20.0_f64, 9999.999).unwrap();
    let t_above = student_t_cdf(-20.0_f64, 10_000.0).unwrap();
    assert!(
        t_below > 0.0 && ((t_below - t_above) / t_above).abs() < 1e-4,
        "student_t_cdf continuity at nu=1e4: {t_below:e} vs {t_above:e}"
    );

    // 3. bivariate_student_t_cdf preserves F(h, k; r) + F(h, -k; -r) = T_nu(h) as rho -> -1.
    for (h, k, r, nu) in [
        (1.5_f64, 2.5_f64, -1.0 + 1e-8, 0.2_f64),
        (0.3_f64, 0.2_f64, -1.0 + 1e-8, 500.0_f64),
        (1.0_f64, 1.5_f64, -0.999_99, 5.0_f64),
    ] {
        let f_neg = bivariate_student_t_cdf(h, k, r, nu).unwrap();
        let f_pos = bivariate_student_t_cdf(h, -k, -r, nu).unwrap();
        let t_h = student_t_cdf(h, nu).unwrap();
        assert!(
            (f_neg + f_pos - t_h).abs() < 1e-11,
            "bivariate_t reflection err at (h={h}, k={k}, r={r}, nu={nu}): {} + {} vs {}",
            f_neg,
            f_pos,
            t_h
        );
    }
}

#[test]
fn aaa_genuine_loewner_svd_runge_tan_constant_tol_and_ad_derivatives() {
    use ql_ad::{Dual, Dual2, TapeScope};
    use ql_math::AaaRationalApproximant;

    // 1. tol validation & constant function handling.
    let z_small = [-1.0, 0.0, 1.0, 2.0];
    assert_eq!(
        AaaRationalApproximant::fit(&z_small, &[1.0; 4], -1e-6, 4),
        Err(MvnExpmAaaError::NonFiniteInput)
    );
    assert_eq!(
        AaaRationalApproximant::fit(&z_small, &[1.0; 4], f64::NAN, 4),
        Err(MvnExpmAaaError::NonFiniteInput)
    );
    assert_eq!(
        AaaRationalApproximant::fit(&z_small, &[1.0; 4], f64::INFINITY, 4),
        Err(MvnExpmAaaError::NonFiniteInput)
    );
    for c in [0.0_f64, 3.25] {
        let approx = AaaRationalApproximant::fit(&z_small, &[c; 4], 1e-12, 4).unwrap();
        assert_eq!(approx.support_z.len(), 1);
        let y_d2 = approx.evaluate(Dual2::<1>::variable(0.37, 0));
        assert_eq!(y_d2.val, c);
        assert_eq!(y_d2.d1[0], 0.0);
        assert_eq!(y_d2.d2[0][0], 0.0);
    }

    // 2. Runge function f(x) = 1 / (1 + 25 x^2) on [-1, 1]: max_err < 1e-12 at max_degree <= 16.
    let n_grid = 201_usize;
    let z: Vec<f64> = (0..n_grid)
        .map(|i| -1.0 + 2.0 * (i as f64) / ((n_grid - 1) as f64))
        .collect();
    let f_runge: Vec<f64> = z.iter().map(|&x| 1.0 / (1.0 + 25.0 * x * x)).collect();
    let runge_aaa = AaaRationalApproximant::fit(&z, &f_runge, 1e-13, 16).unwrap();
    assert!(
        runge_aaa.support_z.len() <= 17,
        "Runge support count {} exceeded max_degree + 1",
        runge_aaa.support_z.len()
    );
    let mut max_runge_err = 0.0_f64;
    for i in 0..=1000 {
        let x = -1.0 + 2.0 * (i as f64) / 1000.0;
        let exact = 1.0 / (1.0 + 25.0 * x * x);
        max_runge_err = max_runge_err.max((runge_aaa.eval_f64(x) - exact).abs());
    }
    assert!(
        max_runge_err < 1e-12,
        "Runge dense max_err = {max_runge_err:.3e}"
    );

    // 3. tan(pi * x / 4) on [-1.5, 1.5] (nearby poles at x = +-2): max_err < 1e-12 and tol stops early.
    let z_tan: Vec<f64> = (0..n_grid)
        .map(|i| -1.5 + 3.0 * (i as f64) / ((n_grid - 1) as f64))
        .collect();
    let f_tan: Vec<f64> = z_tan
        .iter()
        .map(|&x| (std::f64::consts::FRAC_PI_4 * x).tan())
        .collect();
    let tan_tight = AaaRationalApproximant::fit(&z_tan, &f_tan, 1e-13, 16).unwrap();
    let tan_coarse = AaaRationalApproximant::fit(&z_tan, &f_tan, 1e-3, 16).unwrap();
    assert!(
        tan_coarse.support_z.len() < tan_tight.support_z.len(),
        "coarser tol should stop earlier: {} vs {}",
        tan_coarse.support_z.len(),
        tan_tight.support_z.len()
    );
    let mut max_tan_err = 0.0_f64;
    for i in 0..=1000 {
        let x = -1.5 + 3.0 * (i as f64) / 1000.0;
        let exact = (std::f64::consts::FRAC_PI_4 * x).tan();
        max_tan_err = max_tan_err.max((tan_tight.eval_f64(x) - exact).abs());
    }
    assert!(
        max_tan_err < 1e-12,
        "tan(pi*x/4) dense max_err = {max_tan_err:.3e}"
    );
    // Genuine rational AAA recovers the nearby poles at x = +-2 beyond the [-1.5, 1.5] sample grid.
    for &x_extrap in &[-1.85_f64, 1.85] {
        let exact = (std::f64::consts::FRAC_PI_4 * x_extrap).tan();
        let got = tan_tight.eval_f64(x_extrap);
        assert!(
            (got - exact).abs() / exact.abs() < 1e-8,
            "tan pole extrapolation at x={x_extrap}: got {got:.12}, exact {exact:.12}"
        );
    }

    // 4. Dual, Dual2, and ArenaTape derivative parity on Runge and tan(pi*x/4).
    for &x0 in &[-0.73, -0.2, 0.0, 0.41, 0.88] {
        let denom = 1.0 + 25.0 * x0 * x0;
        let exact_val = 1.0 / denom;
        let exact_d1 = -50.0 * x0 / (denom * denom);
        let exact_d2 = (3750.0 * x0 * x0 - 50.0) / (denom * denom * denom);

        let d1 = runge_aaa.evaluate(Dual::<1>::variable(x0, 0));
        let d2 = runge_aaa.evaluate(Dual2::<1>::variable(x0, 0));
        let (tv_val, tv_grad) = TapeScope::value_and_gradient(&[x0], |v| runge_aaa.evaluate(v[0]));

        assert!((d1.val - exact_val).abs() < 1e-12);
        assert!((d1.d[0] - exact_d1).abs() < 1e-10);
        assert!((d2.val - exact_val).abs() < 1e-12);
        assert!((d2.d1[0] - exact_d1).abs() < 1e-10);
        assert!((d2.d2[0][0] - exact_d2).abs() < 1e-8);
        assert!((tv_val - exact_val).abs() < 1e-12);
        assert!((tv_grad[0] - exact_d1).abs() < 1e-10);
    }

    for &x0 in &[-1.2, -0.35, 0.6, 1.35] {
        let a = std::f64::consts::FRAC_PI_4;
        let t = (a * x0).tan();
        let sec2 = 1.0 + t * t;
        let exact_d1 = a * sec2;
        let exact_d2 = 2.0 * a * a * t * sec2;

        let d1 = tan_tight.evaluate(Dual::<1>::variable(x0, 0));
        let d2 = tan_tight.evaluate(Dual2::<1>::variable(x0, 0));
        let (tv_val, tv_grad) = TapeScope::value_and_gradient(&[x0], |v| tan_tight.evaluate(v[0]));

        assert!((d1.val - t).abs() < 1e-11);
        assert!((d1.d[0] - exact_d1).abs() < 1e-9);
        assert!((d2.d1[0] - exact_d1).abs() < 1e-9);
        assert!((d2.d2[0][0] - exact_d2).abs() < 1e-7);
        assert!((tv_val - t).abs() < 1e-11);
        assert!((tv_grad[0] - exact_d1).abs() < 1e-9);
    }
}

#[test]
fn genz_sov_mvn_and_mvt_3d_4d_5d_probabilities_exact_ad_gradients_and_error_rollback() {
    use ql_ad::{Dual, Dual2, Real, TapeScope, TapeVar};
    use ql_math::{bivariate_normal_cdf, bivariate_normal_pdf, norm_pdf, tanh_sinh_integrate};

    let cfg = MvnQmcConfig::with_samples(4_096);

    // 1. Diagonal MVN (d = 3, 4, 5): exact probability, exact bound/correlation gradients & Hessian.
    for d in [3_usize, 4, 5] {
        let uppers_f64: Vec<f64> = (0..d).map(|i| -0.3 + 0.35 * (i as f64)).collect();
        let lowers_f64 = vec![f64::NEG_INFINITY; d];
        let eye = DMatrix::<f64>::identity(d, d);
        let p = mvn_rectangle_cdf(&lowers_f64, &uppers_f64, &eye, &cfg).unwrap();
        let exact_p: f64 = uppers_f64.iter().map(|&b| norm_cdf(b)).product();
        assert!(
            (p - exact_p).abs() < 1e-12,
            "d={d} diagonal MVN: got {p:.15}, exact {exact_p:.15}"
        );

        // Dual2 wrt upper[0], upper[1], and rho_{0,1} at rho = 0 (Plackett identity!).
        let mut lo_d2 = vec![Dual2::<3>::from_value(f64::NEG_INFINITY); d];
        let mut hi_d2: Vec<Dual2<3>> = uppers_f64
            .iter()
            .map(|&b| Dual2::<3>::from_value(b))
            .collect();
        hi_d2[0] = Dual2::<3>::variable(uppers_f64[0], 0);
        hi_d2[1] = Dual2::<3>::variable(uppers_f64[1], 1);
        let mut corr_d2 = DMatrix::from_fn(d, d, |i, j| {
            if i == j {
                Dual2::<3>::one()
            } else {
                Dual2::<3>::zero()
            }
        });
        let rho01 = Dual2::<3>::variable(0.0, 2);
        corr_d2[(0, 1)] = rho01;
        corr_d2[(1, 0)] = rho01;
        lo_d2[0] = Dual2::<3>::from_value(f64::NEG_INFINITY);
        let jet = mvn_rectangle_cdf(&lo_d2, &hi_d2, &corr_d2, &cfg).unwrap();

        let rest_0: f64 = (1..d).map(|k| norm_cdf(uppers_f64[k])).product();
        let rest_1: f64 = (0..d)
            .filter(|&k| k != 1)
            .map(|k| norm_cdf(uppers_f64[k]))
            .product();
        let rest_01: f64 = (2..d).map(|k| norm_cdf(uppers_f64[k])).product();

        let exact_db0 = norm_pdf(uppers_f64[0]) * rest_0;
        let exact_db1 = norm_pdf(uppers_f64[1]) * rest_1;
        let exact_drho01 = norm_pdf(uppers_f64[0]) * norm_pdf(uppers_f64[1]) * rest_01;
        let exact_d2_b0b0 = -uppers_f64[0] * exact_db0;
        let exact_d2_b0b1 = exact_drho01;

        assert!((jet.val - exact_p).abs() < 1e-12);
        assert!(
            (jet.d1[0] - exact_db0).abs() < 1e-12,
            "d={d} db0: got {} vs {exact_db0}",
            jet.d1[0]
        );
        assert!(
            (jet.d1[1] - exact_db1).abs() < 1e-12,
            "d={d} db1: got {} vs {exact_db1}",
            jet.d1[1]
        );
        assert!(
            (jet.d1[2] - exact_drho01).abs() < 1e-3,
            "d={d} Plackett drho01 at rho=0: got {} vs {exact_drho01}",
            jet.d1[2]
        );
        assert!(
            (jet.d2[0][0] - exact_d2_b0b0).abs() < 1e-11,
            "d={d} d2/db0^2: got {} vs {exact_d2_b0b0}",
            jet.d2[0][0]
        );
        assert!(
            (jet.d2[0][1] - exact_d2_b0b1).abs() < 1e-11,
            "d={d} d2/db0db1: got {} vs {exact_d2_b0b1}",
            jet.d2[0][1]
        );
    }

    // 2. Equicorrelated MVN (d = 3, 4, 5): probability vs exact 1D Gaussian factor quadrature.
    let rho = 0.45_f64;
    for d in [3_usize, 4, 5] {
        let uppers: Vec<f64> = (0..d).map(|i| 0.2 + 0.25 * (i as f64)).collect();
        let lowers = vec![f64::NEG_INFINITY; d];
        let corr = DMatrix::from_fn(d, d, |i, j| if i == j { 1.0 } else { rho });
        let p = mvn_rectangle_cdf(&lowers, &uppers, &corr, &cfg).unwrap();

        let s_rho = rho.sqrt();
        let s_comp = (1.0 - rho).sqrt();
        let exact_1d = tanh_sinh_integrate(
            |z| {
                let prod: f64 = uppers
                    .iter()
                    .map(|&b| norm_cdf((b - s_rho * z) / s_comp))
                    .product();
                norm_pdf(z) * prod
            },
            -10.0,
            10.0,
            1e-12,
            9,
        )
        .unwrap();
        assert!(
            (p - exact_1d).abs() < 5e-4,
            "d={d} equicorrelated MVN: got {p:.6}, exact {exact_1d:.6}"
        );
    }

    // 3. Correlated 3D MVN exact analytical gradients wrt all upper bounds b_i and correlations rho_ij
    //    verified across Dual, Dual2, and ArenaTape!
    let b = [0.6_f64, -0.2, 0.9];
    let r01 = 0.5_f64;
    let r02 = 0.3_f64;
    let r12 = -0.25_f64;
    let r_mat = [[1.0, r01, r02], [r01, 1.0, r12], [r02, r12, 1.0]];

    // Exact dPhi_3 / db_i = phi(b_i) * Phi_2(b_{-i | i}; R_{-i | i}).
    let mut exact_db = [0.0_f64; 3];
    for i in 0..3 {
        let others: Vec<usize> = (0..3).filter(|&k| k != i).collect();
        let (j, k) = (others[0], others[1]);
        let sj = (1.0 - r_mat[j][i] * r_mat[j][i]).sqrt();
        let sk = (1.0 - r_mat[k][i] * r_mat[k][i]).sqrt();
        let bj_cond = (b[j] - r_mat[j][i] * b[i]) / sj;
        let bk_cond = (b[k] - r_mat[k][i] * b[i]) / sk;
        let rho_jk_cond = (r_mat[j][k] - r_mat[j][i] * r_mat[k][i]) / (sj * sk);
        exact_db[i] = norm_pdf(b[i]) * bivariate_normal_cdf(bj_cond, bk_cond, rho_jk_cond);
    }

    // Exact Plackett dPhi_3 / drho_{ij} = phi_2(b_i, b_j; rho_{ij}) * Phi(b_{k | i, j}).
    let plackett_3d = |i: usize, j: usize, k: usize| -> f64 {
        let rij = r_mat[i][j];
        let rik = r_mat[i][k];
        let rjk = r_mat[j][k];
        let denom = 1.0 - rij * rij;
        let mu_k = ((rik - rij * rjk) * b[i] + (rjk - rij * rik) * b[j]) / denom;
        let var_k = 1.0 - (rik * rik + rjk * rjk - 2.0 * rij * rik * rjk) / denom;
        bivariate_normal_pdf(b[i], b[j], rij) * norm_cdf((b[k] - mu_k) / var_k.sqrt())
    };
    let exact_drho = [
        plackett_3d(0, 1, 2),
        plackett_3d(0, 2, 1),
        plackett_3d(1, 2, 0),
    ];

    // Dual<6> evaluation.
    let lo_d = [Dual::<6>::from_value(f64::NEG_INFINITY); 3];
    let hi_d = [
        Dual::<6>::variable(b[0], 0),
        Dual::<6>::variable(b[1], 1),
        Dual::<6>::variable(b[2], 2),
    ];
    let d_r01 = Dual::<6>::variable(r01, 3);
    let d_r02 = Dual::<6>::variable(r02, 4);
    let d_r12 = Dual::<6>::variable(r12, 5);
    let corr_d = DMatrix::from_row_slice(
        3,
        3,
        &[
            Dual::<6>::one(),
            d_r01,
            d_r02,
            d_r01,
            Dual::<6>::one(),
            d_r12,
            d_r02,
            d_r12,
            Dual::<6>::one(),
        ],
    );
    let res_d = mvn_rectangle_cdf(&lo_d, &hi_d, &corr_d, &cfg).unwrap();

    // Dual2<6> evaluation.
    let lo_d2 = [Dual2::<6>::from_value(f64::NEG_INFINITY); 3];
    let hi_d2 = [
        Dual2::<6>::variable(b[0], 0),
        Dual2::<6>::variable(b[1], 1),
        Dual2::<6>::variable(b[2], 2),
    ];
    let d2_r01 = Dual2::<6>::variable(r01, 3);
    let d2_r02 = Dual2::<6>::variable(r02, 4);
    let d2_r12 = Dual2::<6>::variable(r12, 5);
    let corr_d2 = DMatrix::from_row_slice(
        3,
        3,
        &[
            Dual2::<6>::one(),
            d2_r01,
            d2_r02,
            d2_r01,
            Dual2::<6>::one(),
            d2_r12,
            d2_r02,
            d2_r12,
            Dual2::<6>::one(),
        ],
    );
    let res_d2 = mvn_rectangle_cdf(&lo_d2, &hi_d2, &corr_d2, &cfg).unwrap();

    // ArenaTape (TapeVar) evaluation.
    let (tv_val, tv_grad) =
        TapeScope::value_and_gradient(&[b[0], b[1], b[2], r01, r02, r12], |v| {
            let lo_tv = [TapeVar::from_f64(f64::NEG_INFINITY); 3];
            let hi_tv = [v[0], v[1], v[2]];
            let corr_tv = DMatrix::from_row_slice(
                3,
                3,
                &[
                    TapeVar::one(),
                    v[3],
                    v[4],
                    v[3],
                    TapeVar::one(),
                    v[5],
                    v[4],
                    v[5],
                    TapeVar::one(),
                ],
            );
            mvn_rectangle_cdf(&lo_tv, &hi_tv, &corr_tv, &cfg).unwrap()
        });

    assert!((res_d.val - tv_val).abs() < 1e-14);
    assert!((res_d2.val - tv_val).abs() < 1e-14);
    for i in 0..3 {
        assert!(
            (res_d.d[i] - exact_db[i]).abs() < 1e-3,
            "3D MVN Dual db[{i}]: got {} vs exact {}",
            res_d.d[i],
            exact_db[i]
        );
        assert!((res_d.d[i] - res_d2.d1[i]).abs() < 1e-13);
        assert!((res_d.d[i] - tv_grad[i]).abs() < 1e-13);
    }
    for k in 0..3 {
        assert!(
            (res_d.d[3 + k] - exact_drho[k]).abs() < 1e-3,
            "3D MVN Dual drho[{k}]: got {} vs exact {}",
            res_d.d[3 + k],
            exact_drho[k]
        );
        assert!((res_d.d[3 + k] - res_d2.d1[3 + k]).abs() < 1e-13);
        assert!((res_d.d[3 + k] - tv_grad[3 + k]).abs() < 1e-13);
    }

    // 4. Student-t (d = 3, 4, 5): exact 3D Schläfli orthant formula & correlation derivatives
    //    (exact for all elliptical laws, independent of nu) + Dual/Dual2/ArenaTape parity.
    let nu = 5.0_f64;
    let exact_orthant =
        0.125 + (r01.asin() + r02.asin() + r12.asin()) / (4.0 * std::f64::consts::PI);
    let exact_orthant_drho = [
        1.0 / (4.0 * std::f64::consts::PI * (1.0 - r01 * r01).sqrt()),
        1.0 / (4.0 * std::f64::consts::PI * (1.0 - r02 * r02).sqrt()),
        1.0 / (4.0 * std::f64::consts::PI * (1.0 - r12 * r12).sqrt()),
    ];
    let zero_hi_d2 = [
        Dual2::<6>::variable(0.0, 0),
        Dual2::<6>::variable(0.0, 1),
        Dual2::<6>::variable(0.0, 2),
    ];
    let mvt_orth = mvt_rectangle_cdf(&lo_d2, &zero_hi_d2, &corr_d2, nu, &cfg).unwrap();
    assert!(
        (mvt_orth.val - exact_orthant).abs() < 1.5e-3,
        "3D MVT orthant: got {} vs exact {exact_orthant}",
        mvt_orth.val
    );
    for k in 0..3 {
        assert!(
            (mvt_orth.d1[3 + k] - exact_orthant_drho[k]).abs() < 2e-3,
            "3D MVT orthant drho[{k}]: got {} vs exact {}",
            mvt_orth.d1[3 + k],
            exact_orthant_drho[k]
        );
    }

    // Non-zero 3D MVT Dual/Dual2/ArenaTape parity + central FD parity on the same SOV kernel.
    let mvt_d = mvt_rectangle_cdf(&lo_d, &hi_d, &corr_d, nu, &cfg).unwrap();
    let mvt_d2 = mvt_rectangle_cdf(&lo_d2, &hi_d2, &corr_d2, nu, &cfg).unwrap();
    let (mvt_tv_val, mvt_tv_grad) =
        TapeScope::value_and_gradient(&[b[0], b[1], b[2], r01, r02, r12], |v| {
            let lo_tv = [TapeVar::from_f64(f64::NEG_INFINITY); 3];
            let hi_tv = [v[0], v[1], v[2]];
            let corr_tv = DMatrix::from_row_slice(
                3,
                3,
                &[
                    TapeVar::one(),
                    v[3],
                    v[4],
                    v[3],
                    TapeVar::one(),
                    v[5],
                    v[4],
                    v[5],
                    TapeVar::one(),
                ],
            );
            mvt_rectangle_cdf(&lo_tv, &hi_tv, &corr_tv, nu, &cfg).unwrap()
        });
    assert!((mvt_d.val - mvt_tv_val).abs() < 1e-14);
    assert!((mvt_d2.val - mvt_tv_val).abs() < 1e-14);
    let eps = 1e-6;
    let params = [b[0], b[1], b[2], r01, r02, r12];
    let eval_mvt_f64 = |p: &[f64; 6]| -> f64 {
        let lo = [f64::NEG_INFINITY; 3];
        let hi = [p[0], p[1], p[2]];
        let c = DMatrix::from_row_slice(3, 3, &[1.0, p[3], p[4], p[3], 1.0, p[5], p[4], p[5], 1.0]);
        mvt_rectangle_cdf(&lo, &hi, &c, nu, &cfg).unwrap()
    };
    for i in 0..6 {
        let mut p_plus = params;
        let mut p_minus = params;
        p_plus[i] += eps;
        p_minus[i] -= eps;
        let fd = (eval_mvt_f64(&p_plus) - eval_mvt_f64(&p_minus)) / (2.0 * eps);
        assert!(
            (mvt_d.d[i] - fd).abs() < 1e-7,
            "3D MVT Dual vs FD [{i}]: {} vs {fd}",
            mvt_d.d[i]
        );
        assert!((mvt_d.d[i] - mvt_d2.d1[i]).abs() < 1e-13);
        assert!((mvt_d.d[i] - mvt_tv_grad[i]).abs() < 1e-13);
        let fd2 = (eval_mvt_f64(&p_plus) - 2.0 * mvt_d.val + eval_mvt_f64(&p_minus)) / (eps * eps);
        assert!(
            (mvt_d2.d2[i][i] - fd2).abs() < 5e-4,
            "3D MVT Dual2 d2[{i},{i}] vs FD: {} vs {fd2}",
            mvt_d2.d2[i][i]
        );
    }

    // 4D and 5D Student-t large-nu limit matches MVN.
    for d in [4_usize, 5] {
        let lo = vec![f64::NEG_INFINITY; d];
        let hi: Vec<f64> = (0..d).map(|i| 0.3 + 0.2 * (i as f64)).collect();
        let corr = DMatrix::from_fn(d, d, |i, j| if i == j { 1.0 } else { 0.35 });
        let p_mvn = mvn_rectangle_cdf(&lo, &hi, &corr, &cfg).unwrap();
        let p_mvt_inf = mvt_rectangle_cdf(&lo, &hi, &corr, 1e6, &cfg).unwrap();
        assert!(
            (p_mvn - p_mvt_inf).abs() < 1e-3,
            "d={d} MVT(nu=1e6) vs MVN: {p_mvt_inf} vs {p_mvn}"
        );
    }

    // Two-sided strictly positive rectangle (exercises upper-tail complement branch a_k > 0)
    // verified against central FD for Dual, Dual2, and ArenaTape.
    {
        let lo_pos = [0.5_f64, 0.4, 0.3];
        let hi_pos = [1.8_f64, 1.6, 1.5];
        let lo_d = [
            Dual::<4>::variable(lo_pos[0], 0),
            Dual::<4>::from_value(lo_pos[1]),
            Dual::<4>::from_value(lo_pos[2]),
        ];
        let hi_d = [
            Dual::<4>::variable(hi_pos[0], 1),
            Dual::<4>::variable(hi_pos[1], 2),
            Dual::<4>::from_value(hi_pos[2]),
        ];
        let dr = Dual::<4>::variable(0.35, 3);
        let c_d = DMatrix::from_row_slice(
            3,
            3,
            &[
                Dual::<4>::one(),
                dr,
                Dual::<4>::from_value(0.2),
                dr,
                Dual::<4>::one(),
                Dual::<4>::from_value(0.1),
                Dual::<4>::from_value(0.2),
                Dual::<4>::from_value(0.1),
                Dual::<4>::one(),
            ],
        );
        let pos_mvn = mvn_rectangle_cdf(&lo_d, &hi_d, &c_d, &cfg).unwrap();
        let (tv_val, tv_grad) =
            TapeScope::value_and_gradient(&[lo_pos[0], hi_pos[0], hi_pos[1], 0.35], |v| {
                let lo_t = [
                    v[0],
                    TapeVar::from_f64(lo_pos[1]),
                    TapeVar::from_f64(lo_pos[2]),
                ];
                let hi_t = [v[1], v[2], TapeVar::from_f64(hi_pos[2])];
                let c_t = DMatrix::from_row_slice(
                    3,
                    3,
                    &[
                        TapeVar::one(),
                        v[3],
                        TapeVar::from_f64(0.2),
                        v[3],
                        TapeVar::one(),
                        TapeVar::from_f64(0.1),
                        TapeVar::from_f64(0.2),
                        TapeVar::from_f64(0.1),
                        TapeVar::one(),
                    ],
                );
                mvn_rectangle_cdf(&lo_t, &hi_t, &c_t, &cfg).unwrap()
            });
        assert!((pos_mvn.val - tv_val).abs() < 1e-14);
        let p0 = [lo_pos[0], hi_pos[0], hi_pos[1], 0.35];
        let eval_pos = |p: &[f64; 4]| -> f64 {
            let lo = [p[0], lo_pos[1], lo_pos[2]];
            let hi = [p[1], p[2], hi_pos[2]];
            let c = DMatrix::from_row_slice(3, 3, &[1.0, p[3], 0.2, p[3], 1.0, 0.1, 0.2, 0.1, 1.0]);
            mvn_rectangle_cdf(&lo, &hi, &c, &cfg).unwrap()
        };
        for i in 0..4 {
            let mut pp = p0;
            let mut pm = p0;
            pp[i] += 1e-6;
            pm[i] -= 1e-6;
            let fd = (eval_pos(&pp) - eval_pos(&pm)) / 2e-6;
            assert!((pos_mvn.d[i] - fd).abs() < 1e-7);
            assert!((pos_mvn.d[i] - tv_grad[i]).abs() < 1e-13);
        }
    }

    // 5. Zero tape growth on Err for d >= 3 (non-SPD Cholesky failure, bad bounds, bad nu).
    let _guard = TapeScope::guard();
    let tv_a = TapeScope::with_active(|t| t.input(-0.5));
    let tv_b = TapeScope::with_active(|t| t.input(0.5));
    let tv_r = TapeScope::with_active(|t| t.input(0.9));
    let tv_r_neg = TapeScope::with_active(|t| t.input(-0.9));
    // Pairwise |rho| < 1 passes entry checks, but 3x3 matrix is indefinite (fails Cholesky!).
    let non_spd_3 = DMatrix::from_row_slice(
        3,
        3,
        &[
            TapeVar::one(),
            tv_r,
            tv_r,
            tv_r,
            TapeVar::one(),
            tv_r_neg,
            tv_r,
            tv_r_neg,
            TapeVar::one(),
        ],
    );
    let snap = TapeScope::with_active(|t| t.len());
    assert_eq!(
        mvn_rectangle_cdf(&[tv_a, tv_a, tv_a], &[tv_b, tv_b, tv_b], &non_spd_3, &cfg),
        Err(MvnExpmAaaError::NonSpdCorrelation)
    );
    assert_eq!(
        TapeScope::with_active(|t| t.len()),
        snap,
        "mvn_rectangle_cdf must roll back tape on Cholesky Err"
    );
    assert_eq!(
        mvt_rectangle_cdf(
            &[tv_a, tv_a, tv_a],
            &[tv_b, tv_b, tv_b],
            &non_spd_3,
            4.0,
            &cfg
        ),
        Err(MvnExpmAaaError::NonSpdCorrelation)
    );
    assert_eq!(
        TapeScope::with_active(|t| t.len()),
        snap,
        "mvt_rectangle_cdf must roll back tape on Cholesky Err"
    );
    let eye3_tv = DMatrix::from_fn(3, 3, |i, j| {
        if i == j {
            TapeVar::one()
        } else {
            TapeVar::zero()
        }
    });
    assert_eq!(
        mvn_rectangle_cdf(&[tv_b, tv_a, tv_a], &[tv_a, tv_b, tv_b], &eye3_tv, &cfg),
        Err(MvnExpmAaaError::InvalidBounds)
    );
    assert_eq!(TapeScope::with_active(|t| t.len()), snap);
    assert_eq!(
        mvt_rectangle_cdf(
            &[tv_a, tv_a, tv_a],
            &[tv_b, tv_b, tv_b],
            &eye3_tv,
            -2.0,
            &cfg
        ),
        Err(MvnExpmAaaError::NonFiniteInput)
    );
    assert_eq!(TapeScope::with_active(|t| t.len()), snap);
}

#[test]
fn aaa_no_runge_fallback_subnormal_weight_nan_prop_and_mvt_small_nu_frechet() {
    use ql_ad::Dual;
    use ql_math::{AaaRationalApproximant, MvnQmcConfig, mvt_rectangle_cdf, student_t_cdf};

    // 1. Large-grid non-smooth |x|: AaaRationalApproximant::new must keep the best
    // AAA rational fit instead of falling back to a degree-(n-1) Lagrange polynomial.
    let n = 25;
    let z: Vec<f64> = (0..n)
        .map(|i| -1.0 + 2.0 * (i as f64) / ((n - 1) as f64))
        .collect();
    let f: Vec<f64> = z.iter().map(|x| x.abs()).collect();
    let approx = AaaRationalApproximant::new(&z, &f).expect("AAA new on |x|");
    let dense_err = (0..=400)
        .map(|i| {
            let x = -1.0 + 2.0 * (i as f64) / 400.0;
            (approx.evaluate(x) - x.abs()).abs()
        })
        .fold(0.0_f64, f64::max);
    assert!(
        dense_err < 0.02,
        "AAA new on |x| must not trigger Runge blow-up: dense_err={dense_err}"
    );

    // 2. Subnormal support weight must not overflow w_j / w_k to 0 * inf = NaN at z_k.
    let subnormal = AaaRationalApproximant::try_new(
        vec![0.0, 1.0, 2.0],
        vec![1.5, 2.5, 3.5],
        vec![1e-310, 1.0, -1.0],
    )
    .expect("subnormal weight AAA");
    let at_support = subnormal.evaluate(0.0_f64);
    assert!(at_support.is_finite());
    assert!((at_support - 1.5).abs() < 1e-14);

    // 3. Single-support constant approximant must propagate NaN in primal and AD lanes.
    let constant = AaaRationalApproximant::new(&[0.0, 1.0, 2.0], &[3.0, 3.0, 3.0]).unwrap();
    assert!(constant.evaluate(f64::NAN).is_nan());
    let nan_lane = constant.evaluate(Dual {
        val: 0.5,
        d: [f64::NAN],
    });
    assert!(nan_lane.d[0].is_nan());

    // 4. Small-nu MVT radial scale underflow (chi2 == 0.0) must respect 1D Frechet upper bound.
    let nu = 0.002;
    let bound = 1e12;
    let p1 = student_t_cdf(bound, nu).unwrap() - student_t_cdf(-bound, nu).unwrap();
    let eye3 = DMatrix::identity(3, 3);
    let cfg = MvnQmcConfig {
        samples: 4096,
        max_samples: 4096,
        seed: 7,
        ..MvnQmcConfig::default()
    };
    let p3 = mvt_rectangle_cdf(&[-bound; 3], &[bound; 3], &eye3, nu, &cfg).unwrap();
    assert!(
        p3 <= p1 + 5e-3,
        "small-nu MVT must satisfy Frechet bound P3 <= P1: P3={p3}, P1={p1}"
    );
}

#[test]
fn aaa_overflow_svd_guard_wide_clustered_weight_scaling_and_mvt_1d_upper_tail() {
    use ql_ad::{Dual, Dual2, Real};
    use ql_math::{AaaRationalApproximant, MvnExpmAaaError, MvnQmcConfig};

    // (a) Overflowing divided differences must break cleanly without hanging in SVD,
    // and huge f values (~1e308) must not overflow f_mean.
    let z_div_ovf = [0.0, 1e-200, 1.0, 2.0, 3.0, 4.0];
    let f_div_ovf = [0.0, 1e150, 0.0, 0.0, 0.0, 0.0];
    let fit_deg3 = AaaRationalApproximant::fit(&z_div_ovf, &f_div_ovf, 1e-12, 3)
        .expect("overflowing Loewner entries must fall back cleanly without hanging");
    assert!(fit_deg3.eval_f64(1.0).is_finite());
    let fit_full = AaaRationalApproximant::fit(&z_div_ovf, &f_div_ovf, 1e-12, 5)
        .expect("small-grid overflowing Loewner must return cleanly");
    assert!(fit_full.eval_f64(1e-200).is_finite());
    // Force index 0 into `rem` while index 1 is in `support_idx`, directly producing
    // (f[0] - f[1]) / (z[0] - z[1]) = +inf in the Loewner matrix.
    let f_loewner_inf = [0.0, 1e150, -1e150, 0.0, 0.0, 0.0];
    let fit_inf = AaaRationalApproximant::fit(&z_div_ovf, &f_loewner_inf, 1e-12, 3)
        .expect("infinite Loewner entry must break cleanly to best without SVD hang");
    assert!(fit_inf.eval_f64(1.0).is_finite());

    let mut z_big_ovf = vec![0.0, 1e-200];
    z_big_ovf.extend((1..=14).map(|k| k as f64));
    let mut f_big_ovf = vec![0.0; z_big_ovf.len()];
    f_big_ovf[1] = 1e150;
    f_big_ovf[2] = -1e150;
    let fit_big = AaaRationalApproximant::fit(&z_big_ovf, &f_big_ovf, 1e-12, 10)
        .expect("n > 12 overflowing Loewner must fall back to best cleanly");
    assert!(fit_big.eval_f64(2.0).is_finite());

    let f_huge = [1e308, 1e308, 1e308, 1.5e308];
    let z_huge = [-1.0, 0.0, 1.0, 2.0];
    let fit_huge = AaaRationalApproximant::fit(&z_huge, &f_huge, 1e-12, 3)
        .expect("huge f values must not overflow f_mean");
    assert!(fit_huge.weights.iter().all(|w| w.is_finite()));
    assert!(((fit_huge.eval_f64(2.0) - 1.5e308) / 1.5e308).abs() < 1e-12);

    // (b) Wide [-1e308, 0.0, 1e308] grid (half-difference Lagrange weights) and
    // clustered n = 10 grid (never discard superior AAA best when Lagrange drops nodes).
    let z_wide = [-1e308, 0.0, 1e308];
    let f_wide_even = [1.0, 0.0, 1.0];
    let aaa_wide_even = AaaRationalApproximant::new(&z_wide, &f_wide_even)
        .expect("wide [-1e308, 0, 1e308] even grid");
    assert!(
        aaa_wide_even
            .weights
            .iter()
            .all(|w| w.is_finite() && *w != 0.0)
    );
    for (&zi, &fi) in z_wide.iter().zip(&f_wide_even) {
        assert!((aaa_wide_even.eval_f64(zi) - fi).abs() < 1e-12);
    }
    let wide_dual = aaa_wide_even.evaluate(Dual::<1>::variable(0.0, 0));
    assert!(wide_dual.all_lanes_finite() && wide_dual.val.abs() < 1e-12);

    let f_wide_lin = [-1e308, 0.0, 1e308];
    let aaa_wide_lin = AaaRationalApproximant::new(&z_wide, &f_wide_lin)
        .expect("wide [-1e308, 0, 1e308] linear grid");
    for (&zi, &fi) in z_wide.iter().zip(&f_wide_lin) {
        assert_eq!(aaa_wide_lin.eval_f64(zi), fi);
    }
    let wide_lin_d = aaa_wide_lin.evaluate(Dual::<1>::variable(1e308, 0));
    assert!(wide_lin_d.all_lanes_finite());
    assert_eq!(wide_lin_d.val, 1e308);
    assert!((wide_lin_d.d[0] - 1.0).abs() < 1e-12);

    // Clustered n = 10 grid: 5 nodes spaced by 1e-100 near 0 and 5 nodes on [0.2, 1.0].
    // Full Lagrange underflows weights at the 5 far nodes to 0.0 (exp(-921) = 0),
    // extrapolating the cluster tangent 11*x to err > 10.5 at x = 1.0; fit() must retain
    // AAA's superior `best`.
    let z_clust = [0.0, 1e-100, 2e-100, 3e-100, 4e-100, 0.2, 0.4, 0.6, 0.8, 1.0];
    let f_clust: Vec<f64> = z_clust.iter().map(|&x| (10.0 * x).sin() + x).collect();
    let aaa_clust = AaaRationalApproximant::new(&z_clust, &f_clust)
        .expect("clustered n=10 grid must retain superior AAA fit");
    let max_clust_err = z_clust
        .iter()
        .zip(&f_clust)
        .map(|(&zi, &fi)| (aaa_clust.eval_f64(zi) - fi).abs())
        .fold(0.0_f64, f64::max);
    assert!(
        max_clust_err < 1.0,
        "clustered n=10 fit discarded superior AAA best: max_err={max_clust_err}"
    );
    assert!((aaa_clust.eval_f64(1.0) - f_clust[9]).abs() < 1.0);

    // (c) Exact power-of-two weight normalization in try_new and struct-literal evaluate:
    // r(x) = (1/x + 3/(x-1)) / (1/x + 1/(x-1)) = (4x - 1) / (2x - 1), r'(x) = -2 / (2x - 1)^2.
    for scale in [1e305_f64, 1e-310_f64, f64::from_bits(1)] {
        let from_try_new =
            AaaRationalApproximant::try_new(vec![0.0, 1.0], vec![1.0, 3.0], vec![scale, scale])
                .expect("try_new must rescale extreme weights");
        let max_w = from_try_new
            .weights
            .iter()
            .map(|w| w.abs())
            .fold(0.0_f64, f64::max);
        assert!(
            (0.5..1.0).contains(&max_w),
            "normalized max |w| = {max_w} not in [0.5, 1.0) for scale={scale:e}"
        );
        let from_literal = AaaRationalApproximant {
            support_z: vec![0.0, 1.0],
            support_f: vec![1.0, 3.0],
            weights: vec![scale, scale],
        };
        for &approx in &[&from_try_new, &from_literal] {
            for &x in &[0.0_f64, 0.25, 2.0] {
                let exact_v = (4.0 * x - 1.0) / (2.0 * x - 1.0);
                let exact_d = -2.0 / ((2.0 * x - 1.0) * (2.0 * x - 1.0));
                let v = approx.eval_f64(x);
                assert!(
                    (v - exact_v).abs() < 1e-13,
                    "scale={scale:e} x={x}: got {v}, expected {exact_v}"
                );
                let d = approx.evaluate(Dual::<1>::variable(x, 0));
                assert!(
                    d.all_lanes_finite(),
                    "non-finite Dual for scale={scale:e} x={x}"
                );
                assert!(
                    (d.val - exact_v).abs() < 1e-13 && (d.d[0] - exact_d).abs() < 1e-12,
                    "scale={scale:e} x={x}: Dual=({}, {}), expected=({exact_v}, {exact_d})",
                    d.val,
                    d.d[0]
                );
            }
        }
    }

    // (d) mvt_rectangle_cdf d == 1 upper-tail symmetry flip eliminates 1 - 1 = 0 cancellation.
    let eye1 = DMatrix::from_element(1, 1, 1.0);
    let eye1_d = DMatrix::from_element(1, 1, Dual::<1>::from_value(1.0));
    let cfg = MvnQmcConfig::default();
    for nu in [1.0_f64, 5.0, 10.0] {
        let p = mvt_rectangle_cdf(&[1e5], &[f64::INFINITY], &eye1, nu, &cfg).unwrap();
        let expected = student_t_cdf(-1e5_f64, nu).unwrap();
        assert!(
            p > 0.0 && ((p - expected) / expected).abs() < 1e-14,
            "1D MVT upper tail nu={nu}: got {p:e}, expected {expected:e}"
        );
        let p_dual = mvt_rectangle_cdf(
            &[Dual::<1>::variable(1e5, 0)],
            &[Dual::<1>::from_value(f64::INFINITY)],
            &eye1_d,
            nu,
            &cfg,
        )
        .unwrap();
        let expected_d = student_t_cdf(-Dual::<1>::variable(1e5, 0), nu).unwrap();
        assert!(p_dual.all_lanes_finite());
        assert!(((p_dual.val - expected) / expected).abs() < 1e-14);
        assert!(
            p_dual.d[0] < 0.0 && ((p_dual.d[0] - expected_d.d[0]) / expected_d.d[0]).abs() < 1e-14,
            "1D MVT upper tail derivative nu={nu}: got {:e}, expected {:e}",
            p_dual.d[0],
            expected_d.d[0]
        );
    }
    let p_interval = mvt_rectangle_cdf(&[1e5], &[2e5], &eye1, 5.0, &cfg).unwrap();
    let expected_interval =
        student_t_cdf(-1e5_f64, 5.0).unwrap() - student_t_cdf(-2e5_f64, 5.0).unwrap();
    assert!(
        p_interval > 0.0 && ((p_interval - expected_interval) / expected_interval).abs() < 1e-14
    );

    // Infinite bounds with finite zero derivative lanes stay valid, while non-finite
    // derivative lanes on infinite bounds are rejected.
    let valid_inf = mvn_rectangle_cdf(
        &[Dual::<1>::from_value(f64::NEG_INFINITY)],
        &[Dual::<1>::variable(0.5, 0)],
        &eye1_d,
        &cfg,
    )
    .unwrap();
    assert!((valid_inf.val - norm_cdf(0.5_f64)).abs() < 1e-14);
    let bad_neg_inf = Dual {
        val: f64::NEG_INFINITY,
        d: [f64::NAN],
    };
    let bad_pos_inf = Dual {
        val: f64::INFINITY,
        d: [f64::INFINITY],
    };
    assert_eq!(
        mvn_rectangle_cdf(&[bad_neg_inf], &[Dual::<1>::from_value(0.5)], &eye1_d, &cfg),
        Err(MvnExpmAaaError::NonFiniteInput)
    );
    assert_eq!(
        mvt_rectangle_cdf(
            &[Dual::<1>::from_value(-0.5)],
            &[bad_pos_inf],
            &eye1_d,
            5.0,
            &cfg
        ),
        Err(MvnExpmAaaError::NonFiniteInput)
    );
    let eye1_d2 = DMatrix::from_element(1, 1, Dual2::<1>::from_value(1.0));
    let bad_d2_inf = Dual2 {
        val: f64::NEG_INFINITY,
        d1: [0.0],
        d2: [[f64::NAN]],
    };
    assert_eq!(
        mvn_rectangle_cdf(
            &[bad_d2_inf],
            &[Dual2::<1>::from_value(0.5)],
            &eye1_d2,
            &cfg
        ),
        Err(MvnExpmAaaError::NonFiniteInput)
    );
}

#[test]
fn expm_overflow_returns_convergence_failed_and_rolls_back_tape() {
    use ql_ad::{Dual, Real, TapeScope, TapeVar};
    use ql_math::{expm_frechet1, expm_frechet2, expm_pade13, expm_real};

    // 1. f64 overflow: diag(800.0, 0.0) must not return Ok(NaN).
    let a = DMatrix::from_row_slice(2, 2, &[800.0_f64, 0.0, 0.0, 0.0]);
    assert_eq!(expm_pade13(&a), Err(MvnExpmAaaError::ConvergenceFailed));
    assert_eq!(expm_real(&a), Err(MvnExpmAaaError::ConvergenceFailed));

    // Frechet1 and Frechet2 also fail cleanly on overflow.
    let e = DMatrix::from_row_slice(2, 2, &[1.0_f64, 0.0, 0.0, 1.0]);
    let f = DMatrix::from_row_slice(2, 2, &[0.0_f64, 1.0, 0.0, 0.0]);
    assert_eq!(
        expm_frechet1(&a, &e),
        Err(MvnExpmAaaError::ConvergenceFailed)
    );
    assert_eq!(
        expm_frechet2(&a, &e, &f),
        Err(MvnExpmAaaError::ConvergenceFailed)
    );

    // 2. Dual<1> overflow in primal and in derivative lane.
    let a_dual = DMatrix::from_row_slice(
        2,
        2,
        &[
            Dual::<1>::variable(800.0, 0),
            Dual::from_value(0.0),
            Dual::from_value(0.0),
            Dual::from_value(0.0),
        ],
    );
    assert_eq!(expm_real(&a_dual), Err(MvnExpmAaaError::ConvergenceFailed));

    let a_dual_deriv_ovf = DMatrix::from_row_slice(
        2,
        2,
        &[
            Dual::<1> {
                val: 100.0,
                d: [1e300],
            },
            Dual::from_value(0.0),
            Dual::from_value(0.0),
            Dual::from_value(0.0),
        ],
    );
    assert_eq!(
        expm_real(&a_dual_deriv_ovf),
        Err(MvnExpmAaaError::ConvergenceFailed)
    );

    // 3. TapeVar overflow rolls back the active ArenaTape to its exact pre-call length.
    let guard = TapeScope::guard_with_capacity(512);
    let x = TapeScope::with_active(|t| t.input(800.0));
    let y = TapeScope::with_active(|t| t.input(0.0));
    let len_before = TapeScope::with_active(|t| t.len());
    let a_tv = DMatrix::from_row_slice(2, 2, &[x, TapeVar::zero(), TapeVar::zero(), y]);
    assert_eq!(expm_real(&a_tv), Err(MvnExpmAaaError::ConvergenceFailed));
    assert_eq!(
        TapeScope::with_active(|t| t.len()),
        len_before,
        "failed expm_real must not leak corrupted nodes onto active ArenaTape"
    );
    if let Some(mut t) = guard.stop() {
        t.clear();
    }
}

#[test]
fn bivariate_student_t_exact_analytic_jet_dual_dual2_tapevar_and_edge_parity() {
    use ql_ad::{Dual, Dual2, Real, TapeScope};
    use ql_math::{bivariate_normal_cdf, bivariate_student_t_cdf};

    // 1. Exact analytical 1st and 2nd partials across interior, asymmetric, negative-rho,
    //    small-nu, near-|rho|->1, and large-nu regimes vs 4th-order central FD.
    let cases = [
        (0.6_f64, 0.8_f64, 0.35_f64, 5.0_f64, 1e-4_f64),
        (-0.4, 0.5, -0.25, 7.0, 1e-4),
        (1.2, -0.9, 0.65, 2.5, 1e-4),
        (-1.5, -0.7, -0.75, 1.5, 1e-4),
        (0.2, 0.3, 0.995, 5.0, 2e-5),
        (0.4, -0.4, -0.99, 4.0, 2e-5),
        (0.5, 0.7, 0.4, 1e6, 1e-4),
    ];

    for &(h0, k0, r0, nu, step) in &cases {
        let f = |h: f64, k: f64, r: f64| bivariate_student_t_cdf(h, k, r, nu).unwrap();
        let v0 = f(h0, k0, r0);

        // Dual<3> and Dual2<3> evaluations.
        let d1 = bivariate_student_t_cdf(
            Dual::<3>::variable(h0, 0),
            Dual::<3>::variable(k0, 1),
            Dual::<3>::variable(r0, 2),
            nu,
        )
        .unwrap();
        let d2 = bivariate_student_t_cdf(
            Dual2::<3>::variable(h0, 0),
            Dual2::<3>::variable(k0, 1),
            Dual2::<3>::variable(r0, 2),
            nu,
        )
        .unwrap();
        assert_eq!(d1.val, v0);
        assert_eq!(d2.val, v0);
        for i in 0..3 {
            assert!(
                (d1.d[i] - d2.d1[i]).abs() < 1e-14,
                "Dual vs Dual2 d1[{i}] mismatch at ({h0},{k0},{r0},nu={nu}): {} vs {}",
                d1.d[i],
                d2.d1[i]
            );
        }

        // 4th-order central FD for 1st partials, 2nd-order central FD for Hessian.
        let fd_grad = [
            (-f(h0 + 2.0 * step, k0, r0) + 8.0 * f(h0 + step, k0, r0) - 8.0 * f(h0 - step, k0, r0)
                + f(h0 - 2.0 * step, k0, r0))
                / (12.0 * step),
            (-f(h0, k0 + 2.0 * step, r0) + 8.0 * f(h0, k0 + step, r0) - 8.0 * f(h0, k0 - step, r0)
                + f(h0, k0 - 2.0 * step, r0))
                / (12.0 * step),
            (-f(h0, k0, r0 + 2.0 * step) + 8.0 * f(h0, k0, r0 + step) - 8.0 * f(h0, k0, r0 - step)
                + f(h0, k0, r0 - 2.0 * step))
                / (12.0 * step),
        ];
        for i in 0..3 {
            let tol = 1e-8 * (1.0 + fd_grad[i].abs());
            assert!(
                (d1.d[i] - fd_grad[i]).abs() < tol,
                "grad[{i}] at ({h0},{k0},{r0},nu={nu}): ad={} fd={}",
                d1.d[i],
                fd_grad[i]
            );
        }

        let hs = step * 2.0;
        let fd_hh = (f(h0 + hs, k0, r0) - 2.0 * v0 + f(h0 - hs, k0, r0)) / (hs * hs);
        let fd_kk = (f(h0, k0 + hs, r0) - 2.0 * v0 + f(h0, k0 - hs, r0)) / (hs * hs);
        let fd_rr = (f(h0, k0, r0 + hs) - 2.0 * v0 + f(h0, k0, r0 - hs)) / (hs * hs);
        let fd_hk = (f(h0 + hs, k0 + hs, r0) - f(h0 + hs, k0 - hs, r0) - f(h0 - hs, k0 + hs, r0)
            + f(h0 - hs, k0 - hs, r0))
            / (4.0 * hs * hs);
        let fd_hr = (f(h0 + hs, k0, r0 + hs) - f(h0 + hs, k0, r0 - hs) - f(h0 - hs, k0, r0 + hs)
            + f(h0 - hs, k0, r0 - hs))
            / (4.0 * hs * hs);
        let fd_kr = (f(h0, k0 + hs, r0 + hs) - f(h0, k0 + hs, r0 - hs) - f(h0, k0 - hs, r0 + hs)
            + f(h0, k0 - hs, r0 - hs))
            / (4.0 * hs * hs);
        let fd_hess = [
            [fd_hh, fd_hk, fd_hr],
            [fd_hk, fd_kk, fd_kr],
            [fd_hr, fd_kr, fd_rr],
        ];
        for i in 0..3 {
            for j in 0..3 {
                let tol = 5e-4 * (1.0 + fd_hess[i][j].abs());
                assert!(
                    (d2.d2[i][j] - fd_hess[i][j]).abs() < tol,
                    "hess[{i}][{j}] at ({h0},{k0},{r0},nu={nu}): ad={} fd={}",
                    d2.d2[i][j],
                    fd_hess[i][j]
                );
            }
        }

        // Exact symmetry under (h, k) swap across Dual2.
        let d2_swap = bivariate_student_t_cdf(
            Dual2::<3>::variable(k0, 1),
            Dual2::<3>::variable(h0, 0),
            Dual2::<3>::variable(r0, 2),
            nu,
        )
        .unwrap();
        assert!((d2.val - d2_swap.val).abs() < 1e-13);
        for i in 0..3 {
            assert!((d2.d1[i] - d2_swap.d1[i]).abs() < 1e-13);
            for j in 0..3 {
                assert!((d2.d2[i][j] - d2_swap.d2[i][j]).abs() < 1e-12);
            }
        }

        // TapeVar reverse-AD parity.
        let guard = TapeScope::guard_with_capacity(256);
        let h_tv = TapeScope::with_active(|t| t.input(h0));
        let k_tv = TapeScope::with_active(|t| t.input(k0));
        let r_tv = TapeScope::with_active(|t| t.input(r0));
        let out_tv = bivariate_student_t_cdf(h_tv, k_tv, r_tv, nu).unwrap();
        let g = TapeScope::gradient_from(out_tv);
        assert!((g.gradient(h_tv) - d1.d[0]).abs() < 1e-14);
        assert!((g.gradient(k_tv) - d1.d[1]).abs() < 1e-14);
        assert!((g.gradient(r_tv) - d1.d[2]).abs() < 1e-14);
        drop(guard.stop());
    }

    // 2. Asymptotic Gaussian limit (nu = 1e9 and nu = 1e200): val, d1, d2 match bivariate_normal_cdf.
    for nu in [1e9_f64, 1e200_f64] {
        let hd = Dual2::<3>::variable(0.55, 0);
        let kd = Dual2::<3>::variable(-0.35, 1);
        let rd = Dual2::<3>::variable(0.45, 2);
        let t_out = bivariate_student_t_cdf(hd, kd, rd, nu).unwrap();
        let n_out = bivariate_normal_cdf(hd, kd, rd);
        assert!(t_out.all_lanes_finite());
        let tol = (100.0 / nu).max(1e-11);
        assert!((t_out.val - n_out.val).abs() < tol);
        for i in 0..3 {
            assert!((t_out.d1[i] - n_out.d1[i]).abs() < tol);
            for j in 0..3 {
                assert!((t_out.d2[i][j] - n_out.d2[i][j]).abs() < tol);
            }
        }
    }

    // 3. Tape rollback on out-of-domain |rho| >= 1.0 and nu <= 0.0.
    let guard = TapeScope::guard_with_capacity(128);
    let h_tv = TapeScope::with_active(|t| t.input(0.3));
    let k_tv = TapeScope::with_active(|t| t.input(0.4));
    let r_bad = TapeScope::with_active(|t| t.input(1.0));
    let len_before = TapeScope::with_active(|t| t.len());
    assert_eq!(
        bivariate_student_t_cdf(h_tv, k_tv, r_bad, 5.0),
        Err(MvnExpmAaaError::NonFiniteInput)
    );
    assert_eq!(TapeScope::with_active(|t| t.len()), len_before);
    let r_ok = TapeScope::with_active(|t| t.input(0.2));
    let len_before2 = TapeScope::with_active(|t| t.len());
    assert_eq!(
        bivariate_student_t_cdf(h_tv, k_tv, r_ok, 0.0),
        Err(MvnExpmAaaError::NonFiniteInput)
    );
    assert_eq!(TapeScope::with_active(|t| t.len()), len_before2);
    drop(guard.stop());

    // 4. Extreme-nu / extreme-x Student-t tail AD safety (nu > 1e300, 1e150 < |x| <= sqrt(nu)):
    //    both univariate and bivariate Dual2 / TapeVar must return exact 0 derivatives without
    //    spurious +inf overflow or false O(1) density.
    let extreme_cases = [
        (2.0_f64.powi(500), 2.0_f64.powi(1000)),
        (-2.0_f64.powi(500), 2.0_f64.powi(1000)),
        (1.5e150_f64, 4.0e300_f64),
        (-1.5e150_f64, 4.0e300_f64),
    ];
    for (x0, nu_big) in extreme_cases {
        let expected_val = if x0 > 0.0 { 1.0 } else { 0.0 };
        let u_d2 = student_t_cdf(Dual2::<1>::variable(x0, 0), nu_big).unwrap();
        assert!(u_d2.all_lanes_finite());
        assert_eq!(u_d2.val, expected_val);
        assert_eq!(u_d2.d1[0], 0.0);
        assert_eq!(u_d2.d2[0][0], 0.0);

        let guard = TapeScope::guard_with_capacity(64);
        let x_tv = TapeScope::with_active(|t| t.input(x0));
        let u_tv = student_t_cdf(x_tv, nu_big).unwrap();
        let g = TapeScope::gradient_from(u_tv);
        assert_eq!(u_tv.val(), expected_val);
        assert_eq!(g.gradient(x_tv), 0.0);
        drop(guard.stop());

        let b_d2 = bivariate_student_t_cdf(
            Dual2::<3>::variable(x0, 0),
            Dual2::<3>::variable(0.35, 1),
            Dual2::<3>::variable(0.45, 2),
            nu_big,
        )
        .unwrap();
        assert!(b_d2.all_lanes_finite());
        assert_eq!(b_d2.d1[0], 0.0);
        assert_eq!(b_d2.d2[0][0], 0.0);
        assert_eq!(b_d2.d2[0][1], 0.0);
        assert_eq!(b_d2.d2[0][2], 0.0);
    }

    // 5. Subnormal and tiny nu > 0 regression: no NaN/pole/underflow in univariate or bivariate Dual2.
    for nu_tiny in [f64::from_bits(1), 1e-323_f64, 1e-310_f64, f64::MIN_POSITIVE] {
        for x0 in [0.0_f64, 1e-165, 1e-100, 1.0, -1.0, 1e300] {
            let u = student_t_cdf(Dual2::<1>::variable(x0, 0), nu_tiny).unwrap();
            assert!(
                u.all_lanes_finite(),
                "non-finite student_t_cdf at nu={nu_tiny:e}, x={x0:e}: {u:?}"
            );
            assert!((0.0..=1.0).contains(&u.val));
        }
        let b1 = bivariate_student_t_cdf(
            Dual2::<3>::variable(0.0, 0),
            Dual2::<3>::variable(1.0, 1),
            Dual2::<3>::variable(0.3, 2),
            nu_tiny,
        )
        .unwrap();
        assert!(b1.all_lanes_finite(), "b1 non-finite at nu={nu_tiny:e}");
        let lim_03 = 0.25 + 0.3_f64.asin() / std::f64::consts::TAU;
        assert!(
            (b1.val - lim_03).abs() < 1e-12,
            "b1 small-nu limit mismatch at nu={nu_tiny:e}: {} vs {lim_03}",
            b1.val
        );
        let b2 = bivariate_student_t_cdf(
            Dual2::<3>::variable(1.0, 0),
            Dual2::<3>::variable(0.0, 1),
            Dual2::<3>::variable(0.3, 2),
            nu_tiny,
        )
        .unwrap();
        assert!(b2.all_lanes_finite(), "b2 non-finite at nu={nu_tiny:e}");
        assert!((b2.val - lim_03).abs() < 1e-12);
        let b_big_h = bivariate_student_t_cdf(
            Dual2::<3>::variable(1e200, 0),
            Dual2::<3>::variable(0.0, 1),
            Dual2::<3>::variable(0.3, 2),
            nu_tiny,
        )
        .unwrap();
        assert!(b_big_h.all_lanes_finite());
        let expected_grho = 1.0 / (std::f64::consts::TAU * (1.0 - 0.09_f64).sqrt());
        assert!((b_big_h.d1[2] - expected_grho).abs() < 1e-12);
    }
    let r_near1 = 1.0 - 1e-16_f64;
    let b_near1 = bivariate_student_t_cdf(0.2_f64, 0.4_f64, r_near1, f64::MIN_POSITIVE).unwrap();
    let lim_near1 = 0.25 + r_near1.asin() / std::f64::consts::TAU;
    assert!(
        (b_near1 - lim_near1).abs() < 1e-12,
        "b_near1 mismatch: {b_near1} vs {lim_near1}"
    );
    let b_neg = bivariate_student_t_cdf(-1.0_f64, -0.5_f64, -0.4_f64, 1e-35_f64).unwrap();
    assert!((b_neg - (0.25 + (-0.4_f64).asin() / std::f64::consts::TAU)).abs() < 1e-12);
    for &(h0, k0, r0) in &[(0.4, 0.7, 0.35), (0.4, 0.7, -0.35), (-0.8, 0.3, 0.5)] {
        let p_lo = bivariate_student_t_cdf(h0, k0, r0, 0.5 - 1e-7).unwrap();
        let p_hi = bivariate_student_t_cdf(h0, k0, r0, 0.5 + 1e-7).unwrap();
        assert!(
            (p_lo - p_hi).abs() < 1e-6,
            "nu=0.5 splice discontinuity at ({h0},{k0},{r0}): {p_lo} vs {p_hi}"
        );
    }
    // 6. Extreme |h|, |k| > 0.5 * f64::MAX must not overflow b ± a or dh/dk.
    let p_huge_neg = bivariate_student_t_cdf(-1e308_f64, -1e308_f64, -0.3_f64, 1e-300_f64).unwrap();
    let lim_m03 = 0.25 + (-0.3_f64).asin() / std::f64::consts::TAU;
    assert!((p_huge_neg - lim_m03).abs() < 1e-12);
    let p_huge_cross = bivariate_student_t_cdf(-1e308_f64, -1e308_f64, 0.3_f64, 1e-4_f64).unwrap();
    assert!(p_huge_cross.is_finite() && p_huge_cross > 0.0 && p_huge_cross < 0.5);
    let jet_huge = bivariate_student_t_cdf(
        Dual2::<3>::variable(1e308, 0),
        Dual2::<3>::variable(-1e308, 1),
        Dual2::<3>::variable(0.9, 2),
        1e-200,
    )
    .unwrap();
    assert!(jet_huge.all_lanes_finite());
    let s09 = (1.0 - 0.81_f64).sqrt();
    let exp_grho = 1.0 / (std::f64::consts::TAU * s09);
    assert!((jet_huge.d1[2] - exp_grho).abs() < 1e-12);
    assert!((jet_huge.d2[2][2] - (0.9 * exp_grho / (1.0 - 0.81))).abs() < 1e-10);
}

#[test]
fn student_t_and_rectangle_preclamp_finiteness_and_tape_rollback() {
    use ql_ad::{Dual, Dual2, Real, TapeScope, TapeVar};
    use ql_math::bivariate_student_t_cdf;

    // 1. Pre-clamp finiteness checks reject non-finite derivative lanes even when the primal
    //    hits the [0, 1] clamp boundary in 1D/2D/3D MVN and MVT rectangles.
    let cfg = MvnQmcConfig::with_samples(128);

    // 1D MVT: huge d1 overflows d2 on a wide [-20, 20] interval whose primal is ~1.0.
    let lo_1d = [Dual2::<1> {
        val: -20.0,
        d1: [1e200],
        d2: [[0.0]],
    }];
    let hi_1d = [Dual2::<1> {
        val: 20.0,
        d1: [1e200],
        d2: [[0.0]],
    }];
    let eye1 = DMatrix::from_element(1, 1, Dual2::<1>::from_value(1.0));
    assert_eq!(
        mvt_rectangle_cdf(&lo_1d, &hi_1d, &eye1, 5.0, &cfg),
        Err(MvnExpmAaaError::NonFiniteInput)
    );

    // 2D MVN & MVT: huge derivative seed on near-singular correlation overflows d/drho
    // on a tight rectangle near 0 where clamping to [0, 1] would otherwise erase Inf/NaN.
    let lo_2d = [Dual::<1>::from_value(0.0), Dual::from_value(0.0)];
    let hi_2d = [Dual::<1>::from_value(1e-15), Dual::from_value(1e-15)];
    let rho_overflow = Dual::<1> {
        val: 1.0 - 1e-14,
        d: [1e308],
    };
    let corr2 = DMatrix::from_row_slice(
        2,
        2,
        &[
            Dual::from_value(1.0),
            rho_overflow,
            rho_overflow,
            Dual::from_value(1.0),
        ],
    );
    assert_eq!(
        mvn_rectangle_cdf(&lo_2d, &hi_2d, &corr2, &cfg),
        Err(MvnExpmAaaError::NonFiniteInput)
    );
    assert_eq!(
        mvt_rectangle_cdf(&lo_2d, &hi_2d, &corr2, 5.0, &cfg),
        Err(MvnExpmAaaError::NonFiniteInput)
    );

    // 3D Genz SOV QMC: overflowing second-order derivative on a wide box must fail pre-clamp.
    let lo_3d = [
        Dual2::<1> {
            val: -1.0,
            d1: [1e200],
            d2: [[0.0]],
        },
        Dual2::from_value(-8.0),
        Dual2::from_value(-8.0),
    ];
    let hi_3d = [
        Dual2::<1> {
            val: 1.0,
            d1: [1e200],
            d2: [[0.0]],
        },
        Dual2::from_value(8.0),
        Dual2::from_value(8.0),
    ];
    let eye3 = DMatrix::from_fn(3, 3, |i, j| {
        if i == j {
            Dual2::<1>::from_value(1.0)
        } else {
            Dual2::from_value(0.0)
        }
    });
    assert_eq!(
        mvn_rectangle_cdf(&lo_3d, &hi_3d, &eye3, &cfg),
        Err(MvnExpmAaaError::NonFiniteInput)
    );
    assert_eq!(
        mvt_rectangle_cdf(&lo_3d, &hi_3d, &eye3, 5.0, &cfg),
        Err(MvnExpmAaaError::NonFiniteInput)
    );

    // 2. TapeVar rollback & zero tape poisoning across 1st- and 2nd-order scopes.
    for hess_mode in [false, true] {
        let guard = if hess_mode {
            TapeScope::guard_with_hessian()
        } else {
            TapeScope::guard_with_capacity(256)
        };
        let x_ok = TapeScope::with_active(|t| t.input(0.35));
        let y_ok = TapeScope::with_active(|t| t.input(-0.25));
        let r_ok = TapeScope::with_active(|t| t.input(0.4));
        let r_bad = TapeScope::with_active(|t| t.input(1.0));
        let len_before = TapeScope::with_active(|t| t.len());

        assert_eq!(
            student_t_cdf(x_ok, f64::NAN),
            Err(MvnExpmAaaError::NonFiniteInput)
        );
        assert_eq!(TapeScope::with_active(|t| t.len()), len_before);

        assert_eq!(
            bivariate_student_t_cdf(x_ok, y_ok, r_bad, 5.0),
            Err(MvnExpmAaaError::NonFiniteInput)
        );
        assert_eq!(TapeScope::with_active(|t| t.len()), len_before);

        let corr_bad = DMatrix::from_row_slice(
            2,
            2,
            &[TapeVar::from_f64(1.0), r_bad, r_bad, TapeVar::from_f64(1.0)],
        );
        assert_eq!(
            mvt_rectangle_cdf(
                &[TapeVar::from_f64(-1.0), TapeVar::from_f64(-1.0)],
                &[x_ok, y_ok],
                &corr_bad,
                5.0,
                &cfg,
            ),
            Err(MvnExpmAaaError::NonSpdCorrelation)
        );
        assert_eq!(TapeScope::with_active(|t| t.len()), len_before);

        let corr_ok = DMatrix::from_row_slice(
            2,
            2,
            &[TapeVar::from_f64(1.0), r_ok, r_ok, TapeVar::from_f64(1.0)],
        );
        assert_eq!(
            mvt_rectangle_cdf(
                &[TapeVar::from_f64(-1.0), TapeVar::from_f64(-1.0)],
                &[x_ok, y_ok],
                &corr_ok,
                f64::NAN,
                &cfg,
            ),
            Err(MvnExpmAaaError::NonFiniteInput)
        );
        assert_eq!(TapeScope::with_active(|t| t.len()), len_before);

        // Subsequent valid evaluation on the same tape remains clean and matches Dual2.
        let out_tv = bivariate_student_t_cdf(x_ok, y_ok, r_ok, 5.0).unwrap();
        let ref_d2 = bivariate_student_t_cdf(
            Dual2::<3>::variable(0.35, 0),
            Dual2::<3>::variable(-0.25, 1),
            Dual2::<3>::variable(0.4, 2),
            5.0,
        )
        .unwrap();
        let tape = guard.stop().unwrap();
        if hess_mode {
            let (v, g, h) = tape.value_grad_and_hessian(&out_tv, &[x_ok, y_ok, r_ok]);
            assert!((v - ref_d2.val).abs() < 1e-13);
            for i in 0..3 {
                assert!((g[i] - ref_d2.d1[i]).abs() < 1e-12);
                for j in 0..3 {
                    assert!((h[i][j] - ref_d2.d2[i][j]).abs() < 1e-11);
                }
            }
        } else {
            let g = tape.gradient_from(out_tv);
            assert!((out_tv.val() - ref_d2.val).abs() < 1e-13);
            assert!((g.gradient(x_ok) - ref_d2.d1[0]).abs() < 1e-12);
            assert!((g.gradient(y_ok) - ref_d2.d1[1]).abs() < 1e-12);
            assert!((g.gradient(r_ok) - ref_d2.d1[2]).abs() < 1e-12);
        }
    }
}
