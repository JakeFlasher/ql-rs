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
