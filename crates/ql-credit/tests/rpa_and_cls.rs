use ql_ad::{Dual2, Real};
use ql_credit::__internal_test_hooks::{cum_h_to_normal_quantile, ln_norm_cdf, ln_phi_interval};

#[test]
fn nested_likelihood_weights_recover_the_hazard_across_both_normal_tails() {
    use ql_ad::Jet1;
    type J = Jet1<Dual2<1>>;
    for level in [
        1e-50,
        1e-6,
        0.02,
        0.5,
        std::f64::consts::LN_2,
        3.,
        20.,
        35.,
        80.,
        800.,
    ] {
        let h = J::variable(Dual2::variable(1., 0)) * level;
        let z = cum_h_to_normal_quantile(h);
        assert_eq!(z.val(), cum_h_to_normal_quantile(level));
        let log_s = ln_norm_cdf(-z);
        assert_eq!(log_s.val(), ln_norm_cdf(-z.val()));
        for error in [
            log_s.val() + level,
            log_s.dv.val + level,
            log_s.dv.d1[0],
            log_s.dv.d2[0][0],
        ] {
            assert!(
                error.abs() < 5e-12 * level,
                "h={level:e}, residual={error:e}"
            );
        }
    }
}

#[test]
fn lrm_normal_kernels_dual2_match_central_fd_across_tails() {
    for &z in &[-40.0, -10.0, -4.0, -1.5, 0.0, 1.5, 4.0, 10.0] {
        let eps = 1e-5;
        let v = ln_norm_cdf(Dual2::<1>::variable(z, 0));
        let vp = ln_norm_cdf(Dual2::<1>::variable(z + eps, 0));
        let vm = ln_norm_cdf(Dual2::<1>::variable(z - eps, 0));
        let fd1 = (vp.val() - vm.val()) / (2.0 * eps);
        let fd2 = (vp.d1[0] - vm.d1[0]) / (2.0 * eps);
        assert!(
            (v.d1[0] - fd1).abs() <= 1e-7 * fd1.abs().max(1.0),
            "ln_norm_cdf d1 at z={z}: ad={} vs fd={fd1}",
            v.d1[0]
        );
        assert!(
            (v.d2[0][0] - fd2).abs() <= 1e-7 * fd2.abs().max(1.0),
            "ln_norm_cdf d2 at z={z}: ad={} vs fd={fd2}",
            v.d2[0][0]
        );
    }

    for &h in &[1e-6, 0.05, 0.5, 3.0, 20.0, 35.0, 80.0] {
        let eps = h * 1e-5;
        let v = cum_h_to_normal_quantile(Dual2::<1>::variable(h, 0));
        let vp = cum_h_to_normal_quantile(Dual2::<1>::variable(h + eps, 0));
        let vm = cum_h_to_normal_quantile(Dual2::<1>::variable(h - eps, 0));
        let fd1 = (vp.val() - vm.val()) / (2.0 * eps);
        let fd2 = (vp.d1[0] - vm.d1[0]) / (2.0 * eps);
        assert!(
            (v.d1[0] - fd1).abs() <= 1e-6 * fd1.abs().max(1.0),
            "cum_h_to_normal_quantile d1 at h={h}: ad={} vs fd={fd1}",
            v.d1[0]
        );
        assert!(
            (v.d2[0][0] - fd2).abs() <= 1e-6 * fd2.abs().max(1.0),
            "cum_h_to_normal_quantile d2 at h={h}: ad={} vs fd={fd2}",
            v.d2[0][0]
        );
    }

    for &(a, b) in &[
        (-12.5_f64, -12.0),
        (-2.0, -0.5),
        (-0.5, 0.5),
        (12.0, 12.5),
        (-1.0, -1.0 + 1e-6),
    ] {
        let eps = (b - a).min(1.0) * 1e-4;
        let v = ln_phi_interval(Dual2::<2>::variable(a, 0), Dual2::<2>::variable(b, 1));
        let f = |x: f64, y: f64| ln_phi_interval(x, y);
        let fd_a = (f(a + eps, b) - f(a - eps, b)) / (2.0 * eps);
        let fd_b = (f(a, b + eps) - f(a, b - eps)) / (2.0 * eps);
        let fd_ab = (f(a + eps, b + eps) - f(a + eps, b - eps) - f(a - eps, b + eps)
            + f(a - eps, b - eps))
            / (4.0 * eps * eps);
        assert!(
            (v.d1[0] - fd_a).abs() <= 1e-5 * fd_a.abs().max(1.0),
            "ln_phi_interval d/da at ({a},{b}): ad={} vs fd={fd_a}",
            v.d1[0]
        );
        assert!(
            (v.d1[1] - fd_b).abs() <= 1e-5 * fd_b.abs().max(1.0),
            "ln_phi_interval d/db at ({a},{b}): ad={} vs fd={fd_b}",
            v.d1[1]
        );
        assert!(
            (v.d2[0][1] - fd_ab).abs() <= 1e-3 * fd_ab.abs().max(1.0),
            "ln_phi_interval d2/(da db) at ({a},{b}): ad={} vs fd={fd_ab}",
            v.d2[0][1]
        );
    }
}
