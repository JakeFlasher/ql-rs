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

fn flat_okane<T: ql_ad::Real>(
    p: T,
    rho: T,
    nu: T,
    k: T,
) -> ql_credit::OKaneBespokeBaseCorrelationReport<T> {
    ql_credit::price_okane_bespoke_tranche_and_student_t_basket(
        &ql_credit::OKaneBespokeBaseCorrelationSpec {
            index_detachments: vec![T::from_f64(0.03), T::from_f64(0.12)],
            index_base_correlations: vec![rho; 2],
            index_expected_loss: T::from_f64(0.06),
            bespoke_hazard_rates: vec![-(-p).ln_1p(); 3],
            bespoke_recovery_rate: T::from_f64(0.4),
            bespoke_attachment: T::from_f64(0.02),
            bespoke_detachment: k,
            strike_mapping_exponent_gamma: T::one(),
            student_t_dof_nu: nu,
            maturity: T::one(),
            risk_free_rate: T::zero(),
        },
    )
}

#[test]
fn student_senior_uses_the_common_scale_at_small_and_large_degrees_of_freedom() {
    // Integrate the noncentral-t survival of the LHP loss over [K,LGD].
    for (p, rho, nu, k, loss, tail) in [
        (
            0.09516258196404043,
            0.40006943287312546,
            6.,
            0.1,
            0.03900177420933181,
            0.12689683724466055,
        ),
        (0.1, 0., 6., 0.09, 0.012498090519835863, 0.03314550026377369),
        (
            0.01,
            0.3,
            8.,
            0.45,
            3.630482232082093e-6,
            0.05521453340194163,
        ),
        (
            0.01,
            0.7,
            2.,
            0.09,
            0.006780570003681532,
            0.5194979618654487,
        ),
        (
            0.01,
            0.4,
            1.,
            0.04,
            0.008019424932756501,
            0.45227744249483387,
        ),
        (0.995, 0.9, 6., 0.53, 0.9867764649851944, 0.5630278036985402),
        (0.1, 0.25, 1e6, 0.16, 0.008652007763506147, 0.),
    ] {
        let v = flat_okane(p, rho, nu, k);
        close(v.student_t_copula_senior_tranche_loss, loss, 4e-13);
        close(v.student_t_tail_dependence_lambda, tail, 2e-14);
    }
    let limiting = flat_okane(0.1, 0.35, 1e14, 0.1);
    close(
        limiting.student_t_copula_senior_tranche_loss,
        limiting.gaussian_copula_senior_tranche_loss,
        1e-14,
    );
    for rho in [0.2, 0.95] {
        let half = flat_okane(0.5, rho, 6., 0.3);
        // Median threshold zero makes the mixing scale immaterial.
        close(
            half.student_t_copula_senior_tranche_loss,
            half.gaussian_copula_senior_tranche_loss,
            1e-14,
        );
    }
    close(
        flat_okane(0.2, 1., 5., 0.04).student_t_copula_senior_tranche_loss,
        0.2,
        2e-15,
    );
    close(
        flat_okane(0.1, 0.2, 6., 0.6).student_t_copula_senior_tranche_loss,
        0.,
        0.,
    );
}

#[test]
fn student_senior_shape_and_correlation_have_signed_risk() {
    // Five-point finite differences of the noncentral-t integral. The
    // mixed derivatives differentiate both the threshold and mixing law.
    let v = Dual2::<4>::variable;
    let report = flat_okane(v(0.1, 0), v(0.35, 1), v(6., 2), v(0.1, 3));
    let loss = report.student_t_copula_senior_tranche_loss;
    close(loss.val, 0.03807267506966866, 5e-14);
    for (x, y) in loss.d1.into_iter().zip([
        0.546745023835,
        0.074162475744,
        -0.001109995879,
        -0.327621713132,
    ]) {
        close(x, y, 2e-10);
    }
    close(loss.d2[2][0], -0.00075695366, 2e-10);
    close(loss.d2[2][1], 0.00189587516, 2e-10);
    close(loss.d2[2][2], 0.00033993979, 2e-10);
    close(loss.d2[3][2], -0.00136569325, 2e-10);
    let tail = report.student_t_tail_dependence_lambda;
    close(tail.d1[1], 0.33441662652, 2e-10);
    close(tail.d1[2], -0.02701011009, 2e-10);
    close(tail.d2[2][1], -0.04014363275, 2e-10);
}

#[test]
fn schloegl_okane_tranches_partition_the_same_student_marginal() {
    use ql_credit::{
        SchloeglOKaneTrancheSpec, evaluate_schloegl_okane_distributional_tranche_loss,
    };
    let value = |p, rho, tau, a, d| {
        evaluate_schloegl_okane_distributional_tranche_loss(&SchloeglOKaneTrancheSpec {
            portfolio_default_probability: p,
            asset_correlation: rho,
            student_t_inv_dof: tau,
            attachment_point: a,
            detachment_point: d,
            recovery_rate: 0.4,
        })
    };
    // Two independent noncentral-t stop-loss differences. The second
    // tranche has a negative spread difference against its Gaussian quote.
    for (p, rho, tau, a, d, g, t) in [
        (
            0.045,
            0.24,
            0.125,
            0.07,
            0.12,
            0.05014019554188601,
            0.07221810454260892,
        ),
        (
            0.2,
            0.3,
            0.2,
            0.04,
            0.17,
            0.47612208400510764,
            0.4602807649692157,
        ),
    ] {
        let v = value(p, rho, tau, a, d);
        close(v.gaussian_lhp_tranche_loss, g, 3e-13);
        close(v.student_t_lhp_tranche_loss, t, 3e-13);
        let bps = |x| 2000. * x / (1. - 0.5 * x);
        close(v.student_t_tranche_spread_bps, bps(t), 1e-8);
        close(v.tail_copula_spread_surcharge_bps, bps(t) - bps(g), 1e-8);
        let cuts = [0., a, d, 0.6];
        let loss: f64 = cuts
            .windows(2)
            .map(|w| (w[1] - w[0]) * value(p, rho, tau, w[0], w[1]).student_t_lhp_tranche_loss)
            .sum();
        close(loss, 0.6 * p, 5e-14);
        let limiting = value(p, rho, 0., a, d);
        close(
            limiting.student_t_lhp_tranche_loss,
            limiting.gaussian_lhp_tranche_loss,
            0.,
        );
        close(limiting.tail_copula_spread_surcharge_bps, 0., 0.);
    }
}

#[test]
fn okane_base_quotes_keep_the_exact_legs_and_the_strike_derivative() {
    use ql_credit::{
        OKaneCdoBaseCorrelationTrancheSpec, evaluate_okane_cdo_base_correlation_tranche,
    };
    let price = |pd: f64, rho: f64, a: f64, d: f64| {
        evaluate_okane_cdo_base_correlation_tranche(&OKaneCdoBaseCorrelationTrancheSpec {
            portfolio_hazard_rate_lambda: -(-pd).ln_1p() / 5.,
            recovery_rate_r: 0.4,
            attachment_point_k1: a,
            detachment_point_k2: d,
            base_correlation_k1_rho1: rho,
            base_correlation_k2_rho2: rho,
            ois_discount_rate_r: 0.,
            maturity_years_t: 5.,
        })
    };
    let det = price(0.1, 0., 0.04, 0.09);
    close(det.equity_base_tranche_expected_loss_k1, 0.04, 1e-16);
    close(det.senior_base_tranche_expected_loss_k2, 0.06, 1e-16);
    close(det.mezzanine_expected_tranche_loss_etl, 0.4, 1e-15);
    // With no common exposure, integrate deterministic losses at coupon dates.
    close(
        det.mezzanine_fair_running_spread_bps,
        859.8201618056432,
        5e-12,
    );
    close(det.detachment_monotonicity_derivative, 0., 0.);
    let zero = price(0., 0.4, 0., 0.03);
    assert_eq!(zero.mezzanine_fair_running_spread_bps, 0.);
    let tiny = price(0.2, 0.35, 0.1, 0.1_f64.next_up());
    let tail =
        norm_cdf((inv_norm_cdf(0.2) - 0.65_f64.sqrt() * inv_norm_cdf(0.1 / 0.6)) / 0.35_f64.sqrt());
    close(tiny.mezzanine_expected_tranche_loss_etl, tail, 3e-15);
    close(tiny.detachment_monotonicity_derivative, tail, 3e-15);
}

#[test]
fn strike_mapping_distinguishes_divergent_and_indeterminate_loss_ratios() {
    use ql_credit::{
        OKaneBespokeBaseCorrelationSpec, price_okane_bespoke_tranche_and_student_t_basket,
    };
    let mark = |h, idx, gamma| {
        price_okane_bespoke_tranche_and_student_t_basket(&OKaneBespokeBaseCorrelationSpec {
            index_detachments: vec![0.03, 0.12],
            index_base_correlations: vec![0.2, 0.4],
            index_expected_loss: idx,
            bespoke_hazard_rates: vec![h],
            bespoke_recovery_rate: 0.4,
            bespoke_attachment: 0.04,
            bespoke_detachment: 0.10,
            strike_mapping_exponent_gamma: gamma,
            student_t_dof_nu: 6.,
            maturity: 1.,
            risk_free_rate: 0.,
        })
    };
    let empty = mark(0., 0.06, 1.);
    assert_eq!(empty.mapped_standard_detachment, f64::INFINITY);
    assert_eq!(empty.mapped_detachment_base_corr, 0.4);
    let unidentified = mark(0., 0., 1.);
    assert!(unidentified.mapped_standard_detachment.is_nan());
    assert!(unidentified.mapped_detachment_base_corr.is_nan());
    assert_eq!(unidentified.bespoke_tranche_expected_loss_lhp, 0.);
    let tiny = mark(1e-320, 0.06, 0.5);
    relative(
        tiny.mapped_standard_detachment,
        0.1 * 0.1_f64.sqrt() / 1e-320_f64.sqrt(),
        1e-13,
    );
    close(empty.bespoke_tranche_par_spread_bps, 0., 0.);
    close(empty.student_t_copula_senior_tranche_loss, 0., 0.);
    let small = mark(1e-20, 1.2e-20, 1.);
    relative(small.bespoke_expected_loss, 6e-21, 2e-15);
    close(small.mapped_standard_detachment, 0.2, 2e-15);
    let no_map = mark(0., 0., 0.);
    close(no_map.mapped_standard_attachment, 0.04, 0.);
    close(no_map.mapped_standard_detachment, 0.1, 0.);
}

#[test]
fn student_senior_resolves_excess_loss_near_the_recovery_cap() {
    // Integrate over strike and the Gaussian factor, using the lower
    // regularized gamma function for the conditional exceedance.
    for (rho, k, loss) in [
        (0.2, 0.599, 1.3628905466516477e-16),
        (0.2, 0.6_f64.next_down(), 1.3491275219606094e-69),
        (0.04, 0.59999999999, 6.223930657585509e-246),
    ] {
        relative(
            flat_okane(0.01, rho, 6., k).student_t_copula_senior_tranche_loss,
            loss,
            2e-12,
        );
    }
}

#[test]
fn mapped_correlations_reject_missing_and_infeasible_strips() {
    use ql_credit::{
        OKaneBespokeBaseCorrelationSpec, price_okane_bespoke_tranche_and_student_t_basket as report,
    };
    let mut s = OKaneBespokeBaseCorrelationSpec {
        index_detachments: vec![0.03, 0.07, 0.1, 0.15],
        index_base_correlations: vec![0.35, 0.4, 0.45, 0.5],
        index_expected_loss: 0.04,
        bespoke_hazard_rates: vec![0.02; 5],
        bespoke_recovery_rate: 0.4,
        bespoke_attachment: 0.03,
        bespoke_detachment: 0.1,
        strike_mapping_exponent_gamma: 1.,
        student_t_dof_nu: 6.,
        maturity: 5.,
        risk_free_rate: 0.03,
    };
    let v = report(&s);
    // Integrate the Gaussian base caps over the market factor at the 20
    // payment dates, with the terminal mapped strikes held fixed.
    close(
        v.bespoke_tranche_expected_loss_lhp,
        0.28434495157052225,
        1e-14,
    );
    close(
        v.bespoke_tranche_par_spread_bps * 4.027444001557792 / 1e4,
        0.2627506016379831,
        1e-13,
    );
    s.index_base_correlations.clear();
    let absent = report(&s);
    assert!(absent.mapped_detachment_base_corr.is_nan());
    assert!(absent.bespoke_tranche_par_spread_bps.is_nan());
    s.index_detachments.clear();
    assert!(report(&s).mapped_attachment_base_corr.is_nan());
    s.strike_mapping_exponent_gamma = 0.;
    s.bespoke_attachment = 0.04;
    s.bespoke_hazard_rates = vec![-0.9_f64.ln() / 5.];
    // The following two base-cap differences are negative and above
    // layer width, respectively.
    for (d, corr) in [(0.1, vec![0., 0.99]), (0.05, vec![0.99, 0.])] {
        s.index_detachments = vec![0.04, d];
        s.bespoke_detachment = d;
        s.index_base_correlations = corr;
        let z = report(&s);
        assert!(z.bespoke_tranche_expected_loss_lhp.is_nan());
        assert!(z.bespoke_tranche_par_spread_bps.is_nan());
        assert!(z.gaussian_copula_senior_tranche_loss.is_finite());
    }
}

#[test]
fn okane_coupon_dates_check_calendar_consistency_and_shared_risk() {
    use ql_ad::{Real, TapeScope, TapeVar};
    use ql_credit::{
        OKaneCdoBaseCorrelationTrancheSpec, evaluate_okane_cdo_base_correlation_tranche as report,
    };
    let c = Dual2::<1>::from_value;
    let mut s = OKaneCdoBaseCorrelationTrancheSpec {
        portfolio_hazard_rate_lambda: Dual2::variable(0.018, 0),
        recovery_rate_r: c(0.4),
        attachment_point_k1: c(0.03),
        detachment_point_k2: c(0.07),
        base_correlation_k1_rho1: c(0.24),
        base_correlation_k2_rho2: c(0.36),
        ois_discount_rate_r: c(0.03),
        maturity_years_t: c(5.),
    };
    let x = report(&s).mezzanine_fair_running_spread_bps;
    close(x.val * 4.144701422431229 / 1e4, 0.2380422993547262, 2e-13);
    close(x.d1[0], 44670.9390542, 2e-6);
    close(x.d2[0][0], 416668.20, 0.1);
    // The shorter scenario ends with positive loss but the base caps
    // cross at an intermediate date, so the quote is unavailable.
    s.maturity_years_t = c(0.25);
    let short = report(&s);
    assert!(short.mezzanine_expected_tranche_loss_etl.val > 0.);
    assert!(short.mezzanine_fair_running_spread_bps.val.is_nan());

    // Before attachment the small-hazard loss vanishes through order
    // two for both of these correlations. From zero attachment it has
    // the whole pool's jet, scaled by the layer thickness.
    s.portfolio_hazard_rate_lambda = Dual2::variable(0., 0);
    s.ois_discount_rate_r = c(0.);
    let flat = report(&s).mezzanine_fair_running_spread_bps;
    assert_eq!(flat.into_parts(), c(0.).into_parts());
    s.attachment_point_k1 = c(0.);
    let equity = report(&s).mezzanine_fair_running_spread_bps;
    let scale = 0.6 / 0.07;
    close(equity.d1[0], scale * 1e4, 1e-9);
    close(equity.d2[0][0], scale * (scale - 1.) * 0.25 * 1e4, 1e-8);

    // At PD=ρ=1/2 loss is uniform. A shared taped correlation must
    // retain the half-loss limit between adjacent strikes.
    let tape = TapeScope::guard_with_hessian();
    let c = TapeVar::from_f64;
    let rho = TapeScope::with_active(|tx| tx.input(0.5));
    let y = report(&OKaneCdoBaseCorrelationTrancheSpec {
        portfolio_hazard_rate_lambda: c(std::f64::consts::LN_2),
        recovery_rate_r: c(0.4),
        attachment_point_k1: c(0.3),
        detachment_point_k2: c(0.3_f64.next_up()),
        base_correlation_k1_rho1: rho,
        base_correlation_k2_rho2: rho,
        ois_discount_rate_r: c(0.),
        maturity_years_t: c(1.),
    });
    let (loss, grad, hess) = tape
        .stop()
        .unwrap()
        .value_grad_and_hessian(&y.mezzanine_expected_tranche_loss_etl, &[rho]);
    close(loss, 0.5, 1e-14);
    close(grad[0], 0., 1e-14);
    close(hess[0][0], 0., 1e-13);
}
