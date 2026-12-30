use ql_ad::{Dual, Dual2, Real, TapeScope, TapeVar};
use ql_math::{ConvexMonotoneInterpolator, InterpolationError, Interpolator1D};

fn assert_close(actual: f64, expected: f64, tol: f64, ctx: &str) {
    assert!(
        (actual - expected).abs() <= tol,
        "{ctx}: actual={actual:.17e}, expected={expected:.17e}, diff={:.3e}",
        (actual - expected).abs()
    );
}

#[test]
fn convex_monotone_matches_cpp_quantlib_across_all_section_helpers() {
    let xs = vec![0.0, 0.5, 1.0, 2.0, 5.0, 10.0];
    let ys_std = vec![0.03, 0.032, 0.038, 0.035, 0.042, 0.045];

    // 1. Default (0.3, 0.7, false) including exact required holdout points at x = 1.5
    let cm = ConvexMonotoneInterpolator::try_default(xs.clone(), ys_std.clone()).unwrap();
    assert_close(cm.eval(1.5), 0.03407275390625, 1e-15, "cm(1.5)");
    assert_close(cm.primitive(1.5), 0.052502197265625, 1e-15, "prim(1.5)");

    let expected_default = [
        (-0.2, 0.03122, -0.006148),
        (0.0, 0.0305, 0.0),
        (0.25, 0.031625, 0.00771875),
        (0.5, 0.035, 0.016),
        (0.75, 0.038688888888888884, 0.025478703703703705),
        (1.0, 0.037, 0.035),
        (1.5, 0.03407275390625, 0.052502197265625),
        (2.0, 0.03675, 0.070),
        (3.3, 0.04280590020576132, 0.12251015860768177),
        (5.0, 0.043125, 0.196),
        (7.7, 0.045342375, 0.3158000125),
        (10.0, 0.0459375, 0.421),
        (12.5, 0.0459375, 0.53584375),
    ];
    for (q, val, prim) in expected_default {
        assert_close(cm.eval(q), val, 1e-14, &format!("default eval({q})"));
        assert_close(cm.primitive(q), prim, 1e-14, &format!("default prim({q})"));
    }

    // 2. Basic Hagan-West (quadraticity = 0.0, monotonicity = 1.0, force_positive = false)
    let cm_pure =
        ConvexMonotoneInterpolator::try_new(xs.clone(), ys_std.clone(), 0.0, 1.0, false).unwrap();
    for (q, val, prim) in [
        (0.75, 0.03855555555555556, 0.02552314814814815),
        (1.5, 0.0340771484375, 0.05248974609375),
        (3.3, 0.042915036008230455, 0.12270767301097395),
    ] {
        assert_close(cm_pure.eval(q), val, 1e-14, &format!("pure_cm eval({q})"));
        assert_close(
            cm_pure.primitive(q),
            prim,
            1e-14,
            &format!("pure_cm prim({q})"),
        );
    }

    // 3. Pure QuadraticHelper (quadraticity = 1.0)
    let cm_quad =
        ConvexMonotoneInterpolator::try_new(xs.clone(), ys_std.clone(), 1.0, 0.7, false).unwrap();
    for (q, val, prim) in [
        (0.75, 0.039, 0.025375),
        (1.5, 0.0340625, 0.05253125),
        (3.3, 0.04255125, 0.12204929166666667),
    ] {
        assert_close(cm_quad.eval(q), val, 1e-14, &format!("pure_quad eval({q})"));
        assert_close(
            cm_quad.primitive(q),
            prim,
            1e-14,
            &format!("pure_quad prim({q})"),
        );
    }

    // 4. constant_last_period = true
    let cm_flat_end = ConvexMonotoneInterpolator::try_with_options(
        xs.clone(),
        ys_std.clone(),
        0.3,
        0.7,
        false,
        true,
    )
    .unwrap();
    assert_close(cm_flat_end.eval(7.7), 0.045, 1e-15, "flat_final eval(7.7)");
    assert_close(
        cm_flat_end.primitive(7.7),
        0.3175,
        1e-14,
        "flat_final prim(7.7)",
    );
    assert_close(
        cm_flat_end.primitive(12.5),
        0.5335,
        1e-14,
        "flat_final prim(12.5)",
    );

    // 5. Near-zero rates with force_positive = true triggering CM4MinHelper & QuadraticMinHelper
    let ys_nz = vec![0.01, 0.002, 0.025, 0.001, 0.030, 0.002];
    let nz_cm =
        ConvexMonotoneInterpolator::try_new(xs.clone(), ys_nz.clone(), 0.0, 0.7, true).unwrap();
    for x_probe in (0..=200).map(|k| 10.0 * k as f64 / 200.0) {
        assert!(
            nz_cm.eval(x_probe) >= -1e-16,
            "pure CM force_positive violated at x={x_probe}: {}",
            nz_cm.eval(x_probe)
        );
    }
    for (q, val, prim) in [
        (0.25, 0.0, 0.0),
        (0.45, 0.0081084375, 0.000465484375),
        (1.5, 0.0, 0.013982859941234086),
        (1.95, 0.004446124827067053, 0.01418745716434055),
        (3.5, 0.035905469678953625, 0.06053002378121283),
        (10.0, 0.0, 0.1145),
    ] {
        assert_close(nz_cm.eval(q), val, 1e-14, &format!("nz_cm eval({q})"));
        assert_close(nz_cm.primitive(q), prim, 1e-14, &format!("nz_cm prim({q})"));
    }

    let nz_combo =
        ConvexMonotoneInterpolator::try_new(xs.clone(), ys_nz.clone(), 0.3, 0.7, true).unwrap();
    for (q, val, prim) in [
        (0.25, 0.0, 0.0),
        (0.45, 0.0081084375, 0.000465484375),
        (1.1, 0.00029808411298028366, 0.01405903728460347),
        (1.5, 0.0, 0.014062205357548038),
        (1.95, 0.0036264332995924057, 0.014212599977010923),
        (3.5, 0.03655257877526753, 0.05895539164684897),
        // At x = 9.5 (section [5, 10] with f_prev = 0.0195, f_next = 0), exact algebraic
        // discriminant 576*f_prev*f_next == 0 activates QuadMinSplit (whereas naive
        // b_av^2 - 4*a_av*c_av underflows to -2.78e-17), preserving force_positive >= 0!
        (9.5, 0.0, 0.1145),
        (10.0, 0.0, 0.1145),
    ] {
        assert_close(nz_combo.eval(q), val, 1e-14, &format!("nz_combo eval({q})"));
        assert_close(
            nz_combo.primitive(q),
            prim,
            1e-14,
            &format!("nz_combo prim({q})"),
        );
    }

    let nz_quad = ConvexMonotoneInterpolator::try_new(xs.clone(), ys_nz, 1.0, 0.7, true).unwrap();
    for (q, val, prim) in [
        (1.1, 0.0009936137099342789, 0.014236784419132035),
        (1.5, 0.0, 0.014247344662280592),
        (1.95, 0.001713819735484897, 0.014271266539908465),
    ] {
        assert_close(nz_quad.eval(q), val, 1e-14, &format!("nz_quad eval({q})"));
        assert_close(
            nz_quad.primitive(q),
            prim,
            1e-14,
            &format!("nz_quad prim({q})"),
        );
    }

    // 6. Flat curve (ConstantGradHelper) & Steep step (CM2/CM3) & Single period (EverywhereConstant)
    let ys_flat = vec![0.025; 6];
    let cm_flat = ConvexMonotoneInterpolator::try_new(xs.clone(), ys_flat, 0.3, 0.7, true).unwrap();
    for q in [0.0, 0.3, 1.5, 6.0, 11.0] {
        assert_close(cm_flat.eval(q), 0.025, 1e-15, "flat eval");
        assert_close(cm_flat.primitive(q), 0.025 * q, 1e-15, "flat prim");
        assert_close(cm_flat.derivative(q), 0.0, 1e-15, "flat deriv");
    }

    let ys_steep = vec![0.01, 0.010, 0.0102, 0.045, 0.0452, 0.0453];
    let cm_steep = ConvexMonotoneInterpolator::try_new(xs, ys_steep, 0.0, 1.0, false).unwrap();
    for (q, val, prim) in [
        (0.2, 0.009974, 0.0019916),
        (0.6, 0.0101, 0.00601),
        (0.9, 0.0101, 0.00904),
        (1.5, 0.04505, 0.032575),
        (2.5, 0.04513969907407407, 0.07764863040123457),
        (4.5, 0.0452375, 0.16808125),
        (8.0, 0.04531625, 0.3265475),
    ] {
        assert_close(cm_steep.eval(q), val, 1e-14, &format!("steep eval({q})"));
        assert_close(
            cm_steep.primitive(q),
            prim,
            1e-14,
            &format!("steep prim({q})"),
        );
    }

    let cm_1p =
        ConvexMonotoneInterpolator::try_new(vec![0.0, 2.0], vec![0.01, 0.037], 0.3, 0.7, true)
            .unwrap();
    for (q, val, prim) in [
        (-0.5, 0.037, -0.0185),
        (0.8, 0.037, 0.0296),
        (3.5, 0.037, 0.1295),
    ] {
        assert_close(cm_1p.eval(q), val, 1e-15, "1p eval");
        assert_close(cm_1p.primitive(q), prim, 1e-15, "1p prim");
        assert_close(cm_1p.derivative(q), 0.0, 1e-15, "1p deriv");
    }
}

#[test]
fn convex_monotone_derivative_and_ad_sensitivities_match_finite_differences() {
    let xs = vec![0.0, 0.5, 1.0, 2.0, 5.0, 10.0];
    let ys = vec![0.03, 0.032, 0.038, 0.035, 0.042, 0.045];

    let cm = ConvexMonotoneInterpolator::try_new(xs.clone(), ys.clone(), 0.3, 0.7, false).unwrap();
    let interp_ref: &dyn Interpolator1D<f64> = &cm;

    // 1. Analytical derivative(x) & d/dx primitive(x) == eval(x) via Dual<1> wrt x
    let cm_d1 = ConvexMonotoneInterpolator::try_new(
        xs.clone(),
        ys.iter().copied().map(Dual::<1>::from_value).collect(),
        0.3,
        0.7,
        false,
    )
    .unwrap();
    let h = 1e-6;
    for q in [0.18, 0.73, 1.42, 3.15, 7.25, 11.4] {
        let q_dual = Dual::<1>::variable(q, 0);
        let v_dual = cm_d1.eval(q_dual);
        let p_dual = cm_d1.primitive(q_dual);
        let d_analytic = interp_ref.derivative(q);
        let fd_d = (cm.eval(q + h) - cm.eval(q - h)) / (2.0 * h);

        assert_close(p_dual.d[0], cm.eval(q), 1e-14, "d/dx primitive == eval");
        assert_close(v_dual.d[0], d_analytic, 1e-14, "Dual eval.d == derivative");
        assert_close(d_analytic, fd_d, 1e-8, "derivative vs FD");
    }

    // 2. Dual<6>, Dual2<2>, and TapeVar sensitivities wrt node values ys (including near-zero MinHelper!)
    for (ys_case, fp) in [
        (ys.clone(), false),
        (vec![0.01, 0.002, 0.025, 0.001, 0.030, 0.002], true),
    ] {
        let ys_dual: Vec<Dual<6>> = ys_case
            .iter()
            .enumerate()
            .map(|(i, &v)| Dual::variable(v, i))
            .collect();
        let cm_y_dual =
            ConvexMonotoneInterpolator::try_new(xs.clone(), ys_dual, 0.3, 0.7, fp).unwrap();
        let eval_d = cm_y_dual.eval(Dual::from_value(1.95));
        let prim_d = cm_y_dual.primitive(Dual::from_value(3.5));

        let guard = TapeScope::guard_with_hessian();
        let vars: Vec<TapeVar<f64>> = ys_case
            .iter()
            .map(|&v| TapeScope::with_active(|t| t.input(v)))
            .collect();
        let cm_tape =
            ConvexMonotoneInterpolator::try_new(xs.clone(), vars.clone(), 0.3, 0.7, fp).unwrap();
        let out_tape =
            cm_tape.eval(TapeVar::from_f64(1.95)) + cm_tape.primitive(TapeVar::from_f64(3.5));
        let mut tape = guard.stop().expect("active tape");
        let (val_t, grad_t, hess_t) = tape.value_grad_and_hessian(&out_tape, &vars);
        tape.clear();

        assert_close(val_t, eval_d.val + prim_d.val, 1e-15, "TapeVar primal");

        let eps = 1e-7;
        for i in 0..6 {
            let mut yp = ys_case.clone();
            let mut ym = ys_case.clone();
            yp[i] += eps;
            ym[i] -= eps;
            let cmp = ConvexMonotoneInterpolator::try_new(xs.clone(), yp, 0.3, 0.7, fp).unwrap();
            let cmm = ConvexMonotoneInterpolator::try_new(xs.clone(), ym, 0.3, 0.7, fp).unwrap();
            let fd_eval = (cmp.eval(1.95) - cmm.eval(1.95)) / (2.0 * eps);
            let fd_prim = (cmp.primitive(3.5) - cmm.primitive(3.5)) / (2.0 * eps);

            assert_close(eval_d.d[i], fd_eval, 1e-7, &format!("fp={fp} d_eval[{i}]"));
            assert_close(prim_d.d[i], fd_prim, 1e-7, &format!("fp={fp} d_prim[{i}]"));
            assert_close(
                grad_t[i],
                eval_d.d[i] + prim_d.d[i],
                1e-13,
                "TapeVar grad vs Dual",
            );
        }

        // Dual2<2> cross-Hessian wrt (ys[2], ys[3]) matches TapeVar Hessian and 2nd-order FD
        let mut ys_d2: Vec<Dual2<2>> = ys_case.iter().copied().map(Dual2::from_value).collect();
        ys_d2[2] = Dual2::variable(ys_case[2], 0);
        ys_d2[3] = Dual2::variable(ys_case[3], 1);
        let cm_d2 = ConvexMonotoneInterpolator::try_new(xs.clone(), ys_d2, 0.3, 0.7, fp).unwrap();
        let out_d2 = cm_d2.eval(Dual2::from_value(1.95)) + cm_d2.primitive(Dual2::from_value(3.5));
        assert_close(out_d2.d2[0][0], hess_t[2][2], 1e-11, "Dual2 vs Tape h22");
        assert_close(out_d2.d2[0][1], hess_t[2][3], 1e-11, "Dual2 vs Tape h23");
        assert_close(out_d2.d2[1][1], hess_t[3][3], 1e-11, "Dual2 vs Tape h33");
    }
}

#[test]
fn convex_monotone_validation_and_tape_rollback_on_error() {
    assert_eq!(
        ConvexMonotoneInterpolator::try_default(vec![1.0], vec![0.03]),
        Err(InterpolationError::TooFewNodes)
    );
    assert_eq!(
        ConvexMonotoneInterpolator::try_default(vec![0.0, 1.0], vec![0.03]),
        Err(InterpolationError::LengthMismatch)
    );
    assert_eq!(
        ConvexMonotoneInterpolator::try_default(vec![1.0, 1.0], vec![0.03, 0.04]),
        Err(InterpolationError::NonIncreasingNodes)
    );
    assert_eq!(
        ConvexMonotoneInterpolator::try_new(vec![0.0, 1.0], vec![0.03, 0.04], 1.2, 0.7, false),
        Err(InterpolationError::InvalidParameter)
    );
    assert_eq!(
        ConvexMonotoneInterpolator::try_new(vec![0.0, 1.0], vec![0.03, 0.04], 0.3, -0.1, false),
        Err(InterpolationError::InvalidParameter)
    );

    let guard = TapeScope::guard();
    let v0 = TapeScope::with_active(|t| t.input(0.03));
    let v1 = TapeScope::with_active(|t| t.input(0.04));
    let len_before = TapeScope::with_active(|t| t.len());
    assert!(
        ConvexMonotoneInterpolator::try_new(vec![0.0, 1.0], vec![v0, v1], 1.5, 0.7, false).is_err()
    );
    let len_after = TapeScope::with_active(|t| t.len());
    assert_eq!(len_before, len_after);
    if let Some(mut tape) = guard.stop() {
        tape.clear();
    }

    // CM-1: monotonicity == 1.0 boundary eta4 == 0 / eta4 == 1 has no 0/0 NaN at knots
    let cm_eta0 = ConvexMonotoneInterpolator::try_new(
        vec![0.0, 1.0, 2.0, 3.0],
        vec![0.03, 0.06, 0.04, 0.04],
        0.3,
        1.0,
        false,
    )
    .unwrap();
    for x in [0.0, 1.0, 1.5, 2.0, 3.0] {
        assert!(cm_eta0.eval(x).is_finite());
        assert!(cm_eta0.primitive(x).is_finite());
        assert!(cm_eta0.derivative(x).is_finite());
    }

    // CM-2: exact IEEE-754 cancellation-free QuadMinSplit preserves force_positive >= 0
    let fp_bits = f64::from_bits(0x3fa0_0000_0000_0003);
    let cm_qmin = ConvexMonotoneInterpolator::try_new(
        vec![0.0, 1.0, 2.0],
        vec![0.01, 0.002, 2.0 * fp_bits - 0.002],
        1.0,
        0.7,
        true,
    )
    .unwrap();
    assert!(cm_qmin.eval(0.3) >= 0.0, "got {}", cm_qmin.eval(0.3));

    // CM-3: force_positive rejects negative section averages and handles zero section averages cleanly
    assert_eq!(
        ConvexMonotoneInterpolator::try_new(vec![0.0, 1.0], vec![0.01, -0.02], 0.3, 0.7, true),
        Err(InterpolationError::NonPositiveNode)
    );
    let cm_zero = ConvexMonotoneInterpolator::try_new(
        vec![0.0, 1.0, 2.0, 3.0],
        vec![0.01, 0.02, 0.0, 0.02],
        0.3,
        0.7,
        true,
    )
    .unwrap();
    for x in [1.0, 1.5, 2.0] {
        assert!(cm_zero.eval(x).is_finite() && cm_zero.eval(x) >= 0.0);
        assert!(cm_zero.primitive(x).is_finite());
        assert!(cm_zero.derivative(x).is_finite());
    }

    // CM-4: flat-curve AD wrt interior section average preserves exact Quadratic derivative & integral
    let ys_flat = vec![
        Dual::<1>::from_value(0.04),
        Dual::<1>::from_value(0.04),
        Dual::<1>::variable(0.04, 0),
        Dual::<1>::from_value(0.04),
    ];
    let cm_flat =
        ConvexMonotoneInterpolator::try_new(vec![0.0, 1.0, 2.0, 3.0], ys_flat, 1.0, 0.7, false)
            .unwrap();
    assert_close(
        cm_flat.eval(Dual::from_value(1.5)).d[0],
        1.25,
        1e-13,
        "flat-curve AD midpoint derivative",
    );
    assert_close(
        cm_flat.primitive(Dual::from_value(2.0 - 1e-9)).d[0],
        1.0,
        1e-7,
        "flat-curve AD primitive continuity",
    );

    // Small-scale curves (1e-15) must scale the flatness threshold so primitive(x) is continuous.
    let cm_tiny = ConvexMonotoneInterpolator::try_default(
        vec![0.0, 1.0, 2.0, 3.0],
        vec![0.0, 1e-15, 2e-15, 10e-15],
    )
    .unwrap();
    let p_left = cm_tiny.primitive(2.0 - 1e-12);
    let p_node = cm_tiny.primitive(2.0);
    assert_close(p_node, 3.0e-15, 1e-28, "small-scale primitive at node 2");
    assert!(
        ((p_left - p_node) / p_node).abs() < 1e-10,
        "small-scale primitive discontinuity: p(2-)={p_left:e} vs p(2)={p_node:e}"
    );
}

#[test]
fn positive_sections_keep_tiny_support_and_the_live_mass() {
    type D = Dual2<1>;
    let c = D::from_value;
    let rate = 1e-20;
    // The two fitted endpoints of the middle cell are equal. Each
    // positive edge contributes one half of the section's quoted area.
    let f = (0.04 + rate) / 2.;
    let width = 1.5 * rate / f;
    for q in [0., 0.3, 1.] {
        for x0 in [-2., -1.] {
            let cm = ConvexMonotoneInterpolator::new(
                vec![x0, x0 + 1., x0 + 2., x0 + 3.],
                vec![c(0.), c(0.04), D::variable(rate, 0), c(0.04)],
                q,
                0.7,
                true,
            );
            let middle = c(x0 + 1.5);
            assert_eq!(cm.eval(middle).val, 0.);
            let area = cm.primitive(middle);
            assert_close(area.d1[0], 0.5, 1e-14, "half mass");
            assert!(area.d2[0][0].abs() < 1e-11, "{area:?}");
            let side = if x0 == -1. { 1. } else { -1. };
            let edge = c(side * width * 0.5);
            let v = cm.eval(edge);
            assert_close(v.val, f / 4., 1e-16, "half edge");
            assert_close(
                cm.derivative(edge).val * width,
                -side * f,
                1e-15,
                "edge slope",
            );
            assert_eq!(cm.eval(c(x0 + 2.)).val, f);
        }
    }
}

#[test]
fn translated_positive_splits_use_distances_from_the_knots() {
    for q in [0., 0.3, 1.] {
        let shifted = |offset: f64| {
            let x = (0..=3).map(|i| offset + f64::from(i)).collect();
            ConvexMonotoneInterpolator::new(x, vec![0., 0.04, 0.0001, 0.04], q, 0.7, true)
        };
        let base = shifted(0.);
        let offset = 2f64.powi(49);
        let other = shifted(offset);
        for k in -1..=25 {
            let t = f64::from(k) / 8.;
            assert_eq!((t + offset) - offset, t);
            assert_eq!(other.eval(t + offset), base.eval(t));
            assert_eq!(other.primitive(t + offset), base.primitive(t));
            assert_eq!(other.derivative(t + offset), base.derivative(t));
        }
    }
}

#[test]
fn a_short_final_quadratic_preserves_its_integrated_average() {
    // Hagan and West equations 49–50. The cubic tail is measured
    // from the junction and has area (b-a)*width / 3.
    for a in [-1e-6, -1e-16, -1e-20] {
        let b = 0.5;
        let width = -3. * a / (b - a);
        let cm = ConvexMonotoneInterpolator::new(
            vec![-2., -1., 0., 1.],
            vec![0., 2. * a, 0., 2. * b],
            0.,
            1.,
            false,
        );
        let t = -0.5 * width;
        let expected = 2. * a + a * (1. + t) + (b - a) * width / 24.;
        assert_close(cm.primitive(t) / expected, 1., 2e-15, "cubic area");
        assert_close(cm.eval(t), a + (b - a) / 4., 2e-15, "quadratic");
        assert_close(cm.derivative(t) * width, b - a, 2e-15, "quadratic slope");
    }
}

#[test]
fn tiny_final_section_has_a_nonzero_query_slope_and_curvature() {
    // Equal-sign corrections, equations 53–56. The final section width
    // a/(a+b) is much smaller than the spacing just below one.
    let a = 1e-18;
    let width = a / (1. + a);
    let cm = ConvexMonotoneInterpolator::new(
        vec![-2., -1., 0., 1.],
        [0., 2. * a, 0., 2.].map(Dual2::<1>::from_value).to_vec(),
        0.,
        1.,
        false,
    );
    let t = Dual2::variable(-0.5, 0) * width;
    let f = cm.eval(t);
    let p = cm.primitive(t);
    assert_close(f.val, 0.25, 1e-15, "short section");
    assert_close(f.d1[0], 1., 1e-14, "scaled slope");
    assert_close(f.d2[0][0], 2., 1e-14, "scaled curvature");
    assert_close(p.d1[0] / width, f.val, 1e-14, "area derivative");
    assert_close(p.d2[0][0] / width, 1., 1e-14, "area curvature");
}

#[test]
fn average_units_do_not_change_the_positive_shape() {
    let curve = |scale: f64| {
        ConvexMonotoneInterpolator::new(
            vec![0., 1., 2., 3.],
            vec![0., 0.04 * scale, 0.001 * scale, 0.04 * scale],
            0.3,
            0.7,
            true,
        )
    };
    let base = curve(1.);
    for scale in [1e-200, 1e200] {
        let cm = curve(scale);
        for t in [0., 0.5, 1., 1.05, 1.5, 1.95, 2., 3., 4.] {
            assert_close(cm.eval(t) / scale, base.eval(t), 1e-14, "shape");
            assert_close(cm.primitive(t) / scale, base.primitive(t), 1e-14, "area");
            assert_close(cm.derivative(t) / scale, base.derivative(t), 1e-13, "slope");
        }
    }
}

#[test]
fn signed_primitive_and_extreme_widths_have_finite_limits() {
    let net =
        ConvexMonotoneInterpolator::new_default(vec![0., 1., 2., 3.], vec![0., 1e18, 1., -1e18]);
    assert_eq!(net.primitive(3.), 1.);
    let flat =
        ConvexMonotoneInterpolator::new_default(vec![-1e308, 0., 1e308], vec![0., 0.125, 0.125]);
    assert_eq!(flat.eval(0.), 0.125);
    assert_eq!(flat.derivative(0.), 0.);
    let wide = ConvexMonotoneInterpolator::new_default(vec![-1e308, 1e308], vec![0., 0.125]);
    assert_eq!(wide.primitive(1e308), 2.5e307);
}

#[test]
fn nonfinite_derived_integrals_restore_the_outer_tape() {
    let _guard = TapeScope::guard_with_hessian();
    let v = TapeScope::with_active(|t| t.input(f64::MAX));
    TapeScope::set_mark();
    let bad =
        ConvexMonotoneInterpolator::try_default(vec![0., 0.25, 2.], vec![TapeVar::zero(), v, v]);
    assert_eq!(bad.err(), Some(InterpolationError::NonFiniteNode));
    assert_eq!(TapeScope::with_active(|t| (t.len(), t.mark())), (1, 1));
}

#[test]
fn positive_monotone_parabolas_have_no_internal_floor_or_terminal_jump() {
    // The last cell is f(x)=39/64−21/64 (2−x)². Its roots are outside
    // the cell, so clipping would change an already positive average.
    for q in [0., 0.3, 1.] {
        let c =
            ConvexMonotoneInterpolator::new(vec![0., 1., 2.], vec![0., 0.0625, 0.5], q, 1., true);
        assert_eq!(c.eval(1.5), 0.52734375);
        assert_eq!(c.primitive(1.5), 0.271484375);
        assert_eq!(c.derivative(1.5), 0.328125);
        assert_close(c.primitive(2f64.next_down()), 0.5625, 2e-16, "left area");
        assert_eq!(c.primitive(2.), 0.5625);
        assert_eq!(c.eval(2.), 0.609375);
        assert_eq!(c.eval(3.), 0.609375);
        assert_eq!(c.derivative(2.), 0.);
        assert_eq!(c.primitive(3.), 0.5625 + 0.609375);
    }
}

#[test]
fn active_knot_scales_cancel_before_forming_the_primitive_curvature() {
    type D = Dual2<1>;
    // In the middle cell f(z) = z + h/2. With a very short axis the
    // curvature of the dimensionless primitive can overflow before scaling.
    for h in [2f64.powi(-665), f64::from_bits(1 << 32)] {
        let c = ConvexMonotoneInterpolator::new_default(
            vec![0., h, 2. * h, 3. * h],
            [0., h, 2. * h, 3. * h].map(D::from_value).to_vec(),
        );
        let q = D::variable(1.25 * h, 0);
        let y = c.eval(q);
        let p = c.primitive(q);
        assert_eq!((y.val, y.d1, y.d2), (1.75 * h, [1.], [[0.]]));
        assert_eq!((p.d1, p.d2), ([y.val], [[1.]]));
        assert_eq!(c.derivative(q).val, 1.);
    }
    // In the first cell f(z) = 0.75 v (1 + (z/h)^2).
    let h = 2f64.powi(600);
    let v = 2f64.powi(300);
    let c = ConvexMonotoneInterpolator::new_default(
        vec![0., h, 2. * h],
        [0., v, 2. * v].map(D::from_value).to_vec(),
    );
    let q = D::variable(0.5 * h, 0);
    let f = c.eval(q);
    assert_eq!(f.d2[0][0], 1.5 * v / h / h);
    assert_eq!(f.d2[0][0], c.derivative(q).d1[0]);
}

#[test]
fn narrow_cells_difference_the_section_averages_before_annualizing() {
    type D = Dual2<2>;
    let m = D::variable(0.042, 0);
    let u = D::variable(0.375, 1);
    let (prev, next) = (D::from_value(0.031), D::from_value(0.045));
    for h in [2f64.powi(-29), 2f64.powi(-40)] {
        let grid = vec![0., 1., 1. + h, 2.];
        assert_eq!(grid[2] - grid[1], h);
        let t = D::from_value(1.) + u * h;
        assert_eq!((t.val - 1.) / h, u.val);
        // Divide each endpoint deviation by h analytically.
        let a = (prev - m) / (1. + h);
        let b = next - m;
        let width = b * 3. / (b - a);
        let curved = (b - a) * 2. * (width - u) / (width * width);
        let quadratic = a * (u * 6. - 4.) + b * (u * 6. - 2.);
        for q in [0., 0.3, 1.] {
            let cm = ConvexMonotoneInterpolator::new(
                grid.clone(),
                vec![D::from_value(0.), prev, m, next],
                q,
                1.,
                true,
            );
            let d = cm.derivative(t);
            let r = curved * (1. - q) + quadratic * q;
            assert_close(d.val, r.val, 1e-15, "short-cell slope");
            for k in 0..2 {
                assert_close(d.d1[k], r.d1[k], 1e-12, "slope sensitivity");
                for j in 0..2 {
                    assert_close(d.d2[k][j], r.d2[k][j], 1e-9, "slope curvature");
                }
            }
        }
    }
}

#[test]
fn narrow_natural_end_cells_keep_the_neighboring_quote_delta() {
    type D = Dual2<1>;
    for h in [2f64.powi(-30), 2f64.powi(-60)] {
        for side in [1., -1.] {
            let outer = D::variable(0.03, 0);
            let near = D::from_value(0.07);
            let (x, y) = if side > 0. {
                (vec![0., h, 1.], vec![D::zero(), outer, near])
            } else {
                (vec![-1., -h, 0.], vec![D::zero(), near, outer])
            };
            let curve = ConvexMonotoneInterpolator::new_default(x, y);
            let t = D::from_value(side * h / 4.);
            let slope = curve.derivative(t);
            assert_close(side * slope.val, 0.03, 1e-15, "natural slope");
            assert_close(side * slope.d1[0], -0.75, 1e-15, "natural sensitivity");
        }
    }
}

#[test]
fn positive_zero_sections_retain_the_live_quote_and_the_next_fixing() {
    type D = Dual2<2>;
    let xs = vec![0., 1., 2., 3.];
    let curve = |marks| ConvexMonotoneInterpolator::new(xs.clone(), marks, 0.3, 0.7, true);
    let cm = curve(vec![
        D::from_value(-1.),
        D::from_value(0.02),
        D::variable(0., 0),
        D::from_value(0.03),
    ]);
    let t = D::variable(1.5, 1);
    let v = cm.eval(t);
    assert_eq!((v.val, v.d1), (0., [1., 0.]));
    let p = cm.primitive(t);
    assert_eq!((p.val, p.d1, p.d2[0][1]), (0.02, [0.5, 0.], 1.));
    let end = D::variable(2., 1);
    let p = cm.primitive(end);
    assert_eq!((p.val, p.d1[0]), (0.02, 1.));
    assert_eq!(p.d1[1], cm.eval(end).val);
    assert_eq!(p.d1[1], 0.015);

    let guard = TapeScope::guard_with_hessian();
    let zero = TapeScope::with_active(|t| t.input(0.));
    let query = TapeScope::with_active(|t| t.input(1.5));
    let c = TapeVar::from_f64;
    let v =
        ConvexMonotoneInterpolator::new(xs, vec![c(-1.), c(0.02), zero, c(0.03)], 0.3, 0.7, true)
            .primitive(query);
    let tape = guard.stop().unwrap();
    let (price, grad, hess) = tape.value_grad_and_hessian(&v, &[zero, query]);
    assert_eq!((price, grad[0], grad[1], hess[0][1]), (0.02, 0.5, 0., 1.));
}

#[test]
fn the_first_positive_contact_is_nonnegative_on_both_sides_of_the_vertex() {
    // At first contact the middle section is (1−(1+√2)u)².
    let sqrt2 = 2.0_f64.sqrt();
    let m = (3. - sqrt2) / 3.;
    for average in [m.next_down(), m, m.next_up()] {
        let c = ConvexMonotoneInterpolator::new(
            vec![0., 1., 2., 3.],
            vec![0., 2. - average, average, 4. - average],
            1.,
            1.,
            true,
        );
        for z in [sqrt2.next_down(), sqrt2, sqrt2.next_up()] {
            let v = c.eval(z);
            assert!((0. ..=1e-14).contains(&v), "{average:?} {z:?} {v:?}");
            assert!(c.derivative(z).abs() < 2e-14);
        }
        assert_close(
            c.primitive(2.) - c.primitive(1.),
            average,
            3e-16,
            "contact mass",
        );
    }
}
