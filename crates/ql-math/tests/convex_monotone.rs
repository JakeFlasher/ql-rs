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
