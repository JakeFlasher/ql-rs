use ql_ad::{Dual, Dual2, Real, TapeScope, TapeVar};
use ql_curves::FlatForwardCurve;
use ql_models::{
    AnalyticCcLgmFxOptionEngine, CcLgmFxOptionVegaParConverter, CrossAssetError, CrossAssetModel,
    FxBsComponent, FxOptionQuote, IrLgm1fParametrization, calibrate_cam_fx_vols,
};
use ql_time::Date;
use ql_vol::black76_greeks;

fn assert_close(actual: f64, expected: f64, tol: f64, label: &str) {
    assert!(
        actual.is_finite() && (actual - expected).abs() <= tol,
        "{label}: actual={actual} vs expected={expected}, diff={} (tol={tol})",
        (actual - expected).abs()
    );
}

#[test]
fn cc_lgm_fx_vega_par_identity_lower_triangular_and_central_fd_vs_analytic_engine() {
    let option_times = [0.5_f64, 1.0, 2.0, 3.0, 5.0];
    let fx_knots = vec![0.5, 1.0, 2.0, 3.0];
    let fx_vols = vec![0.112_f64, 0.128, 0.135, 0.141, 0.138];

    let ir_dom = IrLgm1fParametrization::from_hull_white_piecewise(
        vec![1.0, 3.0],
        vec![0.04, 0.03, 0.025],
        vec![0.0085, 0.0105, 0.0095],
    )
    .unwrap();
    let ir_for = IrLgm1fParametrization::from_lgm_piecewise(
        vec![0.75, 2.5],
        vec![0.02, 0.035, 0.03],
        vec![0.0075, 0.0090, 0.0110],
    )
    .unwrap();
    let fx = FxBsComponent::piecewise(1.12, fx_knots.clone(), fx_vols.clone()).unwrap();

    let rho_dom_for = 0.45_f64;
    let rho_dom_fx = -0.30_f64;
    let rho_for_fx = 0.25_f64;

    let conv = CcLgmFxOptionVegaParConverter::try_new(
        &ir_dom,
        &ir_for,
        &fx,
        rho_dom_for,
        rho_dom_fx,
        rho_for_fx,
        &option_times,
    )
    .unwrap();

    // Cross-check from_cam convenience constructor matches try_new bit-for-bit.
    let cam = CrossAssetModel::try_ir_fx(
        vec![ir_dom.clone(), ir_for.clone()],
        vec![fx.clone()],
        vec![
            vec![1.0, rho_dom_for, rho_dom_fx],
            vec![rho_dom_for, 1.0, rho_for_fx],
            vec![rho_dom_fx, rho_for_fx, 1.0],
        ],
    )
    .unwrap();
    let conv_cam = CcLgmFxOptionVegaParConverter::from_cam(&cam, 0, &option_times).unwrap();
    assert_eq!(conv, conv_cam);
    let mut stale = conv.clone();
    let v = vec![1.; stale.option_times.len()];
    stale.option_times[1] = stale.option_times[0];
    assert!(matches!(
        stale.convert_model_sigma_sensi_to_par_vega(&v),
        Err(CrossAssetError::InvalidKnotTimes(_))
    ));
    stale.option_times[1] = conv.option_times[1];
    stale.dpardzero[1][1] = 0.;
    assert!(matches!(
        stale.convert_par_vega_to_model_sigma_sensi(&v),
        Err(CrossAssetError::CalibrationFailed { step: 1, .. })
    ));
    let mut broken = conv_cam;
    broken.dzerodpar[0].clear();
    let sens = vec![1.; option_times.len()];
    assert!(matches!(
        broken.convert_model_sigma_sensi_to_par_vega(&sens),
        Err(CrossAssetError::ParameterLengthMismatch(_))
    ));
    broken.dpardzero.pop();
    assert!(matches!(
        broken.convert_par_vega_to_model_sigma_sensi(&sens),
        Err(CrossAssetError::ParameterLengthMismatch(_))
    ));

    let engine = AnalyticCcLgmFxOptionEngine::try_new(
        &ir_dom,
        &ir_for,
        &fx,
        rho_dom_for,
        rho_dom_fx,
        rho_for_fx,
    )
    .unwrap();

    let n = option_times.len();
    for i in 0..n {
        let eng_vol = engine.implied_volatility(option_times[i]).unwrap();
        assert_close(
            conv.base_implied_vols[i],
            eng_vol,
            1e-15,
            &format!("base_implied_vols[{i}]"),
        );
    }

    // 1. Strict lower-triangular structure of both dpardzero and dzerodpar.
    for i in 0..n {
        for j in (i + 1)..n {
            assert_eq!(conv.dpardzero[i][j], 0.0, "dpardzero upper [{i}][{j}]");
            assert_eq!(conv.dzerodpar[i][j], 0.0, "dzerodpar upper [{i}][{j}]");
        }
    }

    // 2. Exact inverse check: dpardzero * dzerodpar == I and dzerodpar * dpardzero == I (< 1e-13).
    let j_mat = conv.dpardzero_f64();
    let j_inv = conv.dzerodpar_f64();
    let prod_r = &j_mat * &j_inv;
    let prod_l = &j_inv * &j_mat;
    for i in 0..n {
        for j in 0..n {
            let id = if i == j { 1.0 } else { 0.0 };
            assert_close(prod_r[(i, j)], id, 1e-13, &format!("(J*J^-1)[{i},{j}]"));
            assert_close(prod_l[(i, j)], id, 1e-13, &format!("(J^-1*J)[{i},{j}]"));
        }
    }

    // 3. Compare every entry dpardzero[i][j] against 1e-6 central-FD bump of AnalyticCcLgmFxOptionEngine.
    let h = 1e-6_f64;
    for j in 0..n {
        let mut v_up = fx_vols.clone();
        let mut v_dn = fx_vols.clone();
        v_up[j] += h;
        v_dn[j] -= h;
        let fx_up = FxBsComponent::piecewise(1.12, fx_knots.clone(), v_up).unwrap();
        let fx_dn = FxBsComponent::piecewise(1.12, fx_knots.clone(), v_dn).unwrap();
        let eng_up = AnalyticCcLgmFxOptionEngine::try_new(
            &ir_dom,
            &ir_for,
            &fx_up,
            rho_dom_for,
            rho_dom_fx,
            rho_for_fx,
        )
        .unwrap();
        let eng_dn = AnalyticCcLgmFxOptionEngine::try_new(
            &ir_dom,
            &ir_for,
            &fx_dn,
            rho_dom_for,
            rho_dom_fx,
            rho_for_fx,
        )
        .unwrap();
        for i in 0..n {
            let fd = (eng_up.implied_volatility(option_times[i]).unwrap()
                - eng_dn.implied_volatility(option_times[i]).unwrap())
                / (2.0 * h);
            assert_close(
                conv.dpardzero[i][j],
                fd,
                1e-9,
                &format!("dpardzero[{i}][{j}] vs central FD"),
            );
        }
    }
}

#[test]
fn dzerodpar_matches_calibrate_cam_fx_vols_dual_jacobian_and_portfolio_vega_conversion() {
    let option_times = [0.5_f64, 1.0, 2.0, 3.0, 5.0];
    let mkt_vols = [0.115_f64, 0.122, 0.128, 0.132, 0.135];
    let spot0 = 1.14_f64;
    let rho_dom_for = 0.40_f64;
    let rho_dom_fx = -0.28_f64;
    let rho_for_fx = 0.22_f64;

    let ir_dom_f = IrLgm1fParametrization::from_lgm_piecewise(
        vec![1.0, 3.0],
        vec![0.03, 0.025, 0.02],
        vec![0.009, 0.011, 0.010],
    )
    .unwrap();
    let ir_for_f = IrLgm1fParametrization::from_lgm_piecewise(
        vec![1.0, 3.0],
        vec![0.025, 0.02, 0.018],
        vec![0.008, 0.0095, 0.0105],
    )
    .unwrap();

    // 1. Calibrate FxBsComponent with Dual<5> seeded on the 5 market quotes.
    let ir_dom_d = IrLgm1fParametrization::from_lgm_piecewise(
        vec![1.0, 3.0],
        vec![0.03, 0.025, 0.02]
            .into_iter()
            .map(Dual::<5>::from_value)
            .collect(),
        vec![0.009, 0.011, 0.010]
            .into_iter()
            .map(Dual::<5>::from_value)
            .collect(),
    )
    .unwrap();
    let ir_for_d = IrLgm1fParametrization::from_lgm_piecewise(
        vec![1.0, 3.0],
        vec![0.025, 0.02, 0.018]
            .into_iter()
            .map(Dual::<5>::from_value)
            .collect(),
        vec![0.008, 0.0095, 0.0105]
            .into_iter()
            .map(Dual::<5>::from_value)
            .collect(),
    )
    .unwrap();
    let quotes_d: Vec<FxOptionQuote<Dual<5>>> = option_times
        .iter()
        .zip(mkt_vols.iter())
        .enumerate()
        .map(|(j, (&t, &v))| FxOptionQuote::new(t, Dual::variable(v, j)))
        .collect();
    let fx_cal_d = calibrate_cam_fx_vols(
        Dual::from_value(spot0),
        &ir_dom_d,
        &ir_for_d,
        Dual::from_value(rho_dom_for),
        Dual::from_value(rho_dom_fx),
        Dual::from_value(rho_for_fx),
        &quotes_d,
    )
    .unwrap();

    let cal_vols_f64: Vec<f64> = fx_cal_d.vols().iter().map(|v| v.val).collect();
    let fx_cal_f64 =
        FxBsComponent::piecewise(spot0, fx_cal_d.knot_times().to_vec(), cal_vols_f64.clone())
            .unwrap();
    let conv = CcLgmFxOptionVegaParConverter::try_new(
        &ir_dom_f,
        &ir_for_f,
        &fx_cal_f64,
        rho_dom_for,
        rho_dom_fx,
        rho_for_fx,
        &option_times,
    )
    .unwrap();

    // Base implied vols must recover market quotes, and dzerodpar[k][j] == d(sigma_FX,k)/d(mkt_vol_j)!
    for k in 0..5 {
        assert_close(
            conv.base_implied_vols[k],
            mkt_vols[k],
            1e-13,
            "reprice mkt vol",
        );
        for (j, (&inv_kj, &cal_kj)) in conv.dzerodpar[k]
            .iter()
            .zip(fx_cal_d.vols()[k].d.iter())
            .enumerate()
        {
            assert_close(
                inv_kj,
                cal_kj,
                1e-13,
                &format!("dzerodpar[{k}][{j}] vs calibrate_cam_fx_vols Dual"),
            );
        }
    }

    // 2. Portfolio vega conversion check:
    // Price a multi-expiry FX option portfolio under AnalyticCcLgmFxOptionEngine:
    // (a) direct bump-and-recalibrate Dual<5> wrt market quotes, vs
    // (b) model sigma sensitivity Dual<5> wrt fx.vols() converted via convert_model_sigma_sensi_to_par_vega!
    let dom_curve_d = FlatForwardCurve::new(Date(0), Dual::<5>::from_value(0.04));
    let for_curve_d = FlatForwardCurve::new(Date(0), Dual::<5>::from_value(0.02));
    let trades = [
        (0.75, 1.15, true, 1.0),
        (2.0, 1.22, true, -0.6),
        (3.5, 1.08, false, 1.4),
        (5.0, 1.25, true, 0.8),
    ];

    let eng_par_d = AnalyticCcLgmFxOptionEngine::try_new(
        &ir_dom_d,
        &ir_for_d,
        &fx_cal_d,
        Dual::from_value(rho_dom_for),
        Dual::from_value(rho_dom_fx),
        Dual::from_value(rho_for_fx),
    )
    .unwrap();
    let mut pv_par_d = Dual::<5>::from_value(0.0);
    for &(t, k, is_call, w) in &trades {
        pv_par_d += eng_par_d
            .price(&dom_curve_d, &for_curve_d, t, Dual::from_value(k), is_call)
            .unwrap()
            * w;
    }

    let fx_zero_d = FxBsComponent::piecewise(
        Dual::from_value(spot0),
        fx_cal_d.knot_times().to_vec(),
        cal_vols_f64
            .iter()
            .enumerate()
            .map(|(j, &v)| Dual::<5>::variable(v, j))
            .collect(),
    )
    .unwrap();
    let eng_zero_d = AnalyticCcLgmFxOptionEngine::try_new(
        &ir_dom_d,
        &ir_for_d,
        &fx_zero_d,
        Dual::from_value(rho_dom_for),
        Dual::from_value(rho_dom_fx),
        Dual::from_value(rho_for_fx),
    )
    .unwrap();
    let mut pv_zero_d = Dual::<5>::from_value(0.0);
    for &(t, k, is_call, w) in &trades {
        pv_zero_d += eng_zero_d
            .price(&dom_curve_d, &for_curve_d, t, Dual::from_value(k), is_call)
            .unwrap()
            * w;
    }

    let model_sigma_sensi = pv_zero_d.d.to_vec();
    let par_vega = conv
        .convert_model_sigma_sensi_to_par_vega(&model_sigma_sensi)
        .unwrap();
    let roundtrip_sigma = conv
        .convert_par_vega_to_model_sigma_sensi(&par_vega)
        .unwrap();

    for j in 0..5 {
        assert_close(
            par_vega[j],
            pv_par_d.d[j],
            1e-12,
            &format!("portfolio par_vega[{j}] vs direct Dual recal"),
        );
        assert_close(
            roundtrip_sigma[j],
            model_sigma_sensi[j],
            1e-13,
            &format!("roundtrip sigma_sensi[{j}]"),
        );
    }

    // 3. Single ATMF pillar option at T_2 = 2.0 must have unit-localized par vega on pillar 2!
    let t_p = option_times[2];
    let df_d = (-0.04 * t_p).exp();
    let df_f = (-0.02 * t_p).exp();
    let fwd_p = spot0 * df_f / df_d;
    let pv_pillar = eng_zero_d
        .price(
            &dom_curve_d,
            &for_curve_d,
            t_p,
            Dual::from_value(fwd_p),
            true,
        )
        .unwrap();
    let par_pillar = conv
        .convert_model_sigma_sensi_to_par_vega(&pv_pillar.d)
        .unwrap();
    let (_, _, _, bs_vega_atmf, _, _, _, _) =
        black76_greeks(fwd_p, fwd_p, mkt_vols[2], t_p, df_d, true);
    for (j, &vega_j) in par_pillar.iter().enumerate() {
        let expected = if j == 2 { bs_vega_atmf } else { 0.0 };
        assert_close(
            vega_j,
            expected,
            1e-12,
            &format!("pillar ATMF par_vega[{j}]"),
        );
    }
}

#[test]
fn zero_ir_closed_form_limit_and_non_aligned_fx_knots() {
    let option_times = [0.25_f64, 1.0, 2.5, 4.0];
    let ir_zero = IrLgm1fParametrization::from_lgm_constant(0.03, 0.0).unwrap();

    // 1. Constant FX vol with zero IR: row sums of dpardzero == 1 and J_{ij} = (T_j - T_{j-1}) / T_i.
    let fx_const = FxBsComponent::constant(1.20, 0.14).unwrap();
    let conv_const = CcLgmFxOptionVegaParConverter::try_new(
        &ir_zero,
        &ir_zero,
        &fx_const,
        0.0,
        0.0,
        0.0,
        &option_times,
    )
    .unwrap();
    for i in 0..option_times.len() {
        assert_close(
            conv_const.base_implied_vols[i],
            0.14,
            1e-15,
            "const base vol",
        );
        let mut row_sum = 0.0;
        for j in 0..=i {
            let dt = if j == 0 {
                option_times[0]
            } else {
                option_times[j] - option_times[j - 1]
            };
            let expected = dt / option_times[i];
            assert_close(
                conv_const.dpardzero[i][j],
                expected,
                1e-14,
                &format!("const zero-IR J[{i}][{j}]"),
            );
            row_sum += conv_const.dpardzero[i][j];
        }
        assert_close(row_sum, 1.0, 1e-14, "const zero-IR row sum");
    }

    // 2. Non-aligned FX knots (fx knots at [0.6, 1.8] while option expiries are [0.25, 1.0, 2.5, 4.0]):
    // verify dpardzero[i][j] against shifting sigma(u) by ±h on [T_{j-1}, T_j] via merged piecewise grid!
    let ir_dom = IrLgm1fParametrization::from_lgm_constant(0.05, 0.011).unwrap();
    let ir_for = IrLgm1fParametrization::from_lgm_constant(0.03, 0.009).unwrap();
    let fx_mis = FxBsComponent::piecewise(1.10, vec![0.6, 1.8], vec![0.10, 0.15, 0.12]).unwrap();
    let conv_mis = CcLgmFxOptionVegaParConverter::try_new(
        &ir_dom,
        &ir_for,
        &fx_mis,
        0.35,
        -0.25,
        0.20,
        &option_times,
    )
    .unwrap();

    // Build refined grid with all knots {0.25, 0.6, 1.0, 1.8, 2.5, 4.0} to bump [T_{j-1}, T_j] directly.
    let refined_knots = vec![0.25, 0.6, 1.0, 1.8, 2.5, 4.0];
    let h = 1e-6_f64;
    let build_bumped = |t_a: f64, t_b: f64, shift: f64| {
        let mut vols = Vec::with_capacity(refined_knots.len() + 1);
        for seg in 0..=refined_knots.len() {
            let s_start = if seg == 0 {
                0.0
            } else {
                refined_knots[seg - 1]
            };
            let s_end = if seg < refined_knots.len() {
                refined_knots[seg]
            } else {
                10.0
            };
            let mid = 0.5 * (s_start + s_end);
            let base = fx_mis.sigma(mid);
            let bumped = if mid > t_a && mid < t_b {
                base + shift
            } else {
                base
            };
            vols.push(bumped);
        }
        FxBsComponent::piecewise(1.10, refined_knots.clone(), vols).unwrap()
    };

    for j in 0..option_times.len() {
        let t_a = if j == 0 { 0.0 } else { option_times[j - 1] };
        let t_b = option_times[j];
        let fx_up = build_bumped(t_a, t_b, h);
        let fx_dn = build_bumped(t_a, t_b, -h);
        let e_up =
            AnalyticCcLgmFxOptionEngine::try_new(&ir_dom, &ir_for, &fx_up, 0.35, -0.25, 0.20)
                .unwrap();
        let e_dn =
            AnalyticCcLgmFxOptionEngine::try_new(&ir_dom, &ir_for, &fx_dn, 0.35, -0.25, 0.20)
                .unwrap();
        for i in 0..option_times.len() {
            let fd = (e_up.implied_volatility(option_times[i]).unwrap()
                - e_dn.implied_volatility(option_times[i]).unwrap())
                / (2.0 * h);
            assert_close(
                conv_mis.dpardzero[i][j],
                fd,
                1e-9,
                &format!("non-aligned dpardzero[{i}][{j}]"),
            );
        }
    }

    // 3. Single-pillar (n = 1) and zero/negative LGM mean-reversion regimes.
    for &kappa in &[0.0_f64, -0.03] {
        let ir_d = IrLgm1fParametrization::from_lgm_constant(kappa, 0.011).unwrap();
        let ir_f = IrLgm1fParametrization::from_lgm_constant(-kappa, 0.009).unwrap();
        let fx_1 = FxBsComponent::constant(1.15, 0.13).unwrap();
        let c1 =
            CcLgmFxOptionVegaParConverter::try_new(&ir_d, &ir_f, &fx_1, 0.3, -0.2, 0.15, &[1.5])
                .unwrap();
        assert_close(
            c1.dpardzero[0][0] * c1.dzerodpar[0][0],
            1.0,
            1e-14,
            "single-pillar inverse",
        );
        let fx_up = FxBsComponent::constant(1.15, 0.13 + h).unwrap();
        let fx_dn = FxBsComponent::constant(1.15, 0.13 - h).unwrap();
        let fd = (AnalyticCcLgmFxOptionEngine::try_new(&ir_d, &ir_f, &fx_up, 0.3, -0.2, 0.15)
            .unwrap()
            .implied_volatility(1.5)
            .unwrap()
            - AnalyticCcLgmFxOptionEngine::try_new(&ir_d, &ir_f, &fx_dn, 0.3, -0.2, 0.15)
                .unwrap()
                .implied_volatility(1.5)
                .unwrap())
            / (2.0 * h);
        assert_close(c1.dpardzero[0][0], fd, 1e-10, "single-pillar FD");
    }
}

#[test]
fn dual_dual2_tapevar_ad_through_converter_and_arena_tape_rollback() {
    let option_times = [1.0_f64, 2.0, 4.0];
    let fx_knots = vec![1.0, 2.0];
    let base = [-0.25_f64, 0.20, 0.13]; // (rho_dom_fx, rho_for_fx, fx_vol_0)

    fn eval_par_vega_0<T: Real>(rho_dfx: T, rho_ffx: T, sig0: T) -> T {
        let ir_d = IrLgm1fParametrization::from_lgm_constant(T::from_f64(0.03), T::from_f64(0.01))
            .unwrap();
        let ir_f =
            IrLgm1fParametrization::from_lgm_constant(T::from_f64(0.025), T::from_f64(0.009))
                .unwrap();
        let fx = FxBsComponent::piecewise(
            T::from_f64(1.12),
            vec![1.0, 2.0],
            vec![sig0, T::from_f64(0.145), T::from_f64(0.15)],
        )
        .unwrap();
        let conv = CcLgmFxOptionVegaParConverter::try_new(
            &ir_d,
            &ir_f,
            &fx,
            T::from_f64(0.35),
            rho_dfx,
            rho_ffx,
            &[1.0, 2.0, 4.0],
        )
        .unwrap();
        let sens = [T::from_f64(0.25), T::from_f64(0.40), T::from_f64(0.35)];
        conv.convert_model_sigma_sensi_to_par_vega(&sens).unwrap()[0]
    }

    let u_d2: [Dual2<3>; 3] = std::array::from_fn(|i| Dual2::variable(base[i], i));
    let out_d2 = eval_par_vega_0(u_d2[0], u_d2[1], u_d2[2]);

    let guard = TapeScope::guard_with_hessian();
    let vars: Vec<TapeVar> = base
        .iter()
        .map(|&v| TapeScope::with_active(|tp| tp.input(v)))
        .collect();
    let out_tv = eval_par_vega_0(vars[0], vars[1], vars[2]);
    let mut tape = guard.stop().unwrap();
    let (tv_val, tv_g, tv_h) = tape.value_grad_and_hessian(&out_tv, &vars);
    tape.clear();

    assert_close(tv_val, out_d2.val, 1e-14, "converter AD val");
    let h = 1e-5;
    for i in 0..3 {
        assert_close(
            tv_g[i],
            out_d2.d1[i],
            1e-12,
            &format!("converter grad[{i}]"),
        );
        let mut a = base;
        let mut b = base;
        a[i] += h;
        b[i] -= h;
        let fd =
            (eval_par_vega_0(a[0], a[1], a[2]) - eval_par_vega_0(b[0], b[1], b[2])) / (2.0 * h);
        assert_close(out_d2.d1[i], fd, 1e-7, &format!("converter FD grad[{i}]"));
        for j in 0..3 {
            assert_close(
                tv_h[i][j],
                out_d2.d2[i][j],
                1e-10,
                &format!("converter hess[{i}][{j}]"),
            );
        }
    }

    // ArenaTape rollback-on-error invariance across all error paths.
    {
        let guard = TapeScope::guard();
        let rho_df = TapeScope::with_active(|t| t.input(0.35));
        let rho_dx = TapeScope::with_active(|t| t.input(-0.25));
        let rho_fx = TapeScope::with_active(|t| t.input(0.20));
        let ir_d = IrLgm1fParametrization::from_lgm_constant(
            TapeVar::from_f64(0.03),
            TapeVar::from_f64(0.01),
        )
        .unwrap();
        let ir_f = IrLgm1fParametrization::from_lgm_constant(
            TapeVar::from_f64(0.02),
            TapeVar::from_f64(0.009),
        )
        .unwrap();
        let fx = FxBsComponent::piecewise(
            TapeVar::from_f64(1.12),
            fx_knots,
            vec![
                TapeVar::from_f64(0.13),
                TapeVar::from_f64(0.14),
                TapeVar::from_f64(0.15),
            ],
        )
        .unwrap();
        let valid_conv = CcLgmFxOptionVegaParConverter::try_new(
            &ir_d,
            &ir_f,
            &fx,
            rho_df,
            rho_dx,
            rho_fx,
            &option_times,
        )
        .unwrap();

        let zero_ir = IrLgm1fParametrization::from_lgm_constant(
            TapeVar::from_f64(0.03),
            TapeVar::from_f64(0.0),
        )
        .unwrap();
        let zero_fx =
            FxBsComponent::constant(TapeVar::from_f64(1.12), TapeVar::from_f64(0.0)).unwrap();
        let bad_rho = TapeScope::with_active(|t| t.input(0.95));
        let neg_bad_rho = -bad_rho;
        let base_len = TapeScope::with_active(|t| t.len());

        // 1. Empty option_times.
        assert!(matches!(
            CcLgmFxOptionVegaParConverter::try_new(&ir_d, &ir_f, &fx, rho_df, rho_dx, rho_fx, &[]),
            Err(CrossAssetError::InvalidKnotTimes(_))
        ));
        assert_eq!(TapeScope::with_active(|t| t.len()), base_len);

        // 2. Non-increasing option_times.
        assert!(matches!(
            CcLgmFxOptionVegaParConverter::try_new(
                &ir_d,
                &ir_f,
                &fx,
                rho_df,
                rho_dx,
                rho_fx,
                &[1.0, 1.0, 2.0],
            ),
            Err(CrossAssetError::InvalidKnotTimes(_))
        ));
        assert_eq!(TapeScope::with_active(|t| t.len()), base_len);

        // 3. Non-positive option_times.
        assert!(matches!(
            CcLgmFxOptionVegaParConverter::try_new(
                &ir_d,
                &ir_f,
                &fx,
                rho_df,
                rho_dx,
                rho_fx,
                &[0.0, 1.0],
            ),
            Err(CrossAssetError::InvalidTimeWindow(_))
        ));
        assert_eq!(TapeScope::with_active(|t| t.len()), base_len);

        // 4. Non-PSD correlation matrix (0.95, 0.95, -0.95).
        assert!(matches!(
            CcLgmFxOptionVegaParConverter::try_new(
                &ir_d,
                &ir_f,
                &fx,
                bad_rho,
                bad_rho,
                neg_bad_rho,
                &option_times,
            ),
            Err(CrossAssetError::NonPsdCorrelation)
        ));
        assert_eq!(TapeScope::with_active(|t| t.len()), base_len);

        // 5. Zero variance / singular Jacobian.
        assert!(matches!(
            CcLgmFxOptionVegaParConverter::try_new(
                &zero_ir,
                &zero_ir,
                &zero_fx,
                rho_df,
                rho_dx,
                rho_fx,
                &option_times,
            ),
            Err(CrossAssetError::CalibrationFailed { step: 0, .. })
        ));
        assert_eq!(TapeScope::with_active(|t| t.len()), base_len);

        // 6. Length mismatch in conversion helpers.
        assert!(matches!(
            valid_conv.convert_model_sigma_sensi_to_par_vega(&[TapeVar::from_f64(1.0)]),
            Err(CrossAssetError::ParameterLengthMismatch(_))
        ));
        assert_eq!(TapeScope::with_active(|t| t.len()), base_len);

        assert!(matches!(
            valid_conv.convert_par_vega_to_model_sigma_sensi(&[
                TapeVar::from_f64(1.0),
                TapeVar::from_f64(f64::NAN),
                TapeVar::from_f64(1.0),
            ]),
            Err(CrossAssetError::NonFiniteInput(_))
        ));
        assert_eq!(TapeScope::with_active(|t| t.len()), base_len);

        let mut tape = guard.stop().unwrap();
        tape.clear();
    }
}

#[test]
fn rapid_hull_white_offset_keeps_the_fx_vega_boundary_layer() {
    // At ρ = −1, η = σ κ and constant spot volatility σ, the total
    // loading is σ exp(−κ(1−u)). The derivative in the FX bucket
    // integrates exp(−κ(1−u)) with the rate loading held fixed.
    let z = IrLgm1fParametrization::from_lgm_constant(0., 0.).unwrap();
    let fx = FxBsComponent::constant(1., 0.25).unwrap();
    for k in [1e4, 1e6, 1e16, 1e100, 1e200] {
        let d = IrLgm1fParametrization::from_hull_white_constant(k, 0.25 * k).unwrap();
        let v = CcLgmFxOptionVegaParConverter::try_new(&d, &z, &fx, 0., -1., 0., &[1.]).unwrap();
        let expected = (2. / k).sqrt();
        assert_close(v.dpardzero[0][0] / expected, 1., 2e-12, "fast FX vega");
        assert_close(v.dzerodpar[0][0] * expected, 1., 2e-12, "fast inverse");
    }
}

#[test]
fn adjacent_fx_vega_buckets_keep_active_shifts_and_resolve_nonzero_diagonals() {
    let c = Dual2::<1>::from_value;
    let zr = IrLgm1fParametrization::from_lgm_constant(c(0.), c(0.)).unwrap();
    let t = 1_f64.next_up();
    for scale in [0.2, 1e-200, 1e160] {
        let sigma = Dual2::variable(1., 0) * scale;
        let quote = |expiry| FxOptionQuote::new(expiry, sigma);
        let fx =
            calibrate_cam_fx_vols(c(1.), &zr, &zr, c(0.), c(0.), c(0.), &[quote(1.), quote(t)])
                .unwrap();
        let conv =
            CcLgmFxOptionVegaParConverter::try_new(&zr, &zr, &fx, c(0.), c(0.), c(0.), &[1., t])
                .unwrap();
        for v in [fx.vols()[0], fx.vols()[1], conv.base_implied_vols[1]] {
            let v = v / scale;
            assert_close(v.val, 1., 1e-13, "constant volatility");
            assert_close(v.d1[0], 1., 1e-13, "parallel shift");
            assert_close(v.d2[0][0], 0., 1e-13, "parallel curvature");
        }
        let d = conv.dpardzero[1][1];
        assert_close(d.val * t / (t - 1.), 1., 1e-13, "narrow positive diagonal");
        assert_close(d.d1[0] * t / (t - 1.), 0., 1e-13, "row shift");
        assert_close(conv.dzerodpar[1][1].val * d.val, 1., 1e-13, "inverse");
        assert!(matches!(
            CcLgmFxOptionVegaParConverter::try_new(&zr, &zr, &fx, c(0.), c(0.), c(0.), &[1., 1.]),
            Err(CrossAssetError::InvalidKnotTimes(_))
        ));
    }
}

#[test]
fn fx_variance_and_strip_preserve_nested_quote_risk() {
    type J = ql_ad::Jet1<Dual2<1>>;
    let c = J::from_f64;
    let ir = IrLgm1fParametrization::from_lgm_constant(c(0.), c(0.)).unwrap();
    let v = J::variable(Dual2::variable(0.25, 0));
    let fx = FxBsComponent::piecewise(c(1.), vec![1.], vec![c(0.2), v]).unwrap();
    let e = AnalyticCcLgmFxOptionEngine::try_new(&ir, &ir, &fx, c(0.), c(0.), c(0.)).unwrap();
    let vol = e.implied_volatility(2.).unwrap();
    let quotes = [FxOptionQuote::new(1., c(0.2)), FxOptionQuote::new(2., v)];
    let fit = calibrate_cam_fx_vols(c(1.), &ir, &ir, c(0.), c(0.), c(0.), &quotes).unwrap();
    for (got, reference) in [
        (vol, ((v * v + 0.04) * 0.5).sqrt()),
        (fit.vols()[1], (v * v * 2. - 0.04).sqrt()),
    ] {
        assert_close(
            got.dv.d2[0][0],
            reference.dv.d2[0][0],
            1e-11,
            "third quote derivative",
        );
    }
}

#[test]
fn fx_integrated_variance_respects_the_interval_even_if_sigma_squared_is_unrepresentable() {
    type D = Dual2<1>;
    let c = D::from_value;
    let ir = IrLgm1fParametrization::from_lgm_constant(c(0.), c(0.)).unwrap();
    // The volatility can have ordinary scale while the quote seed
    // and the interval cancel. The Hessian is 2 Δt (dσ/dq)².
    for (dt, seed) in [(1e-200, 1e200), (1e200, 1e-200)] {
        let sigma = c(0.25) + D::variable(0., 0) * seed;
        let fx = FxBsComponent::constant(c(1.), sigma).unwrap();
        let engine =
            AnalyticCcLgmFxOptionEngine::try_new(&ir, &ir, &fx, c(0.), c(0.), c(0.)).unwrap();
        let var = engine.implied_variance(dt).unwrap();
        assert_close(var.val / dt, 0.0625, 1e-14, "ordinary volatility");
        assert_close(var.d1[0], 0.5, 1e-14, "scaled variance slope");
        assert_close(var.d2[0][0] / seed, 2., 1e-14, "scaled variance curvature");
    }
    for (s, t, expected) in [(1e160, 1e-40, 1e280), (1e-170, 1e40, 1e-300)] {
        let v = D::variable(1., 0) * s;
        for fx in [
            FxBsComponent::constant(c(1.), v).unwrap(),
            FxBsComponent::piecewise(c(1.), vec![t * 0.5], vec![v, v]).unwrap(),
        ] {
            let e =
                AnalyticCcLgmFxOptionEngine::try_new(&ir, &ir, &fx, c(0.), c(0.), c(0.)).unwrap();
            for var in [
                fx.variance(t),
                fx.variance(t * 0.5) * 2.,
                e.implied_variance(t).unwrap(),
                e.forward_implied_variance(t * 0.5, t).unwrap() * 2.,
            ] {
                let x = var / expected;
                assert_close(x.val, 1., 1e-13, "integrated variance");
                assert_close(x.d1[0], 2., 1e-13, "variance slope");
                assert_close(x.d2[0][0], 2., 1e-13, "variance curvature");
            }
        }
    }
}
