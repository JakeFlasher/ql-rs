use ql_ad::{Dual, Dual2, Real, TapeScope, TapeVar};
use ql_curves::{DiscountCurve, FlatForwardCurve, YieldTermStructure};
use ql_fx::{
    Adi3dConfig, CallableTarnPrdcSpec, FxSkewSpec, FxVolCalibrationInput, HV_THETA_2D_L_STABLE,
    HV_THETA_3D_DEFAULT, LsmcConfig, PiecewiseVolSchedule, PrdcCouponPeriod, PrdcFundingLeg,
    PrdcKnockoutTiming, PrdcNoteSpec, PrdcTarnSpec, TargetRedemptionStyle,
    XccyBermudanSwaptionSpec, XccyHybrid3fModel, XccyMarketCurves, XccyNotionalSpec,
    XccyPrdc3fError, XccySwapLeg, XccySwaptionDirection, calibrate_3f_xccy_fx_vols,
    try_price_callable_tarn_prdc_adi_3d, try_price_callable_tarn_prdc_lsmc,
    try_price_prdc_note_hybrid, try_price_xccy_bermudan_swaption_adi_3d,
    try_price_xccy_bermudan_swaption_lsmc,
};
use ql_time::Date;

fn ref_date() -> Date {
    Date::from_ymd(2026, 1, 2).unwrap()
}

// =============================================================================
// Independent 1D Domestic Hull-White / LGM1F Crank-Nicolson Bermudan Reference
// =============================================================================

/// Completely independent 1D Hull-White 1F finite-difference Bermudan swaption reference
/// pricer (in domestic forward-discounted value $U(t, x_d) = P_d(0, t) V(t, x_d)$) for
/// verifying the $\sigma_f = \sigma_S = 0$ collapse of the 3D XCCY Bermudan solver.
#[allow(clippy::too_many_arguments)]
fn independent_1f_hw_bermudan_swaption(
    notional: f64,
    r_dom: f64,
    a_dom: f64,
    sigma_dom: f64,
    fixed_rate: f64,
    is_receiver: bool,
    start_times: &[f64],
    end_times: &[f64],
    exercise_indices: &[usize],
) -> f64 {
    let m = start_times.len();
    let t_max = *end_times.last().unwrap();
    let nx = 161usize;
    let var_max = if a_dom > 1e-10 {
        sigma_dom * sigma_dom * (1.0 - (-2.0 * a_dom * t_max).exp()) / (2.0 * a_dom)
    } else {
        sigma_dom * sigma_dom * t_max
    };
    let half_w = 6.0 * var_max.sqrt().max(1e-4);
    let dx = 2.0 * half_w / ((nx - 1) as f64);
    let x: Vec<f64> = (0..nx).map(|i| -half_w + i as f64 * dx).collect();

    let hw_b = |tau: f64| -> f64 {
        if a_dom * tau < 1e-6 {
            tau * (1.0 - 0.5 * a_dom * tau + (a_dom * tau).powi(2) / 6.0)
        } else {
            (1.0 - (-a_dom * tau).exp()) / a_dom
        }
    };
    let phi_t = |t: f64| -> f64 {
        let bt = hw_b(t);
        0.5 * sigma_dom * sigma_dom * bt * bt
    };
    let var_t = |t: f64| -> f64 {
        if 2.0 * a_dom * t < 1e-6 {
            sigma_dom * sigma_dom * t * (1.0 - a_dom * t)
        } else {
            sigma_dom * sigma_dom * (1.0 - (-2.0 * a_dom * t).exp()) / (2.0 * a_dom)
        }
    };
    let pd_bond = |t: f64, cap_t: f64, xd: f64| -> f64 {
        let b = hw_b(cap_t - t);
        (-r_dom * (cap_t - t) - b * (xd + phi_t(t)) - 0.5 * b * b * var_t(t)).exp()
    };

    // Solve (I - s * A) u_new = rhs via Thomas elimination.
    let step_1d = |u: &mut [f64], t_lo: f64, t_hi: f64, is_rann: bool| {
        let dt = t_hi - t_lo;
        let t_mid = 0.5 * (t_lo + t_hi);
        let theta = if is_rann { 1.0 } else { 0.5 };
        let phi_m = phi_t(t_mid);
        let v = sigma_dom * sigma_dom;
        let mut lo = vec![0.0; nx];
        let mut dg = vec![0.0; nx];
        let mut up = vec![0.0; nx];
        for i in 1..nx - 1 {
            let mu = -a_dom * x[i];
            let v_eff = v.max(mu.abs() * dx);
            lo[i] = (v_eff - mu * dx) / (2.0 * dx * dx);
            up[i] = (v_eff + mu * dx) / (2.0 * dx * dx);
            dg[i] = -(lo[i] + up[i]) - (x[i] + phi_m);
        }
        // Inward linear extrapolation at boundaries.
        let m0 = -a_dom * x[0];
        up[0] = (m0 / dx).max(0.0);
        dg[0] = -up[0] - (x[0] + phi_m);
        let mn = -a_dom * x[nx - 1];
        lo[nx - 1] = (-mn / dx).max(0.0);
        dg[nx - 1] = -lo[nx - 1] - (x[nx - 1] + phi_m);

        // Explicit part: (I + (1 - theta) * dt * A) u.
        let mut rhs = vec![0.0; nx];
        let ex = (1.0 - theta) * dt;
        rhs[0] = u[0] + ex * (dg[0] * u[0] + up[0] * u[1]);
        for i in 1..nx - 1 {
            rhs[i] = u[i] + ex * (lo[i] * u[i - 1] + dg[i] * u[i] + up[i] * u[i + 1]);
        }
        rhs[nx - 1] = u[nx - 1] + ex * (lo[nx - 1] * u[nx - 2] + dg[nx - 1] * u[nx - 1]);

        // Implicit Thomas solve: (I - theta * dt * A) u_new = rhs.
        let im = theta * dt;
        let mut c = vec![0.0; nx];
        let d0 = 1.0 - im * dg[0];
        c[0] = (-im * up[0]) / d0;
        u[0] = rhs[0] / d0;
        for i in 1..nx {
            let a_i = -im * lo[i];
            let b_i = 1.0 - im * dg[i];
            let c_i = if i + 1 < nx { -im * up[i] } else { 0.0 };
            let den = b_i - a_i * c[i - 1];
            c[i] = c_i / den;
            u[i] = (rhs[i] - a_i * u[i - 1]) / den;
        }
        for i in (0..nx - 1).rev() {
            u[i] -= c[i] * u[i + 1];
        }
    };

    let mut u = vec![0.0; nx];
    let sign = if is_receiver { 1.0 } else { -1.0 };
    let mut prev_t: Option<f64> = None;

    for &k in exercise_indices.iter().rev() {
        let tk = start_times[k];
        if let Some(t_hi) = prev_t {
            let steps = 40usize;
            let h = (t_hi - tk) / steps as f64;
            let mut cur = t_hi;
            for s in 0..steps {
                let nxt = if s + 1 == steps {
                    tk
                } else {
                    t_hi - (s + 1) as f64 * h
                };
                if s < 2 {
                    let mid = 0.5 * (cur + nxt);
                    step_1d(&mut u, mid, cur, true);
                    step_1d(&mut u, nxt, mid, true);
                } else {
                    step_1d(&mut u, nxt, cur, false);
                }
                cur = nxt;
            }
        }
        let pd_k = (-r_dom * tk).exp();
        for i in 0..nx {
            let mut swap_pv = 0.0;
            for j in k..m {
                let tau = end_times[j] - start_times[j];
                swap_pv += fixed_rate * tau * pd_bond(tk, end_times[j], x[i]);
            }
            swap_pv += pd_bond(tk, end_times[m - 1], x[i]) - 1.0;
            let ex_u = pd_k * notional * sign * swap_pv;
            u[i] = if prev_t.is_some() {
                u[i].max(ex_u)
            } else {
                ex_u.max(0.0)
            };
        }
        prev_t = Some(tk);
    }

    if let Some(t_first) = prev_t
        && t_first > 0.0
    {
        let steps = 40usize;
        let h = t_first / steps as f64;
        let mut cur = t_first;
        for s in 0..steps {
            let nxt = if s + 1 == steps {
                0.0
            } else {
                t_first - (s + 1) as f64 * h
            };
            if s < 2 {
                let mid = 0.5 * (cur + nxt);
                step_1d(&mut u, mid, cur, true);
                step_1d(&mut u, nxt, mid, true);
            } else {
                step_1d(&mut u, nxt, cur, false);
            }
            cur = nxt;
        }
    }
    u[nx / 2]
}

// =============================================================================
// 1. Limiting Cases: Closed-Form 3F PRDC, 1F HW Collapse, Structural Dominance
// =============================================================================

#[test]
fn limiting_case_non_callable_prdc_matches_closed_form_3f_hybrid() {
    let today = ref_date();
    let r_dom = 0.015;
    let r_for = 0.045;
    let c_dom = FlatForwardCurve::new(today, r_dom);
    let c_for = FlatForwardCurve::new(today, r_for);
    let curves = XccyMarketCurves::single_foreign_curve(&c_dom, &c_for);

    let spot = 145.0;
    let notional = 1_000_000.0;
    let a_dom = 0.05;
    let sig_dom = 0.008;
    let a_for = 0.06;
    let sig_for = 0.011;
    let sig_fx = 0.11;
    let rho_df = 0.35;
    let rho_ds = 0.25;
    let rho_fs = -0.30;
    let times = vec![1.0, 2.0, 3.0, 4.0];
    let gf = 0.12;
    let gd = 0.06;
    let cap = 0.10;

    let legacy_spec = PrdcNoteSpec {
        notional,
        spot_fx: spot,
        r_dom,
        r_for,
        a_dom,
        sigma_dom: sig_dom,
        a_for,
        sigma_for: sig_for,
        sigma_fx: sig_fx,
        rho_fx_dom: rho_ds,
        rho_fx_for: rho_fs,
        rho_dom_for: rho_df,
        coupon_times: times.clone(),
        foreign_gearing: gf,
        domestic_gearing: gd,
        coupon_cap: cap,
        fx_knockout_barrier: None,
    };
    let exact_strip = try_price_prdc_note_hybrid(&legacy_spec, false).unwrap();
    let exact_bond = try_price_prdc_note_hybrid(&legacy_spec, true).unwrap();

    let model = XccyHybrid3fModel::constant_vol(
        spot,
        a_dom,
        sig_dom,
        a_for,
        sig_for,
        sig_fx,
        rho_df,
        rho_ds,
        rho_fs,
        FxSkewSpec::FlatLognormal,
    );

    let adi_cfg = Adi3dConfig {
        n_dom: 13,
        n_for: 13,
        n_fx: 45,
        steps_per_period: 8,
        rannacher_steps: 2,
        ..Default::default()
    };
    let lsmc_cfg = LsmcConfig {
        stage1_paths: 4_096,
        stage2_paths: 24_576,
        substeps_per_year: 12,
        seed: 101,
        ridge_lambda: 1e-8,
    };

    // (A) Coupon strip only (`include_principal = false`).
    let strip_spec = CallableTarnPrdcSpec::uniform(
        notional,
        &times,
        gf,
        gd,
        0.0,
        cap,
        None,
        1.0,
        None,
        PrdcFundingLeg::OutrightNote {
            include_principal: false,
        },
        None,
    );
    let adi_strip =
        try_price_callable_tarn_prdc_adi_3d(&model, &curves, &strip_spec, &adi_cfg).unwrap();
    let mc_strip =
        try_price_callable_tarn_prdc_lsmc(&model, &curves, &strip_spec, &lsmc_cfg).unwrap();

    let rel_adi_strip = (adi_strip.npv - exact_strip.npv).abs() / exact_strip.npv;
    let z_mc_strip = (mc_strip.npv - exact_strip.npv).abs() / mc_strip.std_error;
    let z_adi_mc_strip = (adi_strip.npv - mc_strip.npv).abs() / mc_strip.std_error;
    assert!(
        rel_adi_strip < 2e-3,
        "Non-callable PRDC strip 3D ADI={} vs exact 3F={} (rel={rel_adi_strip})",
        adi_strip.npv,
        exact_strip.npv
    );
    assert!(
        z_mc_strip < 2.5,
        "Non-callable PRDC strip LSMC={} vs exact 3F={} (SE={}, z={z_mc_strip})",
        mc_strip.npv,
        exact_strip.npv,
        mc_strip.std_error
    );
    assert!(
        z_adi_mc_strip < 2.5,
        "PRDC strip ADI vs LSMC z={z_adi_mc_strip}"
    );

    // (B) Outright bond (`include_principal = true`).
    let bond_spec = CallableTarnPrdcSpec::uniform(
        notional,
        &times,
        gf,
        gd,
        0.0,
        cap,
        None,
        1.0,
        None,
        PrdcFundingLeg::OutrightNote {
            include_principal: true,
        },
        None,
    );
    let adi_bond =
        try_price_callable_tarn_prdc_adi_3d(&model, &curves, &bond_spec, &adi_cfg).unwrap();
    let mc_bond =
        try_price_callable_tarn_prdc_lsmc(&model, &curves, &bond_spec, &lsmc_cfg).unwrap();
    let rel_adi_bond = (adi_bond.npv - exact_bond.npv).abs() / notional;
    let z_mc_bond = (mc_bond.npv - exact_bond.npv).abs() / mc_bond.std_error;
    assert!(
        rel_adi_bond < 5e-4,
        "Non-callable PRDC bond 3D ADI={} vs exact 3F={} (bp={})",
        adi_bond.npv,
        exact_bond.npv,
        rel_adi_bond * 1e4
    );
    assert!(
        z_mc_bond < 2.5,
        "Non-callable PRDC bond LSMC={} vs exact 3F={} (SE={}, z={z_mc_bond})",
        mc_bond.npv,
        exact_bond.npv,
        mc_bond.std_error
    );

    // (C) Domestic-floating funding swap identity: Swap PV(spread=0) == OutrightBond - Notional.
    let swap_spec = CallableTarnPrdcSpec::uniform(
        notional,
        &times,
        gf,
        gd,
        0.0,
        cap,
        None,
        1.0,
        None,
        PrdcFundingLeg::DomesticFloating { spread: 0.0 },
        None,
    );
    let adi_swap =
        try_price_callable_tarn_prdc_adi_3d(&model, &curves, &swap_spec, &adi_cfg).unwrap();
    assert!(
        (adi_swap.npv - (adi_bond.npv - notional)).abs() < 1e-8,
        "Funding swap identity mismatch: {} vs {}",
        adi_swap.npv,
        adi_bond.npv - notional
    );
}

#[test]
fn limiting_case_zero_for_fx_vol_collapses_to_1f_domestic_hw_bermudan() {
    let today = ref_date();
    let r_dom = 0.035;
    let r_for = 0.020;
    let c_dom = FlatForwardCurve::new(today, r_dom);
    let c_for = FlatForwardCurve::new(today, r_for);
    let curves = XccyMarketCurves::single_foreign_curve(&c_dom, &c_for);

    let notional = 1_000_000.0;
    let a_dom = 0.06;
    let sig_dom = 0.012;
    let fixed_rate = 0.036;

    // MtM FX-resetting Fixed-vs-Float XCCY Bermudan with sigma_for = sigma_fx = 0, zero foreign spread,
    // and single foreign curve collapses identically to a 1F domestic HW/LGM Bermudan swaption.
    let model = XccyHybrid3fModel::constant_vol(
        1.10,
        a_dom,
        sig_dom,
        0.05,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        FxSkewSpec::FlatLognormal,
    );
    let spec = XccyBermudanSwaptionSpec::uniform(
        XccyNotionalSpec::MtmForeignReset {
            domestic_notional: notional,
        },
        XccySwapLeg::Fixed { rate: fixed_rate },
        XccySwapLeg::Floating { spread: 0.0 },
        XccySwaptionDirection::ReceiveDomesticPayForeign,
        1.0,
        1.0,
        4,
        vec![0, 1, 2, 3],
        true,
        true,
        true,
    );

    let start_times: Vec<f64> = spec.periods.iter().map(|p| p.start_time).collect();
    let end_times: Vec<f64> = spec.periods.iter().map(|p| p.end_time).collect();
    let ref_1f = independent_1f_hw_bermudan_swaption(
        notional,
        r_dom,
        a_dom,
        sig_dom,
        fixed_rate,
        true,
        &start_times,
        &end_times,
        &spec.exercise_period_indices,
    );

    let adi_cfg = Adi3dConfig {
        n_dom: 81,
        n_for: 7,
        n_fx: 5,
        steps_per_period: 20,
        rannacher_steps: 2,
        ..Default::default()
    };
    let adi = try_price_xccy_bermudan_swaption_adi_3d(&model, &curves, &spec, &adi_cfg).unwrap();
    assert_eq!(
        adi.grid_dims[1], 1,
        "foreign axis must collapse to 1 node when sigma_for == 0"
    );
    let rel_err = (adi.npv - ref_1f).abs() / ref_1f;
    assert!(
        rel_err < 3e-3,
        "1F HW collapse 3D ADI={} vs independent 1D HW={} (rel={rel_err})",
        adi.npv,
        ref_1f
    );

    // Also verify L-stable 2D theta works cleanly in this 1F limit.
    let adi_lstable = try_price_xccy_bermudan_swaption_adi_3d(
        &model,
        &curves,
        &spec,
        &Adi3dConfig {
            theta: HV_THETA_2D_L_STABLE,
            ..adi_cfg
        },
    )
    .unwrap();
    assert!(
        (adi_lstable.npv - ref_1f).abs() / ref_1f < 3e-3,
        "1F HW collapse with theta=1-1/sqrt(2): {} vs {}",
        adi_lstable.npv,
        ref_1f
    );

    let lsmc_cfg = LsmcConfig {
        stage1_paths: 12_000,
        stage2_paths: 24_000,
        substeps_per_year: 12,
        seed: 202,
        ridge_lambda: 1e-8,
    };
    let mc = try_price_xccy_bermudan_swaption_lsmc(&model, &curves, &spec, &lsmc_cfg).unwrap();
    let z = (mc.npv - ref_1f).abs() / mc.std_error;
    assert!(
        z < 2.5,
        "1F HW collapse LSMC={} vs independent 1D HW={} (SE={}, z={z})",
        mc.npv,
        ref_1f,
        mc.std_error
    );
}

#[test]
fn monotonicity_callable_fx_ko_tarn_and_bermudan_dominance() {
    let today = ref_date();
    let c_dom = FlatForwardCurve::new(today, 0.02);
    let c_for = FlatForwardCurve::new(today, 0.05);
    let curves = XccyMarketCurves::single_foreign_curve(&c_dom, &c_for);
    let model = XccyHybrid3fModel::constant_vol(
        140.0,
        0.05,
        0.008,
        0.06,
        0.010,
        0.12,
        0.30,
        0.20,
        -0.25,
        FxSkewSpec::FlatLognormal,
    );
    let times = vec![1.0, 2.0, 3.0, 4.0];
    let notional = 1_000_000.0;
    let adi_cfg = Adi3dConfig {
        n_dom: 9,
        n_for: 9,
        n_fx: 31,
        n_tarn: 15,
        steps_per_period: 6,
        rannacher_steps: 2,
        ..Default::default()
    };

    // Use DomesticFloating funding swap (spread=0) so non-negative rich PRDC coupons make
    // BOTH callability and FX-KO unambiguously reduce investor value.
    let base_prdc = CallableTarnPrdcSpec::uniform(
        notional,
        &times,
        0.12,
        0.04,
        0.0,
        0.15,
        None,
        1.0,
        None,
        PrdcFundingLeg::DomesticFloating { spread: 0.0 },
        None,
    );
    let callable_prdc = CallableTarnPrdcSpec::uniform(
        notional,
        &times,
        0.12,
        0.04,
        0.0,
        0.15,
        Some(0),
        1.0,
        None,
        PrdcFundingLeg::DomesticFloating { spread: 0.0 },
        None,
    );
    let ko_prdc = CallableTarnPrdcSpec::uniform(
        notional,
        &times,
        0.12,
        0.04,
        0.0,
        0.15,
        None,
        1.0,
        Some(150.0),
        PrdcFundingLeg::DomesticFloating { spread: 0.0 },
        None,
    );
    let tarn_full = CallableTarnPrdcSpec::uniform(
        notional,
        &times,
        0.12,
        0.04,
        0.0,
        0.15,
        None,
        1.0,
        None,
        PrdcFundingLeg::DomesticFloating { spread: 0.0 },
        Some(PrdcTarnSpec {
            target_cap: 0.14,
            initial_accumulated: 0.0,
            redemption_style: TargetRedemptionStyle::FullCoupon,
        }),
    );
    let tarn_exact = CallableTarnPrdcSpec {
        tarn: Some(PrdcTarnSpec {
            target_cap: 0.14,
            initial_accumulated: 0.0,
            redemption_style: TargetRedemptionStyle::ExactCap,
        }),
        ..tarn_full.clone()
    };
    let tarn_zero = CallableTarnPrdcSpec {
        tarn: Some(PrdcTarnSpec {
            target_cap: 0.14,
            initial_accumulated: 0.0,
            redemption_style: TargetRedemptionStyle::ZeroKnockout,
        }),
        ..tarn_full.clone()
    };

    let v_base =
        try_price_callable_tarn_prdc_adi_3d(&model, &curves, &base_prdc, &adi_cfg).unwrap();
    let v_call =
        try_price_callable_tarn_prdc_adi_3d(&model, &curves, &callable_prdc, &adi_cfg).unwrap();
    let v_ko = try_price_callable_tarn_prdc_adi_3d(&model, &curves, &ko_prdc, &adi_cfg).unwrap();
    let v_tf = try_price_callable_tarn_prdc_adi_3d(&model, &curves, &tarn_full, &adi_cfg).unwrap();
    let v_te = try_price_callable_tarn_prdc_adi_3d(&model, &curves, &tarn_exact, &adi_cfg).unwrap();
    let v_tz = try_price_callable_tarn_prdc_adi_3d(&model, &curves, &tarn_zero, &adi_cfg).unwrap();

    assert!(
        v_call.npv < v_base.npv,
        "Callable PRDC ({}) must be strictly <= Non-callable PRDC ({})",
        v_call.npv,
        v_base.npv
    );
    assert!(
        v_ko.npv < v_base.npv,
        "FX-KO PRDC ({}) must be strictly <= Non-KO PRDC ({})",
        v_ko.npv,
        v_base.npv
    );
    assert!(
        v_tz.npv <= v_te.npv && v_te.npv <= v_tf.npv && v_tf.npv <= v_base.npv,
        "TARN ordering violated: zero={}, exact={}, full={}, base={}",
        v_tz.npv,
        v_te.npv,
        v_tf.npv,
        v_base.npv
    );

    // Also check PostCoupon FX-KO >= PreCoupon FX-KO (paying coupon before KO is never worse).
    let ko_post = CallableTarnPrdcSpec {
        knockout_timing: PrdcKnockoutTiming::PostCoupon,
        ..ko_prdc.clone()
    };
    let v_ko_post =
        try_price_callable_tarn_prdc_adi_3d(&model, &curves, &ko_post, &adi_cfg).unwrap();
    assert!(
        v_ko_post.npv >= v_ko.npv && v_ko_post.npv <= v_base.npv,
        "PostCoupon FX-KO ({}) must lie between PreCoupon FX-KO ({}) and Non-KO ({})",
        v_ko_post.npv,
        v_ko.npv,
        v_base.npv
    );

    // Outright bond monotonicity: Callable <= Non-callable and FX-KO <= Non-KO (with rich coupons).
    let out_base = CallableTarnPrdcSpec {
        funding_leg: PrdcFundingLeg::OutrightNote {
            include_principal: true,
        },
        ..base_prdc
    };
    let out_call = CallableTarnPrdcSpec {
        funding_leg: PrdcFundingLeg::OutrightNote {
            include_principal: true,
        },
        ..callable_prdc
    };
    let out_ko = CallableTarnPrdcSpec {
        funding_leg: PrdcFundingLeg::OutrightNote {
            include_principal: true,
        },
        ..ko_prdc
    };
    let vb_o = try_price_callable_tarn_prdc_adi_3d(&model, &curves, &out_base, &adi_cfg).unwrap();
    let vc_o = try_price_callable_tarn_prdc_adi_3d(&model, &curves, &out_call, &adi_cfg).unwrap();
    let vk_o = try_price_callable_tarn_prdc_adi_3d(&model, &curves, &out_ko, &adi_cfg).unwrap();
    assert!(vc_o.npv < vb_o.npv, "Outright Callable <= Non-callable");
    assert!(vk_o.npv < vb_o.npv, "Outright rich-coupon FX-KO <= Non-KO");

    // Bermudan XCCY Swaption >= every embedded single-date European XCCY Swaption.
    let berm = XccyBermudanSwaptionSpec::uniform(
        XccyNotionalSpec::Constant {
            domestic_notional: notional,
            foreign_notional: notional / 140.0,
        },
        XccySwapLeg::Fixed { rate: 0.025 },
        XccySwapLeg::Floating { spread: 0.002 },
        XccySwaptionDirection::ReceiveDomesticPayForeign,
        1.0,
        1.0,
        3,
        vec![0, 1, 2],
        true,
        false,
        true,
    );
    let v_berm = try_price_xccy_bermudan_swaption_adi_3d(&model, &curves, &berm, &adi_cfg).unwrap();
    for ex_idx in [0usize, 1, 2] {
        let euro = XccyBermudanSwaptionSpec {
            exercise_period_indices: vec![ex_idx],
            ..berm.clone()
        };
        let v_euro =
            try_price_xccy_bermudan_swaption_adi_3d(&model, &curves, &euro, &adi_cfg).unwrap();
        assert!(
            v_berm.npv >= v_euro.npv - 1e-6,
            "Bermudan ({}) must dominate embedded European ex={ex_idx} ({})",
            v_berm.npv,
            v_euro.npv
        );
    }
}

// =============================================================================
// 2. 3D HV-ADI PDE vs 2-Pass Out-of-Sample LSMC Parity (< 2.5 SE)
// =============================================================================

#[test]
fn adi_3d_vs_lsmc_parity_callable_ko_and_tarn_prdc_with_skew() {
    let today = ref_date();
    let c_dom = FlatForwardCurve::new(today, 0.018);
    let c_for_proj = FlatForwardCurve::new(today, 0.048);
    let c_for_csa = FlatForwardCurve::new(today, 0.043);
    let curves = XccyMarketCurves::new(&c_dom, &c_for_proj, &c_for_csa);

    // Non-flat Displaced-CEV FX skew (beta = 0.55) with full 3F correlations.
    let model = XccyHybrid3fModel::constant_vol(
        135.0,
        0.05,
        0.009,
        0.06,
        0.011,
        0.12,
        0.40,
        0.25,
        -0.30,
        FxSkewSpec::DisplacedCev {
            beta: 0.55,
            shift: 15.0,
        },
    );
    let times = vec![1.0, 2.0, 3.0, 4.0];
    let notional = 1_000_000.0;

    let adi_cfg = Adi3dConfig {
        n_dom: 11,
        n_for: 11,
        n_fx: 41,
        n_tarn: 21,
        steps_per_period: 8,
        rannacher_steps: 2,
        ..Default::default()
    };
    let lsmc_cfg = LsmcConfig {
        stage1_paths: 12_000,
        stage2_paths: 24_000,
        substeps_per_year: 16,
        seed: 303,
        ridge_lambda: 1e-8,
    };

    // (A) Issuer-Callable PRDC (Outright Note) with FX skew beta = 0.55.
    let callable_spec = CallableTarnPrdcSpec::uniform(
        notional,
        &times,
        0.10,
        0.04,
        0.0,
        0.12,
        Some(0),
        1.0,
        None,
        PrdcFundingLeg::OutrightNote {
            include_principal: true,
        },
        None,
    );
    let adi_call =
        try_price_callable_tarn_prdc_adi_3d(&model, &curves, &callable_spec, &adi_cfg).unwrap();
    let mc_call =
        try_price_callable_tarn_prdc_lsmc(&model, &curves, &callable_spec, &lsmc_cfg).unwrap();
    let z_call = (adi_call.npv - mc_call.npv).abs() / mc_call.std_error;
    assert!(
        z_call < 2.5,
        "Callable PRDC (beta=0.55) ADI={} vs LSMC={} (SE={}, z={z_call})",
        adi_call.npv,
        mc_call.npv,
        mc_call.std_error
    );

    // (B) FX-KO PRDC (PreCoupon) with FX skew beta = 0.55.
    let ko_spec = CallableTarnPrdcSpec::uniform(
        notional,
        &times,
        0.10,
        0.04,
        0.0,
        0.12,
        None,
        1.0,
        Some(150.0),
        PrdcFundingLeg::DomesticFloating { spread: 0.002 },
        None,
    );
    let adi_ko = try_price_callable_tarn_prdc_adi_3d(&model, &curves, &ko_spec, &adi_cfg).unwrap();
    let mc_ko = try_price_callable_tarn_prdc_lsmc(&model, &curves, &ko_spec, &lsmc_cfg).unwrap();
    let z_ko = (adi_ko.npv - mc_ko.npv).abs() / mc_ko.std_error;
    assert!(
        z_ko < 2.5,
        "FX-KO PRDC (beta=0.55) ADI={} vs LSMC={} (SE={}, z={z_ko})",
        adi_ko.npv,
        mc_ko.npv,
        mc_ko.std_error
    );

    // (C) TARN PRDC (both ExactCap clipped-final-coupon and FullCoupon) with FX skew beta = 0.55.
    for style in [
        TargetRedemptionStyle::ExactCap,
        TargetRedemptionStyle::FullCoupon,
    ] {
        let tarn_spec = CallableTarnPrdcSpec::uniform(
            notional,
            &times,
            0.10,
            0.04,
            0.0,
            0.12,
            None,
            1.0,
            None,
            PrdcFundingLeg::OutrightNote {
                include_principal: true,
            },
            Some(PrdcTarnSpec {
                target_cap: 0.12,
                initial_accumulated: 0.0,
                redemption_style: style,
            }),
        );
        let adi_t =
            try_price_callable_tarn_prdc_adi_3d(&model, &curves, &tarn_spec, &adi_cfg).unwrap();
        let mc_t =
            try_price_callable_tarn_prdc_lsmc(&model, &curves, &tarn_spec, &lsmc_cfg).unwrap();
        let z_t = (adi_t.npv - mc_t.npv).abs() / mc_t.std_error;
        assert!(
            z_t < 2.5,
            "TARN PRDC ({style:?}, beta=0.55) ADI={} vs LSMC={} (SE={}, z={z_t})",
            adi_t.npv,
            mc_t.npv,
            mc_t.std_error
        );
    }

    // (D) LocalVolGrid skew parity on FX-KO PRDC.
    let lv_model = XccyHybrid3fModel {
        fx_skew: FxSkewSpec::LocalVolGrid {
            times: vec![0.0, 2.0, 4.0],
            spots: vec![100.0, 135.0, 180.0],
            values: vec![1.20, 1.00, 0.85, 1.15, 1.00, 0.88, 1.10, 1.00, 0.90],
        },
        ..model.clone()
    };
    let adi_lv =
        try_price_callable_tarn_prdc_adi_3d(&lv_model, &curves, &ko_spec, &adi_cfg).unwrap();
    let mc_lv = try_price_callable_tarn_prdc_lsmc(&lv_model, &curves, &ko_spec, &lsmc_cfg).unwrap();
    let z_lv = (adi_lv.npv - mc_lv.npv).abs() / mc_lv.std_error;
    assert!(
        z_lv < 2.5,
        "LocalVolGrid FX-KO PRDC ADI={} vs LSMC={} (SE={}, z={z_lv})",
        adi_lv.npv,
        mc_lv.npv,
        mc_lv.std_error
    );

    // (E) Combined Issuer-Callable + TARN PRDC using calibrated piecewise-constant 3F FX step vols.
    let cal = calibrate_3f_xccy_fx_vols(&FxVolCalibrationInput {
        maturities: vec![1.0, 2.0, 3.0, 4.0],
        atm_implied_vols: vec![0.105, 0.112, 0.118, 0.122],
        a_dom: 0.05,
        sigma_dom: PiecewiseVolSchedule::constant(0.009),
        a_for: 0.06,
        sigma_for: PiecewiseVolSchedule::constant(0.011),
        rho_dom_for: 0.40,
        rho_dom_fx: 0.25,
        rho_for_fx: -0.30,
    })
    .unwrap();
    let cal_model = XccyHybrid3fModel {
        sigma_fx: cal.sigma_fx_schedule,
        ..model
    };
    let call_tarn_spec = CallableTarnPrdcSpec::uniform(
        notional,
        &times,
        0.11,
        0.04,
        0.0,
        0.13,
        Some(0),
        1.0,
        None,
        PrdcFundingLeg::OutrightNote {
            include_principal: true,
        },
        Some(PrdcTarnSpec {
            target_cap: 0.14,
            initial_accumulated: 0.0,
            redemption_style: TargetRedemptionStyle::ExactCap,
        }),
    );
    let adi_ct =
        try_price_callable_tarn_prdc_adi_3d(&cal_model, &curves, &call_tarn_spec, &adi_cfg)
            .unwrap();
    let mc_ct =
        try_price_callable_tarn_prdc_lsmc(&cal_model, &curves, &call_tarn_spec, &lsmc_cfg).unwrap();
    let z_ct = (adi_ct.npv - mc_ct.npv).abs() / mc_ct.std_error;
    assert!(
        z_ct < 2.5,
        "Calibrated Callable+TARN PRDC ADI={} vs LSMC={} (SE={}, z={z_ct})",
        adi_ct.npv,
        mc_ct.npv,
        mc_ct.std_error
    );
}

#[test]
fn adi_3d_vs_lsmc_parity_constant_and_mtm_xccy_bermudan_swaptions() {
    let today = ref_date();
    // Non-flat domestic discount curve + distinct foreign projection & CSA discount curves (XCCY basis).
    let c_dom = DiscountCurve::try_new(
        today,
        vec![1.0, 2.0, 3.0, 4.0, 5.0],
        vec![
            (-0.028_f64).exp(),
            (-0.060_f64).exp(),
            (-0.095_f64).exp(),
            (-0.132_f64).exp(),
            (-0.170_f64).exp(),
        ],
    )
    .unwrap();
    let c_for_proj = FlatForwardCurve::new(today, 0.044);
    let c_for_csa = FlatForwardCurve::new(today, 0.039); // -50bp cross-currency CSA basis
    let curves = XccyMarketCurves::new(&c_dom, &c_for_proj, &c_for_csa);

    let spot = 1.12;
    let notional_d = 1_000_000.0;
    let notional_f = notional_d / spot;
    let model = XccyHybrid3fModel::constant_vol(
        spot,
        0.05,
        0.010,
        0.06,
        0.011,
        0.11,
        0.45,
        0.25,
        -0.30,
        FxSkewSpec::DisplacedCev {
            beta: 0.60,
            shift: 0.10,
        },
    );

    let adi_cfg = Adi3dConfig {
        n_dom: 21,
        n_for: 17,
        n_fx: 25,
        steps_per_period: 8,
        rannacher_steps: 2,
        ..Default::default()
    };
    let lsmc_cfg = LsmcConfig {
        stage1_paths: 14_000,
        stage2_paths: 28_000,
        substeps_per_year: 16,
        seed: 404,
        ridge_lambda: 1e-8,
    };

    // (A) Constant-Notional Fixed-vs-Float XCCY Bermudan Swaption (with initial + final exchanges).
    let const_fix_flt = XccyBermudanSwaptionSpec::uniform(
        XccyNotionalSpec::Constant {
            domestic_notional: notional_d,
            foreign_notional: notional_f,
        },
        XccySwapLeg::Fixed { rate: 0.035 },
        XccySwapLeg::Floating { spread: -0.002 },
        XccySwaptionDirection::ReceiveDomesticPayForeign,
        1.0,
        1.0,
        4,
        vec![0, 1, 2, 3],
        true,
        false,
        true,
    );
    let adi_cf =
        try_price_xccy_bermudan_swaption_adi_3d(&model, &curves, &const_fix_flt, &adi_cfg).unwrap();
    let mc_cf =
        try_price_xccy_bermudan_swaption_lsmc(&model, &curves, &const_fix_flt, &lsmc_cfg).unwrap();
    let z_cf = (adi_cf.npv - mc_cf.npv).abs() / mc_cf.std_error;
    assert!(
        z_cf < 2.5,
        "Constant Fixed-vs-Float XCCY Bermudan (beta=0.6) ADI={} vs LSMC={} (SE={}, z={z_cf})",
        adi_cf.npv,
        mc_cf.npv,
        mc_cf.std_error
    );

    // (B) Constant-Notional Float-vs-Float XCCY Bermudan Swaption (final exchange only => strong FX delta).
    let const_flt_flt = XccyBermudanSwaptionSpec::uniform(
        XccyNotionalSpec::Constant {
            domestic_notional: notional_d,
            foreign_notional: notional_f,
        },
        XccySwapLeg::Floating { spread: 0.003 },
        XccySwapLeg::Floating { spread: -0.002 },
        XccySwaptionDirection::PayDomesticReceiveForeign,
        1.0,
        1.0,
        3,
        vec![0, 1, 2],
        false,
        false,
        true,
    );
    let adi_ff =
        try_price_xccy_bermudan_swaption_adi_3d(&model, &curves, &const_flt_flt, &adi_cfg).unwrap();
    let mc_ff =
        try_price_xccy_bermudan_swaption_lsmc(&model, &curves, &const_flt_flt, &lsmc_cfg).unwrap();
    let z_ff = (adi_ff.npv - mc_ff.npv).abs() / mc_ff.std_error;
    assert!(
        z_ff < 2.5,
        "Constant Float-vs-Float XCCY Bermudan ADI={} vs LSMC={} (SE={}, z={z_ff})",
        adi_ff.npv,
        mc_ff.npv,
        mc_ff.std_error
    );

    // (C) MtM Foreign-Resetting Fixed-vs-Fixed XCCY Bermudan Swaption (genuine 3F quanto convexity!).
    let mtm_for_reset = XccyBermudanSwaptionSpec::uniform(
        XccyNotionalSpec::MtmForeignReset {
            domestic_notional: notional_d,
        },
        XccySwapLeg::Fixed { rate: 0.036 },
        XccySwapLeg::Fixed { rate: 0.041 },
        XccySwaptionDirection::ReceiveDomesticPayForeign,
        1.0,
        1.0,
        4,
        vec![0, 1, 2, 3],
        true,
        true,
        true,
    );
    let adi_mf =
        try_price_xccy_bermudan_swaption_adi_3d(&model, &curves, &mtm_for_reset, &adi_cfg).unwrap();
    let mc_mf =
        try_price_xccy_bermudan_swaption_lsmc(&model, &curves, &mtm_for_reset, &lsmc_cfg).unwrap();
    let z_mf = (adi_mf.npv - mc_mf.npv).abs() / mc_mf.std_error;
    assert!(
        z_mf < 2.5,
        "MtM Foreign-Reset Fixed-vs-Fixed XCCY Bermudan ADI={} vs LSMC={} (SE={}, z={z_mf})",
        adi_mf.npv,
        mc_mf.npv,
        mc_mf.std_error
    );

    // (D) MtM Domestic-Resetting Fixed-vs-Float XCCY Bermudan Swaption (beta = 0.60 skew + XCCY basis).
    let mtm_dom_reset = XccyBermudanSwaptionSpec::uniform(
        XccyNotionalSpec::MtmDomesticReset {
            foreign_notional: notional_f,
        },
        XccySwapLeg::Fixed { rate: 0.035 },
        XccySwapLeg::Floating { spread: -0.001 },
        XccySwaptionDirection::PayDomesticReceiveForeign,
        1.0,
        1.0,
        3,
        vec![0, 1, 2],
        true,
        true,
        true,
    );
    let adi_md =
        try_price_xccy_bermudan_swaption_adi_3d(&model, &curves, &mtm_dom_reset, &adi_cfg).unwrap();
    let mc_md =
        try_price_xccy_bermudan_swaption_lsmc(&model, &curves, &mtm_dom_reset, &lsmc_cfg).unwrap();
    let z_md = (adi_md.npv - mc_md.npv).abs() / mc_md.std_error;
    assert!(
        z_md < 2.5,
        "MtM Domestic-Reset Fixed-vs-Float XCCY Bermudan ADI={} vs LSMC={} (SE={}, z={z_md})",
        adi_md.npv,
        mc_md.npv,
        mc_md.std_error
    );
}

// =============================================================================
// 3. Sequential 3F FX Step-Vol Calibration, Calendar Arbitrage & IFT AD
// =============================================================================

#[test]
fn nested_3f_fx_step_risk_matches_the_rate_free_variance_strip() {
    use ql_ad::Jet1;
    type J = Jet1<Dual2<1>>;
    let c = J::from_f64;
    let x = J::variable(Dual2::variable(0.20, 0));
    let y = c(0.22);
    let fit = calibrate_3f_xccy_fx_vols(&FxVolCalibrationInput {
        maturities: vec![1., 2.],
        atm_implied_vols: vec![x, y],
        a_dom: c(0.),
        a_for: c(0.),
        sigma_dom: PiecewiseVolSchedule::constant(c(0.)),
        sigma_for: PiecewiseVolSchedule::constant(c(0.)),
        rho_dom_for: c(0.),
        rho_dom_fx: c(0.),
        rho_for_fx: c(0.),
    })
    .unwrap();
    let expected = [x, (y * y * 2. - x * x).sqrt()];
    for (got, want) in fit.sigma_fx_schedule.values.iter().zip(expected) {
        assert!((got.dv.d2[0][0] - want.dv.d2[0][0]).abs() < 1e-11);
    }
}

#[test]
fn calibration_3f_fx_step_vol_recovery_calendar_arb_and_ift_ad() {
    let maturities = vec![1.0, 2.0, 3.0, 5.0, 7.0];
    let true_step_vols = vec![0.105, 0.115, 0.125, 0.110, 0.120];
    let a_d = 0.05;
    let s_d = 0.009;
    let a_f = 0.06;
    let s_f = 0.011;
    let rdf = 0.40;
    let rds = 0.25;
    let rfs = -0.35;

    // Synthesize exact 3F ATM implied vols from known piecewise-constant FX step vols.
    let gen_model = XccyHybrid3fModel {
        spot_fx: 140.0,
        a_dom: a_d,
        sigma_dom: PiecewiseVolSchedule::constant(s_d),
        a_for: a_f,
        sigma_for: PiecewiseVolSchedule::constant(s_f),
        sigma_fx: PiecewiseVolSchedule::new(maturities.clone(), true_step_vols.clone()),
        rho_dom_for: rdf,
        rho_dom_fx: rds,
        rho_for_fx: rfs,
        fx_skew: FxSkewSpec::FlatLognormal,
    };
    let atm_vols: Vec<f64> = maturities
        .iter()
        .map(|&t| gen_model.effective_fx_vol(t))
        .collect();

    let cal_in = FxVolCalibrationInput {
        maturities: maturities.clone(),
        atm_implied_vols: atm_vols.clone(),
        a_dom: a_d,
        sigma_dom: PiecewiseVolSchedule::constant(s_d),
        a_for: a_f,
        sigma_for: PiecewiseVolSchedule::constant(s_f),
        rho_dom_for: rdf,
        rho_dom_fx: rds,
        rho_for_fx: rfs,
    };
    let rep = calibrate_3f_xccy_fx_vols(&cal_in).unwrap();
    assert!(
        rep.max_vol_error < 1e-13,
        "ATM vol fit residual too large: {}",
        rep.max_vol_error
    );
    for (k, (&got, &expected)) in rep
        .sigma_fx_schedule
        .values
        .iter()
        .zip(true_step_vols.iter())
        .enumerate()
    {
        assert!(
            (got - expected).abs() < 1e-12,
            "step vol {k} mismatch: got={got} vs expected={expected}"
        );
    }

    // Verify lower-triangular Jacobian structure.
    for (i, row) in rep.lower_triangular_jacobian.iter().enumerate() {
        for &entry in row.iter().skip(i + 1) {
            assert_eq!(entry, 0.0);
        }
    }

    // Calendar arbitrage rejection (A): decreasing total market variance.
    let mut bad_atm = atm_vols.clone();
    bad_atm[2] = bad_atm[1] * (maturities[1] / maturities[2]).sqrt() * 0.98;
    let err_cal = calibrate_3f_xccy_fx_vols(&FxVolCalibrationInput {
        atm_implied_vols: bad_atm,
        ..cal_in.clone()
    });
    assert!(matches!(
        err_cal,
        Err(XccyPrdc3fError::CalendarArbitrage(_))
    ));

    // Calendar arbitrage rejection (B): tiny market ATM vol below irreducible 3F IR variance.
    let err_ir = calibrate_3f_xccy_fx_vols(&FxVolCalibrationInput {
        maturities: vec![1.0, 5.0],
        atm_implied_vols: vec![0.02, 0.015],
        sigma_dom: PiecewiseVolSchedule::constant(0.03),
        sigma_for: PiecewiseVolSchedule::constant(0.03),
        rho_dom_for: -0.5,
        rho_dom_fx: 0.0,
        rho_for_fx: 0.0,
        ..cal_in.clone()
    });
    assert!(matches!(err_ir, Err(XccyPrdc3fError::CalendarArbitrage(_))));

    // Exact IFT Dual, Dual2, and TapeVar Greeks wrt ATM vols AND IR parameters vs central FD.
    // Pack 10 variables: [atm0, atm1, atm2, a_d, s_d, a_f, s_f, rdf, rds, rfs].
    let mats3 = vec![1.0, 2.0, 4.0];
    let vols3 = [atm_vols[0], atm_vols[1], atm_vols[3]];
    let p0 = [
        vols3[0], vols3[1], vols3[2], a_d, s_d, a_f, s_f, rdf, rds, rfs,
    ];
    let eval_f64 = |p: &[f64; 10]| -> Vec<f64> {
        let inp = FxVolCalibrationInput {
            maturities: mats3.clone(),
            atm_implied_vols: vec![p[0], p[1], p[2]],
            a_dom: p[3],
            sigma_dom: PiecewiseVolSchedule::constant(p[4]),
            a_for: p[5],
            sigma_for: PiecewiseVolSchedule::constant(p[6]),
            rho_dom_for: p[7],
            rho_dom_fx: p[8],
            rho_for_fx: p[9],
        };
        calibrate_3f_xccy_fx_vols(&inp)
            .unwrap()
            .sigma_fx_schedule
            .values
    };

    // Dual<10> forward IFT check.
    let d1: [Dual<10>; 10] = std::array::from_fn(|j| Dual::variable(p0[j], j));
    let rep_d1 = calibrate_3f_xccy_fx_vols(&FxVolCalibrationInput {
        maturities: mats3.clone(),
        atm_implied_vols: vec![d1[0], d1[1], d1[2]],
        a_dom: d1[3],
        sigma_dom: PiecewiseVolSchedule::constant(d1[4]),
        a_for: d1[5],
        sigma_for: PiecewiseVolSchedule::constant(d1[6]),
        rho_dom_for: d1[7],
        rho_dom_fx: d1[8],
        rho_for_fx: d1[9],
    })
    .unwrap();

    // Dual2<4> second-order IFT check on [atm0, atm1, s_d, rds].
    let d2: [Dual2<4>; 4] = [
        Dual2::variable(p0[0], 0),
        Dual2::variable(p0[1], 1),
        Dual2::variable(p0[4], 2),
        Dual2::variable(p0[8], 3),
    ];
    let rep_d2 = calibrate_3f_xccy_fx_vols(&FxVolCalibrationInput {
        maturities: mats3.clone(),
        atm_implied_vols: vec![d2[0], d2[1], Dual2::from_f64(p0[2])],
        a_dom: Dual2::from_f64(p0[3]),
        sigma_dom: PiecewiseVolSchedule::constant(d2[2]),
        a_for: Dual2::from_f64(p0[5]),
        sigma_for: PiecewiseVolSchedule::constant(Dual2::from_f64(p0[6])),
        rho_dom_for: Dual2::from_f64(p0[7]),
        rho_dom_fx: d2[3],
        rho_for_fx: Dual2::from_f64(p0[9]),
    })
    .unwrap();

    // TapeVar reverse IFT check on final calibrated step vol sigma_S[2].
    let _guard = TapeScope::guard();
    let tv: [TapeVar; 10] = TapeScope::with_active(|t| std::array::from_fn(|j| t.input(p0[j])));
    let rep_tv = calibrate_3f_xccy_fx_vols(&FxVolCalibrationInput {
        maturities: mats3.clone(),
        atm_implied_vols: vec![tv[0], tv[1], tv[2]],
        a_dom: tv[3],
        sigma_dom: PiecewiseVolSchedule::constant(tv[4]),
        a_for: tv[5],
        sigma_for: PiecewiseVolSchedule::constant(tv[6]),
        rho_dom_for: tv[7],
        rho_dom_fx: tv[8],
        rho_for_fx: tv[9],
    })
    .unwrap();
    let adj_last = {
        let g = TapeScope::gradient_from(rep_tv.sigma_fx_schedule.values[2]);
        std::array::from_fn::<f64, 10, _>(|j| g.gradient(tv[j]))
    };

    let h = 1e-6;
    for j in 0..10 {
        let mut pp = p0;
        let mut pm = p0;
        pp[j] += h;
        pm[j] -= h;
        let vp = eval_f64(&pp);
        let vm = eval_f64(&pm);
        for k in 0..3 {
            let fd = (vp[k] - vm[k]) / (2.0 * h);
            let ad = rep_d1.sigma_fx_schedule.values[k].d[j];
            assert!(
                (ad - fd).abs() < 1e-7 * (1.0 + fd.abs()),
                "IFT Dual grad[{k}][{j}]={ad} vs fd={fd}"
            );
            if j < 3 {
                assert!(
                    (rep_d1.lower_triangular_jacobian[k][j] - ad).abs() < 1e-11,
                    "Jacobian matrix mismatch at ({k},{j})"
                );
            }
        }
        assert!(
            (adj_last[j] - rep_d1.sigma_fx_schedule.values[2].d[j]).abs() < 1e-12,
            "IFT TapeVar vs Dual mismatch at param {j}"
        );
    }

    // Verify Dual2 second derivatives (diagonal + mixed Hessian) vs central FD.
    let v0 = eval_f64(&p0);
    let idx_map = [0usize, 1, 4, 8];
    let h2 = 1e-4;
    for a in 0..4 {
        let mut pp = p0;
        let mut pm = p0;
        pp[idx_map[a]] += h2;
        pm[idx_map[a]] -= h2;
        let vp = eval_f64(&pp);
        let vm = eval_f64(&pm);
        for k in 0..3 {
            let fd2 = (vp[k] - 2.0 * v0[k] + vm[k]) / (h2 * h2);
            let ad2 = rep_d2.sigma_fx_schedule.values[k].d2[a][a];
            assert!(
                (ad2 - fd2).abs() < 1e-4 * (1.0 + fd2.abs()),
                "IFT Dual2 diag hess[{k}][{a}]={ad2} vs fd={fd2}"
            );
        }
    }
    // Mixed partial d2(sigma_S[1]) / d(atm0) d(s_d).
    let (ia, ib) = (idx_map[0], idx_map[2]);
    let (mut p_pp, mut p_pm, mut p_mp, mut p_mm) = (p0, p0, p0, p0);
    p_pp[ia] += h2;
    p_pp[ib] += h2;
    p_pm[ia] += h2;
    p_pm[ib] -= h2;
    p_mp[ia] -= h2;
    p_mp[ib] += h2;
    p_mm[ia] -= h2;
    p_mm[ib] -= h2;
    let fd_mix = (eval_f64(&p_pp)[1] - eval_f64(&p_pm)[1] - eval_f64(&p_mp)[1]
        + eval_f64(&p_mm)[1])
        / (4.0 * h2 * h2);
    let ad_mix = rep_d2.sigma_fx_schedule.values[1].d2[0][2];
    assert!(
        (ad_mix - fd_mix).abs() < 1e-4 * (1.0 + fd_mix.abs()),
        "IFT Dual2 mixed hess={ad_mix} vs fd={fd_mix}"
    );
}

// =============================================================================
// 4. Full <T: Real> Dual, Dual2, and TapeVar Sensitivities (3D ADI & LSMC)
// =============================================================================

#[test]
fn ad_dual_dual2_tapevar_3d_adi_prdc_and_xccy_bermudan() {
    let today = ref_date();
    // 9 parameters: [spot, r_dom, r_for, sig_dom, sig_for, sig_fx, rho_df, rho_ds, rho_fs].
    let p0 = [135.0, 0.020, 0.045, 0.009, 0.011, 0.115, 0.35, 0.25, -0.30];

    let adi_cfg = Adi3dConfig {
        n_dom: 7,
        n_for: 7,
        n_fx: 25,
        steps_per_period: 4,
        rannacher_steps: 2,
        theta: HV_THETA_3D_DEFAULT,
        fixed_half_widths: Some([0.08, 0.10, 1.25]),
        ..Default::default()
    };

    // --- (A) Callable FX-KO PRDC under 3D HV-ADI ---
    let price_prdc = |p: &[f64; 9]| -> f64 {
        let cd = FlatForwardCurve::new(today, p[1]);
        let cf = FlatForwardCurve::new(today, p[2]);
        let curves = XccyMarketCurves::single_foreign_curve(&cd, &cf);
        let model = XccyHybrid3fModel::constant_vol(
            p[0],
            0.05,
            p[3],
            0.06,
            p[4],
            p[5],
            p[6],
            p[7],
            p[8],
            FxSkewSpec::DisplacedCev {
                beta: 0.70,
                shift: 10.0,
            },
        );
        let spec = CallableTarnPrdcSpec::uniform(
            1_000_000.0,
            &[1.0, 2.0, 3.0],
            0.10,
            0.04,
            0.0,
            0.12,
            Some(0),
            1.0,
            Some(155.0),
            PrdcFundingLeg::OutrightNote {
                include_principal: true,
            },
            None,
        );
        try_price_callable_tarn_prdc_adi_3d(&model, &curves, &spec, &adi_cfg)
            .unwrap()
            .npv
    };

    // Dual<9> forward AD.
    let d1: [Dual<9>; 9] = std::array::from_fn(|j| Dual::variable(p0[j], j));
    let cd_d1 = FlatForwardCurve::new(today, d1[1]);
    let cf_d1 = FlatForwardCurve::new(today, d1[2]);
    let curves_d1 = XccyMarketCurves::single_foreign_curve(&cd_d1, &cf_d1);
    let model_d1 = XccyHybrid3fModel::constant_vol(
        d1[0],
        Dual::from_f64(0.05),
        d1[3],
        Dual::from_f64(0.06),
        d1[4],
        d1[5],
        d1[6],
        d1[7],
        d1[8],
        FxSkewSpec::DisplacedCev {
            beta: Dual::from_f64(0.70),
            shift: Dual::from_f64(10.0),
        },
    );
    let spec_d1 = CallableTarnPrdcSpec::uniform(
        Dual::from_f64(1_000_000.0),
        &[1.0, 2.0, 3.0],
        Dual::from_f64(0.10),
        Dual::from_f64(0.04),
        Dual::zero(),
        Dual::from_f64(0.12),
        Some(0),
        Dual::one(),
        Some(Dual::from_f64(155.0)),
        PrdcFundingLeg::OutrightNote {
            include_principal: true,
        },
        None,
    );
    let rep_d1 =
        try_price_callable_tarn_prdc_adi_3d(&model_d1, &curves_d1, &spec_d1, &adi_cfg).unwrap();

    // TapeVar reverse AD.
    let adj_prdc = {
        let _guard = TapeScope::guard();
        let tv: [TapeVar; 9] = TapeScope::with_active(|t| std::array::from_fn(|j| t.input(p0[j])));
        let cd_tv = FlatForwardCurve::new(today, tv[1]);
        let cf_tv = FlatForwardCurve::new(today, tv[2]);
        let curves_tv = XccyMarketCurves::single_foreign_curve(&cd_tv, &cf_tv);
        let model_tv = XccyHybrid3fModel::constant_vol(
            tv[0],
            TapeVar::from_f64(0.05),
            tv[3],
            TapeVar::from_f64(0.06),
            tv[4],
            tv[5],
            tv[6],
            tv[7],
            tv[8],
            FxSkewSpec::DisplacedCev {
                beta: TapeVar::from_f64(0.70),
                shift: TapeVar::from_f64(10.0),
            },
        );
        let spec_tv = CallableTarnPrdcSpec::uniform(
            TapeVar::from_f64(1_000_000.0),
            &[1.0, 2.0, 3.0],
            TapeVar::from_f64(0.10),
            TapeVar::from_f64(0.04),
            TapeVar::zero(),
            TapeVar::from_f64(0.12),
            Some(0),
            TapeVar::one(),
            Some(TapeVar::from_f64(155.0)),
            PrdcFundingLeg::OutrightNote {
                include_principal: true,
            },
            None,
        );
        let rep_tv =
            try_price_callable_tarn_prdc_adi_3d(&model_tv, &curves_tv, &spec_tv, &adi_cfg).unwrap();
        let g = TapeScope::gradient_from(rep_tv.npv);
        std::array::from_fn::<f64, 9, _>(|j| g.gradient(tv[j]))
    };

    // Dual2<3> second-order AD on [spot, r_dom, sig_fx].
    let d2: [Dual2<3>; 3] = [
        Dual2::variable(p0[0], 0),
        Dual2::variable(p0[1], 1),
        Dual2::variable(p0[5], 2),
    ];
    let cd_d2 = FlatForwardCurve::new(today, d2[1]);
    let cf_d2 = FlatForwardCurve::new(today, Dual2::from_f64(p0[2]));
    let curves_d2 = XccyMarketCurves::single_foreign_curve(&cd_d2, &cf_d2);
    let model_d2 = XccyHybrid3fModel::constant_vol(
        d2[0],
        Dual2::from_f64(0.05),
        Dual2::from_f64(p0[3]),
        Dual2::from_f64(0.06),
        Dual2::from_f64(p0[4]),
        d2[2],
        Dual2::from_f64(p0[6]),
        Dual2::from_f64(p0[7]),
        Dual2::from_f64(p0[8]),
        FxSkewSpec::DisplacedCev {
            beta: Dual2::from_f64(0.70),
            shift: Dual2::from_f64(10.0),
        },
    );
    let spec_d2 = CallableTarnPrdcSpec::uniform(
        Dual2::from_f64(1_000_000.0),
        &[1.0, 2.0, 3.0],
        Dual2::from_f64(0.10),
        Dual2::from_f64(0.04),
        Dual2::zero(),
        Dual2::from_f64(0.12),
        Some(0),
        Dual2::one(),
        Some(Dual2::from_f64(155.0)),
        PrdcFundingLeg::OutrightNote {
            include_principal: true,
        },
        None,
    );
    let rep_d2 =
        try_price_callable_tarn_prdc_adi_3d(&model_d2, &curves_d2, &spec_d2, &adi_cfg).unwrap();

    let bumps = [1e-3, 1e-6, 1e-6, 1e-6, 1e-6, 1e-6, 1e-5, 1e-5, 1e-5];
    for j in 0..9 {
        let mut pp = p0;
        let mut pm = p0;
        pp[j] += bumps[j];
        pm[j] -= bumps[j];
        let fd = (price_prdc(&pp) - price_prdc(&pm)) / (2.0 * bumps[j]);
        let ad = rep_d1.npv.d[j];
        assert!(
            (ad - adj_prdc[j]).abs() < 1e-9 * (1.0 + ad.abs()),
            "3D ADI PRDC Dual vs TapeVar mismatch at param {j}: dual={ad}, tape={}",
            adj_prdc[j]
        );
        assert!(
            (ad - fd).abs() < 2e-4 * (1.0 + fd.abs()),
            "3D ADI PRDC Dual vs FD mismatch at param {j}: dual={ad}, fd={fd}"
        );
    }

    let v0_prdc = price_prdc(&p0);
    let d2_map = [(0usize, 1e-3), (1usize, 1e-5), (5usize, 1e-5)];
    for (a, &(idx, h)) in d2_map.iter().enumerate() {
        let mut pp = p0;
        let mut pm = p0;
        pp[idx] += h;
        pm[idx] -= h;
        let fd2 = (price_prdc(&pp) - 2.0 * v0_prdc + price_prdc(&pm)) / (h * h);
        let ad2 = rep_d2.npv.d2[a][a];
        assert!(
            (ad2 - fd2).abs() < 5e-3 * (1.0 + fd2.abs()),
            "3D ADI PRDC Dual2 diag hess[{a}]={ad2} vs fd={fd2}"
        );
    }

    // --- (B) MtM XCCY Bermudan Swaption under 3D HV-ADI: Dual, Dual2, TapeVar vs FD ---
    let q0 = [1.12, 0.032, 0.042, 0.010, 0.011, 0.11, 0.40, 0.20, -0.25];
    let price_berm = |q: &[f64; 9]| -> f64 {
        let cd = FlatForwardCurve::new(today, q[1]);
        let cf = FlatForwardCurve::new(today, q[2]);
        let curves = XccyMarketCurves::single_foreign_curve(&cd, &cf);
        let model = XccyHybrid3fModel::constant_vol(
            q[0],
            0.05,
            q[3],
            0.06,
            q[4],
            q[5],
            q[6],
            q[7],
            q[8],
            FxSkewSpec::FlatLognormal,
        );
        let spec = XccyBermudanSwaptionSpec::uniform(
            XccyNotionalSpec::MtmDomesticReset {
                foreign_notional: 1_000_000.0,
            },
            XccySwapLeg::Fixed { rate: 0.034 },
            XccySwapLeg::Fixed { rate: 0.040 },
            XccySwaptionDirection::ReceiveDomesticPayForeign,
            1.0,
            1.0,
            3,
            vec![0, 1, 2],
            true,
            true,
            true,
        );
        try_price_xccy_bermudan_swaption_adi_3d(&model, &curves, &spec, &adi_cfg)
            .unwrap()
            .npv
    };

    let qd1: [Dual<9>; 9] = std::array::from_fn(|j| Dual::variable(q0[j], j));
    let cd_q1 = FlatForwardCurve::new(today, qd1[1]);
    let cf_q1 = FlatForwardCurve::new(today, qd1[2]);
    let curves_q1 = XccyMarketCurves::single_foreign_curve(&cd_q1, &cf_q1);
    let model_q1 = XccyHybrid3fModel::constant_vol(
        qd1[0],
        Dual::from_f64(0.05),
        qd1[3],
        Dual::from_f64(0.06),
        qd1[4],
        qd1[5],
        qd1[6],
        qd1[7],
        qd1[8],
        FxSkewSpec::FlatLognormal,
    );
    let spec_q1 = XccyBermudanSwaptionSpec::uniform(
        XccyNotionalSpec::MtmDomesticReset {
            foreign_notional: Dual::from_f64(1_000_000.0),
        },
        XccySwapLeg::Fixed {
            rate: Dual::from_f64(0.034),
        },
        XccySwapLeg::Fixed {
            rate: Dual::from_f64(0.040),
        },
        XccySwaptionDirection::ReceiveDomesticPayForeign,
        1.0,
        1.0,
        3,
        vec![0, 1, 2],
        true,
        true,
        true,
    );
    let rep_q1 =
        try_price_xccy_bermudan_swaption_adi_3d(&model_q1, &curves_q1, &spec_q1, &adi_cfg).unwrap();

    let adj_berm = {
        let _guard = TapeScope::guard();
        let tv: [TapeVar; 9] = TapeScope::with_active(|t| std::array::from_fn(|j| t.input(q0[j])));
        let cd_tv = FlatForwardCurve::new(today, tv[1]);
        let cf_tv = FlatForwardCurve::new(today, tv[2]);
        let curves_tv = XccyMarketCurves::single_foreign_curve(&cd_tv, &cf_tv);
        let model_tv = XccyHybrid3fModel::constant_vol(
            tv[0],
            TapeVar::from_f64(0.05),
            tv[3],
            TapeVar::from_f64(0.06),
            tv[4],
            tv[5],
            tv[6],
            tv[7],
            tv[8],
            FxSkewSpec::FlatLognormal,
        );
        let spec_tv = XccyBermudanSwaptionSpec::uniform(
            XccyNotionalSpec::MtmDomesticReset {
                foreign_notional: TapeVar::from_f64(1_000_000.0),
            },
            XccySwapLeg::Fixed {
                rate: TapeVar::from_f64(0.034),
            },
            XccySwapLeg::Fixed {
                rate: TapeVar::from_f64(0.040),
            },
            XccySwaptionDirection::ReceiveDomesticPayForeign,
            1.0,
            1.0,
            3,
            vec![0, 1, 2],
            true,
            true,
            true,
        );
        let rep_tv =
            try_price_xccy_bermudan_swaption_adi_3d(&model_tv, &curves_tv, &spec_tv, &adi_cfg)
                .unwrap();
        let g = TapeScope::gradient_from(rep_tv.npv);
        std::array::from_fn::<f64, 9, _>(|j| g.gradient(tv[j]))
    };

    let q_bumps = [1e-5, 1e-6, 1e-6, 1e-6, 1e-6, 1e-6, 1e-5, 1e-5, 1e-5];
    for j in 0..9 {
        let mut qp = q0;
        let mut qm = q0;
        qp[j] += q_bumps[j];
        qm[j] -= q_bumps[j];
        let fd = (price_berm(&qp) - price_berm(&qm)) / (2.0 * q_bumps[j]);
        let ad = rep_q1.npv.d[j];
        assert!(
            (ad - adj_berm[j]).abs() < 1e-9 * (1.0 + ad.abs()),
            "3D ADI Bermudan Dual vs TapeVar mismatch at param {j}"
        );
        assert!(
            (ad - fd).abs() < 2e-4 * (1.0 + fd.abs()),
            "3D ADI Bermudan Dual vs FD mismatch at param {j}: dual={ad}, fd={fd}"
        );
    }

    // Dual2<2> second-order AD on [r_dom, sig_dom] for MtM Bermudan swaption.
    let qd2: [Dual2<2>; 2] = [Dual2::variable(q0[1], 0), Dual2::variable(q0[3], 1)];
    let cd_q2 = FlatForwardCurve::new(today, qd2[0]);
    let cf_q2 = FlatForwardCurve::new(today, Dual2::from_f64(q0[2]));
    let curves_q2 = XccyMarketCurves::single_foreign_curve(&cd_q2, &cf_q2);
    let model_q2 = XccyHybrid3fModel::constant_vol(
        Dual2::from_f64(q0[0]),
        Dual2::from_f64(0.05),
        qd2[1],
        Dual2::from_f64(0.06),
        Dual2::from_f64(q0[4]),
        Dual2::from_f64(q0[5]),
        Dual2::from_f64(q0[6]),
        Dual2::from_f64(q0[7]),
        Dual2::from_f64(q0[8]),
        FxSkewSpec::FlatLognormal,
    );
    let spec_q2 = XccyBermudanSwaptionSpec::uniform(
        XccyNotionalSpec::MtmDomesticReset {
            foreign_notional: Dual2::from_f64(1_000_000.0),
        },
        XccySwapLeg::Fixed {
            rate: Dual2::from_f64(0.034),
        },
        XccySwapLeg::Fixed {
            rate: Dual2::from_f64(0.040),
        },
        XccySwaptionDirection::ReceiveDomesticPayForeign,
        1.0,
        1.0,
        3,
        vec![0, 1, 2],
        true,
        true,
        true,
    );
    let rep_q2 =
        try_price_xccy_bermudan_swaption_adi_3d(&model_q2, &curves_q2, &spec_q2, &adi_cfg).unwrap();
    let v0_berm = price_berm(&q0);
    for (a, &(idx, h)) in [(1usize, 1e-5), (3usize, 1e-5)].iter().enumerate() {
        let mut qp = q0;
        let mut qm = q0;
        qp[idx] += h;
        qm[idx] -= h;
        let fd2 = (price_berm(&qp) - 2.0 * v0_berm + price_berm(&qm)) / (h * h);
        let ad2 = rep_q2.npv.d2[a][a];
        assert!(
            (ad2 - fd2).abs() < 5e-3 * (1.0 + fd2.abs()),
            "3D ADI Bermudan Dual2 diag hess[{a}]={ad2} vs fd={fd2}"
        );
    }
}

#[test]
fn ad_dual_dual2_tapevar_lsmc_frozen_policy_danskin_sensitivities() {
    let today = ref_date();
    let p0 = [1.12, 0.030, 0.045, 0.010, 0.011, 0.11, 0.40, 0.25, -0.30];
    let lsmc_cfg = LsmcConfig {
        stage1_paths: 12_000,
        stage2_paths: 24_000,
        substeps_per_year: 12,
        seed: 505,
        ridge_lambda: 1e-8,
    };

    // (A) Constant-Notional XCCY Bermudan Swaption LSMC (final notional exchange => strong sensitivity
    // across spot FX, domestic/foreign rates, all 3 vols, and all 3 correlations).
    let eval_lsmc = |p: &[f64; 9], cfg: &LsmcConfig| -> f64 {
        let cd = FlatForwardCurve::new(today, p[1]);
        let cf = FlatForwardCurve::new(today, p[2]);
        let curves = XccyMarketCurves::single_foreign_curve(&cd, &cf);
        let model = XccyHybrid3fModel::constant_vol(
            p[0],
            0.05,
            p[3],
            0.06,
            p[4],
            p[5],
            p[6],
            p[7],
            p[8],
            FxSkewSpec::FlatLognormal,
        );
        let spec = XccyBermudanSwaptionSpec::uniform(
            XccyNotionalSpec::Constant {
                domestic_notional: 1_000_000.0,
                foreign_notional: 1_000_000.0 / 1.12,
            },
            XccySwapLeg::Fixed { rate: 0.034 },
            XccySwapLeg::Fixed { rate: 0.044 },
            XccySwaptionDirection::ReceiveDomesticPayForeign,
            1.0,
            1.0,
            3,
            vec![0, 1, 2],
            false,
            false,
            true,
        );
        try_price_xccy_bermudan_swaption_lsmc(&model, &curves, &spec, cfg)
            .unwrap()
            .npv
    };

    let d1: [Dual<9>; 9] = std::array::from_fn(|j| Dual::variable(p0[j], j));
    let cd_d1 = FlatForwardCurve::new(today, d1[1]);
    let cf_d1 = FlatForwardCurve::new(today, d1[2]);
    let curves_d1 = XccyMarketCurves::single_foreign_curve(&cd_d1, &cf_d1);
    let model_d1 = XccyHybrid3fModel::constant_vol(
        d1[0],
        Dual::from_f64(0.05),
        d1[3],
        Dual::from_f64(0.06),
        d1[4],
        d1[5],
        d1[6],
        d1[7],
        d1[8],
        FxSkewSpec::FlatLognormal,
    );
    let spec_d1 = XccyBermudanSwaptionSpec::uniform(
        XccyNotionalSpec::Constant {
            domestic_notional: Dual::from_f64(1_000_000.0),
            foreign_notional: Dual::from_f64(1_000_000.0 / 1.12),
        },
        XccySwapLeg::Fixed {
            rate: Dual::from_f64(0.034),
        },
        XccySwapLeg::Fixed {
            rate: Dual::from_f64(0.044),
        },
        XccySwaptionDirection::ReceiveDomesticPayForeign,
        1.0,
        1.0,
        3,
        vec![0, 1, 2],
        false,
        false,
        true,
    );
    let rep_d1 =
        try_price_xccy_bermudan_swaption_lsmc(&model_d1, &curves_d1, &spec_d1, &lsmc_cfg).unwrap();

    // TapeVar reverse AD on LSMC (uses smaller path count to verify bit-exact Dual == TapeVar cleanly).
    let lsmc_tv_cfg = LsmcConfig {
        stage1_paths: 1_024,
        stage2_paths: 1_024,
        substeps_per_year: 6,
        seed: 505,
        ridge_lambda: 1e-8,
    };
    let rep_d1_small =
        try_price_xccy_bermudan_swaption_lsmc(&model_d1, &curves_d1, &spec_d1, &lsmc_tv_cfg)
            .unwrap();
    let adj_tv = {
        let _guard = TapeScope::guard();
        let tv: [TapeVar; 9] = TapeScope::with_active(|t| std::array::from_fn(|j| t.input(p0[j])));
        let cd_tv = FlatForwardCurve::new(today, tv[1]);
        let cf_tv = FlatForwardCurve::new(today, tv[2]);
        let curves_tv = XccyMarketCurves::single_foreign_curve(&cd_tv, &cf_tv);
        let model_tv = XccyHybrid3fModel::constant_vol(
            tv[0],
            TapeVar::from_f64(0.05),
            tv[3],
            TapeVar::from_f64(0.06),
            tv[4],
            tv[5],
            tv[6],
            tv[7],
            tv[8],
            FxSkewSpec::FlatLognormal,
        );
        let spec_tv = XccyBermudanSwaptionSpec::uniform(
            XccyNotionalSpec::Constant {
                domestic_notional: TapeVar::from_f64(1_000_000.0),
                foreign_notional: TapeVar::from_f64(1_000_000.0 / 1.12),
            },
            XccySwapLeg::Fixed {
                rate: TapeVar::from_f64(0.034),
            },
            XccySwapLeg::Fixed {
                rate: TapeVar::from_f64(0.044),
            },
            XccySwaptionDirection::ReceiveDomesticPayForeign,
            1.0,
            1.0,
            3,
            vec![0, 1, 2],
            false,
            false,
            true,
        );
        let rep_tv =
            try_price_xccy_bermudan_swaption_lsmc(&model_tv, &curves_tv, &spec_tv, &lsmc_tv_cfg)
                .unwrap();
        let g = TapeScope::gradient_from(rep_tv.npv);
        std::array::from_fn::<f64, 9, _>(|j| g.gradient(tv[j]))
    };
    for j in 0..9 {
        assert!(
            (rep_d1_small.npv.d[j] - adj_tv[j]).abs() < 1e-10 * (1.0 + rep_d1_small.npv.d[j].abs()),
            "LSMC Dual vs TapeVar mismatch at param {j}: dual={}, tape={}",
            rep_d1_small.npv.d[j],
            adj_tv[j]
        );
    }

    // Cross-check LSMC Danskin Dual against BOTH 3D HV-ADI Dual (noise-free truth) and 2-pass LSMC FD.
    let adi_ref_cfg = Adi3dConfig {
        n_dom: 17,
        n_for: 15,
        n_fx: 25,
        steps_per_period: 6,
        rannacher_steps: 2,
        ..Default::default()
    };
    let rep_adi_d1 =
        try_price_xccy_bermudan_swaption_adi_3d(&model_d1, &curves_d1, &spec_d1, &adi_ref_cfg)
            .unwrap();
    // At a ±0.03 correlation bump, switching exercise dates creates large
    // noise relative to these small Greeks. Use four times as many pairs for
    // the retrained comparison and check local derivatives on the original paths.
    let correlation_cfg = LsmcConfig {
        stage1_paths: 4 * lsmc_cfg.stage1_paths,
        stage2_paths: 4 * lsmc_cfg.stage2_paths,
        ..lsmc_cfg
    };
    let correlation_ad =
        try_price_xccy_bermudan_swaption_lsmc(&model_d1, &curves_d1, &spec_d1, &correlation_cfg)
            .unwrap();
    let bumps = [5e-3, 1e-3, 1e-3, 5e-4, 5e-4, 3e-3, 3e-2, 3e-2, 3e-2];
    for j in 0..9 {
        let central = |h: f64, cfg| {
            let mut pp = p0;
            let mut pm = p0;
            pp[j] += h;
            pm[j] -= h;
            (eval_lsmc(&pp, cfg) - eval_lsmc(&pm, cfg)) / (2.0 * h)
        };
        let ad = rep_d1.npv.d[j];
        let (coarse_ad, fd) = if j >= 6 {
            let local = central(3e-7, &lsmc_cfg);
            assert!(
                (ad - local).abs() < 2e-6 * (1. + ad.abs()),
                "local LSMC correlation risk {j}: dual={ad}, fd={local}"
            );
            (correlation_ad.npv.d[j], central(bumps[j], &correlation_cfg))
        } else {
            (ad, central(bumps[j], &lsmc_cfg))
        };
        let adi_ad = rep_adi_d1.npv.d[j];
        assert!(
            (coarse_ad - fd).abs() < 1e-1 * (1.0 + fd.abs()) + 500.0,
            "LSMC Danskin Dual vs FD at param {j}: dual={coarse_ad}, fd={fd}, adi={adi_ad}"
        );
        assert!(
            (ad - adi_ad).abs() < 6e-2 * (1.0 + adi_ad.abs()) + 500.0,
            "LSMC Danskin Dual vs 3D ADI Dual at param {j}: lsmc={ad}, adi={adi_ad}"
        );
    }

    // Also verify seasoned Callable PRDC frozen-policy Danskin AD (fixed reference_fx => nonzero spot delta):
    // LSMC Dual == TapeVar to < 1e-10 across all 9 parameters.
    let mut prdc_d1 = CallableTarnPrdcSpec::uniform(
        Dual::from_f64(1_000_000.0),
        &[1.0, 2.0, 3.0],
        Dual::from_f64(0.10),
        Dual::from_f64(0.04),
        Dual::zero(),
        Dual::from_f64(0.12),
        Some(0),
        Dual::one(),
        None,
        PrdcFundingLeg::OutrightNote {
            include_principal: true,
        },
        None,
    );
    prdc_d1.reference_fx = Some(Dual::from_f64(p0[0]));
    let prdc_lsmc_d1 =
        try_price_callable_tarn_prdc_lsmc(&model_d1, &curves_d1, &prdc_d1, &lsmc_tv_cfg).unwrap();
    assert!(
        prdc_lsmc_d1.npv.d[0].abs() > 1e3,
        "seasoned Callable PRDC must have material nonzero spot FX delta"
    );
    let prdc_adj_tv = {
        let _guard = TapeScope::guard();
        let tv: [TapeVar; 9] = TapeScope::with_active(|t| std::array::from_fn(|j| t.input(p0[j])));
        let cd_tv = FlatForwardCurve::new(today, tv[1]);
        let cf_tv = FlatForwardCurve::new(today, tv[2]);
        let curves_tv = XccyMarketCurves::single_foreign_curve(&cd_tv, &cf_tv);
        let model_tv = XccyHybrid3fModel::constant_vol(
            tv[0],
            TapeVar::from_f64(0.05),
            tv[3],
            TapeVar::from_f64(0.06),
            tv[4],
            tv[5],
            tv[6],
            tv[7],
            tv[8],
            FxSkewSpec::FlatLognormal,
        );
        let mut prdc_tv = CallableTarnPrdcSpec::uniform(
            TapeVar::from_f64(1_000_000.0),
            &[1.0, 2.0, 3.0],
            TapeVar::from_f64(0.10),
            TapeVar::from_f64(0.04),
            TapeVar::zero(),
            TapeVar::from_f64(0.12),
            Some(0),
            TapeVar::one(),
            None,
            PrdcFundingLeg::OutrightNote {
                include_principal: true,
            },
            None,
        );
        prdc_tv.reference_fx = Some(TapeVar::from_f64(p0[0]));
        let rep = try_price_callable_tarn_prdc_lsmc(&model_tv, &curves_tv, &prdc_tv, &lsmc_tv_cfg)
            .unwrap();
        let g = TapeScope::gradient_from(rep.npv);
        std::array::from_fn::<f64, 9, _>(|j| g.gradient(tv[j]))
    };
    for j in 0..9 {
        assert!(
            (prdc_lsmc_d1.npv.d[j] - prdc_adj_tv[j]).abs()
                < 1e-10 * (1.0 + prdc_lsmc_d1.npv.d[j].abs()),
            "Callable PRDC LSMC Dual vs TapeVar mismatch at param {j}: dual={}, tape={}",
            prdc_lsmc_d1.npv.d[j],
            prdc_adj_tv[j]
        );
    }

    // (B) Smooth Dual2 second-order check on LSMC (deep-ITM / smooth Callable PRDC coupon branch).
    let q0 = [140.0, 0.025, 0.045, 0.008, 0.010, 0.10];
    let eval_smooth_prdc = |q: &[f64; 6]| -> f64 {
        let cd = FlatForwardCurve::new(today, q[1]);
        let cf = FlatForwardCurve::new(today, q[2]);
        let curves = XccyMarketCurves::single_foreign_curve(&cd, &cf);
        let model = XccyHybrid3fModel::constant_vol(
            q[0],
            0.05,
            q[3],
            0.06,
            q[4],
            q[5],
            0.30,
            0.20,
            -0.25,
            FxSkewSpec::FlatLognormal,
        );
        // Wide floor/cap with fixed reference_fx so every path stays in the interior smooth region.
        let mut spec = CallableTarnPrdcSpec::uniform(
            1_000_000.0,
            &[1.0, 2.0],
            0.10,
            0.02,
            -1.0,
            5.0,
            None,
            1.0,
            None,
            PrdcFundingLeg::OutrightNote {
                include_principal: true,
            },
            None,
        );
        spec.reference_fx = Some(q0[0]);
        try_price_callable_tarn_prdc_lsmc(&model, &curves, &spec, &lsmc_tv_cfg)
            .unwrap()
            .npv
    };
    let qd2: [Dual2<3>; 3] = [
        Dual2::variable(q0[0], 0),
        Dual2::variable(q0[1], 1),
        Dual2::variable(q0[5], 2),
    ];
    let cd_q2 = FlatForwardCurve::new(today, qd2[1]);
    let cf_q2 = FlatForwardCurve::new(today, Dual2::from_f64(q0[2]));
    let curves_q2 = XccyMarketCurves::single_foreign_curve(&cd_q2, &cf_q2);
    let model_q2 = XccyHybrid3fModel::constant_vol(
        qd2[0],
        Dual2::from_f64(0.05),
        Dual2::from_f64(q0[3]),
        Dual2::from_f64(0.06),
        Dual2::from_f64(q0[4]),
        qd2[2],
        Dual2::from_f64(0.30),
        Dual2::from_f64(0.20),
        Dual2::from_f64(-0.25),
        FxSkewSpec::FlatLognormal,
    );
    let mut spec_q2 = CallableTarnPrdcSpec::uniform(
        Dual2::from_f64(1_000_000.0),
        &[1.0, 2.0],
        Dual2::from_f64(0.10),
        Dual2::from_f64(0.02),
        Dual2::from_f64(-1.0),
        Dual2::from_f64(5.0),
        None,
        Dual2::one(),
        None,
        PrdcFundingLeg::OutrightNote {
            include_principal: true,
        },
        None,
    );
    spec_q2.reference_fx = Some(Dual2::from_f64(q0[0]));
    let rep_q2 =
        try_price_callable_tarn_prdc_lsmc(&model_q2, &curves_q2, &spec_q2, &lsmc_tv_cfg).unwrap();
    let v0 = eval_smooth_prdc(&q0);
    for (a, &(idx, h)) in [(0usize, 1e-2), (1usize, 1e-4), (5usize, 1e-4)]
        .iter()
        .enumerate()
    {
        let mut qp = q0;
        let mut qm = q0;
        qp[idx] += h;
        qm[idx] -= h;
        let fd2 = (eval_smooth_prdc(&qp) - 2.0 * v0 + eval_smooth_prdc(&qm)) / (h * h);
        let ad2 = rep_q2.npv.d2[a][a];
        assert!(
            (ad2 - fd2).abs() < 1e-3 * (1.0 + fd2.abs()),
            "LSMC smooth Dual2 diag hess[{a}]={ad2} vs fd={fd2}"
        );
    }
}

// =============================================================================
// 5. Failure Contracts, Checked Grid Caps, and TapeScope::rollback_on_err
// =============================================================================

#[test]
fn failure_contracts_and_tape_scope_rollback_on_err() {
    let today = ref_date();
    let cd = FlatForwardCurve::new(today, 0.02);
    let cf = FlatForwardCurve::new(today, 0.04);
    let curves = XccyMarketCurves::single_foreign_curve(&cd, &cf);

    let good_model = XccyHybrid3fModel::constant_vol(
        130.0,
        0.05,
        0.008,
        0.06,
        0.010,
        0.12,
        0.30,
        0.20,
        -0.25,
        FxSkewSpec::FlatLognormal,
    );
    let good_prdc = CallableTarnPrdcSpec::uniform(
        1_000_000.0,
        &[1.0, 2.0],
        0.10,
        0.04,
        0.0,
        0.12,
        Some(0),
        1.0,
        None,
        PrdcFundingLeg::OutrightNote {
            include_principal: true,
        },
        None,
    );
    let good_berm = XccyBermudanSwaptionSpec::uniform(
        XccyNotionalSpec::Constant {
            domestic_notional: 1_000_000.0,
            foreign_notional: 1_000_000.0 / 130.0,
        },
        XccySwapLeg::Fixed { rate: 0.03 },
        XccySwapLeg::Floating { spread: 0.0 },
        XccySwaptionDirection::ReceiveDomesticPayForeign,
        1.0,
        1.0,
        2,
        vec![0, 1],
        true,
        false,
        true,
    );

    // Non-PSD correlation matrix (det = 1 + 2*(0.8)*(0.8)*(-0.8) - 3*0.64 < 0).
    let bad_corr_model = XccyHybrid3fModel {
        rho_dom_for: 0.8,
        rho_dom_fx: 0.8,
        rho_for_fx: -0.8,
        ..good_model.clone()
    };
    assert!(matches!(
        try_price_callable_tarn_prdc_adi_3d(
            &bad_corr_model,
            &curves,
            &good_prdc,
            &Adi3dConfig::default()
        ),
        Err(XccyPrdc3fError::InvalidCorrelation(_))
    ));
    assert!(matches!(
        try_price_xccy_bermudan_swaption_lsmc(
            &bad_corr_model,
            &curves,
            &good_berm,
            &LsmcConfig::default()
        ),
        Err(XccyPrdc3fError::InvalidCorrelation(_))
    ));

    // Checked grid node and work caps.
    assert!(matches!(
        try_price_callable_tarn_prdc_adi_3d(
            &good_model,
            &curves,
            &good_prdc,
            &Adi3dConfig {
                max_grid_nodes: 100,
                ..Default::default()
            }
        ),
        Err(XccyPrdc3fError::GridLimitExceeded(_))
    ));
    assert!(matches!(
        try_price_xccy_bermudan_swaption_adi_3d(
            &good_model,
            &curves,
            &good_berm,
            &Adi3dConfig {
                max_total_work: 500,
                ..Default::default()
            }
        ),
        Err(XccyPrdc3fError::GridLimitExceeded(_))
    ));

    // Non-finite AD lane rejection.
    let nan_dual = Dual::<1> {
        val: 130.0,
        d: [f64::NAN],
    };
    let cd_d = FlatForwardCurve::new(today, Dual::<1>::from_f64(0.02));
    let cf_d = FlatForwardCurve::new(today, Dual::<1>::from_f64(0.04));
    let curves_d = XccyMarketCurves::single_foreign_curve(&cd_d, &cf_d);
    let nan_model = XccyHybrid3fModel::constant_vol(
        nan_dual,
        Dual::from_f64(0.05),
        Dual::from_f64(0.008),
        Dual::from_f64(0.06),
        Dual::from_f64(0.010),
        Dual::from_f64(0.12),
        Dual::from_f64(0.30),
        Dual::from_f64(0.20),
        Dual::from_f64(-0.25),
        FxSkewSpec::FlatLognormal,
    );
    let prdc_d = CallableTarnPrdcSpec::uniform(
        Dual::from_f64(1_000_000.0),
        &[1.0, 2.0],
        Dual::from_f64(0.10),
        Dual::from_f64(0.04),
        Dual::zero(),
        Dual::from_f64(0.12),
        None,
        Dual::one(),
        None,
        PrdcFundingLeg::OutrightNote {
            include_principal: true,
        },
        None,
    );
    assert!(matches!(
        try_price_callable_tarn_prdc_adi_3d(
            &nan_model,
            &curves_d,
            &prdc_d,
            &Adi3dConfig::default()
        ),
        Err(XccyPrdc3fError::InvalidInput(_))
    ));

    // Invalid schedule (cap < floor, non-positive barrier, invalid theta).
    let bad_period_prdc = CallableTarnPrdcSpec {
        periods: vec![PrdcCouponPeriod {
            start_time: 0.0,
            payment_time: 1.0,
            accrual_factor: 1.0,
            foreign_gearing: 0.10,
            domestic_gearing: 0.04,
            coupon_floor: 0.10,
            coupon_cap: 0.05,
            call_price: None,
            fx_knockout_barrier: None,
        }],
        ..good_prdc.clone()
    };
    assert!(matches!(
        try_price_callable_tarn_prdc_lsmc(
            &good_model,
            &curves,
            &bad_period_prdc,
            &LsmcConfig::default()
        ),
        Err(XccyPrdc3fError::InvalidInput(_))
    ));

    // Verify TapeScope::rollback_on_err preserves the caller's live ArenaTape on mid-computation failures!
    let _guard = TapeScope::guard();
    let (x, v1, v2) = TapeScope::with_active(|t| (t.input(3.0), t.input(0.12), t.input(0.05)));
    let live_y = x * x + x * 2.0; // d(live_y)/dx = 2*3 + 2 = 8.0
    let len_before = TapeScope::with_active(|t| t.len());

    // 1. Mid-calibration calendar-arbitrage failure after step 0 has already recorded tape ops!
    let cal_err = calibrate_3f_xccy_fx_vols(&FxVolCalibrationInput {
        maturities: vec![1.0, 2.0],
        atm_implied_vols: vec![v1, v2], // total variance 0.0144 -> 0.005 (calendar arbitrage!)
        a_dom: TapeVar::from_f64(0.05),
        sigma_dom: PiecewiseVolSchedule::constant(TapeVar::from_f64(0.01)),
        a_for: TapeVar::from_f64(0.06),
        sigma_for: PiecewiseVolSchedule::constant(TapeVar::from_f64(0.01)),
        rho_dom_for: TapeVar::from_f64(0.3),
        rho_dom_fx: TapeVar::from_f64(0.2),
        rho_for_fx: TapeVar::from_f64(-0.2),
    });
    assert!(matches!(
        cal_err,
        Err(XccyPrdc3fError::CalendarArbitrage(_))
    ));
    assert_eq!(
        TapeScope::with_active(|t| t.len()),
        len_before,
        "calibrate_3f_xccy_fx_vols must roll back ArenaTape on error"
    );

    // 2. Failing curve mid-solve in 3D ADI and LSMC (returns negative DF at t > 1.5 after recording ops).
    struct FailingCurve {
        r: TapeVar,
        today: Date,
    }
    impl YieldTermStructure<TapeVar> for FailingCurve {
        fn reference_date(&self) -> Date {
            self.today
        }
        fn discount_factor(&self, t: f64) -> TapeVar {
            let df = (-self.r * t).exp();
            if t > 1.5 { TapeVar::from_f64(-0.1) } else { df }
        }
        fn zero_rate(&self, _t: f64) -> TapeVar {
            self.r
        }
        fn instantaneous_forward(&self, _t: f64) -> TapeVar {
            self.r
        }
    }
    let fail_c = FailingCurve {
        r: TapeVar::from_f64(0.02),
        today,
    };
    let ok_c = FlatForwardCurve::new(today, TapeVar::from_f64(0.03));
    let fail_curves = XccyMarketCurves::single_foreign_curve(&fail_c, &ok_c);
    let tv_model = XccyHybrid3fModel::constant_vol(
        TapeVar::from_f64(130.0),
        TapeVar::from_f64(0.05),
        TapeVar::from_f64(0.008),
        TapeVar::from_f64(0.06),
        TapeVar::from_f64(0.010),
        v1,
        TapeVar::from_f64(0.3),
        TapeVar::from_f64(0.2),
        TapeVar::from_f64(-0.2),
        FxSkewSpec::FlatLognormal,
    );
    let tv_prdc = CallableTarnPrdcSpec::uniform(
        TapeVar::from_f64(1_000_000.0),
        &[1.0, 2.0],
        TapeVar::from_f64(0.10),
        TapeVar::from_f64(0.04),
        TapeVar::zero(),
        TapeVar::from_f64(0.12),
        Some(0),
        TapeVar::one(),
        None,
        PrdcFundingLeg::OutrightNote {
            include_principal: true,
        },
        None,
    );
    let tv_berm = XccyBermudanSwaptionSpec::uniform(
        XccyNotionalSpec::Constant {
            domestic_notional: TapeVar::from_f64(1_000_000.0),
            foreign_notional: TapeVar::from_f64(1_000_000.0 / 130.0),
        },
        XccySwapLeg::Fixed {
            rate: TapeVar::from_f64(0.03),
        },
        XccySwapLeg::Floating {
            spread: TapeVar::zero(),
        },
        XccySwaptionDirection::ReceiveDomesticPayForeign,
        1.0,
        1.0,
        2,
        vec![0, 1],
        true,
        false,
        true,
    );

    assert!(
        try_price_callable_tarn_prdc_adi_3d(
            &tv_model,
            &fail_curves,
            &tv_prdc,
            &Adi3dConfig::default()
        )
        .is_err()
    );
    assert_eq!(TapeScope::with_active(|t| t.len()), len_before);

    assert!(
        try_price_callable_tarn_prdc_lsmc(
            &tv_model,
            &fail_curves,
            &tv_prdc,
            &LsmcConfig::default()
        )
        .is_err()
    );
    assert_eq!(TapeScope::with_active(|t| t.len()), len_before);

    assert!(
        try_price_xccy_bermudan_swaption_adi_3d(
            &tv_model,
            &fail_curves,
            &tv_berm,
            &Adi3dConfig::default()
        )
        .is_err()
    );
    assert_eq!(TapeScope::with_active(|t| t.len()), len_before);

    assert!(
        try_price_xccy_bermudan_swaption_lsmc(
            &tv_model,
            &fail_curves,
            &tv_berm,
            &LsmcConfig::default()
        )
        .is_err()
    );
    assert_eq!(TapeScope::with_active(|t| t.len()), len_before);

    // Caller's live tape still differentiates cleanly!
    let dy_dx = TapeScope::gradient_from(live_y).gradient(x);
    assert!((dy_dx - 8.0).abs() < 1e-12, "live tape corrupted: {dy_dx}");
}

#[test]
fn adversarial_regressions_vol_knots_precoupon_spread_3f_cal_skew_origin_and_bond_guards() {
    let as_of = Date::from_ymd(2025, 1, 2).unwrap();
    let dom = FlatForwardCurve::new(as_of, 0.03);
    let for_p = FlatForwardCurve::new(as_of, 0.01);
    let for_c = FlatForwardCurve::new(as_of, 0.01);
    let curves = XccyMarketCurves::new(&dom, &for_p, &for_c);

    // 1. HIGH-1: 3D ADI partitions interior piecewise FX vol pillars -> non-zero AD vega on 1M bucket
    //    and matches LSMC / closed-form variance.
    let m_pw = XccyHybrid3fModel {
        spot_fx: Dual::<1>::from_value(100.0),
        a_dom: Dual::<1>::from_value(0.05),
        sigma_dom: PiecewiseVolSchedule::constant(Dual::<1>::from_value(0.006)),
        a_for: Dual::<1>::from_value(0.05),
        sigma_for: PiecewiseVolSchedule::constant(Dual::<1>::from_value(0.005)),
        sigma_fx: PiecewiseVolSchedule::new(
            vec![0.08, 1.0],
            vec![Dual::<1>::variable(0.40, 0), Dual::<1>::from_value(0.10)],
        ),
        fx_skew: FxSkewSpec::FlatLognormal,
        rho_dom_for: Dual::<1>::from_value(0.25),
        rho_dom_fx: Dual::<1>::from_value(-0.20),
        rho_for_fx: Dual::<1>::from_value(0.15),
    };
    let prdc_1y = CallableTarnPrdcSpec {
        notional: Dual::<1>::from_value(100.0),
        reference_fx: None,
        periods: vec![PrdcCouponPeriod {
            start_time: 0.0,
            payment_time: 1.0,
            accrual_factor: 1.0,
            foreign_gearing: Dual::<1>::from_value(0.10),
            domestic_gearing: Dual::<1>::from_value(0.10),
            coupon_floor: Dual::<1>::from_value(0.0),
            coupon_cap: Dual::<1>::from_value(0.50),
            call_price: None,
            fx_knockout_barrier: None,
        }],
        knockout_timing: PrdcKnockoutTiming::PreCoupon,
        tarn: None,
        funding_leg: PrdcFundingLeg::OutrightNote {
            include_principal: false,
        },
    };
    let dom_d = FlatForwardCurve::new(as_of, Dual::<1>::from_value(0.03));
    let for_d = FlatForwardCurve::new(as_of, Dual::<1>::from_value(0.01));
    let curves_d = XccyMarketCurves::new(&dom_d, &for_d, &for_d);
    let rep_pw = try_price_callable_tarn_prdc_adi_3d(
        &m_pw,
        &curves_d,
        &prdc_1y,
        &Adi3dConfig {
            n_dom: 7,
            n_for: 7,
            n_fx: 35,
            steps_per_period: 6,
            ..Adi3dConfig::default()
        },
    )
    .unwrap();
    assert!(
        rep_pw.npv.d[0] > 0.25,
        "HIGH-1 3D ADI must capture [0, 0.08] FX step-vol bucket AD vega, got {}",
        rep_pw.npv.d[0]
    );

    // 2. HIGH-2: PreCoupon FX-KO includes funding spread AND forward-starting DomesticFloating
    //    discounts initial par offset by P_d(0, t_0) and rejects non-contiguous periods.
    let m_flat = XccyHybrid3fModel {
        spot_fx: 100.0,
        a_dom: 0.05,
        sigma_dom: PiecewiseVolSchedule::constant(0.005),
        a_for: 0.05,
        sigma_for: PiecewiseVolSchedule::constant(0.005),
        sigma_fx: PiecewiseVolSchedule::constant(0.12),
        fx_skew: FxSkewSpec::FlatLognormal,
        rho_dom_for: 0.2,
        rho_dom_fx: -0.1,
        rho_for_fx: 0.1,
    };
    let ko_swap = CallableTarnPrdcSpec {
        notional: 100.0,
        reference_fx: None,
        periods: vec![PrdcCouponPeriod {
            start_time: 0.0,
            payment_time: 1.0,
            accrual_factor: 1.0,
            foreign_gearing: 0.05,
            domestic_gearing: 0.04,
            coupon_floor: 0.0,
            coupon_cap: 0.20,
            call_price: None,
            fx_knockout_barrier: Some(0.01),
        }],
        knockout_timing: PrdcKnockoutTiming::PreCoupon,
        tarn: None,
        funding_leg: PrdcFundingLeg::DomesticFloating { spread: 0.01 },
    };
    let expected_ko_pv = -100.0 * (1.0 - (-0.03_f64).exp()) - 1.0 * (-0.03_f64).exp();
    let ko_adi =
        try_price_callable_tarn_prdc_adi_3d(&m_flat, &curves, &ko_swap, &Adi3dConfig::default())
            .unwrap();
    let ko_lsmc = try_price_callable_tarn_prdc_lsmc(
        &m_flat,
        &curves,
        &ko_swap,
        &LsmcConfig {
            stage1_paths: 128,
            stage2_paths: 512,
            ..LsmcConfig::default()
        },
    )
    .unwrap();
    assert!(
        (ko_adi.npv - expected_ko_pv).abs() < 1e-3 && (ko_lsmc.npv - expected_ko_pv).abs() < 1e-3,
        "HIGH-2 PreCoupon KO swap must deduct funding spread: expected={expected_ko_pv}, adi={}, lsmc={}",
        ko_adi.npv,
        ko_lsmc.npv
    );
    let fwd_ko_swap = CallableTarnPrdcSpec {
        periods: vec![PrdcCouponPeriod {
            start_time: 1.0,
            payment_time: 2.0,
            accrual_factor: 1.0,
            ..ko_swap.periods[0]
        }],
        ..ko_swap.clone()
    };
    let expected_fwd_ko = 100.0 * ((-0.06_f64).exp() - (-0.03_f64).exp()) - 1.0 * (-0.06_f64).exp();
    let fwd_adi = try_price_callable_tarn_prdc_adi_3d(
        &m_flat,
        &curves,
        &fwd_ko_swap,
        &Adi3dConfig::default(),
    )
    .unwrap();
    assert!(
        (fwd_adi.npv - expected_fwd_ko).abs() < 2e-3,
        "HIGH-2 forward-start DomesticFloating offset: expected={expected_fwd_ko}, adi={}",
        fwd_adi.npv
    );
    let gapped_swap = CallableTarnPrdcSpec {
        periods: vec![
            ko_swap.periods[0],
            PrdcCouponPeriod {
                start_time: 1.5,
                payment_time: 2.5,
                ..ko_swap.periods[0]
            },
        ],
        ..ko_swap
    };
    assert!(
        try_price_callable_tarn_prdc_adi_3d(
            &m_flat,
            &curves,
            &gapped_swap,
            &Adi3dConfig::default()
        )
        .is_err()
    );

    // 3. MEDIUM-1: Arbitrage-free 3F model with negative rho_dom_fx recovers step vols despite
    //    decreasing forward total variance V_F(1) > V_F(2).
    let gen_model = XccyHybrid3fModel {
        spot_fx: 100.0,
        a_dom: 0.0,
        sigma_dom: PiecewiseVolSchedule::constant(0.02),
        a_for: 0.0,
        sigma_for: PiecewiseVolSchedule::constant(0.0),
        sigma_fx: PiecewiseVolSchedule::new(vec![1.0, 2.0], vec![0.05, 0.014]),
        fx_skew: FxSkewSpec::FlatLognormal,
        rho_dom_for: 0.0,
        rho_dom_fx: -0.95,
        rho_for_fx: 0.0,
    };
    let v1 = gen_model.effective_fx_vol(1.0);
    let v2 = gen_model.effective_fx_vol(2.0);
    assert!(v1 * v1 * 1.0 > v2 * v2 * 2.0);
    let cal_in = FxVolCalibrationInput {
        a_dom: 0.0,
        sigma_dom: gen_model.sigma_dom.clone(),
        a_for: 0.0,
        sigma_for: gen_model.sigma_for.clone(),
        rho_dom_for: 0.0,
        rho_dom_fx: -0.95,
        rho_for_fx: 0.0,
        maturities: vec![1.0, 2.0],
        atm_implied_vols: vec![v1, v2],
    };
    let cal_out = calibrate_3f_xccy_fx_vols(&cal_in).unwrap();
    assert!((cal_out.sigma_fx_schedule.values[0] - 0.05).abs() < 1e-10);
    assert!((cal_out.sigma_fx_schedule.values[1] - 0.014).abs() < 1e-10);

    // 4. MEDIUM-2: DisplacedCev rejects forward_fx(t) + shift <= 0 at t > 0.
    let dom_lo = FlatForwardCurve::new(as_of, 0.01);
    let for_hi = FlatForwardCurve::new(as_of, 0.05);
    let neg_carry = XccyMarketCurves::new(&dom_lo, &for_hi, &for_hi);
    let m_bad_skew = XccyHybrid3fModel {
        fx_skew: FxSkewSpec::DisplacedCev {
            beta: 0.5,
            shift: -90.0,
        },
        ..m_flat.clone()
    };
    let prdc_3y = CallableTarnPrdcSpec {
        notional: 100.0,
        reference_fx: None,
        periods: vec![PrdcCouponPeriod {
            start_time: 0.0,
            payment_time: 3.0,
            accrual_factor: 3.0,
            foreign_gearing: 0.05,
            domestic_gearing: 0.04,
            coupon_floor: 0.0,
            coupon_cap: 0.50,
            call_price: None,
            fx_knockout_barrier: None,
        }],
        knockout_timing: PrdcKnockoutTiming::PreCoupon,
        tarn: None,
        funding_leg: PrdcFundingLeg::OutrightNote {
            include_principal: true,
        },
    };
    assert!(
        try_price_callable_tarn_prdc_adi_3d(
            &m_bad_skew,
            &neg_carry,
            &prdc_3y,
            &Adi3dConfig::default()
        )
        .is_err()
    );
    assert!(
        try_price_callable_tarn_prdc_lsmc(
            &m_bad_skew,
            &neg_carry,
            &prdc_3y,
            &LsmcConfig::default()
        )
        .is_err()
    );

    // 5. MEDIUM-3: Deterministic limit preserves non-zero spot_delta, and even n_fx matches odd n_fx.
    let m_det = XccyHybrid3fModel {
        sigma_dom: PiecewiseVolSchedule::constant(0.0),
        sigma_for: PiecewiseVolSchedule::constant(0.0),
        sigma_fx: PiecewiseVolSchedule::constant(0.0),
        ..m_flat.clone()
    };
    let prdc_lin = CallableTarnPrdcSpec {
        notional: 100.0,
        reference_fx: Some(100.0),
        periods: vec![PrdcCouponPeriod {
            start_time: 0.0,
            payment_time: 1.0,
            accrual_factor: 1.0,
            foreign_gearing: 1.0,
            domestic_gearing: 0.0,
            coupon_floor: 0.0,
            coupon_cap: 10.0,
            call_price: None,
            fx_knockout_barrier: None,
        }],
        knockout_timing: PrdcKnockoutTiming::PreCoupon,
        tarn: None,
        funding_leg: PrdcFundingLeg::OutrightNote {
            include_principal: false,
        },
    };
    let det_odd = try_price_callable_tarn_prdc_adi_3d(
        &m_det,
        &curves,
        &prdc_lin,
        &Adi3dConfig {
            n_fx: 51,
            ..Adi3dConfig::default()
        },
    )
    .unwrap();
    let det_even = try_price_callable_tarn_prdc_adi_3d(
        &m_det,
        &curves,
        &prdc_lin,
        &Adi3dConfig {
            n_fx: 50,
            ..Adi3dConfig::default()
        },
    )
    .unwrap();
    let exact_delta = (-0.01_f64).exp();
    assert!(
        (det_odd.spot_delta - exact_delta).abs() < 2e-3
            && (det_even.spot_delta - exact_delta).abs() < 2e-3
            && (det_odd.spot_delta - det_even.spot_delta).abs() < 5e-4,
        "MEDIUM-3 deterministic delta odd={} even={} exact={exact_delta}",
        det_odd.spot_delta,
        det_even.spot_delta
    );

    // 6. LOW-1: Bond helpers reject cap_t < t with TapeScope rollback; subnormal sinh_concentration rejected.
    let guard = TapeScope::guard_with_capacity(64);
    let x_tv = TapeScope::with_active(|t| t.input(0.01));
    let snap = TapeScope::with_active(|t| t.len());
    let dom_t = FlatForwardCurve::new(as_of, TapeVar::from_f64(0.03));
    let for_t = FlatForwardCurve::new(as_of, TapeVar::from_f64(0.01));
    let curves_t = XccyMarketCurves::new(&dom_t, &for_t, &for_t);
    let m_tv = XccyHybrid3fModel {
        spot_fx: TapeVar::from_f64(100.0),
        a_dom: TapeVar::from_f64(0.05),
        sigma_dom: PiecewiseVolSchedule::constant(TapeVar::from_f64(0.005)),
        a_for: TapeVar::from_f64(0.05),
        sigma_for: PiecewiseVolSchedule::constant(TapeVar::from_f64(0.005)),
        sigma_fx: PiecewiseVolSchedule::constant(TapeVar::from_f64(0.12)),
        fx_skew: FxSkewSpec::FlatLognormal,
        rho_dom_for: TapeVar::from_f64(0.2),
        rho_dom_fx: TapeVar::from_f64(-0.1),
        rho_for_fx: TapeVar::from_f64(0.1),
    };
    assert!(m_tv.domestic_bond(&curves_t, 2.0, 1.0, x_tv).is_err());
    assert_eq!(TapeScope::with_active(|t| t.len()), snap);
    assert!(m_tv.foreign_csa_bond(&curves_t, 2.0, 1.0, x_tv).is_err());
    assert_eq!(TapeScope::with_active(|t| t.len()), snap);
    assert!(
        try_price_callable_tarn_prdc_adi_3d(
            &m_flat,
            &curves,
            &prdc_lin,
            &Adi3dConfig {
                sinh_concentration: 1e-305,
                ..Adi3dConfig::default()
            }
        )
        .is_err()
    );
    if let Some(mut t) = guard.stop() {
        t.clear();
    }
}
