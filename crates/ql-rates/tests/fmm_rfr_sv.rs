//! Comprehensive verification suite for Multi-Curve Lyashenko--Mercurio (2019) /
//! Lopez-Salas Stochastic-Volatility RFR Forward Market Model (`fmm_rfr_sv`).

use ql_ad::{ArenaTape, Dual, Dual2, Real, TapeScope, TapeVar};
use ql_curves::YieldTermStructure;
use ql_rates::{
    FmmBasisSwapSpec, FmmCalibrationConfig, FmmCalibrationInstrument, FmmCalibrationQuote,
    FmmCapletKind, FmmCapletSpec, FmmMcConfig, FmmMeasure, FmmRfrSvModel, FmmSvDynamics,
    FmmSwaptionKind, FmmSwaptionSpec, RatesError, RfrRateType, accrual_decay_moments,
    build_fmm_correlation_matrix, rfr_effective_variance_time, try_calibrate_fmm_rfr_sv,
    try_fmm_mc_martingale_diagnostics, try_price_fmm_basis_swap, try_price_fmm_basis_swap_mc,
    try_price_fmm_caplet, try_price_fmm_caplet_black76_limit, try_price_fmm_caplets_mc,
    try_price_fmm_swaption, try_price_fmm_swaption_realized_in_arrears_mc,
    try_price_fmm_swaptions_mc, try_project_fmm_swaption, validate_correlation_matrix,
};
use ql_time::Date;

#[derive(Copy, Clone, Debug)]
struct SlopedZeroCurve<T: Real = f64> {
    ref_date: Date,
    r0: T,
    slope: f64,
}

impl<T: Real> SlopedZeroCurve<T> {
    fn new(r0: T, slope: f64) -> Self {
        Self {
            ref_date: Date::from_ymd(2025, 1, 2).unwrap(),
            r0,
            slope,
        }
    }
}

impl<T: Real> YieldTermStructure<T> for SlopedZeroCurve<T> {
    fn reference_date(&self) -> Date {
        self.ref_date
    }

    fn discount_factor(&self, t: f64) -> T {
        if t <= 0.0 {
            T::one()
        } else {
            let z = self.r0 + self.slope * t;
            (-z * t).exp()
        }
    }

    fn zero_rate(&self, t: f64) -> T {
        self.r0 + self.slope * t.max(0.0)
    }

    fn instantaneous_forward(&self, t: f64) -> T {
        self.r0 + 2.0 * self.slope * t.max(0.0)
    }
}

#[allow(clippy::too_many_arguments)]
fn build_sample_multicurve_model<T: Real>(
    tenors: Vec<f64>,
    ois_r0: T,
    ibor_r0: T,
    ois_vols: Vec<T>,
    ibor_vols: Vec<T>,
    disp: T,
    dynamics: FmmSvDynamics<T>,
    rho_v: T,
    decay_q: f64,
) -> FmmRfrSvModel<T> {
    let m = tenors.len() - 1;
    let ois_curve = SlopedZeroCurve::new(ois_r0, 0.0025);
    let ibor_curve = SlopedZeroCurve::new(ibor_r0, 0.0035);
    let corr =
        build_fmm_correlation_matrix(&tenors, 0.12, 0.45, 0.85, &vec![rho_v; m], &vec![rho_v; m])
            .expect("valid PSD correlation matrix");
    FmmRfrSvModel::from_curves(
        tenors,
        &ois_curve,
        &ibor_curve,
        vec![disp; m],
        vec![disp; m],
        ois_vols,
        ibor_vols,
        vec![decay_q; m],
        dynamics,
        corr,
    )
    .expect("valid FmmRfrSvModel")
}

// ---------------------------------------------------------------------------
// 1. Tenor Grid, Extended OIS Bonds, Accrual Moments & Multi-Curve Basis
// ---------------------------------------------------------------------------

#[test]
fn extended_ois_bonds_eta_and_accrual_moments_identities() {
    let tenors = vec![0.5, 1.0, 1.5, 2.0, 2.5];
    let m = tenors.len() - 1;
    let model = build_sample_multicurve_model(
        tenors.clone(),
        0.030,
        0.036,
        vec![0.22; m],
        vec![0.24; m],
        0.02,
        FmmSvDynamics::HestonCir {
            v0: 1.0,
            kappa_v: 1.2,
            theta_v: 1.0,
            xi_v: 0.35,
        },
        -0.30,
        1.0,
    );

    // Next-reset index eta(t) = min { j >= 1 : T_j >= t }.
    assert_eq!(model.eta_index(0.0), 1);
    assert_eq!(model.eta_index(0.5), 1);
    assert_eq!(model.eta_index(1.0), 1);
    assert_eq!(model.eta_index(1.0001), 2);
    assert_eq!(model.eta_index(1.5), 2);
    assert_eq!(model.eta_index(2.2), 4);
    assert_eq!(model.eta_index(2.5), 4);

    // Decay functions gamma_k(t) and gamma_k^L(t).
    assert!((model.decay_gamma(1, 0.5) - 1.0).abs() < 1e-15);
    assert!((model.decay_gamma(1, 1.0) - 1.0).abs() < 1e-15);
    assert!((model.decay_gamma(1, 1.25) - 0.5).abs() < 1e-15);
    assert!((model.decay_gamma(1, 1.5) - 0.0).abs() < 1e-15);
    assert_eq!(model.ibor_decay_gamma(1, 0.99), 1.0);
    assert_eq!(model.ibor_decay_gamma(1, 1.0), 0.0);

    // Extended OIS ZCB discrete grid identities for j > m, j == m, j < m.
    let state_r = vec![0.028, 0.032, 0.037, 0.041];
    for obs in 0..=m {
        assert!((model.extended_ois_bond(&state_r, obs, obs).unwrap() - 1.0).abs() < 1e-15);
        let b_obs = model.ois_bank_account_at_node(&state_r, obs).unwrap();
        for mat in 0..=m {
            let p_om = model.extended_ois_bond(&state_r, obs, mat).unwrap();
            let p_mo = model.extended_ois_bond(&state_r, mat, obs).unwrap();
            assert!(
                (p_om * p_mo - 1.0).abs() < 1e-14,
                "reciprocal bond identity failed for ({obs}, {mat})"
            );
            if mat < obs {
                let b_mat = model.ois_bank_account_at_node(&state_r, mat).unwrap();
                assert!(
                    (p_om - b_obs / b_mat).abs() < 1e-14,
                    "extended bond P^d(T_m, T_j) == B_d(T_m)/B_d(T_j) failed"
                );
            }
        }
    }

    // Exact sub-step accrual decay moments for q = 1, 0.5, 2.0 (full period & fine sub-step).
    let (g1, g2, s) = accrual_decay_moments(1.0, 1.5, 1.0, 1.0, 1.5);
    assert!((g1 - 0.5).abs() < 1e-15);
    assert!((g2 - 1.0 / 3.0).abs() < 1e-15);
    assert!((s - (1.0_f64 / 12.0).sqrt()).abs() < 1e-15);

    for &q in &[0.5, 1.0, 2.0] {
        let (f1, f2, fs) = accrual_decay_moments(1.0, 2.0, q, 1.0, 2.0);
        assert!((f1 - 1.0 / (q + 1.0)).abs() < 1e-14);
        assert!((f2 - 1.0 / (2.0 * q + 1.0)).abs() < 1e-14);
        let expected_s = (1.0 / (2.0 * q + 1.0) - 1.0 / ((q + 1.0) * (q + 1.0))).sqrt();
        assert!((fs - expected_s).abs() < 1e-14);

        // Fine sub-step inside accrual: check cancellation-free bridge std > 0 and exact identity.
        let (s1, s2, ss) = accrual_decay_moments(1.0, 2.0, q, 1.20, 1.21);
        assert!(ss > 0.0 && ss.is_finite());
        assert!(((s2 - s1 * s1) - ss * ss).abs() < 1e-15);
    }

    // Basis spread & basis swap parity between analytical, Terminal MC, and Spot MC.
    for k in 0..m {
        let s_k = model.initial_basis_spread(k).unwrap();
        assert!(s_k > 0.005, "positive IBOR/OIS basis spread expected");
    }
    let fair_spread = model.fair_ois_ibor_basis_spread(0, m).unwrap();
    let basis_spec_fair = FmmBasisSwapSpec {
        start_idx: 0,
        end_idx: m,
        notional: 10_000.0,
        spread: fair_spread,
        receive_ibor: true,
        ois_rate_type: RfrRateType::BackwardLooking,
    };
    assert!(
        try_price_fmm_basis_swap(&model, &basis_spec_fair)
            .unwrap()
            .abs()
            < 1e-12
    );

    let basis_spec_off = FmmBasisSwapSpec {
        spread: fair_spread - 0.0020,
        ..basis_spec_fair
    };
    let analytic_pv = try_price_fmm_basis_swap(&model, &basis_spec_off).unwrap();
    for measure in [FmmMeasure::Terminal, FmmMeasure::Spot] {
        let cfg = FmmMcConfig {
            n_paths: 8_192,
            steps_per_year: 16,
            min_steps_per_period: 4,
            measure,
            seed: 101,
            ..FmmMcConfig::default()
        };
        let mc = try_price_fmm_basis_swap_mc(&model, &basis_spec_off, &cfg).unwrap();
        let diff = (mc.value - analytic_pv).abs();
        let tol = (4.0 * mc.std_error).max(0.15);
        assert!(
            diff <= tol,
            "basis swap MC ({measure:?}) mismatch: mc={}, analytic={}, se={}, diff={}",
            mc.value,
            analytic_pv,
            mc.std_error,
            diff
        );
    }
}

// ---------------------------------------------------------------------------
// 2. Martingale Tests under Terminal & Spot Measures (HestonCir & DisplacedSabr)
// ---------------------------------------------------------------------------

#[test]
fn martingale_diagnostics_terminal_and_spot_measures() {
    let tenors = vec![0.0, 0.5, 1.0, 1.5, 2.0];
    let m = tenors.len() - 1;
    let dynamics_cases = [
        (
            "HestonCir",
            FmmSvDynamics::HestonCir {
                v0: 1.0,
                kappa_v: 1.5,
                theta_v: 1.0,
                xi_v: 0.45,
            },
        ),
        ("DisplacedSabr", FmmSvDynamics::DisplacedSabr { nu: 0.35 }),
    ];

    for (label, dyn_cfg) in dynamics_cases {
        let model = build_sample_multicurve_model(
            tenors.clone(),
            0.032,
            0.039,
            vec![0.24, 0.25, 0.23, 0.22],
            vec![0.26, 0.27, 0.25, 0.24],
            0.025,
            dyn_cfg,
            -0.35,
            1.0,
        );
        for measure in [FmmMeasure::Terminal, FmmMeasure::Spot] {
            let cfg = FmmMcConfig {
                n_paths: 8_192,
                steps_per_year: 20,
                min_steps_per_period: 6,
                measure,
                seed: 2025,
                ..FmmMcConfig::default()
            };
            let diag = try_fmm_mc_martingale_diagnostics(&model, &cfg).unwrap();

            // 1. Discounted OIS ZCBs match P^d(0, T_k).
            for (node, &est) in diag.discounted_ois_zcbs.iter().enumerate() {
                let exact_df = model.initial_ois_df(node).unwrap();
                let tol = (4.0 * est.std_error).max(5e-5);
                assert!(
                    (est.value - exact_df).abs() <= tol,
                    "{label} {measure:?} ZCB node {node}: mc={}, exact={}, se={}",
                    est.value,
                    exact_df,
                    est.std_error
                );
            }

            // 2. Forward-looking OIS FRAs, in-arrears OIS swaplets, and multi-curve IBOR FRAs.
            for k in 0..m {
                let df_pay = model.initial_ois_df(k + 1).unwrap();
                let tau = model.tau(k);
                let exact_ois = tau * df_pay * model.initial_ois_forwards[k];
                let exact_ibor = tau * df_pay * model.initial_ibor_forwards[k];

                for (name, est, exact) in [
                    ("OIS fwd FRA", diag.ois_forward_fras[k], exact_ois),
                    ("OIS in-arrears", diag.ois_in_arrears_swaplets[k], exact_ois),
                    ("IBOR FRA", diag.ibor_fras[k], exact_ibor),
                ] {
                    let tol = (4.0 * est.std_error).max(2e-5);
                    assert!(
                        (est.value - exact).abs() <= tol,
                        "{label} {measure:?} period {k} {name}: mc={}, exact={}, se={}",
                        est.value,
                        exact,
                        est.std_error
                    );
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------
// 3. Exact Black76 Limit & Lyashenko-Mercurio Theorem
// ---------------------------------------------------------------------------

#[test]
fn black76_limit_and_lyashenko_mercurio_theorem() {
    let tenors = vec![0.5, 1.0, 1.5, 2.0, 2.5];
    let m = tenors.len() - 1;

    // Test exact shifted-Black76 limit for both HestonCir (xi_v = 0 & 1e-7) and DisplacedSabr (nu = 0 & 1e-7),
    // across positive AND negative strikes (via displacement).
    for (dyn_zero, dyn_tiny) in [
        (
            FmmSvDynamics::HestonCir {
                v0: 1.0,
                kappa_v: 1.2,
                theta_v: 1.0,
                xi_v: 0.0,
            },
            FmmSvDynamics::HestonCir {
                v0: 1.0,
                kappa_v: 1.2,
                theta_v: 1.0,
                xi_v: 1e-7,
            },
        ),
        (
            FmmSvDynamics::DisplacedSabr { nu: 0.0 },
            FmmSvDynamics::DisplacedSabr { nu: 1e-7 },
        ),
    ] {
        let model0 = build_sample_multicurve_model(
            tenors.clone(),
            0.015,
            0.020,
            vec![0.25; m],
            vec![0.28; m],
            0.03,
            dyn_zero,
            -0.3,
            1.0,
        );
        let model_tiny = build_sample_multicurve_model(
            tenors.clone(),
            0.015,
            0.020,
            vec![0.25; m],
            vec![0.28; m],
            0.03,
            dyn_tiny,
            -0.3,
            1.0,
        );

        for kind in [
            FmmCapletKind::Ois(RfrRateType::ForwardLooking),
            FmmCapletKind::Ois(RfrRateType::BackwardLooking),
            FmmCapletKind::Ibor,
        ] {
            for &strike in &[-0.005, 0.015, 0.035] {
                for &is_caplet in &[true, false] {
                    let spec = FmmCapletSpec {
                        period_idx: 2,
                        kind,
                        notional: 10_000.0,
                        strike,
                        is_caplet,
                    };
                    let p_black = try_price_fmm_caplet_black76_limit(&model0, &spec).unwrap();
                    let rep0 = try_price_fmm_caplet(&model0, &spec).unwrap();
                    let rep_tiny = try_price_fmm_caplet(&model_tiny, &spec).unwrap();
                    assert!(
                        (rep0.price - p_black).abs() < 1e-12,
                        "exact zero-vov Black76 limit mismatch: {} vs {}",
                        rep0.price,
                        p_black
                    );
                    assert!(
                        (rep_tiny.price - p_black).abs() < 1e-7 * (1.0 + p_black.abs()),
                        "tiny-vov Black76 continuity mismatch: {} vs {}",
                        rep_tiny.price,
                        p_black
                    );
                }
            }
        }
    }

    // In-arrears effective variance time exceeds forward-looking by tau_k / (2q + 1).
    for &q in &[0.5, 1.0, 2.0] {
        let model = build_sample_multicurve_model(
            tenors.clone(),
            0.03,
            0.035,
            vec![0.25; m],
            vec![0.25; m],
            0.02,
            FmmSvDynamics::HestonCir {
                v0: 1.0,
                kappa_v: 1.2,
                theta_v: 1.0,
                xi_v: 0.35,
            },
            -0.25,
            q,
        );
        let k = 1;
        let tau_k = model.tau(k);
        let fwd_rep = try_price_fmm_caplet(
            &model,
            &FmmCapletSpec {
                period_idx: k,
                kind: FmmCapletKind::Ois(RfrRateType::ForwardLooking),
                notional: 10_000.0,
                strike: model.initial_ois_forwards[k],
                is_caplet: true,
            },
        )
        .unwrap();
        let arr_rep = try_price_fmm_caplet(
            &model,
            &FmmCapletSpec {
                period_idx: k,
                kind: FmmCapletKind::Ois(RfrRateType::BackwardLooking),
                notional: 10_000.0,
                strike: model.initial_ois_forwards[k],
                is_caplet: true,
            },
        )
        .unwrap();
        let te_diff = arr_rep.effective_variance_time - fwd_rep.effective_variance_time;
        let expected_pickup = tau_k / (2.0 * q + 1.0);
        assert!((te_diff - expected_pickup).abs() < 1e-14);
        assert_eq!(
            arr_rep.effective_variance_time,
            rfr_effective_variance_time(tenors[k], tenors[k + 1], q, RfrRateType::BackwardLooking)
        );
        assert!(
            arr_rep.price > fwd_rep.price,
            "in-arrears caplet must strictly exceed forward-looking caplet"
        );
    }

    // Lyashenko-Mercurio Theorem: pre-start backward-looking RFR swaption === forward-looking OIS swaption.
    let model = build_sample_multicurve_model(
        tenors.clone(),
        0.03,
        0.036,
        vec![0.22, 0.24, 0.23, 0.21],
        vec![0.25, 0.26, 0.24, 0.23],
        0.02,
        FmmSvDynamics::HestonCir {
            v0: 1.0,
            kappa_v: 1.3,
            theta_v: 1.0,
            xi_v: 0.40,
        },
        -0.30,
        1.0,
    );
    let (par_ois, _) = model.ois_par_swap_rate_and_annuity(1, 4).unwrap();
    let sw_fwd = FmmSwaptionSpec {
        start_idx: 1,
        end_idx: 4,
        exercise_time: tenors[1],
        kind: FmmSwaptionKind::Ois(RfrRateType::ForwardLooking),
        notional: 10_000.0,
        strike: par_ois,
        is_payer: true,
    };
    let sw_bwd = FmmSwaptionSpec {
        kind: FmmSwaptionKind::Ois(RfrRateType::BackwardLooking),
        ..sw_fwd
    };
    let rep_fwd = try_price_fmm_swaption(&model, &sw_fwd).unwrap();
    let rep_bwd = try_price_fmm_swaption(&model, &sw_bwd).unwrap();
    assert!((rep_fwd.price - rep_bwd.price).abs() < 1e-15);

    // Verify Lyashenko-Mercurio theorem directly in Monte Carlo (standard T_a payoff vs realized in-arrears cashflows).
    let mc_cfg = FmmMcConfig {
        n_paths: 16_384,
        steps_per_year: 20,
        min_steps_per_period: 6,
        measure: FmmMeasure::Terminal,
        seed: 777,
        ..FmmMcConfig::default()
    };
    let mc_std = try_price_fmm_swaptions_mc(&model, &[sw_fwd, sw_bwd], &mc_cfg).unwrap();
    assert!((mc_std[0].value - mc_std[1].value).abs() < 1e-15);
    let mc_realized =
        try_price_fmm_swaption_realized_in_arrears_mc(&model, &sw_bwd, &mc_cfg).unwrap();
    let combined_se = (mc_std[0].std_error.powi(2) + mc_realized.std_error.powi(2)).sqrt();
    assert!(
        (mc_std[0].value - mc_realized.value).abs() <= 3.5 * combined_se,
        "MC Lyashenko-Mercurio realized in-arrears mismatch: std={}, realized={}, se={}",
        mc_std[0].value,
        mc_realized.value,
        combined_se
    );

    // 1-period swaption must match forward-looking caplet to machine precision for both OIS and IBOR.
    for (cap_kind, sw_kind) in [
        (
            FmmCapletKind::Ois(RfrRateType::ForwardLooking),
            FmmSwaptionKind::Ois(RfrRateType::ForwardLooking),
        ),
        (FmmCapletKind::Ibor, FmmSwaptionKind::Ibor),
    ] {
        let cap_rep = try_price_fmm_caplet(
            &model,
            &FmmCapletSpec {
                period_idx: 2,
                kind: cap_kind,
                notional: 10_000.0,
                strike: 0.032,
                is_caplet: true,
            },
        )
        .unwrap();
        let sw_rep = try_price_fmm_swaption(
            &model,
            &FmmSwaptionSpec {
                start_idx: 2,
                end_idx: 3,
                exercise_time: tenors[2],
                kind: sw_kind,
                notional: 10_000.0,
                strike: 0.032,
                is_payer: true,
            },
        )
        .unwrap();
        assert!(
            (cap_rep.price - sw_rep.price).abs() < 1e-12,
            "1-period {sw_kind:?} swaption vs caplet mismatch: {} vs {}",
            sw_rep.price,
            cap_rep.price
        );
    }
}

// ---------------------------------------------------------------------------
// 4. Fourier / Willems vs MC Parity (Caplets & Swaptions, HestonCir & SABR, Neg Strikes)
// ---------------------------------------------------------------------------

#[test]
fn fourier_and_willems_vs_mc_parity_caplets_and_swaptions() {
    let tenors = vec![0.0, 0.5, 1.0, 1.5, 2.0, 2.5];
    let m = tenors.len() - 1;

    for (label, dyn_cfg) in [
        (
            "HestonCir",
            FmmSvDynamics::HestonCir {
                v0: 1.0,
                kappa_v: 1.4,
                theta_v: 1.0,
                xi_v: 0.45,
            },
        ),
        ("DisplacedSabr", FmmSvDynamics::DisplacedSabr { nu: 0.35 }),
    ] {
        // Use modest positive rates + displacement 0.04 so negative strikes (-0.005) are well inside support.
        let model = build_sample_multicurve_model(
            tenors.clone(),
            0.015,
            0.022,
            vec![0.24, 0.25, 0.24, 0.23, 0.22],
            vec![0.26, 0.27, 0.26, 0.25, 0.24],
            0.04,
            dyn_cfg,
            -0.30,
            1.0,
        );

        let caplet_specs = vec![
            // Currently accruing period 0 ([0, 0.5]) in-arrears caplet!
            FmmCapletSpec {
                period_idx: 0,
                kind: FmmCapletKind::Ois(RfrRateType::BackwardLooking),
                notional: 10_000.0,
                strike: model.initial_ois_forwards[0],
                is_caplet: true,
            },
            // Period 2 ([1.0, 1.5]) forward-looking OIS ATM caplet
            FmmCapletSpec {
                period_idx: 2,
                kind: FmmCapletKind::Ois(RfrRateType::ForwardLooking),
                notional: 10_000.0,
                strike: model.initial_ois_forwards[2],
                is_caplet: true,
            },
            // Period 2 ([1.0, 1.5]) in-arrears OIS ATM caplet & OTM negative-strike floorlet
            FmmCapletSpec {
                period_idx: 2,
                kind: FmmCapletKind::Ois(RfrRateType::BackwardLooking),
                notional: 10_000.0,
                strike: model.initial_ois_forwards[2],
                is_caplet: true,
            },
            FmmCapletSpec {
                period_idx: 2,
                kind: FmmCapletKind::Ois(RfrRateType::BackwardLooking),
                notional: 10_000.0,
                strike: -0.005,
                is_caplet: false,
            },
            // Period 3 ([1.5, 2.0]) multi-curve IBOR ATM caplet & OTM negative-strike floorlet
            FmmCapletSpec {
                period_idx: 3,
                kind: FmmCapletKind::Ibor,
                notional: 10_000.0,
                strike: model.initial_ibor_forwards[3],
                is_caplet: true,
            },
            FmmCapletSpec {
                period_idx: 3,
                kind: FmmCapletKind::Ibor,
                notional: 10_000.0,
                strike: -0.005,
                is_caplet: false,
            },
        ];

        let cfg_term = FmmMcConfig {
            n_paths: 16_384,
            steps_per_year: 24,
            min_steps_per_period: 6,
            measure: FmmMeasure::Terminal,
            seed: 4242,
            ..FmmMcConfig::default()
        };
        let cfg_spot = FmmMcConfig {
            measure: FmmMeasure::Spot,
            ..cfg_term
        };

        let mc_term = try_price_fmm_caplets_mc(&model, &caplet_specs, &cfg_term).unwrap();
        let mc_spot = try_price_fmm_caplets_mc(&model, &caplet_specs, &cfg_spot).unwrap();

        for (idx, spec) in caplet_specs.iter().enumerate() {
            let analytic = try_price_fmm_caplet(&model, spec).unwrap().price;
            // Verify Terminal vs Spot measure invariance.
            let se_pair = (mc_term[idx].std_error.powi(2) + mc_spot[idx].std_error.powi(2)).sqrt();
            assert!(
                (mc_term[idx].value - mc_spot[idx].value).abs() <= (4.0 * se_pair).max(0.20),
                "{label} caplet {idx} Terminal vs Spot mismatch: term={}, spot={}, se={}",
                mc_term[idx].value,
                mc_spot[idx].value,
                se_pair
            );
            // Verify Analytical (Fourier / Willems) vs MC parity.
            let tol = (4.0 * mc_term[idx].std_error).max(0.015 * analytic + 0.15);
            assert!(
                (analytic - mc_term[idx].value).abs() <= tol,
                "{label} caplet {idx} ({:?}) analytical vs MC mismatch: analytic={}, mc={}, se={}",
                spec.kind,
                analytic,
                mc_term[idx].value,
                mc_term[idx].std_error
            );
            // Put-call parity exactness for analytical caplet/floorlet.
            let opposite = FmmCapletSpec {
                is_caplet: !spec.is_caplet,
                ..*spec
            };
            let opp_price = try_price_fmm_caplet(&model, &opposite).unwrap().price;
            let df = model.initial_ois_df(spec.period_idx + 1).unwrap();
            let fwd = match spec.kind {
                FmmCapletKind::Ois(_) => model.initial_ois_forwards[spec.period_idx],
                FmmCapletKind::Ibor => model.initial_ibor_forwards[spec.period_idx],
            };
            let lhs = if spec.is_caplet {
                analytic - opp_price
            } else {
                opp_price - analytic
            };
            let rhs = spec.notional * model.tau(spec.period_idx) * df * (fwd - spec.strike);
            assert!(
                (lhs - rhs).abs() < 1e-11,
                "{label} caplet {idx} put-call parity failed: {lhs} vs {rhs}"
            );
        }

        // Swaptions: OIS RFR and Multi-Curve IBOR/OIS (verifying non-zero OIS annuity sensitivity!).
        let (par_ois, _) = model.ois_par_swap_rate_and_annuity(2, m).unwrap();
        let (par_ibor, _) = model.ibor_par_swap_rate_and_annuity(2, m).unwrap();
        let ibor_proj =
            try_project_fmm_swaption(&model, 2, m, tenors[2], FmmSwaptionKind::Ibor).unwrap();
        assert!(
            ibor_proj
                .ois_jacobian_weights
                .iter()
                .any(|w| w.abs() > 1e-6),
            "multi-curve IBOR swaption must have non-zero OIS annuity Jacobian sensitivity on sloped curve"
        );

        let swaption_specs = vec![
            FmmSwaptionSpec {
                start_idx: 2,
                end_idx: m,
                exercise_time: tenors[2],
                kind: FmmSwaptionKind::Ois(RfrRateType::BackwardLooking),
                notional: 10_000.0,
                strike: par_ois,
                is_payer: true,
            },
            FmmSwaptionSpec {
                start_idx: 2,
                end_idx: m,
                exercise_time: tenors[2],
                kind: FmmSwaptionKind::Ois(RfrRateType::BackwardLooking),
                notional: 10_000.0,
                strike: -0.003,
                is_payer: false,
            },
            FmmSwaptionSpec {
                start_idx: 2,
                end_idx: m,
                exercise_time: tenors[2],
                kind: FmmSwaptionKind::Ibor,
                notional: 10_000.0,
                strike: par_ibor,
                is_payer: true,
            },
        ];

        let sw_mc_term = try_price_fmm_swaptions_mc(&model, &swaption_specs, &cfg_term).unwrap();
        let sw_mc_spot = try_price_fmm_swaptions_mc(&model, &swaption_specs, &cfg_spot).unwrap();
        for (idx, spec) in swaption_specs.iter().enumerate() {
            let analytic = try_price_fmm_swaption(&model, spec).unwrap().price;
            let se_pair =
                (sw_mc_term[idx].std_error.powi(2) + sw_mc_spot[idx].std_error.powi(2)).sqrt();
            assert!(
                (sw_mc_term[idx].value - sw_mc_spot[idx].value).abs() <= (4.0 * se_pair).max(0.35),
                "{label} swaption {idx} Terminal vs Spot mismatch: term={}, spot={}",
                sw_mc_term[idx].value,
                sw_mc_spot[idx].value
            );
            let tol = (4.0 * sw_mc_term[idx].std_error).max(0.02 * analytic + 0.30);
            assert!(
                (analytic - sw_mc_term[idx].value).abs() <= tol,
                "{label} swaption {idx} ({:?}) analytical vs MC mismatch: analytic={}, mc={}, se={}",
                spec.kind,
                analytic,
                sw_mc_term[idx].value,
                sw_mc_term[idx].std_error
            );
        }
    }
}

// ---------------------------------------------------------------------------
// 5. Calibration Recovery & <T: Real> AD (Dual, Dual2, TapeVar) vs Finite Diff
// ---------------------------------------------------------------------------

#[test]
fn pricer_and_smooth_qe_mc_ad_vs_central_finite_difference() {
    let tenors = vec![0.5, 1.0, 1.5, 2.0];
    let m = tenors.len() - 1;

    // 5a. Analytical HestonCir caplet & IBOR swaption: Dual & TapeVar vs central FD (including xi_v, rho_v, vol, rate).
    let eval_heston_caplet = |r0: f64, vol: f64, xi: f64, rho: f64| -> f64 {
        let mdl = build_sample_multicurve_model(
            tenors.clone(),
            r0,
            r0 + 0.005,
            vec![vol; m],
            vec![vol + 0.02; m],
            0.02,
            FmmSvDynamics::HestonCir {
                v0: 1.0,
                kappa_v: 1.4,
                theta_v: 1.0,
                xi_v: xi,
            },
            rho,
            1.0,
        );
        try_price_fmm_caplet(
            &mdl,
            &FmmCapletSpec {
                period_idx: 1,
                kind: FmmCapletKind::Ois(RfrRateType::BackwardLooking),
                notional: 10_000.0,
                strike: 0.028,
                is_caplet: true,
            },
        )
        .unwrap()
        .price
    };

    let (r0, vol0, xi0, rho0) = (0.030, 0.24, 0.42, -0.32);
    let dual_mdl = build_sample_multicurve_model(
        tenors.clone(),
        Dual::<4>::variable(r0, 0),
        Dual::<4>::variable(r0, 0) + 0.005,
        vec![Dual::<4>::variable(vol0, 1); m],
        vec![Dual::<4>::variable(vol0, 1) + 0.02; m],
        Dual::<4>::from_value(0.02),
        FmmSvDynamics::HestonCir {
            v0: Dual::from_value(1.0),
            kappa_v: Dual::from_value(1.4),
            theta_v: Dual::from_value(1.0),
            xi_v: Dual::<4>::variable(xi0, 2),
        },
        Dual::<4>::variable(rho0, 3),
        1.0,
    );
    let dual_p = try_price_fmm_caplet(
        &dual_mdl,
        &FmmCapletSpec {
            period_idx: 1,
            kind: FmmCapletKind::Ois(RfrRateType::BackwardLooking),
            notional: Dual::from_value(10_000.0),
            strike: Dual::from_value(0.028),
            is_caplet: true,
        },
    )
    .unwrap()
    .price;

    let eps = 1e-6;
    let fd = [
        (eval_heston_caplet(r0 + eps, vol0, xi0, rho0)
            - eval_heston_caplet(r0 - eps, vol0, xi0, rho0))
            / (2.0 * eps),
        (eval_heston_caplet(r0, vol0 + eps, xi0, rho0)
            - eval_heston_caplet(r0, vol0 - eps, xi0, rho0))
            / (2.0 * eps),
        (eval_heston_caplet(r0, vol0, xi0 + eps, rho0)
            - eval_heston_caplet(r0, vol0, xi0 - eps, rho0))
            / (2.0 * eps),
        (eval_heston_caplet(r0, vol0, xi0, rho0 + eps)
            - eval_heston_caplet(r0, vol0, xi0, rho0 - eps))
            / (2.0 * eps),
    ];
    for i in 0..4 {
        let rel = (dual_p.d[i] - fd[i]).abs() / fd[i].abs().max(1.0);
        assert!(
            rel < 1e-6,
            "HestonCir caplet Dual deriv[{i}] mismatch: ad={}, fd={}",
            dual_p.d[i],
            fd[i]
        );
    }

    // Reverse-mode TapeVar check for the same pricer.
    {
        let guard = TapeScope::guard();
        let vr = TapeScope::with_active(|t| t.input(r0));
        let vv = TapeScope::with_active(|t| t.input(vol0));
        let vx = TapeScope::with_active(|t| t.input(xi0));
        let vrho = TapeScope::with_active(|t| t.input(rho0));
        let t_mdl = build_sample_multicurve_model(
            tenors.clone(),
            vr,
            vr + 0.005,
            vec![vv; m],
            vec![vv + 0.02; m],
            TapeVar::from_f64(0.02),
            FmmSvDynamics::HestonCir {
                v0: TapeVar::from_f64(1.0),
                kappa_v: TapeVar::from_f64(1.4),
                theta_v: TapeVar::from_f64(1.0),
                xi_v: vx,
            },
            vrho,
            1.0,
        );
        let p = try_price_fmm_caplet(
            &t_mdl,
            &FmmCapletSpec {
                period_idx: 1,
                kind: FmmCapletKind::Ois(RfrRateType::BackwardLooking),
                notional: TapeVar::from_f64(10_000.0),
                strike: TapeVar::from_f64(0.028),
                is_caplet: true,
            },
        )
        .unwrap()
        .price;
        let grad = TapeScope::gradient_from(p);
        let tape_d = [
            grad.gradient(vr),
            grad.gradient(vv),
            grad.gradient(vx),
            grad.gradient(vrho),
        ];
        for i in 0..4 {
            assert!(
                (tape_d[i] - dual_p.d[i]).abs() < 1e-10 * (1.0 + dual_p.d[i].abs()),
                "TapeVar vs Dual mismatch[{i}]: tape={}, dual={}",
                tape_d[i],
                dual_p.d[i]
            );
        }
        let mut tape: ArenaTape = guard.stop().unwrap();
        tape.clear();
    }

    // 5b. Dual2 second-order check on DisplacedSabr in-arrears caplet & IBOR swaption.
    let d2_mdl = build_sample_multicurve_model(
        tenors.clone(),
        Dual2::<2>::from_value(0.030),
        Dual2::<2>::from_value(0.036),
        vec![Dual2::<2>::variable(0.24, 0); m],
        vec![Dual2::<2>::variable(0.24, 0) + 0.02; m],
        Dual2::<2>::from_value(0.02),
        FmmSvDynamics::DisplacedSabr {
            nu: Dual2::<2>::variable(0.35, 1),
        },
        Dual2::<2>::from_value(-0.28),
        1.0,
    );
    let sw_d2 = try_price_fmm_swaption(
        &d2_mdl,
        &FmmSwaptionSpec {
            start_idx: 1,
            end_idx: m,
            exercise_time: tenors[1],
            kind: FmmSwaptionKind::Ibor,
            notional: Dual2::from_value(10_000.0),
            strike: Dual2::from_value(0.042),
            is_payer: true,
        },
    )
    .unwrap()
    .price;
    let eval_sabr_sw = |v: f64, nu: f64| -> f64 {
        let mdl = build_sample_multicurve_model(
            tenors.clone(),
            0.030,
            0.036,
            vec![v; m],
            vec![v + 0.02; m],
            0.02,
            FmmSvDynamics::DisplacedSabr { nu },
            -0.28,
            1.0,
        );
        try_price_fmm_swaption(
            &mdl,
            &FmmSwaptionSpec {
                start_idx: 1,
                end_idx: m,
                exercise_time: tenors[1],
                kind: FmmSwaptionKind::Ibor,
                notional: 10_000.0,
                strike: 0.042,
                is_payer: true,
            },
        )
        .unwrap()
        .price
    };
    let h = 1e-4;
    let d2_vol = (eval_sabr_sw(0.24 + h, 0.35) - 2.0 * eval_sabr_sw(0.24, 0.35)
        + eval_sabr_sw(0.24 - h, 0.35))
        / (h * h);
    let d2_mix = (eval_sabr_sw(0.24 + h, 0.35 + h)
        - eval_sabr_sw(0.24 + h, 0.35 - h)
        - eval_sabr_sw(0.24 - h, 0.35 + h)
        + eval_sabr_sw(0.24 - h, 0.35 - h))
        / (4.0 * h * h);
    assert!((sw_d2.d2[0][0] - d2_vol).abs() / d2_vol.abs().max(1.0) < 1e-4);
    assert!((sw_d2.d2[0][1] - d2_mix).abs() / d2_mix.abs().max(1.0) < 1e-4);

    // 5c. Smooth C^2 Andersen QE MC pathwise AD across the psi_c = 1.5 threshold!
    // Choose small v0 = 0.05 and large xi_v = 1.6 so psi crosses [1.25, 1.75] on many steps.
    let mc_cfg = FmmMcConfig {
        n_paths: 128,
        steps_per_year: 8,
        min_steps_per_period: 2,
        measure: FmmMeasure::Spot,
        seed: 99,
        psi_critical: 1.5,
        psi_blend_half_width: 0.25,
    };
    let eval_mc_smooth = |v0: f64, xi_v: f64, vol: f64| -> f64 {
        let mdl = build_sample_multicurve_model(
            vec![0.5, 1.0, 1.5],
            0.03,
            0.035,
            vec![vol; 2],
            vec![vol; 2],
            0.02,
            FmmSvDynamics::HestonCir {
                v0,
                kappa_v: 1.0,
                theta_v: 0.35,
                xi_v,
            },
            -0.30,
            1.0,
        );
        // Use in-the-money strike (-0.01) so payoff is smooth on every path and tests QE smoothness directly.
        try_price_fmm_caplets_mc(
            &mdl,
            &[FmmCapletSpec {
                period_idx: 1,
                kind: FmmCapletKind::Ois(RfrRateType::BackwardLooking),
                notional: 10_000.0,
                strike: -0.01,
                is_caplet: true,
            }],
            &mc_cfg,
        )
        .unwrap()[0]
            .value
    };
    let (v0_mc, xi_mc, vol_mc) = (0.05, 1.60, 0.22);
    let mc_dual_mdl = build_sample_multicurve_model(
        vec![0.5, 1.0, 1.5],
        Dual::<3>::from_value(0.03),
        Dual::<3>::from_value(0.035),
        vec![Dual::<3>::variable(vol_mc, 2); 2],
        vec![Dual::<3>::variable(vol_mc, 2); 2],
        Dual::<3>::from_value(0.02),
        FmmSvDynamics::HestonCir {
            v0: Dual::<3>::variable(v0_mc, 0),
            kappa_v: Dual::from_value(1.0),
            theta_v: Dual::from_value(0.35),
            xi_v: Dual::<3>::variable(xi_mc, 1),
        },
        Dual::from_value(-0.30),
        1.0,
    );
    let mc_dual = try_price_fmm_caplets_mc(
        &mc_dual_mdl,
        &[FmmCapletSpec {
            period_idx: 1,
            kind: FmmCapletKind::Ois(RfrRateType::BackwardLooking),
            notional: Dual::from_value(10_000.0),
            strike: Dual::from_value(-0.01),
            is_caplet: true,
        }],
        &mc_cfg,
    )
    .unwrap()[0]
        .value;
    let h_mc = 1e-6;
    let fd_mc = [
        (eval_mc_smooth(v0_mc + h_mc, xi_mc, vol_mc) - eval_mc_smooth(v0_mc - h_mc, xi_mc, vol_mc))
            / (2.0 * h_mc),
        (eval_mc_smooth(v0_mc, xi_mc + h_mc, vol_mc) - eval_mc_smooth(v0_mc, xi_mc - h_mc, vol_mc))
            / (2.0 * h_mc),
        (eval_mc_smooth(v0_mc, xi_mc, vol_mc + h_mc) - eval_mc_smooth(v0_mc, xi_mc, vol_mc - h_mc))
            / (2.0 * h_mc),
    ];
    for i in 0..3 {
        assert!(
            (mc_dual.d[i] - fd_mc[i]).abs() <= 1e-5 * (1.0 + fd_mc[i].abs()),
            "Smooth QE MC Dual deriv[{i}] vs FD mismatch: ad={}, fd={}",
            mc_dual.d[i],
            fd_mc[i]
        );
    }
}

#[test]
fn calibration_recovery_and_ift_ad_sensitivity_parity() {
    let tenors = vec![0.5, 1.0, 1.5, 2.0];
    let m = tenors.len() - 1;

    // --- 1. HestonCir mixed smile calibration (OIS fwd/in-arrears caplets + IBOR caplets + OIS swaption) ---
    let true_ois_vols = vec![0.21, 0.25, 0.23];
    let true_ibor_vols = vec![0.24, 0.27, 0.26];
    let true_xi = 0.48;
    let true_rho = -0.34;
    let true_model = build_sample_multicurve_model(
        tenors.clone(),
        0.028,
        0.034,
        true_ois_vols.clone(),
        true_ibor_vols.clone(),
        0.02,
        FmmSvDynamics::HestonCir {
            v0: 1.0,
            kappa_v: 1.3,
            theta_v: 1.0,
            xi_v: true_xi,
        },
        true_rho,
        1.0,
    );

    let mut quotes_f64 = Vec::new();
    for k in 0..m {
        let f_ois = true_model.initial_ois_forwards[k];
        for &offset in &[-0.010, 0.0, 0.012] {
            let strike = f_ois + offset;
            let rate_type = if k % 2 == 0 {
                RfrRateType::BackwardLooking
            } else {
                RfrRateType::ForwardLooking
            };
            let is_caplet = offset >= 0.0;
            let p = try_price_fmm_caplet(
                &true_model,
                &FmmCapletSpec {
                    period_idx: k,
                    kind: FmmCapletKind::Ois(rate_type),
                    notional: 10_000.0,
                    strike,
                    is_caplet,
                },
            )
            .unwrap()
            .price;
            quotes_f64.push(FmmCalibrationQuote {
                instrument: FmmCalibrationInstrument::OisCaplet {
                    period_idx: k,
                    rate_type,
                    is_caplet,
                },
                notional: 10_000.0,
                strike,
                market_price: p,
                weight: 1.0,
            });
        }
        let f_ibor = true_model.initial_ibor_forwards[k];
        let p_ib = try_price_fmm_caplet(
            &true_model,
            &FmmCapletSpec {
                period_idx: k,
                kind: FmmCapletKind::Ibor,
                notional: 10_000.0,
                strike: f_ibor,
                is_caplet: true,
            },
        )
        .unwrap()
        .price;
        quotes_f64.push(FmmCalibrationQuote {
            instrument: FmmCalibrationInstrument::IborCaplet {
                period_idx: k,
                is_caplet: true,
            },
            notional: 10_000.0,
            strike: f_ibor,
            market_price: p_ib,
            weight: 1.0,
        });
    }
    let (par_ois, _) = true_model.ois_par_swap_rate_and_annuity(0, m).unwrap();
    let sw_p = try_price_fmm_swaption(
        &true_model,
        &FmmSwaptionSpec {
            start_idx: 0,
            end_idx: m,
            exercise_time: tenors[0],
            kind: FmmSwaptionKind::Ois(RfrRateType::BackwardLooking),
            notional: 10_000.0,
            strike: par_ois,
            is_payer: true,
        },
    )
    .unwrap()
    .price;
    quotes_f64.push(FmmCalibrationQuote {
        instrument: FmmCalibrationInstrument::OisSwaption {
            start_idx: 0,
            end_idx: m,
            exercise_time: tenors[0],
            rate_type: RfrRateType::BackwardLooking,
            is_payer: true,
        },
        notional: 10_000.0,
        strike: par_ois,
        market_price: sw_p,
        weight: 1.0,
    });

    let init_guess = build_sample_multicurve_model(
        tenors.clone(),
        0.028,
        0.034,
        vec![0.18; m],
        vec![0.20; m],
        0.02,
        FmmSvDynamics::HestonCir {
            v0: 1.0,
            kappa_v: 1.3,
            theta_v: 1.0,
            xi_v: 0.30,
        },
        -0.15,
        1.0,
    );
    let calib_cfg = FmmCalibrationConfig::ois_and_ibor_with_sv(m);
    let cal = try_calibrate_fmm_rfr_sv(&init_guess, &quotes_f64, &calib_cfg).unwrap();
    assert!(
        cal.rmse < 1e-8,
        "HestonCir calibration RMSE too large: {}",
        cal.rmse
    );
    for k in 0..m {
        assert!((cal.model.ois_vols[k] - true_ois_vols[k]).abs() < 1e-6);
        assert!((cal.model.ibor_vols[k] - true_ibor_vols[k]).abs() < 1e-6);
    }
    match cal.model.dynamics {
        FmmSvDynamics::HestonCir { xi_v, .. } => assert!((xi_v - true_xi).abs() < 1e-5),
        _ => panic!("expected HestonCir"),
    }
    assert!((cal.model.corr_rv(0) - true_rho).abs() < 1e-5);

    // --- 2. Overdetermined IFT sensitivity check (Dual, TapeVar, & IftSystemSensitivity vs FD) ---
    // Perturb two market quotes slightly so the fit has a genuine non-zero residual (testing full H_opt!).
    let mut noisy_quotes = quotes_f64.clone();
    noisy_quotes[0].market_price += 0.08;
    noisy_quotes[4].market_price -= 0.06;

    let cal_noisy = try_calibrate_fmm_rfr_sv(&init_guess, &noisy_quotes, &calib_cfg).unwrap();
    let dtheta_dq = cal_noisy.sensitivity.jacobian_dtheta_dq();

    // Test IFT lift in Dual<2> wrt market prices of quote 0 and quote 4, and compare vs central FD & IftSystemSensitivity.
    let init_dual = build_sample_multicurve_model(
        tenors.clone(),
        Dual::<2>::from_value(0.028),
        Dual::<2>::from_value(0.034),
        vec![Dual::from_value(0.18); m],
        vec![Dual::from_value(0.20); m],
        Dual::from_value(0.02),
        FmmSvDynamics::HestonCir {
            v0: Dual::from_value(1.0),
            kappa_v: Dual::from_value(1.3),
            theta_v: Dual::from_value(1.0),
            xi_v: Dual::from_value(0.30),
        },
        Dual::from_value(-0.15),
        1.0,
    );
    let quotes_dual: Vec<FmmCalibrationQuote<Dual<2>>> = noisy_quotes
        .iter()
        .enumerate()
        .map(|(i, q)| FmmCalibrationQuote {
            instrument: q.instrument,
            notional: Dual::from_value(q.notional),
            strike: Dual::from_value(q.strike),
            market_price: if i == 0 {
                Dual::<2>::variable(q.market_price, 0)
            } else if i == 4 {
                Dual::<2>::variable(q.market_price, 1)
            } else {
                Dual::from_value(q.market_price)
            },
            weight: q.weight,
        })
        .collect();
    let cal_dual = try_calibrate_fmm_rfr_sv(&init_dual, &quotes_dual, &calib_cfg).unwrap();

    let bump = 1e-4;
    let mut q_p = noisy_quotes.clone();
    let mut q_m = noisy_quotes.clone();
    q_p[0].market_price += bump;
    q_m[0].market_price -= bump;
    let c_p = try_calibrate_fmm_rfr_sv(&init_guess, &q_p, &calib_cfg).unwrap();
    let c_m = try_calibrate_fmm_rfr_sv(&init_guess, &q_m, &calib_cfg).unwrap();

    let fd_vol0 = (c_p.model.ois_vols[0] - c_m.model.ois_vols[0]) / (2.0 * bump);
    let fd_xi = match (c_p.model.dynamics, c_m.model.dynamics) {
        (FmmSvDynamics::HestonCir { xi_v: xp, .. }, FmmSvDynamics::HestonCir { xi_v: xm, .. }) => {
            (xp - xm) / (2.0 * bump)
        }
        _ => unreachable!(),
    };
    let fd_rho = (c_p.model.corr_rv(0) - c_m.model.corr_rv(0)) / (2.0 * bump);

    let ad_vol0 = cal_dual.model.ois_vols[0].d[0];
    let ad_xi = match cal_dual.model.dynamics {
        FmmSvDynamics::HestonCir { xi_v, .. } => xi_v.d[0],
        _ => unreachable!(),
    };
    let ad_rho = cal_dual.model.corr_rv(0).d[0];

    assert!((ad_vol0 - fd_vol0).abs() <= 1e-4 * (1.0 + fd_vol0.abs()));
    assert!((ad_xi - fd_xi).abs() <= 1e-4 * (1.0 + fd_xi.abs()));
    assert!((ad_rho - fd_rho).abs() <= 1e-4 * (1.0 + fd_rho.abs()));

    // Check IftSystemSensitivity matrix matches Dual tangents directly.
    let vov_row = 2 * m;
    let rho_row = 2 * m + 1;
    assert!((dtheta_dq[(0, 0)] - ad_vol0).abs() < 1e-8);
    assert!((dtheta_dq[(vov_row, 0)] - ad_xi).abs() < 1e-8);
    assert!((dtheta_dq[(rho_row, 0)] - ad_rho).abs() < 1e-8);

    // Reverse-mode TapeVar IFT lift check!
    {
        let guard = TapeScope::guard();
        let init_tape = build_sample_multicurve_model(
            tenors.clone(),
            TapeVar::from_f64(0.028),
            TapeVar::from_f64(0.034),
            vec![TapeVar::from_f64(0.18); m],
            vec![TapeVar::from_f64(0.20); m],
            TapeVar::from_f64(0.02),
            FmmSvDynamics::HestonCir {
                v0: TapeVar::from_f64(1.0),
                kappa_v: TapeVar::from_f64(1.3),
                theta_v: TapeVar::from_f64(1.0),
                xi_v: TapeVar::from_f64(0.30),
            },
            TapeVar::from_f64(-0.15),
            1.0,
        );
        let q0_var = TapeScope::with_active(|t| t.input(noisy_quotes[0].market_price));
        let q4_var = TapeScope::with_active(|t| t.input(noisy_quotes[4].market_price));
        let quotes_tape: Vec<FmmCalibrationQuote<TapeVar>> = noisy_quotes
            .iter()
            .enumerate()
            .map(|(i, q)| FmmCalibrationQuote {
                instrument: q.instrument,
                notional: TapeVar::from_f64(q.notional),
                strike: TapeVar::from_f64(q.strike),
                market_price: if i == 0 {
                    q0_var
                } else if i == 4 {
                    q4_var
                } else {
                    TapeVar::from_f64(q.market_price)
                },
                weight: q.weight,
            })
            .collect();
        let cal_tape = try_calibrate_fmm_rfr_sv(&init_tape, &quotes_tape, &calib_cfg).unwrap();
        let xi_tape = match cal_tape.model.dynamics {
            FmmSvDynamics::HestonCir { xi_v, .. } => xi_v,
            _ => unreachable!(),
        };
        let grad = TapeScope::gradient_from(xi_tape);
        assert!((grad.gradient(q0_var) - ad_xi).abs() < 1e-8);
        assert!((grad.gradient(q4_var) - dtheta_dq[(vov_row, 4)]).abs() < 1e-8);
        let mut tape: ArenaTape = guard.stop().unwrap();
        tape.clear();
    }

    // --- 3. DisplacedSabr smile calibration recovery ---
    let true_sabr = build_sample_multicurve_model(
        tenors.clone(),
        0.028,
        0.033,
        vec![0.20, 0.24, 0.22],
        vec![0.22, 0.25, 0.23],
        0.025,
        FmmSvDynamics::DisplacedSabr { nu: 0.38 },
        -0.27,
        1.0,
    );
    let mut sabr_quotes = Vec::new();
    for k in 0..m {
        let f = true_sabr.initial_ois_forwards[k];
        for &off in &[-0.010, 0.0, 0.012] {
            let strike = f + off;
            let p = try_price_fmm_caplet(
                &true_sabr,
                &FmmCapletSpec {
                    period_idx: k,
                    kind: FmmCapletKind::Ois(RfrRateType::BackwardLooking),
                    notional: 10_000.0,
                    strike,
                    is_caplet: off >= 0.0,
                },
            )
            .unwrap()
            .price;
            sabr_quotes.push(FmmCalibrationQuote {
                instrument: FmmCalibrationInstrument::OisCaplet {
                    period_idx: k,
                    rate_type: RfrRateType::BackwardLooking,
                    is_caplet: off >= 0.0,
                },
                notional: 10_000.0,
                strike,
                market_price: p,
                weight: 1.0,
            });
        }
    }
    let init_sabr = build_sample_multicurve_model(
        tenors,
        0.028,
        0.033,
        vec![0.16; m],
        vec![0.22, 0.25, 0.23],
        0.025,
        FmmSvDynamics::DisplacedSabr { nu: 0.20 },
        -0.10,
        1.0,
    );
    let sabr_cal = try_calibrate_fmm_rfr_sv(
        &init_sabr,
        &sabr_quotes,
        &FmmCalibrationConfig::all_ois_and_sv(m),
    )
    .unwrap();
    assert!(sabr_cal.rmse < 1e-8);
    for k in 0..m {
        assert!((sabr_cal.model.ois_vols[k] - true_sabr.ois_vols[k]).abs() < 1e-6);
    }
    match sabr_cal.model.dynamics {
        FmmSvDynamics::DisplacedSabr { nu } => assert!((nu - 0.38).abs() < 1e-5),
        _ => panic!("expected DisplacedSabr"),
    }
    assert!((sabr_cal.model.corr_rv(0) - (-0.27)).abs() < 1e-5);
}

// ---------------------------------------------------------------------------
// 6. Invalid Input, Non-PSD Correlation, NaN Rejection & Tape Rollback Cleanliness
// ---------------------------------------------------------------------------

#[test]
fn invalid_inputs_non_psd_nan_rejection_and_tape_rollback() {
    let tenors = vec![0.5, 1.0, 1.5];
    let m = tenors.len() - 1;
    let dim = 2 * m + 1;

    // 1. Non-PSD correlation matrix rejected (rho_12 = rho_13 = 0.9, rho_23 = -0.9 => min eig < 0).
    let mut bad_corr = vec![0.0; dim * dim];
    for i in 0..dim {
        bad_corr[i * dim + i] = 1.0;
    }
    bad_corr[1] = 0.9;
    bad_corr[dim] = 0.9;
    bad_corr[2] = 0.9;
    bad_corr[2 * dim] = 0.9;
    bad_corr[dim + 2] = -0.9;
    bad_corr[2 * dim + 1] = -0.9;

    let mut bad_model = build_sample_multicurve_model(
        tenors.clone(),
        0.03,
        0.035,
        vec![0.22; m],
        vec![0.24; m],
        0.02,
        FmmSvDynamics::HestonCir {
            v0: 1.0,
            kappa_v: 1.2,
            theta_v: 1.0,
            xi_v: 0.35,
        },
        -0.25,
        1.0,
    );
    bad_model.correlation = bad_corr;
    assert!(matches!(
        bad_model.validate(),
        Err(RatesError::InvalidInput(_))
    ));

    // 2. NaN lane in Dual rejected.
    let nan_dual = Dual::<1> {
        val: 0.22,
        d: [f64::NAN],
    };
    let mut nan_model = build_sample_multicurve_model(
        tenors.clone(),
        Dual::<1>::from_value(0.03),
        Dual::<1>::from_value(0.035),
        vec![Dual::from_value(0.22); m],
        vec![Dual::from_value(0.24); m],
        Dual::from_value(0.02),
        FmmSvDynamics::HestonCir {
            v0: Dual::from_value(1.0),
            kappa_v: Dual::from_value(1.2),
            theta_v: Dual::from_value(1.0),
            xi_v: Dual::from_value(0.35),
        },
        Dual::from_value(-0.25),
        1.0,
    );
    nan_model.ois_vols[0] = nan_dual;
    assert!(matches!(
        try_price_fmm_caplet(
            &nan_model,
            &FmmCapletSpec {
                period_idx: 0,
                kind: FmmCapletKind::Ois(RfrRateType::BackwardLooking),
                notional: Dual::from_value(10_000.0),
                strike: Dual::from_value(0.03),
                is_caplet: true,
            }
        ),
        Err(RatesError::InvalidInput(_))
    ));

    // 3. Tape rollback cleanliness across failing checked entry points.
    {
        let guard = TapeScope::guard();
        let r0 = TapeScope::with_active(|t| t.input(0.03));
        let vol = TapeScope::with_active(|t| t.input(0.22));
        let good_tape_model = build_sample_multicurve_model(
            tenors.clone(),
            r0,
            r0 + 0.005,
            vec![vol; m],
            vec![vol + 0.02; m],
            TapeVar::from_f64(0.02),
            FmmSvDynamics::HestonCir {
                v0: TapeVar::from_f64(1.0),
                kappa_v: TapeVar::from_f64(1.2),
                theta_v: TapeVar::from_f64(1.0),
                xi_v: TapeVar::from_f64(0.35),
            },
            TapeVar::from_f64(-0.25),
            1.0,
        );

        let before = TapeScope::with_active(|t| t.len());

        // Failing caplet (out-of-bounds period_idx)
        assert!(
            try_price_fmm_caplet(
                &good_tape_model,
                &FmmCapletSpec {
                    period_idx: 99,
                    kind: FmmCapletKind::Ibor,
                    notional: TapeVar::from_f64(10_000.0),
                    strike: TapeVar::from_f64(0.03),
                    is_caplet: true,
                }
            )
            .is_err()
        );
        assert_eq!(TapeScope::with_active(|t| t.len()), before);

        // Failing swaption (exercise_time > T_{start_idx})
        assert!(
            try_price_fmm_swaption(
                &good_tape_model,
                &FmmSwaptionSpec {
                    start_idx: 0,
                    end_idx: m,
                    exercise_time: tenors[0] + 0.25,
                    kind: FmmSwaptionKind::Ois(RfrRateType::BackwardLooking),
                    notional: TapeVar::from_f64(10_000.0),
                    strike: TapeVar::from_f64(0.03),
                    is_payer: true,
                }
            )
            .is_err()
        );
        assert_eq!(TapeScope::with_active(|t| t.len()), before);

        // Failing MC (invalid psi_critical outside (1, 2))
        let bad_mc = FmmMcConfig {
            psi_critical: 2.1,
            ..FmmMcConfig::default()
        };
        assert!(
            try_price_fmm_caplets_mc(
                &good_tape_model,
                &[FmmCapletSpec {
                    period_idx: 0,
                    kind: FmmCapletKind::Ois(RfrRateType::BackwardLooking),
                    notional: TapeVar::from_f64(10_000.0),
                    strike: TapeVar::from_f64(0.03),
                    is_caplet: true,
                }],
                &bad_mc
            )
            .is_err()
        );
        assert_eq!(TapeScope::with_active(|t| t.len()), before);

        // Failing calibration (fewer quotes than parameters)
        assert!(
            try_calibrate_fmm_rfr_sv(
                &good_tape_model,
                &[FmmCalibrationQuote {
                    instrument: FmmCalibrationInstrument::OisCaplet {
                        period_idx: 0,
                        rate_type: RfrRateType::BackwardLooking,
                        is_caplet: true,
                    },
                    notional: TapeVar::from_f64(10_000.0),
                    strike: TapeVar::from_f64(0.03),
                    market_price: TapeVar::from_f64(10.0),
                    weight: 1.0,
                }],
                &FmmCalibrationConfig::all_ois_and_sv(m),
            )
            .is_err()
        );
        assert_eq!(TapeScope::with_active(|t| t.len()), before);

        // Failing non-positive shifted rate R + d <= 0
        let mut neg_shift_model = good_tape_model.clone();
        neg_shift_model.ois_displacements[0] = TapeVar::from_f64(-0.05);
        assert!(neg_shift_model.validate().is_err());
        assert_eq!(TapeScope::with_active(|t| t.len()), before);

        let mut tape: ArenaTape = guard.stop().unwrap();
        tape.clear();
    }
}

#[test]
fn edge_cases_zero_vov_ad_rank_deficient_psd_negative_forwards_and_curve_ift() {
    let tenors = vec![0.5, 1.0, 1.5];
    let m = tenors.len() - 1;

    // 1. Smooth AD right at xi_v == 0 (HestonCir) and nu == 0 (DisplacedSabr):
    //    must produce finite derivatives without 0/0 NaN lanes.
    let zero_xi_dual = build_sample_multicurve_model(
        tenors.clone(),
        Dual::<2>::from_value(0.03),
        Dual::<2>::from_value(0.035),
        vec![Dual::<2>::variable(0.24, 0); m],
        vec![Dual::<2>::from_value(0.25); m],
        Dual::from_value(0.02),
        FmmSvDynamics::HestonCir {
            v0: Dual::from_value(1.0),
            kappa_v: Dual::from_value(1.2),
            theta_v: Dual::from_value(1.0),
            xi_v: Dual::<2>::variable(0.0, 1),
        },
        Dual::from_value(-0.30),
        1.0,
    );
    let rep_zxi = try_price_fmm_caplet(
        &zero_xi_dual,
        &FmmCapletSpec {
            period_idx: 1,
            kind: FmmCapletKind::Ois(RfrRateType::BackwardLooking),
            notional: Dual::from_value(10_000.0),
            strike: Dual::from_value(0.025),
            is_caplet: true,
        },
    )
    .unwrap();
    assert!(rep_zxi.price.all_lanes_finite());
    // Check right-sided derivative wrt xi_v at xi_v == 0 matches finite difference.
    let eval_xi = |xi: f64| {
        let mdl = build_sample_multicurve_model(
            tenors.clone(),
            0.03,
            0.035,
            vec![0.24; m],
            vec![0.25; m],
            0.02,
            FmmSvDynamics::HestonCir {
                v0: 1.0,
                kappa_v: 1.2,
                theta_v: 1.0,
                xi_v: xi,
            },
            -0.30,
            1.0,
        );
        try_price_fmm_caplet(
            &mdl,
            &FmmCapletSpec {
                period_idx: 1,
                kind: FmmCapletKind::Ois(RfrRateType::BackwardLooking),
                notional: 10_000.0,
                strike: 0.025,
                is_caplet: true,
            },
        )
        .unwrap()
        .price
    };
    let h_xi = 1e-5;
    let fd_xi0 = (eval_xi(h_xi) - eval_xi(0.0)) / h_xi;
    assert!(
        (rep_zxi.price.d[1] - fd_xi0).abs() <= 1e-3 * (1.0 + fd_xi0.abs()),
        "zero-xi AD derivative mismatch: ad={}, fd={}",
        rep_zxi.price.d[1],
        fd_xi0
    );

    // 2. Rank-deficient single-curve PSD correlation (ois_ibor_corr == 1.0) & negative forward rates!
    let neg_corr = build_fmm_correlation_matrix(
        &tenors,
        0.10,
        0.50,
        1.0, // exact rank-deficient PSD: L_k and R_k share identical Brownian drivers
        &[-0.25, -0.25],
        &[-0.25, -0.25],
    )
    .expect("rank-deficient single-curve PSD correlation must validate");
    let neg_curve = SlopedZeroCurve::new(-0.008, 0.001);
    let neg_model = FmmRfrSvModel::from_curves(
        tenors.clone(),
        &neg_curve,
        &neg_curve,
        vec![0.03; m],
        vec![0.03; m],
        vec![0.22; m],
        vec![0.22; m],
        vec![1.0; m],
        FmmSvDynamics::HestonCir {
            v0: 1.0,
            kappa_v: 1.2,
            theta_v: 1.0,
            xi_v: 0.35,
        },
        neg_corr,
    )
    .expect("negative forward rates with shift 0.03 must validate");
    assert!(neg_model.initial_ois_forwards[0] < 0.0);
    let neg_spec = FmmCapletSpec {
        period_idx: 1,
        kind: FmmCapletKind::Ois(RfrRateType::BackwardLooking),
        notional: 10_000.0,
        strike: -0.006,
        is_caplet: true,
    };
    let neg_analytic = try_price_fmm_caplet(&neg_model, &neg_spec).unwrap().price;
    let neg_mc = try_price_fmm_caplets_mc(
        &neg_model,
        &[neg_spec],
        &FmmMcConfig {
            n_paths: 8_192,
            steps_per_year: 16,
            min_steps_per_period: 4,
            measure: FmmMeasure::Spot,
            seed: 555,
            ..FmmMcConfig::default()
        },
    )
    .unwrap()[0];
    assert!(
        (neg_analytic - neg_mc.value).abs() <= (4.0 * neg_mc.std_error).max(0.25),
        "negative-rate rank-deficient PSD caplet mismatch: analytic={}, mc={}, se={}",
        neg_analytic,
        neg_mc.value,
        neg_mc.std_error
    );

    // 3. Non-price (curve-rate) Jet1<T> IFT sensitivity check on calibrator (Dual<1> wrt r0).
    let true_sabr = build_sample_multicurve_model(
        tenors.clone(),
        0.025,
        0.030,
        vec![0.21, 0.24],
        vec![0.22, 0.25],
        0.025,
        FmmSvDynamics::DisplacedSabr { nu: 0.32 },
        -0.25,
        1.0,
    );
    let mut quotes_f64 = Vec::new();
    for k in 0..m {
        let f = true_sabr.initial_ois_forwards[k];
        for &off in &[-0.008, 0.0, 0.010] {
            let strike = f + off;
            let p = try_price_fmm_caplet(
                &true_sabr,
                &FmmCapletSpec {
                    period_idx: k,
                    kind: FmmCapletKind::Ois(RfrRateType::BackwardLooking),
                    notional: 10_000.0,
                    strike,
                    is_caplet: off >= 0.0,
                },
            )
            .unwrap()
            .price;
            quotes_f64.push(FmmCalibrationQuote {
                instrument: FmmCalibrationInstrument::OisCaplet {
                    period_idx: k,
                    rate_type: RfrRateType::BackwardLooking,
                    is_caplet: off >= 0.0,
                },
                notional: 10_000.0,
                strike,
                market_price: p,
                weight: 1.0,
            });
        }
    }
    let cfg = FmmCalibrationConfig::all_ois_and_sv(m);
    let init_r_dual = build_sample_multicurve_model(
        tenors.clone(),
        Dual::<1>::variable(0.025, 0),
        Dual::<1>::from_value(0.030),
        vec![Dual::from_value(0.18); m],
        vec![Dual::from_value(0.22); m],
        Dual::from_value(0.025),
        FmmSvDynamics::DisplacedSabr {
            nu: Dual::from_value(0.22),
        },
        Dual::from_value(-0.12),
        1.0,
    );
    let quotes_const: Vec<FmmCalibrationQuote<Dual<1>>> = quotes_f64
        .iter()
        .map(|q| FmmCalibrationQuote {
            instrument: q.instrument,
            notional: Dual::from_value(q.notional),
            strike: Dual::from_value(q.strike),
            market_price: Dual::from_value(q.market_price),
            weight: q.weight,
        })
        .collect();
    let cal_r_dual = try_calibrate_fmm_rfr_sv(&init_r_dual, &quotes_const, &cfg).unwrap();

    let h_r = 1e-7;
    let cal_at_r = |r0: f64| {
        let init = build_sample_multicurve_model(
            tenors.clone(),
            r0,
            0.030,
            vec![0.18; m],
            vec![0.22; m],
            0.025,
            FmmSvDynamics::DisplacedSabr { nu: 0.22 },
            -0.12,
            1.0,
        );
        try_calibrate_fmm_rfr_sv(&init, &quotes_f64, &cfg).unwrap()
    };
    let cp = cal_at_r(0.025 + h_r);
    let cm = cal_at_r(0.025 - h_r);
    let fd_v0 = (cp.model.ois_vols[0] - cm.model.ois_vols[0]) / (2.0 * h_r);
    let fd_nu = match (cp.model.dynamics, cm.model.dynamics) {
        (FmmSvDynamics::DisplacedSabr { nu: a }, FmmSvDynamics::DisplacedSabr { nu: b }) => {
            (a - b) / (2.0 * h_r)
        }
        _ => unreachable!(),
    };
    let ad_nu = match cal_r_dual.model.dynamics {
        FmmSvDynamics::DisplacedSabr { nu } => nu.d[0],
        _ => unreachable!(),
    };
    assert!(
        (cal_r_dual.model.ois_vols[0].d[0] - fd_v0).abs() <= 1e-5 * (1.0 + fd_v0.abs()),
        "Jet1 curve-rate IFT d(vol0)/dr0 mismatch: ad={}, fd={}",
        cal_r_dual.model.ois_vols[0].d[0],
        fd_v0
    );
    assert!(
        (ad_nu - fd_nu).abs() <= 1e-5 * (1.0 + fd_nu.abs()),
        "Jet1 curve-rate IFT d(nu)/dr0 mismatch: ad={}, fd={}",
        ad_nu,
        fd_nu
    );

    // 4. Zero-volatility AD sanity check at ATM (no 0.0.sqrt() NaN; exact right-hand Black76 ATM vega).
    for is_sabr in [false, true] {
        let dyn_zero = if is_sabr {
            FmmSvDynamics::DisplacedSabr {
                nu: Dual::from_value(0.0),
            }
        } else {
            FmmSvDynamics::HestonCir {
                v0: Dual::from_value(1.0),
                kappa_v: Dual::from_value(1.2),
                theta_v: Dual::from_value(1.0),
                xi_v: Dual::from_value(0.0),
            }
        };
        let zero_vol_model = build_sample_multicurve_model(
            tenors.clone(),
            Dual::<1>::from_value(0.03),
            Dual::from_value(0.035),
            vec![Dual::from_value(0.0), Dual::variable(0.0, 0)],
            vec![Dual::from_value(0.0); m],
            Dual::from_value(0.02),
            dyn_zero,
            Dual::from_value(-0.2),
            1.0,
        );
        let atm_k = zero_vol_model.initial_ois_forwards[1];
        let spec_zero = FmmCapletSpec {
            period_idx: 1,
            kind: FmmCapletKind::Ois(RfrRateType::BackwardLooking),
            notional: Dual::from_value(10_000.0),
            strike: Dual::from_value(atm_k.val),
            is_caplet: true,
        };
        let rep = try_price_fmm_caplet(&zero_vol_model, &spec_zero).unwrap();
        assert!(
            rep.price.val.is_finite() && rep.price.d[0].is_finite(),
            "zero-vol ATM caplet AD must be finite (is_sabr={is_sabr}): {:?}",
            rep.price
        );
        let te =
            rfr_effective_variance_time(tenors[1], tenors[2], 1.0, RfrRateType::BackwardLooking);
        let expected_vega = 10_000.0
            * rep.discount_factor.val
            * (tenors[2] - tenors[1])
            * (atm_k.val + 0.02)
            * te.sqrt()
            / (2.0 * std::f64::consts::PI).sqrt();
        assert!(
            (rep.price.d[0] - expected_vega).abs() <= 1e-10 * (1.0 + expected_vega.abs()),
            "zero-vol ATM right-hand vega mismatch (is_sabr={is_sabr}): ad={}, expected={}",
            rep.price.d[0],
            expected_vega
        );
        // Also check 1-period OIS swaption at vol == 0 has finite AD derivative.
        let sw_spec = FmmSwaptionSpec {
            start_idx: 1,
            end_idx: 2,
            exercise_time: tenors[1],
            kind: FmmSwaptionKind::Ois(RfrRateType::BackwardLooking),
            notional: Dual::from_value(10_000.0),
            strike: Dual::from_value(atm_k.val),
            is_payer: true,
        };
        let sw_rep = try_price_fmm_swaption(&zero_vol_model, &sw_spec).unwrap();
        assert!(
            sw_rep.price.val.is_finite() && sw_rep.price.d[0].is_finite(),
            "zero-vol 1-period swaption AD must be finite (is_sabr={is_sabr}): {:?}",
            sw_rep.price
        );
    }

    // 5. Adversarial boundary guards: subnormal SABR vol, NaN exercise_time, Ibor realized-in-arrears,
    //    checked dim*dim overflow, and MC step-count bounds.
    let subnormal_sabr = build_sample_multicurve_model(
        tenors.clone(),
        0.03,
        0.035,
        vec![1e-308; m],
        vec![1e-308; m],
        0.02,
        FmmSvDynamics::DisplacedSabr { nu: 0.45 },
        -0.25,
        1.0,
    );
    let sub_otm = try_price_fmm_caplet(
        &subnormal_sabr,
        &FmmCapletSpec {
            period_idx: 1,
            kind: FmmCapletKind::Ois(RfrRateType::BackwardLooking),
            notional: 10_000.0,
            strike: subnormal_sabr.initial_ois_forwards[1] + 0.01,
            is_caplet: true,
        },
    )
    .expect("subnormal positive SABR vol must not overflow nu/alpha");
    assert!(sub_otm.price.is_finite() && sub_otm.price.abs() <= 1e-12);

    assert!(validate_correlation_matrix::<f64>(&[], usize::MAX).is_err());
    assert!(
        try_price_fmm_swaption_realized_in_arrears_mc(
            &subnormal_sabr,
            &FmmSwaptionSpec {
                start_idx: 1,
                end_idx: 2,
                exercise_time: f64::NAN,
                kind: FmmSwaptionKind::Ois(RfrRateType::BackwardLooking),
                notional: 10_000.0,
                strike: 0.03,
                is_payer: true,
            },
            &FmmMcConfig::default(),
        )
        .is_err()
    );
    assert!(
        try_price_fmm_swaption_realized_in_arrears_mc(
            &subnormal_sabr,
            &FmmSwaptionSpec {
                start_idx: 1,
                end_idx: 2,
                exercise_time: tenors[1],
                kind: FmmSwaptionKind::Ibor,
                notional: 10_000.0,
                strike: 0.03,
                is_payer: true,
            },
            &FmmMcConfig::default(),
        )
        .is_err()
    );
    assert!(
        try_fmm_mc_martingale_diagnostics(
            &subnormal_sabr,
            &FmmMcConfig {
                steps_per_year: usize::MAX,
                ..FmmMcConfig::default()
            },
        )
        .is_err()
    );
}

// ---------------------------------------------------------------------------
// 9. Numerical Edge-Case Regressions
// ---------------------------------------------------------------------------

#[test]
fn fmm_rfr_sv_adversarial_edge_regressions() {
    let tenors = vec![0.5, 1.0, 1.5];
    let m = tenors.len() - 1;

    // 1. kappa_v == 0 + xi_v = Dual::variable(0.0, 0) (with rho != 0) must not hit 0/0 NaN
    //    in sqrt_cut_plane and must match central FD; high-decay q = 60.0 substep must succeed.
    let eval_k0 = |xi: f64| -> f64 {
        let mdl = build_sample_multicurve_model(
            tenors.clone(),
            0.03,
            0.035,
            vec![0.25; m],
            vec![0.25; m],
            0.02,
            FmmSvDynamics::HestonCir {
                v0: 1.0,
                kappa_v: 0.0,
                theta_v: 1.0,
                xi_v: xi,
            },
            -0.35,
            1.0,
        );
        try_price_fmm_caplet(
            &mdl,
            &FmmCapletSpec {
                period_idx: 1,
                kind: FmmCapletKind::Ois(RfrRateType::BackwardLooking),
                notional: 10_000.0,
                strike: 0.025,
                is_caplet: true,
            },
        )
        .unwrap()
        .price
    };
    let mdl_k0_d = build_sample_multicurve_model(
        tenors.clone(),
        Dual::<1>::from_value(0.03),
        Dual::from_value(0.035),
        vec![Dual::from_value(0.25); m],
        vec![Dual::from_value(0.25); m],
        Dual::from_value(0.02),
        FmmSvDynamics::HestonCir {
            v0: Dual::from_value(1.0),
            kappa_v: Dual::from_value(0.0),
            theta_v: Dual::from_value(1.0),
            xi_v: Dual::variable(0.0, 0),
        },
        Dual::from_value(-0.35),
        1.0,
    );
    let k0_rep = try_price_fmm_caplet(
        &mdl_k0_d,
        &FmmCapletSpec {
            period_idx: 1,
            kind: FmmCapletKind::Ois(RfrRateType::BackwardLooking),
            notional: Dual::from_value(10_000.0),
            strike: Dual::from_value(0.025),
            is_caplet: true,
        },
    )
    .unwrap();
    let fd_k0 = (eval_k0(1e-5) - eval_k0(0.0)) / 1e-5;
    assert!(k0_rep.price.val.is_finite() && k0_rep.price.d[0].is_finite());
    assert!(
        (k0_rep.price.d[0] - fd_k0).abs() <= 1e-3 * (1.0 + fd_k0.abs()),
        "kappa_v==0, xi_v==0 AD mismatch: ad={}, fd={}",
        k0_rep.price.d[0],
        fd_k0
    );
    let mdl_q60 = build_sample_multicurve_model(
        tenors.clone(),
        0.03,
        0.035,
        vec![0.25; m],
        vec![0.25; m],
        0.02,
        FmmSvDynamics::HestonCir {
            v0: 1.0,
            kappa_v: 0.0,
            theta_v: 1.0,
            xi_v: 0.4,
        },
        0.0,
        60.0,
    );
    let q60_rep = try_price_fmm_caplet(
        &mdl_q60,
        &FmmCapletSpec {
            period_idx: 1,
            kind: FmmCapletKind::Ois(RfrRateType::BackwardLooking),
            notional: 10_000.0,
            strike: 0.03,
            is_caplet: true,
        },
    )
    .unwrap();
    assert!(q60_rep.price.is_finite() && q60_rep.price > 0.0);

    // 2. Rank-deficient anti-correlated rate block (ois_ibor_corr == -1.0 -> 1 not in range(C))
    //    must reject calibrate_rho_v == true; boundary-pinned flat Black quotes must reject IFT.
    let anti_tenors = vec![0.5, 1.0];
    let corr_anti =
        build_fmm_correlation_matrix(&anti_tenors, 0.0, 0.0, -1.0, &[0.0], &[0.0]).unwrap();
    let anti_ois = SlopedZeroCurve::new(0.03, 0.0);
    let anti_ibor = SlopedZeroCurve::new(0.035, 0.0);
    let anti_mdl = FmmRfrSvModel::from_curves(
        anti_tenors,
        &anti_ois,
        &anti_ibor,
        vec![0.02],
        vec![0.02],
        vec![0.22],
        vec![0.22],
        vec![1.0],
        FmmSvDynamics::HestonCir {
            v0: 1.0,
            kappa_v: 1.2,
            theta_v: 1.0,
            xi_v: 0.35,
        },
        corr_anti,
    )
    .unwrap();
    let anti_q = FmmCalibrationQuote {
        instrument: FmmCalibrationInstrument::OisCaplet {
            period_idx: 0,
            rate_type: RfrRateType::BackwardLooking,
            is_caplet: true,
        },
        notional: 10_000.0,
        strike: 0.03,
        market_price: 5.0,
        weight: 1.0,
    };
    let mut cfg_anti = FmmCalibrationConfig::all_ois_and_sv(1);
    cfg_anti.calibrate_ois_vol_indices = vec![];
    cfg_anti.calibrate_vol_of_vol = false;
    assert!(try_calibrate_fmm_rfr_sv(&anti_mdl, &[anti_q], &cfg_anti).is_err());

    // Flat Black76 quotes push xi_v -> lower bound; calibration must reject boundary-pinned IFT.
    let flat_det = build_sample_multicurve_model(
        vec![0.5, 1.0],
        0.03,
        0.035,
        vec![0.22],
        vec![0.22],
        0.02,
        FmmSvDynamics::HestonCir {
            v0: 1.0,
            kappa_v: 1.2,
            theta_v: 1.0,
            xi_v: 0.0,
        },
        0.0,
        1.0,
    );
    let flat_quotes: Vec<_> = [-0.015, 0.0, 0.015]
        .into_iter()
        .map(|off| {
            let k = 0.03 + off;
            let p = try_price_fmm_caplet(
                &flat_det,
                &FmmCapletSpec {
                    period_idx: 0,
                    kind: FmmCapletKind::Ois(RfrRateType::BackwardLooking),
                    notional: 10_000.0,
                    strike: k,
                    is_caplet: off >= 0.0,
                },
            )
            .unwrap()
            .price;
            FmmCalibrationQuote {
                instrument: FmmCalibrationInstrument::OisCaplet {
                    period_idx: 0,
                    rate_type: RfrRateType::BackwardLooking,
                    is_caplet: off >= 0.0,
                },
                notional: 10_000.0,
                strike: k,
                market_price: p,
                weight: 1.0,
            }
        })
        .collect();
    let mut flat_init = flat_det.clone();
    flat_init.dynamics = FmmSvDynamics::HestonCir {
        v0: 1.0,
        kappa_v: 1.2,
        theta_v: 1.0,
        xi_v: 0.25,
    };
    assert!(
        try_calibrate_fmm_rfr_sv(
            &flat_init,
            &flat_quotes,
            &FmmCalibrationConfig::all_ois_and_sv(1)
        )
        .is_err()
    );

    // 3. A tiny positive exercise time still needs a simulated rate snapshot.
    let tiny_mdl = build_sample_multicurve_model(
        vec![0.5, 1.0, 1.5],
        0.04,
        0.045,
        vec![0.20; 2],
        vec![0.20; 2],
        0.02,
        FmmSvDynamics::HestonCir {
            v0: 1.0,
            kappa_v: 1.2,
            theta_v: 1.0,
            xi_v: 0.3,
        },
        -0.2,
        1.0,
    );
    let otm_rec = FmmSwaptionSpec {
        start_idx: 0,
        end_idx: 2,
        exercise_time: 5e-14,
        kind: FmmSwaptionKind::Ois(RfrRateType::BackwardLooking),
        notional: 10_000.0,
        strike: 0.03,
        is_payer: false,
    };
    let mc_cfg = FmmMcConfig {
        n_paths: 64,
        steps_per_year: 8,
        min_steps_per_period: 2,
        ..FmmMcConfig::default()
    };
    let tiny_mc = try_price_fmm_swaptions_mc(&tiny_mdl, &[otm_rec], &mc_cfg).unwrap();
    assert!(
        tiny_mc[0].value.abs() < 1e-12,
        "OTM receiver at exercise_time=5e-14 must be 0, got {}",
        tiny_mc[0].value
    );

    // 4. Extreme-wing Lewis strikes (K = 1e30, 1e200, 1e308) satisfy no-arbitrage bounds & parity.
    let wing_mdl = build_sample_multicurve_model(
        vec![1.0, 2.0],
        0.03,
        0.035,
        vec![0.25],
        vec![0.25],
        0.02,
        FmmSvDynamics::HestonCir {
            v0: 1.0,
            kappa_v: 1.2,
            theta_v: 1.0,
            xi_v: 0.5,
        },
        -0.35,
        1.0,
    );
    let df1 = wing_mdl.initial_ois_df(1).unwrap();
    for k_wing in [1e30_f64, 1e200_f64] {
        let c_rep = try_price_fmm_caplet(
            &wing_mdl,
            &FmmCapletSpec {
                period_idx: 0,
                kind: FmmCapletKind::Ois(RfrRateType::ForwardLooking),
                notional: 1.0,
                strike: k_wing,
                is_caplet: true,
            },
        )
        .unwrap();
        let p_rep = try_price_fmm_caplet(
            &wing_mdl,
            &FmmCapletSpec {
                period_idx: 0,
                kind: FmmCapletKind::Ois(RfrRateType::ForwardLooking),
                notional: 1.0,
                strike: k_wing,
                is_caplet: false,
            },
        )
        .unwrap();
        assert!(c_rep.price >= 0.0 && c_rep.price <= df1 * (0.03 + 0.02));
        assert!(p_rep.price.is_finite() && p_rep.price >= 0.0);
        let parity = c_rep.price - p_rep.price - df1 * (0.03 - k_wing);
        assert!(parity.abs() <= 1e-12 * k_wing * df1);
    }

    // 5. Multi-period (n == 2) swaption at zero vol has non-zero right-hand ATM vega;
    //    HestonCir ATM vega with xi_v > 0 is continuous across sig_tot = 0 -> 1e-6 -> 1e-4.
    let sw_zero_d = build_sample_multicurve_model(
        vec![0.5, 1.0, 1.5],
        Dual::<1>::from_value(0.03),
        Dual::from_value(0.035),
        vec![Dual::variable(0.0, 0), Dual::from_value(0.0)],
        vec![Dual::from_value(0.0); 2],
        Dual::from_value(0.02),
        FmmSvDynamics::HestonCir {
            v0: Dual::from_value(1.0),
            kappa_v: Dual::from_value(1.2),
            theta_v: Dual::from_value(1.0),
            xi_v: Dual::from_value(0.6),
        },
        Dual::from_value(-0.3),
        1.0,
    );
    let proj_s = try_project_fmm_swaption(
        &sw_zero_d,
        0,
        2,
        0.5,
        FmmSwaptionKind::Ois(RfrRateType::ForwardLooking),
    )
    .unwrap();
    let par_s = proj_s.par_swap_rate;
    let sw_atm_spec = FmmSwaptionSpec {
        start_idx: 0,
        end_idx: 2,
        exercise_time: 0.5,
        kind: FmmSwaptionKind::Ois(RfrRateType::ForwardLooking),
        notional: Dual::from_value(10_000.0),
        strike: Dual::from_value(par_s.val),
        is_payer: true,
    };
    let sw_v0 = try_price_fmm_swaption(&sw_zero_d, &sw_atm_spec).unwrap();
    let sw_eps = build_sample_multicurve_model(
        vec![0.5, 1.0, 1.5],
        0.03,
        0.035,
        vec![1e-5, 0.0],
        vec![0.0; 2],
        0.02,
        FmmSvDynamics::HestonCir {
            v0: 1.0,
            kappa_v: 1.2,
            theta_v: 1.0,
            xi_v: 0.6,
        },
        -0.3,
        1.0,
    );
    let sw_v_eps = try_price_fmm_swaption(
        &sw_eps,
        &FmmSwaptionSpec {
            start_idx: 0,
            end_idx: 2,
            exercise_time: 0.5,
            kind: FmmSwaptionKind::Ois(RfrRateType::ForwardLooking),
            notional: 10_000.0,
            strike: par_s.val,
            is_payer: true,
        },
    )
    .unwrap();
    let fd_sw_v0 = sw_v_eps.price / 1e-5;
    assert!(sw_v0.price.d[0] > 0.0);
    assert!(
        (sw_v0.price.d[0] - fd_sw_v0).abs() <= 2e-3 * (1.0 + fd_sw_v0.abs()),
        "2-period HestonCir zero-vol ATM vega mismatch: ad={}, fd={}",
        sw_v0.price.d[0],
        fd_sw_v0
    );

    // 6. DisplacedSabr overflow returns Err and rolls back ArenaTape; no 1e12 discontinuity.
    {
        let guard = TapeScope::guard();
        let x = TapeScope::with_active(|t| t.input(0.25));
        TapeScope::set_mark();
        let snap = TapeScope::with_active(|t| (t.len(), t.mark()));
        let bad_sabr = build_sample_multicurve_model(
            vec![0.0, 30.0],
            TapeVar::from_f64(0.03),
            TapeVar::from_f64(0.035),
            vec![x],
            vec![x],
            TapeVar::from_f64(0.02),
            FmmSvDynamics::DisplacedSabr {
                nu: TapeVar::from_f64(40.0),
            },
            TapeVar::from_f64(-0.2),
            1.0,
        );
        assert!(
            try_price_fmm_caplet(
                &bad_sabr,
                &FmmCapletSpec {
                    period_idx: 0,
                    kind: FmmCapletKind::Ois(RfrRateType::BackwardLooking),
                    notional: TapeVar::from_f64(10_000.0),
                    strike: TapeVar::from_f64(0.03),
                    is_caplet: true,
                }
            )
            .is_err()
        );
        assert_eq!(TapeScope::with_active(|t| (t.len(), t.mark())), snap);
        guard.stop().unwrap().clear();
    }
    let smooth_sabr = |alpha: f64| {
        let mdl = build_sample_multicurve_model(
            vec![1.0, 2.0],
            0.03,
            0.035,
            vec![alpha],
            vec![alpha],
            0.02,
            FmmSvDynamics::DisplacedSabr { nu: 0.5 },
            -0.2,
            1.0,
        );
        try_price_fmm_caplet(
            &mdl,
            &FmmCapletSpec {
                period_idx: 0,
                kind: FmmCapletKind::Ois(RfrRateType::ForwardLooking),
                notional: 10_000.0,
                strike: 0.48,
                is_caplet: true,
            },
        )
        .unwrap()
        .price
    };
    let p_a = smooth_sabr(1.2e-12);
    let p_b = smooth_sabr(1.0e-12);
    assert!(p_a.is_finite() && p_b.is_finite() && (p_a - p_b).abs() <= 1e-4 * (1.0 + p_a.abs()));

    // 7. Straddling accrual_decay_moments exactness & 1 - tau_k * d_k^R >= 0 validation.
    let (m1, _, _) = accrual_decay_moments(1.0, 2.0, 1.0, 0.5, 1.5);
    assert!((m1 - 0.875).abs() < 1e-14, "got {m1}");
    let (m2, _, _) = accrual_decay_moments(1.0, 2.0, 1.0, 1.5, 2.5);
    assert!((m2 - 0.125).abs() < 1e-14, "got {m2}");
    let (m3, _, _) = accrual_decay_moments(1.0, 2.0, 0.0, 1.5, 2.5);
    assert!((m3 - 0.5).abs() < 1e-14, "got {m3}");

    let bad_disp_tenors = vec![0.5, 1.5];
    let bad_disp_corr =
        build_fmm_correlation_matrix(&bad_disp_tenors, 0.0, 0.0, 0.9, &[-0.2], &[-0.2]).unwrap();
    assert!(
        FmmRfrSvModel::from_curves(
            bad_disp_tenors,
            &anti_ois,
            &anti_ibor,
            vec![1.5], // tau * d_k^R = 1.5 > 1.0 -> violates 1 + tau * R > 0 support!
            vec![0.02],
            vec![0.2],
            vec![0.2],
            vec![1.0],
            FmmSvDynamics::DisplacedSabr { nu: 0.3 },
            bad_disp_corr,
        )
        .is_err()
    );
}

fn single_cap_model<T: Real>(vol: T) -> FmmRfrSvModel<T> {
    let c = T::from_f64;
    build_sample_multicurve_model(
        vec![1., 1.5],
        c(-0.01),
        c(0.01),
        vec![vol],
        vec![c(0.24)],
        c(0.02),
        FmmSvDynamics::HestonCir {
            v0: c(1.),
            kappa_v: c(1.3),
            theta_v: c(1.),
            xi_v: c(0.),
        },
        c(-0.3),
        1.,
    )
}

fn single_cap_config() -> FmmCalibrationConfig {
    FmmCalibrationConfig {
        calibrate_rho_v: false,
        calibrate_vol_of_vol: false,
        ..FmmCalibrationConfig::all_ois_and_sv(1)
    }
}

fn single_cap_quote<T: Real>(strike: T, market_price: T, weight: f64) -> FmmCalibrationQuote<T> {
    FmmCalibrationQuote {
        instrument: FmmCalibrationInstrument::OisCaplet {
            period_idx: 0,
            rate_type: RfrRateType::ForwardLooking,
            is_caplet: true,
        },
        notional: T::one(),
        strike,
        market_price,
        weight,
    }
}

#[test]
fn caplet_calibration_keeps_quote_scale_out_of_fit_and_risk() {
    type D = Dual2<1>;
    let c = D::from_value;
    let initial = single_cap_model(c(0.3));
    let f = initial.initial_ois_forwards[0];
    assert!(f.val < 0.);
    // The displaced ATM Black call is A * (2 Phi(sigma/2) - 1) at one year.
    let a = initial.initial_ois_df(1).unwrap().val * 0.5 * (f.val + 0.02);
    let price = a * (2. * 0.1_f64.norm_cdf() - 1.);
    let vega = a * 0.1_f64.norm_pdf();
    let noise = 1e-5;
    for scale in [1., 1e-20, 1e80, 1e170] {
        let fit = try_calibrate_fmm_rfr_sv(
            &initial,
            &[
                single_cap_quote(f, D::variable(price + noise, 0), scale),
                single_cap_quote(f, c(price - 0.25 * noise), 2. * scale),
            ],
            &single_cap_config(),
        )
        .unwrap();
        let sigma = fit.model.ois_vols[0];
        let first = 0.2 / vega;
        assert!((sigma.val - 0.2).abs() < 2e-13);
        assert!((fit.sensitivity.jvp(&[1., 0.])[0] - first).abs() < 1e-10);
        assert!((sigma.d1[0] - first).abs() < 1e-10);
        assert!((sigma.d2[0][0] - 0.05 * first * first).abs() < 1e-8);
        assert!((fit.rmse / scale - noise * 0.625_f64.sqrt()).abs() < 2e-16);
        assert!((fit.max_abs_error / scale - noise).abs() < 2e-16);
        assert!((fit.residuals[0].val / scale + noise).abs() < 2e-16);
        assert!((fit.residuals[1].val / scale - 0.5 * noise).abs() < 2e-16);
    }
}

#[test]
fn caplet_calibration_and_quote_risk_are_invariant_to_cash_units() {
    type D = Dual2<1>;
    let c = D::from_value;
    let initial = single_cap_model(c(0.3));
    let f = initial.initial_ois_forwards[0];
    let a = initial.initial_ois_df(1).unwrap().val * 0.5 * (f.val + 0.02);
    let price = a * (2. * 0.1_f64.norm_cdf() - 1.);
    let vega = a * 0.1_f64.norm_pdf();
    for scale in [1e-240, 1e-20, 1., 1e80, 1e240] {
        let mut q = single_cap_quote(f, D::variable(price, 0) * scale, 1.);
        q.notional = c(scale);
        let fit = try_calibrate_fmm_rfr_sv(&initial, &[q], &single_cap_config()).unwrap();
        let sigma = fit.model.ois_vols[0];
        assert!((sigma.val - 0.2).abs() < 2e-13);
        assert!((fit.sensitivity.jvp(&[scale])[0] * vega - 1.).abs() < 1e-12);
        assert!((sigma.d1[0] * vega - 1.).abs() < 1e-12);
        // For the annual ATM call, vomma/vega = -sigma/4.
        assert!((sigma.d2[0][0] * vega * vega - 0.05).abs() < 1e-12);
    }
    // Opposite errors cancel exactly when each row has unit cash exposure.
    let quote = |n: f64, unit: D| {
        let mut q = single_cap_quote(f, unit * n, 1. / n);
        q.notional = c(n);
        q
    };
    let quotes = [
        quote(1e-240, D::variable(price + 1e-5, 0)),
        quote(1e240, c(price - 1e-5)),
    ];
    let fit = try_calibrate_fmm_rfr_sv(&initial, &quotes, &single_cap_config()).unwrap();
    let sigma = fit.model.ois_vols[0];
    assert!((sigma.val - 0.2).abs() < 2e-13);
    assert!((fit.rmse - 1e-5).abs() < 2e-16);
    assert!((fit.sensitivity.jvp(&[1e-240, 0.])[0] * vega - 0.5).abs() < 1e-12);
    assert!((sigma.d1[0] * vega - 0.5).abs() < 1e-12);
    assert!((sigma.d2[0][0] * vega * vega - 0.0125).abs() < 1e-12);
    // At this notional the derivative per dollar exceeds f64, while
    // the derivative per unit premium and its JVP are both finite.
    let scale = 1e-306;
    let initial = single_cap_model(Dual::<1>::from_value(0.3));
    let f = initial.initial_ois_forwards[0];
    let mut q = single_cap_quote(f, Dual::variable(price, 0) * scale, 1.);
    q.notional = Dual::from_value(scale);
    let fit = try_calibrate_fmm_rfr_sv(&initial, &[q], &single_cap_config()).unwrap();
    assert!((fit.model.ois_vols[0].d[0] * vega - 1.).abs() < 1e-12);
    assert!((fit.sensitivity.jvp(&[scale])[0] * vega - 1.).abs() < 1e-12);
}

#[test]
fn caplet_calibration_rejects_negative_option_premiums() {
    let model = single_cap_model(0.2);
    let f = model.initial_ois_forwards[0];
    let price = 0.0006;
    assert!(
        try_calibrate_fmm_rfr_sv(
            &model,
            &[
                single_cap_quote(f, -price, 1.),
                single_cap_quote(f, 3. * price, 1.),
            ],
            &single_cap_config()
        )
        .is_err()
    );
}

#[test]
fn caplet_calibration_rejects_stationary_maximum() {
    let model = single_cap_model(0.2);
    let f = model.initial_ois_forwards[0];
    let k = (f + 0.02) * 0.4_f64.exp() - 0.02;
    let cap = |vol, strike| {
        try_price_fmm_caplet(
            &single_cap_model(vol),
            &FmmCapletSpec {
                period_idx: 0,
                kind: FmmCapletKind::Ois(RfrRateType::ForwardLooking),
                notional: 1.,
                strike,
                is_caplet: true,
            },
        )
        .unwrap()
        .price
    };
    // At 20% vol the Black d1s are 0.1 and -1.9. Balance their vegas
    // against the quote errors to impose J' r = 0 at a strict maximum.
    let y1 = 0.4 * cap(0.2, f);
    let y2 = cap(0.2, k) + (cap(0.2, f) - y1) * 0.1_f64.norm_pdf() / (-1.9_f64).norm_pdf();
    let loss = |v| (cap(v, f) - y1).powi(2) + (cap(v, k) - y2).powi(2);
    assert!(loss(0.2) > loss(0.1999) && loss(0.2) > loss(0.2001));
    assert!(
        try_calibrate_fmm_rfr_sv(
            &model,
            &[single_cap_quote(f, y1, 1.), single_cap_quote(k, y2, 1.),],
            &single_cap_config()
        )
        .is_err()
    );
}

#[test]
fn blocked_caplet_fit_preserves_caller_order_across_more_than_eight_parameters() {
    let n = 9;
    let build = |vols| {
        build_sample_multicurve_model(
            (0..=n).map(|i| 1. + 0.25 * i as f64).collect(),
            0.02,
            0.03,
            vols,
            vec![0.12; n],
            0.01,
            FmmSvDynamics::HestonCir {
                v0: 1.,
                kappa_v: 1.3,
                theta_v: 1.,
                xi_v: 0.,
            },
            0.,
            1.,
        )
    };
    let planted = build((0..n).map(|i| 0.11 + 0.01 * i as f64).collect());
    // Deliberately noncontiguous quotes for the same instrument. Opposite
    // residuals leave an analytic optimum and force the full Hessian pass.
    let order = [8, 2, 6, 0, 1, 7, 3, 5, 4, 8];
    let mut quotes = Vec::new();
    let mut vegas = Vec::new();
    for (j, &i) in order.iter().enumerate() {
        let f = planted.initial_ois_forwards[i];
        let t = planted.tenor_times[i];
        let s = planted.ois_vols[i] * t.sqrt();
        let scale = 0.25 * planted.initial_ois_df(i + 1).unwrap() * (f + 0.01);
        let price = scale * ql_math::erf(s / (2. * std::f64::consts::SQRT_2));
        let noise = if j == 0 {
            1e-6
        } else if j + 1 == order.len() {
            -1e-6
        } else {
            0.
        };
        vegas.push(scale * (0.5 * s).norm_pdf() * t.sqrt());
        quotes.push(FmmCalibrationQuote {
            instrument: FmmCalibrationInstrument::OisCaplet {
                period_idx: i,
                rate_type: RfrRateType::ForwardLooking,
                is_caplet: true,
            },
            ..single_cap_quote(f, price + noise, 1.)
        });
    }
    let cfg = FmmCalibrationConfig {
        calibrate_rho_v: false,
        calibrate_vol_of_vol: false,
        ..FmmCalibrationConfig::all_ois_and_sv(n)
    };
    let fit = try_calibrate_fmm_rfr_sv(&build(vec![0.23; n]), &quotes, &cfg).unwrap();
    let jac = fit.sensitivity.jacobian_dtheta_dq();
    for i in 0..n {
        assert!((fit.model.ois_vols[i] - planted.ois_vols[i]).abs() < 2e-12);
        for (j, &index) in order.iter().enumerate() {
            let expected = if i != index {
                0.
            } else if index == 8 {
                0.5
            } else {
                1.
            };
            assert!((jac[(i, j)] * vegas[j] - expected).abs() < 2e-11);
        }
    }
    assert!((fit.residuals[0] + 1e-6).abs() < 1e-14);
    assert!((fit.residuals[9] - 1e-6).abs() < 1e-14);
}

#[test]
fn signed_small_forwards_survive_initialization_and_swap_projection() {
    type D = Dual2<2>;
    let z = D::from_value(0.);
    let shift = D::from_value(0.01);
    let tenors = vec![0.5, 1., 1.5];
    let corr = build_fmm_correlation_matrix(&tenors, 0.1, 0., 0.5, &[z; 2], &[z; 2]).unwrap();
    let r = 1e-20;
    let model = FmmRfrSvModel::from_curves(
        tenors,
        &SlopedZeroCurve::new(D::variable(r, 0), 0.),
        &SlopedZeroCurve::new(D::variable(-r, 1), 0.),
        vec![shift; 2],
        vec![shift; 2],
        vec![z; 2],
        vec![z; 2],
        vec![1.; 2],
        FmmSvDynamics::DisplacedSabr { nu: z },
        corr,
    )
    .unwrap();
    let kind = FmmSwaptionKind::Ois(RfrRateType::BackwardLooking);
    for n in [1, 2] {
        let ois = model.ois_par_swap_rate_and_annuity(0, n).unwrap().0;
        let ibor = model.ibor_par_swap_rate_and_annuity(0, n).unwrap().0;
        let proj = try_project_fmm_swaption(&model, 0, n, 0.5, kind).unwrap();
        for f in [model.initial_ois_forwards[n - 1], ois, proj.par_swap_rate] {
            assert!((f.val / r - 1.).abs() < 1e-14, "{f:?}");
            assert_eq!(f.d1, [1., 0.]);
            assert_eq!(f.d2, [[0.5, 0.], [0.; 2]]);
        }
        assert!((ibor.val / r + 1.).abs() < 1e-14 && ibor.d1 == [0., 1.]);
        assert_eq!(ibor.d2, [[0., 0.], [0., 0.5]]);
        let basis = model.fair_ois_ibor_basis_spread(0, n).unwrap();
        assert!((basis.val / r + 2.).abs() < 1e-14);
        assert_eq!(basis.d1, [-1., 1.]);
    }
}

#[test]
fn deterministic_swaps_agree_under_both_numeraires_even_near_a_shift_boundary() {
    let rt = RfrRateType::BackwardLooking;
    for (r, l, displacement) in [
        (1e-20, -1e-20, 0.01),
        (1e-20, 2e-20, 0.),
        (-1.99999998, -1.99999997, 2.),
    ] {
        let mut m = single_cap_model(0.);
        m.initial_df_t0 = 1.;
        m.initial_ois_forwards[0] = r;
        m.initial_ibor_forwards[0] = l;
        m.ois_displacements[0] = displacement;
        m.ibor_displacements[0] = displacement;
        m.ibor_vols[0] = 0.;
        let swaption = FmmSwaptionSpec {
            start_idx: 0,
            end_idx: 1,
            exercise_time: 1.,
            notional: 1.,
            kind: FmmSwaptionKind::Ois(rt),
            strike: 0.,
            is_payer: r > 0.,
        };
        let cap = FmmCapletSpec {
            period_idx: 0,
            kind: FmmCapletKind::Ois(rt),
            notional: 1.,
            strike: 0.,
            is_caplet: r > 0.,
        };
        let basis = FmmBasisSwapSpec {
            start_idx: 0,
            end_idx: 1,
            notional: 1.,
            spread: 0.,
            receive_ibor: true,
            ois_rate_type: rt,
        };
        let ann = 0.5 / (1. + r * 0.5);
        let check = |value: f64, amount: f64| {
            assert!(
                (value / (ann * amount) - 1.).abs() < 2e-14,
                "{value} vs {}",
                ann * amount
            )
        };
        check(
            try_price_fmm_swaption(&m, &swaption).unwrap().price,
            r.abs(),
        );
        check(try_price_fmm_caplet(&m, &cap).unwrap().price, r.abs());
        check(try_price_fmm_basis_swap(&m, &basis).unwrap(), l - r);
        for measure in [FmmMeasure::Spot, FmmMeasure::Terminal] {
            let cfg = FmmMcConfig {
                n_paths: 2,
                steps_per_year: 1,
                min_steps_per_period: 1,
                measure,
                ..Default::default()
            };
            check(
                try_price_fmm_swaptions_mc(&m, &[swaption], &cfg).unwrap()[0].value,
                r.abs(),
            );
            check(
                try_price_fmm_caplets_mc(&m, &[cap], &cfg).unwrap()[0].value,
                r.abs(),
            );
            check(
                try_price_fmm_basis_swap_mc(&m, &basis, &cfg).unwrap().value,
                l - r,
            );
        }
    }
}

#[test]
fn short_positive_resets_keep_their_time_value_and_accrual_moments() {
    for t in [1e-14, 1e-16, 1e-32] {
        let (mean, ms, sd) = accrual_decay_moments(0., t, 1., 0., t);
        assert_eq!((mean, ms, sd), (0.5, 1. / 3., 1. / 12_f64.sqrt()));
        for rate in [RfrRateType::ForwardLooking, RfrRateType::BackwardLooking] {
            let mut m = single_cap_model(0.2);
            let (start, end, te) = if rate == RfrRateType::ForwardLooking {
                (t, t + 0.5, t)
            } else {
                (0., t, t / 3.)
            };
            m.tenor_times = vec![start, end];
            let f = m.initial_ois_forwards[0];
            let cap = FmmCapletSpec {
                period_idx: 0,
                kind: FmmCapletKind::Ois(rate),
                notional: 1. / (end - start),
                strike: f,
                is_caplet: true,
            };
            let p = try_price_fmm_caplet(&m, &cap).unwrap();
            let expected =
                m.initial_ois_df(1).unwrap() * (f + 0.02) * 0.2 * te.sqrt() * 0_f64.norm_pdf();
            assert!((p.price / expected - 1.).abs() < 1e-13);
            assert_eq!(p.price, p.shifted_black_price);
            if t >= 1e-16 {
                let cfg = FmmMcConfig {
                    n_paths: 512,
                    min_steps_per_period: 1,
                    steps_per_year: 2,
                    ..Default::default()
                };
                let mc = try_price_fmm_caplets_mc(&m, &[cap], &cfg).unwrap()[0];
                assert!(mc.value > 0. && (mc.value - expected).abs() <= 4. * mc.std_error);
            }
        }
    }
}

#[test]
fn zero_volatility_atm_vega_retains_correlation_with_the_variance_driver() {
    // Independent integration of (1 - Re phi(u)) / (pi u^2) for the
    // normalized limiting martingale integral sqrt(V) dW, T = V0 = 1.
    type D = Dual<1>;
    let c = D::from_value;
    for (rho, expected) in [
        (0., 0.3929236604110479),
        (-0.8, 0.39194102764983596),
        (0.8, 0.39194102764983596),
    ] {
        for vol in [0., 1e-200, 1e-16, 1e-12] {
            let m = build_sample_multicurve_model(
                vec![1., 1.5],
                c(-0.01),
                c(0.01),
                vec![D::variable(vol, 0)],
                vec![c(0.24)],
                c(0.02),
                FmmSvDynamics::HestonCir {
                    v0: c(1.),
                    kappa_v: c(1.5),
                    theta_v: c(1.),
                    xi_v: c(1.),
                },
                c(rho),
                1.,
            );
            let f = m.initial_ois_forwards[0];
            let cap = FmmCapletSpec {
                period_idx: 0,
                kind: FmmCapletKind::Ois(RfrRateType::ForwardLooking),
                notional: c(1. / (m.initial_ois_df(1).unwrap().val * 0.5 * (f.val + 0.02))),
                strike: f,
                is_caplet: true,
            };
            let p = try_price_fmm_caplet(&m, &cap).unwrap();
            if vol > 0. {
                assert!((p.price.val / vol - expected).abs() < 1e-12);
            }
            assert!((p.price.d[0] - expected).abs() < 1e-12);
            assert!((p.shifted_black_price.d[0] - 0_f64.norm_pdf()).abs() < 1e-12);
        }
    }
}

#[test]
fn very_small_atm_volatility_scales_linearly_and_cash_is_checked() {
    for sigma in [1e-16, 1e-200] {
        let m = single_cap_model(sigma);
        let fwd = m.initial_ois_forwards[0];
        let cap = FmmCapletSpec {
            period_idx: 0,
            kind: FmmCapletKind::Ois(RfrRateType::ForwardLooking),
            notional: sigma.recip(),
            strike: fwd,
            is_caplet: true,
        };
        let unit = m.initial_ois_df(1).unwrap() * 0.5 * (fwd + 0.02) / std::f64::consts::TAU.sqrt();
        let pv = try_price_fmm_caplet(&m, &cap).unwrap().price;
        assert!((pv / unit - 1.).abs() < 2e-14, "{pv} vs {unit}");
    }
}

#[test]
fn unrepresentable_bonds_and_cash_fail_without_leaving_trial_risk() {
    let _guard = TapeScope::guard_with_hessian();
    let n = TapeScope::with_active(|t| t.input(1e308));
    let c = TapeVar::from_f64;
    let mut m = single_cap_model(c(0.));
    let cap = FmmCapletSpec {
        period_idx: 0,
        kind: FmmCapletKind::Ibor,
        notional: n,
        strike: c(-100.),
        is_caplet: true,
    };
    TapeScope::set_mark();
    let before = TapeScope::with_active(|t| (t.len(), t.mark()));
    assert!(try_price_fmm_caplet(&m, &cap).is_err());
    m.tenor_times[0] = 0.;
    assert!(try_price_fmm_caplet(&m, &cap).is_err());
    m.tenor_times[0] = 1.;
    m.initial_df_t0 = n;
    m.initial_ois_forwards[0] = c(-1.75);
    assert!(m.initial_ois_df(1).is_err());
    assert!(m.ois_par_swap_rate_and_annuity(0, 1).is_err());
    assert_eq!(TapeScope::with_active(|t| (t.len(), t.mark())), before);
    m.initial_df_t0 = c(4.);
    m.initial_ois_forwards[0] = c(0.);
    m.ibor_vols[0] = c(0.);
    let cap = FmmCapletSpec {
        strike: m.initial_ibor_forwards[0] - 0.01,
        ..cap
    };
    let pv = try_price_fmm_caplet(&m, &cap).unwrap().price;
    assert!((pv.val / 2e306 - 1.).abs() < 1e-14);
    assert!((TapeScope::gradient_from(pv).gradient(n) - 0.02).abs() < 1e-15);
}

#[test]
fn correlation_boundary_checks_all_signed_third_loadings() {
    for n in [3, 4, 5, 9] {
        for sign in [-1., 1.] {
            let mut rows = vec![vec![0.; n]; n];
            for (i, row) in rows.iter_mut().enumerate() {
                row[i] = 1.;
            }
            rows[n - 1][1] = sign;
            rows[1][n - 1] = sign;
            rows[1][0] = 0.2;
            rows[0][1] = 0.2;
            for delta in [0., 1e-7, 1e-12] {
                rows[n - 1][0] = sign * 0.2 + delta;
                rows[0][n - 1] = rows[n - 1][0];
                assert_eq!(
                    validate_correlation_matrix(&rows.concat(), n).is_ok(),
                    delta == 0.
                );
                assert_eq!(
                    ql_rates::validate_correlation_psd(&rows).is_ok(),
                    delta == 0.
                );
                let resets = (1..=n).map(|i| i as f64).collect::<Vec<_>>();
                assert_eq!(
                    ql_rates::TenorCovariance::flat(&resets, &vec![0.1; n], &[1.], &rows.concat())
                        .is_ok(),
                    delta == 0.
                );
            }
        }
    }
}

#[test]
fn projected_swap_vol_preserves_extreme_scales_and_a_perfect_hedge_residual() {
    for n in [2, 3, 5] {
        let mut model = build_sample_multicurve_model(
            (1..=n + 1).map(|k| k as f64).collect(),
            0.01,
            0.01,
            vec![0.1; n],
            vec![0.2; n],
            0.01,
            FmmSvDynamics::DisplacedSabr { nu: 0. },
            0.,
            1.,
        );
        model.initial_ois_forwards.fill(0.);
        model.initial_ibor_forwards.fill(0.);
        let dim = 2 * n + 1;
        model.correlation.fill(0.);
        for i in 0..dim {
            model.correlation[i * dim + i] = 1.;
        }
        let ois = FmmSwaptionKind::Ois(RfrRateType::ForwardLooking);
        for sigma in [1e-200, 1e200] {
            model.ois_vols.fill(sigma);
            model.ibor_vols.fill(sigma);
            for kind in [ois, FmmSwaptionKind::Ibor] {
                let v = try_project_fmm_swaption(&model, 0, n, 1., kind)
                    .unwrap()
                    .effective_vol;
                assert!(
                    (v / sigma - 1. / (n as f64).sqrt()).abs() < 2e-15,
                    "n={n} sigma={sigma} v={v}"
                );
            }
        }
        model.ois_vols.fill(0.3000000001 / (n - 1) as f64);
        model.ois_vols[0] = 0.3;
        let sign = |i| if i <= 1 { 1. } else { -1. };
        for i in 0..=n {
            for j in 0..=n {
                model.correlation[i * dim + j] = sign(i) * sign(j);
            }
        }
        let p = try_project_fmm_swaption(&model, 0, n, 1., ois).unwrap();
        let c = &p.ois_jacobian_weights;
        let expected = c
            .iter()
            .enumerate()
            .fold(0., |sum, (i, &w)| sum + sign(i + 1) * w * model.ois_vols[i]);
        assert!((p.effective_vol / expected.abs() - 1.).abs() < 1e-14);
        assert_eq!(p.effective_rho_sv, -1.);
    }
}

#[test]
fn ibor_sabr_uses_the_pre_displacement_gap_and_reduces_to_normal_limit() {
    let mut model = single_cap_model(0.);
    model.initial_ibor_forwards[0] = 0.;
    let shift = 1e16;
    model.ibor_displacements[0] = shift;
    model.ibor_vols[0] = 0.01 / shift;
    model.dynamics = FmmSvDynamics::DisplacedSabr { nu: 0.5 };
    let dim = 3;
    model.correlation.fill(0.);
    for i in 0..dim {
        model.correlation[i * dim + i] = 1.;
    }
    let cap = FmmCapletSpec {
        period_idx: 0,
        kind: FmmCapletKind::Ibor,
        notional: 1.,
        strike: 0.01,
        is_caplet: true,
    };
    let value = try_price_fmm_caplet(&model, &cap).unwrap();
    // In the infinite-displacement limit z = −0.5 and z/chi = 0.5/asinh(0.5).
    let normal = 0.01 * (0.5 / 0.5_f64.asinh()) * (1. + 0.25 / 12.);
    let z = -0.01 / normal;
    let expected =
        (normal * z.norm_pdf() - 0.01 * z.norm_cdf()) * model.initial_ois_df(1).unwrap() * 0.5;
    assert!(
        (value.price / expected - 1.).abs() < 1e-13,
        "{value:?} vs {expected}"
    );
}

#[test]
fn fast_variance_reversion_preserves_fixed_variance_caplet_paths() {
    let price = |kappa_v| {
        let mut model = single_cap_model(0.12);
        model.dynamics = FmmSvDynamics::HestonCir {
            v0: 1.,
            kappa_v,
            theta_v: 1.,
            xi_v: 0.,
        };
        let spec = FmmCapletSpec {
            period_idx: 0,
            kind: FmmCapletKind::Ois(RfrRateType::ForwardLooking),
            notional: 1.,
            strike: model.initial_ois_forwards[0],
            is_caplet: true,
        };
        let cfg = FmmMcConfig {
            n_paths: 512,
            min_steps_per_period: 1,
            steps_per_year: 2,
            ..Default::default()
        };
        let exact = try_price_fmm_caplet(&model, &spec).unwrap().price;
        let mc = try_price_fmm_caplets_mc(&model, &[spec], &cfg).unwrap()[0];
        assert!((mc.value - exact).abs() <= 4. * mc.std_error);
        mc.value
    };
    assert!((price(0.1) - price(1000.)).abs() < 1e-15);
}

#[test]
fn remote_heston_caplet_respects_conditional_second_moment_bound() {
    let model = build_sample_multicurve_model(
        vec![1., 1.5],
        -0.01,
        0.01,
        vec![1e-6],
        vec![0.24],
        0.02,
        FmmSvDynamics::HestonCir {
            v0: 1.,
            kappa_v: 1.5,
            theta_v: 1.,
            xi_v: 1.,
        },
        0.,
        1.,
    );
    let f = model.initial_ois_forwards[0];
    let gap = 1e-4;
    let spec = FmmCapletSpec {
        period_idx: 0,
        kind: FmmCapletKind::Ois(RfrRateType::ForwardLooking),
        notional: 1.,
        strike: f + gap,
        is_caplet: true,
    };
    // At rho=0 and T=1, E[Y^2]/Y0^2 = exp(A+B), B'=1e-12-1.5B+B^2/2,
    // A'=1.5B. Thus B <= 1e-12 t, and Var(Y) <= 2e-12 Y0^2.
    // For X=Y-Y0, (X-gap)+ <= X^2/(4 gap).
    let max_cash = model.initial_ois_df(1).unwrap() * 0.5 * 2e-12 * (f + 0.02).powi(2) / (4. * gap);
    let pv = try_price_fmm_caplet(&model, &spec).unwrap().price;
    assert!((0. ..=max_cash).contains(&pv), "pv={pv}, bound={max_cash}");
}

#[test]
fn caplet_calibration_nested_quote_delta_includes_inverse_black_curvature() {
    use ql_ad::Jet1;
    fn calibrate<T: Real>(price: T) -> Jet1<T> {
        let initial = single_cap_model(Jet1::from_f64(0.3));
        let quote = single_cap_quote(initial.initial_ois_forwards[0], Jet1::variable(price), 1.);
        let fit = try_calibrate_fmm_rfr_sv(&initial, &[quote], &single_cap_config()).unwrap();
        fit.model.ois_vols[0]
    }

    let initial = single_cap_model(0.3);
    let f = initial.initial_ois_forwards[0];
    let a = initial.initial_ois_df(1).unwrap() * 0.5 * (f + 0.02);
    let price = a * (2. * 0.1_f64.norm_cdf() - 1.);
    let vega = a * 0.1_f64.norm_pdf();
    let sigma = calibrate(Dual::<1>::variable(price, 0));
    // For the annual ATM displaced call, d²sigma/dprice² = sigma/(4 vega²).
    assert!((sigma.v.val - 0.2).abs() < 2e-13);
    assert!((sigma.v.d[0] * vega - 1.).abs() < 1e-12);
    assert!((sigma.dv.val * vega - 1.).abs() < 1e-12);
    assert!((sigma.dv.d[0] * vega * vega - 0.05).abs() < 1e-12);
    // Differentiating once more gives (1/4 + sigma²/8)/vega³.
    let sigma = calibrate(Dual2::<1>::variable(price, 0));
    assert!((sigma.dv.d2[0][0] * vega.powi(3) - 0.255).abs() < 1e-12);
}

#[test]
fn accrual_moments_partition_the_period_at_steep_and_flat_decays() {
    for q in [1e-10, 0.125, 0.9, 1., 8., 100., 512., 4096.] {
        let (_, _, bridge) = accrual_decay_moments(0., 1., q, 0., 1.);
        let expected = q / (q + 1.) / (2. * q + 1.).sqrt();
        assert!((bridge / expected - 1.).abs() < 5e-14, "{q} {bridge}");
        let (mut sum1, mut sum2) = (0., 0.);
        for k in 0..16 {
            let (g, g2, b) = accrual_decay_moments(0., 1., q, k as f64 / 16., (k + 1) as f64 / 16.);
            assert!((g * g + b * b - g2).abs() < 5e-15);
            sum1 += g / 16.;
            sum2 += g2 / 16.;
        }
        assert!((sum1 * (q + 1.) - 1.).abs() < 5e-14, "{q} {sum1}");
        assert!((sum2 * (2. * q + 1.) - 1.).abs() < 5e-14, "{q} {sum2}");
    }
    let h = 2f64.powi(-55);
    let s = accrual_decay_moments(0., 1., 0.5, 0., h).2;
    assert!((s * 12_f64.sqrt() / h - 0.5).abs() < 1e-14);
}

fn annual_ois<T: Real>(sigma: T) -> (FmmRfrSvModel<T>, FmmCapletSpec<T>) {
    let c = T::from_f64;
    let mut m = single_cap_model(sigma);
    m.tenor_times = vec![0., 1.];
    m.initial_df_t0 = T::one();
    m.initial_ois_forwards[0] = c(0.03);
    m.ois_displacements[0] = c(0.01);
    let spec = FmmCapletSpec {
        period_idx: 0,
        kind: FmmCapletKind::Ois(RfrRateType::BackwardLooking),
        is_caplet: true,
        notional: T::one(),
        strike: c(0.03),
    };
    (m, spec)
}

#[test]
fn deterministic_cir_integrates_variance_together_with_backward_accrual() {
    // At q=1 the three integrals of (1-t)^j E[V_t] are elementary.
    let c = Dual2::<1>::from_value;
    let k = Dual2::variable(4., 0);
    let y = c(1.) / k;
    let decay = -(-k).exp_m1() / k;
    let a0 = c(0.1) + decay * 3.9;
    let a1 = c(0.05) + y * (c(1.) - decay) * 3.9;
    let a2 = c(0.1 / 3.) + y * (c(1.) - y * (c(1.) - decay) * 2.) * 3.9;
    let (mut m, cap) = annual_ois(c(0.3));
    m.correlation.fill(c(1.));
    m.dynamics = FmmSvDynamics::HestonCir {
        v0: c(4.),
        kappa_v: k,
        theta_v: c(0.1),
        xi_v: c(0.),
    };
    let black = ql_vol::black76_undiscounted(c(0.04), c(0.04), c(0.3), a2, true) / 1.03;
    let check = |x: Dual2<1>, y: Dual2<1>| {
        assert!((x.val - y.val).abs() < 3e-15, "{x:?} vs {y:?}");
        assert!((x.d1[0] - y.d1[0]).abs() < 3e-15, "{x:?} vs {y:?}");
        assert!((x.d2[0][0] - y.d2[0][0]).abs() < 3e-15, "{x:?} vs {y:?}");
    };
    check(try_price_fmm_caplet_black76_limit(&m, &cap).unwrap(), black);
    check(try_price_fmm_caplet(&m, &cap).unwrap().price, black);
    // One terminal-measure step is exact here. Reconstruct the Gaussian
    // integral from its projection on the variance shock and its residual.
    let cfg = FmmMcConfig {
        n_paths: 2,
        steps_per_year: 1,
        min_steps_per_period: 1,
        ..Default::default()
    };
    let [z, b, _, _] = ql_math::PhiloxRng::new(cfg.seed).normal4(0, 0);
    let w = a1 / a0.sqrt();
    let shock = w * z + (a2 - w * w).sqrt() * b;
    let path = (shock.abs() * 0.3 - a2 * 0.045).exp_m1().max_val(c(0.)) * (0.02 / 1.03);
    check(
        try_price_fmm_caplets_mc(&m, &[cap], &cfg).unwrap()[0].value,
        path,
    );
    // At very high reversion the tiny Hessian is still determined by
    // the initial transient. Here exp(-k) rounds to zero.
    let k = Dual2::variable(1e6, 0);
    m.dynamics = FmmSvDynamics::HestonCir {
        v0: c(0.01),
        kappa_v: k,
        theta_v: c(1.5),
        xi_v: c(0.),
    };
    let y = c(1.) / k;
    let variance = c(0.5) - y * (c(1.) - y * (c(1.) - y) * 2.) * 1.49;
    let expected = ql_vol::black76_undiscounted(c(0.04), c(0.04), c(0.3), variance, true) / 1.03;
    let price = try_price_fmm_caplet(&m, &cap).unwrap().price;
    assert!(
        (price.d2[0][0] / expected.d2[0][0] - 1.).abs() < 1e-12,
        "{price:?} vs {expected:?}"
    );
}

#[test]
fn fmm_prices_and_pair_errors_respect_variance_and_cash_units() {
    let cfg = FmmMcConfig {
        n_paths: 32,
        ..Default::default()
    };
    let value = |unit: f64, notional: f64| {
        let (mut m, mut cap) = annual_ois(0.3 / unit);
        m.dynamics = FmmSvDynamics::HestonCir {
            v0: unit * unit,
            kappa_v: 1.,
            theta_v: unit * unit,
            xi_v: 0.5 * unit,
        };
        m.ibor_vols[0] /= unit;
        cap.notional = notional;
        let analytic = try_price_fmm_caplet(&m, &cap).unwrap();
        let mc = try_price_fmm_caplets_mc(&m, &[cap], &cfg).unwrap()[0];
        [analytic.price, mc.value, mc.std_error].map(|p| p / notional)
    };
    let reference = value(1., 1.);
    for (unit, notional) in [
        (1., 1e-180),
        (1., 1e180),
        (1e-10, 1.),
        (1e-100, 1.),
        (1e100, 1.),
    ] {
        for (x, y) in value(unit, notional).into_iter().zip(reference) {
            assert!(
                (x / y - 1.).abs() < 5e-12,
                "{unit:e} {notional:e} {x} vs {y}"
            );
        }
    }
}

#[test]
fn small_rate_increments_survive_at_the_caplet_and_swaption_strike() {
    let sigma = 1e-20;
    let (mut model, mut cap) = annual_ois(sigma);
    model.tenor_times = vec![1., 2.];
    model.correlation.fill(1.);
    model.ibor_vols[0] = sigma;
    let cfg = FmmMcConfig {
        n_paths: 2,
        steps_per_year: 1,
        min_steps_per_period: 1,
        ..Default::default()
    };
    let z = ql_math::PhiloxRng::new(cfg.seed).normal4(0, 0)[0].abs();
    let forward = RfrRateType::ForwardLooking;
    for (kind, swap, fwd, disp) in [
        (
            FmmCapletKind::Ibor,
            FmmSwaptionKind::Ibor,
            model.initial_ibor_forwards[0],
            model.ibor_displacements[0],
        ),
        (
            FmmCapletKind::Ois(forward),
            FmmSwaptionKind::Ois(forward),
            0.03,
            0.01,
        ),
    ] {
        cap.kind = kind;
        cap.strike = fwd;
        let swpt = FmmSwaptionSpec {
            start_idx: 0,
            end_idx: 1,
            exercise_time: 1.,
            kind: swap,
            strike: fwd,
            notional: 1.,
            is_payer: true,
        };
        let expected = 0.5 * (fwd + disp) * sigma * z / 1.03;
        for pv in [
            try_price_fmm_caplets_mc(&model, &[cap], &cfg).unwrap()[0].value,
            try_price_fmm_swaptions_mc(&model, &[swpt], &cfg).unwrap()[0].value,
        ] {
            assert!((pv / expected - 1.).abs() < 1e-13, "{pv} vs {expected}");
        }
    }
}

#[test]
fn qe_blends_normalized_rate_factors_for_all_thresholds() {
    // The last IBOR fixing is a martingale. With deterministic OIS and
    // perfect anti-correlation the two pure QE factors can be observed
    // directly by moving the blend window while reusing the normal draws.
    let c = Dual2::<1>::from_value;
    let (mut model, _) = annual_ois(c(0.));
    model.tenor_times = vec![1., 2.];
    model.initial_ois_forwards[0] = c(0.);
    model.initial_ibor_forwards[0] = c(0.03);
    model.ibor_displacements[0] = c(0.01);
    model.ibor_vols[0] = Dual2::variable(1., 0);
    model.correlation = [1., 1., -1., 1., 1., -1., -1., -1., 1.].map(c).to_vec();
    model.dynamics = FmmSvDynamics::HestonCir {
        v0: c(1.),
        kappa_v: c(0.),
        theta_v: c(1.),
        xi_v: c(1.5_f64.sqrt()),
    };
    let value = |psi_critical, psi_blend_half_width| {
        let cfg = FmmMcConfig {
            psi_critical,
            psi_blend_half_width,
            n_paths: 8,
            steps_per_year: 1,
            min_steps_per_period: 1,
            ..Default::default()
        };
        try_fmm_mc_martingale_diagnostics(&model, &cfg)
            .unwrap()
            .ibor_fras[0]
            .value
    };
    let low = value(1.7, 0.05);
    let high = value(1.3, 0.05);
    assert!((low.val - high.val).abs() > 1e-5);
    for (mid, width) in [(1.5, 0.25), (1.4, 0.2), (1.6, 0.125)] {
        let t = (1.5 - mid + width) / (2. * width);
        let w = t * t * t * (10. - 15. * t + 6. * t * t);
        let expected = low * (1. - w) + high * w;
        let y = value(mid, width);
        assert!(
            (y.val - expected.val).abs() < 2e-15,
            "{y:?} vs {expected:?}"
        );
        assert!((y.d1[0] - expected.d1[0]).abs() < 2e-15);
        assert!((y.d2[0][0] - expected.d2[0][0]).abs() < 2e-15);
    }
}

#[test]
fn forward_variance_clock_retains_fractional_decay_and_right_curvature() {
    type J = Dual2<1>;
    let c = J::from_value;
    let (mut model, cap) = annual_ois(c(0.3));
    let v0 = 1e-20;
    model.dynamics = FmmSvDynamics::HestonCir {
        v0: c(v0),
        kappa_v: J::variable(0., 0),
        theta_v: c(1.),
        xi_v: c(0.),
    };
    for q in [0.075, 0.5, 1.3, 1e5] {
        model.decay_exponents[0] = q;
        // At zero speed the first two derivatives integrate t and
        // -t² against (1-t)^(2q) on [0,1].
        let p = 2. * q + 1.;
        let first = (1. - v0) / (p * (p + 1.));
        let w = J {
            val: v0 / p,
            d1: [first],
            d2: [[-2. * first / (p + 2.)]],
        };
        let expected = ql_vol::black76_undiscounted(c(0.04), c(0.04), c(0.3), w, true) / 1.03;
        let y = try_price_fmm_caplet(&model, &cap).unwrap().price;
        assert!((y.val / expected.val - 1.).abs() < 1e-12);
        assert!((y.d1[0] / expected.d1[0] - 1.).abs() < 1e-12);
        assert!(
            (y.d2[0][0] / expected.d2[0][0] - 1.).abs() < 1e-12,
            "{q} {y:?} vs {expected:?}"
        );
    }
}

#[test]
fn qe_custom_windows_keep_a_normalized_law_near_the_two_branch_limits() {
    let psi = 1.0001_f64;
    let blend = [1.00001, 1.00003];
    // Integrate over the original Gaussian driver, splitting at the atom.
    let z0 = ql_math::inv_norm_cdf_f64((psi - 1.) / (psi + 1.));
    let mut mean = 0.;
    let mut factor = 0.;
    let endpoints = [-12., z0 - 0.01, z0, z0 + 0.01, 0., 12.];
    for pair in endpoints.windows(2) {
        let width = pair[1] - pair[0];
        for (u, w) in ql_math::quadrature::gauss_legendre(32).unit_interval() {
            let z = pair[0] + width * u;
            let (v, log) = ql_models::smooth_cir_qe_with_blend(1., psi.sqrt(), 1., z, -1., blend);
            mean += v * z.norm_pdf() * w * width;
            factor += log.exp() * z.norm_pdf() * w * width;
        }
    }
    assert!((mean - 1.).abs() < 1e-10, "{mean}");
    assert!((factor - 1.).abs() < 1e-10, "{factor}");
    // Near two, the quadratic moment can hit its pole first.
    let (_, log) =
        ql_models::smooth_cir_qe_with_blend(1., 1.99_f64.sqrt(), 1., 0.3, 1.5, [1.95, 1.99998]);
    assert!(log.is_finite());
}

#[test]
fn swaption_clocks_and_black_limits_validate_the_original_terms() {
    let (mut model, cap) = annual_ois(0.3);
    let kind = FmmSwaptionKind::Ois(RfrRateType::BackwardLooking);
    let cfg = FmmMcConfig {
        n_paths: 2,
        ..Default::default()
    };
    for start in [0., 1e-14, 0.5] {
        model.tenor_times = vec![start, start + 1.];
        let late = start.next_up();
        let s = FmmSwaptionSpec {
            start_idx: 0,
            end_idx: 1,
            exercise_time: late,
            kind,
            notional: 1.,
            strike: 0.03,
            is_payer: true,
        };
        assert!(try_project_fmm_swaption(&model, 0, 1, late, kind).is_err());
        assert!(try_price_fmm_swaption(&model, &s).is_err());
        assert!(try_price_fmm_swaptions_mc(&model, &[s], &cfg).is_err());
        for time in [late, 0., start.next_down()] {
            let bad = FmmSwaptionSpec {
                exercise_time: time,
                ..s
            };
            assert!(try_price_fmm_swaption_realized_in_arrears_mc(&model, &bad, &cfg).is_err());
        }
    }
    for dynamics in [
        FmmSvDynamics::HestonCir {
            v0: 1.,
            kappa_v: 1.,
            theta_v: 1.,
            xi_v: f64::NAN,
        },
        FmmSvDynamics::DisplacedSabr { nu: -0.1 },
    ] {
        model.dynamics = dynamics;
        assert!(try_price_fmm_caplet_black76_limit(&model, &cap).is_err());
    }
}
fn annual_sabr<T: Real>(
    sigma: T,
    rho: T,
    nu: T,
) -> (FmmRfrSvModel<T>, FmmCapletSpec<T>, FmmMcConfig) {
    // A unit IBOR caplet with deterministic discounting is a SABR call.
    let (mut m, mut cap) = annual_ois(T::zero());
    let c = T::from_f64;
    m.tenor_times = vec![1., 2.];
    m.initial_ois_forwards[0] = c(0.);
    m.initial_ibor_forwards[0] = c(1.);
    m.ibor_displacements[0] = c(0.);
    m.ibor_vols[0] = sigma;
    m.dynamics = FmmSvDynamics::DisplacedSabr { nu };
    m.correlation = vec![c(1.), c(0.), rho, c(0.), c(1.), c(0.), rho, c(0.), c(1.)];
    cap.kind = FmmCapletKind::Ibor;
    cap.strike = c(1.);
    let cfg = FmmMcConfig {
        steps_per_year: 1,
        min_steps_per_period: 1,
        ..Default::default()
    };
    (m, cap, cfg)
}

#[test]
fn sabr_one_step_matches_published_fd_prices_and_the_terminal_forward() {
    // Choi, Hu & Kwok (arXiv:2408.01898, Table 1). F = K = T = 1, beta = 1.
    for (rho, nu, price) in [
        (-0.75, 0.2, 0.07910),
        (-0.50, 0.2, 0.07942),
        (-0.25, 0.2, 0.07969),
        (-0.75, 0.4, 0.07860),
        (-0.75, 0.6, 0.07811),
    ] {
        let (m, cap, mut cfg) = annual_sabr(0.2, rho, nu);
        cfg.n_paths = 65_536;
        let x = try_price_fmm_caplets_mc(&m, &[cap], &cfg).unwrap()[0];
        assert!(
            (x.value - price).abs() <= 4. * x.std_error + 2e-5,
            "{rho} {nu} {x:?}"
        );
    }
    // A trapezoidal variance clock misses this forward by roughly 1%.
    let (m, _, cfg) = annual_sabr(1., -1., 1.);
    let x = try_fmm_mc_martingale_diagnostics(&m, &cfg)
        .unwrap()
        .ibor_fras[0];
    assert!((x.value - 1.).abs() <= 4. * x.std_error, "{x:?}");
}

#[test]
fn sabr_variance_bridge_keeps_its_derivatives_at_zero_vol_of_vol() {
    type J = Dual2<1>;
    let (m, _, mut cfg) = annual_sabr(J::from_value(1.), J::from_value(-1.), J::variable(0., 0));
    cfg.n_paths = 2;
    let rng = ql_math::PhiloxRng::new(cfg.seed);
    let z = rng.normal4(0, 0)[0];
    let b = rng.normal4(1 << 63, 0)[0] / 3_f64.sqrt();
    // At rho = -1 there is no orthogonal rate shock. Expand the exact
    // volatility integral and the shifted lognormal's first two moments.
    let path = |z: f64, b: f64| {
        let i = J {
            val: z,
            d1: [(z * z - 1.) * 0.5],
            d2: [[z.powi(3) / 3. - z]],
        };
        let v = J {
            val: 1.,
            d1: [z + b],
            d2: [[(4. * z * z - 1.) / 3. + 2. * z * b + (b * b - 1. / 3.) * 6. / 5.]],
        };
        (-i - v * 0.5).exp()
    };
    let expected = (path(z, b) + path(-z, -b)) * 0.5;
    let y = try_fmm_mc_martingale_diagnostics(&m, &cfg)
        .unwrap()
        .ibor_fras[0]
        .value;
    assert!((y.val - expected.val).abs() < 2e-14);
    assert!(
        (y.d1[0] - expected.d1[0]).abs() < 2e-14,
        "{y:?} vs {expected:?}"
    );
    assert!(
        (y.d2[0][0] - expected.d2[0][0]).abs() < 2e-14,
        "{y:?} vs {expected:?}"
    );
}

#[test]
fn swaption_batch_keeps_caller_order_with_shared_exercise_times() {
    let (model, _, mut cfg) = annual_sabr(0.2, -0.5, 0.3);
    cfg.n_paths = 32;
    cfg.steps_per_year = 4;
    // All exercise times are already on the grid, so each standalone
    // estimate sees exactly the same random coordinates through exercise.
    let specs = [(1., 1.), (0.5, 0.95), (1., 1.1), (0.75, 1.)].map(|(exercise_time, strike)| {
        FmmSwaptionSpec {
            exercise_time,
            strike,
            start_idx: 0,
            end_idx: 1,
            kind: FmmSwaptionKind::Ibor,
            is_payer: true,
            notional: 1.,
        }
    });
    let batch = try_price_fmm_swaptions_mc(&model, &specs, &cfg).unwrap();
    for (s, x) in specs.into_iter().zip(batch) {
        assert_eq!(
            x,
            try_price_fmm_swaptions_mc(&model, &[s], &cfg).unwrap()[0]
        );
    }
}
