use ql_ad::{Dual, Dual2, Real, TapeScope, TapeVar, try_ift_lift_1d};
use ql_math::brent_solve;
use ql_portfolio::{
    CcpWaterfallSpec, ClearingEquilibriumBranch, LiquidationDriver, MAX_SYSTEMIC_ASSETS,
    MAX_SYSTEMIC_INSTITUTIONS, NodeRegime, PriceImpactModel, SystemicClearingConfig,
    SystemicClearingError, SystemicClearingSpec, SystemicStressScenario, VmghPlacement,
    try_compute_differential_debtrank, try_run_systemic_stress_sweep,
    try_solve_systemic_clearing_branch, try_solve_systemic_clearing_firesale,
};

fn base_eisenberg_noe_spec(
    e: Vec<f64>,
    l: Vec<Vec<f64>>,
    l_ext: Vec<f64>,
) -> SystemicClearingSpec<f64> {
    let n = e.len();
    SystemicClearingSpec {
        liquid_buffers: e,
        illiquid_holdings: Vec::new(),
        initial_prices: Vec::new(),
        interbank_liabilities: l,
        external_liabilities: l_ext,
        liquid_recovery_alpha: vec![1.0; n],
        illiquid_recovery_beta: vec![1.0; n],
        liquidation_weights: Vec::new(),
        leverage_caps: Vec::new(),
        interbank_risk_weight: 1.0,
        impact_model: PriceImpactModel::Exponential,
        impact_gamma: Vec::new(),
        linear_price_floor_fraction: 0.0,
        ccp_waterfall: None,
    }
}

/// Independent textbook Eisenberg--Noe (2001) finite-N Fictitious Default Algorithm
/// using nalgebra dense LU for exact cross-verification.
fn reference_eisenberg_noe_fda(e: &[f64], l: &[Vec<f64>], l_ext: &[f64]) -> Vec<f64> {
    let n = e.len();
    let bar_p: Vec<f64> = (0..n)
        .map(|i| l[i].iter().sum::<f64>() + l_ext[i])
        .collect();
    let mut pi = vec![vec![0.0; n]; n];
    for i in 0..n {
        if bar_p[i] > 0.0 {
            for j in 0..n {
                pi[i][j] = l[i][j] / bar_p[i];
            }
        }
    }

    let mut p = bar_p.clone();
    let mut default_set = vec![false; n];
    for _ in 0..=n {
        let mut new_defaults = false;
        for i in 0..n {
            if !default_set[i] {
                let inflow: f64 = e[i] + (0..n).map(|k| pi[k][i] * p[k]).sum::<f64>();
                if inflow < bar_p[i] - 1e-15 {
                    default_set[i] = true;
                    new_defaults = true;
                }
            }
        }
        if !new_defaults {
            break;
        }
        let def_idx: Vec<usize> = (0..n).filter(|&i| default_set[i]).collect();
        let d = def_idx.len();
        let mut a = nalgebra::DMatrix::<f64>::zeros(d, d);
        let mut b = nalgebra::DVector::<f64>::zeros(d);
        for (r, &i) in def_idx.iter().enumerate() {
            let mut rhs = e[i];
            for k in 0..n {
                if !default_set[k] {
                    rhs += pi[k][i] * bar_p[k];
                }
            }
            b[r] = rhs;
            for (c, &k) in def_idx.iter().enumerate() {
                a[(r, c)] = if r == c { 1.0 } else { 0.0 } - pi[k][i];
            }
        }
        let sol = a.lu().solve(&b).expect("reference FDA LU must succeed");
        for (r, &i) in def_idx.iter().enumerate() {
            p[i] = sol[r];
        }
    }
    p
}

fn convert_spec<T: Real, F: Fn(f64) -> T>(
    s: &SystemicClearingSpec<f64>,
    f: F,
) -> SystemicClearingSpec<T> {
    SystemicClearingSpec {
        liquid_buffers: s.liquid_buffers.iter().copied().map(&f).collect(),
        illiquid_holdings: s
            .illiquid_holdings
            .iter()
            .map(|r| r.iter().copied().map(&f).collect())
            .collect(),
        initial_prices: s.initial_prices.iter().copied().map(&f).collect(),
        interbank_liabilities: s
            .interbank_liabilities
            .iter()
            .map(|r| r.iter().copied().map(&f).collect())
            .collect(),
        external_liabilities: s.external_liabilities.iter().copied().map(&f).collect(),
        liquid_recovery_alpha: s.liquid_recovery_alpha.iter().copied().map(&f).collect(),
        illiquid_recovery_beta: s.illiquid_recovery_beta.iter().copied().map(&f).collect(),
        liquidation_weights: s
            .liquidation_weights
            .iter()
            .map(|r| r.iter().copied().map(&f).collect())
            .collect(),
        leverage_caps: s.leverage_caps.iter().map(|opt| opt.map(&f)).collect(),
        interbank_risk_weight: f(s.interbank_risk_weight),
        impact_model: s.impact_model,
        impact_gamma: s.impact_gamma.iter().copied().map(&f).collect(),
        linear_price_floor_fraction: f(s.linear_price_floor_fraction),
        ccp_waterfall: s.ccp_waterfall.as_ref().map(|c| CcpWaterfallSpec {
            member_default_loss: c.member_default_loss.iter().copied().map(&f).collect(),
            initial_margin: c.initial_margin.iter().copied().map(&f).collect(),
            default_fund: c.default_fund.iter().copied().map(&f).collect(),
            vmgh_eligible_gains: c.vmgh_eligible_gains.iter().copied().map(&f).collect(),
            vmgh_haircut_cap: f(c.vmgh_haircut_cap),
            skin_in_the_game: f(c.skin_in_the_game),
            assessment_caps: c.assessment_caps.iter().copied().map(&f).collect(),
            vmgh_placement: c.vmgh_placement,
        }),
    }
}

/// Independent check of the exact flow-of-funds conservation identity:
/// sum_i E_i^* + sum_i p_i^{ext,*} + sum_{i in D} [(1-alpha_i) inflow_i + (1-beta_i) V_i(S^*)]
/// == sum_i e_i + sum_{i,m} X_{im} S_m^*.
fn assert_flow_of_funds_conservation(
    spec: &SystemicClearingSpec<f64>,
    eq: &ql_portfolio::SystemicClearingEquilibrium<f64>,
    tol: f64,
) {
    let n = spec.liquid_buffers.len();
    let m = spec.initial_prices.len();
    let sum_eq: f64 = eq.equities.iter().sum();
    let sum_ext: f64 = eq.external_payments.iter().sum();
    let mut sum_dw = 0.0;
    for i in 0..n {
        if eq.regimes[i] == NodeRegime::Defaulting {
            let inflow_i = eq.effective_buffers[i] + eq.interbank_inflows[i];
            let v_i: f64 = (0..m)
                .map(|a| spec.illiquid_holdings[i][a] * eq.clearing_prices[a])
                .sum();
            sum_dw += (1.0 - spec.liquid_recovery_alpha[i]) * inflow_i
                + (1.0 - spec.illiquid_recovery_beta[i]) * v_i;
        }
    }
    let lhs = sum_eq + sum_ext + sum_dw;
    let sum_e: f64 = spec.liquid_buffers.iter().sum();
    let sum_xs: f64 = (0..n)
        .map(|i| {
            (0..m)
                .map(|a| spec.illiquid_holdings[i][a] * eq.clearing_prices[a])
                .sum::<f64>()
        })
        .sum();
    let rhs = sum_e + sum_xs;
    let err = (lhs - rhs).abs();
    assert!(
        err < tol,
        "flow-of-funds conservation failed: lhs={lhs:.15}, rhs={rhs:.15}, err={err:.3e}"
    );
    assert!(
        eq.flow_of_funds_residual.abs() < tol,
        "reported flow_of_funds_residual too large: {:.3e}",
        eq.flow_of_funds_residual
    );
}

// ============================================================================
// Test 1: Pure Eisenberg-Noe Limit (gamma = 0, alpha = beta = 1)
// ============================================================================

#[test]
fn test_1_pure_eisenberg_noe_ring_complete_and_asymmetric_fda() {
    let cfg = SystemicClearingConfig::default();

    // 1a. Closed-form symmetric N=5 ring: L_{i, (i+1)%N} = 100, l_ext = 25, e = 15.
    // Every bank defaults with exact closed-form p_i = e / (1 - 100/125) = 15 / 0.2 = 75.
    let n_ring = 5;
    let mut l_ring = vec![vec![0.0; n_ring]; n_ring];
    for i in 0..n_ring {
        l_ring[i][(i + 1) % n_ring] = 100.0;
    }
    let spec_ring = base_eisenberg_noe_spec(vec![15.0; n_ring], l_ring.clone(), vec![25.0; n_ring]);
    let rep_ring = try_solve_systemic_clearing_firesale(&spec_ring, &cfg).unwrap();
    assert!(!rep_ring.has_multiple_equilibria);
    assert!(
        rep_ring.multiplicity_gap_l1 < 1e-13,
        "ring p* != p_*: gap={:.3e}",
        rep_ring.multiplicity_gap_l1
    );
    for i in 0..n_ring {
        assert!((rep_ring.greatest.payments[i] - 75.0).abs() < 1e-13);
        assert!((rep_ring.least.payments[i] - 75.0).abs() < 1e-13);
        assert_eq!(rep_ring.greatest.regimes[i], NodeRegime::Defaulting);
    }
    assert_flow_of_funds_conservation(&spec_ring, &rep_ring.greatest, 1e-12);

    // 1b. Complete graph K_6 with mixed solvent & defaulting banks:
    // Each bank owes 20 to each other bank (100 interbank) + 20 external (bar_p = 120).
    // Banks 0,1,2 have large buffers (solvent); banks 3,4,5 have small buffers (defaulting).
    // Closed-form for defaulting cluster D={3,4,5}:
    // Each j in D receives 3 * 20 = 60 from solvent banks + (1/6)*sum_{k in D, k != j} p_k.
    // With symmetric e_D = [4.0, 4.0, 4.0]: p_D = 4 + 60 + (2/6) p_D => (2/3) p_D = 64 => p_D = 96.
    let n_k6 = 6;
    let mut l_k6 = vec![vec![20.0; n_k6]; n_k6];
    for (i, row) in l_k6.iter_mut().enumerate() {
        row[i] = 0.0;
    }
    let e_k6 = vec![40.0, 45.0, 50.0, 4.0, 4.0, 4.0];
    let l_ext_k6 = vec![20.0; n_k6];
    let spec_k6 = base_eisenberg_noe_spec(e_k6.clone(), l_k6.clone(), l_ext_k6.clone());
    let rep_k6 = try_solve_systemic_clearing_firesale(&spec_k6, &cfg).unwrap();
    let ref_k6 = reference_eisenberg_noe_fda(&e_k6, &l_k6, &l_ext_k6);

    assert!(!rep_k6.has_multiple_equilibria);
    assert!(rep_k6.multiplicity_gap_l1 < 1e-13);
    for i in 0..n_k6 {
        let expected = if i < 3 { 120.0 } else { 96.0 };
        assert!((rep_k6.greatest.payments[i] - expected).abs() < 1e-13);
        assert!((rep_k6.least.payments[i] - expected).abs() < 1e-13);
        assert!((rep_k6.greatest.payments[i] - ref_k6[i]).abs() < 1e-13);
    }
    assert_flow_of_funds_conservation(&spec_k6, &rep_k6.greatest, 1e-12);

    // 1c. Asymmetric 8-bank multi-wave cascade with positive illiquid holdings at gamma = 0:
    // Must match exact finite-N FDA (with effective buffer e_i + sum_m X_{im} S_{m,0}) to < 1e-13.
    let e_asym = vec![1.0, 5.0, 8.0, 22.0, 3.0, 12.0, 35.0, 2.0];
    let x_asym = vec![
        vec![2.0, 1.0],
        vec![1.5, 0.5],
        vec![0.0, 3.0],
        vec![4.0, 2.0],
        vec![1.0, 0.0],
        vec![2.0, 2.0],
        vec![5.0, 1.0],
        vec![0.5, 0.5],
    ];
    let s0_asym = vec![10.0, 8.0];
    let l_asym = vec![
        vec![0.0, 40.0, 25.0, 10.0, 0.0, 15.0, 0.0, 10.0],
        vec![15.0, 0.0, 35.0, 20.0, 10.0, 0.0, 5.0, 0.0],
        vec![5.0, 10.0, 0.0, 30.0, 25.0, 15.0, 0.0, 5.0],
        vec![0.0, 5.0, 15.0, 0.0, 10.0, 20.0, 10.0, 0.0],
        vec![20.0, 0.0, 10.0, 15.0, 0.0, 25.0, 10.0, 15.0],
        vec![10.0, 20.0, 0.0, 10.0, 15.0, 0.0, 20.0, 5.0],
        vec![0.0, 0.0, 10.0, 15.0, 5.0, 10.0, 0.0, 10.0],
        vec![30.0, 15.0, 10.0, 0.0, 20.0, 5.0, 0.0, 0.0],
    ];
    let l_ext_asym = vec![20.0, 15.0, 12.0, 18.0, 10.0, 14.0, 25.0, 16.0];
    let e_total_asym: Vec<f64> = (0..8)
        .map(|i| e_asym[i] + x_asym[i][0] * s0_asym[0] + x_asym[i][1] * s0_asym[1])
        .collect();
    let ref_asym = reference_eisenberg_noe_fda(&e_total_asym, &l_asym, &l_ext_asym);

    let spec_asym = SystemicClearingSpec {
        liquid_buffers: e_asym,
        illiquid_holdings: x_asym,
        initial_prices: s0_asym,
        interbank_liabilities: l_asym,
        external_liabilities: l_ext_asym,
        liquid_recovery_alpha: vec![1.0; 8],
        illiquid_recovery_beta: vec![1.0; 8],
        liquidation_weights: Vec::new(),
        leverage_caps: Vec::new(),
        interbank_risk_weight: 1.0,
        impact_model: PriceImpactModel::Exponential,
        impact_gamma: vec![0.0, 0.0],
        linear_price_floor_fraction: 0.0,
        ccp_waterfall: None,
    };
    let rep_asym = try_solve_systemic_clearing_firesale(&spec_asym, &cfg).unwrap();
    assert!(!rep_asym.has_multiple_equilibria);
    assert!(
        rep_asym.multiplicity_gap_l1 < 1e-13,
        "asymmetric EN gap={:.3e}",
        rep_asym.multiplicity_gap_l1
    );
    for i in 0..8 {
        assert!(
            (rep_asym.greatest.payments[i] - ref_asym[i]).abs() < 1e-13,
            "node {i}: got {}, ref {}",
            rep_asym.greatest.payments[i],
            ref_asym[i]
        );
        assert!((rep_asym.least.payments[i] - ref_asym[i]).abs() < 1e-13);
    }
    assert_flow_of_funds_conservation(&spec_asym, &rep_asym.greatest, 1e-12);
}

// ============================================================================
// Test 2: Flow-of-Funds Conservation Across Arbitrary Topologies, Impact Models,
// All 4 Regimes (S_0, S_liq, S_1, D_+), and All CCP Waterfall Modes
// ============================================================================

fn build_rich_coupled_spec(vmgh_placement: VmghPlacement) -> SystemicClearingSpec<f64> {
    // 5-bank, 2-asset network engineered to populate ALL 4 active regimes simultaneously:
    // - Node 0: Defaulting (D_+) with alpha=0.80, beta=0.75, generating CCP loss c_0 = 85.0
    // - Node 1: Solvent interior partial liquidation driven by CashShortfall (S_liq(cash))
    // - Node 2: Solvent interior partial liquidation driven by LeverageCap (S_liq(leverage))
    // - Node 3: Solvent full liquidation forced by tight LeverageCap (S_1)
    // - Node 4: Solvent zero liquidation cash-rich bank (S_0)
    let l = vec![
        vec![0.0, 25.0, 20.0, 15.0, 10.0], // bar_p_0 = 70 + 50 = 120
        vec![5.0, 0.0, 30.0, 10.0, 15.0],  // bar_p_1 = 60 + 40 = 100
        vec![0.0, 15.0, 0.0, 40.0, 20.0],  // bar_p_2 = 75 + 25 = 100
        vec![0.0, 10.0, 50.0, 0.0, 15.0],  // bar_p_3 = 75 + 20 = 95
        vec![0.0, 20.0, 35.0, 55.0, 0.0],  // bar_p_4 = 110 + 10 = 120
    ];
    let l_ext = vec![50.0, 40.0, 25.0, 20.0, 10.0];
    let e = vec![10.0, 30.0, 42.0, 25.0, 140.0];
    let x = vec![
        vec![2.0, 1.5], // Node 0: ~35 value at S0=[10,10], far insolvent vs bar_p=120
        vec![3.0, 2.0], // Node 1: cash shortfall ~20, liquidates interior fraction
        vec![2.5, 2.0], // Node 2: ib_inflow ~125 > bar_p=100 (no cash shortfall!), leverage binds interior
        vec![1.5, 1.0], // Node 3: ib_inflow ~115, equity ~45, tight leverage cap forces theta=1 (S_1)
        vec![2.0, 1.0], // Node 4: huge cash buffer e_4=140, theta=0 (S_0)
    ];

    SystemicClearingSpec {
        liquid_buffers: e,
        illiquid_holdings: x,
        initial_prices: vec![10.0, 10.0],
        interbank_liabilities: l,
        external_liabilities: l_ext,
        liquid_recovery_alpha: vec![0.80, 0.90, 0.85, 0.88, 0.95],
        illiquid_recovery_beta: vec![0.75, 0.85, 0.80, 0.82, 0.90],
        liquidation_weights: vec![
            vec![1.0, 1.0],
            vec![0.9, 0.8],
            vec![1.0, 0.85],
            vec![0.95, 1.0],
            vec![1.0, 1.0],
        ],
        leverage_caps: vec![None, None, Some(1.60), Some(1.30), Some(10.0)],
        interbank_risk_weight: 1.0,
        impact_model: PriceImpactModel::Exponential,
        impact_gamma: vec![0.025, 0.030],
        linear_price_floor_fraction: 0.0,
        ccp_waterfall: Some(CcpWaterfallSpec {
            member_default_loss: vec![85.0, 20.0, 15.0, 15.0, 10.0],
            initial_margin: vec![25.0, 15.0, 12.0, 12.0, 10.0],
            default_fund: vec![12.0, 6.0, 5.0, 5.0, 4.0],
            vmgh_eligible_gains: vec![5.0, 4.0, 3.0, 2.0, 2.0],
            vmgh_haircut_cap: 0.75,
            skin_in_the_game: 8.0,
            assessment_caps: vec![10.0, 5.0, 4.0, 4.0, 3.0],
            vmgh_placement,
        }),
    }
}

#[test]
fn test_2_flow_of_funds_conservation_across_topologies_regimes_and_ccp() {
    let cfg = SystemicClearingConfig::default();

    // 2a. Verify all 3 VMGH waterfall placements AND all 4 active regimes simultaneously.
    for placement in [
        VmghPlacement::AfterDefaulterIm,
        VmghPlacement::BeforeMutualization,
        VmghPlacement::AfterAssessmentCalls,
    ] {
        let spec = build_rich_coupled_spec(placement);
        let rep = try_solve_systemic_clearing_firesale(&spec, &cfg).unwrap();

        assert_flow_of_funds_conservation(&spec, &rep.greatest, 1e-12);
        assert_flow_of_funds_conservation(&spec, &rep.least, 1e-12);

        // Verify all 4 regimes appear in the Greatest equilibrium.
        assert_eq!(rep.greatest.regimes[0], NodeRegime::Defaulting);
        assert_eq!(
            rep.greatest.regimes[1],
            NodeRegime::SolventPartialLiquidation {
                driver: LiquidationDriver::CashShortfall
            }
        );
        assert_eq!(
            rep.greatest.regimes[2],
            NodeRegime::SolventPartialLiquidation {
                driver: LiquidationDriver::LeverageCap
            }
        );
        assert_eq!(rep.greatest.regimes[3], NodeRegime::SolventFullLiquidation);
        assert_eq!(rep.greatest.regimes[4], NodeRegime::SolventNoLiquidation);

        // Verify CCP waterfall accounting identity:
        // total_defaulter_loss == IM + VMGH + def_DF + SITG + surv_DF + assess + uncovered.
        let ccp = rep.greatest.ccp_outcome.as_ref().unwrap();
        let ccp_sum = ccp.defaulter_im_used
            + ccp.vmgh_used
            + ccp.defaulter_df_used
            + ccp.ccp_sitg_used
            + ccp.surviving_df_mutualized
            + ccp.assessment_calls_used
            + ccp.uncovered_ccp_loss;
        assert!(
            (ccp.total_defaulter_loss - ccp_sum).abs() < 1e-12,
            "CCP waterfall accounting mismatch for {placement:?}: {} vs {}",
            ccp.total_defaulter_loss,
            ccp_sum
        );
        assert!(ccp.surviving_df_mutualized > 0.0);
        assert!(ccp.assessment_calls_used > 0.0);
        assert!(ccp.vmgh_used > 0.0);
    }

    // 2b. Extreme CCP cascade where surviving member CCP call EXCEEDS liquid buffer (tau_j > e_j)
    // and triggers a second-round member default! Conservation must STILL hold to < 1e-12.
    let mut extreme = build_rich_coupled_spec(VmghPlacement::AfterDefaulterIm);
    extreme.liquid_buffers[1] = 2.0; // smaller than CCP charge => tau_debt > 0!
    extreme.ccp_waterfall.as_mut().unwrap().member_default_loss[0] = 180.0;
    extreme.ccp_waterfall.as_mut().unwrap().assessment_caps = vec![40.0; 5];
    let rep_ext = try_solve_systemic_clearing_firesale(&extreme, &cfg).unwrap();
    assert_flow_of_funds_conservation(&extreme, &rep_ext.greatest, 1e-12);
    assert_flow_of_funds_conservation(&extreme, &rep_ext.least, 1e-12);
    // Confirm second-round default occurred beyond Node 0.
    let def_count = rep_ext
        .greatest
        .regimes
        .iter()
        .filter(|&&r| r == NodeRegime::Defaulting)
        .count();
    assert!(
        def_count >= 2,
        "expected CCP-triggered cascade default, got {def_count}"
    );

    // 2c. Clipped-linear impact model with one unclipped asset and one floor-clipped asset.
    let mut linear = build_rich_coupled_spec(VmghPlacement::BeforeMutualization);
    linear.impact_model = PriceImpactModel::ClippedLinear;
    linear.linear_price_floor_fraction = 0.25;
    linear.impact_gamma = vec![0.03, 0.35]; // Asset 1 hits 0.25 floor!
    let rep_lin = try_solve_systemic_clearing_firesale(&linear, &cfg).unwrap();
    assert!(
        (rep_lin.greatest.clearing_prices[1] - 2.5).abs() < 1e-12,
        "asset 1 should clip at floor 0.25 * 10 = 2.5, got {}",
        rep_lin.greatest.clearing_prices[1]
    );
    assert_flow_of_funds_conservation(&linear, &rep_lin.greatest, 1e-12);
    assert_flow_of_funds_conservation(&linear, &rep_lin.least, 1e-12);

    // 2d. Dual2 conservation: primal AND 1st/2nd derivatives of flow_of_funds_residual are 0!
    let base = build_rich_coupled_spec(VmghPlacement::AfterDefaulterIm);
    let mut d2_spec: SystemicClearingSpec<Dual2<3>> = convert_spec(&base, Dual2::from_f64);
    d2_spec.liquid_buffers[1] = Dual2::variable(base.liquid_buffers[1], 0);
    d2_spec.impact_gamma[0] = Dual2::variable(base.impact_gamma[0], 1);
    d2_spec.ccp_waterfall.as_mut().unwrap().initial_margin[0] =
        Dual2::variable(base.ccp_waterfall.as_ref().unwrap().initial_margin[0], 2);
    let rep_d2 = try_solve_systemic_clearing_firesale(&d2_spec, &cfg).unwrap();
    let res = rep_d2.greatest.flow_of_funds_residual;
    assert!(res.val().abs() < 1e-12);
    for k in 0..3 {
        assert!(res.d1[k].abs() < 1e-11, "d1[{k}] = {:.3e}", res.d1[k]);
        for (l, &d2_kl) in res.d2[k].iter().enumerate() {
            assert!(d2_kl.abs() < 1e-10, "d2[{k}][{l}] = {d2_kl:.3e}");
        }
    }
}

// ============================================================================
// Test 3: Rogers-Veraart Bistable Multiplicity & L = 0 Single-Asset 1D Brent/IFT
// ============================================================================

#[test]
fn test_3_rogers_veraart_bistable_multiplicity_and_1d_brent_ift_reduction() {
    let cfg = SystemicClearingConfig::default();

    // 3a. Exact analytical 2-bank Rogers-Veraart bistable cycle:
    // L_{01} = L_{10} = 100, l_ext = [20, 20] => bar_p = 120, Pi = 5/6.
    // e = [25, 25], alpha = [0.5, 0.5].
    // Greatest equilibrium: both solvent, p^* = [120, 120].
    // Least equilibrium: both default, p_* = alpha * e / (1 - alpha * 5/6) = 12.5 / (7/12) = 150/7.
    let rv_spec = SystemicClearingSpec {
        liquid_buffers: vec![25.0, 25.0],
        illiquid_holdings: Vec::new(),
        initial_prices: Vec::new(),
        interbank_liabilities: vec![vec![0.0, 100.0], vec![100.0, 0.0]],
        external_liabilities: vec![20.0, 20.0],
        liquid_recovery_alpha: vec![0.5, 0.5],
        illiquid_recovery_beta: vec![1.0, 1.0],
        liquidation_weights: Vec::new(),
        leverage_caps: Vec::new(),
        interbank_risk_weight: 1.0,
        impact_model: PriceImpactModel::Exponential,
        impact_gamma: Vec::new(),
        linear_price_floor_fraction: 0.0,
        ccp_waterfall: None,
    };
    let rep_rv = try_solve_systemic_clearing_firesale(&rv_spec, &cfg).unwrap();
    let p_least_exact = 150.0 / 7.0;
    let gap_exact = 2.0 * (120.0 - p_least_exact);

    assert!(rep_rv.has_multiple_equilibria);
    for i in 0..2 {
        assert!((rep_rv.greatest.payments[i] - 120.0).abs() < 1e-13);
        assert!((rep_rv.least.payments[i] - p_least_exact).abs() < 1e-13);
        assert_eq!(rep_rv.greatest.regimes[i], NodeRegime::SolventNoLiquidation);
        assert_eq!(rep_rv.least.regimes[i], NodeRegime::Defaulting);
    }
    assert!((rep_rv.multiplicity_gap_l1 - gap_exact).abs() < 1e-12);
    assert_flow_of_funds_conservation(&rv_spec, &rep_rv.greatest, 1e-12);
    assert_flow_of_funds_conservation(&rv_spec, &rep_rv.least, 1e-12);

    // Check analytical 1st & 2nd derivatives of the Least equilibrium wrt symmetric (e, alpha):
    // p_*(e, alpha) = alpha * e / (1 - (5/6)*alpha).
    let mut rv_d2: SystemicClearingSpec<Dual2<2>> = convert_spec(&rv_spec, Dual2::from_f64);
    rv_d2.liquid_buffers = vec![Dual2::variable(25.0, 0); 2];
    rv_d2.liquid_recovery_alpha = vec![Dual2::variable(0.5, 1); 2];
    let rep_rv_d2 = try_solve_systemic_clearing_firesale(&rv_d2, &cfg).unwrap();
    let pi = 5.0 / 6.0;
    let denom = 1.0 - 0.5 * pi; // 7/12
    let dp_de = 0.5 / denom; // 6/7
    let dp_da = 25.0 / (denom * denom); // 3600/49
    let d2p_de_da = 1.0 / (denom * denom); // 144/49
    let d2p_da2 = 2.0 * 25.0 * pi / (denom * denom * denom);
    let p0_least = rep_rv_d2.least.payments[0];
    assert!((p0_least.d1[0] - dp_de).abs() < 1e-12);
    assert!((p0_least.d1[1] - dp_da).abs() < 1e-12);
    assert!((p0_least.d2[0][0]).abs() < 1e-12);
    assert!((p0_least.d2[0][1] - d2p_de_da).abs() < 1e-11);
    assert!((p0_least.d2[1][1] - d2p_da2).abs() < 1e-10);
    // Greatest equilibrium is locally constant wrt alpha and e (solvent), so multiplicity_gap_l1
    // has exact opposite derivatives of 2 * p_least!
    assert!((rep_rv_d2.multiplicity_gap_l1.d1[0] + 2.0 * dp_de).abs() < 1e-12);
    assert!((rep_rv_d2.multiplicity_gap_l1.d1[1] + 2.0 * dp_da).abs() < 1e-11);

    // 3b. Fire-sale-induced multiplicity (overlapping portfolio + Rogers-Veraart):
    // At high price S^* both banks stay solvent; at depressed price S_* both default & dump 100%.
    let fs_bistable = SystemicClearingSpec {
        liquid_buffers: vec![2.0, 2.0],
        illiquid_holdings: vec![vec![5.0], vec![5.0]],
        initial_prices: vec![10.0],
        interbank_liabilities: vec![vec![0.0, 50.0], vec![50.0, 0.0]],
        external_liabilities: vec![15.0, 15.0],
        liquid_recovery_alpha: vec![0.6, 0.6],
        illiquid_recovery_beta: vec![0.6, 0.6],
        liquidation_weights: Vec::new(),
        leverage_caps: Vec::new(),
        interbank_risk_weight: 1.0,
        impact_model: PriceImpactModel::Exponential,
        impact_gamma: vec![0.12],
        linear_price_floor_fraction: 0.0,
        ccp_waterfall: None,
    };
    let rep_fs_bi = try_solve_systemic_clearing_firesale(&fs_bistable, &cfg).unwrap();
    assert!(rep_fs_bi.has_multiple_equilibria);
    assert!(rep_fs_bi.greatest.clearing_prices[0] > rep_fs_bi.least.clearing_prices[0] + 1.0);
    assert!(rep_fs_bi.greatest.payments[0] > rep_fs_bi.least.payments[0] + 10.0);
    assert_flow_of_funds_conservation(&fs_bistable, &rep_fs_bi.greatest, 1e-12);
    assert_flow_of_funds_conservation(&fs_bistable, &rep_fs_bi.least, 1e-12);

    // 3c. L = 0 single-asset multi-bank fire-sale reduction matching independent 1D Brent + try_ift_lift_1d!
    // 3 institutions with L = 0:
    // - Bank 0: Defaulting (e_0=5, l_ext=40, X_0=2 => max assets 5+20=25 < 40 => theta_0 = 1)
    // - Bank 1: Interior cash-shortfall liquidating (e_1=10, l_ext=22, X_1=3 => shortfall=12, theta_1 = 12/(3*S))
    // - Bank 2: Interior cash-shortfall liquidating (e_2=8, l_ext=17, X_2=2.5 => shortfall=9, theta_2 = 9/(2.5*S))
    // Aggregate liquidated volume Q(S) = X_0 + (l_ext_1 - e_1)/S + (l_ext_2 - e_2)/S.
    // 1D fixed-point equation: f(S) = S - S_0 * exp(-gamma * Q(S)) = 0.
    let l0_spec = SystemicClearingSpec {
        liquid_buffers: vec![5.0, 10.0, 8.0],
        illiquid_holdings: vec![vec![2.0], vec![3.0], vec![2.5]],
        initial_prices: vec![10.0],
        interbank_liabilities: vec![vec![0.0; 3]; 3],
        external_liabilities: vec![40.0, 22.0, 17.0],
        liquid_recovery_alpha: vec![0.85, 1.0, 1.0],
        illiquid_recovery_beta: vec![0.80, 1.0, 1.0],
        liquidation_weights: Vec::new(),
        leverage_caps: Vec::new(),
        interbank_risk_weight: 1.0,
        impact_model: PriceImpactModel::Exponential,
        impact_gamma: vec![0.06],
        linear_price_floor_fraction: 0.0,
        ccp_waterfall: None,
    };

    // Solve 1D scalar equation independently via ql_math::brent_solve + ql_ad::try_ift_lift_1d in Dual2<4>
    // seeded on (e_1, X_0, S_0, gamma).
    let s0_f = 10.0_f64;
    let g_f = 0.06_f64;
    let x0_f = 2.0_f64;
    let delta_f = (22.0 - 10.0) + (17.0 - 8.0); // 21.0
    let s_brent = brent_solve(
        |s| s - s0_f * (-g_f * (x0_f + delta_f / s)).exp(),
        4.0,
        s0_f,
        1e-14,
        100,
    )
    .expect("1D Brent root must converge");

    let e1_d2 = Dual2::<4>::variable(10.0, 0);
    let x0_d2 = Dual2::<4>::variable(2.0, 1);
    let s0_d2 = Dual2::<4>::variable(10.0, 2);
    let g_d2 = Dual2::<4>::variable(0.06, 3);
    let delta_d2 = (Dual2::from_f64(22.0) - e1_d2) + Dual2::from_f64(17.0 - 8.0);

    // f(S) = S - S_0 * exp(-gamma * (X_0 + delta / S))
    // f'(S) = 1 - S_0 * exp(-gamma * Q) * (gamma * delta / S^2)
    // f''(S) = S_0 * exp(-gamma * Q) * (gamma * delta / S^3) * (2 - gamma * delta / S)
    let s_const = Dual2::<4>::from_f64(s_brent);
    let q_at = x0_d2 + delta_d2 / s_const;
    let p_at = s0_d2 * (-g_d2 * q_at).exp();
    let f_s = Dual2::one() - p_at * (g_d2 * delta_d2 / (s_const * s_const));
    let f_ss = p_at.val()
        * (g_f * delta_f / (s_brent * s_brent * s_brent))
        * (2.0 - g_f * delta_f / s_brent);
    let s_ift_1d = try_ift_lift_1d(
        s_brent,
        |s| s - s0_d2 * (-g_d2 * (x0_d2 + delta_d2 / s)).exp(),
        f_s,
        f_ss,
    )
    .expect("1D IFT lift must succeed");

    // Solve with our full multi-asset network Active-Regime Newton-IFT engine in Dual2<4>.
    let mut l0_d2: SystemicClearingSpec<Dual2<4>> = convert_spec(&l0_spec, Dual2::from_f64);
    l0_d2.liquid_buffers[1] = e1_d2;
    l0_d2.illiquid_holdings[0][0] = x0_d2;
    l0_d2.initial_prices[0] = s0_d2;
    l0_d2.impact_gamma[0] = g_d2;

    let rep_l0 = try_solve_systemic_clearing_firesale(&l0_d2, &cfg).unwrap();
    let s_net = rep_l0.greatest.clearing_prices[0];

    assert!((s_net.val() - s_ift_1d.val()).abs() < 1e-13);
    for k in 0..4 {
        assert!(
            (s_net.d1[k] - s_ift_1d.d1[k]).abs() < 1e-12,
            "1D IFT d1[{k}] mismatch: net={}, 1d={}",
            s_net.d1[k],
            s_ift_1d.d1[k]
        );
        for l in 0..4 {
            assert!(
                (s_net.d2[k][l] - s_ift_1d.d2[k][l]).abs() < 1e-11,
                "1D IFT d2[{k}][{l}] mismatch: net={}, 1d={}",
                s_net.d2[k][l],
                s_ift_1d.d2[k][l]
            );
        }
    }
}

// ============================================================================
// Test 4: Dual, Dual2, TapeVar Active-Regime IFT vs Central FD Across All
// Parameters (e, L, X, S_0, gamma, alpha, beta, IM, DF), Differential DebtRank,
// DegenerateRegimeBoundary Detection, and TapeScope::rollback_on_err Zero-Leak
// ============================================================================

#[test]
fn test_4_dual_dual2_tapevar_ift_vs_central_fd_all_parameters() {
    let cfg = SystemicClearingConfig::default();
    let base = build_rich_coupled_spec(VmghPlacement::AfterDefaulterIm);

    // 10-parameter vector spanning ALL required families:
    // 0: e_1 (buffer of CashShortfall liquidator)
    // 1: L_{0,2} (interbank liability from defaulter to LeverageCap liquidator)
    // 2: X_{2,0} (overlapping illiquid holding)
    // 3: S_{0,0} (pre-shock asset price)
    // 4: gamma_0 (fire-sale impact coefficient)
    // 5: alpha_0 (Rogers-Veraart liquid recovery efficiency)
    // 6: beta_0  (Rogers-Veraart illiquid recovery efficiency)
    // 7: IM_0    (CCP defaulter initial margin)
    // 8: DF_0    (CCP defaulter default fund)
    // 9: DF_1    (CCP surviving member default fund)
    let mutate_param = |spec: &mut SystemicClearingSpec<f64>, p_idx: usize, delta: f64| match p_idx
    {
        0 => spec.liquid_buffers[1] += delta,
        1 => spec.interbank_liabilities[0][2] += delta,
        2 => spec.illiquid_holdings[2][0] += delta,
        3 => spec.initial_prices[0] += delta,
        4 => spec.impact_gamma[0] += delta,
        5 => spec.liquid_recovery_alpha[0] += delta,
        6 => spec.illiquid_recovery_beta[0] += delta,
        7 => spec.ccp_waterfall.as_mut().unwrap().initial_margin[0] += delta,
        8 => spec.ccp_waterfall.as_mut().unwrap().default_fund[0] += delta,
        9 => spec.ccp_waterfall.as_mut().unwrap().default_fund[1] += delta,
        _ => unreachable!(),
    };

    fn seed_jet<T: Real>(
        base_s: &SystemicClearingSpec<f64>,
        var: impl Fn(f64, usize) -> T,
    ) -> SystemicClearingSpec<T> {
        let mut s = convert_spec(base_s, T::from_f64);
        s.liquid_buffers[1] = var(base_s.liquid_buffers[1], 0);
        s.interbank_liabilities[0][2] = var(base_s.interbank_liabilities[0][2], 1);
        s.illiquid_holdings[2][0] = var(base_s.illiquid_holdings[2][0], 2);
        s.initial_prices[0] = var(base_s.initial_prices[0], 3);
        s.impact_gamma[0] = var(base_s.impact_gamma[0], 4);
        s.liquid_recovery_alpha[0] = var(base_s.liquid_recovery_alpha[0], 5);
        s.illiquid_recovery_beta[0] = var(base_s.illiquid_recovery_beta[0], 6);
        let c0 = base_s.ccp_waterfall.as_ref().unwrap();
        let c = s.ccp_waterfall.as_mut().unwrap();
        c.initial_margin[0] = var(c0.initial_margin[0], 7);
        c.default_fund[0] = var(c0.default_fund[0], 8);
        c.default_fund[1] = var(c0.default_fund[1], 9);
        s
    }

    // Evaluate Dual<10> and Dual2<10>.
    let rep_d1 =
        try_solve_systemic_clearing_firesale(&seed_jet(&base, Dual::<10>::variable), &cfg).unwrap();
    let rep_d2 =
        try_solve_systemic_clearing_firesale(&seed_jet(&base, Dual2::<10>::variable), &cfg)
            .unwrap();

    // Evaluate reverse-mode TapeVar<f64> (1st-order gradient).
    let (tape_loss_val, tape_grad) = {
        let _guard = TapeScope::guard();
        let mut s_tape: SystemicClearingSpec<TapeVar<f64>> = convert_spec(&base, TapeVar::from_f64);
        let vars = TapeScope::with_active(|t| {
            let c0 = base.ccp_waterfall.as_ref().unwrap();
            let v0 = t.input(base.liquid_buffers[1]);
            let v1 = t.input(base.interbank_liabilities[0][2]);
            let v2 = t.input(base.illiquid_holdings[2][0]);
            let v3 = t.input(base.initial_prices[0]);
            let v4 = t.input(base.impact_gamma[0]);
            let v5 = t.input(base.liquid_recovery_alpha[0]);
            let v6 = t.input(base.illiquid_recovery_beta[0]);
            let v7 = t.input(c0.initial_margin[0]);
            let v8 = t.input(c0.default_fund[0]);
            let v9 = t.input(c0.default_fund[1]);
            [v0, v1, v2, v3, v4, v5, v6, v7, v8, v9]
        });
        s_tape.liquid_buffers[1] = vars[0];
        s_tape.interbank_liabilities[0][2] = vars[1];
        s_tape.illiquid_holdings[2][0] = vars[2];
        s_tape.initial_prices[0] = vars[3];
        s_tape.impact_gamma[0] = vars[4];
        s_tape.liquid_recovery_alpha[0] = vars[5];
        s_tape.illiquid_recovery_beta[0] = vars[6];
        {
            let c = s_tape.ccp_waterfall.as_mut().unwrap();
            c.initial_margin[0] = vars[7];
            c.default_fund[0] = vars[8];
            c.default_fund[1] = vars[9];
        }
        let rep_t = try_solve_systemic_clearing_firesale(&s_tape, &cfg).unwrap();
        let adj = TapeScope::gradient_from(rep_t.greatest.total_systemic_loss);
        let grad: Vec<f64> = vars.iter().map(|&v| adj.gradient(v)).collect();
        (rep_t.greatest.total_systemic_loss.val(), grad)
    };

    // Evaluate reverse-mode TapeVar<f64> with Hessian enabled (2nd-order).
    let (tape_h_grad, tape_hess) = {
        let _guard = TapeScope::guard_with_hessian();
        let mut s_tape: SystemicClearingSpec<TapeVar<f64>> = convert_spec(&base, TapeVar::from_f64);
        let vars = TapeScope::with_active(|t| {
            let c0 = base.ccp_waterfall.as_ref().unwrap();
            vec![
                t.input(base.liquid_buffers[1]),
                t.input(base.impact_gamma[0]),
                t.input(base.liquid_recovery_alpha[0]),
                t.input(c0.default_fund[1]),
            ]
        });
        s_tape.liquid_buffers[1] = vars[0];
        s_tape.impact_gamma[0] = vars[1];
        s_tape.liquid_recovery_alpha[0] = vars[2];
        s_tape.ccp_waterfall.as_mut().unwrap().default_fund[1] = vars[3];
        let rep_t = try_solve_systemic_clearing_firesale(&s_tape, &cfg).unwrap();
        let (_, g, h) = TapeScope::with_active(|t| {
            t.value_grad_and_hessian(&rep_t.greatest.total_systemic_loss, &vars)
        });
        (g, h)
    };

    let loss_d1 = rep_d1.greatest.total_systemic_loss;
    let loss_d2 = rep_d2.greatest.total_systemic_loss;
    let p0_d2 = rep_d2.greatest.payments[0];
    let s0_d2 = rep_d2.greatest.clearing_prices[0];
    assert!((tape_loss_val - loss_d1.val()).abs() < 1e-13);

    // Compare ALL 10 1st derivatives (Dual == Dual2 == TapeVar == Central FD) and diagonal 2nd derivatives.
    let h_steps = [1e-4, 1e-4, 1e-4, 1e-4, 1e-5, 1e-4, 1e-4, 1e-4, 1e-4, 1e-4];
    let f0 = try_solve_systemic_clearing_firesale(&base, &cfg)
        .unwrap()
        .greatest;
    for k in 0..10 {
        let h = h_steps[k];
        let mut sp = base.clone();
        let mut sm = base.clone();
        mutate_param(&mut sp, k, h);
        mutate_param(&mut sm, k, -h);
        let rp = try_solve_systemic_clearing_firesale(&sp, &cfg)
            .unwrap()
            .greatest;
        let rm = try_solve_systemic_clearing_firesale(&sm, &cfg)
            .unwrap()
            .greatest;

        let fd1_loss = (rp.total_systemic_loss - rm.total_systemic_loss) / (2.0 * h);
        let fd2_loss = (rp.total_systemic_loss - 2.0 * f0.total_systemic_loss
            + rm.total_systemic_loss)
            / (h * h);
        let fd1_s0 = (rp.clearing_prices[0] - rm.clearing_prices[0]) / (2.0 * h);
        let fd1_p0 = (rp.payments[0] - rm.payments[0]) / (2.0 * h);

        let scale1 = 1.0_f64.max(fd1_loss.abs());
        assert!(
            (loss_d1.d[k] - loss_d2.d1[k]).abs() < 1e-12 * scale1,
            "param {k}: Dual vs Dual2 mismatch"
        );
        assert!(
            (tape_grad[k] - loss_d2.d1[k]).abs() < 1e-12 * scale1,
            "param {k}: TapeVar vs Dual2 mismatch: tape={}, d2={}",
            tape_grad[k],
            loss_d2.d1[k]
        );
        assert!(
            (loss_d2.d1[k] - fd1_loss).abs() < 1e-6 * scale1,
            "param {k}: d1_loss mismatch: ad={}, fd={}",
            loss_d2.d1[k],
            fd1_loss
        );
        assert!(
            (s0_d2.d1[k] - fd1_s0).abs() < 1e-6 * 1.0_f64.max(fd1_s0.abs()),
            "param {k}: d1_s0 mismatch: ad={}, fd={}",
            s0_d2.d1[k],
            fd1_s0
        );
        assert!(
            (p0_d2.d1[k] - fd1_p0).abs() < 1e-6 * 1.0_f64.max(fd1_p0.abs()),
            "param {k}: d1_p0 mismatch: ad={}, fd={}",
            p0_d2.d1[k],
            fd1_p0
        );

        let scale2 = 1.0_f64.max(loss_d2.d2[k][k].abs()).max(fd2_loss.abs());
        assert!(
            (loss_d2.d2[k][k] - fd2_loss).abs() < 1e-4 * scale2,
            "param {k}: d2_loss mismatch: ad={}, fd={}",
            loss_d2.d2[k][k],
            fd2_loss
        );
    }

    // Check cross-Hessian entries (e.g. (e_1, gamma_0), (gamma_0, alpha_0), (e_1, DF_1))
    // across Dual2, reverse-mode TapeVar Hessian, AND 4-point central FD!
    let sub_map = [0usize, 4, 5, 9];
    for (a_sub, &pa) in sub_map.iter().enumerate() {
        assert!((tape_h_grad[a_sub] - loss_d2.d1[pa]).abs() < 1e-12);
        for (b_sub, &pb) in sub_map.iter().enumerate() {
            let scale = 1.0_f64.max(loss_d2.d2[pa][pb].abs());
            assert!(
                (tape_hess[a_sub][b_sub] - loss_d2.d2[pa][pb]).abs() < 1e-10 * scale,
                "TapeVar Hessian vs Dual2 mismatch at ({pa},{pb}): tape={}, d2={}",
                tape_hess[a_sub][b_sub],
                loss_d2.d2[pa][pb]
            );
            if b_sub > a_sub {
                let ha = h_steps[pa];
                let hb = h_steps[pb];
                let eval = |da: f64, db: f64| -> f64 {
                    let mut sp = base.clone();
                    mutate_param(&mut sp, pa, da);
                    mutate_param(&mut sp, pb, db);
                    try_solve_systemic_clearing_firesale(&sp, &cfg)
                        .unwrap()
                        .greatest
                        .total_systemic_loss
                };
                let fd_cross = (eval(ha, hb) - eval(ha, -hb) - eval(-ha, hb) + eval(-ha, -hb))
                    / (4.0 * ha * hb);
                assert!(
                    (loss_d2.d2[pa][pb] - fd_cross).abs() < 1e-4 * scale.max(fd_cross.abs()),
                    "cross-Hessian ({pa},{pb}) mismatch: ad={}, fd={}",
                    loss_d2.d2[pa][pb],
                    fd_cross
                );
            }
        }
    }

    // Check try_compute_differential_debtrank matches Dual2 & central FD!
    let dr = try_compute_differential_debtrank(&base, ClearingEquilibriumBranch::Greatest, &cfg)
        .unwrap();
    assert!((dr.d_systemic_loss_d_buffer[1] - loss_d2.d1[0]).abs() < 1e-12);
    assert!((dr.d2_systemic_loss_d_buffer2[1][1] - loss_d2.d2[0][0]).abs() < 1e-11);
    assert!((dr.d_prices_d_impact_gamma[0][0] - s0_d2.d1[4]).abs() < 1e-12);
    assert!((dr.d2_prices_d_impact_gamma2[0][0] - s0_d2.d2[4][4]).abs() < 1e-11);
    assert!((dr.d_systemic_loss_d_im.as_ref().unwrap()[0] - loss_d2.d1[7]).abs() < 1e-12);
    assert!((dr.d_systemic_loss_d_df.as_ref().unwrap()[0] - loss_d2.d1[8]).abs() < 1e-12);
    assert!((dr.d_systemic_loss_d_df.as_ref().unwrap()[1] - loss_d2.d1[9]).abs() < 1e-12);

    // Check off-diagonal DebtRank buffer Hessian d^2 L_sys / (de_0 de_1) vs central FD.
    let h = 1e-4;
    let eval_e01 = |d0: f64, d1: f64| -> f64 {
        let mut s = base.clone();
        s.liquid_buffers[0] += d0;
        s.liquid_buffers[1] += d1;
        try_solve_systemic_clearing_firesale(&s, &cfg)
            .unwrap()
            .greatest
            .total_systemic_loss
    };
    let fd_h01 =
        (eval_e01(h, h) - eval_e01(h, -h) - eval_e01(-h, h) + eval_e01(-h, -h)) / (4.0 * h * h);
    assert!(
        (dr.d2_systemic_loss_d_buffer2[0][1] - fd_h01).abs() < 1e-5 * 1.0_f64.max(fd_h01.abs()),
        "DebtRank H[0][1] mismatch: dr={}, fd={}",
        dr.d2_systemic_loss_d_buffer2[0][1],
        fd_h01
    );
    assert!(
        (dr.d2_systemic_loss_d_buffer2[0][1] - dr.d2_systemic_loss_d_buffer2[1][0]).abs() < 1e-13
    );

    // Check SITG sensitivity vs central FD.
    let mut sp_sitg = base.clone();
    let mut sm_sitg = base.clone();
    sp_sitg.ccp_waterfall.as_mut().unwrap().skin_in_the_game += h;
    sm_sitg.ccp_waterfall.as_mut().unwrap().skin_in_the_game -= h;
    let fd_sitg = (try_solve_systemic_clearing_firesale(&sp_sitg, &cfg)
        .unwrap()
        .greatest
        .total_systemic_loss
        - try_solve_systemic_clearing_firesale(&sm_sitg, &cfg)
            .unwrap()
            .greatest
            .total_systemic_loss)
        / (2.0 * h);
    assert!((dr.d_systemic_loss_d_sitg.unwrap() - fd_sitg).abs() < 1e-6);

    // Check right-hand SITG sensitivity at SITG = 0.0 (boundary of non-negativity).
    let mut zero_sitg = base.clone();
    zero_sitg.ccp_waterfall.as_mut().unwrap().skin_in_the_game = 0.0;
    let dr_z =
        try_compute_differential_debtrank(&zero_sitg, ClearingEquilibriumBranch::Greatest, &cfg)
            .unwrap();
    let mut zero_sitg_p = zero_sitg.clone();
    zero_sitg_p.ccp_waterfall.as_mut().unwrap().skin_in_the_game = h;
    let fd_sitg_right = (try_solve_systemic_clearing_firesale(&zero_sitg_p, &cfg)
        .unwrap()
        .greatest
        .total_systemic_loss
        - try_solve_systemic_clearing_firesale(&zero_sitg, &cfg)
            .unwrap()
            .greatest
            .total_systemic_loss)
        / h;
    assert!(
        (dr_z.d_systemic_loss_d_sitg.unwrap() - fd_sitg_right).abs() < 1e-4,
        "SITG=0 right-hand derivative mismatch: ad={}, fd={}",
        dr_z.d_systemic_loss_d_sitg.unwrap(),
        fd_sitg_right
    );

    // Check Differential DebtRank with M == 0 and no CCP (Rogers-Veraart Least branch).
    let rv_m0 = SystemicClearingSpec {
        liquid_buffers: vec![25.0, 25.0],
        illiquid_holdings: Vec::new(),
        initial_prices: Vec::new(),
        interbank_liabilities: vec![vec![0.0, 100.0], vec![100.0, 0.0]],
        external_liabilities: vec![20.0, 20.0],
        liquid_recovery_alpha: vec![0.5, 0.5],
        illiquid_recovery_beta: vec![1.0, 1.0],
        liquidation_weights: Vec::new(),
        leverage_caps: Vec::new(),
        interbank_risk_weight: 1.0,
        impact_model: PriceImpactModel::Exponential,
        impact_gamma: Vec::new(),
        linear_price_floor_fraction: 0.0,
        ccp_waterfall: None,
    };
    let dr_rv =
        try_compute_differential_debtrank(&rv_m0, ClearingEquilibriumBranch::Least, &cfg).unwrap();
    // L_sys = sum_i (bar_p_i - p_i), with dp_0/de_0 = 6/7 * (1/(1 + 5/12))? Exact:
    // (I - (5/12) J_off)^{-1} * 0.5 = (1 / (1 - 25/144)) * [[1, 5/12], [5/12, 1]] * 0.5
    // Column sum = 0.5 / (1 - 5/12) = 6/7 => d(L_sys)/d(e_0) = -6/7!
    assert!((dr_rv.d_systemic_loss_d_buffer[0] + 6.0 / 7.0).abs() < 1e-12);
    assert!(dr_rv.d2_systemic_loss_d_buffer2[0][0].abs() < 1e-12);
    assert!(dr_rv.d_prices_d_impact_gamma.is_empty());
    assert!(dr_rv.d_systemic_loss_d_im.is_none());
}

#[test]
fn test_4b_degenerate_regime_boundary_and_tape_rollback_zero_leak() {
    let cfg = SystemicClearingConfig::default();

    // 1. Solvency threshold kink: single bank with e = l_ext = 50 (E_0 == 0 exact!).
    let solv_kink_f64 = base_eisenberg_noe_spec(vec![50.0], vec![vec![0.0]], vec![50.0]);
    // Primal f64 succeeds and flags at_degenerate_regime_boundary = true!
    let rep_primal = try_solve_systemic_clearing_firesale(&solv_kink_f64, &cfg).unwrap();
    assert!(rep_primal.greatest.at_degenerate_regime_boundary);
    assert!(rep_primal.greatest.min_regime_margin < 1e-12);

    // AD Dual<1> MUST reject with DegenerateRegimeBoundary!
    let mut solv_kink_d1: SystemicClearingSpec<Dual<1>> =
        convert_spec(&solv_kink_f64, Dual::from_f64);
    solv_kink_d1.liquid_buffers[0] = Dual::variable(50.0, 0);
    let err = try_solve_systemic_clearing_firesale(&solv_kink_d1, &cfg).unwrap_err();
    assert!(
        matches!(
            err,
            SystemicClearingError::DegenerateRegimeBoundary {
                kind: "solvency_threshold",
                index: 0,
                ..
            }
        ),
        "unexpected error: {err:?}"
    );

    // 2. Liquidation lower-bound kink (theta_raw == 0): solvent bank with cash == bar_p and X > 0.
    let liq_kink_f64 = SystemicClearingSpec {
        liquid_buffers: vec![50.0],
        illiquid_holdings: vec![vec![2.0]],
        initial_prices: vec![10.0],
        interbank_liabilities: vec![vec![0.0]],
        external_liabilities: vec![50.0],
        liquid_recovery_alpha: vec![1.0],
        illiquid_recovery_beta: vec![1.0],
        liquidation_weights: Vec::new(),
        leverage_caps: Vec::new(),
        interbank_risk_weight: 1.0,
        impact_model: PriceImpactModel::Exponential,
        impact_gamma: vec![0.05],
        linear_price_floor_fraction: 0.0,
        ccp_waterfall: None,
    };
    let mut liq_kink_d1: SystemicClearingSpec<Dual<1>> =
        convert_spec(&liq_kink_f64, Dual::from_f64);
    liq_kink_d1.liquid_buffers[0] = Dual::variable(50.0, 0);
    let err_liq = try_solve_systemic_clearing_firesale(&liq_kink_d1, &cfg).unwrap_err();
    assert!(
        matches!(
            err_liq,
            SystemicClearingError::DegenerateRegimeBoundary {
                kind: "liquidation_lower_bound",
                index: 0,
                ..
            }
        ),
        "unexpected error: {err_liq:?}"
    );

    // 3. Clipped-linear price-floor kink: 1 - gamma * Q == floor_frac.
    // Bank 0 defaults and dumps Q = 4.0; gamma = 0.2, floor_frac = 0.2 => 1 - 0.8 = 0.2!
    let floor_kink_f64 = SystemicClearingSpec {
        liquid_buffers: vec![0.0],
        illiquid_holdings: vec![vec![4.0]],
        initial_prices: vec![10.0],
        interbank_liabilities: vec![vec![0.0]],
        external_liabilities: vec![100.0],
        liquid_recovery_alpha: vec![1.0],
        illiquid_recovery_beta: vec![1.0],
        liquidation_weights: Vec::new(),
        leverage_caps: Vec::new(),
        interbank_risk_weight: 1.0,
        impact_model: PriceImpactModel::ClippedLinear,
        impact_gamma: vec![0.2],
        linear_price_floor_fraction: 0.2,
        ccp_waterfall: None,
    };
    let mut floor_kink_d1: SystemicClearingSpec<Dual<1>> =
        convert_spec(&floor_kink_f64, Dual::from_f64);
    floor_kink_d1.impact_gamma[0] = Dual::variable(0.2, 0);
    let err_floor = try_solve_systemic_clearing_firesale(&floor_kink_d1, &cfg).unwrap_err();
    assert!(
        matches!(
            err_floor,
            SystemicClearingError::DegenerateRegimeBoundary {
                kind: "linear_price_floor",
                index: 0,
                ..
            }
        ),
        "unexpected error: {err_floor:?}"
    );

    // 4. CCP defaulter IM kink: c_0 == IM_0!
    let mut ccp_kink_f64 = build_rich_coupled_spec(VmghPlacement::AfterDefaulterIm);
    ccp_kink_f64.ccp_waterfall.as_mut().unwrap().initial_margin[0] = 85.0; // == member_default_loss[0]
    let err_ccp =
        try_compute_differential_debtrank(&ccp_kink_f64, ClearingEquilibriumBranch::Greatest, &cfg)
            .unwrap_err();
    assert!(
        matches!(
            err_ccp,
            SystemicClearingError::DegenerateRegimeBoundary {
                kind: "ccp_defaulter_im",
                index: 0,
                ..
            }
        ),
        "unexpected error: {err_ccp:?}"
    );

    // 5. Closed zero-leakage defaulting cycle triggers SingularJacobian on Least equilibrium.
    // 2 banks owing each other 100 with l_ext = 0, e = 0, alpha = 1 => Least is p_* = [0, 0]
    // with J_xi = [[1, -1], [-1, 1]] (rank 1, singular!).
    let singular_f64 = base_eisenberg_noe_spec(
        vec![0.0, 0.0],
        vec![vec![0.0, 100.0], vec![100.0, 0.0]],
        vec![0.0, 0.0],
    );
    let rep_sing_primal = try_solve_systemic_clearing_firesale(&singular_f64, &cfg).unwrap();
    assert!(rep_sing_primal.has_multiple_equilibria);
    assert!((rep_sing_primal.greatest.payments[0] - 100.0).abs() < 1e-12);
    assert!(rep_sing_primal.least.payments[0].abs() < 1e-12);
    let mut singular_d1: SystemicClearingSpec<Dual<1>> =
        convert_spec(&singular_f64, Dual::from_f64);
    singular_d1.liquid_buffers[0] = Dual::variable(0.0, 0);
    let err_sing =
        try_solve_systemic_clearing_branch(&singular_d1, ClearingEquilibriumBranch::Least, &cfg)
            .unwrap_err();
    assert!(
        matches!(err_sing, SystemicClearingError::SingularJacobian { .. }),
        "expected SingularJacobian, got {err_sing:?}"
    );

    // 6. TapeScope::rollback_on_err ZERO-LEAK verification across DegenerateRegimeBoundary,
    //    SingularJacobian, and InvalidInput failures while a live prefix computation is recorded!
    let _guard = TapeScope::guard();
    let prefix_x = TapeScope::with_active(|t| {
        let x = t.input(3.5);
        t.set_mark();
        x
    });
    let prefix_out = prefix_x * prefix_x + prefix_x * 2.0; // d(out)/dx = 2*3.5 + 2 = 9.0
    let (len_before, mark_before) = TapeScope::with_active(|t| (t.len(), t.mark()));

    // Trigger DegenerateRegimeBoundary with live TapeVar inputs!
    let mut tape_kink: SystemicClearingSpec<TapeVar<f64>> =
        convert_spec(&ccp_kink_f64, TapeVar::from_f64);
    tape_kink.liquid_buffers[1] = prefix_x; // active tape node!
    let res_kink = try_solve_systemic_clearing_firesale(&tape_kink, &cfg);
    assert!(matches!(
        res_kink,
        Err(SystemicClearingError::DegenerateRegimeBoundary { .. })
    ));

    let (len_after_kink, mark_after_kink) = TapeScope::with_active(|t| (t.len(), t.mark()));
    assert_eq!(
        len_after_kink, len_before,
        "tape leaked nodes on DegenerateRegimeBoundary"
    );
    assert_eq!(
        mark_after_kink, mark_before,
        "tape mark corrupted on DegenerateRegimeBoundary"
    );

    // Trigger InvalidInput with live TapeVar inputs!
    let mut tape_bad = tape_kink;
    tape_bad.interbank_liabilities[0][0] = TapeVar::from_f64(1.0); // violates L_ii == 0
    let res_bad =
        try_solve_systemic_clearing_branch(&tape_bad, ClearingEquilibriumBranch::Greatest, &cfg);
    assert!(matches!(
        res_bad,
        Err(SystemicClearingError::InvalidInput(_))
    ));

    let (len_after_bad, mark_after_bad) = TapeScope::with_active(|t| (t.len(), t.mark()));
    assert_eq!(
        len_after_bad, len_before,
        "tape leaked nodes on InvalidInput"
    );
    assert_eq!(
        mark_after_bad, mark_before,
        "tape mark corrupted on InvalidInput"
    );

    // Trigger SingularJacobian with live TapeVar inputs!
    let mut tape_sing: SystemicClearingSpec<TapeVar<f64>> =
        convert_spec(&singular_f64, TapeVar::from_f64);
    tape_sing.liquid_buffers[0] = prefix_x - 3.5; // primal 0.0, active tape node
    let (len_before_sing, mark_before_sing) = TapeScope::with_active(|t| (t.len(), t.mark()));
    let res_sing =
        try_solve_systemic_clearing_branch(&tape_sing, ClearingEquilibriumBranch::Least, &cfg);
    assert!(matches!(
        res_sing,
        Err(SystemicClearingError::SingularJacobian { .. })
    ));
    let (len_after_sing, mark_after_sing) = TapeScope::with_active(|t| (t.len(), t.mark()));
    assert_eq!(
        len_after_sing, len_before_sing,
        "tape leaked nodes on SingularJacobian"
    );
    assert_eq!(
        mark_after_sing, mark_before_sing,
        "tape mark corrupted on SingularJacobian"
    );

    // Verify prefix adjoint is completely intact!
    let adj = TapeScope::gradient_from(prefix_out);
    assert!((adj.gradient(prefix_x) - 9.0).abs() < 1e-14);
}

// ============================================================================
// Test 5: Parallel Rayon Stress Sweeps & Strict Contract Validation
// ============================================================================

#[test]
fn test_5_parallel_stress_sweep_and_contract_validation() {
    let cfg = SystemicClearingConfig::default();
    let base = build_rich_coupled_spec(VmghPlacement::AfterDefaulterIm);

    // Build 32 deterministic shock scenarios spanning mild to severe liquidity & buffer shocks.
    let scenarios: Vec<SystemicStressScenario> = (0..32)
        .map(|k| {
            let sev = k as f64 / 31.0;
            SystemicStressScenario {
                buffer_shocks: vec![
                    -5.0 * sev,
                    -18.0 * sev,
                    -20.0 * sev,
                    -15.0 * sev,
                    -30.0 * sev,
                ],
                initial_price_multipliers: vec![1.0 - 0.35 * sev, 1.0 - 0.30 * sev],
                impact_gamma_multipliers: vec![1.0 + 1.5 * sev, 1.0 + 1.2 * sev],
                ccp_loss_shocks: vec![25.0 * sev, 10.0 * sev, 5.0 * sev, 5.0 * sev, 0.0],
            }
        })
        .collect();

    let sweep = try_run_systemic_stress_sweep(&base, &scenarios, &cfg, true).unwrap();
    assert_eq!(sweep.outcomes.len(), scenarios.len());
    // Monotonicity across escalating shock severity: worst scenario must be the severest one!
    assert_eq!(sweep.worst_scenario_index, 31);
    assert!(sweep.worst_systemic_loss > sweep.outcomes[0].report.greatest.total_systemic_loss);
    assert!(sweep.mean_systemic_loss <= sweep.worst_systemic_loss);

    for (idx, out) in sweep.outcomes.iter().enumerate() {
        assert_eq!(out.scenario_index, idx);
        assert!(out.report.greatest.flow_of_funds_residual.abs() < 1e-12);
        assert!(out.report.least.flow_of_funds_residual.abs() < 1e-12);
        if idx > 0 {
            assert!(
                out.report.greatest.total_systemic_loss
                    >= sweep.outcomes[idx - 1].report.greatest.total_systemic_loss - 1e-9
            );
        }
    }

    // Strict input validation checks.
    // 1. Empty network
    let empty = base_eisenberg_noe_spec(vec![], vec![], vec![]);
    assert!(matches!(
        try_solve_systemic_clearing_firesale(&empty, &cfg),
        Err(SystemicClearingError::InvalidInput(_))
    ));

    // 2. Non-zero diagonal L_{ii}
    let mut bad_diag = base.clone();
    bad_diag.interbank_liabilities[1][1] = 0.01;
    assert!(matches!(
        try_solve_systemic_clearing_firesale(&bad_diag, &cfg),
        Err(SystemicClearingError::InvalidInput(_))
    ));

    // 3. Invalid alpha / beta outside (0, 1]
    let mut bad_alpha = base.clone();
    bad_alpha.liquid_recovery_alpha[0] = 0.0;
    assert!(matches!(
        try_solve_systemic_clearing_firesale(&bad_alpha, &cfg),
        Err(SystemicClearingError::InvalidInput(_))
    ));
    let mut bad_beta = base.clone();
    bad_beta.illiquid_recovery_beta[2] = 1.05;
    assert!(matches!(
        try_solve_systemic_clearing_firesale(&bad_beta, &cfg),
        Err(SystemicClearingError::InvalidInput(_))
    ));

    // 4. Non-positive initial price S_0
    let mut bad_s0 = base.clone();
    bad_s0.initial_prices[0] = 0.0;
    assert!(matches!(
        try_solve_systemic_clearing_firesale(&bad_s0, &cfg),
        Err(SystemicClearingError::InvalidInput(_))
    ));

    // 5. Negative liquid buffer / holdings / gamma
    let mut bad_e = base.clone();
    bad_e.liquid_buffers[0] = -1.0;
    assert!(matches!(
        try_solve_systemic_clearing_firesale(&bad_e, &cfg),
        Err(SystemicClearingError::InvalidInput(_))
    ));
    let mut bad_g = base.clone();
    bad_g.impact_gamma[0] = -0.01;
    assert!(matches!(
        try_solve_systemic_clearing_firesale(&bad_g, &cfg),
        Err(SystemicClearingError::InvalidInput(_))
    ));

    // 6. Leverage cap < 1.0
    let mut bad_lev = base.clone();
    bad_lev.leverage_caps[2] = Some(0.8);
    assert!(matches!(
        try_solve_systemic_clearing_firesale(&bad_lev, &cfg),
        Err(SystemicClearingError::InvalidInput(_))
    ));

    // 7. Dimension cap exceeded (institutions & assets)
    let over_n = base_eisenberg_noe_spec(
        vec![1.0; MAX_SYSTEMIC_INSTITUTIONS + 1],
        vec![vec![0.0; MAX_SYSTEMIC_INSTITUTIONS + 1]; MAX_SYSTEMIC_INSTITUTIONS + 1],
        vec![0.0; MAX_SYSTEMIC_INSTITUTIONS + 1],
    );
    assert!(matches!(
        try_solve_systemic_clearing_firesale(&over_n, &cfg),
        Err(SystemicClearingError::DimensionCapExceeded {
            kind: "institutions",
            ..
        })
    ));
    let mut over_m = base_eisenberg_noe_spec(vec![10.0], vec![vec![0.0]], vec![5.0]);
    over_m.initial_prices = vec![1.0; MAX_SYSTEMIC_ASSETS + 1];
    over_m.impact_gamma = vec![0.0; MAX_SYSTEMIC_ASSETS + 1];
    over_m.illiquid_holdings = vec![vec![0.0; MAX_SYSTEMIC_ASSETS + 1]];
    assert!(matches!(
        try_solve_systemic_clearing_firesale(&over_m, &cfg),
        Err(SystemicClearingError::DimensionCapExceeded { kind: "assets", .. })
    ));

    // 8. Non-finite Dual derivative lane rejected
    let mut bad_dual: SystemicClearingSpec<Dual<1>> = convert_spec(&base, Dual::from_f64);
    bad_dual.liquid_buffers[0] = Dual {
        val: 10.0,
        d: [f64::NAN],
    };
    assert!(matches!(
        try_solve_systemic_clearing_firesale(&bad_dual, &cfg),
        Err(SystemicClearingError::InvalidInput(_))
    ));
}

// ============================================================================
// Test 6: Targeted Regressions (Zero-Floor ClippedLinear Least Equilibrium,
// Active Zero-Boundary AD Kinks, & Stress-Sweep Validation/Error Determinism)
// ============================================================================

#[test]
fn test_6_clipped_linear_zero_floor_least_equilibrium_and_zero_price_margin() {
    let cfg = SystemicClearingConfig::default();

    // 6a. Exact 3-bank ClippedLinear floor_frac = 0.0 counterexample:
    // True equilibria are Greatest (theta^* = [0, 0, 0], S^* = [10.0]) and
    // interior-price Least (theta_* = [1, 0, 0], S_* = [0.80] > 0).
    let spec = SystemicClearingSpec {
        liquid_buffers: vec![0.0, 100.0, 0.0],
        illiquid_holdings: vec![vec![4.6], vec![0.0], vec![5.4]],
        initial_prices: vec![10.0],
        interbank_liabilities: vec![
            vec![0.0, 0.0, 0.0],
            vec![20.0, 0.0, 20.0],
            vec![0.0, 0.0, 0.0],
        ],
        external_liabilities: vec![19.0, 0.0, 10.0],
        liquid_recovery_alpha: vec![1.0; 3],
        illiquid_recovery_beta: vec![1.0; 3],
        liquidation_weights: Vec::new(),
        leverage_caps: vec![Some(2.0), None, None],
        interbank_risk_weight: 1.0,
        impact_model: PriceImpactModel::ClippedLinear,
        impact_gamma: vec![0.2],
        linear_price_floor_fraction: 0.0,
        ccp_waterfall: None,
    };

    let rep = try_solve_systemic_clearing_firesale(&spec, &cfg).unwrap();
    assert!(rep.has_multiple_equilibria);
    assert_eq!(
        rep.greatest.regimes,
        vec![
            NodeRegime::SolventNoLiquidation,
            NodeRegime::SolventNoLiquidation,
            NodeRegime::SolventNoLiquidation,
        ]
    );
    assert!((rep.greatest.clearing_prices[0] - 10.0).abs() < 1e-13);
    assert_eq!(
        rep.least.regimes,
        vec![
            NodeRegime::SolventFullLiquidation,
            NodeRegime::SolventNoLiquidation,
            NodeRegime::SolventNoLiquidation,
        ]
    );
    assert!((rep.least.liquidation_fractions[0] - 1.0).abs() < 1e-13);
    assert!(rep.least.liquidation_fractions[1].abs() < 1e-13);
    assert!(rep.least.liquidation_fractions[2].abs() < 1e-13);
    assert!((rep.least.clearing_prices[0] - 0.80).abs() < 1e-13);
    assert!((rep.price_multiplicity_l1 - 9.20).abs() < 1e-12);
    assert!((rep.liquidation_multiplicity_l1 - 1.0).abs() < 1e-12);
    assert_flow_of_funds_conservation(&spec, &rep.greatest, 1e-12);
    assert_flow_of_funds_conservation(&spec, &rep.least, 1e-12);

    // 6b. Converged equilibrium at S_0^* = 0.0 with v_liq[0] == 0.0, v_liq_s0[0] > 0.0,
    // and exact num_cash == 0.0 must flag liquidation_lower_bound via |num_max| / v_liq_s0[0].
    let zero_price_kink = SystemicClearingSpec {
        liquid_buffers: vec![20.0, 0.0],
        illiquid_holdings: vec![vec![1.0, 5.0], vec![6.0, 0.0]],
        initial_prices: vec![10.0, 10.0],
        interbank_liabilities: vec![vec![0.0; 2]; 2],
        external_liabilities: vec![20.0, 100.0],
        liquid_recovery_alpha: vec![1.0, 1.0],
        illiquid_recovery_beta: vec![1.0, 1.0],
        liquidation_weights: vec![vec![1.0, 0.0], vec![1.0, 1.0]],
        leverage_caps: Vec::new(),
        interbank_risk_weight: 1.0,
        impact_model: PriceImpactModel::ClippedLinear,
        impact_gamma: vec![0.2, 0.0],
        linear_price_floor_fraction: 0.0,
        ccp_waterfall: None,
    };
    let rep_z = try_solve_systemic_clearing_firesale(&zero_price_kink, &cfg).unwrap();
    assert!(rep_z.greatest.clearing_prices[0].abs() < 1e-15);
    assert!(rep_z.greatest.at_degenerate_regime_boundary);
    assert!(rep_z.greatest.min_regime_margin < 1e-12);

    let mut zero_price_d1: SystemicClearingSpec<Dual<1>> =
        convert_spec(&zero_price_kink, Dual::from_f64);
    zero_price_d1.liquid_buffers[0] = Dual::variable(20.0, 0);
    let err_z = try_solve_systemic_clearing_firesale(&zero_price_d1, &cfg).unwrap_err();
    assert!(
        matches!(
            err_z,
            SystemicClearingError::DegenerateRegimeBoundary {
                kind: "liquidation_lower_bound",
                index: 0,
                ..
            }
        ),
        "expected liquidation_lower_bound kink at S=0, got {err_z:?}"
    );
}

#[test]
fn test_7_active_zero_boundary_ad_kinks_and_tape_hygiene() {
    let cfg = SystemicClearingConfig::default();

    // 7a. ccp_buffer_exhaustion at tau_1 == e_1 == 0 with active DF_1 (rho_df = 0.5 > 0).
    let mut ccp_zero_spec = base_eisenberg_noe_spec(
        vec![0.0, 0.0, 100.0],
        vec![
            vec![0.0, 0.0, 0.0],
            vec![0.0, 0.0, 0.0],
            vec![0.0, 20.0, 0.0],
        ],
        vec![50.0, 50.0, 0.0],
    );
    ccp_zero_spec.ccp_waterfall = Some(CcpWaterfallSpec {
        member_default_loss: vec![30.0, 0.0, 0.0],
        initial_margin: vec![10.0, 0.0, 0.0],
        default_fund: vec![0.0, 0.0, 40.0],
        vmgh_eligible_gains: Vec::new(),
        vmgh_haircut_cap: 0.0,
        skin_in_the_game: 0.0,
        assessment_caps: Vec::new(),
        vmgh_placement: VmghPlacement::AfterDefaulterIm,
    });

    // Active DF_1 at 0.0 with e_1 == 0.0 must be rejected as ccp_buffer_exhaustion.
    let mut ccp_zero_d1: SystemicClearingSpec<Dual<1>> =
        convert_spec(&ccp_zero_spec, Dual::from_f64);
    ccp_zero_d1.ccp_waterfall.as_mut().unwrap().default_fund[1] = Dual::variable(0.0, 0);
    let err_ccp = try_solve_systemic_clearing_firesale(&ccp_zero_d1, &cfg).unwrap_err();
    assert!(
        matches!(
            err_ccp,
            SystemicClearingError::DegenerateRegimeBoundary {
                kind: "ccp_buffer_exhaustion",
                index: 1,
                ..
            }
        ),
        "expected ccp_buffer_exhaustion on active tau_1 == e_1 == 0, got {err_ccp:?}"
    );

    // Inert DF_1 == 0.0 (only e_1 seeded) keeps tau_1 === 0 and differentiates smoothly.
    let mut ccp_inert_d1: SystemicClearingSpec<Dual<1>> =
        convert_spec(&ccp_zero_spec, Dual::from_f64);
    ccp_inert_d1.liquid_buffers[1] = Dual::variable(0.0, 0);
    let ok_inert = try_solve_systemic_clearing_firesale(&ccp_inert_d1, &cfg).unwrap();
    assert!((ok_inert.greatest.payments[1].d[0] - 1.0).abs() < 1e-12);

    // TapeVar active DF_1 rejects with zero tape leak; TapeVar active IM_0 with inert DF_1 == 0 succeeds!
    {
        let _guard = TapeScope::guard();
        let (x_df1, x_im0) = TapeScope::with_active(|t| {
            let a = t.input(0.0);
            let b = t.input(10.0);
            t.set_mark();
            (a, b)
        });
        let (len_before, mark_before) = TapeScope::with_active(|t| (t.len(), t.mark()));

        let mut tape_kink: SystemicClearingSpec<TapeVar<f64>> =
            convert_spec(&ccp_zero_spec, TapeVar::from_f64);
        tape_kink.ccp_waterfall.as_mut().unwrap().default_fund[1] = x_df1;
        let err_tape = try_solve_systemic_clearing_firesale(&tape_kink, &cfg).unwrap_err();
        assert!(matches!(
            err_tape,
            SystemicClearingError::DegenerateRegimeBoundary {
                kind: "ccp_buffer_exhaustion",
                index: 1,
                ..
            }
        ));
        let (len_after, mark_after) = TapeScope::with_active(|t| (t.len(), t.mark()));
        assert_eq!(len_after, len_before);
        assert_eq!(mark_after, mark_before);

        let mut tape_ok: SystemicClearingSpec<TapeVar<f64>> =
            convert_spec(&ccp_zero_spec, TapeVar::from_f64);
        tape_ok.ccp_waterfall.as_mut().unwrap().initial_margin[0] = x_im0;
        let rep_ok = try_solve_systemic_clearing_firesale(&tape_ok, &cfg).unwrap();
        let adj = TapeScope::gradient_from(rep_ok.greatest.ccp_waterfall_drain);
        assert!((adj.gradient(x_im0) + 1.0).abs() < 1e-12);
    }

    // 7b. solvency_threshold at bar_p_eff == equity == 0 with active external or interbank liability.
    let zero_node_spec =
        base_eisenberg_noe_spec(vec![0.0, 10.0], vec![vec![0.0; 2]; 2], vec![0.0, 5.0]);
    // Inert zero-balance node succeeds under try_compute_differential_debtrank!
    let dr_zero = try_compute_differential_debtrank(
        &zero_node_spec,
        ClearingEquilibriumBranch::Greatest,
        &cfg,
    )
    .unwrap();
    assert!(dr_zero.d_systemic_loss_d_buffer[0].abs() < 1e-13);

    let mut zero_ext_d1: SystemicClearingSpec<Dual<1>> =
        convert_spec(&zero_node_spec, Dual::from_f64);
    zero_ext_d1.external_liabilities[0] = Dual::variable(0.0, 0);
    assert!(matches!(
        try_solve_systemic_clearing_firesale(&zero_ext_d1, &cfg),
        Err(SystemicClearingError::DegenerateRegimeBoundary {
            kind: "solvency_threshold",
            index: 0,
            ..
        })
    ));

    let mut zero_ib_d1: SystemicClearingSpec<Dual<1>> =
        convert_spec(&zero_node_spec, Dual::from_f64);
    zero_ib_d1.interbank_liabilities[0][1] = Dual::variable(0.0, 0);
    assert!(matches!(
        try_solve_systemic_clearing_firesale(&zero_ib_d1, &cfg),
        Err(SystemicClearingError::DegenerateRegimeBoundary {
            kind: "solvency_threshold",
            index: 0,
            ..
        })
    ));

    // 7c. Zero liquidatable slice (v_liq_s0 == 0) with active X or w_liq and num_max >= -kink_tol.
    let zero_x_lev_spec = SystemicClearingSpec {
        liquid_buffers: vec![0.0, 100.0],
        illiquid_holdings: vec![vec![0.0], vec![0.0]],
        initial_prices: vec![10.0],
        interbank_liabilities: vec![vec![0.0, 0.0], vec![20.0, 0.0]],
        external_liabilities: vec![10.0, 0.0],
        liquid_recovery_alpha: vec![1.0, 1.0],
        illiquid_recovery_beta: vec![1.0, 1.0],
        liquidation_weights: Vec::new(),
        leverage_caps: vec![Some(1.5), None],
        interbank_risk_weight: 1.0,
        impact_model: PriceImpactModel::Exponential,
        impact_gamma: vec![0.05],
        linear_price_floor_fraction: 0.0,
        ccp_waterfall: None,
    };
    let mut zero_x_d1: SystemicClearingSpec<Dual<1>> =
        convert_spec(&zero_x_lev_spec, Dual::from_f64);
    zero_x_d1.illiquid_holdings[0][0] = Dual::variable(0.0, 0);
    assert!(matches!(
        try_solve_systemic_clearing_firesale(&zero_x_d1, &cfg),
        Err(SystemicClearingError::DegenerateRegimeBoundary {
            kind: "liquidation_lower_bound",
            index: 0,
            ..
        })
    ));

    // Active w_liq at 0.0 with positive cash shortfall covered by non-liquidatable X > 0.
    let zero_w_spec = SystemicClearingSpec {
        liquid_buffers: vec![0.0],
        illiquid_holdings: vec![vec![2.0]],
        initial_prices: vec![10.0],
        interbank_liabilities: vec![vec![0.0]],
        external_liabilities: vec![10.0],
        liquid_recovery_alpha: vec![1.0],
        illiquid_recovery_beta: vec![1.0],
        liquidation_weights: vec![vec![0.0]],
        leverage_caps: Vec::new(),
        interbank_risk_weight: 1.0,
        impact_model: PriceImpactModel::Exponential,
        impact_gamma: vec![0.05],
        linear_price_floor_fraction: 0.0,
        ccp_waterfall: None,
    };
    let mut zero_w_d1: SystemicClearingSpec<Dual<1>> = convert_spec(&zero_w_spec, Dual::from_f64);
    zero_w_d1.liquidation_weights[0][0] = Dual::variable(0.0, 0);
    assert!(matches!(
        try_solve_systemic_clearing_firesale(&zero_w_d1, &cfg),
        Err(SystemicClearingError::DegenerateRegimeBoundary {
            kind: "liquidation_lower_bound",
            index: 0,
            ..
        })
    ));

    // Negative control: strictly cash-rich bank (num_max = -40 << 0) with active X = 0 stays smooth.
    let cash_rich_zero_x = SystemicClearingSpec {
        liquid_buffers: vec![50.0],
        illiquid_holdings: vec![vec![0.0]],
        initial_prices: vec![10.0],
        interbank_liabilities: vec![vec![0.0]],
        external_liabilities: vec![10.0],
        liquid_recovery_alpha: vec![1.0],
        illiquid_recovery_beta: vec![1.0],
        liquidation_weights: Vec::new(),
        leverage_caps: Vec::new(),
        interbank_risk_weight: 1.0,
        impact_model: PriceImpactModel::Exponential,
        impact_gamma: vec![0.05],
        linear_price_floor_fraction: 0.0,
        ccp_waterfall: None,
    };
    let mut cash_rich_d1: SystemicClearingSpec<Dual<1>> =
        convert_spec(&cash_rich_zero_x, Dual::from_f64);
    cash_rich_d1.illiquid_holdings[0][0] = Dual::variable(0.0, 0);
    let rep_rich = try_solve_systemic_clearing_firesale(&cash_rich_d1, &cfg).unwrap();
    assert!(rep_rich.greatest.liquidation_fractions[0].d[0].abs() < 1e-13);
    assert!((rep_rich.greatest.equities[0].d[0] - 10.0).abs() < 1e-12);
}

#[test]
fn test_8_stress_sweep_multiplier_validation_and_deterministic_rayon_errors() {
    let cfg = SystemicClearingConfig::default();

    // 8a. Negative impact_gamma_multiplier must be rejected even when base impact_gamma == 0.0!
    let zero_gamma_base = SystemicClearingSpec {
        liquid_buffers: vec![20.0],
        illiquid_holdings: vec![vec![1.0]],
        initial_prices: vec![10.0],
        interbank_liabilities: vec![vec![0.0]],
        external_liabilities: vec![10.0],
        liquid_recovery_alpha: vec![1.0],
        illiquid_recovery_beta: vec![1.0],
        liquidation_weights: Vec::new(),
        leverage_caps: Vec::new(),
        interbank_risk_weight: 1.0,
        impact_model: PriceImpactModel::Exponential,
        impact_gamma: vec![0.0],
        linear_price_floor_fraction: 0.0,
        ccp_waterfall: None,
    };
    let neg_gamma_sc = vec![SystemicStressScenario {
        impact_gamma_multipliers: vec![-1.0],
        ..Default::default()
    }];
    assert!(matches!(
        try_run_systemic_stress_sweep(&zero_gamma_base, &neg_gamma_sc, &cfg, false),
        Err(SystemicClearingError::InvalidInput(_))
    ));
    let non_pos_price_sc = vec![SystemicStressScenario {
        initial_price_multipliers: vec![0.0],
        ..Default::default()
    }];
    assert!(matches!(
        try_run_systemic_stress_sweep(&zero_gamma_base, &non_pos_price_sc, &cfg, false),
        Err(SystemicClearingError::InvalidInput(_))
    ));
    let nan_gamma_sc = vec![SystemicStressScenario {
        impact_gamma_multipliers: vec![f64::NAN],
        ..Default::default()
    }];
    assert!(matches!(
        try_run_systemic_stress_sweep(&zero_gamma_base, &nan_gamma_sc, &cfg, false),
        Err(SystemicClearingError::InvalidInput(_))
    ));

    // 8b. Deterministic lowest-index error reporting under parallel rayon execution:
    // Scenario 10 hits DegenerateRegimeBoundary (solvency_threshold, index=0) after solving,
    // while Scenarios 11..64 fail immediately with InvalidInput (negative buffer, clamp=false).
    let base = base_eisenberg_noe_spec(vec![60.0], vec![vec![0.0]], vec![50.0]);
    let smooth_cfg = SystemicClearingConfig {
        require_smooth_regime: true,
        ..cfg
    };
    let mut scenarios = Vec::with_capacity(64);
    for idx in 0..64 {
        let shock = if idx < 10 {
            -1.0 // e = 59 > 50, smooth
        } else if idx == 10 {
            -10.0 // e = 50 == l_ext => solvency_threshold kink!
        } else {
            -100.0 // e = -40 < 0 => InvalidInput!
        };
        scenarios.push(SystemicStressScenario {
            buffer_shocks: vec![shock],
            ..Default::default()
        });
    }
    for _ in 0..20 {
        let err = try_run_systemic_stress_sweep(&base, &scenarios, &smooth_cfg, false).unwrap_err();
        assert!(
            matches!(
                err,
                SystemicClearingError::DegenerateRegimeBoundary {
                    kind: "solvency_threshold",
                    index: 0,
                    ..
                }
            ),
            "expected deterministic lowest-index error from scenario 10, got {err:?}"
        );
    }
}

#[test]
fn test_9_zero_surviving_ccp_tranche_smooth_debtrank_and_dual_fd_parity() {
    let smooth_cfg = SystemicClearingConfig {
        require_smooth_regime: true,
        ..SystemicClearingConfig::default()
    };

    for placement in [
        VmghPlacement::AfterDefaulterIm,
        VmghPlacement::BeforeMutualization,
        VmghPlacement::AfterAssessmentCalls,
    ] {
        let mut spec = base_eisenberg_noe_spec(
            vec![10.0, 80.0, 90.0],
            vec![
                vec![0.0, 10.0, 0.0],
                vec![0.0, 0.0, 10.0],
                vec![0.0, 0.0, 0.0],
            ],
            vec![40.0, 20.0, 20.0],
        );
        // Bank 0 defaults; residual CCP loss = 35 - 10 - 5 - 5 = 15 > 0 reaches
        // zero-sized surviving default_fund, vmgh, and assessment tranches.
        spec.ccp_waterfall = Some(CcpWaterfallSpec {
            member_default_loss: vec![35.0, 0.0, 0.0],
            initial_margin: vec![10.0, 0.0, 0.0],
            default_fund: vec![5.0, 0.0, 0.0],
            vmgh_eligible_gains: vec![0.0, 10.0, 15.0],
            vmgh_haircut_cap: 0.0,
            skin_in_the_game: 5.0,
            assessment_caps: vec![0.0, 0.0, 0.0],
            vmgh_placement: placement,
        });

        // 1. Differential DebtRank (forces require_smooth_regime = true) must succeed.
        let dr = try_compute_differential_debtrank(
            &spec,
            ClearingEquilibriumBranch::Greatest,
            &smooth_cfg,
        )
        .expect("differential debtrank must succeed with zero surviving CCP tranches");
        assert!(!dr.equilibrium.at_degenerate_regime_boundary);
        let ccp0 = dr.equilibrium.ccp_outcome.as_ref().unwrap();
        assert!((ccp0.uncovered_ccp_loss - 15.0).abs() < 1e-12);
        assert!(ccp0.surviving_df_mutualized.abs() < 1e-12);

        // 2. Dual<1> seeding surviving member 1's zero default_fund must succeed smoothly
        //    and match one-sided forward FD on [0, +h].
        let mut spec_d1: SystemicClearingSpec<Dual<1>> = convert_spec(&spec, Dual::from_f64);
        spec_d1.ccp_waterfall.as_mut().unwrap().default_fund[1] = Dual::variable(0.0, 0);
        let eq_d1 = try_solve_systemic_clearing_branch(
            &spec_d1,
            ClearingEquilibriumBranch::Greatest,
            &smooth_cfg,
        )
        .expect("Dual<1> with active zero surviving default_fund must succeed");
        let ccp_d1 = eq_d1.ccp_outcome.as_ref().unwrap();
        assert!((ccp_d1.surviving_df_mutualized.d[0] - 1.0).abs() < 1e-12);
        assert!((ccp_d1.uncovered_ccp_loss.d[0] + 1.0).abs() < 1e-12);
        assert!((ccp_d1.member_ccp_charges[1].d[0] - 1.0).abs() < 1e-12);
        assert!((eq_d1.equities[1].d[0] + 1.0).abs() < 1e-12);

        // Forward FD check on df_1 = 0 -> +h and central FD check on sitg, im_0, e_0.
        let h = 1e-6;
        let mut spec_df1_p = spec.clone();
        spec_df1_p.ccp_waterfall.as_mut().unwrap().default_fund[1] = h;
        let eq_df1_p = try_solve_systemic_clearing_branch(
            &spec_df1_p,
            ClearingEquilibriumBranch::Greatest,
            &smooth_cfg,
        )
        .unwrap();
        let fd_loss_df1 = (eq_df1_p.total_systemic_loss - dr.equilibrium.total_systemic_loss) / h;
        assert!(
            (eq_d1.total_systemic_loss.d[0] - fd_loss_df1).abs() < 1e-8,
            "{placement:?}: Dual d(loss)/d(df_1)={} vs FD={fd_loss_df1}",
            eq_d1.total_systemic_loss.d[0]
        );
        let dr_d_df1 = dr.d_systemic_loss_d_df.as_ref().unwrap()[1];
        assert!(
            (dr_d_df1 - fd_loss_df1).abs() < 1e-8,
            "{placement:?}: DebtRank d(loss)/d(df_1)={dr_d_df1} vs FD={fd_loss_df1}"
        );

        let mut spec_sitg_p = spec.clone();
        let mut spec_sitg_m = spec.clone();
        spec_sitg_p.ccp_waterfall.as_mut().unwrap().skin_in_the_game += h;
        spec_sitg_m.ccp_waterfall.as_mut().unwrap().skin_in_the_game -= h;
        let fd_sitg = (try_solve_systemic_clearing_branch(
            &spec_sitg_p,
            ClearingEquilibriumBranch::Greatest,
            &smooth_cfg,
        )
        .unwrap()
        .total_systemic_loss
            - try_solve_systemic_clearing_branch(
                &spec_sitg_m,
                ClearingEquilibriumBranch::Greatest,
                &smooth_cfg,
            )
            .unwrap()
            .total_systemic_loss)
            / (2.0 * h);
        let dr_d_sitg = dr.d_systemic_loss_d_sitg.unwrap();
        assert!(
            (dr_d_sitg - fd_sitg).abs() < 1e-8,
            "{placement:?}: DebtRank d(loss)/d(sitg)={dr_d_sitg} vs FD={fd_sitg}"
        );

        let mut spec_e0_p = spec.clone();
        let mut spec_e0_m = spec.clone();
        spec_e0_p.liquid_buffers[0] += h;
        spec_e0_m.liquid_buffers[0] -= h;
        let fd_e0 = (try_solve_systemic_clearing_branch(
            &spec_e0_p,
            ClearingEquilibriumBranch::Greatest,
            &smooth_cfg,
        )
        .unwrap()
        .total_systemic_loss
            - try_solve_systemic_clearing_branch(
                &spec_e0_m,
                ClearingEquilibriumBranch::Greatest,
                &smooth_cfg,
            )
            .unwrap()
            .total_systemic_loss)
            / (2.0 * h);
        assert!(
            (dr.d_systemic_loss_d_buffer[0] - fd_e0).abs() < 1e-8,
            "{placement:?}: DebtRank d(loss)/d(e_0)={} vs FD={fd_e0}",
            dr.d_systemic_loss_d_buffer[0]
        );
    }
}

#[test]
fn proportional_clearing_resolves_small_external_flows_and_disconnected_cycles() {
    let cfg = SystemicClearingConfig::default();
    for (internal, cash, external, ratio) in [
        (1e14, 1., 0., 1.),
        (1e14, 2., 1., 1.),
        (1e20, 2., 1., 1.),
        (1e15, 10., 100., 0.1),
        (1e20, 10., 100., 0.1),
        (1e6, 10., 100., 0.1),
    ] {
        let s = base_eisenberg_noe_spec(
            vec![cash; 2],
            vec![vec![0., internal], vec![internal, 0.]],
            vec![external; 2],
        );
        let report = try_solve_systemic_clearing_firesale(&s, &cfg).unwrap();
        // Symmetry gives r = min(1, (cash + r*internal)/(external + internal)).
        assert!(!report.has_multiple_equilibria);
        assert_eq!(report.payment_multiplicity_l1, 0.);
        for eq in [&report.greatest, &report.least] {
            for &r in &eq.recovery_ratios {
                assert!((r - ratio).abs() < 5e-15, "{internal} {r}");
            }
            assert_eq!(eq.equities, [(cash - external).max(0.); 2]);
            assert!(eq.flow_of_funds_residual.abs() < 1e-10);
        }
        let least =
            try_solve_systemic_clearing_branch(&s, ClearingEquilibriumBranch::Least, &cfg).unwrap();
        assert_eq!(least.payments, report.least.payments);
        if ratio < 1. {
            // An unused asset or converting one unit of cash into a
            // fixed-price holding cannot change payments or cash risk.
            for (holding, gamma) in [(0., 0.), (0., 0.1), (1., 0.)] {
                let mut same = s.clone();
                if holding > 0. || gamma > 0. {
                    same.liquid_buffers.fill(cash - holding);
                    same.illiquid_holdings = vec![vec![holding]; 2];
                    same.initial_prices = vec![1.];
                    same.impact_gamma = vec![gamma];
                }
                let risk = try_compute_differential_debtrank(
                    &same,
                    ClearingEquilibriumBranch::Least,
                    &cfg,
                )
                .unwrap();
                assert!((risk.equilibrium.recovery_ratios[0] - ratio).abs() < 5e-15);
                for slope in risk.d_systemic_loss_d_buffer {
                    assert!((slope * external / (external + internal) + 1.).abs() < 1e-12);
                }
            }
        }
    }

    // Only the unendowed cycle admits arbitrary circular payments. The sole
    // external cash flow in the first component reaches its downstream debtor.
    let s = base_eisenberg_noe_spec(
        vec![1., 0., 0., 0.],
        vec![
            vec![0., 1e14, 0., 0.],
            vec![1e14, 0., 0., 0.],
            vec![0., 0., 0., 5.],
            vec![0., 0., 5., 0.],
        ],
        vec![0.; 4],
    );
    let r = try_solve_systemic_clearing_firesale(&s, &cfg).unwrap();
    assert_eq!(r.greatest.payments, [1e14, 1e14, 5., 5.]);
    assert_eq!(r.least.payments, [1e14, 1e14, 0., 0.]);
    assert_eq!(r.multiplicity_gap_l1, 10.);
    assert!(r.has_multiple_equilibria);
}

#[test]
fn unit_scaling_preserves_smooth_debtrank_and_exact_kinks() {
    for scale in [1e-12, 1., 1e12] {
        let mut s = base_eisenberg_noe_spec(vec![scale], vec![vec![0.]], vec![2. * scale]);
        let risk = |s: &SystemicClearingSpec| {
            try_compute_differential_debtrank(
                s,
                ClearingEquilibriumBranch::Greatest,
                &SystemicClearingConfig::default(),
            )
        };
        let smooth = risk(&s).unwrap();
        assert!((smooth.d_systemic_loss_d_buffer[0] + 1.).abs() < 1e-14);
        assert_eq!(smooth.d2_systemic_loss_d_buffer2[0][0], 0.);
        s.liquid_buffers[0] = 2. * scale;
        assert!(matches!(
            risk(&s),
            Err(SystemicClearingError::DegenerateRegimeBoundary { .. })
        ));
    }
}

#[test]
fn last_default_change_requires_a_fresh_waterfall_check() {
    let mut s = base_eisenberg_noe_spec(vec![0., 1.], vec![vec![0.; 2]; 2], vec![0.999999, 0.]);
    s.illiquid_holdings = vec![vec![1.], vec![0.]];
    s.initial_prices = vec![1.];
    s.impact_gamma = vec![1e-5];
    s.ccp_waterfall = Some(CcpWaterfallSpec {
        member_default_loss: vec![10., 0.],
        initial_margin: vec![0.; 2],
        default_fund: vec![0., 10.],
        vmgh_eligible_gains: vec![],
        vmgh_haircut_cap: 0.,
        skin_in_the_game: 0.,
        assessment_caps: vec![],
        vmgh_placement: VmghPlacement::AfterDefaulterIm,
    });
    let solve = |max_iterations| {
        try_solve_systemic_clearing_branch(
            &s,
            ClearingEquilibriumBranch::Greatest,
            &SystemicClearingConfig {
                tol: 1e-4,
                max_iterations,
                max_newton_steps: 0,
                ..Default::default()
            },
        )
    };
    // The second sweep triggers a call of ten against cash of one. A small
    // recovery change cannot certify solvency before the call is reflected.
    assert!(matches!(
        solve(2),
        Err(SystemicClearingError::ConvergenceFailed { iterations: 2, .. })
    ));
    let eq = solve(4).unwrap();
    assert_eq!(eq.regimes, [NodeRegime::Defaulting; 2]);
    assert_eq!(eq.ccp_waterfall_drain, 1.);
}

#[test]
fn checked_clearing_rejects_nonfinite_components_and_scales_the_mean() {
    let cfg = SystemicClearingConfig::default();
    let mut s = base_eisenberg_noe_spec(vec![0.; 2], vec![vec![0.; 2]; 2], vec![2.; 2]);
    s.illiquid_holdings = vec![vec![1e308]; 2];
    s.initial_prices = vec![1e-308];
    s.impact_gamma = vec![1.];
    assert!(matches!(
        try_solve_systemic_clearing_firesale(&s, &cfg),
        Err(SystemicClearingError::NonFiniteOutput { .. })
    ));
    let mut s = base_eisenberg_noe_spec(vec![0.; 2], vec![vec![0.; 2]; 2], vec![1.; 2]);
    s.ccp_waterfall = Some(CcpWaterfallSpec {
        member_default_loss: vec![1e308; 2],
        initial_margin: vec![1e308; 2],
        default_fund: vec![0.; 2],
        vmgh_eligible_gains: vec![],
        vmgh_haircut_cap: 0.,
        skin_in_the_game: 0.,
        assessment_caps: vec![],
        vmgh_placement: VmghPlacement::AfterDefaulterIm,
    });
    assert!(matches!(
        try_solve_systemic_clearing_firesale(&s, &cfg),
        Err(SystemicClearingError::NonFiniteOutput { .. })
    ));
    let s = base_eisenberg_noe_spec(vec![0.], vec![vec![0.]], vec![1e308]);
    let sweep =
        try_run_systemic_stress_sweep(&s, &vec![Default::default(); 3], &cfg, false).unwrap();
    assert_eq!(sweep.mean_systemic_loss, 1e308);
    assert_eq!(sweep.worst_scenario_index, 0);
}

#[test]
fn marks_retain_sub_ulp_price_losses_and_their_impact_derivatives() {
    for model in [
        PriceImpactModel::Exponential,
        PriceImpactModel::ClippedLinear,
    ] {
        let mut s = base_eisenberg_noe_spec(vec![0.], vec![vec![0.]], vec![1.]);
        s.illiquid_holdings = vec![vec![2.]];
        s.initial_prices = vec![1.];
        s.impact_gamma = vec![1e-20];
        s.impact_model = model;
        let mut active = convert_spec(&s, Dual2::<1>::from_value);
        active.impact_gamma[0] = Dual2::variable(1e-20, 0);
        let eq = try_solve_systemic_clearing_branch(
            &active,
            ClearingEquilibriumBranch::Greatest,
            &SystemicClearingConfig::default(),
        )
        .unwrap();
        // Selling Q = 1/S covers the unit debt. Near zero impact, 1−S
        // is γ + γ²/2 for exponential demand and γ + γ² for linear demand.
        let loss = eq.fire_sale_mtm_loss;
        assert!((loss.val / 1e-20 - 2.).abs() < 1e-14, "{model:?} {loss:?}");
        assert!((eq.total_systemic_loss.val / 1e-20 - 2.).abs() < 1e-14);
        assert!((loss.d1[0] - 2.).abs() < 1e-14);
        let curvature = if model == PriceImpactModel::Exponential {
            2.
        } else {
            4.
        };
        assert!((loss.d2[0][0] - curvature).abs() < 1e-14);
    }
}

#[test]
fn reciprocal_loans_preserve_the_cash_sale_and_leverage_decision() {
    // When both institutions pay in full, their equal bilateral loans net
    // to zero. Selling Q = (1-e)/S covers the residual external debt.
    let branch = ClearingEquilibriumBranch::Greatest;
    let cfg = SystemicClearingConfig {
        regime_boundary_tol: 0.,
        ..Default::default()
    };
    let gamma = 0.08;
    let root = (1.0_f64 - 4. * gamma).sqrt();
    let price = 0.5 * (1. + root);
    for gross in [1., 1e12, 1e16, 1e20, 1e100] {
        let mut s = base_eisenberg_noe_spec(
            vec![0., 2.],
            vec![vec![0., gross], vec![gross, 0.]],
            vec![1., 0.],
        );
        s.initial_prices = vec![1.];
        s.illiquid_holdings = vec![vec![2.], vec![0.]];
        s.impact_gamma = vec![gamma];
        s.impact_model = PriceImpactModel::ClippedLinear;
        for cap in [None, Some(1.25)] {
            s.leverage_caps = vec![cap, None];
            s.interbank_risk_weight = 0.;
            let risk = try_compute_differential_debtrank(&s, branch, &cfg).unwrap();
            let eq = &risk.equilibrium;
            assert_eq!(
                eq.regimes[0],
                NodeRegime::SolventPartialLiquidation {
                    driver: LiquidationDriver::CashShortfall
                }
            );
            assert!(eq.min_regime_margin > 0.);
            for (v, w) in [
                (eq.liquidation_fractions[0], 0.5 / price),
                (eq.clearing_prices[0], price),
                (eq.equities[0], 2. * price - 1.),
                (eq.equities[1], 2.),
                (eq.fire_sale_mtm_loss, 2. * (1. - price)),
                (risk.d_systemic_loss_d_buffer[0], -2. * gamma / root),
                (
                    risk.d2_systemic_loss_d_buffer2[0][0],
                    4. * gamma * gamma / root.powi(3),
                ),
                (risk.d_prices_d_impact_gamma[0][0], -1. / root),
            ] {
                assert!((v - w).abs() < 2e-12, "{gross:e} {v} vs {w}");
            }
            if gross >= 1e12 {
                assert!(matches!(
                    try_compute_differential_debtrank(&s, branch, &Default::default()),
                    Err(SystemicClearingError::DegenerateRegimeBoundary { .. })
                ));
            }
        }
    }
}

#[test]
fn equity_includes_small_fixed_assets_and_unrounded_ccp_calls() {
    let branch = ClearingEquilibriumBranch::Greatest;
    for gross in [1., 1e12, 1e20, 1e100] {
        let mut s = base_eisenberg_noe_spec(vec![0., 0.], vec![vec![0.; 2]; 2], vec![gross, 1.]);
        s.initial_prices = vec![1., 1.];
        s.illiquid_holdings = vec![vec![gross, 1.], vec![0., 0.]];
        s.impact_gamma = vec![0., 0.];
        let r = try_solve_systemic_clearing_branch(&s, branch, &Default::default()).unwrap();
        assert_eq!(r.equities[0], 1.);
        s.ccp_waterfall = Some(CcpWaterfallSpec {
            member_default_loss: vec![0., 0.25],
            initial_margin: vec![0.; 2],
            default_fund: vec![1., 0.],
            vmgh_eligible_gains: vec![],
            vmgh_haircut_cap: 0.,
            skin_in_the_game: 0.,
            assessment_caps: vec![],
            vmgh_placement: VmghPlacement::BeforeMutualization,
        });
        let r = try_solve_systemic_clearing_branch(&s, branch, &Default::default()).unwrap();
        assert_eq!(r.ccp_waterfall_drain, 0.25);
        assert_eq!(r.equities[0], 0.75);
    }
}

#[test]
fn normalized_clearing_jacobian_has_no_absolute_cash_floor() {
    type D = Dual2<1>;
    let branch = ClearingEquilibriumBranch::Greatest;
    for u in [1., 1e-200, 1e-300, 1e-310] {
        let s = base_eisenberg_noe_spec(vec![u], vec![vec![0.]], vec![2. * u]);
        let mut a = convert_spec(&s, D::from_f64);
        a.liquid_buffers[0] = D::variable(1., 0) * u;
        let r = try_solve_systemic_clearing_branch(&a, branch, &Default::default()).unwrap();
        assert!((r.recovery_ratios[0].d1[0] - 0.5).abs() < 1e-12);
        assert_eq!(r.recovery_ratios[0].d2[0][0], 0.);
        a.illiquid_holdings = vec![vec![D::from_f64(2.)]];
        a.initial_prices = vec![D::from_f64(u)];
        a.impact_gamma = vec![D::from_f64(0.)];
        let r = try_solve_systemic_clearing_branch(&a, branch, &Default::default()).unwrap();
        assert!((r.liquidation_fractions[0].d1[0] + 0.5).abs() < 1e-12);
        assert_eq!(r.liquidation_fractions[0].d2[0][0], 0.);
    }
}

#[test]
fn leverage_sale_keeps_the_small_cash_gap_against_reciprocal_debt() {
    // At a binding cap, S² − [1+γ(λ−1)X] S + γ[λ(D−E)+ωH]=0.
    let gamma = 0.08;
    let cap = 1.125;
    let qty = 2.;
    let cash = 0.153;
    let debt = 0.9;
    let claim = 0.5;
    let c = 1. + gamma * (cap - 1.) * qty;
    let b = cap * (debt - cash) + claim;
    let root = f64::sqrt(c * c - 4. * gamma * b);
    let price = 0.5 * (c + root);
    let cfg = SystemicClearingConfig {
        regime_boundary_tol: 0.,
        ..Default::default()
    };
    for gross in [1., 1e6, 1e8, 1e20] {
        let mut s = base_eisenberg_noe_spec(
            vec![cash, 2.],
            vec![vec![0., gross], vec![gross, 0.]],
            vec![debt, 0.],
        );
        s.initial_prices = vec![1.];
        s.illiquid_holdings = vec![vec![qty], vec![0.]];
        s.impact_gamma = vec![gamma];
        s.impact_model = PriceImpactModel::ClippedLinear;
        s.leverage_caps = vec![Some(cap), None];
        s.interbank_risk_weight = claim / gross;
        let r = try_compute_differential_debtrank(&s, ClearingEquilibriumBranch::Greatest, &cfg)
            .unwrap();
        assert_eq!(
            r.equilibrium.regimes[0],
            NodeRegime::SolventPartialLiquidation {
                driver: LiquidationDriver::LeverageCap
            }
        );
        for (v, w) in [
            (r.equilibrium.clearing_prices[0], price),
            (
                r.equilibrium.liquidation_fractions[0],
                (1. - price) / gamma / qty,
            ),
            (r.equilibrium.equities[0], qty * price + cash - debt),
            (r.d_systemic_loss_d_buffer[0], -qty * gamma * cap / root),
            (
                r.d2_systemic_loss_d_buffer2[0][0],
                2. * qty * (gamma * cap).powi(2) / root.powi(3),
            ),
        ] {
            assert!((v - w).abs() < 2e-12, "{gross:e} {v} vs {w}");
        }
    }
}

#[test]
fn differential_debtrank_returns_cash_risk_even_at_a_tiny_nominal() {
    for h in [1., 1e-300, 1e-310, 1e-320] {
        let mut s = base_eisenberg_noe_spec(vec![h], vec![vec![0.]], vec![2. * h]);
        let risk = |s: &SystemicClearingSpec| {
            try_compute_differential_debtrank(
                s,
                ClearingEquilibriumBranch::Greatest,
                &Default::default(),
            )
            .unwrap()
        };
        let r = risk(&s);
        assert!((r.d_systemic_loss_d_buffer[0] + 1.).abs() < 1e-13);
        assert_eq!(r.d2_systemic_loss_d_buffer2[0][0], 0.);
        s.initial_prices = vec![h];
        s.illiquid_holdings = vec![vec![2.]];
        s.impact_gamma = vec![0.];
        let r = risk(&s);
        assert_eq!(r.d_systemic_loss_d_buffer[0], 0.);
        assert_eq!(r.d2_systemic_loss_d_buffer2[0][0], 0.);
        assert_eq!(r.d_equity_d_buffer[0], 1.);
    }
}

#[test]
fn tiny_price_debtrank_restores_the_original_hessian_units() {
    let gamma = 0.08;
    let root = (1.0_f64 - 4. * gamma).sqrt();
    for h in [1., 1e-160, 1e-210, 1e-300, 1e-310] {
        let mut s = base_eisenberg_noe_spec(vec![h], vec![vec![0.]], vec![2. * h]);
        s.initial_prices = vec![h];
        s.illiquid_holdings = vec![vec![2.]];
        s.impact_gamma = vec![gamma];
        s.impact_model = PriceImpactModel::ClippedLinear;
        let r = try_compute_differential_debtrank(
            &s,
            ClearingEquilibriumBranch::Greatest,
            &Default::default(),
        );
        if h < 1e-309 {
            assert!(matches!(
                r,
                Err(SystemicClearingError::NonFiniteOutput { .. })
            ));
            continue;
        }
        let r = r.unwrap();
        assert!((r.d_systemic_loss_d_buffer[0] + 2. * gamma / root).abs() < 2e-12);
        assert!(
            (r.d2_systemic_loss_d_buffer2[0][0] * h - 4. * gamma * gamma / root.powi(3)).abs()
                < 2e-12
        );
    }
}

#[test]
fn nearly_paid_default_keeps_unpaid_cash_and_its_risk() {
    let branch = ClearingEquilibriumBranch::Greatest;
    let cfg = SystemicClearingConfig {
        regime_boundary_tol: 0.,
        ..Default::default()
    };
    for h in [1., 1e8, 1e12, 1e16, 1e20, 1e100] {
        let mut s =
            base_eisenberg_noe_spec(vec![h, 0.], vec![vec![0., 1.], vec![0., 0.]], vec![h, 0.]);
        let mut a = convert_spec(&s, Dual2::<1>::from_f64);
        a.interbank_liabilities[0][1] = Dual2::variable(1., 0);
        let r = try_solve_systemic_clearing_branch(&a, branch, &cfg).unwrap();
        // An additional loan L makes total shortfall L and external loss H L/(H+L).
        let share = h / (h + 1.);
        assert_eq!(r.regimes[0], NodeRegime::Defaulting);
        for (v, w) in [
            (r.total_payment_shortfall.val, 1.),
            (r.total_payment_shortfall.d1[0], 1.),
            (r.external_creditor_shortfall.val, share),
            (r.external_creditor_shortfall.d1[0], share * share),
            (
                r.external_creditor_shortfall.d2[0][0] * h,
                -2. * share.powi(3),
            ),
        ] {
            assert!((v - w).abs() < 2e-12, "{h:e} {v} vs {w}");
        }

        // A unit CCP cash call instead leaves one unit of defaulted external
        // debt, plus the other institution's own half-unit of unpaid debt.
        s.interbank_liabilities[0][1] = 0.;
        s.external_liabilities[1] = 0.5;
        s.ccp_waterfall = Some(CcpWaterfallSpec {
            member_default_loss: vec![0., 1.],
            initial_margin: vec![0.; 2],
            default_fund: vec![2., 0.],
            vmgh_eligible_gains: vec![],
            vmgh_haircut_cap: 0.,
            skin_in_the_game: 0.,
            assessment_caps: vec![],
            vmgh_placement: VmghPlacement::BeforeMutualization,
        });
        let r = try_solve_systemic_clearing_branch(&s, branch, &cfg).unwrap();
        assert_eq!(r.ccp_waterfall_drain, 1.);
        assert!((r.total_payment_shortfall - 1.5).abs() < 2e-12);
        assert!((r.external_creditor_shortfall - 1.5).abs() < 2e-12);
        assert!((r.total_systemic_loss - 2.5).abs() < 2e-12);
    }
}

#[test]
fn nested_recovery_satisfies_both_reciprocal_default_equations() {
    type J = ql_ad::Jet1<Dual2<1>>;
    let net = base_eisenberg_noe_spec(vec![0.3; 2], vec![vec![0., 1.], vec![1., 0.]], vec![1.; 2]);
    let mut s = convert_spec(&net, J::from_f64);
    let x = J::variable(Dual2::variable(1., 0));
    s.external_liabilities[0] = x;
    let r = try_solve_systemic_clearing_firesale(&s, &Default::default()).unwrap();
    for branch in [r.greatest, r.least] {
        let a = branch.recovery_ratios[0];
        let b = branch.recovery_ratios[1];
        // (1+x)a = .3+b and 2b = .3+a imply a = .9/(1+2x).
        assert!((a.dv.d2[0][0] + 8. / 15.).abs() < 1e-13);
        assert!((b.dv.d2[0][0] + 4. / 15.).abs() < 1e-13);
    }
}

#[test]
fn coupled_clearing_separates_funded_and_unfunded_cycles() {
    // All assets of the first pair are sold. Only an unendowed second
    // pair admits distinct circular payments. Its maximum gap is ten.
    for h in [1., 1e8, 1e16] {
        for endowment in [0., 1.] {
            let mut s = base_eisenberg_noe_spec(
                vec![10., 10., endowment, 0.],
                vec![
                    vec![0., h, 0., 0.],
                    vec![h, 0., 0., 0.],
                    vec![0., 0., 0., 5.],
                    vec![0., 0., 5., 0.],
                ],
                vec![100., 100., 0., 0.],
            );
            s.illiquid_holdings = vec![vec![10.], vec![10.], vec![0.], vec![0.]];
            s.initial_prices = vec![1.];
            s.impact_gamma = vec![0.01];
            let r = try_solve_systemic_clearing_firesale(&s, &Default::default()).unwrap();
            let multiple = endowment == 0.;
            assert_eq!(r.has_multiple_equilibria, multiple);
            assert_eq!(r.multiplicity_gap_l1, if multiple { 10. } else { 0. });
            assert_eq!(r.greatest.payments[2..], [5.; 2]);
            assert_eq!(
                r.least.payments[2..],
                if multiple { [0.; 2] } else { [5.; 2] }
            );
            for br in [r.greatest, r.least] {
                let cash = 10. + 10. * (-0.2_f64).exp();
                for &paid in &br.external_payments[..2] {
                    assert!((paid - cash).abs() < 2e-12);
                }
                assert!(br.flow_of_funds_residual.abs() < 2e-12);
            }
        }
    }
}

#[test]
fn reciprocal_default_preserves_the_creditors_cash_threshold() {
    for h in [1e4, 1e16, 1e19, 1e100] {
        let mut s = base_eisenberg_noe_spec(
            vec![10., 200.],
            vec![vec![0., h], vec![h, 0.]],
            vec![100.; 2],
        );
        // A misses 90. Its creditor B loses 90 H/(100+H), even when
        // the rounded recovery ratio of A is 1.
        let r = try_solve_systemic_clearing_firesale(&s, &Default::default()).unwrap();
        assert!(!r.has_multiple_equilibria);
        for br in [r.greatest, r.least] {
            assert_eq!(
                br.regimes,
                [NodeRegime::Defaulting, NodeRegime::SolventNoLiquidation]
            );
            let external = 90. * 100. / (100. + h);
            assert!((br.equities[1] - 10. - external).abs() < 2e-12);
            assert!((br.external_creditor_shortfall / external - 1.).abs() < 2e-12);
            assert!((br.total_payment_shortfall - 90.).abs() < 2e-12);
            assert!(br.flow_of_funds_residual.abs() < 2e-12);
        }
        // Five units less than required in aggregate. Both must default.
        s.liquid_buffers[1] = 185.;
        let r = try_solve_systemic_clearing_firesale(&s, &Default::default()).unwrap();
        assert!(!r.has_multiple_equilibria);
        for br in [r.greatest, r.least] {
            assert_eq!(br.regimes, [NodeRegime::Defaulting; 2]);
            assert!((br.external_creditor_shortfall - 5.).abs() < 2e-12);
            assert!((br.total_payment_shortfall / (h + 100.) - 0.05).abs() < 2e-12);
        }
    }
}

#[test]
fn fire_sale_risk_survives_large_reciprocal_notional_and_ccp_debt() {
    type J = Dual2<3>;
    let cfg = SystemicClearingConfig {
        regime_boundary_tol: 0.,
        ..Default::default()
    };
    for h in [100., 1e8, 1e16, 1e100] {
        for assessment in [false, true] {
            let mut s = base_eisenberg_noe_spec(
                vec![10.; 2],
                vec![vec![0., h], vec![h, 0.]],
                vec![100.; 2],
            );
            s.illiquid_holdings = vec![vec![10.]; 2];
            s.initial_prices = vec![1.];
            s.impact_gamma = vec![0.01];
            if assessment {
                s.ccp_waterfall = Some(CcpWaterfallSpec {
                    member_default_loss: vec![60.; 2],
                    initial_margin: vec![10.; 2],
                    default_fund: vec![0.; 2],
                    vmgh_eligible_gains: vec![],
                    vmgh_haircut_cap: 0.,
                    skin_in_the_game: 0.,
                    assessment_caps: vec![200.; 2],
                    vmgh_placement: VmghPlacement::AfterDefaulterIm,
                });
            }
            let mut active = convert_spec(&s, J::from_f64);
            let e = J::variable(10., 0);
            let loan = J::variable(1., 1) * h;
            let gamma = J::variable(0.01, 2);
            active.liquid_buffers.fill(e);
            active.impact_gamma[0] = gamma;
            active.interbank_liabilities[0][1] = loan;
            active.interbank_liabilities[1][0] = loan;
            // Each assessment uses cash first. The remainder is pari passu
            // with external claims. Reciprocal payments cancel exactly.
            let v = 10. * (-20. * gamma).exp();
            let ratio = if assessment {
                v / (150. - e)
            } else {
                (e + v) / 100.
            };
            let loss = 2. * (loan + 100.) * (1. - ratio);
            for branch in [
                ClearingEquilibriumBranch::Greatest,
                ClearingEquilibriumBranch::Least,
            ] {
                let r = try_solve_systemic_clearing_branch(&active, branch, &cfg).unwrap();
                for (got, want) in [
                    (r.recovery_ratios[0], ratio),
                    (r.total_payment_shortfall, loss),
                ] {
                    let lanes = |u: J| {
                        std::iter::once(u.val)
                            .chain(u.d1)
                            .chain(u.d2.into_iter().flatten())
                    };
                    for (g, w) in lanes(got).zip(lanes(want)) {
                        assert!((g - w).abs() < 1e-10 * (1. + w.abs()), "{h:e} {g} vs {w}");
                    }
                }
            }
        }
    }
}

#[test]
fn a_large_loan_keeps_the_partial_sale_price_jacobian() {
    let cfg = SystemicClearingConfig {
        regime_boundary_tol: 0.,
        ..Default::default()
    };
    for h in [1e4, 1e14, 1e19, 1e100] {
        let mut s = base_eisenberg_noe_spec(
            vec![10., 88.],
            vec![vec![0., h], vec![h, 0.]],
            vec![100., 0.],
        );
        s.illiquid_holdings = vec![vec![0.], vec![5.]];
        s.initial_prices = vec![1.];
        s.impact_gamma = vec![0.01];
        s.impact_model = PriceImpactModel::ClippedLinear;
        let mut z = convert_spec(&s, Dual2::<1>::from_f64);
        z.liquid_buffers[0] = Dual2::variable(10., 0);
        // Solvent B sells just enough to meet its funding gap. With
        // S = 1 - 0.01 Q and S Q = gap, the upper root clears.
        let share = h / (100. + h);
        let root = (1. - 0.04 * (90. * share - 88.)).sqrt();
        let r = try_solve_systemic_clearing_branch(&z, ClearingEquilibriumBranch::Greatest, &cfg)
            .unwrap();
        let p = r.clearing_prices[0];
        assert!((p.val - 0.5 * (1. + root)).abs() < 2e-12);
        assert!((p.d1[0] - 0.01 * share / root).abs() < 2e-12);
        assert!((p.d2[0][0] + 2. * (0.01 * share).powi(2) / root.powi(3)).abs() < 2e-12);
    }
}

#[test]
fn surviving_members_pay_the_used_ccp_tranche_even_at_extreme_scales() {
    for (loss, pool, cap) in [
        (1e-300, 1e200, 1e-200),
        (1e-180, 1e200, 1.),
        (1., 1e308, 1.),
    ] {
        let mut s = base_eisenberg_noe_spec(
            vec![0., 3. * loss, 4. * loss],
            vec![vec![0.; 3]; 3],
            vec![loss, 0., 0.],
        );
        let ratio = if pool == 1e308 { 1. } else { 3. };
        let amounts = vec![0., pool, ratio * pool];
        for stage in 0..3 {
            s.ccp_waterfall = Some(CcpWaterfallSpec {
                member_default_loss: vec![loss, 0., 0.],
                initial_margin: vec![0.; 3],
                default_fund: if stage == 1 {
                    amounts.clone()
                } else {
                    vec![0.; 3]
                },
                vmgh_eligible_gains: if stage == 0 { amounts.clone() } else { vec![] },
                vmgh_haircut_cap: cap,
                skin_in_the_game: 0.,
                assessment_caps: if stage == 2 { amounts.clone() } else { vec![] },
                vmgh_placement: VmghPlacement::AfterDefaulterIm,
            });
            let mut z = convert_spec(&s, Dual2::<1>::from_f64);
            z.ccp_waterfall.as_mut().unwrap().member_default_loss[0] = Dual2::variable(loss, 0);
            let r = try_solve_systemic_clearing_branch(
                &z,
                ClearingEquilibriumBranch::Greatest,
                &Default::default(),
            )
            .unwrap();
            let out = r.ccp_outcome.unwrap();
            assert!((r.ccp_waterfall_drain.val / loss - 1.).abs() < 2e-12);
            assert!((r.ccp_waterfall_drain.d1[0] - 1.).abs() < 2e-12);
            for (p, w) in
                out.member_ccp_charges
                    .iter()
                    .zip([0., 1. / (1. + ratio), ratio / (1. + ratio)])
            {
                assert!((p.val / loss - w).abs() < 2e-12);
                assert!((p.d1[0] - w).abs() < 2e-12);
            }
        }
    }
}

#[test]
fn positive_external_cash_survives_normalization_underflow() {
    // Dividing the source and outside claim by H first gives 0/0.
    let h = 1e50;
    let s = base_eisenberg_noe_spec(
        vec![1e-301; 2],
        vec![vec![0., h], vec![h, 0.]],
        vec![1e-300; 2],
    );
    let r = try_solve_systemic_clearing_firesale(&s, &Default::default()).unwrap();
    assert!(!r.has_multiple_equilibria);
    for br in [r.greatest, r.least] {
        assert!((br.recovery_ratios[0] - 0.1).abs() < 2e-14);
        assert!((br.external_payments[1] / 1e-301 - 1.).abs() < 2e-14);
    }
}

#[test]
fn a_change_in_sale_price_reaches_the_creditor_before_convergence() {
    // At H = 1e20 the debtor's displayed ratio stays at 1 even as the
    // price moves. Its sale of X units raises X S, reducing the creditor's
    // funding gap by that amount. The combined sale is gap/S.
    let h = 1e20;
    let gap = 24.999999;
    let mut s = base_eisenberg_noe_spec(
        vec![10., 90. - gap],
        vec![vec![0., h], vec![h, 0.]],
        vec![100., 0.],
    );
    s.initial_prices = vec![1.];
    s.impact_gamma = vec![0.01];
    s.impact_model = PriceImpactModel::ClippedLinear;
    let upper = 0.5 * (1. + (1. - 0.04 * gap).sqrt());
    let cfg = SystemicClearingConfig {
        max_iterations: 40,
        ..Default::default()
    };
    for x in [0., 0.2] {
        s.illiquid_holdings = vec![vec![x], vec![60.]];
        let r = try_solve_systemic_clearing_branch(&s, ClearingEquilibriumBranch::Greatest, &cfg)
            .unwrap();
        assert!((r.clearing_prices[0] - upper).abs() < 2e-11);
        assert!(r.flow_of_funds_residual.abs() < 2e-12);
    }
}
