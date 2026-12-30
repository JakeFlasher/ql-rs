use ql_ad::{Dual, Dual2, Real, TapeScope, TapeVar};
use ql_curves::{FlatForwardCurve, YieldTermStructure, ZeroCurve};
use ql_instruments::{SwapType, VanillaSwapSpec};
use ql_math::probabilist_gauss_hermite;
use ql_models::{
    CrossAssetModel, EqBsComponent, FxBsComponent, HullWhite1F, InfDkComponent,
    IrLgm1fParametrization,
};
use ql_scripting::{
    CompiledDslProgram, DslEvent, DslExpr, DslStmt, HistoricalFixings, ScriptDslProgram,
    compile_dsl_fuzzy, parse_script_dsl,
};
use ql_time::{BitsetCalendar, BusinessDayConvention, Date, DayCounter, Period};
use ql_xva::{
    AnticipatedBsdeXvaSpec, BermudanSettlement, BilateralFundingSpec, CamAmcBasisKind,
    CamAmcBermudanSwaption, CamAmcCubeConfig, CamAmcCubeError, CamAmcDslScript, CamAmcFxTarf,
    CamConstNotionalXccyFixedFloat, CamCubeValueMode, CamDslAssetBinding, CamFxForward,
    CamFxResetSwap, CamMarketData, CamNettingTrade, CamPathGenerator, CamVanillaSwap,
    CamZeroCouponInflationSwap, CrossAssetAmcCubeEngine, CsaTerms, NettingSetSwap, TarfCapMode,
    XccyLegKind, XvaCloseOutConvention, analytical_t0_trade_value, compute_bilateral_xva,
    compute_cam_numeraire_xva, expected_positive_exposure, simulate_hw1f_exposure_cube,
    solve_anticipated_bsde_xva,
};
use std::sync::Arc;

#[test]
fn cam_market_data_retains_fx_carry_between_adjacent_times() {
    let c = Dual2::<2>::from_value;
    let ir = IrLgm1fParametrization::from_lgm_constant(c(0.), c(0.)).unwrap();
    let model = CrossAssetModel::try_ir_fx(
        vec![ir.clone(), ir],
        vec![FxBsComponent::constant(c(1.), c(0.)).unwrap()],
        CrossAssetModel::identity_correlation(3),
    )
    .unwrap();
    let dom = FlatForwardCurve::new(Date(0), Dual2::variable(0.035, 0));
    let foreign = FlatForwardCurve::new(Date(0), Dual2::variable(0.02, 1));
    let market = CamMarketData::from_ir_curves(vec![&dom, &foreign]);
    let grid = [1., 1f64.next_up()];
    let propagator = ql_models::CrossAssetStepPropagator::new(&model, &market, &grid).unwrap();
    let end = propagator.propagate_terminal(&[c(0.); 3]).unwrap();
    let carry = end[model.fx_state_idx(0)] / (grid[1] - grid[0]);
    assert!((carry.val - 0.015).abs() < 1e-16);
    assert_eq!(carry.d1, [1., -1.]);
    assert_eq!(carry.d2, [[0.; 2]; 2]);
}

/// Exact 1D LGM1F Gauss-Hermite backward-induction reference pricer for a co-terminal
/// Bermudan swaption (continuous-state equivalent of a converged Hull-White trinomial tree).
#[allow(clippy::too_many_arguments)]
fn lgm1f_exact_bermudan_reference(
    lgm: &IrLgm1fParametrization<f64>,
    curve: &impl YieldTermStructure<f64>,
    notional: f64,
    fixed_rate: f64,
    exercise_times: &[f64],
    payment_times: &[f64],
    accruals: &[f64],
    is_payer: bool,
) -> f64 {
    let gh = probabilist_gauss_hermite(25).unwrap();
    let gh_nodes = gh.nodes();
    let gh_weights = gh.weights();
    let n_grid = 201usize;
    let z_max_sigma = 6.5_f64;

    let swap_deflated_intrinsic = |t_ex: f64, z: f64| -> f64 {
        let mut fixed = 0.0;
        let mut last_t = None;
        for (&tp, &tau) in payment_times.iter().zip(accruals) {
            if tp > t_ex + 1e-12 {
                fixed += fixed_rate * tau * lgm.discount_bond(curve, t_ex, tp, z);
                last_t = Some(tp);
            }
        }
        let Some(t_last) = last_t else {
            return 0.0;
        };
        let floating = 1.0 - lgm.discount_bond(curve, t_ex, t_last, z);
        let raw = notional
            * if is_payer {
                floating - fixed
            } else {
                fixed - floating
            };
        raw / lgm.numeraire(curve, t_ex, z)
    };

    let n_ex = exercise_times.len();
    let grids: Vec<Vec<f64>> = exercise_times
        .iter()
        .map(|&t| {
            let sd = lgm.sqrt_zeta(t).max(1e-8);
            (0..n_grid)
                .map(|i| {
                    let frac = -1.0 + 2.0 * (i as f64) / ((n_grid - 1) as f64);
                    frac * z_max_sigma * sd
                })
                .collect()
        })
        .collect();

    let interp_linear = |xs: &[f64], ys: &[f64], x: f64| -> f64 {
        if x <= xs[0] {
            return ys[0];
        }
        let last = xs.len() - 1;
        if x >= xs[last] {
            return ys[last];
        }
        let pos = xs.partition_point(|&g| g < x).clamp(1, last);
        let w = (x - xs[pos - 1]) / (xs[pos] - xs[pos - 1]);
        ys[pos - 1] * (1.0 - w) + ys[pos] * w
    };

    // Terminal exercise date value in numeraire-deflated units.
    let t_last_ex = exercise_times[n_ex - 1];
    let mut vals: Vec<f64> = grids[n_ex - 1]
        .iter()
        .map(|&z| swap_deflated_intrinsic(t_last_ex, z).max(0.0))
        .collect();

    for j in (0..(n_ex - 1)).rev() {
        let t_curr = exercise_times[j];
        let t_next = exercise_times[j + 1];
        let step_sd = (lgm.zeta(t_next) - lgm.zeta(t_curr)).max(0.0).sqrt();
        let mut next_vals = Vec::with_capacity(n_grid);
        for &z in &grids[j] {
            let cont: f64 = gh_nodes
                .iter()
                .zip(gh_weights)
                .map(|(&xi, &w)| w * interp_linear(&grids[j + 1], &vals, z + step_sd * xi))
                .sum();
            let intr = swap_deflated_intrinsic(t_curr, z);
            next_vals.push(cont.max(intr));
        }
        vals = next_vals;
    }

    let step_sd0 = lgm.sqrt_zeta(exercise_times[0]);
    gh_nodes
        .iter()
        .zip(gh_weights)
        .map(|(&xi, &w)| w * interp_linear(&grids[0], &vals, step_sd0 * xi))
        .sum()
}

fn mean_and_se(samples: &[f64]) -> (f64, f64) {
    let n = samples.len() as f64;
    let mean = samples.iter().sum::<f64>() / n;
    let var = samples.iter().map(|x| (x - mean) * (x - mean)).sum::<f64>() / (n - 1.0);
    (mean, (var / n).sqrt())
}

#[test]
fn test1_single_currency_vanilla_swap_matches_hw1f_martingale_zciis_and_numeraire_xva() {
    let ref_date = Date::from_ymd(2025, 1, 2).unwrap();
    let dom_curve = ZeroCurve::new(
        ref_date,
        vec![0.5, 1.0, 2.0, 3.0, 5.0, 7.0],
        vec![0.028, 0.030, 0.033, 0.035, 0.038, 0.040],
    );
    let inf_curve = FlatForwardCurve::new(ref_date, 0.022);
    let kappa = 0.08;
    let sigma = 0.011;

    let ir0 = IrLgm1fParametrization::from_hull_white_constant(kappa, sigma).unwrap();
    let inf0 = InfDkComponent::from_hull_white_constant(0, 100.0, 0.06, 0.008).unwrap();
    let corr = vec![vec![1.0, 0.30], vec![0.30, 1.0]];
    let cam = CrossAssetModel::try_new(vec![ir0], vec![], vec![inf0], vec![], vec![], vec![], corr)
        .unwrap();
    let market =
        CamMarketData::from_ir_curves(vec![&dom_curve]).with_inflation_curves(vec![&inf_curve]);

    let legacy_swap = NettingSetSwap {
        notional: 100_000.0,
        fixed_rate: 0.036,
        payment_times: vec![1.0, 2.0, 3.0, 4.0, 5.0],
        accruals: vec![1.0; 5],
        is_payer: true,
    };
    let cam_swap = CamVanillaSwap::from_netting_set_swap(&legacy_swap, 0);
    let cam_trade = CamNettingTrade::VanillaSwap(cam_swap);

    // Verify ql-instruments ResolvedVanillaSwap conversion path too.
    let cal = Arc::new(BitsetCalendar::weekends_only());
    let resolved_swap = VanillaSwapSpec {
        effective_date: ref_date,
        termination_date: Date::from_ymd(2030, 1, 2).unwrap(),
        notional: 100_000.0,
        fixed_rate_or_coupon: 0.036,
        fixed_tenor: Period::Years(1),
        float_tenor: Period::Years(1),
        calendar: cal,
        bdc: BusinessDayConvention::ModifiedFollowing,
        fixed_dc: DayCounter::Act365Fixed,
        float_dc: DayCounter::Act365Fixed,
        swap_type: SwapType::Payer,
    }
    .resolve(ref_date);
    let from_inst = CamVanillaSwap::<f64>::from_resolved_vanilla_swap(&resolved_swap, 0).unwrap();
    assert_eq!(from_inst.payment_times.len(), 5);
    assert!(from_inst.is_payer);

    let grid = [0.5, 1.0, 2.0, 3.0, 4.0];
    let hw_grid = [1.0, 2.0, 3.0, 4.0];
    let engine = CrossAssetAmcCubeEngine::new(
        CamAmcCubeConfig::default()
            .with_paths(8_192, 2_048)
            .with_seeds(42, 43),
    );
    let out = engine
        .simulate_single_netting_set(&cam, &market, std::slice::from_ref(&cam_trade), &grid)
        .unwrap();

    // 1. Exact t=0 swap NPV matches deflated MC mean at pre-coupon date t=0.5 within 2 SE.
    let exact_t0 = analytical_t0_trade_value(&cam, &market, &cam_trade)
        .unwrap()
        .unwrap();
    let deflated = out.deflated_cube();
    let (mc_t0, se_t0) = mean_and_se(deflated.time_slice(0, 0));
    assert!(
        (mc_t0 - exact_t0).abs() <= 2.5 * se_t0,
        "swap deflated mean at t=0.5 ({mc_t0:.4}) deviates from exact t=0 ({exact_t0:.4}) by > 2.5 SE ({se_t0:.4})"
    );

    // 2. EPE/ENE at payment dates [1, 2, 3, 4] closely match simulate_hw1f_exposure_cube.
    let hw = HullWhite1F { a: kappa, sigma };
    let hw_cube = simulate_hw1f_exposure_cube(
        &hw,
        &dom_curve,
        std::slice::from_ref(&legacy_swap),
        &hw_grid,
        8_192,
        42,
    );
    let cam_epe = expected_positive_exposure(&out.cube);
    let hw_epe = expected_positive_exposure(&hw_cube);
    for (idx, &t) in hw_grid.iter().enumerate() {
        let cam_e = cam_epe[idx + 1]; // offset 1 because grid starts at 0.5
        let hw_e = hw_epe[idx];
        let rel_diff = (cam_e - hw_e).abs() / hw_e.max(1.0);
        assert!(
            rel_diff < 0.06,
            "t={t}: CAM EPE ({cam_e:.2}) vs HW1F EPE ({hw_e:.2}) rel_diff={rel_diff:.4}"
        );
    }

    // 3. ZCIIS martingale parity: E^{N_0}[V_ZCIIS(t) / N_0(t)] == exact V_ZCIIS(0).
    let zciis_trade = CamNettingTrade::ZeroCouponInflationSwap(CamZeroCouponInflationSwap {
        inf_idx: 0,
        notional: 100_000.0,
        fixed_rate: 0.020,
        maturity: 5.0,
        fixed_term_years: 5.0,
        receive_inflation: true,
    });
    let zciis_t0 = analytical_t0_trade_value(&cam, &market, &zciis_trade)
        .unwrap()
        .unwrap();
    let zciis_out = engine
        .simulate_single_netting_set(&cam, &market, &[zciis_trade], &[1.0, 2.5, 4.0])
        .unwrap();
    let zciis_def = zciis_out.deflated_cube();
    for (k, &t) in [1.0, 2.5, 4.0].iter().enumerate() {
        let (mc_mean, mc_se) = mean_and_se(zciis_def.time_slice(0, k));
        assert!(
            (mc_mean - zciis_t0).abs() <= 2.5 * mc_se,
            "ZCIIS martingale at t={t}: mc={mc_mean:.4} vs exact={zciis_t0:.4}, se={mc_se:.4}"
        );
    }

    // 4. ValueMode invariance & numeraire-weighted XVA parity with compute_bilateral_xva.
    let cpty_surv: Vec<f64> = grid.iter().map(|&t| (-0.02 * t).exp()).collect();
    let own_surv: Vec<f64> = grid.iter().map(|&t| (-0.01 * t).exp()).collect();
    let funding_spec = BilateralFundingSpec {
        lgd_counterparty: 0.60,
        lgd_own: 0.60,
        funding_borrow_spread: 0.008,
        funding_lend_spread: 0.003,
        collateral_pay_spread: 0.001,
        collateral_rec_spread: 0.001,
        close_out: XvaCloseOutConvention::RiskFree,
    };
    let out_deflated_mode = CrossAssetAmcCubeEngine::new(
        CamAmcCubeConfig::default()
            .with_paths(8_192, 2_048)
            .with_seeds(42, 43)
            .with_value_mode(CamCubeValueMode::NumeraireDeflatedDomestic),
    )
    .simulate_single_netting_set(&cam, &market, std::slice::from_ref(&cam_trade), &grid)
    .unwrap();

    let xva_from_undisc =
        compute_cam_numeraire_xva(&out, None, &cpty_surv, &own_surv, &funding_spec).unwrap();
    // Both means are representable even when the path totals are not.
    let mut large = out.clone();
    large.cube = ql_xva::NpvCube::try_new(1, vec![0., 1.], 3).unwrap();
    large.numeraire = vec![2.; 6];
    large.cube.time_slice_mut(0, 0).fill(1e308);
    large.cube.time_slice_mut(0, 1).fill(-1e308);
    for close_out in [
        XvaCloseOutConvention::RiskFree,
        XvaCloseOutConvention::Replacement,
    ] {
        let report = compute_cam_numeraire_xva(
            &large,
            None,
            &[1., 0.98],
            &[1., 0.99],
            &BilateralFundingSpec {
                close_out,
                ..funding_spec
            },
        )
        .unwrap();
        assert_eq!(report.undiscounted_epe_profile, [1e308, 0.]);
        assert_eq!(report.undiscounted_ene_profile, [0., 1e308]);
        assert_eq!(report.discounted_epe_profile, [5e307, 0.]);
        assert_eq!(report.discounted_ene_profile, [0., 5e307]);
        assert!(report.bilateral.total_xva.is_finite());
    }
    let xva_from_defl = compute_cam_numeraire_xva(
        &out_deflated_mode,
        None,
        &cpty_surv,
        &own_surv,
        &funding_spec,
    )
    .unwrap();
    assert!(
        (xva_from_undisc.bilateral.total_xva - xva_from_defl.bilateral.total_xva).abs() < 1e-11
    );

    // Feeding NumeraireDeflatedDomestic cube with unit OIS DFs into compute_bilateral_xva
    // matches compute_cam_numeraire_xva to machine precision!
    let ones = vec![1.0; grid.len()];
    let bilat_defl = compute_bilateral_xva(
        &out_deflated_mode.cube,
        None,
        &ones,
        &cpty_surv,
        &own_surv,
        &funding_spec,
    );
    assert!(
        (xva_from_undisc.bilateral.cva - bilat_defl.cva).abs() < 1e-11,
        "numeraire CVA ({}) vs deflated bilateral CVA ({})",
        xva_from_undisc.bilateral.cva,
        bilat_defl.cva
    );
    assert!((xva_from_undisc.bilateral.total_xva - bilat_defl.total_xva).abs() < 1e-11);

    // Deterministic domestic rates (sigma = 0): compute_cam_numeraire_xva == compute_bilateral_xva on undiscounted cube!
    let det_ir = IrLgm1fParametrization::from_hull_white_constant(0.05, 0.0).unwrap();
    let fx_for_det = FxBsComponent::constant(1.10, 0.15).unwrap();
    let ir_for_det = IrLgm1fParametrization::from_hull_white_constant(0.05, 0.01).unwrap();
    let det_cam = CrossAssetModel::try_ir_fx(
        vec![det_ir, ir_for_det],
        vec![fx_for_det],
        CrossAssetModel::identity_correlation(3),
    )
    .unwrap();
    let for_curve = FlatForwardCurve::new(ref_date, 0.02);
    let det_market = CamMarketData::from_ir_curves(vec![&dom_curve, &for_curve]);
    let det_fx_fwd =
        CamNettingTrade::FxForward(CamFxForward::from_strike(1, 100_000.0, 1.15, 5.0, true));
    let det_out = CrossAssetAmcCubeEngine::new(CamAmcCubeConfig::default().with_paths(1_024, 256))
        .simulate_single_netting_set(&det_cam, &det_market, &[det_fx_fwd], &grid)
        .unwrap();
    let ois_dfs: Vec<f64> = grid.iter().map(|&t| dom_curve.discount_factor(t)).collect();
    let det_num_xva =
        compute_cam_numeraire_xva(&det_out, None, &cpty_surv, &own_surv, &funding_spec).unwrap();
    let det_bilat = compute_bilateral_xva(
        &det_out.cube,
        None,
        &ois_dfs,
        &cpty_surv,
        &own_surv,
        &funding_spec,
    );
    assert!(
        (det_num_xva.bilateral.cva - det_bilat.cva).abs() < 1e-11
            && (det_num_xva.bilateral.total_xva - det_bilat.total_xva).abs() < 1e-11,
        "deterministic-rate numeraire XVA ({:?}) must match bilateral XVA ({:?})",
        det_num_xva.bilateral,
        det_bilat
    );

    // Same parity under Replacement close-out fixed-point iteration with CSA.
    let rep_spec = BilateralFundingSpec {
        close_out: XvaCloseOutConvention::Replacement,
        ..funding_spec
    };
    let det_csa = CsaTerms {
        collateral: 0.0,
        threshold: 5_000.0,
    };
    let det_num_rep =
        compute_cam_numeraire_xva(&det_out, Some(&det_csa), &cpty_surv, &own_surv, &rep_spec)
            .unwrap();
    let det_bilat_rep = compute_bilateral_xva(
        &det_out.cube,
        Some(&det_csa),
        &ois_dfs,
        &cpty_surv,
        &own_surv,
        &rep_spec,
    );
    assert!(
        (det_num_rep.bilateral.total_xva - det_bilat_rep.total_xva).abs() < 1e-10,
        "deterministic-rate Replacement close-out mismatch: num={} vs bilat={}",
        det_num_rep.bilateral.total_xva,
        det_bilat_rep.total_xva
    );
}

#[test]
fn cam_bermudan_intercept_remains_finite_when_path_sum_overflows() {
    type D = Dual<1>;
    let c = D::from_value;
    let ir = IrLgm1fParametrization::from_lgm_constant(c(0.), c(0.)).unwrap();
    let model = CrossAssetModel::try_ir_fx(vec![ir], vec![], vec![vec![c(1.)]]).unwrap();
    let usd = FlatForwardCurve::new(Date(0), D::variable(0.05, 0));
    let market = CamMarketData::from_ir_curves(vec![&usd]);
    let n = 1e307;
    let trade = CamNettingTrade::AmcBermudanSwaption(CamAmcBermudanSwaption {
        ccy_idx: 0,
        notional: c(n),
        fixed_rate: c(-0.5),
        exercise_times: vec![1.],
        swap_start_times: None,
        payment_times: vec![2.],
        accruals: vec![1.],
        is_payer: true,
        settlement: BermudanSettlement::Physical,
        exercise_half_width: 0.,
    });
    let engine = CrossAssetAmcCubeEngine::new(
        CamAmcCubeConfig::default()
            .with_paths(64, 64)
            .with_value_mode(CamCubeValueMode::NumeraireDeflatedDomestic),
    );
    let out = engine
        .simulate_single_netting_set(&model, &market, &[trade], &[0., 0.5, 1.])
        .unwrap();
    let (a, b) = ((-0.05_f64).exp(), (-0.10_f64).exp());
    for x in out.cube.data {
        assert!((x.val / n - (a - 0.5 * b)).abs() < 1e-14);
        assert!((x.d[0] / n - (b - a)).abs() < 1e-14);
    }
}

#[test]
fn reset_principal_is_separate_from_initial_and_final_exchange() {
    type D = Dual<1>;
    let c = D::from_value;
    let ir = IrLgm1fParametrization::from_lgm_constant(c(0.), c(0.)).unwrap();
    let cam = CrossAssetModel::try_ir_fx(
        vec![ir.clone(), ir],
        vec![FxBsComponent::constant(D::variable(1.1, 0), c(0.)).unwrap()],
        CrossAssetModel::identity_correlation(3),
    )
    .unwrap();
    let usd = FlatForwardCurve::new(Date(0), c(0.05));
    let eur = FlatForwardCurve::new(Date(0), c(0.01));
    let market = CamMarketData::from_ir_curves(vec![&usd, &eur]);
    let engine = CrossAssetAmcCubeEngine::new(CamAmcCubeConfig::default().with_paths(2, 0));
    let times = [0., 0.25, 0.75, 1., 1.5, 2., 2.5, 3.];
    for (initial, last) in [(false, false), (true, false), (false, true), (true, true)] {
        for floating in [false, true] {
            let swap = CamNettingTrade::FxResetSwap(CamFxResetSwap {
                foreign_ccy_idx: 1,
                foreign_notional: c(1e6),
                start_time: 0.25,
                payment_times: vec![1., 2., 3.],
                accruals: vec![0.75, 1., 1.],
                domestic_leg: if floating {
                    XccyLegKind::Floating { spread: c(0.) }
                } else {
                    XccyLegKind::Fixed { rate: c(0.) }
                },
                foreign_leg: XccyLegKind::Fixed { rate: c(0.) },
                receive_foreign_leg: true,
                exchange_initial_notional: initial,
                exchange_final_notional: last,
            });
            let out = engine
                .simulate_single_netting_set(&cam, &market, &[swap], &times)
                .unwrap();
            // The two opening exchanges net to zero. At each reset the holder
            // receives the new domestic principal and returns the old one.
            let spot = |t: f64| 1.1 * (0.04 * t).exp();
            for (m, &horizon) in times.iter().enumerate() {
                let mut pv = 0.;
                for (s, t) in [(0.25, 1.), (1., 2.), (2., 3.)] {
                    if t > horizon {
                        let principal = if t < 3. || last {
                            spot(t) - spot(s)
                        } else {
                            0.
                        };
                        let coupon = if floating {
                            spot(s) * (0.05 * (t - s)).exp_m1()
                        } else {
                            0.
                        };
                        pv += 1e6 * (principal - coupon) * (-0.05 * (t - horizon)).exp();
                    }
                }
                let mark = out.cube.time_slice(0, m)[0];
                assert!(
                    (mark.val - pv).abs() < 2e-9,
                    "t={horizon}, {mark:?} vs {pv}"
                );
                assert!((mark.d[0] - pv / 1.1).abs() < 2e-9);
                if m == 0 {
                    assert_eq!(out.t0_trade_values[0][0].into_parts(), mark.into_parts());
                }
            }
        }
    }
}

#[test]
fn test2_multi_currency_fx_fwd_const_xccy_vs_fx_reset_swap_epe_and_martingale() {
    let ref_date = Date::from_ymd(2025, 1, 2).unwrap();
    let dom_curve = FlatForwardCurve::new(ref_date, 0.042);
    let for_curve = FlatForwardCurve::new(ref_date, 0.025);

    let ir0 = IrLgm1fParametrization::from_hull_white_constant(0.05, 0.010).unwrap();
    let ir1 = IrLgm1fParametrization::from_hull_white_constant(0.04, 0.009).unwrap();
    let fx1 = FxBsComponent::constant(1.12, 0.14).unwrap();
    let corr = vec![
        vec![1.0, 0.45, -0.25],
        vec![0.45, 1.0, 0.20],
        vec![-0.25, 0.20, 1.0],
    ];
    let cam = CrossAssetModel::try_ir_fx(vec![ir0, ir1], vec![fx1], corr).unwrap();
    let market = CamMarketData::from_ir_curves(vec![&dom_curve, &for_curve]);

    let pay_times = vec![1.0, 2.0, 3.0, 4.0, 5.0];
    let accruals = vec![1.0; 5];
    let n_for = 100_000.0;
    let n_dom = n_for * 1.12;

    // Par foreign fixed rate on 5Y curve so both XCCY swaps start near par.
    let ann_f: f64 = pay_times
        .iter()
        .map(|&t| for_curve.discount_factor(t))
        .sum();
    let par_k_f = (1.0 - for_curve.discount_factor(5.0)) / ann_f;

    let fx_fwd = CamNettingTrade::FxForward(CamFxForward::from_strike(1, n_for, 1.18, 5.0, true));
    let const_xccy = CamNettingTrade::ConstNotionalXccy(CamConstNotionalXccyFixedFloat {
        foreign_ccy_idx: 1,
        domestic_notional: n_dom,
        foreign_notional: n_for,
        start_time: 0.0,
        payment_times: pay_times.clone(),
        accruals: accruals.clone(),
        domestic_leg: XccyLegKind::Floating { spread: 0.0020 },
        foreign_leg: XccyLegKind::Fixed { rate: par_k_f },
        receive_foreign_leg: true,
        exchange_initial_notional: true,
        exchange_final_notional: true,
    });
    let reset_xccy = CamNettingTrade::FxResetSwap(CamFxResetSwap {
        foreign_ccy_idx: 1,
        foreign_notional: n_for,
        start_time: 0.0,
        payment_times: pay_times.clone(),
        accruals: accruals.clone(),
        domestic_leg: XccyLegKind::Floating { spread: 0.0020 },
        foreign_leg: XccyLegKind::Fixed { rate: par_k_f },
        receive_foreign_leg: true,
        exchange_initial_notional: true,
        exchange_final_notional: true,
    });
    let reset_float_float = CamNettingTrade::FxResetSwap(CamFxResetSwap {
        foreign_ccy_idx: 1,
        foreign_notional: n_for,
        start_time: 0.0,
        payment_times: pay_times,
        accruals,
        domestic_leg: XccyLegKind::Floating { spread: 0.0045 },
        foreign_leg: XccyLegKind::Floating { spread: 0.0 },
        receive_foreign_leg: true,
        exchange_initial_notional: true,
        exchange_final_notional: true,
    });

    let grid = [0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 4.5];
    let engine = CrossAssetAmcCubeEngine::new(
        CamAmcCubeConfig::default()
            .with_paths(8_192, 2_048)
            .with_seeds(2025, 2026),
    );

    // Separate legal netting sets: [0]=fx_fwd, [1]=const_xccy, [2]=reset_xccy, [3]=reset_float_float, [4]=combined.
    let netting_sets = vec![
        vec![fx_fwd.clone()],
        vec![const_xccy.clone()],
        vec![reset_xccy.clone()],
        vec![reset_float_float.clone()],
        vec![fx_fwd.clone(), const_xccy.clone(), reset_xccy.clone()],
    ];
    let out = engine
        .simulate_cube(&cam, &market, &netting_sets, &grid)
        .unwrap();
    let deflated = out.deflated_cube();

    // 1. Pre-first-coupon (t=0.5) deflated MC mean must match analytical t=0 NPV within 2 SE for every trade & netting set!
    for (ns, &exact_ns_t0) in out.t0_netting_set_values.iter().enumerate() {
        let (mc_mean, mc_se) = mean_and_se(deflated.time_slice(ns, 0));
        assert!(
            (mc_mean - exact_ns_t0).abs() <= 2.0 * mc_se,
            "netting set {ns}: deflated MC mean at t=0.5 ({mc_mean:.2}) vs analytical t=0 ({exact_ns_t0:.2}), se={mc_se:.2}"
        );
    }

    // 2. FX-resetting XCCY swap has dramatically lower long-dated EPE than constant-notional XCCY swap!
    let epe_ns = |ns: usize, k: usize| -> f64 {
        let slice = out.cube.time_slice(ns, k);
        slice.iter().map(|v| v.max(0.0)).sum::<f64>() / slice.len() as f64
    };
    let const_epe_4y = epe_ns(1, 7); // t = 4.0
    let reset_epe_4y = epe_ns(2, 7); // t = 4.0
    let const_epe_4_5y = epe_ns(1, 8); // t = 4.5
    let reset_epe_4_5y = epe_ns(2, 8); // t = 4.5

    assert!(
        reset_epe_4y < 0.25 * const_epe_4y,
        "4Y FX-resetting XCCY EPE ({reset_epe_4y:.2}) should be dramatically below constant-notional EPE ({const_epe_4y:.2})"
    );
    assert!(
        reset_epe_4_5y < 0.35 * const_epe_4_5y,
        "4.5Y FX-resetting XCCY EPE ({reset_epe_4_5y:.2}) should be dramatically below constant-notional EPE ({const_epe_4_5y:.2})"
    );

    // Floating-vs-floating resetting XCCY resets principal exposure cleanly at payment dates (t=2,3,4).
    let reset_ff_epe_4y = epe_ns(3, 7);
    assert!(
        reset_ff_epe_4y < 0.05 * const_epe_4y,
        "4Y float-float FX-resetting EPE ({reset_ff_epe_4y:.2}) should nearly vanish at reset date vs const ({const_epe_4y:.2})"
    );
}

fn small_bermudan_cube<T: Real>(
    rate: T,
    vol: f64,
    width: f64,
    settlement: BermudanSettlement,
    second: Option<f64>,
    config: &CamAmcCubeConfig,
    times: &[f64],
) -> Result<ql_xva::CamAmcCubeOutput<T>, CamAmcCubeError> {
    let curve = FlatForwardCurve::new(Date::from_ymd(2025, 1, 2).unwrap(), T::from_f64(0.04));
    let market = CamMarketData::from_ir_curves(vec![&curve]);
    let ir = IrLgm1fParametrization::from_hull_white_constant(T::from_f64(0.05), T::from_f64(vol))?;
    let cam = CrossAssetModel::try_ir_fx(vec![ir], vec![], vec![vec![T::one()]])?;
    let berm = CamNettingTrade::AmcBermudanSwaption(CamAmcBermudanSwaption {
        ccy_idx: 0,
        notional: T::from_f64(1e6),
        fixed_rate: rate,
        exercise_times: std::iter::once(1.).chain(second).collect(),
        swap_start_times: None,
        payment_times: if second.is_some() {
            vec![2., 3., 4.]
        } else {
            vec![2.]
        },
        accruals: vec![1.; if second.is_some() { 3 } else { 1 }],
        is_payer: true,
        settlement,
        exercise_half_width: width,
    });
    CrossAssetAmcCubeEngine::new(config.clone()).simulate_single_netting_set(
        &cam,
        &market,
        &[berm],
        times,
    )
}

#[test]
fn smooth_exercise_excludes_losing_swaps_and_preserves_settlement_weights() {
    let cfg = CamAmcCubeConfig::default()
        .with_paths(8, 8)
        .with_value_mode(CamCubeValueMode::NumeraireDeflatedDomestic);
    let times = [0., 0.5, 1., 1.5, 2.];
    for settlement in [
        BermudanSettlement::Physical,
        BermudanSettlement::CashSettled,
    ] {
        let value = |rate: f64| {
            small_bermudan_cube(rate, 0., 1000., settlement, None, &cfg, &times)
                .unwrap()
                .t0_trade_values[0][0]
        };
        let loss = small_bermudan_cube(0.0412, 0., 1000., settlement, None, &cfg, &times).unwrap();
        assert_eq!(loss.t0_trade_values[0][0], 0.);
        assert!(loss.cube.data.iter().all(|&x| x == 0.));

        let rate = 0.0404;
        let jet = small_bermudan_cube(
            Dual::<1>::variable(rate, 0),
            0.,
            1000.,
            settlement,
            None,
            &cfg,
            &times,
        )
        .unwrap();
        let pv = jet.t0_trade_values[0][0];
        assert!(pv.val > 0. && pv.val < 1000.);
        let h = 1e-8;
        let fd = (value(rate + h) - value(rate - h)) / (2. * h);
        assert!((pv.d[0] / fd - 1.).abs() < 1e-8);
        let mark = jet.cube.time_slice(0, 2)[0];
        if settlement == BermudanSettlement::Physical {
            assert!((mark.val - pv.val).abs() < 1e-10);
            assert!((mark.d[0] / pv.d[0] - 1.).abs() < 1e-12);
        } else {
            assert_eq!((mark.val, mark.d), (0., [0.]));
        }
    }
}

#[test]
fn bermudan_exposure_rows_sharing_a_simulation_date_keep_the_same_mark() {
    let cfg = CamAmcCubeConfig::default().with_paths(32, 32);
    let times = [0.5, 0.5 + 5e-13, 0.5 + 8e-13, 1.];
    for vol in [0., 0.011] {
        let out = small_bermudan_cube(
            0.035,
            vol,
            0.,
            BermudanSettlement::CashSettled,
            None,
            &cfg,
            &times,
        )
        .unwrap();
        assert_eq!(out.cube.times, times);
        let first = out.cube.time_slice(0, 0);
        assert!(first.iter().any(|&v| v > 0.));
        assert_eq!(first, out.cube.time_slice(0, 1));
        assert_eq!(first, out.cube.time_slice(0, 2));
        assert!(out.cube.time_slice(0, 3).iter().all(|&v| v == 0.));
    }
}

#[test]
fn stochastic_amc_regressions_require_disjoint_effective_streams() {
    for (generator, train, val) in [
        (CamPathGenerator::PhiloxAntithetic, 7, 7),
        (CamPathGenerator::SobolQmc, 7, 7 ^ 0x1_0000_0001),
        (CamPathGenerator::SobolQmc, 0, 1),
    ] {
        let cfg = CamAmcCubeConfig::default()
            .with_paths(4, 4)
            .with_path_generator(generator)
            .with_seeds(val, train);
        let run = |vol, two, times: &[f64]| {
            small_bermudan_cube(
                0.035,
                vol,
                0.,
                BermudanSettlement::Physical,
                if two { Some(2.) } else { None },
                &cfg,
                times,
            )
        };
        assert!(run(0., true, &[0., 0.5]).is_ok());
        assert!(run(0.011, false, &[0., 1.]).is_ok());
        for result in [run(0.011, true, &[0.]), run(0.011, false, &[0., 0.5])] {
            assert!(matches!(
                result,
                Err(CamAmcCubeError::InvalidConfiguration(_))
            ));
        }
    }
}

#[test]
fn bermudan_continuation_ends_after_all_rights_on_the_same_simulation_date() {
    let cfg = CamAmcCubeConfig::default()
        .with_paths(32, 32)
        .with_value_mode(CamCubeValueMode::NumeraireDeflatedDomestic);
    for (gap, same) in [(1e-13, true), (5e-12, false)] {
        let dates = [1., 1. + gap, 1.5];
        let run = |vol, width, settlement| {
            small_bermudan_cube(
                Dual::<1>::variable(0.0404, 0),
                vol,
                width,
                settlement,
                Some(dates[1]),
                &cfg,
                &dates,
            )
            .unwrap()
        };
        for (vol, width) in [(0., 4000.), (0.011, 0.)] {
            let cash = run(vol, width, BermudanSettlement::CashSettled);
            let final_row = usize::from(!same);
            for &x in &cash.cube.data[final_row * cfg.n_paths..] {
                assert_eq!(x.into_parts(), (0., [0.]));
            }
            if !same && vol == 0. {
                assert!(cash.cube.time_slice(0, 0)[0].val > 0.);
            }
        }
        let physical = run(0., 4000., BermudanSettlement::Physical);
        let entry = physical.t0_trade_values[0][0];
        for m in usize::from(!same)..dates.len() {
            let value = physical.cube.time_slice(0, m)[0];
            assert!((value.val - entry.val).abs() < 1e-7);
            assert!((value.d[0] - entry.d[0]).abs() < 1e-4);
        }
    }
}

#[test]
fn test3_amc_bermudan_swaption_bounds_jamshidian_and_bilateral_absde_xva() {
    let ref_date = Date::from_ymd(2025, 1, 2).unwrap();
    let dom_curve = ZeroCurve::new(
        ref_date,
        vec![0.5, 1.0, 2.0, 3.0, 4.0, 5.0],
        vec![0.030, 0.032, 0.035, 0.037, 0.039, 0.040],
    );
    let for_curve = FlatForwardCurve::new(ref_date, 0.026);
    let kappa0 = 0.06;
    let sigma0 = 0.012;
    let ir0 = IrLgm1fParametrization::from_hull_white_constant(kappa0, sigma0).unwrap();
    let ir1 = IrLgm1fParametrization::from_hull_white_constant(0.05, 0.010).unwrap();
    let fx1 = FxBsComponent::constant(1.10, 0.12).unwrap();
    let corr = vec![
        vec![1.0, 0.35, -0.15],
        vec![0.35, 1.0, 0.10],
        vec![-0.15, 0.10, 1.0],
    ];
    let cam = CrossAssetModel::try_ir_fx(vec![ir0.clone(), ir1.clone()], vec![fx1], corr).unwrap();
    let market = CamMarketData::from_ir_curves(vec![&dom_curve, &for_curve]);

    let notional = 100_000.0;
    let fixed_rate = 0.038;
    let payment_times = vec![2.0, 3.0, 4.0, 5.0];
    let accruals = vec![1.0; 4];

    // 1. Single-exercise limit agrees with Jamshidian European swaption (domestic & foreign).
    let euro_dom_exact = notional
        * ir0
            .european_swaption(
                &dom_curve,
                1.0,
                1.0,
                &payment_times,
                &accruals,
                fixed_rate,
                true,
            )
            .unwrap();
    let hw0 = HullWhite1F {
        a: kappa0,
        sigma: sigma0,
    };
    let euro_hw_exact = notional
        * hw0
            .swaption_jamshidian(&dom_curve, 1.0, &payment_times, &accruals, fixed_rate, true)
            .unwrap();
    assert!((euro_dom_exact - euro_hw_exact).abs() < 1e-8);

    let euro_dom_amc = CamNettingTrade::AmcBermudanSwaption(CamAmcBermudanSwaption {
        ccy_idx: 0,
        notional,
        fixed_rate,
        exercise_times: vec![1.0],
        swap_start_times: None,
        payment_times: payment_times.clone(),
        accruals: accruals.clone(),
        is_payer: true,
        settlement: BermudanSettlement::Physical,
        exercise_half_width: 0.0,
    });
    let euro_for_exact = 1.10
        * notional
        * ir1
            .european_swaption(&for_curve, 1.0, 1.0, &payment_times, &accruals, 0.028, true)
            .unwrap();
    let euro_for_amc = CamNettingTrade::AmcBermudanSwaption(CamAmcBermudanSwaption {
        ccy_idx: 1,
        notional,
        fixed_rate: 0.028,
        exercise_times: vec![1.0],
        swap_start_times: None,
        payment_times: payment_times.clone(),
        accruals: accruals.clone(),
        is_payer: true,
        settlement: BermudanSettlement::Physical,
        exercise_half_width: 0.0,
    });

    let amc_engine = CrossAssetAmcCubeEngine::new(
        CamAmcCubeConfig::default()
            .with_paths(4_096, 4_096)
            .with_seeds(777, 888)
            .with_regression(CamAmcBasisKind::Hermite, 3, 1e-8),
    );
    let euro_out = amc_engine
        .simulate_cube(
            &cam,
            &market,
            &[vec![euro_dom_amc], vec![euro_for_amc]],
            &[0.0, 0.5, 1.0, 2.0, 3.0, 4.0],
        )
        .unwrap();
    let dom_val = euro_out.t0_trade_values[0][0];
    let dom_se = euro_out.t0_trade_mc_std_errors[0][0];
    assert!(
        (dom_val - euro_dom_exact).abs() <= 2.5 * dom_se,
        "1-ex domestic AMC ({dom_val:.2}) vs Jamshidian ({euro_dom_exact:.2}), se={dom_se:.2}"
    );
    let for_val = euro_out.t0_trade_values[1][0];
    let for_se = euro_out.t0_trade_mc_std_errors[1][0];
    assert!(
        (for_val - euro_for_exact).abs() <= 2.5 * for_se,
        "1-ex foreign AMC ({for_val:.2}) vs Jamshidian ({euro_for_exact:.2}), se={for_se:.2}"
    );
    // At physical exercise the deflated mark is the path's discounted payoff.
    // Each positive/negative shock pair contributes one independent observation.
    let deflated = euro_out.deflated_cube();
    for (ns, price, error) in [(0, dom_val, dom_se), (1, for_val, for_se)] {
        let pairs = deflated
            .time_slice(ns, 2)
            .as_chunks::<2>()
            .0
            .iter()
            .map(|[a, b]| a.midpoint(*b))
            .collect::<Vec<_>>();
        let (mean, se) = mean_and_se(&pairs);
        assert!((price - mean).abs() <= 1e-12 * mean.abs());
        assert!((error - se).abs() <= 1e-12 * se, "{error} vs {se}");
    }

    // 2. Multi-exercise Bermudan: strictly > max European swaption lower bound and matches exact LGM1F reference.
    let ex_times = vec![1.0, 2.0, 3.0, 4.0];
    let max_euro: f64 = ex_times
        .iter()
        .map(|&t_ex| {
            let rem_pay: Vec<f64> = payment_times
                .iter()
                .copied()
                .filter(|&p| p > t_ex)
                .collect();
            let rem_acc = vec![1.0; rem_pay.len()];
            notional
                * ir0
                    .european_swaption(&dom_curve, t_ex, t_ex, &rem_pay, &rem_acc, fixed_rate, true)
                    .unwrap()
        })
        .fold(0.0_f64, f64::max);

    let exact_berm = lgm1f_exact_bermudan_reference(
        &ir0,
        &dom_curve,
        notional,
        fixed_rate,
        &ex_times,
        &payment_times,
        &accruals,
        true,
    );
    assert!(exact_berm > max_euro * 1.05);

    let berm_trade = CamNettingTrade::AmcBermudanSwaption(CamAmcBermudanSwaption {
        ccy_idx: 0,
        notional,
        fixed_rate,
        exercise_times: ex_times,
        swap_start_times: None,
        payment_times: payment_times.clone(),
        accruals,
        is_payer: true,
        settlement: BermudanSettlement::Physical,
        exercise_half_width: 0.0,
    });

    for generator in [
        CamPathGenerator::PhiloxAntithetic,
        CamPathGenerator::SobolQmc,
    ] {
        let eng = CrossAssetAmcCubeEngine::new(
            CamAmcCubeConfig::default()
                .with_paths(4_096, 4_096)
                .with_seeds(1111, 2222)
                .with_path_generator(generator)
                .with_regression(CamAmcBasisKind::Chebyshev, 3, 1e-8),
        );
        let berm_out = eng
            .simulate_single_netting_set(
                &cam,
                &market,
                std::slice::from_ref(&berm_trade),
                &[0.0, 0.5, 1.0, 2.0, 3.0, 4.0, 5.0],
            )
            .unwrap();
        let amc_val = berm_out.t0_trade_values[0][0];
        let amc_se = berm_out.t0_trade_mc_std_errors[0][0];
        assert!(
            amc_val > max_euro,
            "{generator:?}: AMC Bermudan ({amc_val:.2}) must strictly exceed max European bound ({max_euro:.2})"
        );
        assert!(
            (amc_val - exact_berm).abs() <= (3.0 * amc_se).max(0.015 * exact_berm),
            "{generator:?}: AMC Bermudan ({amc_val:.2}) vs exact LGM1F reference ({exact_berm:.2}), se={amc_se:.2}"
        );

        // Pre-exercise continuation exposure at t=0.5 satisfies martingale mean parity.
        let def = berm_out.deflated_cube();
        let (mean_05, _) = mean_and_se(def.time_slice(0, 1));
        assert!(
            (mean_05 - amc_val).abs() / amc_val < 0.05,
            "{generator:?}: pre-exercise deflated E[V(0.5)/N_0(0.5)]={mean_05:.2} vs t0={amc_val:.2}"
        );
    }

    // 3. End-to-end multi-trade NpvCube -> compute_bilateral_xva & solve_anticipated_bsde_xva!
    let swap_trade = CamNettingTrade::VanillaSwap(CamVanillaSwap {
        ccy_idx: 0,
        notional: 100_000.0,
        fixed_rate: 0.036,
        start_time: 0.0,
        payment_times: vec![1.0, 2.0, 3.0, 4.0, 5.0],
        accruals: vec![1.0; 5],
        is_payer: true,
    });
    let fx_fwd_trade =
        CamNettingTrade::FxForward(CamFxForward::from_strike(1, 50_000.0, 1.12, 4.0, true));
    let quarterly_grid: Vec<f64> = (0..=20).map(|k| 0.25 * k as f64).collect();
    let portfolio_out = CrossAssetAmcCubeEngine::new(
        CamAmcCubeConfig::default()
            .with_paths(1_024, 1_024)
            .with_seeds(3333, 4444),
    )
    .simulate_single_netting_set(
        &cam,
        &market,
        &[swap_trade, fx_fwd_trade, berm_trade],
        &quarterly_grid,
    )
    .unwrap();

    let ois_dfs: Vec<f64> = quarterly_grid
        .iter()
        .map(|&t| dom_curve.discount_factor(t))
        .collect();
    let cpty_surv: Vec<f64> = quarterly_grid.iter().map(|&t| (-0.022 * t).exp()).collect();
    let own_surv: Vec<f64> = quarterly_grid.iter().map(|&t| (-0.012 * t).exp()).collect();
    let csa = CsaTerms {
        collateral: 0.0,
        threshold: 2_500.0,
    };
    let funding_spec = BilateralFundingSpec {
        lgd_counterparty: 0.60,
        lgd_own: 0.60,
        funding_borrow_spread: 0.012,
        funding_lend_spread: 0.004,
        collateral_pay_spread: 0.001,
        collateral_rec_spread: 0.001,
        close_out: XvaCloseOutConvention::RiskFree,
    };

    let bilat = compute_bilateral_xva(
        &portfolio_out.cube,
        Some(&csa),
        &ois_dfs,
        &cpty_surv,
        &own_surv,
        &funding_spec,
    );
    let num_xva = compute_cam_numeraire_xva(
        &portfolio_out,
        Some(&csa),
        &cpty_surv,
        &own_surv,
        &funding_spec,
    )
    .unwrap();
    assert!(bilat.cva > 0.0 && bilat.total_xva.is_finite());
    assert!(num_xva.bilateral.cva > 0.0 && num_xva.bilateral.total_xva.is_finite());
    assert!(
        (bilat.cva - num_xva.bilateral.cva).abs() / bilat.cva < 0.05,
        "bilateral CVA ({:.2}) vs numeraire CVA ({:.2}) should agree closely",
        bilat.cva,
        num_xva.bilateral.cva
    );

    let absde_inputs = portfolio_out.extract_absde_inputs(0).unwrap();
    let n_total = quarterly_grid.len() * portfolio_out.cube.n_paths;
    let collateral: Vec<f64> = absde_inputs
        .clean_mtm
        .iter()
        .map(|&v| {
            if v > 2_500.0 {
                v - 2_500.0
            } else if v < -2_500.0 {
                v + 2_500.0
            } else {
                0.0
            }
        })
        .collect();
    let initial_margin = vec![250.0; n_total];
    let absde_spec = AnticipatedBsdeXvaSpec {
        times: quarterly_grid,
        n_paths: portfolio_out.cube.n_paths,
        state_dim: portfolio_out.state_dim,
        states: absde_inputs.states,
        clean_mtm: absde_inputs.clean_mtm,
        collateral,
        initial_margin,
        short_rates: absde_inputs.short_rates,
        bank_hazard_rates: vec![0.012; n_total],
        cpty_hazard_rates: vec![0.022; n_total],
        bank_lgd: 0.60,
        cpty_lgd: 0.60,
        bilateral_default: true,
        borrowing_spread: 0.012,
        lending_spread: 0.004,
        im_funding_spread: 0.008,
        hurdle_rate: 0.10,
        kva_confidence_alpha: 0.975,
        lookahead_steps_1y: 4,
        fungible_capital_offset: true,
        unhedged_clean_fraction: 0.05,
        polynomial_degree: 2,
        ridge_lambda: 1e-6,
        huber_epsilon: 1e-3,
        default_jump_seed: 0xDEAD_BEEF,
    };
    let absde = solve_anticipated_bsde_xva(&absde_spec).unwrap();
    assert!(absde.cva_t0 > 0.0 && absde.kva_t0 > 0.0 && absde.total_xva_t0.is_finite());
    let ca_sum = absde.cva_t0 - absde.dva_t0 + absde.fca_t0 - absde.fba_t0 + absde.mva_t0;
    assert!((absde.ca_t0 - ca_sum).abs() < 1e-10);
}

#[test]
fn test4_amc_fx_tarf_and_dsl_script_dual4_dual2_tapevar_ad_and_rollback() {
    let dsl_src = r#"
        var mem = 0.0;

        event 0.5 {
            if (spot(0) >= 95.0) {
                pay(5.0 + mem, 0.5);
                mem = 0.0;
            } else {
                mem = mem + 3.0;
            }
            autocall(spot(0), 112.0, 2.5, 100.0, 0.5);
        }

        event 1.0 {
            if (spot(0) >= 95.0) {
                pay(5.0 + mem, 1.0);
                mem = 0.0;
            } else {
                mem = mem + 3.0;
            }
            autocall(spot(0), 112.0, 2.5, 100.0, 1.0);
        }

        event 1.5 {
            pay_ccy(15.0 * max(spot(1) - 1.05, 0.0), 1, 1.5);
            pay(100.0 * min(spot(0) / 100.0, 1.0), 1.5);
        }
    "#;
    let parsed = parse_script_dsl(dsl_src).expect("Savine DSL should parse");
    let compiled = compile_dsl_fuzzy(&parsed, 1.5, HistoricalFixings::default())
        .expect("DSL should compile with fuzzy half-width");

    // 1. Standalone deterministic-rate check for CamAmcDslScript & TARF knock-out behavior.
    let ref_date = Date::from_ymd(2025, 1, 2).unwrap();
    let eval_portfolio_cva =
        |r_dom: f64, fx_spot0: f64, fx_vol: f64, eq_vol: f64| -> (f64, f64, f64) {
            let (cva_num, cva_bilat, tarf_t0) =
                run_tarf_dsl_pipeline(ref_date, &compiled, r_dom, fx_spot0, fx_vol, eq_vol);
            (cva_num, cva_bilat, tarf_t0)
        };

    let (cva_base, bilat_base, _tarf_t0) = eval_portfolio_cva(0.035, 1.12, 0.14, 0.22);
    assert!(cva_base > 0.0 && bilat_base > 0.0);

    // Verify TARF exposure is strictly bounded below an uncapped FX forward strip when FX rises.
    {
        let dom_c = FlatForwardCurve::new(ref_date, 0.035);
        let for_c = FlatForwardCurve::new(ref_date, 0.020);
        let ir0 = IrLgm1fParametrization::from_hull_white_constant(0.05, 0.008).unwrap();
        let ir1 = IrLgm1fParametrization::from_hull_white_constant(0.05, 0.008).unwrap();
        let fx1 = FxBsComponent::constant(1.22, 0.14).unwrap();
        let cam = CrossAssetModel::try_ir_fx(
            vec![ir0, ir1],
            vec![fx1],
            CrossAssetModel::identity_correlation(3),
        )
        .unwrap();
        let market = CamMarketData::from_ir_curves(vec![&dom_c, &for_c]);
        let fixings = vec![0.5, 1.0, 1.5, 2.0];
        let tarf_tight = CamNettingTrade::AmcFxTarf(CamAmcFxTarf {
            foreign_ccy_idx: 1,
            notional_foreign: 100.0,
            strike: 1.10,
            leverage: 1.0,
            target: 0.12,
            fixing_times: fixings.clone(),
            cap_mode: TarfCapMode::Capped,
            half_width: 0.0,
            is_long: true,
        });
        let tarf_uncapped = CamNettingTrade::AmcFxTarf(CamAmcFxTarf {
            foreign_ccy_idx: 1,
            notional_foreign: 100.0,
            strike: 1.10,
            leverage: 1.0,
            target: 100.0,
            fixing_times: fixings,
            cap_mode: TarfCapMode::Capped,
            half_width: 0.0,
            is_long: true,
        });
        let eng = CrossAssetAmcCubeEngine::new(
            CamAmcCubeConfig::default()
                .with_paths(1_024, 1_024)
                .with_seeds(91, 92),
        );
        let res = eng
            .simulate_cube(
                &cam,
                &market,
                &[vec![tarf_tight], vec![tarf_uncapped]],
                &[0.25, 0.75, 1.25, 1.75],
            )
            .unwrap();
        assert!(
            res.t0_trade_values[0][0] < res.t0_trade_values[1][0],
            "capped TARF t0 ({:.4}) must be strictly below uncapped strip ({:.4})",
            res.t0_trade_values[0][0],
            res.t0_trade_values[1][0]
        );
        // At t=1.75 most ITM paths have already knocked out on the tight target.
        let epe_tight_late = res
            .cube
            .time_slice(0, 3)
            .iter()
            .map(|v| v.max(0.0))
            .sum::<f64>()
            / res.cube.n_paths as f64;
        let epe_uncapped_late = res
            .cube
            .time_slice(1, 3)
            .iter()
            .map(|v| v.max(0.0))
            .sum::<f64>()
            / res.cube.n_paths as f64;
        assert!(epe_tight_late < 0.5 * epe_uncapped_late);
    }

    // 1b. Direct parity of CamAmcDslScript t=0 value vs evaluate_compiled_dsl_path under
    // deterministic flat rates and constant FX.
    {
        let dom_c = FlatForwardCurve::new(ref_date, 0.035);
        let for_c = FlatForwardCurve::new(ref_date, 0.035);
        let ir0 = IrLgm1fParametrization::from_hull_white_constant(0.05, 0.0).unwrap();
        let ir1 = IrLgm1fParametrization::from_hull_white_constant(0.05, 0.0).unwrap();
        let fx1 = FxBsComponent::constant(1.12, 0.0).unwrap();
        let eq0 = EqBsComponent::constant(0, 100.0, 0.015, 0.22).unwrap();
        let cam_det = CrossAssetModel::try_new(
            vec![ir0, ir1],
            vec![fx1],
            vec![],
            vec![],
            vec![eq0],
            vec![],
            CrossAssetModel::identity_correlation(4),
        )
        .unwrap();
        let mkt_det = CamMarketData::from_ir_curves(vec![&dom_c, &for_c]);
        let dsl_only = CamNettingTrade::AmcDslScript(CamAmcDslScript::new(
            compiled.clone(),
            vec![CamDslAssetBinding::Equity(0), CamDslAssetBinding::Fx(0)],
        ));
        let ev_times = [0.5, 1.0, 1.5];
        let out_det = CrossAssetAmcCubeEngine::new(
            CamAmcCubeConfig::default()
                .with_paths(128, 128)
                .with_seeds(404, 405),
        )
        .simulate_single_netting_set(&cam_det, &mkt_det, &[dsl_only], &ev_times)
        .unwrap();

        let eq_idx = cam_det.eq_state_idx(0);
        let fx_idx = cam_det.fx_state_idx(0);
        let sd = out_det.state_dim;
        let np = out_det.cube.n_paths;
        let mut direct_sum = 0.0;
        for p in 0..np {
            let mut path_spots = Vec::with_capacity(6);
            for k in 0..3 {
                let base = (k * np + p) * sd;
                path_spots.push(out_det.states[base + eq_idx].exp());
                path_spots.push(out_det.states[base + fx_idx].exp());
            }
            let direct = ql_scripting::evaluate_compiled_dsl_path(
                &compiled,
                &path_spots,
                &[0.035, 0.035],
                &[1.0, 1.12],
            )
            .unwrap();
            direct_sum += direct.domestic_total;
        }
        let direct_mean = direct_sum / np as f64;
        assert!(
            (out_det.t0_trade_values[0][0] - direct_mean).abs() < 1e-11,
            "CamAmcDslScript t0 ({}) must match direct evaluate_compiled_dsl_path ({direct_mean})",
            out_det.t0_trade_values[0][0]
        );
    }

    // 2. Pathwise Dual<4> sensitivities vs central finite differences wrt (r_dom, fx_spot0, fx_vol, eq_vol).
    let params = [0.035_f64, 1.12_f64, 0.14_f64, 0.22_f64];
    let eps = [1e-7_f64, 1e-6_f64, 1e-7_f64, 1e-7_f64];
    let (dual_num_cva, dual_bilat_cva, _) = run_tarf_dsl_pipeline(
        ref_date,
        &compiled,
        Dual::<4>::variable(params[0], 0),
        Dual::<4>::variable(params[1], 1),
        Dual::<4>::variable(params[2], 2),
        Dual::<4>::variable(params[3], 3),
    );
    assert!((dual_num_cva.val() - cva_base).abs() < 1e-12);
    assert!((dual_bilat_cva.val() - bilat_base).abs() < 1e-12);

    for i in 0..4 {
        let mut p_up = params;
        let mut p_dn = params;
        p_up[i] += eps[i];
        p_dn[i] -= eps[i];
        let (up_num, up_bil, _) =
            run_tarf_dsl_pipeline(ref_date, &compiled, p_up[0], p_up[1], p_up[2], p_up[3]);
        let (dn_num, dn_bil, _) =
            run_tarf_dsl_pipeline(ref_date, &compiled, p_dn[0], p_dn[1], p_dn[2], p_dn[3]);
        let fd_num = (up_num - dn_num) / (2.0 * eps[i]);
        let fd_bil = (up_bil - dn_bil) / (2.0 * eps[i]);

        let tol_num = 1e-5 * (1.0 + fd_num.abs());
        let tol_bil = 1e-5 * (1.0 + fd_bil.abs());
        assert!(
            (dual_num_cva.d[i] - fd_num).abs() <= tol_num,
            "Dual<4> numeraire CVA d[{i}]={:.6e} vs FD={:.6e}",
            dual_num_cva.d[i],
            fd_num
        );
        assert!(
            (dual_bilat_cva.d[i] - fd_bil).abs() <= tol_bil,
            "Dual<4> bilateral CVA d[{i}]={:.6e} vs FD={:.6e}",
            dual_bilat_cva.d[i],
            fd_bil
        );
    }

    // 3. Reverse-mode TapeVar<f64> on ArenaTape matches Dual<4> to machine precision, plus tape.clear().
    let guard = TapeScope::guard();
    let [tv_r, tv_fx, tv_fxv, tv_eqv]: [TapeVar<f64>; 4] =
        TapeScope::with_active(|t| std::array::from_fn(|i| t.input(params[i])));
    let (tv_num_cva, _tv_bilat_cva, _) =
        run_tarf_dsl_pipeline(ref_date, &compiled, tv_r, tv_fx, tv_fxv, tv_eqv);
    assert!((tv_num_cva.val - cva_base).abs() < 1e-12);
    let adj = TapeScope::gradient_from(tv_num_cva);
    let vars = [tv_r, tv_fx, tv_fxv, tv_eqv];
    for (i, &v) in vars.iter().enumerate() {
        let g = adj.gradient(v);
        assert!(
            (g - dual_num_cva.d[i]).abs() < 1e-9 * (1.0 + dual_num_cva.d[i].abs()),
            "TapeVar gradient[{i}]={g:.8e} vs Dual<4>={:.8e}",
            dual_num_cva.d[i]
        );
    }

    // 4. TapeScope::rollback_on_err preserves active tape length across error paths!
    let before_err = TapeScope::with_active(|t| t.ops.len());

    let bad_ir = IrLgm1fParametrization::from_hull_white_constant(
        TapeVar::from_f64(0.05),
        TapeVar::from_f64(0.01),
    )
    .unwrap();
    let bad_cam = CrossAssetModel::try_ir_fx(
        vec![bad_ir],
        vec![],
        CrossAssetModel::identity_correlation(1),
    )
    .unwrap();
    let dom_c = FlatForwardCurve::new(ref_date, tv_r);
    let bad_market = CamMarketData::from_ir_curves(vec![&dom_c]);
    let invalid_fwd = CamNettingTrade::FxForward(CamFxForward {
        foreign_ccy_idx: 1, // out of range for 1-ccy CAM
        foreign_notional: tv_fx,
        domestic_notional: tv_fx * TapeVar::from_f64(1.1),
        maturity: 1.0,
        receive_foreign: true,
    });
    let before_t0_err = TapeScope::with_active(|t| t.ops.len());
    assert!(analytical_t0_trade_value(&bad_cam, &bad_market, &invalid_fwd).is_err());
    assert_eq!(
        TapeScope::with_active(|t| t.ops.len()),
        before_t0_err,
        "analytical_t0_trade_value must roll back active tape on error"
    );

    let eng = CrossAssetAmcCubeEngine::default();
    assert!(
        eng.simulate_single_netting_set(&bad_cam, &bad_market, &[invalid_fwd], &[0.5, 1.0])
            .is_err()
    );
    assert_eq!(
        TapeScope::with_active(|t| t.ops.len()),
        before_t0_err,
        "simulate_cube must roll back active tape on error"
    );
    assert!(before_t0_err >= before_err);

    let valid_swap = CamNettingTrade::VanillaSwap(CamVanillaSwap {
        ccy_idx: 0,
        notional: TapeVar::from_f64(100.0),
        fixed_rate: tv_r,
        start_time: 0.0,
        payment_times: vec![1.0, 2.0],
        accruals: vec![1.0, 1.0],
        is_payer: true,
    });
    let tiny_out = CrossAssetAmcCubeEngine::new(CamAmcCubeConfig::default().with_paths(8, 8))
        .simulate_single_netting_set(&bad_cam, &bad_market, &[valid_swap], &[0.5, 1.0])
        .unwrap();
    let before_xva_err = TapeScope::with_active(|t| t.ops.len());
    let bad_spec = BilateralFundingSpec {
        lgd_counterparty: TapeVar::from_f64(1.5), // invalid LGD > 1
        lgd_own: TapeVar::from_f64(0.6),
        funding_borrow_spread: TapeVar::from_f64(0.01),
        funding_lend_spread: TapeVar::from_f64(0.005),
        collateral_pay_spread: TapeVar::from_f64(0.0),
        collateral_rec_spread: TapeVar::from_f64(0.0),
        close_out: XvaCloseOutConvention::RiskFree,
    };
    let surv = [TapeVar::from_f64(0.99), TapeVar::from_f64(0.97)];
    assert!(compute_cam_numeraire_xva(&tiny_out, None, &surv, &surv, &bad_spec).is_err());
    let valid_spec = BilateralFundingSpec {
        lgd_counterparty: TapeVar::from_f64(0.6),
        ..bad_spec
    };
    let mut broken = tiny_out;
    broken.cube.n_netting_sets = 2;
    let second = broken.cube.data.len();
    broken.cube.data.extend_from_within(..);
    broken.cube.data[second] = TapeVar::from_f64(f64::NAN);
    assert!(broken.extract_absde_inputs(0).is_ok());
    assert!(broken.extract_absde_inputs(1).is_err());
    assert!(compute_cam_numeraire_xva(&broken, None, &surv, &surv, &valid_spec).is_err());
    broken.cube.data.pop();
    assert!(compute_cam_numeraire_xva(&broken, None, &surv, &surv, &valid_spec).is_err());
    assert!(broken.extract_absde_inputs(0).is_err());
    broken.cube.n_paths = usize::MAX;
    assert!(compute_cam_numeraire_xva(&broken, None, &surv, &surv, &valid_spec).is_err());
    assert_eq!(
        TapeScope::with_active(|t| t.ops.len()),
        before_xva_err,
        "compute_cam_numeraire_xva must roll back active tape on error"
    );
    let mut tape = guard.stop().expect("active tape");
    tape.clear();
    assert!(tape.ops.is_empty());

    // 5. Dual2<2> second-order derivatives are finite and agree with Dual<4> and FD-of-Dual.
    let (d2_num_cva, _, _) = run_tarf_dsl_pipeline(
        ref_date,
        &compiled,
        Dual2::<2>::variable(params[0], 0),
        Dual2::<2>::variable(params[1], 1),
        Dual2::<2>::from_f64(params[2]),
        Dual2::<2>::from_f64(params[3]),
    );
    assert!(d2_num_cva.all_lanes_finite());
    assert!((d2_num_cva.d1[0] - dual_num_cva.d[0]).abs() < 1e-10 * (1.0 + dual_num_cva.d[0].abs()));
    assert!((d2_num_cva.d1[1] - dual_num_cva.d[1]).abs() < 1e-10 * (1.0 + dual_num_cva.d[1].abs()));

    let h_r = 1e-7;
    let (d_rup, _, _) = run_tarf_dsl_pipeline(
        ref_date,
        &compiled,
        Dual::<2>::variable(params[0] + h_r, 0),
        Dual::<2>::variable(params[1], 1),
        Dual::<2>::from_f64(params[2]),
        Dual::<2>::from_f64(params[3]),
    );
    let (d_rdn, _, _) = run_tarf_dsl_pipeline(
        ref_date,
        &compiled,
        Dual::<2>::variable(params[0] - h_r, 0),
        Dual::<2>::variable(params[1], 1),
        Dual::<2>::from_f64(params[2]),
        Dual::<2>::from_f64(params[3]),
    );
    let fd_d2_rr = (d_rup.d[0] - d_rdn.d[0]) / (2.0 * h_r);
    let fd_d2_rfx = (d_rup.d[1] - d_rdn.d[1]) / (2.0 * h_r);
    assert!(
        (d2_num_cva.d2[0][0] - fd_d2_rr).abs() < 1e-4 * (1.0 + fd_d2_rr.abs()),
        "Dual2 d2_rr={} vs FD-of-Dual={fd_d2_rr}",
        d2_num_cva.d2[0][0]
    );
    assert!(
        (d2_num_cva.d2[0][1] - fd_d2_rfx).abs() < 1e-4 * (1.0 + fd_d2_rfx.abs()),
        "Dual2 d2_rfx={} vs FD-of-Dual={fd_d2_rfx}",
        d2_num_cva.d2[0][1]
    );
}

fn run_tarf_dsl_pipeline<T: Real>(
    ref_date: Date,
    compiled: &ql_scripting::CompiledDslProgram,
    r_dom: T,
    fx_spot0: T,
    fx_vol: T,
    eq_vol: T,
) -> (T, T, T) {
    let dom_curve = FlatForwardCurve::new(ref_date, r_dom);
    let for_curve = FlatForwardCurve::new(ref_date, T::from_f64(0.022));
    let ir0 =
        IrLgm1fParametrization::from_hull_white_constant(T::from_f64(0.05), T::from_f64(0.009))
            .unwrap();
    let ir1 =
        IrLgm1fParametrization::from_hull_white_constant(T::from_f64(0.04), T::from_f64(0.008))
            .unwrap();
    let fx1 = FxBsComponent::constant(fx_spot0, fx_vol).unwrap();
    let eq0 = EqBsComponent::constant(0, T::from_f64(100.0), T::from_f64(0.015), eq_vol).unwrap();
    // Factors: [ir0, ir1, fx1, eq0]
    let corr = vec![
        vec![
            T::one(),
            T::from_f64(0.35),
            T::from_f64(-0.20),
            T::from_f64(-0.10),
        ],
        vec![
            T::from_f64(0.35),
            T::one(),
            T::from_f64(0.15),
            T::from_f64(0.05),
        ],
        vec![
            T::from_f64(-0.20),
            T::from_f64(0.15),
            T::one(),
            T::from_f64(0.25),
        ],
        vec![
            T::from_f64(-0.10),
            T::from_f64(0.05),
            T::from_f64(0.25),
            T::one(),
        ],
    ];
    let cam = CrossAssetModel::try_new(
        vec![ir0, ir1],
        vec![fx1],
        vec![],
        vec![],
        vec![eq0],
        vec![],
        corr,
    )
    .unwrap();
    let market = CamMarketData::from_ir_curves(vec![&dom_curve, &for_curve]);

    let tarf = CamNettingTrade::AmcFxTarf(CamAmcFxTarf {
        foreign_ccy_idx: 1,
        notional_foreign: T::from_f64(250.0),
        strike: T::from_f64(1.10),
        leverage: T::from_f64(2.0),
        target: T::from_f64(0.14),
        fixing_times: vec![0.5, 1.0, 1.5, 2.0],
        cap_mode: TarfCapMode::Capped,
        half_width: 0.025,
        is_long: true,
    });
    let dsl_trade = CamNettingTrade::AmcDslScript(CamAmcDslScript::new(
        compiled.clone(),
        vec![CamDslAssetBinding::Equity(0), CamDslAssetBinding::Fx(0)],
    ));

    let grid = [0.25, 0.75, 1.25, 1.75];
    let engine = CrossAssetAmcCubeEngine::new(
        CamAmcCubeConfig::default()
            .with_paths(256, 256)
            .with_seeds(505, 606)
            .with_regression(CamAmcBasisKind::Chebyshev, 2, 1e-6),
    );
    let out = engine
        .simulate_single_netting_set(&cam, &market, &[tarf, dsl_trade], &grid)
        .unwrap();

    let ois_dfs: Vec<T> = grid.iter().map(|&t| dom_curve.discount_factor(t)).collect();
    let cpty_surv: Vec<T> = grid
        .iter()
        .map(|&t| T::from_f64((-0.025 * t).exp()))
        .collect();
    let own_surv: Vec<T> = grid
        .iter()
        .map(|&t| T::from_f64((-0.010 * t).exp()))
        .collect();
    let spec = BilateralFundingSpec {
        lgd_counterparty: T::from_f64(0.60),
        lgd_own: T::from_f64(0.60),
        funding_borrow_spread: T::from_f64(0.010),
        funding_lend_spread: T::from_f64(0.004),
        collateral_pay_spread: T::zero(),
        collateral_rec_spread: T::zero(),
        close_out: XvaCloseOutConvention::RiskFree,
    };
    let num_xva = compute_cam_numeraire_xva(&out, None, &cpty_surv, &own_surv, &spec).unwrap();
    let bilat_xva = compute_bilateral_xva(&out.cube, None, &ois_dfs, &cpty_surv, &own_surv, &spec);
    (
        num_xva.bilateral.cva,
        bilat_xva.cva,
        out.t0_trade_values[0][0],
    )
}

#[test]
fn test5_dsl_mixed_discount_times_untaken_branch_and_deferred_unpaid_mtm() {
    let ref_date = Date::from_ymd(2025, 1, 2).unwrap();
    let r_dom = 0.05;
    let r_for = 0.03;

    // 1. Deterministic flat rates & zero vol: exact per-payment discounting for mixed intra-event
    //    discount_times (immediate pay + lagged autocall) and untaken branch discount_times.
    {
        let dom_c = FlatForwardCurve::new(ref_date, r_dom);
        let for_c = FlatForwardCurve::new(ref_date, r_for);
        let ir0 = IrLgm1fParametrization::from_hull_white_constant(0.05, 0.0).unwrap();
        let ir1 = IrLgm1fParametrization::from_hull_white_constant(0.05, 0.0).unwrap();
        let fx1 = FxBsComponent::constant(1.20, 0.0).unwrap();
        let eq0 = EqBsComponent::constant(0, 120.0, 0.0, 0.0).unwrap();
        let cam_det = CrossAssetModel::try_new(
            vec![ir0, ir1],
            vec![fx1],
            vec![],
            vec![],
            vec![eq0],
            vec![],
            CrossAssetModel::identity_correlation(4),
        )
        .unwrap();
        let mkt_det = CamMarketData::from_ir_curves(vec![&dom_c, &for_c]);
        let eng = CrossAssetAmcCubeEngine::new(
            CamAmcCubeConfig::default()
                .with_paths(32, 32)
                .with_seeds(11, 12),
        );

        // 1a. Intra-event immediate pay(10.0, 1.0) + lagged autocall(..., 100.0, 1.5).
        let mixed_src = r#"
            event 1.0 {
                pay(10.0, 1.0);
                autocall(spot(0), 110.0, 0.0, 100.0, 1.5);
            }
        "#;
        let mixed_prog = compile_dsl_fuzzy(
            &parse_script_dsl(mixed_src).unwrap(),
            0.0,
            HistoricalFixings::default(),
        )
        .unwrap();
        let mixed_trade = CamNettingTrade::AmcDslScript(CamAmcDslScript::new(
            mixed_prog,
            vec![CamDslAssetBinding::Equity(0)],
        ));
        let mixed_out = eng
            .simulate_single_netting_set(&cam_det, &mkt_det, &[mixed_trade], &[0.0, 1.0, 1.25, 1.5])
            .unwrap();
        let exact_mixed_t0 = 10.0 * (-r_dom * 1.0).exp() + 100.0 * (-r_dom * 1.5).exp();
        assert!(
            (mixed_out.t0_trade_values[0][0] - exact_mixed_t0).abs() < 1e-12,
            "mixed intra-event discount_time t0 ({:.12}) != exact ({exact_mixed_t0:.12})",
            mixed_out.t0_trade_values[0][0]
        );
        // At t=1.25, immediate 10.0 is already settled, lagged 100.0 at t=1.5 remains unpaid.
        let exact_125 = 100.0 * (-r_dom * 0.25).exp();
        for &v in mixed_out.cube.time_slice(0, 2) {
            assert!(
                (v - exact_125).abs() < 1e-12,
                "deferred autocall MtM at t=1.25 ({v:.12}) != exact ({exact_125:.12})"
            );
        }
        for &v in mixed_out.cube.time_slice(0, 3) {
            assert!(
                v.abs() < 1e-12,
                "settled autocall MtM at t=1.5 must be 0.0, got {v}"
            );
        }

        // 1b. Untaken `else { pay(0.0, 2.0); }` must not contaminate immediate `pay(100.0, 1.0)`.
        let branch_src = r#"
            event 1.0 {
                if (spot(0) > 100.0) {
                    pay(100.0, 1.0);
                } else {
                    pay(0.0, 2.0);
                }
            }
        "#;
        let branch_prog = compile_dsl_fuzzy(
            &parse_script_dsl(branch_src).unwrap(),
            0.0,
            HistoricalFixings::default(),
        )
        .unwrap();
        let branch_trade = CamNettingTrade::AmcDslScript(CamAmcDslScript::new(
            branch_prog,
            vec![CamDslAssetBinding::Equity(0)],
        ));
        let branch_out = eng
            .simulate_single_netting_set(&cam_det, &mkt_det, &[branch_trade], &[0.0, 1.0, 1.5])
            .unwrap();
        let exact_branch_t0 = 100.0 * (-r_dom * 1.0).exp();
        assert!(
            (branch_out.t0_trade_values[0][0] - exact_branch_t0).abs() < 1e-12,
            "untaken-branch discount_time contaminated t0: got {:.12}, expected {exact_branch_t0:.12}",
            branch_out.t0_trade_values[0][0]
        );
        for &v in branch_out.cube.time_slice(0, 2) {
            assert!(
                v.abs() < 1e-12,
                "untaken deferred branch must contribute 0 at t=1.5"
            );
        }
    }

    // 2. Stochastic multi-currency deferred unpaid cashflows (`ev.time <= t_m < discount_time`)
    //    verified pathwise in both UndiscountedDomesticMtm and NumeraireDeflatedDomestic modes,
    //    plus combined with a subsequent future event and Dual<2> pathwise AD.
    {
        let dom_c = FlatForwardCurve::new(ref_date, r_dom);
        let for_c = FlatForwardCurve::new(ref_date, r_for);
        let ir0 = IrLgm1fParametrization::from_hull_white_constant(0.06, 0.012).unwrap();
        let ir1 = IrLgm1fParametrization::from_hull_white_constant(0.05, 0.010).unwrap();
        let fx1 = FxBsComponent::constant(1.15, 0.14).unwrap();
        let eq0 = EqBsComponent::constant(0, 110.0, 0.01, 0.20).unwrap();
        let cam = CrossAssetModel::try_new(
            vec![ir0.clone(), ir1.clone()],
            vec![fx1],
            vec![],
            vec![],
            vec![eq0],
            vec![],
            CrossAssetModel::identity_correlation(4),
        )
        .unwrap();
        let market = CamMarketData::from_ir_curves(vec![&dom_c, &for_c]);

        let def_src = r#"
            event 1.0 {
                pay(40.0, 1.0);
                pay(100.0, 1.5);
                pay_ccy(50.0, 1, 1.75);
            }
        "#;
        let def_prog = compile_dsl_fuzzy(
            &parse_script_dsl(def_src).unwrap(),
            0.0,
            HistoricalFixings::default(),
        )
        .unwrap();
        let scale = 2.5;
        let def_trade = CamNettingTrade::AmcDslScript(
            CamAmcDslScript::new(def_prog, vec![CamDslAssetBinding::Equity(0)])
                .with_notional_scale(scale),
        );
        let grid = [0.0, 0.5, 1.0, 1.25, 1.5, 1.6, 1.75];
        let out_undisc = CrossAssetAmcCubeEngine::new(
            CamAmcCubeConfig::default()
                .with_paths(256, 256)
                .with_seeds(71, 72)
                .with_value_mode(CamCubeValueMode::UndiscountedDomesticMtm),
        )
        .simulate_single_netting_set(&cam, &market, std::slice::from_ref(&def_trade), &grid)
        .unwrap();
        let out_defl = CrossAssetAmcCubeEngine::new(
            CamAmcCubeConfig::default()
                .with_paths(256, 256)
                .with_seeds(71, 72)
                .with_value_mode(CamCubeValueMode::NumeraireDeflatedDomestic),
        )
        .simulate_single_netting_set(&cam, &market, &[def_trade], &grid)
        .unwrap();

        let z0_idx = cam.ir_state_idx(0);
        let z1_idx = cam.ir_state_idx(1);
        let fx_idx = cam.fx_state_idx(0);
        let sd = out_undisc.state_dim;
        let np = out_undisc.cube.n_paths;

        for (k, &t_m) in grid.iter().enumerate().skip(2) {
            let undisc_slice = out_undisc.cube.time_slice(0, k);
            let defl_slice = out_defl.cube.time_slice(0, k);
            let num_slice = &out_undisc.numeraire[k * np..(k + 1) * np];
            for p in 0..np {
                let base = (k * np + p) * sd;
                let z0 = out_undisc.states[base + z0_idx];
                let z1 = out_undisc.states[base + z1_idx];
                let s_fx = out_undisc.states[base + fx_idx].exp();
                let mut expected = 0.0;
                if 1.5 > t_m + 1e-11 {
                    expected += scale * 100.0 * ir0.discount_bond(&dom_c, t_m, 1.5, z0);
                }
                if 1.75 > t_m + 1e-11 {
                    expected += scale * 50.0 * ir1.discount_bond(&for_c, t_m, 1.75, z1) * s_fx;
                }
                assert!(
                    (undisc_slice[p] - expected).abs() < 1e-11,
                    "t_m={t_m} path={p}: undisc deferred MtM ({:.12}) != exact ({expected:.12})",
                    undisc_slice[p]
                );
                let expected_defl = expected / num_slice[p];
                assert!(
                    (defl_slice[p] - expected_defl).abs() < 1e-11,
                    "t_m={t_m} path={p}: deflated deferred MtM ({:.12}) != exact ({expected_defl:.12})",
                    defl_slice[p]
                );
            }
        }

        // Martingale check at t_m = 1.25: E[V(1.25) / N_0(1.25)] matches exact analytical PV of
        // the two unpaid legs (100 dom at 1.5 + 50 for at 1.75).
        let exact_unpaid_t0 = scale
            * (100.0 * dom_c.discount_factor(1.5) + 50.0 * 1.15 * for_c.discount_factor(1.75));
        let (mc_125, se_125) = mean_and_se(out_defl.cube.time_slice(0, 3));
        assert!(
            (mc_125 - exact_unpaid_t0).abs() <= 3.0 * se_125,
            "deferred martingale at t=1.25: mc={mc_125:.4} vs exact={exact_unpaid_t0:.4}, se={se_125:.4}"
        );

        // Two-event script combining deferred unpaid MtM from event 1.0 with AMC continuation of event 2.0.
        let two_ev_src = r#"
            event 1.0 {
                pay(100.0, 1.5);
                pay_ccy(50.0, 1, 1.75);
            }
            event 2.0 {
                pay(80.0, 2.0);
            }
        "#;
        let two_ev_prog = compile_dsl_fuzzy(
            &parse_script_dsl(two_ev_src).unwrap(),
            0.0,
            HistoricalFixings::default(),
        )
        .unwrap();
        let two_ev_trade = CamNettingTrade::AmcDslScript(CamAmcDslScript::new(
            two_ev_prog,
            vec![CamDslAssetBinding::Equity(0)],
        ));
        let two_ev_out = CrossAssetAmcCubeEngine::new(
            CamAmcCubeConfig::default()
                .with_paths(1_024, 1_024)
                .with_seeds(81, 82)
                .with_value_mode(CamCubeValueMode::NumeraireDeflatedDomestic),
        )
        .simulate_single_netting_set(&cam, &market, &[two_ev_trade], &[1.25])
        .unwrap();
        let exact_total_t0 = 100.0 * dom_c.discount_factor(1.5)
            + 50.0 * 1.15 * for_c.discount_factor(1.75)
            + 80.0 * dom_c.discount_factor(2.0);
        let (mc_two, se_two) = mean_and_se(two_ev_out.cube.time_slice(0, 0));
        assert!(
            (mc_two - exact_total_t0).abs() <= 3.0 * se_two,
            "combined deferred + AMC continuation at t=1.25: mc={mc_two:.4} vs exact={exact_total_t0:.4}, se={se_two:.4}"
        );

        // Pathwise Dual<2> AD on deferred autocall MtM at t_m = 1.25 vs central finite differences.
        let ac_def_prog = compile_dsl_fuzzy(
            &parse_script_dsl(
                r#"
                event 1.0 {
                    pay(10.0, 1.0);
                    autocall(spot(0), 105.0, 5.0, 100.0, 1.5);
                }
                "#,
            )
            .unwrap(),
            0.0,
            HistoricalFixings::default(),
        )
        .unwrap();
        let eval_deferred_ac_mean = |r_d: Dual<2>, eq_s0: Dual<2>| -> Dual<2> {
            let dc = FlatForwardCurve::new(ref_date, r_d);
            let i0 = IrLgm1fParametrization::from_hull_white_constant(
                Dual::from_f64(0.05),
                Dual::from_f64(0.01),
            )
            .unwrap();
            let eq = EqBsComponent::constant(0, eq_s0, Dual::from_f64(0.01), Dual::from_f64(0.18))
                .unwrap();
            let c = CrossAssetModel::try_new(
                vec![i0],
                vec![],
                vec![],
                vec![],
                vec![eq],
                vec![],
                CrossAssetModel::identity_correlation(2),
            )
            .unwrap();
            let mkt = CamMarketData::from_ir_curves(vec![&dc]);
            let tr = CamNettingTrade::AmcDslScript(CamAmcDslScript::new(
                ac_def_prog.clone(),
                vec![CamDslAssetBinding::Equity(0)],
            ));
            let o = CrossAssetAmcCubeEngine::new(
                CamAmcCubeConfig::default()
                    .with_paths(64, 64)
                    .with_seeds(91, 92),
            )
            .simulate_single_netting_set(&c, &mkt, &[tr], &[1.25])
            .unwrap();
            let s = o.cube.time_slice(0, 0);
            s.iter().copied().fold(Dual::zero(), |a, b| a + b) / Dual::from_f64(s.len() as f64)
        };
        let eval_deferred_ac_f64 = |r_d: f64, eq_s0: f64| -> f64 {
            eval_deferred_ac_mean(Dual::from_f64(r_d), Dual::from_f64(eq_s0)).val()
        };
        let dual_res = eval_deferred_ac_mean(Dual::variable(0.04, 0), Dual::variable(105.0, 1));
        let fd_r = (eval_deferred_ac_f64(0.04 + 1e-6, 105.0)
            - eval_deferred_ac_f64(0.04 - 1e-6, 105.0))
            / 2e-6;
        let fd_s = (eval_deferred_ac_f64(0.04, 105.0 + 1e-5)
            - eval_deferred_ac_f64(0.04, 105.0 - 1e-5))
            / 2e-5;
        assert!(
            (dual_res.d[0] - fd_r).abs() < 1e-6 * (1.0 + fd_r.abs()),
            "deferred autocall AD d/dr ({:.6e}) vs FD ({fd_r:.6e})",
            dual_res.d[0]
        );
        assert!(
            (dual_res.d[1] - fd_s).abs() < 1e-6 * (1.0 + fd_s.abs()),
            "deferred autocall AD d/dS0 ({:.6e}) vs FD ({fd_s:.6e})",
            dual_res.d[1]
        );

        // 3. Validation rejects `discount_time < ev.time - time_tol(ev.time)` and non-finite `discount_time`.
        let eng = CrossAssetAmcCubeEngine::new(CamAmcCubeConfig::default().with_paths(16, 16));
        for bad_src in [
            "event 1.0 { pay(100.0, 0.5); }",
            "event 1.0 { autocall(spot(0), 110.0, 0.0, 100.0, 0.9); }",
            "event 1.0 { if (spot(0) > 50.0) { pay(10.0, 1.0); } else { pay(10.0, 0.5); } }",
        ] {
            let compiled_bad = compile_dsl_fuzzy(
                &parse_script_dsl(bad_src).unwrap(),
                0.0,
                HistoricalFixings::default(),
            )
            .unwrap();
            let bad_trade = CamNettingTrade::AmcDslScript(CamAmcDslScript::new(
                compiled_bad,
                vec![CamDslAssetBinding::Equity(0)],
            ));
            let err = eng
                .simulate_single_netting_set(&cam, &market, &[bad_trade], &[0.5, 1.0])
                .unwrap_err();
            assert!(
                matches!(err, CamAmcCubeError::InvalidTrade(_)),
                "expected InvalidTrade for `{bad_src}`, got {err:?}"
            );
        }

        // Non-finite discount_time constructed directly via AST also yields InvalidTrade.
        let mut nan_prog = compile_dsl_fuzzy(
            &parse_script_dsl("event 1.0 { pay(100.0, 1.0); }").unwrap(),
            0.0,
            HistoricalFixings::default(),
        )
        .unwrap();
        nan_prog.program.events[0].statements[0] = DslStmt::Pay {
            amount: DslExpr::Const(100.0),
            currency_index: 0,
            discount_time: f64::NAN,
        };
        let nan_trade = CamNettingTrade::AmcDslScript(CamAmcDslScript::new(
            nan_prog,
            vec![CamDslAssetBinding::Equity(0)],
        ));
        let nan_err = eng
            .simulate_single_netting_set(&cam, &market, &[nan_trade], &[0.5, 1.0])
            .unwrap_err();
        assert!(
            matches!(nan_err, CamAmcCubeError::InvalidTrade(_)),
            "expected InvalidTrade for NaN discount_time, got {nan_err:?}"
        );
    }
}

#[test]
fn test6_dsl_quanto_foreign_equity_includes_foreign_ir_state_feature() {
    let ref_date = Date::from_ymd(2025, 1, 2).unwrap();
    let dom_c = FlatForwardCurve::new(ref_date, 0.03);
    let for_c = FlatForwardCurve::new(ref_date, 0.04);

    // Deterministic domestic IR and FX, stochastic foreign IR (large vol) + foreign equity.
    let ir0 = IrLgm1fParametrization::from_hull_white_constant(0.05, 0.0).unwrap();
    let ir1 = IrLgm1fParametrization::from_hull_white_constant(0.02, 0.045).unwrap();
    let fx1 = FxBsComponent::constant(1.10, 0.0).unwrap();
    let eq_for = EqBsComponent::constant(1, 100.0, 0.01, 0.15).unwrap();
    let cam = CrossAssetModel::try_new(
        vec![ir0, ir1.clone()],
        vec![fx1],
        vec![],
        vec![],
        vec![eq_for],
        vec![],
        CrossAssetModel::identity_correlation(4),
    )
    .unwrap();
    let market = CamMarketData::from_ir_curves(vec![&dom_c, &for_c]);

    // Domestic-payoff quanto equity forward (`num_currencies == 1`) on foreign equity (`ccy = 1`).
    let quanto_src = r#"
        event 5.0 {
            pay(spot(0), 5.0);
        }
    "#;
    let compiled = compile_dsl_fuzzy(
        &parse_script_dsl(quanto_src).unwrap(),
        0.0,
        HistoricalFixings::default(),
    )
    .unwrap();
    assert_eq!(compiled.num_currencies, 1);
    let trade = CamNettingTrade::AmcDslScript(CamAmcDslScript::new(
        compiled,
        vec![CamDslAssetBinding::Equity(0)],
    ));

    let t_m = 2.0;
    let out = CrossAssetAmcCubeEngine::new(
        CamAmcCubeConfig::default()
            .with_paths(2_048, 4_096)
            .with_seeds(301, 302)
            .with_regression(CamAmcBasisKind::Chebyshev, 2, 1e-8),
    )
    .simulate_single_netting_set(&cam, &market, &[trade], &[t_m])
    .unwrap();

    // Under Q^{N_0} with deterministic r_0 & FX and independent W_eq, ln(E_{t_m}[S_eq(T)] / S_eq(t_m))
    // is affine in foreign IR state z_1(t_m) with exact slope +(H_1(5.0) - H_1(2.0)).
    let z1_idx = cam.ir_state_idx(1);
    let eq_idx = cam.eq_state_idx(0);
    let sd = out.state_dim;
    let np = out.cube.n_paths;
    let vals = out.cube.time_slice(0, 0);

    let mut xs = Vec::with_capacity(np);
    let mut ys = Vec::with_capacity(np);
    for (p, &v) in vals.iter().enumerate().take(np) {
        let base = p * sd;
        let z1 = out.states[base + z1_idx];
        let s_eq = out.states[base + eq_idx].exp();
        assert!(v > 0.0, "quanto forward MtM should be positive, got {v}");
        xs.push(z1);
        ys.push((v / s_eq).ln());
    }

    let mean_x = xs.iter().sum::<f64>() / np as f64;
    let mean_y = ys.iter().sum::<f64>() / np as f64;
    let mut cov_xy = 0.0;
    let mut var_x = 0.0;
    let mut var_y = 0.0;
    for (&x, &y) in xs.iter().zip(&ys) {
        let dx = x - mean_x;
        let dy = y - mean_y;
        cov_xy += dx * dy;
        var_x += dx * dx;
        var_y += dy * dy;
    }
    let corr = cov_xy / (var_x * var_y).sqrt();
    let slope = cov_xy / var_x;
    let exact_slope = ir1.h(5.0) - ir1.h(t_m);

    assert!(
        corr > 0.98,
        "quanto equity MtM / S_eq must strongly track foreign IR state z_1 (corr={corr:.4})"
    );
    assert!(
        (slope - exact_slope).abs() / exact_slope < 0.08,
        "quanto equity slope wrt z_1 ({slope:.4}) should match H_1(5)-H_1(2) ({exact_slope:.4})"
    );
}

#[test]
fn test7_bermudan_canonical_grid_index_near_exercise_and_schedule_guards() {
    let ref_date = Date::from_ymd(2025, 1, 2).unwrap();
    let dom_c = FlatForwardCurve::new(ref_date, 0.04);
    let ir0 = IrLgm1fParametrization::from_hull_white_constant(0.05, 0.012).unwrap();
    let cam =
        CrossAssetModel::try_ir_fx(vec![ir0], vec![], CrossAssetModel::identity_correlation(1))
            .unwrap();
    let market = CamMarketData::from_ir_curves(vec![&dom_c]);

    // 1. Exposure at t_m = 1.0 - 5e-11 (just before t_ex = 1.0) must NOT collapse to 0.0.
    let grid = [0.5, 1.0 - 5e-11, 1.0, 1.0 + 5e-11];
    let eng = CrossAssetAmcCubeEngine::new(
        CamAmcCubeConfig::default()
            .with_paths(1_024, 1_024)
            .with_seeds(411, 412),
    );
    for settlement in [
        BermudanSettlement::Physical,
        BermudanSettlement::CashSettled,
    ] {
        let swaption = CamNettingTrade::AmcBermudanSwaption(CamAmcBermudanSwaption {
            ccy_idx: 0,
            notional: 100_000.0,
            fixed_rate: 0.038,
            exercise_times: vec![1.0],
            swap_start_times: None,
            payment_times: vec![2.0, 3.0, 4.0, 5.0],
            accruals: vec![1.0; 4],
            is_payer: true,
            settlement,
            exercise_half_width: 0.0,
        });
        let out = eng
            .simulate_single_netting_set(&cam, &market, &[swaption], &grid)
            .unwrap();
        let t0 = out.t0_trade_values[0][0];
        assert!(t0 > 1_000.0);

        let defl = out.deflated_cube();
        let (mean_before, _) = mean_and_se(defl.time_slice(0, 1));
        assert!(
            mean_before > 0.0 && (mean_before - t0).abs() / t0 < 0.08,
            "{settlement:?}: deflated mean at t_m = 1.0 - 5e-11 ({mean_before:.2}) collapsed vs t0 ({t0:.2})"
        );
        let epe_after = out
            .cube
            .time_slice(0, 3)
            .iter()
            .map(|v| v.max(0.0))
            .sum::<f64>()
            / out.cube.n_paths as f64;
        match settlement {
            BermudanSettlement::CashSettled => {
                assert!(
                    epe_after.abs() < 1e-12,
                    "cash-settled exposure at t_m = 1.0 + 5e-11 must be 0.0, got {epe_after}"
                );
            }
            BermudanSettlement::Physical => {
                assert!(
                    epe_after > 500.0,
                    "physical post-exercise exposure at t_m = 1.0 + 5e-11 must remain positive, got {epe_after}"
                );
            }
        }
    }

    // 2. Bermudan validation rejects `0 < last_pay - swap_start <= time_tol(last_pay)` and
    //    `0 < last_pay - last_ex <= time_tol(last_pay)` cleanly without panicking.
    let bad_berm_cases = [
        CamAmcBermudanSwaption {
            ccy_idx: 0,
            notional: 100_000.0,
            fixed_rate: 0.04,
            exercise_times: vec![1.0],
            swap_start_times: None,
            payment_times: vec![1.0 + 5e-13],
            accruals: vec![1.0],
            is_payer: true,
            settlement: BermudanSettlement::Physical,
            exercise_half_width: 0.0,
        },
        CamAmcBermudanSwaption {
            ccy_idx: 0,
            notional: 100_000.0,
            fixed_rate: 0.04,
            exercise_times: vec![1.0],
            swap_start_times: Some(vec![2.0]),
            payment_times: vec![2.0 + 5e-13],
            accruals: vec![1.0],
            is_payer: true,
            settlement: BermudanSettlement::Physical,
            exercise_half_width: 0.0,
        },
        CamAmcBermudanSwaption {
            ccy_idx: 0,
            notional: 100_000.0,
            fixed_rate: 0.04,
            exercise_times: vec![20.0],
            swap_start_times: None,
            payment_times: vec![20.0 + 5e-12],
            accruals: vec![1.0],
            is_payer: true,
            settlement: BermudanSettlement::Physical,
            exercise_half_width: 0.0,
        },
    ];
    for bad in bad_berm_cases {
        let err = eng
            .simulate_single_netting_set(
                &cam,
                &market,
                &[CamNettingTrade::AmcBermudanSwaption(bad)],
                &[0.5, 1.0],
            )
            .unwrap_err();
        assert!(
            matches!(err, CamAmcCubeError::InvalidTrade(_)),
            "expected InvalidTrade for degenerate Bermudan schedule, got {err:?}"
        );
    }

    // 3. Relative `time_tol(t)` at large maturity t_m = 20.0 prevents phantom coupon when
    //    `tp = 20.0 + 5e-12` merges with `t_m = 20.0` on `sim_grid`.
    let long_swap = CamNettingTrade::VanillaSwap(CamVanillaSwap {
        ccy_idx: 0,
        notional: 100_000.0,
        fixed_rate: 0.06,
        start_time: 0.0,
        payment_times: vec![10.0, 20.0 + 5e-12],
        accruals: vec![10.0, 10.0],
        is_payer: true,
    });
    let too_large =
        CrossAssetAmcCubeEngine::new(CamAmcCubeConfig::default().with_paths(usize::MAX, 32));
    assert!(matches!(
        too_large.simulate_single_netting_set(
            &cam,
            &market,
            std::slice::from_ref(&long_swap),
            &[10.0, 20.0]
        ),
        Err(CamAmcCubeError::Cube(ql_xva::CubeError::DimensionOverflow))
    ));
    let mut long_out = CrossAssetAmcCubeEngine::new(CamAmcCubeConfig::default().with_paths(32, 32))
        .simulate_single_netting_set(&cam, &market, &[long_swap], &[10.0, 20.0])
        .unwrap();
    for &v in long_out.cube.time_slice(0, 1) {
        assert!(
            v.abs() < 1e-12,
            "matured swap at t_m=20.0 with tp=20.0+5e-12 must have zero MtM (no phantom coupon), got {v}"
        );
    }

    long_out.states.pop();
    assert!(long_out.extract_absde_inputs(0).is_err());

    // 4. `extract_absde_inputs` on a `TapeVar<f64>` NumeraireDeflatedDomestic cube pushes ZERO
    //    dead ops onto the active `ArenaTape`.
    let guard = TapeScope::guard();
    let tv_r = TapeScope::with_active(|t| t.input(0.04));
    let tv_dom = FlatForwardCurve::new(ref_date, tv_r);
    let tv_ir0 = IrLgm1fParametrization::from_hull_white_constant(
        TapeVar::from_f64(0.05),
        TapeVar::from_f64(0.01),
    )
    .unwrap();
    let tv_cam = CrossAssetModel::try_ir_fx(
        vec![tv_ir0],
        vec![],
        CrossAssetModel::identity_correlation(1),
    )
    .unwrap();
    let tv_market = CamMarketData::from_ir_curves(vec![&tv_dom]);
    let tv_swap = CamNettingTrade::VanillaSwap(CamVanillaSwap {
        ccy_idx: 0,
        notional: TapeVar::from_f64(100_000.0),
        fixed_rate: tv_r,
        start_time: 0.0,
        payment_times: vec![1.0, 2.0],
        accruals: vec![1.0, 1.0],
        is_payer: true,
    });
    let tv_out = CrossAssetAmcCubeEngine::new(
        CamAmcCubeConfig::default()
            .with_paths(16, 16)
            .with_value_mode(CamCubeValueMode::NumeraireDeflatedDomestic),
    )
    .simulate_single_netting_set(&tv_cam, &tv_market, &[tv_swap], &[0.5, 1.0])
    .unwrap();
    let ops_before = TapeScope::with_active(|t| t.ops.len());
    let absde_in = tv_out.extract_absde_inputs(0).unwrap();
    let ops_after = TapeScope::with_active(|t| t.ops.len());
    assert_eq!(
        ops_after, ops_before,
        "extract_absde_inputs must not push dead ops onto active ArenaTape"
    );
    let undisc = tv_out.undiscounted_cube();
    for (k, (&got, &expected)) in absde_in
        .clean_mtm
        .iter()
        .zip(undisc.data.iter())
        .enumerate()
    {
        assert!(
            (got - expected.val()).abs() < 1e-12,
            "extract_absde_inputs clean_mtm[{k}] mismatch: {got} vs {}",
            expected.val()
        );
    }
    let mut tape = guard.stop().expect("active tape");
    tape.clear();
}

#[test]
fn test8_dsl_compiled_program_structural_validation() {
    let ref_date = Date::from_ymd(2025, 1, 2).unwrap();
    let dom_c = FlatForwardCurve::new(ref_date, 0.03);
    let for_c = FlatForwardCurve::new(ref_date, 0.02);
    let ir0 = IrLgm1fParametrization::from_hull_white_constant(0.05, 0.01).unwrap();
    let ir1 = IrLgm1fParametrization::from_hull_white_constant(0.05, 0.01).unwrap();
    let fx1 = FxBsComponent::constant(1.10, 0.12).unwrap();
    let eq0 = EqBsComponent::constant(0, 100.0, 0.01, 0.20).unwrap();
    let cam = CrossAssetModel::try_new(
        vec![ir0, ir1],
        vec![fx1],
        vec![],
        vec![],
        vec![eq0],
        vec![],
        CrossAssetModel::identity_correlation(4),
    )
    .unwrap();
    let market = CamMarketData::from_ir_curves(vec![&dom_c, &for_c]);
    let eng = CrossAssetAmcCubeEngine::new(CamAmcCubeConfig::default().with_paths(16, 16));

    let base_src = r#"
        event 0.5 {
            pay_ccy(spot(1), 1, 0.5);
            pay(spot(0), 0.5);
        }
        event 1.0 {
            pay(spot(0), 1.0);
        }
    "#;
    let base_compiled = compile_dsl_fuzzy(
        &parse_script_dsl(base_src).unwrap(),
        0.0,
        HistoricalFixings::default(),
    )
    .unwrap();
    let two_bindings = vec![CamDslAssetBinding::Equity(0), CamDslAssetBinding::Fx(0)];

    // 1. num_currencies == 0 -> InvalidTrade.
    let mut c_zero_ccy = base_compiled.clone();
    c_zero_ccy.num_currencies = 0;
    let err = eng
        .simulate_single_netting_set(
            &cam,
            &market,
            &[CamNettingTrade::AmcDslScript(CamAmcDslScript::new(
                c_zero_ccy,
                two_bindings.clone(),
            ))],
            &[0.5],
        )
        .unwrap_err();
    assert!(matches!(err, CamAmcCubeError::InvalidTrade(_)));

    // 2. num_currencies < program.num_currencies() -> InvalidTrade.
    let mut c_low_ccy = base_compiled.clone();
    c_low_ccy.num_currencies = 1;
    let err = eng
        .simulate_single_netting_set(
            &cam,
            &market,
            &[CamNettingTrade::AmcDslScript(CamAmcDslScript::new(
                c_low_ccy,
                two_bindings.clone(),
            ))],
            &[0.5],
        )
        .unwrap_err();
    assert!(matches!(err, CamAmcCubeError::InvalidTrade(_)));

    // 3. num_assets < program.num_assets() -> InvalidTrade.
    let mut c_low_assets = base_compiled.clone();
    c_low_assets.num_assets = 1;
    let err = eng
        .simulate_single_netting_set(
            &cam,
            &market,
            &[CamNettingTrade::AmcDslScript(CamAmcDslScript::new(
                c_low_assets,
                vec![CamDslAssetBinding::Equity(0)],
            ))],
            &[0.5],
        )
        .unwrap_err();
    assert!(matches!(err, CamAmcCubeError::InvalidTrade(_)));

    // 4. Negative or NaN half_width -> ScriptDomain error.
    for bad_hw in [-0.25, f64::NAN] {
        let mut c_hw = base_compiled.clone();
        c_hw.half_width = bad_hw;
        let err = eng
            .simulate_single_netting_set(
                &cam,
                &market,
                &[CamNettingTrade::AmcDslScript(CamAmcDslScript::new(
                    c_hw,
                    two_bindings.clone(),
                ))],
                &[0.5],
            )
            .unwrap_err();
        assert!(matches!(err, CamAmcCubeError::ScriptDomain(_)));
    }

    // 5. Unsorted / negative event times -> ScriptDomain error.
    let c_unsorted = CompiledDslProgram {
        program: ScriptDslProgram {
            vars: vec![],
            events: vec![
                DslEvent {
                    time: 1.0,
                    statements: vec![DslStmt::Pay {
                        amount: DslExpr::Spot(0),
                        currency_index: 0,
                        discount_time: 1.0,
                    }],
                },
                DslEvent {
                    time: 0.5,
                    statements: vec![DslStmt::Pay {
                        amount: DslExpr::Spot(0),
                        currency_index: 0,
                        discount_time: 0.5,
                    }],
                },
            ],
        },
        num_assets: 1,
        num_currencies: 1,
        half_width: 0.0,
        historical: HistoricalFixings::default(),
    };
    let err = eng
        .simulate_single_netting_set(
            &cam,
            &market,
            &[CamNettingTrade::AmcDslScript(CamAmcDslScript::new(
                c_unsorted,
                vec![CamDslAssetBinding::Equity(0)],
            ))],
            &[0.5],
        )
        .unwrap_err();
    assert!(matches!(err, CamAmcCubeError::ScriptDomain(_)));

    let mut c_neg_time = base_compiled.clone();
    c_neg_time.program.events[0].time = -0.25;
    let err = eng
        .simulate_single_netting_set(
            &cam,
            &market,
            &[CamNettingTrade::AmcDslScript(CamAmcDslScript::new(
                c_neg_time,
                two_bindings.clone(),
            ))],
            &[0.5],
        )
        .unwrap_err();
    assert!(matches!(err, CamAmcCubeError::ScriptDomain(_)));

    // 6. Out-of-range Var index and future Fixing index -> ScriptDomain error.
    let bad_var_prog = CompiledDslProgram {
        program: ScriptDslProgram {
            vars: vec![],
            events: vec![DslEvent {
                time: 0.5,
                statements: vec![DslStmt::Pay {
                    amount: DslExpr::Var(3),
                    currency_index: 0,
                    discount_time: 0.5,
                }],
            }],
        },
        num_assets: 1,
        num_currencies: 1,
        half_width: 0.0,
        historical: HistoricalFixings::default(),
    };
    let err = eng
        .simulate_single_netting_set(
            &cam,
            &market,
            &[CamNettingTrade::AmcDslScript(CamAmcDslScript::new(
                bad_var_prog,
                vec![CamDslAssetBinding::Equity(0)],
            ))],
            &[0.5],
        )
        .unwrap_err();
    assert!(matches!(err, CamAmcCubeError::ScriptDomain(_)));

    let bad_fixing_prog = CompiledDslProgram {
        program: ScriptDslProgram {
            vars: vec![],
            events: vec![DslEvent {
                time: 0.5,
                statements: vec![DslStmt::Pay {
                    amount: DslExpr::Fixing {
                        asset: 0,
                        fixing: 4,
                    },
                    currency_index: 0,
                    discount_time: 0.5,
                }],
            }],
        },
        num_assets: 1,
        num_currencies: 1,
        half_width: 0.0,
        historical: HistoricalFixings::default(),
    };
    let err = eng
        .simulate_single_netting_set(
            &cam,
            &market,
            &[CamNettingTrade::AmcDslScript(CamAmcDslScript::new(
                bad_fixing_prog,
                vec![CamDslAssetBinding::Equity(0)],
            ))],
            &[0.5],
        )
        .unwrap_err();
    assert!(matches!(err, CamAmcCubeError::ScriptDomain(_)));
}

#[test]
fn test9_multi_netting_set_numeraire_xva_replacement_additivity_and_ad() {
    let ref_date = Date::from_ymd(2025, 1, 2).unwrap();
    let dom_curve = FlatForwardCurve::new(ref_date, 0.045);
    let ir_dom = IrLgm1fParametrization::from_hull_white_constant(0.05, 0.012).unwrap();
    let cam = CrossAssetModel::try_ir_fx(
        vec![ir_dom],
        vec![],
        CrossAssetModel::identity_correlation(1),
    )
    .unwrap();
    let market = CamMarketData::from_ir_curves(vec![&dom_curve]);

    // Netting set 0: deeply in-the-money payer swap (positive MtM, positive XVA).
    let ns0_trade = CamNettingTrade::VanillaSwap(CamVanillaSwap {
        ccy_idx: 0,
        notional: 1_000_000.0,
        fixed_rate: 0.010,
        start_time: 0.0,
        payment_times: vec![1.0, 2.0, 3.0, 4.0],
        accruals: vec![1.0; 4],
        is_payer: true,
    });
    // Netting set 1: deeply out-of-the-money payer swap (negative MtM, negative XVA).
    let ns1_trade = CamNettingTrade::VanillaSwap(CamVanillaSwap {
        ccy_idx: 0,
        notional: 1_000_000.0,
        fixed_rate: 0.095,
        start_time: 0.0,
        payment_times: vec![1.0, 2.0, 3.0, 4.0],
        accruals: vec![1.0; 4],
        is_payer: true,
    });
    let grid = vec![0.0, 0.5, 1.0, 2.0, 3.0];
    let cpty_surv: Vec<f64> = grid.iter().map(|&t| (-0.03 * t).exp()).collect();
    let own_surv: Vec<f64> = grid.iter().map(|&t| (-0.02 * t).exp()).collect();
    let csa_terms = CsaTerms {
        collateral: 5_000.0,
        threshold: 25_000.0,
    };

    for value_mode in [
        CamCubeValueMode::UndiscountedDomesticMtm,
        CamCubeValueMode::NumeraireDeflatedDomestic,
    ] {
        let cfg = CamAmcCubeConfig::default()
            .with_paths(256, 64)
            .with_seeds(9101, 9102)
            .with_value_mode(value_mode);
        let eng = CrossAssetAmcCubeEngine::new(cfg);
        let out0 = eng
            .simulate_single_netting_set(&cam, &market, std::slice::from_ref(&ns0_trade), &grid)
            .unwrap();
        let out1 = eng
            .simulate_single_netting_set(&cam, &market, std::slice::from_ref(&ns1_trade), &grid)
            .unwrap();
        let out_both = eng
            .simulate_cube(
                &cam,
                &market,
                &[vec![ns0_trade.clone()], vec![ns1_trade.clone()]],
                &grid,
            )
            .unwrap();

        for close_out in [
            XvaCloseOutConvention::RiskFree,
            XvaCloseOutConvention::Replacement,
        ] {
            for csa in [None, Some(&csa_terms)] {
                let spec = BilateralFundingSpec {
                    lgd_counterparty: 0.60,
                    lgd_own: 0.55,
                    funding_borrow_spread: 0.015,
                    funding_lend_spread: 0.008,
                    collateral_pay_spread: 0.003,
                    collateral_rec_spread: 0.002,
                    close_out,
                };
                let r0 =
                    compute_cam_numeraire_xva(&out0, csa, &cpty_surv, &own_surv, &spec).unwrap();
                let r1 =
                    compute_cam_numeraire_xva(&out1, csa, &cpty_surv, &own_surv, &spec).unwrap();
                let rb = compute_cam_numeraire_xva(&out_both, csa, &cpty_surv, &own_surv, &spec)
                    .unwrap();

                assert!(
                    r0.bilateral.total_xva > 0.0 && r1.bilateral.total_xva < 0.0,
                    "expected opposite-sign netting sets: r0={} r1={}",
                    r0.bilateral.total_xva,
                    r1.bilateral.total_xva
                );
                assert!((rb.bilateral.cva - (r0.bilateral.cva + r1.bilateral.cva)).abs() < 1e-11);
                assert!((rb.bilateral.dva - (r0.bilateral.dva + r1.bilateral.dva)).abs() < 1e-11);
                assert!((rb.bilateral.fca - (r0.bilateral.fca + r1.bilateral.fca)).abs() < 1e-11);
                assert!((rb.bilateral.fba - (r0.bilateral.fba + r1.bilateral.fba)).abs() < 1e-11);
                assert!(
                    (rb.bilateral.colva - (r0.bilateral.colva + r1.bilateral.colva)).abs() < 1e-11
                );
                assert!(
                    (rb.bilateral.total_xva - (r0.bilateral.total_xva + r1.bilateral.total_xva))
                        .abs()
                        < 1e-11
                );
                assert_eq!(
                    rb.bilateral.fixed_point_iterations,
                    r0.bilateral.fixed_point_iterations + r1.bilateral.fixed_point_iterations
                );
                for k in 0..grid.len() {
                    assert!(
                        (rb.discounted_epe_profile[k]
                            - (r0.discounted_epe_profile[k] + r1.discounted_epe_profile[k]))
                            .abs()
                            < 1e-11
                    );
                    assert!(
                        (rb.discounted_ene_profile[k]
                            - (r0.discounted_ene_profile[k] + r1.discounted_ene_profile[k]))
                            .abs()
                            < 1e-11
                    );
                    assert!(
                        (rb.undiscounted_epe_profile[k]
                            - (r0.undiscounted_epe_profile[k] + r1.undiscounted_epe_profile[k]))
                            .abs()
                            < 1e-11
                    );
                    assert!(
                        (rb.undiscounted_ene_profile[k]
                            - (r0.undiscounted_ene_profile[k] + r1.undiscounted_ene_profile[k]))
                            .abs()
                            < 1e-11
                    );
                }
            }
        }
    }

    // Deterministic domestic rates (sigma = 0): 2-NS Replacement close-out with CSA must agree
    // between compute_cam_numeraire_xva and compute_bilateral_xva to machine precision.
    let det_cam = CrossAssetModel::try_ir_fx(
        vec![IrLgm1fParametrization::from_hull_white_constant(0.05, 0.0).unwrap()],
        vec![],
        CrossAssetModel::identity_correlation(1),
    )
    .unwrap();
    let det_out = CrossAssetAmcCubeEngine::new(
        CamAmcCubeConfig::default()
            .with_paths(64, 32)
            .with_seeds(9201, 9202),
    )
    .simulate_cube(
        &det_cam,
        &market,
        &[vec![ns0_trade], vec![ns1_trade]],
        &grid,
    )
    .unwrap();
    let ois_dfs: Vec<f64> = grid.iter().map(|&t| dom_curve.discount_factor(t)).collect();
    let rep_spec = BilateralFundingSpec {
        lgd_counterparty: 0.60,
        lgd_own: 0.55,
        funding_borrow_spread: 0.015,
        funding_lend_spread: 0.008,
        collateral_pay_spread: 0.003,
        collateral_rec_spread: 0.002,
        close_out: XvaCloseOutConvention::Replacement,
    };
    let det_num =
        compute_cam_numeraire_xva(&det_out, Some(&csa_terms), &cpty_surv, &own_surv, &rep_spec)
            .unwrap();
    let det_bilat = compute_bilateral_xva(
        &det_out.cube,
        Some(&csa_terms),
        &ois_dfs,
        &cpty_surv,
        &own_surv,
        &rep_spec,
    );
    assert!((det_num.bilateral.cva - det_bilat.cva).abs() < 1e-10);
    assert!((det_num.bilateral.dva - det_bilat.dva).abs() < 1e-10);
    assert!((det_num.bilateral.fca - det_bilat.fca).abs() < 1e-10);
    assert!((det_num.bilateral.fba - det_bilat.fba).abs() < 1e-10);
    assert!((det_num.bilateral.colva - det_bilat.colva).abs() < 1e-10);
    assert!((det_num.bilateral.total_xva - det_bilat.total_xva).abs() < 1e-10);

    // Dual<2> and ArenaTape (TapeVar) AD parity vs central finite differences on 2-NS Replacement.
    let eval_f64 = |borrow: f64, lend: f64| {
        let spec = BilateralFundingSpec {
            funding_borrow_spread: borrow,
            funding_lend_spread: lend,
            ..rep_spec
        };
        compute_cam_numeraire_xva(&det_out, Some(&csa_terms), &cpty_surv, &own_surv, &spec)
            .unwrap()
            .bilateral
            .total_xva
    };
    let h = 1e-6;
    let fd_borrow = (eval_f64(0.015 + h, 0.008) - eval_f64(0.015 - h, 0.008)) / (2.0 * h);
    let fd_lend = (eval_f64(0.015, 0.008 + h) - eval_f64(0.015, 0.008 - h)) / (2.0 * h);

    let lift_output = |f: fn(f64) -> Dual<2>| ql_xva::CamAmcCubeOutput {
        cube: ql_xva::NpvCube {
            n_netting_sets: det_out.cube.n_netting_sets,
            times: det_out.cube.times.clone(),
            n_paths: det_out.cube.n_paths,
            data: det_out.cube.data.iter().copied().map(f).collect(),
        },
        value_mode: det_out.value_mode,
        state_dim: det_out.state_dim,
        numeraire: det_out.numeraire.iter().copied().map(f).collect(),
        states: det_out.states.iter().copied().map(f).collect(),
        short_rates: det_out.short_rates.iter().copied().map(f).collect(),
        t0_trade_values: det_out
            .t0_trade_values
            .iter()
            .map(|r| r.iter().copied().map(f).collect())
            .collect(),
        t0_trade_mc_std_errors: det_out.t0_trade_mc_std_errors.clone(),
        t0_netting_set_values: det_out
            .t0_netting_set_values
            .iter()
            .copied()
            .map(f)
            .collect(),
    };
    let d_out = lift_output(Dual::<2>::from_value);
    let d_csa = CsaTerms {
        collateral: Dual::from_value(csa_terms.collateral),
        threshold: Dual::from_value(csa_terms.threshold),
    };
    let d_cs: Vec<Dual<2>> = cpty_surv.iter().copied().map(Dual::from_value).collect();
    let d_os: Vec<Dual<2>> = own_surv.iter().copied().map(Dual::from_value).collect();
    let d_spec = BilateralFundingSpec {
        lgd_counterparty: Dual::from_value(0.60),
        lgd_own: Dual::from_value(0.55),
        funding_borrow_spread: Dual::variable(0.015, 0),
        funding_lend_spread: Dual::variable(0.008, 1),
        collateral_pay_spread: Dual::from_value(0.003),
        collateral_rec_spread: Dual::from_value(0.002),
        close_out: XvaCloseOutConvention::Replacement,
    };
    let d_rep = compute_cam_numeraire_xva(&d_out, Some(&d_csa), &d_cs, &d_os, &d_spec).unwrap();
    assert!((d_rep.bilateral.total_xva.d[0] - fd_borrow).abs() < 1e-5 * (1.0 + fd_borrow.abs()));
    assert!((d_rep.bilateral.total_xva.d[1] - fd_lend).abs() < 1e-5 * (1.0 + fd_lend.abs()));

    let _guard = TapeScope::guard();
    let tv_borrow = TapeScope::with_active(|t| t.input(0.015));
    let tv_lend = TapeScope::with_active(|t| t.input(0.008));
    let tv_out = ql_xva::CamAmcCubeOutput {
        cube: ql_xva::NpvCube {
            n_netting_sets: det_out.cube.n_netting_sets,
            times: det_out.cube.times.clone(),
            n_paths: det_out.cube.n_paths,
            data: det_out
                .cube
                .data
                .iter()
                .copied()
                .map(TapeVar::from_f64)
                .collect(),
        },
        value_mode: det_out.value_mode,
        state_dim: det_out.state_dim,
        numeraire: det_out
            .numeraire
            .iter()
            .copied()
            .map(TapeVar::from_f64)
            .collect(),
        states: det_out
            .states
            .iter()
            .copied()
            .map(TapeVar::from_f64)
            .collect(),
        short_rates: det_out
            .short_rates
            .iter()
            .copied()
            .map(TapeVar::from_f64)
            .collect(),
        t0_trade_values: det_out
            .t0_trade_values
            .iter()
            .map(|r| r.iter().copied().map(TapeVar::from_f64).collect())
            .collect(),
        t0_trade_mc_std_errors: det_out.t0_trade_mc_std_errors.clone(),
        t0_netting_set_values: det_out
            .t0_netting_set_values
            .iter()
            .copied()
            .map(TapeVar::from_f64)
            .collect(),
    };
    let tv_csa = CsaTerms {
        collateral: TapeVar::from_f64(csa_terms.collateral),
        threshold: TapeVar::from_f64(csa_terms.threshold),
    };
    let tv_cs: Vec<TapeVar> = cpty_surv.iter().copied().map(TapeVar::from_f64).collect();
    let tv_os: Vec<TapeVar> = own_surv.iter().copied().map(TapeVar::from_f64).collect();
    let tv_spec = BilateralFundingSpec {
        lgd_counterparty: TapeVar::from_f64(0.60),
        lgd_own: TapeVar::from_f64(0.55),
        funding_borrow_spread: tv_borrow,
        funding_lend_spread: tv_lend,
        collateral_pay_spread: TapeVar::from_f64(0.003),
        collateral_rec_spread: TapeVar::from_f64(0.002),
        close_out: XvaCloseOutConvention::Replacement,
    };
    let tv_rep =
        compute_cam_numeraire_xva(&tv_out, Some(&tv_csa), &tv_cs, &tv_os, &tv_spec).unwrap();
    let adj = TapeScope::gradient_from(tv_rep.bilateral.total_xva);
    assert!((adj.gradient(tv_borrow) - d_rep.bilateral.total_xva.d[0]).abs() < 1e-10);
    assert!((adj.gradient(tv_lend) - d_rep.bilateral.total_xva.d[1]).abs() < 1e-10);
}

fn single_step_output<T: Real>(t: f64, vals: &[T], numeraire: &[T]) -> ql_xva::CamAmcCubeOutput<T> {
    let n_paths = vals.len();
    let mut cube = ql_xva::NpvCube::new(1, vec![t], n_paths);
    for (p, &v) in vals.iter().enumerate() {
        cube.set(0, 0, p, v);
    }
    ql_xva::CamAmcCubeOutput {
        cube,
        value_mode: CamCubeValueMode::UndiscountedDomesticMtm,
        state_dim: 1,
        numeraire: numeraire.to_vec(),
        states: vec![T::zero(); n_paths],
        short_rates: vec![T::zero(); n_paths],
        t0_trade_values: vec![vec![T::zero()]],
        t0_trade_mc_std_errors: vec![vec![0.0]],
        t0_netting_set_values: vec![T::zero()],
    }
}

#[test]
fn checked_xva_requires_a_valid_default_distribution_from_time_zero() {
    use ql_xva::{CollateralAllocationError, XvaAllocationMethod, try_allocate_netting_set_xva};
    let spec = BilateralFundingSpec {
        lgd_counterparty: 1.,
        lgd_own: 1.,
        funding_borrow_spread: 0.,
        funding_lend_spread: 0.,
        collateral_pay_spread: 0.,
        collateral_rec_spread: 0.,
        close_out: XvaCloseOutConvention::RiskFree,
    };
    for (start, invalid) in [(0., [0.99, 0.9]), (1., [0.99, 0.99_f64.next_up()])] {
        let mut out = single_step_output(start, &[0.], &[1.]);
        out.cube.times.push(2.);
        out.cube.data.push(1e16);
        out.numeraire.push(1.);
        out.short_rates.push(0.);
        out.states.push(0.);
        let cam = |c, o| compute_cam_numeraire_xva(&out, None, c, o, &spec);
        let allocate = |c, o| {
            try_allocate_netting_set_xva(
                std::slice::from_ref(&out.cube),
                None,
                &[1.; 2],
                c,
                o,
                0.,
                0.,
                &spec,
                XvaAllocationMethod::MarginalPykhtinRosen,
            )
        };
        let valid = [if start == 0. { 1. } else { 0.99 }, 0.99];
        assert!(cam(&valid, &valid).is_ok() && allocate(&valid, &valid).is_ok());
        for (c, o) in [(&invalid, &valid), (&valid, &invalid)] {
            assert!(matches!(
                cam(c, o),
                Err(CamAmcCubeError::InvalidConfiguration(_))
            ));
            assert!(matches!(
                allocate(c, o),
                Err(CollateralAllocationError::InvalidAllocationInput(_))
            ));
        }
    }
}

#[test]
fn cam_replacement_retains_raw_exposure_and_rejects_singular_closeout() {
    let spec = BilateralFundingSpec {
        lgd_counterparty: 1.0,
        lgd_own: 1.0,
        funding_borrow_spread: 0.0,
        funding_lend_spread: 0.0,
        collateral_pay_spread: 0.0,
        collateral_rec_spread: 0.0,
        close_out: XvaCloseOutConvention::Replacement,
    };
    for (v, collateral, expected) in [(1e6, 0.0, 1.0), (1e308, -1e308, 1.0), (1.0, 1e308, -1.0)] {
        let out = single_step_output(1.0, &[v], &[1.0]);
        let csa = CsaTerms {
            collateral,
            threshold: 1.0,
        };
        let report = compute_cam_numeraire_xva(&out, Some(&csa), &[0.2], &[0.2], &spec).unwrap();
        let deterministic =
            compute_bilateral_xva(&out.cube, Some(&csa), &[1.0], &[0.2], &[0.2], &spec);
        assert_eq!(report.bilateral, deterministic);
        assert_eq!(
            report.discounted_epe_profile[0] - report.discounted_ene_profile[0],
            expected
        );
        assert!((report.bilateral.total_xva - expected * 4.0 / 9.0).abs() < 1e-15);
    }
    let mut deflated = single_step_output(1.0, &[1e-200], &[1e-200]);
    deflated.value_mode = CamCubeValueMode::NumeraireDeflatedDomestic;
    let r = compute_cam_numeraire_xva(&deflated, None, &[0.2], &[1.0], &spec).unwrap();
    assert_eq!(r.discounted_epe_profile[0], 1e-200);
    assert!((r.bilateral.cva * 1e200 - 4.0 / 9.0).abs() < 1e-15);

    let singular = BilateralFundingSpec {
        funding_borrow_spread: -1.0,
        ..spec
    };
    assert!(matches!(
        compute_cam_numeraire_xva(
            &single_step_output(1.0, &[1.0], &[1.0]),
            None,
            &[1.0],
            &[1.0],
            &singular
        ),
        Err(CamAmcCubeError::InvalidConfiguration(_))
    ));
}

#[test]
fn cam_numeraire_replacement_semismooth_newton_ad_parity() {
    use ql_ad::{Dual, Dual2, Real, TapeScope};

    // 1. Symmetric s_b = s_l = 0.10 counterexample: exact 1st & 2nd derivatives.
    fn run_sym<T: Real>(sb: T) -> ql_xva::CamNumeraireXvaReport<T> {
        let out = single_step_output(
            1.0,
            &[T::from_f64(100.0), T::from_f64(-100.0)],
            &[T::one(), T::one()],
        );
        let spec = BilateralFundingSpec {
            lgd_counterparty: T::zero(),
            lgd_own: T::zero(),
            funding_borrow_spread: sb,
            funding_lend_spread: T::from_f64(0.10),
            collateral_pay_spread: T::zero(),
            collateral_rec_spread: T::zero(),
            close_out: XvaCloseOutConvention::Replacement,
        };
        compute_cam_numeraire_xva(&out, None, &[T::one()], &[T::one()], &spec).unwrap()
    }
    let h_sym = 1e-3;
    let fd_sym = (-run_sym(0.10 + 2.0 * h_sym).bilateral.total_xva
        + 8.0 * run_sym(0.10 + h_sym).bilateral.total_xva
        - 8.0 * run_sym(0.10 - h_sym).bilateral.total_xva
        + run_sym(0.10 - 2.0 * h_sym).bilateral.total_xva)
        / (12.0 * h_sym);
    let expected_d1 = 50.0 / 1.10;
    let expected_d2 = -50.0 / (1.10 * 1.10);
    let sym_d1 = run_sym(Dual::<1>::variable(0.10, 0));
    let sym_d2 = run_sym(Dual2::<1>::variable(0.10, 0));
    let (sym_tv_val, sym_tv_grad) =
        TapeScope::value_and_gradient(&[0.10], |xs| run_sym(xs[0]).bilateral.total_xva);
    assert!(sym_d1.bilateral.total_xva.val.abs() < 1e-14);
    assert!((sym_d1.bilateral.total_xva.d[0] - expected_d1).abs() < 1e-13);
    assert!((sym_d1.bilateral.total_xva.d[0] - fd_sym).abs() < 1e-11);
    assert!((sym_d2.bilateral.total_xva.d1[0] - expected_d1).abs() < 1e-13);
    assert!((sym_d2.bilateral.total_xva.d2[0][0] - expected_d2).abs() < 1e-12);
    assert!(sym_tv_val.abs() < 1e-14);
    assert!((sym_tv_grad[0] - expected_d1).abs() < 1e-13);

    // 2. Coarse 5Y stressed step (dt = 5.0, S_C = 0.60, s_b = 0.04) with stochastic numeraire.
    fn run_stressed<T: Real>(sb: T, sc: T, v0: T) -> ql_xva::CamNumeraireXvaReport<T> {
        let out = single_step_output(
            5.0,
            &[
                v0,
                T::from_f64(0.25),
                T::from_f64(-0.30),
                T::from_f64(-0.90),
            ],
            &[
                T::from_f64(1.05),
                T::from_f64(1.15),
                T::from_f64(0.95),
                T::from_f64(1.25),
            ],
        );
        let spec = BilateralFundingSpec {
            lgd_counterparty: T::from_f64(0.60),
            lgd_own: T::from_f64(0.60),
            funding_borrow_spread: sb,
            funding_lend_spread: T::from_f64(0.02),
            collateral_pay_spread: T::from_f64(0.002),
            collateral_rec_spread: T::from_f64(0.001),
            close_out: XvaCloseOutConvention::Replacement,
        };
        compute_cam_numeraire_xva(&out, None, &[sc], &[T::from_f64(0.85)], &spec).unwrap()
    }

    let base = [0.04, 0.60, 1.20];
    let rep_f64 = run_stressed(base[0], base[1], base[2]);
    let rep_d1 = run_stressed(
        Dual::<3>::variable(base[0], 0),
        Dual::<3>::variable(base[1], 1),
        Dual::<3>::variable(base[2], 2),
    );
    let rep_d2 = run_stressed(
        Dual2::<3>::variable(base[0], 0),
        Dual2::<3>::variable(base[1], 1),
        Dual2::<3>::variable(base[2], 2),
    );
    let (tv_val, tv_grad) = TapeScope::value_and_gradient(&base, |xs| {
        run_stressed(xs[0], xs[1], xs[2]).bilateral.total_xva
    });

    assert!((rep_d1.bilateral.total_xva.val - rep_f64.bilateral.total_xva).abs() < 1e-14);
    assert!((rep_d2.bilateral.total_xva.val - rep_f64.bilateral.total_xva).abs() < 1e-14);
    assert!((tv_val - rep_f64.bilateral.total_xva).abs() < 1e-14);

    let h = 2e-6;
    for j in 0..3 {
        let mut xp = base;
        let mut xm = base;
        xp[j] += h;
        xm[j] -= h;
        let fd = (run_stressed(xp[0], xp[1], xp[2]).bilateral.total_xva
            - run_stressed(xm[0], xm[1], xm[2]).bilateral.total_xva)
            / (xp[j] - xm[j]);
        assert!(
            (rep_d1.bilateral.total_xva.d[j] - fd).abs() < 1e-11,
            "Dual lane {j}: ad={} vs fd={fd}",
            rep_d1.bilateral.total_xva.d[j]
        );
        assert!(
            (rep_d2.bilateral.total_xva.d1[j] - fd).abs() < 1e-11,
            "Dual2 d1 lane {j}: ad={} vs fd={fd}",
            rep_d2.bilateral.total_xva.d1[j]
        );
        assert!(
            (tv_grad[j] - fd).abs() < 1e-11,
            "TapeVar lane {j}: ad={} vs fd={fd}",
            tv_grad[j]
        );
        assert!((rep_d1.bilateral.total_xva.d[j] - rep_d2.bilateral.total_xva.d1[j]).abs() < 1e-14);
        assert!((tv_grad[j] - rep_d1.bilateral.total_xva.d[j]).abs() < 1e-14);

        let gp = run_stressed(
            Dual::<3>::variable(xp[0], 0),
            Dual::<3>::variable(xp[1], 1),
            Dual::<3>::variable(xp[2], 2),
        )
        .bilateral
        .total_xva
        .d;
        let gm = run_stressed(
            Dual::<3>::variable(xm[0], 0),
            Dual::<3>::variable(xm[1], 1),
            Dual::<3>::variable(xm[2], 2),
        )
        .bilateral
        .total_xva
        .d;
        for i in 0..3 {
            let fd2 = (gp[i] - gm[i]) / (xp[j] - xm[j]);
            assert!(
                (rep_d2.bilateral.total_xva.d2[i][j] - fd2).abs() < 1e-10,
                "Dual2 d2[{i}][{j}]: ad={} vs fd2={fd2}",
                rep_d2.bilateral.total_xva.d2[i][j]
            );
        }
    }
}

#[test]
fn cam_amc_dsl_script_rejects_inline_exercise_and_cond_exp_up_front() {
    let ref_date = Date::from_ymd(2025, 1, 2).unwrap();
    let dom_c = FlatForwardCurve::new(ref_date, 0.03);
    let for_c = FlatForwardCurve::new(ref_date, 0.04);
    let ir0 = IrLgm1fParametrization::from_hull_white_constant(0.05, 0.01).unwrap();
    let ir1 = IrLgm1fParametrization::from_hull_white_constant(0.03, 0.01).unwrap();
    let fx1 = FxBsComponent::constant(1.10, 0.12).unwrap();
    let cam = CrossAssetModel::try_new(
        vec![ir0, ir1],
        vec![fx1],
        vec![],
        vec![],
        vec![],
        vec![],
        CrossAssetModel::identity_correlation(3),
    )
    .unwrap();
    let market = CamMarketData::from_ir_curves(vec![&dom_c, &for_c]);
    let eng = CrossAssetAmcCubeEngine::new(CamAmcCubeConfig {
        n_paths: 16,
        n_train_paths: 16,
        ..Default::default()
    });
    for (label, src) in [
        (
            "Exercise",
            "event 0.5 { exercise(10.0, 0.5 | 1.0); } event 1.0 { pay(20.0, 1.0); }",
        ),
        (
            "CondExp",
            "event 0.5 { if spot() < 0.0 { pay(E(spot() | 1.0), 0.5); } } event 1.0 { pay(1.0, 1.0); }",
        ),
    ] {
        let prog = parse_script_dsl(src).unwrap();
        let compiled = compile_dsl_fuzzy(&prog, 0.0, HistoricalFixings::default()).unwrap();
        let trade = CamNettingTrade::AmcDslScript(CamAmcDslScript::new(
            compiled,
            vec![CamDslAssetBinding::Fx(0)],
        ));
        let err = eng.simulate_single_netting_set(&cam, &market, &[trade], &[0.5, 1.0]);
        assert!(
            matches!(err, Err(CamAmcCubeError::InvalidTrade(_))),
            "{label} should fail up-front with InvalidTrade, got {err:?}"
        );
    }
}

#[test]
fn resolved_swap_conversion_preserves_projected_cash_and_rejects_missing_resets() {
    let today = Date::from_ymd(2025, 1, 2).unwrap();
    let effective = Date::from_ymd(2026, 1, 2).unwrap();
    let spec = VanillaSwapSpec {
        effective_date: effective,
        termination_date: Date::from_ymd(2029, 1, 2).unwrap(),
        notional: 100_000.,
        fixed_rate_or_coupon: 0.036,
        fixed_tenor: Period::Years(1),
        float_tenor: Period::Years(1),
        calendar: Arc::new(BitsetCalendar::weekends_only()),
        bdc: BusinessDayConvention::ModifiedFollowing,
        fixed_dc: DayCounter::Act365Fixed,
        float_dc: DayCounter::Act365Fixed,
        swap_type: SwapType::Payer,
    };
    let resolved = spec.clone().resolve(today);
    let convert = |s: &ql_instruments::ResolvedVanillaSwap| {
        CamVanillaSwap::<f64>::from_resolved_vanilla_swap(s, 0)
    };
    let original = convert(&resolved).unwrap();
    assert_eq!(original.notional, spec.notional);
    assert_eq!(original.fixed_rate, spec.fixed_rate_or_coupon);
    assert_eq!(original.accruals, resolved.fixed_leg.year_fractions);
    let cam = CrossAssetModel::try_ir_fx(
        vec![IrLgm1fParametrization::from_lgm_constant(0.03, 0.01).unwrap()],
        vec![],
        vec![vec![1.]],
    )
    .unwrap();
    let mut geared = resolved.clone();
    geared.swap_type = SwapType::Receiver;
    geared.floating_leg.gearings.fill(0.75);
    geared.floating_leg.rates_or_spreads.fill(0.003);
    geared.fixed_leg.notionals[1] *= 0.9;
    geared.floating_leg.year_fractions[1] *= 1.03;
    assert_eq!(convert(&geared).unwrap().notional, 75_000.);
    for s in [&resolved, &geared] {
        let tr = CamNettingTrade::VanillaSwap(convert(s).unwrap());
        for r in [-0.01, 0.03, 0.11] {
            let curve = FlatForwardCurve::new(today, r);
            let market = CamMarketData::from_ir_curves(vec![&curve]);
            let p = analytical_t0_trade_value(&cam, &market, &tr)
                .unwrap()
                .unwrap();
            assert!((p - s.npv(&curve, &curve)).abs() < 1e-9);
        }
    }
    // A reference date payment is settled. Its successor resets today.
    let first = resolved.floating_leg.payment_dates[0];
    let settled = spec.clone().resolve(first);
    let remaining = convert(&settled).unwrap();
    assert_eq!(remaining.start_time, 0.);
    assert_eq!(
        remaining.payment_times,
        settled.fixed_leg.payment_times[1..]
    );
    let curve = FlatForwardCurve::new(first, 0.03);
    let market = CamMarketData::from_ir_curves(vec![&curve]);
    let p = analytical_t0_trade_value(&cam, &market, &CamNettingTrade::VanillaSwap(remaining))
        .unwrap()
        .unwrap();
    assert!((p - settled.npv(&curve, &curve)).abs() < 1e-9);
    let reject = |s: &ql_instruments::ResolvedVanillaSwap| {
        assert!(matches!(convert(s), Err(CamAmcCubeError::InvalidTrade(_))))
    };
    reject(
        &VanillaSwapSpec {
            float_tenor: Period::Months(6),
            ..spec.clone()
        }
        .resolve(today),
    );
    reject(
        &VanillaSwapSpec {
            float_dc: DayCounter::Act360,
            ..spec.clone()
        }
        .resolve(today),
    );
    reject(&spec.clone().resolve(Date::from_ymd(2026, 3, 2).unwrap()));
    let mut s = resolved.clone();
    s.floating_leg.notionals[1] *= 0.5;
    reject(&s);
    let mut s = resolved.clone();
    s.fixed_leg.rates_or_spreads.pop();
    reject(&s);
    let mut s = resolved.clone();
    s.floating_leg.accrual_end_times[0] -= 0.001;
    reject(&s);
    let mut s = resolved;
    s.floating_leg.gearings[0] = f64::NAN;
    reject(&s);
}

#[test]
fn cube_offsets_preserve_trade_marks_and_independent_active_notionals() {
    let c = Dual::<2>::from_value;
    let cam = CrossAssetModel::try_ir_fx(
        vec![IrLgm1fParametrization::from_lgm_constant(c(0.03), c(0.01)).unwrap()],
        vec![],
        vec![vec![c(1.)]],
    )
    .unwrap();
    let curve = FlatForwardCurve::new(Date(0), Dual::variable(0.01, 0));
    let m = CamMarketData::from_ir_curves(vec![&curve]);
    let swap = |n, p| {
        CamNettingTrade::VanillaSwap(CamVanillaSwap {
            ccy_idx: 0,
            notional: n,
            fixed_rate: c(0.),
            start_time: 0.,
            payment_times: vec![1.],
            accruals: vec![1.],
            is_payer: p,
        })
    };
    let engine = CrossAssetAmcCubeEngine::new(CamAmcCubeConfig::default().with_paths(9, 8));
    let unit = swap(c(1.), true);
    let eval = |trades: &[CamNettingTrade<Dual<2>>]| {
        engine
            .simulate_single_netting_set(&cam, &m, trades, &[0., 0.25, 1.])
            .unwrap()
    };
    let direct = eval(std::slice::from_ref(&unit));
    let book = eval(&[swap(c(1e18), true), unit, swap(c(1e18), false)]);
    assert_eq!(
        book.t0_trade_values[0][0].val,
        -book.t0_trade_values[0][2].val
    );
    assert_eq!(
        book.t0_netting_set_values.len(),
        direct.t0_netting_set_values.len()
    );
    for (a, b) in book
        .t0_netting_set_values
        .iter()
        .zip(&direct.t0_netting_set_values)
    {
        assert_eq!(a.into_parts(), b.into_parts());
    }
    for (a, b) in book.cube.data.iter().zip(&direct.cube.data) {
        assert_eq!((a.val, a.d), (b.val, b.d));
    }
    // Equal primal amounts alone are insufficient to remove a risk.
    let active = eval(&[swap(Dual::variable(1., 1), true), swap(c(1.), false)]);
    for (a, b) in active.cube.data.iter().zip(&direct.cube.data) {
        assert_eq!((a.val, a.d), (0., [0., b.val]));
    }
}

#[test]
fn tiny_signed_forward_preserves_legacy_and_fixed_reset_conventions() {
    let hw = HullWhite1F { a: 0.03, sigma: 0. };
    let cam = CrossAssetModel::try_ir_fx(
        vec![IrLgm1fParametrization::from_lgm_constant(0.03, 0.).unwrap()],
        vec![],
        vec![vec![1.]],
    )
    .unwrap();
    let unit = NettingSetSwap {
        notional: 1e20,
        fixed_rate: 0.,
        payment_times: vec![1.],
        accruals: vec![1.],
        is_payer: true,
    };
    let times = [0., 0.25, 0.75, 1.];
    let tr = [CamNettingTrade::VanillaSwap(
        CamVanillaSwap::from_netting_set_swap(&unit, 0),
    )];
    for r in [1e-20_f64, -1e-20, 1e-8, -1e-7] {
        let curve = FlatForwardCurve::new(Date(0), r);
        let m = CamMarketData::from_ir_curves(vec![&curve]);
        let out = CrossAssetAmcCubeEngine::new(CamAmcCubeConfig::default().with_paths(3, 4))
            .simulate_single_netting_set(&cam, &m, &tr, &times)
            .unwrap();
        let h = simulate_hw1f_exposure_cube(&hw, &curve, std::slice::from_ref(&unit), &times, 3, 7);
        let deflated = out.deflated_cube();
        let expected = -(-r).exp_m1() * unit.notional;
        assert!((out.t0_netting_set_values[0] - expected).abs() < 2e-15 * expected.abs());
        for (i, &t) in times.iter().enumerate() {
            let reset = -(-r * (1. - t)).exp_m1() * unit.notional;
            assert!((unit.npv_at(&hw, &curve, t, r) - reset).abs() < 2e-15 * expected.abs());
            for p in 0..3 {
                assert!((h.get(0, i, p) - reset).abs() < 2e-15 * expected.abs());
                assert!(
                    (deflated.get(0, i, p) - if t < 1. { expected } else { 0. }).abs()
                        < 2e-15 * expected.abs()
                );
            }
        }
    }
}
