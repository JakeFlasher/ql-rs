use ql_ad::Dual2;
use ql_xva::*;

type J = Dual2<1>;

fn close(value: f64, expected: f64) {
    assert!(
        (value - expected).abs() <= 2e-13 * expected.abs().max(1.),
        "{value} vs {expected}"
    );
}

#[test]
fn downgrade_relief_requires_both_events_in_order_before_maturity() {
    // Equal independent clocks. Half of the cases with both events in five years
    // have downgrade first. Exposure is funded only while downgraded and alive.
    let c = J::from_value;
    for hazard in [0.02_f64, 1e-14] {
        let lam = J::variable(hazard, 0);
        let r = evaluate_elouerkhaoui_credit_trigger_csa_xva(&ElouerkhaouiCreditTriggerCsaSpec {
            uncollateralized_epe_bps: c(100.),
            pre_downgrade_threshold_ratio: c(0.5),
            downgrade_trigger_hazard: lam,
            counterparty_default_hazard: lam,
            unsecured_funding_spread: c(0.01),
        });
        let pd = -(-5. * hazard).exp_m1();
        let joint = pd * pd * 0.5;
        let saved = r.trigger_cva_reduction_bps / (50. * 0.6 * 0.82);
        close(saved.val / joint, 1.);
        close(saved.d1[0] / pd, 5. * (1. - pd));
        close(saved.d2[0][0], 25. * (1. - pd) * (1. - 2. * pd));
        close(
            r.contingent_downgrade_fva_bps.val / (joint / hazard),
            50. * 0.55 * 0.01,
        );
        close(
            r.credit_trigger_cva_bps.val / pd,
            50. * 0.6 * (1. - 0.82 * pd * 0.5),
        );
    }
}

#[test]
fn cost_of_capital_uses_pillar_one_and_does_not_discount_margin() {
    let c = J::from_value;
    for im in [0., 45.] {
        let r = evaluate_albanese_caenazzo_crepey_bilateral_kva_mva(
            &AlbaneseCaenazzoCrepeyBilateralKvaMvaSpec {
                regulatory_capital_ead: c(120.),
                counterparty_risk_weight_rw: c(0.5),
                cva_capital_charge_k_cva: c(3.5),
                shareholder_hurdle_rate_h: J::variable(0.105, 0),
                initial_margin_posted_im0: c(im),
                im_funding_spread_s_im: c(0.0085),
                capital_decay_rate_lambda_k: c(0.18),
                horizon_years_t: c(7.),
            },
        );
        // RBC20.1. The CVA charge is already an amount of capital.
        let capital = 120. * 0.5 * 0.08 + 3.5;
        let kva = 0.105 * capital * (-(-0.285_f64 * 7.).exp_m1()) / 0.285;
        let mva = 0.0085 * im * (-(-0.18_f64 * 7.).exp_m1()) / 0.18;
        close(r.total_required_regulatory_capital.val, capital);
        close(r.bilateral_capital_valuation_adjustment_kva.val, kva);
        close(r.bilateral_margin_valuation_adjustment_mva.val, mva);
        close(r.bilateral_margin_valuation_adjustment_mva.d1[0], 0.);
        close(r.total_bilateral_kva_plus_mva.val, kva + mva);
    }
}

#[test]
fn binding_leverage_is_selected_per_period_in_any_currency_unit() {
    for scale in [0., 1., 1e6] {
        let r =
            evaluate_green_basel_leverage_ratio_rwa_hurdle_kva(&GreenBaselLeverageRatioKvaSpec {
                initial_sa_ccr_ead0: 100. * scale,
                gross_trade_notional: 500. * scale,
                sa_ccr_addon_factor_psi: 0.04,
                counterparty_risk_weight_w: 0.5,
                cet1_capital_ratio_k: 0.1,
                leverage_ratio_requirement_gamma: 0.05,
                cva_capital_loading_beta: 0.2,
                capital_hurdle_rate_h: 0.1,
                capital_funding_offset_phi: 0.,
                counterparty_hazard_rate_lambda: 0.,
                ois_discount_rate_r: -0.1,
                maturity_years_t: 2.,
            });
        // At these midpoints RWA binds on the first two, leverage on the last two.
        let expected = scale * 0.05 * (0.875 * 6.75 + 0.625 * 6.25 + 0.375 * 6. + 0.125 * 6.);
        close(r.total_dual_constraint_kva, expected);
        close(
            r.leverage_ratio_binding_surcharge,
            scale * 0.05 * (0.375 * 0.25 + 0.125 * 0.75),
        );
        close(
            r.total_dual_constraint_kva,
            r.rwa_only_kva_charge + r.leverage_ratio_binding_surcharge,
        );
    }
}

fn capital(grid: Vec<f64>) -> TurlakovGreenKenyonWwrKvaSpec<J> {
    let c = J::from_value;
    TurlakovGreenKenyonWwrKvaSpec {
        independent_epe_profile: vec![c(100.); grid.len()],
        pfe_addon_profile: vec![c(10.); grid.len()],
        time_grid: grid.into_iter().map(c).collect(),
        base_cpty_hazard: c(1.),
        hazard_log_vol: c(0.3),
        exposure_vol: c(0.2),
        wwr_correlation_rho: J::variable(0., 0),
        lgd: c(0.6),
        risk_free_rate: c(0.),
        bank_hazard_rate: c(0.),
        ccr_risk_weight: c(0.5),
        shareholder_cost_of_capital: c(0.1),
        capital_return_offset_beta: c(0.),
    }
}

#[test]
fn flat_profile_integrates_joint_survival_and_preserves_wwr_risk() {
    for grid in [vec![1.], vec![0., 0.125, 0.3, 0.55, 0.95, 1.]] {
        let mut s = capital(grid);
        let r = evaluate_turlakov_green_kenyon_wwr_and_kva(&s);
        let pd = -(-1_f64).exp_m1();
        close(r.ccr_sa_ead_t0.val, 154.);
        close(r.independent_cva.val, 60. * pd);
        close(r.turlakov_wwr_cva.val, 60. * pd);
        close(r.wwr_amplification_multiplier.val, 1.);
        close(r.green_kenyon_kva.val, 154. * 0.5 * 0.08 * 0.1 * pd);
        s.risk_free_rate = J::from_value(-1.);
        let w = evaluate_turlakov_green_kenyon_wwr_and_kva(&s).turlakov_wwr_cva;
        // Expansion of 60 ∫ exp(0.06 rho t) dt about zero correlation.
        close(w.val, 60.);
        close(w.d1[0], 60. * 0.06 / 2.);
        close(w.d2[0][0], 60. * 0.06_f64.powi(2) / 3.);
    }
}

#[test]
#[should_panic(expected = "profile")]
fn missing_pfe_does_not_silently_truncate_cva() {
    let mut s = capital(vec![1., 2.]);
    s.pfe_addon_profile.pop();
    evaluate_turlakov_green_kenyon_wwr_and_kva(&s);
}

#[test]
fn the_reported_clearing_cost_is_minimal_at_the_reported_margin() {
    let c = J::from_value;
    let r = evaluate_capponi_cheng_clearinghouse_margin_skin_in_game(
        &CapponiChengClearinghouseMarginSpec {
            member_position_volatility_sigma: c(85.),
            tail_loss_decay_alpha: c(1.40),
            member_default_probability_pi: c(0.025),
            collateral_funding_cost_lambda_c: J::variable(0.008, 0),
            default_waterfall_penalty_gamma_d: c(1.65),
            ccp_skin_in_the_game_share_s: c(0.25),
        },
    );
    let im = r.optimal_initial_margin_requirement.val;
    let cost =
        |m: f64| 0.008 * m + 1.65 * (1. + 0.5 * 0.25) * 0.025 * 85. / 1.4 * (-1.4 * m / 85.).exp();
    close(r.total_clearing_social_cost.val, cost(im));
    assert!(cost(im) < cost(im + 0.01) && cost(im) < cost(im - 0.01));
    // The envelope slope in the funding spread is the optimal margin itself.
    close(r.total_clearing_social_cost.d1[0], im);
}

#[test]
fn a_payment_creates_exposure_only_during_a_margin_gap() {
    for (lag, exposure) in [(0., 0.), (0.04, 5.)] {
        let p = evaluate_pykhtin_brownian_bridge_mpor_cashflow_spike_epe(
            &PykhtinMporCashflowSpikeEpeSpec {
                annualized_portfolio_mtm_volatility_sigma: 0.,
                margin_period_of_risk_years_tau_mpor: lag,
                csa_threshold_plus_mta: 0.,
                independent_amount_held_ia: 0.,
                contractual_cashflow_paid_in_mpor: 5.,
                post_payment_lookback_weight_theta: 1.,
                counterparty_hazard_rate_lambda: 0.02,
                counterparty_recovery_rate_r: 0.4,
                ois_discount_rate_r: 0.,
                maturity_years_t: 5.,
            },
        );
        let a = evaluate_andersen_pykhtin_sokol_mpor_dispute_spike_cva(
            &AndersenPykhtinSokolMporDisputeSpec {
                portfolio_mtm_volatility_sigma: 0.,
                base_mpor_years_delta: lag,
                unpaid_cashflow_spike_c: 5.,
                variation_margin_receipt_fraction_alpha: 0.,
                initial_margin_cushion_i0: 0.,
                counterparty_hazard_lambda: 0.02,
                counterparty_lgd: 0.6,
                ois_discount_rate_r: 0.,
            },
        );
        close(p.unpaid_cashflow_spike_collateralized_epe, exposure);
        close(a.mpor_spike_expected_positive_exposure, exposure);
        close(
            p.total_mpor_collateralized_cva,
            0.6 * exposure * (-(-0.1_f64).exp_m1()),
        );
        close(a.aps_mpor_adjusted_cva, p.total_mpor_collateralized_cva);
    }
}

fn ctd() -> GregoryCsaThresholdMtaCtdColvaSpec<J> {
    let c = J::from_value;
    GregoryCsaThresholdMtaCtdColvaSpec {
        time_grid: vec![c(1.)],
        expected_mtm_profile: vec![c(1e15)],
        exposure_vol: c(0.),
        mpor_years: c(0.),
        csa_threshold: c(0.),
        minimum_transfer_amount: c(0.),
        independent_amount: c(0.),
        hazard_rate: c(0.),
        lgd: c(0.6),
        risk_free_rate: c(0.),
        ccy1_collateral_spread: c(0.03),
        ccy2_collateral_spread: J::variable(0., 0),
        collateral_spread_vol: c(0.00375),
    }
}

#[test]
fn the_currency_switch_retains_small_time_value_and_spread_risk() {
    let r = evaluate_gregory_csa_threshold_mta_and_ctd_colva(&ctd());
    // Direct integral of (z-8) phi(z) for z above 8, times 0.00375 and 1e15.
    let option = r.ctd_collateral_switch_option_value;
    close(option.val / 0.000_283_134_840_447_993_74, 1.);
    close(option.d1[0], 0.622_096_057_427_178_4);
    close(
        option.d2[0][0],
        1e15 * (-32_f64).exp() / std::f64::consts::TAU.sqrt() / 0.00375,
    );
}

#[test]
#[should_panic(expected = "grid")]
fn collateral_dates_cannot_run_backwards() {
    let mut s = ctd();
    s.time_grid.push(J::from_value(0.5));
    s.expected_mtm_profile.push(J::from_value(0.));
    evaluate_gregory_csa_threshold_mta_and_ctd_colva(&s);
}

#[test]
fn near_certain_payment_has_finite_marginal_cva_risk() {
    let c = J::from_value;
    let r = evaluate_pykhtin_rosen_euler_marginal_cva_netting_allocation(
        &PykhtinRosenMarginalCvaSpec {
            subportfolio_1_expected_mtm_mu1: c(1.),
            subportfolio_2_expected_mtm_mu2: c(0.),
            subportfolio_1_volatility_sigma1: J::variable(1e-200, 0),
            subportfolio_2_volatility_sigma2: c(1e-200),
            mtm_correlation_rho12: c(0.),
            counterparty_hazard_lambda_c: c(0.2),
            counterparty_recovery_rate_rc: c(0.),
            risk_free_rate_r: c(-0.2),
        },
    );
    close(r.marginal_cva_subportfolio_1.val, 1.);
    close(r.marginal_cva_subportfolio_1.d2[0][0], 0.);
    close(r.marginal_cva_subportfolio_2.d2[0][0], 0.);
}

#[test]
fn opposite_volatility_loadings_have_linear_marginal_cva_off_the_hedge() {
    let c = J::from_value;
    let value = |x, y, rho| {
        evaluate_pykhtin_rosen_euler_marginal_cva_netting_allocation(&PykhtinRosenMarginalCvaSpec {
            subportfolio_1_expected_mtm_mu1: c(0.),
            subportfolio_2_expected_mtm_mu2: c(0.),
            subportfolio_1_volatility_sigma1: x,
            subportfolio_2_volatility_sigma2: y,
            mtm_correlation_rho12: rho,
            counterparty_hazard_lambda_c: c(0.2),
            counterparty_recovery_rate_rc: c(0.),
            risk_free_rate_r: c(-0.2),
        })
    };
    let density = std::f64::consts::TAU.sqrt().recip();
    for x in [10_f64, 1e-180] {
        for y in [x.next_down(), x.next_up()] {
            let r = value(J::variable(x, 0), c(y), c(-1.));
            let marginal = (x - y).signum() * density;
            close(r.netting_set_epe.val / (x - y).abs(), density);
            close(r.marginal_cva_subportfolio_1.val / x, marginal);
            close(r.marginal_cva_subportfolio_1.d1[0], marginal);
            close(r.marginal_cva_subportfolio_1.d2[0][0], 0.);
            close(r.marginal_cva_subportfolio_2.d1[0], 0.);
        }
    }
    // Varying the correlation changes the portfolio width even at −1.
    let r = value(c(3.), c(2.), J::variable(-1., 0));
    close(r.netting_set_epe.d1[0], 6. * density);
    close(r.netting_set_epe.d2[0][0], -36. * density);
    // At equal independent widths, both components contribute half the curvature.
    for x in [1e-200, 1e200] {
        let r = value(J::variable(x, 0), c(x), c(0.));
        let gamma = density / (2. * 2_f64.sqrt());
        close(r.netting_set_epe.d2[0][0] * x, gamma);
        close(r.marginal_cva_subportfolio_1.d2[0][0] * x, gamma * 0.5);
        close(r.marginal_cva_subportfolio_2.d2[0][0] * x, gamma * 0.5);
    }
}
