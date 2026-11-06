#![allow(dead_code, unused_imports)]
use super::*;

#[cfg(test)]
mod albanese_crepey_saccr_kva_suite64_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn albanese_crepey_sa_ccr_kva_invariants_and_ad_parity() {
        let base = AlbaneseCrepeySaCcrKvaSpec {
            trade_notional: 1_000.0_f64,
            current_mtm_value_v0: 8.0,
            collateral_balance_c0: 12.0,
            counterparty_risk_weight_w: 0.50,
            capital_hurdle_rate_h: 0.10,
            ois_discount_rate_r: 0.038,
            joint_hazard_rate_lambda: 0.025,
            maturity_years_t: 5.0,
        };
        let r0 = evaluate_albanese_crepey_sa_ccr_kadd_capital_xva(&base);
        assert!(r0.initial_sa_ccr_exposure_at_default > 0.0);
        assert!(r0.sa_ccr_pfe_multiplier > 0.05 && r0.sa_ccr_pfe_multiplier < 1.0);
        assert!(r0.lifetime_sa_ccr_kva > 0.0);

        let inputs = [
            base.trade_notional,
            base.current_mtm_value_v0,
            base.collateral_balance_c0,
            base.counterparty_risk_weight_w,
            base.capital_hurdle_rate_h,
            base.ois_discount_rate_r,
            base.joint_hazard_rate_lambda,
            base.maturity_years_t,
        ];
        let mut dual_in = [Dual::<8>::from_f64(0.0); 8];
        for i in 0..8 {
            dual_in[i] = Dual::variable(inputs[i], i);
        }
        let spec_ad = AlbaneseCrepeySaCcrKvaSpec {
            trade_notional: dual_in[0],
            current_mtm_value_v0: dual_in[1],
            collateral_balance_c0: dual_in[2],
            counterparty_risk_weight_w: dual_in[3],
            capital_hurdle_rate_h: dual_in[4],
            ois_discount_rate_r: dual_in[5],
            joint_hazard_rate_lambda: dual_in[6],
            maturity_years_t: dual_in[7],
        };
        let r_ad = evaluate_albanese_crepey_sa_ccr_kadd_capital_xva(&spec_ad);
        let eps = 1e-6;
        for i in 0..8 {
            let mut p = inputs;
            let mut m = inputs;
            p[i] += eps;
            m[i] -= eps;
            let mk = |v: [f64; 8]| AlbaneseCrepeySaCcrKvaSpec {
                trade_notional: v[0],
                current_mtm_value_v0: v[1],
                collateral_balance_c0: v[2],
                counterparty_risk_weight_w: v[3],
                capital_hurdle_rate_h: v[4],
                ois_discount_rate_r: v[5],
                joint_hazard_rate_lambda: v[6],
                maturity_years_t: v[7],
            };
            let rp = evaluate_albanese_crepey_sa_ccr_kadd_capital_xva(&mk(p));
            let rm = evaluate_albanese_crepey_sa_ccr_kadd_capital_xva(&mk(m));
            let fd = (rp.lifetime_sa_ccr_kva - rm.lifetime_sa_ccr_kva) / (2.0 * eps);
            assert!(
                r_ad.lifetime_sa_ccr_kva.d[i].abs() > 1e-7,
                "zero derivative at {i}"
            );
            assert!((r_ad.lifetime_sa_ccr_kva.d[i] - fd).abs() < 1e-4);
        }
    }
}

#[cfg(test)]
mod crepey_bichuch_capponi_nonlinear_xva_bsde_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn crepey_bichuch_capponi_nonlinear_xva_bsde_invariants_and_ad_parity() {
        let base = CrepeyBichuchCapponiNonlinearXvaBsdeSpec {
            clean_derivative_mtm_v0: 12.5_f64,
            collateralization_fraction_alpha: 0.35_f64,
            unsecured_borrowing_spread_s_b: 0.0145_f64,
            unsecured_lending_spread_s_l: 0.0040_f64,
            counterparty_default_spread_s_c: 0.0120_f64,
            hedger_default_spread_s_h: 0.0065_f64,
            exposure_volatility_sigma_v: 8.5_f64,
            maturity_years_t: 5.0_f64,
        };
        let r0 = evaluate_crepey_bichuch_capponi_nonlinear_xva_bsde(&base);
        assert!(r0.nonlinear_bsde_total_xva > 0.0);
        assert!(r0.recursive_funding_feedback_wedge.abs() > 1e-6);
        assert!(
            (r0.xva_adjusted_all_in_price
                - (base.clean_derivative_mtm_v0 - r0.nonlinear_bsde_total_xva))
                .abs()
                < 1e-12
        );

        let x0 = [
            base.clean_derivative_mtm_v0,
            base.collateralization_fraction_alpha,
            base.unsecured_borrowing_spread_s_b,
            base.unsecured_lending_spread_s_l,
            base.counterparty_default_spread_s_c,
            base.hedger_default_spread_s_h,
            base.exposure_volatility_sigma_v,
            base.maturity_years_t,
        ];
        let mut xd = [Dual::<8>::from_f64(0.0); 8];
        for i in 0..8 {
            xd[i] = Dual::variable(x0[i], i);
        }
        let rad = evaluate_crepey_bichuch_capponi_nonlinear_xva_bsde(
            &CrepeyBichuchCapponiNonlinearXvaBsdeSpec {
                clean_derivative_mtm_v0: xd[0],
                collateralization_fraction_alpha: xd[1],
                unsecured_borrowing_spread_s_b: xd[2],
                unsecured_lending_spread_s_l: xd[3],
                counterparty_default_spread_s_c: xd[4],
                hedger_default_spread_s_h: xd[5],
                exposure_volatility_sigma_v: xd[6],
                maturity_years_t: xd[7],
            },
        );
        let h = 1e-6;
        for i in 0..8 {
            let mut xp = x0;
            let mut xm = x0;
            xp[i] += h;
            xm[i] -= h;
            let rp = evaluate_crepey_bichuch_capponi_nonlinear_xva_bsde(
                &CrepeyBichuchCapponiNonlinearXvaBsdeSpec {
                    clean_derivative_mtm_v0: xp[0],
                    collateralization_fraction_alpha: xp[1],
                    unsecured_borrowing_spread_s_b: xp[2],
                    unsecured_lending_spread_s_l: xp[3],
                    counterparty_default_spread_s_c: xp[4],
                    hedger_default_spread_s_h: xp[5],
                    exposure_volatility_sigma_v: xp[6],
                    maturity_years_t: xp[7],
                },
            );
            let rm = evaluate_crepey_bichuch_capponi_nonlinear_xva_bsde(
                &CrepeyBichuchCapponiNonlinearXvaBsdeSpec {
                    clean_derivative_mtm_v0: xm[0],
                    collateralization_fraction_alpha: xm[1],
                    unsecured_borrowing_spread_s_b: xm[2],
                    unsecured_lending_spread_s_l: xm[3],
                    counterparty_default_spread_s_c: xm[4],
                    hedger_default_spread_s_h: xm[5],
                    exposure_volatility_sigma_v: xm[6],
                    maturity_years_t: xm[7],
                },
            );
            let fd = (rp.nonlinear_bsde_total_xva - rm.nonlinear_bsde_total_xva) / (2.0 * h);
            assert!(rad.nonlinear_bsde_total_xva.d[i].abs() > 1e-9);
            assert!((rad.nonlinear_bsde_total_xva.d[i] - fd).abs() < 1e-5);
        }
    }
}

#[cfg(test)]
mod andersen_duffie_song_debt_overhang_fva_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn andersen_duffie_song_debt_overhang_fva_invariants_and_ad_parity() {
        let base = AndersenDuffieSongShareholderFvaOverhangSpec {
            uncollateralized_funding_need_phi: 100.0_f64,
            dealer_credit_spread_s_d: 0.0125_f64,
            upfront_marginal_debt_issuance_share_q: 0.80_f64,
            existing_creditor_recovery_dilution_alpha: 0.25_f64,
            asset_swap_covariance_beta_v: 0.08_f64,
            risk_free_rate_r: 0.038_f64,
            marginal_capital_return_hurdle_eta: 0.018_f64,
            maturity_years_t: 5.0_f64,
        };
        let r0 = evaluate_andersen_duffie_song_debt_overhang_fva(&base);
        assert!(r0.shareholder_indifference_fva > 0.0);
        assert!(r0.legacy_creditor_windfall_transfer > 0.0);
        assert!(
            (r0.shareholder_indifference_fva
                - (r0.legacy_creditor_windfall_transfer + r0.firm_wide_deadweight_funding_cost))
                .abs()
                < 1e-12
        );

        let x0 = [
            base.uncollateralized_funding_need_phi,
            base.dealer_credit_spread_s_d,
            base.upfront_marginal_debt_issuance_share_q,
            base.existing_creditor_recovery_dilution_alpha,
            base.asset_swap_covariance_beta_v,
            base.risk_free_rate_r,
            base.marginal_capital_return_hurdle_eta,
            base.maturity_years_t,
        ];
        let mut xd = [Dual::<8>::from_f64(0.0); 8];
        for i in 0..8 {
            xd[i] = Dual::variable(x0[i], i);
        }
        let rad = evaluate_andersen_duffie_song_debt_overhang_fva(
            &AndersenDuffieSongShareholderFvaOverhangSpec {
                uncollateralized_funding_need_phi: xd[0],
                dealer_credit_spread_s_d: xd[1],
                upfront_marginal_debt_issuance_share_q: xd[2],
                existing_creditor_recovery_dilution_alpha: xd[3],
                asset_swap_covariance_beta_v: xd[4],
                risk_free_rate_r: xd[5],
                marginal_capital_return_hurdle_eta: xd[6],
                maturity_years_t: xd[7],
            },
        );
        let h = 1e-6;
        for i in 0..8 {
            let mut xp = x0;
            let mut xm = x0;
            xp[i] += h;
            xm[i] -= h;
            let rp = evaluate_andersen_duffie_song_debt_overhang_fva(
                &AndersenDuffieSongShareholderFvaOverhangSpec {
                    uncollateralized_funding_need_phi: xp[0],
                    dealer_credit_spread_s_d: xp[1],
                    upfront_marginal_debt_issuance_share_q: xp[2],
                    existing_creditor_recovery_dilution_alpha: xp[3],
                    asset_swap_covariance_beta_v: xp[4],
                    risk_free_rate_r: xp[5],
                    marginal_capital_return_hurdle_eta: xp[6],
                    maturity_years_t: xp[7],
                },
            );
            let rm = evaluate_andersen_duffie_song_debt_overhang_fva(
                &AndersenDuffieSongShareholderFvaOverhangSpec {
                    uncollateralized_funding_need_phi: xm[0],
                    dealer_credit_spread_s_d: xm[1],
                    upfront_marginal_debt_issuance_share_q: xm[2],
                    existing_creditor_recovery_dilution_alpha: xm[3],
                    asset_swap_covariance_beta_v: xm[4],
                    risk_free_rate_r: xm[5],
                    marginal_capital_return_hurdle_eta: xm[6],
                    maturity_years_t: xm[7],
                },
            );
            let fd =
                (rp.shareholder_indifference_fva - rm.shareholder_indifference_fva) / (2.0 * h);
            assert!(rad.shareholder_indifference_fva.d[i].abs() > 1e-9);
            assert!((rad.shareholder_indifference_fva.d[i] - fd).abs() < 1e-5);
        }
    }
}

#[cfg(test)]
mod albanese_caenazzo_crepey_bilateral_kva_mva_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn albanese_caenazzo_crepey_bilateral_kva_mva_invariants_and_ad_parity() {
        let base = AlbaneseCaenazzoCrepeyBilateralKvaMvaSpec {
            regulatory_capital_ead: 120.0_f64,
            counterparty_risk_weight_rw: 0.08_f64,
            cva_capital_charge_k_cva: 3.5_f64,
            shareholder_hurdle_rate_h: 0.105_f64,
            initial_margin_posted_im0: 45.0_f64,
            im_funding_spread_s_im: 0.0085_f64,
            capital_decay_rate_lambda_k: 0.18_f64,
            horizon_years_t: 7.0_f64,
        };
        let r0 = evaluate_albanese_caenazzo_crepey_bilateral_kva_mva(&base);
        assert!(r0.bilateral_capital_valuation_adjustment_kva > 0.0);
        assert!(r0.bilateral_margin_valuation_adjustment_mva > 0.0);
        assert!(
            (r0.total_bilateral_kva_plus_mva
                - (r0.bilateral_capital_valuation_adjustment_kva
                    + r0.bilateral_margin_valuation_adjustment_mva))
                .abs()
                < 1e-12
        );

        let x0 = [
            base.regulatory_capital_ead,
            base.counterparty_risk_weight_rw,
            base.cva_capital_charge_k_cva,
            base.shareholder_hurdle_rate_h,
            base.initial_margin_posted_im0,
            base.im_funding_spread_s_im,
            base.capital_decay_rate_lambda_k,
            base.horizon_years_t,
        ];
        let mut xd = [Dual::<8>::from_f64(0.0); 8];
        for i in 0..8 {
            xd[i] = Dual::variable(x0[i], i);
        }
        let rad = evaluate_albanese_caenazzo_crepey_bilateral_kva_mva(
            &AlbaneseCaenazzoCrepeyBilateralKvaMvaSpec {
                regulatory_capital_ead: xd[0],
                counterparty_risk_weight_rw: xd[1],
                cva_capital_charge_k_cva: xd[2],
                shareholder_hurdle_rate_h: xd[3],
                initial_margin_posted_im0: xd[4],
                im_funding_spread_s_im: xd[5],
                capital_decay_rate_lambda_k: xd[6],
                horizon_years_t: xd[7],
            },
        );
        let h = 1e-6;
        for i in 0..8 {
            let mut xp = x0;
            let mut xm = x0;
            xp[i] += h;
            xm[i] -= h;
            let rp = evaluate_albanese_caenazzo_crepey_bilateral_kva_mva(
                &AlbaneseCaenazzoCrepeyBilateralKvaMvaSpec {
                    regulatory_capital_ead: xp[0],
                    counterparty_risk_weight_rw: xp[1],
                    cva_capital_charge_k_cva: xp[2],
                    shareholder_hurdle_rate_h: xp[3],
                    initial_margin_posted_im0: xp[4],
                    im_funding_spread_s_im: xp[5],
                    capital_decay_rate_lambda_k: xp[6],
                    horizon_years_t: xp[7],
                },
            );
            let rm = evaluate_albanese_caenazzo_crepey_bilateral_kva_mva(
                &AlbaneseCaenazzoCrepeyBilateralKvaMvaSpec {
                    regulatory_capital_ead: xm[0],
                    counterparty_risk_weight_rw: xm[1],
                    cva_capital_charge_k_cva: xm[2],
                    shareholder_hurdle_rate_h: xm[3],
                    initial_margin_posted_im0: xm[4],
                    im_funding_spread_s_im: xm[5],
                    capital_decay_rate_lambda_k: xm[6],
                    horizon_years_t: xm[7],
                },
            );
            let fd =
                (rp.total_bilateral_kva_plus_mva - rm.total_bilateral_kva_plus_mva) / (2.0 * h);
            assert!(rad.total_bilateral_kva_plus_mva.d[i].abs() > 1e-9);
            assert!((rad.total_bilateral_kva_plus_mva.d[i] - fd).abs() < 1e-5);
        }
    }
}

#[cfg(test)]
mod duffie_zhu_central_clearing_netting_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn duffie_zhu_central_clearing_netting_invariants_and_ad_parity() {
        let base = DuffieZhuCentralClearingNettingEfficiencySpec {
            clearing_member_count_n: 12.0_f64,
            asset_class_count_k: 4.0_f64,
            cleared_class_share_alpha: 0.85_f64,
            bilateral_exposure_volatility_sigma: 25.0_f64,
            cross_asset_correlation_rho: 0.20_f64,
            default_fund_mutualization_weight_phi: 0.35_f64,
        };
        let r0 = evaluate_duffie_zhu_central_clearing_netting_efficiency(&base);
        assert!(r0.unified_multilateral_ccp_epe < r0.bilateral_cross_asset_epe);
        assert!(r0.multilateral_netting_efficiency_ratio < 1.0);

        let x0 = [
            base.clearing_member_count_n,
            base.asset_class_count_k,
            base.cleared_class_share_alpha,
            base.bilateral_exposure_volatility_sigma,
            base.cross_asset_correlation_rho,
            base.default_fund_mutualization_weight_phi,
        ];
        let mut xd = [Dual::<6>::from_f64(0.0); 6];
        for i in 0..6 {
            xd[i] = Dual::variable(x0[i], i);
        }
        let rad = evaluate_duffie_zhu_central_clearing_netting_efficiency(
            &DuffieZhuCentralClearingNettingEfficiencySpec {
                clearing_member_count_n: xd[0],
                asset_class_count_k: xd[1],
                cleared_class_share_alpha: xd[2],
                bilateral_exposure_volatility_sigma: xd[3],
                cross_asset_correlation_rho: xd[4],
                default_fund_mutualization_weight_phi: xd[5],
            },
        );
        let h = 1e-6;
        for i in 0..6 {
            let mut xp = x0;
            let mut xm = x0;
            xp[i] += h;
            xm[i] -= h;
            let rp = evaluate_duffie_zhu_central_clearing_netting_efficiency(
                &DuffieZhuCentralClearingNettingEfficiencySpec {
                    clearing_member_count_n: xp[0],
                    asset_class_count_k: xp[1],
                    cleared_class_share_alpha: xp[2],
                    bilateral_exposure_volatility_sigma: xp[3],
                    cross_asset_correlation_rho: xp[4],
                    default_fund_mutualization_weight_phi: xp[5],
                },
            );
            let rm = evaluate_duffie_zhu_central_clearing_netting_efficiency(
                &DuffieZhuCentralClearingNettingEfficiencySpec {
                    clearing_member_count_n: xm[0],
                    asset_class_count_k: xm[1],
                    cleared_class_share_alpha: xm[2],
                    bilateral_exposure_volatility_sigma: xm[3],
                    cross_asset_correlation_rho: xm[4],
                    default_fund_mutualization_weight_phi: xm[5],
                },
            );
            let fd =
                (rp.unified_multilateral_ccp_epe - rm.unified_multilateral_ccp_epe) / (2.0 * h);
            assert!(rad.unified_multilateral_ccp_epe.d[i].abs() > 1e-9);
            assert!((rad.unified_multilateral_ccp_epe.d[i] - fd).abs() < 1e-5);
        }
    }
}

#[cfg(test)]
mod ghamami_glasserman_clearing_incentive_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn ghamami_glasserman_clearing_incentive_invariants_and_ad_parity() {
        let base = GhamamiGlassermanClearingIncentiveMvaSpec {
            bilateral_netting_set_volatility_sigma_b: 140.0_f64,
            ccp_multilateral_volatility_sigma_c: 95.0_f64,
            bilateral_mpor_days_m_b: 10.0_f64,
            ccp_mpor_days_m_c: 5.0_f64,
            im_funding_spread_s_im: 0.0085_f64,
            ccp_default_fund_cost_rate_c_df: 0.0040_f64,
            bilateral_capital_surcharge_c_kva: 0.0095_f64,
        };
        let r0 = evaluate_ghamami_glasserman_clearing_incentive_mva(&base);
        assert!(r0.central_clearing_cost_saving > 0.0);
        assert!(r0.clearing_cost_ratio < 1.0);

        let x0 = [
            base.bilateral_netting_set_volatility_sigma_b,
            base.ccp_multilateral_volatility_sigma_c,
            base.bilateral_mpor_days_m_b,
            base.ccp_mpor_days_m_c,
            base.im_funding_spread_s_im,
            base.ccp_default_fund_cost_rate_c_df,
            base.bilateral_capital_surcharge_c_kva,
        ];
        let mut xd = [Dual::<7>::from_f64(0.0); 7];
        for i in 0..7 {
            xd[i] = Dual::variable(x0[i], i);
        }
        let rad = evaluate_ghamami_glasserman_clearing_incentive_mva(
            &GhamamiGlassermanClearingIncentiveMvaSpec {
                bilateral_netting_set_volatility_sigma_b: xd[0],
                ccp_multilateral_volatility_sigma_c: xd[1],
                bilateral_mpor_days_m_b: xd[2],
                ccp_mpor_days_m_c: xd[3],
                im_funding_spread_s_im: xd[4],
                ccp_default_fund_cost_rate_c_df: xd[5],
                bilateral_capital_surcharge_c_kva: xd[6],
            },
        );
        let h = 1e-6;
        for i in 0..7 {
            let mut xp = x0;
            let mut xm = x0;
            xp[i] += h;
            xm[i] -= h;
            let rp = evaluate_ghamami_glasserman_clearing_incentive_mva(
                &GhamamiGlassermanClearingIncentiveMvaSpec {
                    bilateral_netting_set_volatility_sigma_b: xp[0],
                    ccp_multilateral_volatility_sigma_c: xp[1],
                    bilateral_mpor_days_m_b: xp[2],
                    ccp_mpor_days_m_c: xp[3],
                    im_funding_spread_s_im: xp[4],
                    ccp_default_fund_cost_rate_c_df: xp[5],
                    bilateral_capital_surcharge_c_kva: xp[6],
                },
            );
            let rm = evaluate_ghamami_glasserman_clearing_incentive_mva(
                &GhamamiGlassermanClearingIncentiveMvaSpec {
                    bilateral_netting_set_volatility_sigma_b: xm[0],
                    ccp_multilateral_volatility_sigma_c: xm[1],
                    bilateral_mpor_days_m_b: xm[2],
                    ccp_mpor_days_m_c: xm[3],
                    im_funding_spread_s_im: xm[4],
                    ccp_default_fund_cost_rate_c_df: xm[5],
                    bilateral_capital_surcharge_c_kva: xm[6],
                },
            );
            let fd =
                (rp.central_clearing_cost_saving - rm.central_clearing_cost_saving) / (2.0 * h);
            assert!(rad.central_clearing_cost_saving.d[i].abs() > 1e-9);
            assert!((rad.central_clearing_cost_saving.d[i] - fd).abs() < 1e-5);
        }
    }
}

#[cfg(test)]
mod capponi_cheng_clearinghouse_margin_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn capponi_cheng_clearinghouse_margin_invariants_and_ad_parity() {
        let base = CapponiChengClearinghouseMarginSpec {
            member_position_volatility_sigma: 85.0_f64,
            tail_loss_decay_alpha: 1.40_f64,
            member_default_probability_pi: 0.025_f64,
            collateral_funding_cost_lambda_c: 0.0080_f64,
            default_waterfall_penalty_gamma_d: 1.65_f64,
            ccp_skin_in_the_game_share_s: 0.25_f64,
        };
        let r0 = evaluate_capponi_cheng_clearinghouse_margin_skin_in_game(&base);
        assert!(r0.optimal_initial_margin_requirement > 0.0);
        assert!(r0.expected_default_waterfall_shortfall > 0.0);
        assert!(r0.ccp_skin_in_the_game_exposure < r0.expected_default_waterfall_shortfall);

        let x0 = [
            base.member_position_volatility_sigma,
            base.tail_loss_decay_alpha,
            base.member_default_probability_pi,
            base.collateral_funding_cost_lambda_c,
            base.default_waterfall_penalty_gamma_d,
            base.ccp_skin_in_the_game_share_s,
        ];
        let mut xd = [Dual::<6>::from_f64(0.0); 6];
        for i in 0..6 {
            xd[i] = Dual::variable(x0[i], i);
        }
        let rad = evaluate_capponi_cheng_clearinghouse_margin_skin_in_game(
            &CapponiChengClearinghouseMarginSpec {
                member_position_volatility_sigma: xd[0],
                tail_loss_decay_alpha: xd[1],
                member_default_probability_pi: xd[2],
                collateral_funding_cost_lambda_c: xd[3],
                default_waterfall_penalty_gamma_d: xd[4],
                ccp_skin_in_the_game_share_s: xd[5],
            },
        );
        let h = 1e-6;
        for i in 0..6 {
            let mut xp = x0;
            let mut xm = x0;
            xp[i] += h;
            xm[i] -= h;
            let rp = evaluate_capponi_cheng_clearinghouse_margin_skin_in_game(
                &CapponiChengClearinghouseMarginSpec {
                    member_position_volatility_sigma: xp[0],
                    tail_loss_decay_alpha: xp[1],
                    member_default_probability_pi: xp[2],
                    collateral_funding_cost_lambda_c: xp[3],
                    default_waterfall_penalty_gamma_d: xp[4],
                    ccp_skin_in_the_game_share_s: xp[5],
                },
            );
            let rm = evaluate_capponi_cheng_clearinghouse_margin_skin_in_game(
                &CapponiChengClearinghouseMarginSpec {
                    member_position_volatility_sigma: xm[0],
                    tail_loss_decay_alpha: xm[1],
                    member_default_probability_pi: xm[2],
                    collateral_funding_cost_lambda_c: xm[3],
                    default_waterfall_penalty_gamma_d: xm[4],
                    ccp_skin_in_the_game_share_s: xm[5],
                },
            );
            let fd = (rp.total_clearing_social_cost - rm.total_clearing_social_cost) / (2.0 * h);
            assert!(rad.total_clearing_social_cost.d[i].abs() > 1e-9);
            assert!((rad.total_clearing_social_cost.d[i] - fd).abs() < 1e-5);
        }
    }
}

#[cfg(test)]
mod brigo_francischello_pallavicini_closeout_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn brigo_francischello_pallavicini_closeout_invariants_and_ad_parity() {
        let base = BrigoFrancischelloPallaviciniCloseoutXvaSpec {
            risk_free_mark_to_market_v0: 100.0_f64,
            counterparty_hazard_rate_lambda_c: 0.032_f64,
            institution_hazard_rate_lambda_b: 0.018_f64,
            counterparty_lgd_c: 0.60_f64,
            institution_lgd_b: 0.60_f64,
            uncollateralized_funding_spread_sf: 0.012_f64,
            maturity_years_t: 5.0_f64,
        };
        let r0 = evaluate_brigo_francischello_pallavicini_closeout_xva(&base);
        assert!(r0.replacement_closeout_valuation > 0.0);
        assert!(r0.risk_free_closeout_valuation > 0.0);
        assert!(r0.closeout_convention_xva_wedge.abs() > 1e-4);

        let x0 = [
            base.risk_free_mark_to_market_v0,
            base.counterparty_hazard_rate_lambda_c,
            base.institution_hazard_rate_lambda_b,
            base.counterparty_lgd_c,
            base.institution_lgd_b,
            base.uncollateralized_funding_spread_sf,
            base.maturity_years_t,
        ];
        let mut xd = [Dual::<7>::from_f64(0.0); 7];
        for i in 0..7 {
            xd[i] = Dual::variable(x0[i], i);
        }
        let rad = evaluate_brigo_francischello_pallavicini_closeout_xva(
            &BrigoFrancischelloPallaviciniCloseoutXvaSpec {
                risk_free_mark_to_market_v0: xd[0],
                counterparty_hazard_rate_lambda_c: xd[1],
                institution_hazard_rate_lambda_b: xd[2],
                counterparty_lgd_c: xd[3],
                institution_lgd_b: xd[4],
                uncollateralized_funding_spread_sf: xd[5],
                maturity_years_t: xd[6],
            },
        );
        let h = 1e-6;
        for i in 0..7 {
            let mut xp = x0;
            let mut xm = x0;
            xp[i] += h;
            xm[i] -= h;
            let rp = evaluate_brigo_francischello_pallavicini_closeout_xva(
                &BrigoFrancischelloPallaviciniCloseoutXvaSpec {
                    risk_free_mark_to_market_v0: xp[0],
                    counterparty_hazard_rate_lambda_c: xp[1],
                    institution_hazard_rate_lambda_b: xp[2],
                    counterparty_lgd_c: xp[3],
                    institution_lgd_b: xp[4],
                    uncollateralized_funding_spread_sf: xp[5],
                    maturity_years_t: xp[6],
                },
            );
            let rm = evaluate_brigo_francischello_pallavicini_closeout_xva(
                &BrigoFrancischelloPallaviciniCloseoutXvaSpec {
                    risk_free_mark_to_market_v0: xm[0],
                    counterparty_hazard_rate_lambda_c: xm[1],
                    institution_hazard_rate_lambda_b: xm[2],
                    counterparty_lgd_c: xm[3],
                    institution_lgd_b: xm[4],
                    uncollateralized_funding_spread_sf: xm[5],
                    maturity_years_t: xm[6],
                },
            );
            let fd =
                (rp.closeout_convention_xva_wedge - rm.closeout_convention_xva_wedge) / (2.0 * h);
            assert!(rad.closeout_convention_xva_wedge.d[i].abs() > 1e-9);
            assert!((rad.closeout_convention_xva_wedge.d[i] - fd).abs() < 1e-5);
        }
    }
}

#[cfg(test)]
mod piterbarg_lou_multicurrency_csa_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn piterbarg_lou_multicurrency_csa_invariants_and_ad_parity() {
        let base = PiterbargLouMulticurrencyCsaCtdSpec {
            collateralized_exposure_e0: 120.0_f64,
            domestic_collateral_spread_s1: 0.0015_f64,
            foreign_swapped_collateral_spread_s2: 0.0028_f64,
            collateral_spread_diff_vol_sigma: 0.0020_f64,
            switch_horizon_years_t: 3.0_f64,
            operational_switching_friction_c: 0.0004_f64,
        };
        let r0 = evaluate_piterbarg_lou_multicurrency_csa_ctd_collateral(&base);
        assert!(r0.expected_ctd_collateral_spread_bps > base.domestic_collateral_spread_s1 * 1e4);
        assert!(r0.ctd_switch_option_convexity_bps > 0.0);
        assert!(r0.multicurrency_ctd_colva > 0.0);

        let x0 = [
            base.collateralized_exposure_e0,
            base.domestic_collateral_spread_s1,
            base.foreign_swapped_collateral_spread_s2,
            base.collateral_spread_diff_vol_sigma,
            base.switch_horizon_years_t,
            base.operational_switching_friction_c,
        ];
        let mut xd = [Dual::<6>::from_f64(0.0); 6];
        for i in 0..6 {
            xd[i] = Dual::variable(x0[i], i);
        }
        let rad = evaluate_piterbarg_lou_multicurrency_csa_ctd_collateral(
            &PiterbargLouMulticurrencyCsaCtdSpec {
                collateralized_exposure_e0: xd[0],
                domestic_collateral_spread_s1: xd[1],
                foreign_swapped_collateral_spread_s2: xd[2],
                collateral_spread_diff_vol_sigma: xd[3],
                switch_horizon_years_t: xd[4],
                operational_switching_friction_c: xd[5],
            },
        );
        let h = 1e-6;
        for i in 0..6 {
            let mut xp = x0;
            let mut xm = x0;
            xp[i] += h;
            xm[i] -= h;
            let rp = evaluate_piterbarg_lou_multicurrency_csa_ctd_collateral(
                &PiterbargLouMulticurrencyCsaCtdSpec {
                    collateralized_exposure_e0: xp[0],
                    domestic_collateral_spread_s1: xp[1],
                    foreign_swapped_collateral_spread_s2: xp[2],
                    collateral_spread_diff_vol_sigma: xp[3],
                    switch_horizon_years_t: xp[4],
                    operational_switching_friction_c: xp[5],
                },
            );
            let rm = evaluate_piterbarg_lou_multicurrency_csa_ctd_collateral(
                &PiterbargLouMulticurrencyCsaCtdSpec {
                    collateralized_exposure_e0: xm[0],
                    domestic_collateral_spread_s1: xm[1],
                    foreign_swapped_collateral_spread_s2: xm[2],
                    collateral_spread_diff_vol_sigma: xm[3],
                    switch_horizon_years_t: xm[4],
                    operational_switching_friction_c: xm[5],
                },
            );
            let fd = (rp.multicurrency_ctd_colva - rm.multicurrency_ctd_colva) / (2.0 * h);
            assert!(rad.multicurrency_ctd_colva.d[i].abs() > 1e-9);
            assert!((rad.multicurrency_ctd_colva.d[i] - fd).abs() < 1e-5);
        }
    }
}

#[cfg(test)]
mod glasserman_yang_entropy_wwr_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn glasserman_yang_entropy_wwr_invariants_and_ad_parity() {
        let base = GlassermanYangEntropyBoundedWwrCvaSpec {
            baseline_expected_exposure_mu_e: 45.0_f64,
            exposure_volatility_sigma_e: 28.0_f64,
            counterparty_default_probability_pd: 0.045_f64,
            loss_given_default_lgd: 0.60_f64,
            kl_divergence_radius_eta: 0.08_f64,
        };
        let r0 = evaluate_glasserman_yang_entropy_bounded_wrong_way_cva(&base);
        assert!(r0.independent_baseline_cva > 0.0);
        assert!(r0.entropy_wwr_cva_addon > 0.0);
        assert!(r0.wwr_cva_amplification_multiplier > 1.5);

        let x0 = [
            base.baseline_expected_exposure_mu_e,
            base.exposure_volatility_sigma_e,
            base.counterparty_default_probability_pd,
            base.loss_given_default_lgd,
            base.kl_divergence_radius_eta,
        ];
        let mut xd = [Dual::<5>::from_f64(0.0); 5];
        for i in 0..5 {
            xd[i] = Dual::variable(x0[i], i);
        }
        let rad = evaluate_glasserman_yang_entropy_bounded_wrong_way_cva(
            &GlassermanYangEntropyBoundedWwrCvaSpec {
                baseline_expected_exposure_mu_e: xd[0],
                exposure_volatility_sigma_e: xd[1],
                counterparty_default_probability_pd: xd[2],
                loss_given_default_lgd: xd[3],
                kl_divergence_radius_eta: xd[4],
            },
        );
        let h = 1e-6;
        for i in 0..5 {
            let mut xp = x0;
            let mut xm = x0;
            xp[i] += h;
            xm[i] -= h;
            let rp = evaluate_glasserman_yang_entropy_bounded_wrong_way_cva(
                &GlassermanYangEntropyBoundedWwrCvaSpec {
                    baseline_expected_exposure_mu_e: xp[0],
                    exposure_volatility_sigma_e: xp[1],
                    counterparty_default_probability_pd: xp[2],
                    loss_given_default_lgd: xp[3],
                    kl_divergence_radius_eta: xp[4],
                },
            );
            let rm = evaluate_glasserman_yang_entropy_bounded_wrong_way_cva(
                &GlassermanYangEntropyBoundedWwrCvaSpec {
                    baseline_expected_exposure_mu_e: xm[0],
                    exposure_volatility_sigma_e: xm[1],
                    counterparty_default_probability_pd: xm[2],
                    loss_given_default_lgd: xm[3],
                    kl_divergence_radius_eta: xm[4],
                },
            );
            let fd = (rp.worst_case_entropy_wwr_cva - rm.worst_case_entropy_wwr_cva) / (2.0 * h);
            assert!(rad.worst_case_entropy_wwr_cva.d[i].abs() > 1e-9);
            assert!((rad.worst_case_entropy_wwr_cva.d[i] - fd).abs() < 1e-5);
        }
    }
}

#[cfg(test)]
mod bo_capponi_contagion_bcva_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn bo_capponi_contagion_bcva_invariants_and_ad_parity() {
        let base = BoCapponiContagionBilateralCvaSpec {
            portfolio_notional_exposure_n: 250.0_f64,
            counterparty_baseline_hazard_lambda_c: 0.018_f64,
            institution_baseline_hazard_lambda_i: 0.009_f64,
            reference_to_counterparty_contagion_alpha: 0.45_f64,
            portfolio_reference_hazard_lambda_ref: 0.024_f64,
            horizon_years_t: 5.0_f64,
        };
        let r0 = evaluate_bo_capponi_portfolio_contagion_bilateral_cva(&base);
        assert!(
            r0.contagion_effective_counterparty_hazard > base.counterparty_baseline_hazard_lambda_c
        );
        assert!(r0.contagion_unilateral_cva > r0.contagion_bilateral_dva);
        assert!(r0.net_bo_capponi_bilateral_cva > 0.0);

        let x0 = [
            base.portfolio_notional_exposure_n,
            base.counterparty_baseline_hazard_lambda_c,
            base.institution_baseline_hazard_lambda_i,
            base.reference_to_counterparty_contagion_alpha,
            base.portfolio_reference_hazard_lambda_ref,
            base.horizon_years_t,
        ];
        let mut xd = [Dual::<6>::from_f64(0.0); 6];
        for i in 0..6 {
            xd[i] = Dual::variable(x0[i], i);
        }
        let rad = evaluate_bo_capponi_portfolio_contagion_bilateral_cva(
            &BoCapponiContagionBilateralCvaSpec {
                portfolio_notional_exposure_n: xd[0],
                counterparty_baseline_hazard_lambda_c: xd[1],
                institution_baseline_hazard_lambda_i: xd[2],
                reference_to_counterparty_contagion_alpha: xd[3],
                portfolio_reference_hazard_lambda_ref: xd[4],
                horizon_years_t: xd[5],
            },
        );
        let h = 1e-6;
        for i in 0..6 {
            let mut xp = x0;
            let mut xm = x0;
            xp[i] += h;
            xm[i] -= h;
            let rp = evaluate_bo_capponi_portfolio_contagion_bilateral_cva(
                &BoCapponiContagionBilateralCvaSpec {
                    portfolio_notional_exposure_n: xp[0],
                    counterparty_baseline_hazard_lambda_c: xp[1],
                    institution_baseline_hazard_lambda_i: xp[2],
                    reference_to_counterparty_contagion_alpha: xp[3],
                    portfolio_reference_hazard_lambda_ref: xp[4],
                    horizon_years_t: xp[5],
                },
            );
            let rm = evaluate_bo_capponi_portfolio_contagion_bilateral_cva(
                &BoCapponiContagionBilateralCvaSpec {
                    portfolio_notional_exposure_n: xm[0],
                    counterparty_baseline_hazard_lambda_c: xm[1],
                    institution_baseline_hazard_lambda_i: xm[2],
                    reference_to_counterparty_contagion_alpha: xm[3],
                    portfolio_reference_hazard_lambda_ref: xm[4],
                    horizon_years_t: xm[5],
                },
            );
            let fd =
                (rp.net_bo_capponi_bilateral_cva - rm.net_bo_capponi_bilateral_cva) / (2.0 * h);
            assert!(rad.net_bo_capponi_bilateral_cva.d[i].abs() > 1e-9);
            assert!((rad.net_bo_capponi_bilateral_cva.d[i] - fd).abs() < 1e-5);
        }
    }
}

#[cfg(test)]
mod cont_minca_cds_network_xva_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn cont_minca_cds_network_invariants_and_ad_parity() {
        let base = ContMincaCdsNetworkClearingXvaSpec {
            gross_network_cds_notional_g: 1_200.0_f64,
            multilateral_compression_ratio_nu: 0.65_f64,
            reference_credit_shock_fraction_delta: 0.14_f64,
            dealer_liquid_collateral_buffer_b: 32.0_f64,
            network_receivables_spectral_radius_rho: 0.42_f64,
            fire_sale_deadweight_loss_alpha: 0.35_f64,
        };
        let r0 = evaluate_cont_minca_cds_network_clearing_spiral_xva(&base);
        assert!(r0.net_post_compression_cds_payable > base.dealer_liquid_collateral_buffer_b);
        assert!(r0.first_round_liquidity_shortfall > 20.0);
        assert!(r0.network_cascade_amplification_multiplier > 1.5);
        assert!(r0.systemic_network_xva_charge > 10.0);

        let x0 = [
            base.gross_network_cds_notional_g,
            base.multilateral_compression_ratio_nu,
            base.reference_credit_shock_fraction_delta,
            base.dealer_liquid_collateral_buffer_b,
            base.network_receivables_spectral_radius_rho,
            base.fire_sale_deadweight_loss_alpha,
        ];
        let mut xd = [Dual::<6>::from_f64(0.0); 6];
        for i in 0..6 {
            xd[i] = Dual::variable(x0[i], i);
        }
        let rad = evaluate_cont_minca_cds_network_clearing_spiral_xva(
            &ContMincaCdsNetworkClearingXvaSpec {
                gross_network_cds_notional_g: xd[0],
                multilateral_compression_ratio_nu: xd[1],
                reference_credit_shock_fraction_delta: xd[2],
                dealer_liquid_collateral_buffer_b: xd[3],
                network_receivables_spectral_radius_rho: xd[4],
                fire_sale_deadweight_loss_alpha: xd[5],
            },
        );
        let h = 1e-7;
        for i in 0..6 {
            let mut xp = x0;
            let mut xm = x0;
            xp[i] += h;
            xm[i] -= h;
            let rp = evaluate_cont_minca_cds_network_clearing_spiral_xva(
                &ContMincaCdsNetworkClearingXvaSpec {
                    gross_network_cds_notional_g: xp[0],
                    multilateral_compression_ratio_nu: xp[1],
                    reference_credit_shock_fraction_delta: xp[2],
                    dealer_liquid_collateral_buffer_b: xp[3],
                    network_receivables_spectral_radius_rho: xp[4],
                    fire_sale_deadweight_loss_alpha: xp[5],
                },
            );
            let rm = evaluate_cont_minca_cds_network_clearing_spiral_xva(
                &ContMincaCdsNetworkClearingXvaSpec {
                    gross_network_cds_notional_g: xm[0],
                    multilateral_compression_ratio_nu: xm[1],
                    reference_credit_shock_fraction_delta: xm[2],
                    dealer_liquid_collateral_buffer_b: xm[3],
                    network_receivables_spectral_radius_rho: xm[4],
                    fire_sale_deadweight_loss_alpha: xm[5],
                },
            );
            let fd = (rp.systemic_network_xva_charge - rm.systemic_network_xva_charge) / (2.0 * h);
            assert!(rad.systemic_network_xva_charge.d[i].abs() > 1e-9);
            assert!((rad.systemic_network_xva_charge.d[i] - fd).abs() < 1e-4);
        }
    }
}

#[cfg(test)]
mod crepey_sabbagh_song_capital_xva_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn css_capital_funding_xva_invariants_and_ad_parity() {
        let base = CrepeySabbaghSongCapitalFundingXvaSpec {
            uncollateralized_funding_need_m: 120.0_f64,
            economic_capital_at_risk_ec: 45.0_f64,
            capital_fungibility_fraction_phi: 0.75_f64,
            unsecured_funding_spread_lambda_f: 0.0145_f64,
            shareholder_hurdle_rate_h: 0.105_f64,
            maturity_years_t: 5.0_f64,
        };
        let r0 = evaluate_crepey_sabbagh_song_capital_funding_kva_fva_overlap(&base);
        assert!(r0.capital_fungibility_fva_deduction > 0.0);
        assert!(r0.capital_adjusted_fva < r0.naive_unadjusted_fva);
        assert!(r0.total_crepey_sabbagh_song_fva_kva > r0.anticipated_bsde_kva);

        let x0 = [
            base.uncollateralized_funding_need_m,
            base.economic_capital_at_risk_ec,
            base.capital_fungibility_fraction_phi,
            base.unsecured_funding_spread_lambda_f,
            base.shareholder_hurdle_rate_h,
            base.maturity_years_t,
        ];
        let mut xd = [Dual::<6>::from_f64(0.0); 6];
        for i in 0..6 {
            xd[i] = Dual::variable(x0[i], i);
        }
        let rad = evaluate_crepey_sabbagh_song_capital_funding_kva_fva_overlap(
            &CrepeySabbaghSongCapitalFundingXvaSpec {
                uncollateralized_funding_need_m: xd[0],
                economic_capital_at_risk_ec: xd[1],
                capital_fungibility_fraction_phi: xd[2],
                unsecured_funding_spread_lambda_f: xd[3],
                shareholder_hurdle_rate_h: xd[4],
                maturity_years_t: xd[5],
            },
        );
        for i in 0..6 {
            let h = (x0[i].abs() * 1e-6).max(1e-13);
            let mut xp = x0;
            let mut xm = x0;
            xp[i] += h;
            xm[i] -= h;
            let rp = evaluate_crepey_sabbagh_song_capital_funding_kva_fva_overlap(
                &CrepeySabbaghSongCapitalFundingXvaSpec {
                    uncollateralized_funding_need_m: xp[0],
                    economic_capital_at_risk_ec: xp[1],
                    capital_fungibility_fraction_phi: xp[2],
                    unsecured_funding_spread_lambda_f: xp[3],
                    shareholder_hurdle_rate_h: xp[4],
                    maturity_years_t: xp[5],
                },
            );
            let rm = evaluate_crepey_sabbagh_song_capital_funding_kva_fva_overlap(
                &CrepeySabbaghSongCapitalFundingXvaSpec {
                    uncollateralized_funding_need_m: xm[0],
                    economic_capital_at_risk_ec: xm[1],
                    capital_fungibility_fraction_phi: xm[2],
                    unsecured_funding_spread_lambda_f: xm[3],
                    shareholder_hurdle_rate_h: xm[4],
                    maturity_years_t: xm[5],
                },
            );
            let fd = (rp.total_crepey_sabbagh_song_fva_kva - rm.total_crepey_sabbagh_song_fva_kva)
                / (2.0 * h);
            assert!(rad.total_crepey_sabbagh_song_fva_kva.d[i].abs() > 1e-9);
            assert!((rad.total_crepey_sabbagh_song_fva_kva.d[i] - fd).abs() < 1e-4);
        }
    }
}

#[cfg(test)]
mod johannes_sundaresan_collateral_swap_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn johannes_sundaresan_collateral_swap_invariants_and_ad_parity() {
        let base = JohannesSundaresanCostlyCollateralSwapBasisConfig {
            treasury_risk_free_rate: 0.038,
            collateral_opportunity_cost_spread: 0.0032,
            uncollateralized_bilateral_default_spread: 0.0018,
            swap_rate_volatility: 0.0095,
            collateral_swap_correlation: 0.42,
        };
        let r0 = evaluate_johannes_sundaresan_costly_collateral_swap_basis(&base);
        // Under costly collateralization (delta_c > 0), collateralized swap rate exceeds Treasury rate
        assert!(r0.ten_year_collateralized_swap_rate > base.treasury_risk_free_rate);
        assert!(r0.ten_year_collateral_swap_spread_bps > 30.0);
        assert!(r0.csa_vs_uncollateralized_basis_bps > 0.0);

        let inputs = [
            base.treasury_risk_free_rate,
            base.collateral_opportunity_cost_spread,
            base.uncollateralized_bilateral_default_spread,
            base.swap_rate_volatility,
            base.collateral_swap_correlation,
        ];
        let rad = evaluate_johannes_sundaresan_costly_collateral_swap_basis(
            &JohannesSundaresanCostlyCollateralSwapBasisConfig {
                treasury_risk_free_rate: Dual::<5>::variable(inputs[0], 0),
                collateral_opportunity_cost_spread: Dual::<5>::variable(inputs[1], 1),
                uncollateralized_bilateral_default_spread: Dual::<5>::variable(inputs[2], 2),
                swap_rate_volatility: Dual::<5>::variable(inputs[3], 3),
                collateral_swap_correlation: Dual::<5>::variable(inputs[4], 4),
            },
        );
        let eps = 1e-6;
        for j in 0..5 {
            let mut p = inputs;
            let mut m = inputs;
            p[j] += eps;
            m[j] -= eps;
            let rp = evaluate_johannes_sundaresan_costly_collateral_swap_basis(
                &JohannesSundaresanCostlyCollateralSwapBasisConfig {
                    treasury_risk_free_rate: p[0],
                    collateral_opportunity_cost_spread: p[1],
                    uncollateralized_bilateral_default_spread: p[2],
                    swap_rate_volatility: p[3],
                    collateral_swap_correlation: p[4],
                },
            );
            let rm = evaluate_johannes_sundaresan_costly_collateral_swap_basis(
                &JohannesSundaresanCostlyCollateralSwapBasisConfig {
                    treasury_risk_free_rate: m[0],
                    collateral_opportunity_cost_spread: m[1],
                    uncollateralized_bilateral_default_spread: m[2],
                    swap_rate_volatility: m[3],
                    collateral_swap_correlation: m[4],
                },
            );
            let obj_p = 10000.0 * rp.ten_year_collateralized_swap_rate
                + rp.ten_year_collateral_swap_spread_bps
                + rp.csa_vs_uncollateralized_basis_bps;
            let obj_m = 10000.0 * rm.ten_year_collateralized_swap_rate
                + rm.ten_year_collateral_swap_spread_bps
                + rm.csa_vs_uncollateralized_basis_bps;
            let ad_obj = Dual::<5>::from_f64(10000.0) * rad.ten_year_collateralized_swap_rate
                + rad.ten_year_collateral_swap_spread_bps
                + rad.csa_vs_uncollateralized_basis_bps;
            let fd = (obj_p - obj_m) / (2.0 * eps);
            assert!(ad_obj.d[j].abs() > 1e-9);
            assert!((ad_obj.d[j] - fd).abs() < 1e-4);
        }
    }
}

#[cfg(test)]
mod biais_heider_hoerova_margin_xva_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn biais_heider_hoerova_invariants_and_ad_parity() {
        let base = BiaisHeiderHoerovaMarginIncentiveXvaConfig {
            moral_hazard_private_benefit: 1.8,
            risk_prevention_probability_gain: 0.12,
            default_state_derivative_exposure: 28.0,
            segregated_margin_opportunity_cost: 0.035,
            counterparty_pledgeable_assets: 50.0,
        };
        let r0 = evaluate_biais_heider_hoerova_margin_incentive_xva(&base);
        assert!(r0.incentive_compatible_margin_threshold > 15.0);
        assert!(r0.unmargined_moral_hazard_cva_loss > r0.incentive_compatible_mva_cost);
        assert!(r0.margin_risk_prevention_net_surplus > 0.0);

        let inputs = [
            base.moral_hazard_private_benefit,
            base.risk_prevention_probability_gain,
            base.default_state_derivative_exposure,
            base.segregated_margin_opportunity_cost,
            base.counterparty_pledgeable_assets,
        ];
        let rad = evaluate_biais_heider_hoerova_margin_incentive_xva(
            &BiaisHeiderHoerovaMarginIncentiveXvaConfig {
                moral_hazard_private_benefit: Dual::<5>::variable(inputs[0], 0),
                risk_prevention_probability_gain: Dual::<5>::variable(inputs[1], 1),
                default_state_derivative_exposure: Dual::<5>::variable(inputs[2], 2),
                segregated_margin_opportunity_cost: Dual::<5>::variable(inputs[3], 3),
                counterparty_pledgeable_assets: Dual::<5>::variable(inputs[4], 4),
            },
        );
        let ad_obj =
            rad.incentive_compatible_margin_threshold + rad.margin_risk_prevention_net_surplus;
        let eps = 1e-6;
        for j in 0..5 {
            let mut p = inputs;
            let mut m = inputs;
            p[j] += eps;
            m[j] -= eps;
            let rp = evaluate_biais_heider_hoerova_margin_incentive_xva(
                &BiaisHeiderHoerovaMarginIncentiveXvaConfig {
                    moral_hazard_private_benefit: p[0],
                    risk_prevention_probability_gain: p[1],
                    default_state_derivative_exposure: p[2],
                    segregated_margin_opportunity_cost: p[3],
                    counterparty_pledgeable_assets: p[4],
                },
            );
            let rm = evaluate_biais_heider_hoerova_margin_incentive_xva(
                &BiaisHeiderHoerovaMarginIncentiveXvaConfig {
                    moral_hazard_private_benefit: m[0],
                    risk_prevention_probability_gain: m[1],
                    default_state_derivative_exposure: m[2],
                    segregated_margin_opportunity_cost: m[3],
                    counterparty_pledgeable_assets: m[4],
                },
            );
            let obj_p =
                rp.incentive_compatible_margin_threshold + rp.margin_risk_prevention_net_surplus;
            let obj_m =
                rm.incentive_compatible_margin_threshold + rm.margin_risk_prevention_net_surplus;
            let fd = (obj_p - obj_m) / (2.0 * eps);
            assert!(ad_obj.d[j].abs() > 1e-9);
            assert!((ad_obj.d[j] - fd).abs() < 1e-4);
        }
    }
}

#[cfg(test)]
mod arora_gandhi_longstaff_dealer_cds_xva_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn arora_gandhi_longstaff_invariants_and_ad_parity() {
        let cfg = AroraGandhiLongstaffDealerCdsXvaConfig::default();
        let rep = evaluate_arora_gandhi_longstaff_dealer_counterparty_cds_xva(&cfg);
        assert!(rep.uncollateralized_cva_discount_bps > rep.collateralized_cva_discount_bps);
        assert!(rep.collateralized_cva_discount_bps > 0.0);
        assert!(rep.transacted_cds_spread_bps < cfg.reference_risk_free_cds_spread_bps);
        assert!(rep.csa_mitigation_savings_bps > 0.0);
        assert!(rep.regime_transacted_spreads_bps[3] > rep.regime_transacted_spreads_bps[0]);

        let inputs = [
            cfg.reference_risk_free_cds_spread_bps,
            cfg.dealer_credit_spread_bps,
            cfg.csa_collateralization_fraction,
            cfg.dealer_reference_wwr_correlation,
            cfg.margin_period_of_risk_years,
        ];
        let dual_cfg = AroraGandhiLongstaffDealerCdsXvaConfig {
            reference_risk_free_cds_spread_bps: Dual::<5>::variable(inputs[0], 0),
            dealer_credit_spread_bps: Dual::<5>::variable(inputs[1], 1),
            csa_collateralization_fraction: Dual::<5>::variable(inputs[2], 2),
            dealer_reference_wwr_correlation: Dual::<5>::variable(inputs[3], 3),
            margin_period_of_risk_years: Dual::<5>::variable(inputs[4], 4),
        };
        let ad_rep = evaluate_arora_gandhi_longstaff_dealer_counterparty_cds_xva(&dual_cfg);
        let ad_obj = ad_rep.transacted_cds_spread_bps
            + Dual::from_f64(2.0) * ad_rep.collateralized_cva_discount_bps
            + ad_rep.uncollateralized_cva_discount_bps
            + ad_rep.dealer_spread_passthrough_per_100bps;

        for j in 0..5 {
            let eps = (inputs[j].abs() * 1e-6).max(1e-12);
            let mut p = inputs;
            let mut m = inputs;
            p[j] += eps;
            m[j] -= eps;
            let rp = evaluate_arora_gandhi_longstaff_dealer_counterparty_cds_xva(
                &AroraGandhiLongstaffDealerCdsXvaConfig {
                    reference_risk_free_cds_spread_bps: p[0],
                    dealer_credit_spread_bps: p[1],
                    csa_collateralization_fraction: p[2],
                    dealer_reference_wwr_correlation: p[3],
                    margin_period_of_risk_years: p[4],
                },
            );
            let rm = evaluate_arora_gandhi_longstaff_dealer_counterparty_cds_xva(
                &AroraGandhiLongstaffDealerCdsXvaConfig {
                    reference_risk_free_cds_spread_bps: m[0],
                    dealer_credit_spread_bps: m[1],
                    csa_collateralization_fraction: m[2],
                    dealer_reference_wwr_correlation: m[3],
                    margin_period_of_risk_years: m[4],
                },
            );
            let fp = rp.transacted_cds_spread_bps
                + 2.0 * rp.collateralized_cva_discount_bps
                + rp.uncollateralized_cva_discount_bps
                + rp.dealer_spread_passthrough_per_100bps;
            let fm = rm.transacted_cds_spread_bps
                + 2.0 * rm.collateralized_cva_discount_bps
                + rm.uncollateralized_cva_discount_bps
                + rm.dealer_spread_passthrough_per_100bps;
            let fd = (fp - fm) / (2.0 * eps);
            assert!(ad_obj.d[j].abs() > 1e-9);
            assert!((ad_obj.d[j] - fd).abs() <= 1e-5 * fd.abs().max(1.0));
        }
    }
}

#[cfg(test)]
mod brigo_chourdakis_cds_vol_wwr_cva_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn brigo_chourdakis_invariants_and_ad_parity() {
        let cfg = BrigoChourdakisCdsVolWwrCvaConfig::default();
        let rep = evaluate_brigo_chourdakis_cds_spread_vol_wwr_cva(&cfg);
        assert!(rep.independent_zero_vol_cva_bps > 0.0);
        assert!(rep.independent_stochastic_vol_cva_bps > rep.independent_zero_vol_cva_bps);
        assert!(rep.wrong_way_stochastic_vol_cva_bps > rep.independent_stochastic_vol_cva_bps);
        assert!(rep.wrong_way_amplification_multiplier > 1.5);
        assert!(rep.correlation_profile_cva_bps[3] > rep.correlation_profile_cva_bps[0]);

        let inputs = [
            cfg.reference_initial_hazard_rate,
            cfg.counterparty_initial_hazard_rate,
            cfg.reference_spread_volatility,
            cfg.survival_copula_correlation,
            cfg.counterparty_loss_given_default,
        ];
        let dual_cfg = BrigoChourdakisCdsVolWwrCvaConfig {
            reference_initial_hazard_rate: Dual::<5>::variable(inputs[0], 0),
            counterparty_initial_hazard_rate: Dual::<5>::variable(inputs[1], 1),
            reference_spread_volatility: Dual::<5>::variable(inputs[2], 2),
            survival_copula_correlation: Dual::<5>::variable(inputs[3], 3),
            counterparty_loss_given_default: Dual::<5>::variable(inputs[4], 4),
        };
        let ad_rep = evaluate_brigo_chourdakis_cds_spread_vol_wwr_cva(&dual_cfg);
        let ad_obj = ad_rep.wrong_way_stochastic_vol_cva_bps
            + ad_rep.independent_stochastic_vol_cva_bps
            + ad_rep.conditional_default_spread_widening_bps;

        for j in 0..5 {
            let eps = (inputs[j].abs() * 1e-6).max(1e-12);
            let mut p = inputs;
            let mut m = inputs;
            p[j] += eps;
            m[j] -= eps;
            let rp = evaluate_brigo_chourdakis_cds_spread_vol_wwr_cva(
                &BrigoChourdakisCdsVolWwrCvaConfig {
                    reference_initial_hazard_rate: p[0],
                    counterparty_initial_hazard_rate: p[1],
                    reference_spread_volatility: p[2],
                    survival_copula_correlation: p[3],
                    counterparty_loss_given_default: p[4],
                },
            );
            let rm = evaluate_brigo_chourdakis_cds_spread_vol_wwr_cva(
                &BrigoChourdakisCdsVolWwrCvaConfig {
                    reference_initial_hazard_rate: m[0],
                    counterparty_initial_hazard_rate: m[1],
                    reference_spread_volatility: m[2],
                    survival_copula_correlation: m[3],
                    counterparty_loss_given_default: m[4],
                },
            );
            let fp = rp.wrong_way_stochastic_vol_cva_bps
                + rp.independent_stochastic_vol_cva_bps
                + rp.conditional_default_spread_widening_bps;
            let fm = rm.wrong_way_stochastic_vol_cva_bps
                + rm.independent_stochastic_vol_cva_bps
                + rm.conditional_default_spread_widening_bps;
            let fd = (fp - fm) / (2.0 * eps);
            assert!(ad_obj.d[j].abs() > 1e-9);
            assert!((ad_obj.d[j] - fd).abs() <= 1e-5 * fd.abs().max(1.0));
        }
    }
}

#[cfg(test)]
mod pallavicini_perini_brigo_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn pallavicini_perini_brigo_invariants_and_ad_parity() {
        let cfg = PallaviciniPeriniBrigoFundingConfig {
            collateralization_fraction: 0.65,
            csa_remuneration_spread: 0.0012,
            treasury_borrowing_spread: 0.0085,
            counterparty_credit_spread: 0.0140,
            rehypothecation_fraction: 0.80,
        };
        let rep = evaluate_pallavicini_perini_brigo_nonlinear_funding_collateral_xva(&cfg);
        assert!(rep.collateral_servicing_lva_bps > 0.0);
        assert!(rep.uncollateralized_funding_cost_bps > 0.0);
        assert!(rep.residual_closeout_cva_bps > 0.0);
        assert!(
            rep.funding_mitigation_efficiency > 0.40 && rep.funding_mitigation_efficiency < 1.0
        );
        assert!(rep.collateralization_sweep_xva_bps[0] > rep.collateralization_sweep_xva_bps[1]);
        assert!(rep.collateralization_sweep_xva_bps[1] > rep.collateralization_sweep_xva_bps[2]);
        assert!(rep.collateralization_sweep_xva_bps[2] > rep.collateralization_sweep_xva_bps[3]);

        let base = [
            cfg.collateralization_fraction,
            cfg.csa_remuneration_spread,
            cfg.treasury_borrowing_spread,
            cfg.counterparty_credit_spread,
            cfg.rehypothecation_fraction,
        ];
        let mut dual_in = [Dual::<5>::from_f64(0.0); 5];
        for i in 0..5 {
            let mut d = [0.0; 5];
            d[i] = 1.0;
            dual_in[i] = Dual { val: base[i], d };
        }
        let d_rep = evaluate_pallavicini_perini_brigo_nonlinear_funding_collateral_xva(
            &PallaviciniPeriniBrigoFundingConfig {
                collateralization_fraction: dual_in[0],
                csa_remuneration_spread: dual_in[1],
                treasury_borrowing_spread: dual_in[2],
                counterparty_credit_spread: dual_in[3],
                rehypothecation_fraction: dual_in[4],
            },
        );
        let ad_obj = d_rep.collateral_servicing_lva_bps * Dual::from_f64(0.20)
            + d_rep.uncollateralized_funding_cost_bps * Dual::from_f64(0.15)
            + d_rep.residual_closeout_cva_bps * Dual::from_f64(0.12)
            + d_rep.total_nonlinear_xva_bps * Dual::from_f64(0.10)
            + d_rep.funding_mitigation_efficiency * Dual::from_f64(3.0);

        let h = 1e-6;
        for j in 0..5 {
            let mut p = base;
            let mut m = base;
            p[j] += h;
            m[j] -= h;
            let rp = evaluate_pallavicini_perini_brigo_nonlinear_funding_collateral_xva(
                &PallaviciniPeriniBrigoFundingConfig {
                    collateralization_fraction: p[0],
                    csa_remuneration_spread: p[1],
                    treasury_borrowing_spread: p[2],
                    counterparty_credit_spread: p[3],
                    rehypothecation_fraction: p[4],
                },
            );
            let rm = evaluate_pallavicini_perini_brigo_nonlinear_funding_collateral_xva(
                &PallaviciniPeriniBrigoFundingConfig {
                    collateralization_fraction: m[0],
                    csa_remuneration_spread: m[1],
                    treasury_borrowing_spread: m[2],
                    counterparty_credit_spread: m[3],
                    rehypothecation_fraction: m[4],
                },
            );
            let fp = rp.collateral_servicing_lva_bps * 0.20
                + rp.uncollateralized_funding_cost_bps * 0.15
                + rp.residual_closeout_cva_bps * 0.12
                + rp.total_nonlinear_xva_bps * 0.10
                + rp.funding_mitigation_efficiency * 3.0;
            let fm = rm.collateral_servicing_lva_bps * 0.20
                + rm.uncollateralized_funding_cost_bps * 0.15
                + rm.residual_closeout_cva_bps * 0.12
                + rm.total_nonlinear_xva_bps * 0.10
                + rm.funding_mitigation_efficiency * 3.0;
            let fd = (fp - fm) / (2.0 * h);
            assert!((ad_obj.d[j] - fd).abs() <= 1e-5 * fd.abs().max(1.0));
            assert!(ad_obj.d[j].abs() > 1e-9);
        }
    }
}

#[cfg(test)]
mod fujii_takahashi_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn fujii_takahashi_invariants_and_ad_parity() {
        let cfg = FujiiTakahashiAsymmetricCollateralXvaConfig {
            counterparty_posting_ratio: 0.45,
            institution_posting_ratio: 0.85,
            foreign_collateral_basis_spread: 0.0028,
            counterparty_hazard_rate: 0.022,
            institution_hazard_rate: 0.012,
        };
        let rep = evaluate_fujii_takahashi_asymmetric_collateral_cva(&cfg);
        assert!(rep.asymmetric_cva_bps > rep.asymmetric_dva_bps);
        assert!(rep.asymmetric_dva_bps > 0.0);
        assert!(rep.total_asymmetric_xva_bps > 10.0);
        assert!(
            rep.counterparty_posting_sweep_xva_bps[0] > rep.counterparty_posting_sweep_xva_bps[1]
        );
        assert!(
            rep.counterparty_posting_sweep_xva_bps[1] > rep.counterparty_posting_sweep_xva_bps[2]
        );
        assert!(
            rep.counterparty_posting_sweep_xva_bps[2] > rep.counterparty_posting_sweep_xva_bps[3]
        );

        let base = [
            cfg.counterparty_posting_ratio,
            cfg.institution_posting_ratio,
            cfg.foreign_collateral_basis_spread,
            cfg.counterparty_hazard_rate,
            cfg.institution_hazard_rate,
        ];
        let mut dual_in = [Dual::<5>::from_f64(0.0); 5];
        for i in 0..5 {
            let mut d = [0.0; 5];
            d[i] = 1.0;
            dual_in[i] = Dual { val: base[i], d };
        }
        let d_rep = evaluate_fujii_takahashi_asymmetric_collateral_cva(
            &FujiiTakahashiAsymmetricCollateralXvaConfig {
                counterparty_posting_ratio: dual_in[0],
                institution_posting_ratio: dual_in[1],
                foreign_collateral_basis_spread: dual_in[2],
                counterparty_hazard_rate: dual_in[3],
                institution_hazard_rate: dual_in[4],
            },
        );
        let ad_obj = d_rep.asymmetric_cva_bps * Dual::from_f64(0.15)
            + d_rep.asymmetric_dva_bps * Dual::from_f64(0.25)
            + d_rep.asymmetric_csa_basis_adjustment_bps * Dual::from_f64(0.30)
            + d_rep.total_asymmetric_xva_bps * Dual::from_f64(0.10);

        let h = 1e-6;
        for j in 0..5 {
            let mut p = base;
            let mut m = base;
            p[j] += h;
            m[j] -= h;
            let rp = evaluate_fujii_takahashi_asymmetric_collateral_cva(
                &FujiiTakahashiAsymmetricCollateralXvaConfig {
                    counterparty_posting_ratio: p[0],
                    institution_posting_ratio: p[1],
                    foreign_collateral_basis_spread: p[2],
                    counterparty_hazard_rate: p[3],
                    institution_hazard_rate: p[4],
                },
            );
            let rm = evaluate_fujii_takahashi_asymmetric_collateral_cva(
                &FujiiTakahashiAsymmetricCollateralXvaConfig {
                    counterparty_posting_ratio: m[0],
                    institution_posting_ratio: m[1],
                    foreign_collateral_basis_spread: m[2],
                    counterparty_hazard_rate: m[3],
                    institution_hazard_rate: m[4],
                },
            );
            let fp = rp.asymmetric_cva_bps * 0.15
                + rp.asymmetric_dva_bps * 0.25
                + rp.asymmetric_csa_basis_adjustment_bps * 0.30
                + rp.total_asymmetric_xva_bps * 0.10;
            let fm = rm.asymmetric_cva_bps * 0.15
                + rm.asymmetric_dva_bps * 0.25
                + rm.asymmetric_csa_basis_adjustment_bps * 0.30
                + rm.total_asymmetric_xva_bps * 0.10;
            let fd = (fp - fm) / (2.0 * h);
            assert!((ad_obj.d[j] - fd).abs() <= 1e-5 * fd.abs().max(1.0));
            assert!(ad_obj.d[j].abs() > 1e-9);
        }
    }
}

#[cfg(test)]
mod el_karoui_peng_quenez_bsde_xva_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn el_karoui_peng_quenez_bsde_xva_invariants_and_ad() {
        let base = [0.048_f64, 0.032, -0.65, 0.22, 0.28];
        let cfg = ElKarouiPengQuenezNonlinearBsdeFundingConfig {
            uncollateralized_borrowing_rate: base[0],
            lending_placement_rate: base[1],
            net_cash_account_balance: base[2],
            hedging_portfolio_volatility_z: base[3],
            ambiguity_aversion_kappa: base[4],
        };
        let r0 = evaluate_el_karoui_peng_quenez_asymmetric_rate_bsde_xva(&cfg);
        assert!(r0.asymmetric_funding_driver_bps > 0.0);
        assert!(r0.comparison_theorem_upper_price_wedge_bps > 0.0);

        let higher_rb = evaluate_el_karoui_peng_quenez_asymmetric_rate_bsde_xva(
            &ElKarouiPengQuenezNonlinearBsdeFundingConfig {
                uncollateralized_borrowing_rate: 0.065,
                ..cfg
            },
        );
        assert!(higher_rb.nonlinear_bsde_total_xva_bps > r0.nonlinear_bsde_total_xva_bps);

        let dual_cfg = ElKarouiPengQuenezNonlinearBsdeFundingConfig {
            uncollateralized_borrowing_rate: Dual::<5>::variable(base[0], 0),
            lending_placement_rate: Dual::<5>::variable(base[1], 1),
            net_cash_account_balance: Dual::<5>::variable(base[2], 2),
            hedging_portfolio_volatility_z: Dual::<5>::variable(base[3], 3),
            ambiguity_aversion_kappa: Dual::<5>::variable(base[4], 4),
        };
        let rd = evaluate_el_karoui_peng_quenez_asymmetric_rate_bsde_xva(&dual_cfg);
        let y = rd.asymmetric_funding_driver_bps
            + rd.ambiguity_volatility_penalty_bps
            + rd.comparison_theorem_upper_price_wedge_bps
            + rd.nonlinear_bsde_total_xva_bps;
        let h = 1e-6;
        for j in 0..5 {
            let mut bp = base;
            let mut bm = base;
            bp[j] += h;
            bm[j] -= h;
            let rp = evaluate_el_karoui_peng_quenez_asymmetric_rate_bsde_xva(
                &ElKarouiPengQuenezNonlinearBsdeFundingConfig {
                    uncollateralized_borrowing_rate: bp[0],
                    lending_placement_rate: bp[1],
                    net_cash_account_balance: bp[2],
                    hedging_portfolio_volatility_z: bp[3],
                    ambiguity_aversion_kappa: bp[4],
                },
            );
            let rm = evaluate_el_karoui_peng_quenez_asymmetric_rate_bsde_xva(
                &ElKarouiPengQuenezNonlinearBsdeFundingConfig {
                    uncollateralized_borrowing_rate: bm[0],
                    lending_placement_rate: bm[1],
                    net_cash_account_balance: bm[2],
                    hedging_portfolio_volatility_z: bm[3],
                    ambiguity_aversion_kappa: bm[4],
                },
            );
            let fp = rp.asymmetric_funding_driver_bps
                + rp.ambiguity_volatility_penalty_bps
                + rp.comparison_theorem_upper_price_wedge_bps
                + rp.nonlinear_bsde_total_xva_bps;
            let fm = rm.asymmetric_funding_driver_bps
                + rm.ambiguity_volatility_penalty_bps
                + rm.comparison_theorem_upper_price_wedge_bps
                + rm.nonlinear_bsde_total_xva_bps;
            let fd = (fp - fm) / (2.0 * h);
            assert!(y.d[j].abs() > 1e-5);
            assert!((y.d[j] - fd).abs() < 1e-3);
        }
    }
}

#[cfg(test)]
mod cesari_aquilina_filipovic_american_cva_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn cesari_aquilina_filipovic_american_cva_invariants_and_ad() {
        let base = [0.35_f64, 0.28, 0.50, 0.024, 0.40];
        let cfg = CesariAquilinaFilipovicAmericanCvaConfig {
            current_mark_to_market: base[0],
            netting_set_exposure_volatility: base[1],
            csa_margin_threshold: base[2],
            counterparty_hazard_rate: base[3],
            break_clause_exercise_intensity: base[4],
        };
        let r0 = evaluate_cesari_aquilina_filipovic_american_monte_carlo_cva(&cfg);
        assert!(r0.expected_positive_exposure > 0.0);
        assert!(r0.potential_future_exposure_975 > r0.expected_positive_exposure);
        assert!(r0.break_clause_mitigated_cva_bps > 0.0);

        let stronger_break = evaluate_cesari_aquilina_filipovic_american_monte_carlo_cva(
            &CesariAquilinaFilipovicAmericanCvaConfig {
                break_clause_exercise_intensity: 0.95,
                ..cfg
            },
        );
        assert!(stronger_break.break_clause_mitigated_cva_bps < r0.break_clause_mitigated_cva_bps);

        let dual_cfg = CesariAquilinaFilipovicAmericanCvaConfig {
            current_mark_to_market: Dual::<5>::variable(base[0], 0),
            netting_set_exposure_volatility: Dual::<5>::variable(base[1], 1),
            csa_margin_threshold: Dual::<5>::variable(base[2], 2),
            counterparty_hazard_rate: Dual::<5>::variable(base[3], 3),
            break_clause_exercise_intensity: Dual::<5>::variable(base[4], 4),
        };
        let rd = evaluate_cesari_aquilina_filipovic_american_monte_carlo_cva(&dual_cfg);
        let y = rd.expected_positive_exposure
            + rd.potential_future_exposure_975
            + rd.break_clause_mitigated_cva_bps * Dual::<5>::from_f64(0.01)
            + rd.peak_to_expected_exposure_ratio;
        let h = 1e-6;
        for j in 0..5 {
            let mut bp = base;
            let mut bm = base;
            bp[j] += h;
            bm[j] -= h;
            let rp = evaluate_cesari_aquilina_filipovic_american_monte_carlo_cva(
                &CesariAquilinaFilipovicAmericanCvaConfig {
                    current_mark_to_market: bp[0],
                    netting_set_exposure_volatility: bp[1],
                    csa_margin_threshold: bp[2],
                    counterparty_hazard_rate: bp[3],
                    break_clause_exercise_intensity: bp[4],
                },
            );
            let rm = evaluate_cesari_aquilina_filipovic_american_monte_carlo_cva(
                &CesariAquilinaFilipovicAmericanCvaConfig {
                    current_mark_to_market: bm[0],
                    netting_set_exposure_volatility: bm[1],
                    csa_margin_threshold: bm[2],
                    counterparty_hazard_rate: bm[3],
                    break_clause_exercise_intensity: bm[4],
                },
            );
            let fp = rp.expected_positive_exposure
                + rp.potential_future_exposure_975
                + rp.break_clause_mitigated_cva_bps * 0.01
                + rp.peak_to_expected_exposure_ratio;
            let fm = rm.expected_positive_exposure
                + rm.potential_future_exposure_975
                + rm.break_clause_mitigated_cva_bps * 0.01
                + rm.peak_to_expected_exposure_ratio;
            let fd = (fp - fm) / (2.0 * h);
            assert!(y.d[j].abs() > 1e-6);
            assert!((y.d[j] - fd).abs() < 1e-5);
        }
    }
}

#[cfg(test)]
mod cherubini_contingent_cds_cva_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn cherubini_contingent_cds_cva_invariants_and_ad() {
        let base = [0.045_f64, 0.88, 0.42, 0.60, 12.0];
        let cfg = CherubiniContingentCdsCopulaCvaConfig {
            underlying_swaption_value: base[0],
            counterparty_survival_prob: base[1],
            credit_exposure_copula_dependence: base[2],
            counterparty_lgd: base[3],
            ccds_seller_basis_bps: base[4],
        };
        let r0 = evaluate_cherubini_contingent_cds_copula_cva_replication(&cfg);
        assert!(r0.comonotonic_upper_cva_bps > r0.independence_cva_bps);
        assert!(r0.copula_ccds_fair_premium_bps > r0.independence_cva_bps);

        let higher_wwr = evaluate_cherubini_contingent_cds_copula_cva_replication(
            &CherubiniContingentCdsCopulaCvaConfig {
                credit_exposure_copula_dependence: 0.78,
                ..cfg
            },
        );
        assert!(higher_wwr.copula_ccds_fair_premium_bps > r0.copula_ccds_fair_premium_bps);

        let dual_cfg = CherubiniContingentCdsCopulaCvaConfig {
            underlying_swaption_value: Dual::<5>::variable(base[0], 0),
            counterparty_survival_prob: Dual::<5>::variable(base[1], 1),
            credit_exposure_copula_dependence: Dual::<5>::variable(base[2], 2),
            counterparty_lgd: Dual::<5>::variable(base[3], 3),
            ccds_seller_basis_bps: Dual::<5>::variable(base[4], 4),
        };
        let rd = evaluate_cherubini_contingent_cds_copula_cva_replication(&dual_cfg);
        let y = rd.independence_cva_bps
            + rd.comonotonic_upper_cva_bps
            + rd.copula_ccds_fair_premium_bps
            + rd.residual_ccds_basis_slippage_bps;
        let h = 1e-6;
        for j in 0..5 {
            let mut bp = base;
            let mut bm = base;
            bp[j] += h;
            bm[j] -= h;
            let rp = evaluate_cherubini_contingent_cds_copula_cva_replication(
                &CherubiniContingentCdsCopulaCvaConfig {
                    underlying_swaption_value: bp[0],
                    counterparty_survival_prob: bp[1],
                    credit_exposure_copula_dependence: bp[2],
                    counterparty_lgd: bp[3],
                    ccds_seller_basis_bps: bp[4],
                },
            );
            let rm = evaluate_cherubini_contingent_cds_copula_cva_replication(
                &CherubiniContingentCdsCopulaCvaConfig {
                    underlying_swaption_value: bm[0],
                    counterparty_survival_prob: bm[1],
                    credit_exposure_copula_dependence: bm[2],
                    counterparty_lgd: bm[3],
                    ccds_seller_basis_bps: bm[4],
                },
            );
            let fp = rp.independence_cva_bps
                + rp.comonotonic_upper_cva_bps
                + rp.copula_ccds_fair_premium_bps
                + rp.residual_ccds_basis_slippage_bps;
            let fm = rm.independence_cva_bps
                + rm.comonotonic_upper_cva_bps
                + rm.copula_ccds_fair_premium_bps
                + rm.residual_ccds_basis_slippage_bps;
            let fd = (fp - fm) / (2.0 * h);
            assert!(y.d[j].abs() > 1e-6);
            assert!((y.d[j] - fd).abs() < 1e-4);
        }
    }
}

#[cfg(test)]
mod rosen_saunders_copula_wwr_cva_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn rosen_saunders_copula_wwr_cva_invariants_and_ad() {
        let base = [0.042_f64, 0.065, 0.48, 0.35, 0.60];
        let mk = |v: [f64; 5]| RosenSaundersWrongWayCvaSpec {
            baseline_unconditional_epe: v[0],
            counterparty_default_probability: v[1],
            credit_market_factor_correlation: v[2],
            exposure_factor_volatility: v[3],
            counterparty_lgd: v[4],
        };
        let r0 = evaluate_rosen_saunders_copula_wrong_way_cva(&mk(base));
        assert!(r0.independence_cva_bps > 0.0);
        assert!(r0.wrong_way_cva_multiplier > 1.0);
        assert!(r0.copula_wrong_way_cva_bps > r0.independence_cva_bps);

        // Higher credit-market correlation rho increases wrong-way CVA
        let mut hi_rho = base;
        hi_rho[2] += 0.15;
        let r_hi = evaluate_rosen_saunders_copula_wrong_way_cva(&mk(hi_rho));
        assert!(r_hi.copula_wrong_way_cva_bps > r0.copula_wrong_way_cva_bps);

        let d_cfg = RosenSaundersWrongWayCvaSpec {
            baseline_unconditional_epe: Dual::<5>::variable(base[0], 0),
            counterparty_default_probability: Dual::<5>::variable(base[1], 1),
            credit_market_factor_correlation: Dual::<5>::variable(base[2], 2),
            exposure_factor_volatility: Dual::<5>::variable(base[3], 3),
            counterparty_lgd: Dual::<5>::variable(base[4], 4),
        };
        let y = evaluate_rosen_saunders_copula_wrong_way_cva(&d_cfg).copula_wrong_way_cva_bps;
        let h = 1e-6;
        for j in 0..5 {
            let mut vp = base;
            let mut vm = base;
            vp[j] += h;
            vm[j] -= h;
            let fp = evaluate_rosen_saunders_copula_wrong_way_cva(&mk(vp)).copula_wrong_way_cva_bps;
            let fm = evaluate_rosen_saunders_copula_wrong_way_cva(&mk(vm)).copula_wrong_way_cva_bps;
            let fd = (fp - fm) / (2.0 * h);
            assert!(y.d[j].abs() > 1e-6);
            assert!((y.d[j] - fd).abs() < 1e-4);
        }
    }
}

#[cfg(test)]
mod kenyon_stamm_double_collateral_xva_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn kenyon_stamm_double_collateral_xva_invariants_and_ad() {
        let base = [0.055_f64, 0.65, 145.0, 65.0, 14.0];
        let mk = |v: [f64; 5]| KenyonStammDoubleCollateralXvaSpec {
            uncollateralized_epe: v[0],
            csa_collateral_coverage_fraction: v[1],
            counterparty_credit_spread_bps: v[2],
            treasury_funding_spread_bps: v[3],
            collateral_ctd_spread_bps: v[4],
        };
        let r0 = evaluate_kenyon_stamm_double_collateral_funding_xva(&mk(base));
        assert!(r0.residual_uncollateralized_cva_bps > 0.0);
        assert!(r0.residual_treasury_fva_bps > 0.0);
        assert!(r0.collateral_csa_discount_benefit_bps > 0.0);
        assert!(r0.net_double_collateral_xva_bps > 0.0);

        // Higher CSA collateral coverage fraction lowers net XVA charge
        let mut hi_a = base;
        hi_a[1] += 0.15;
        let r_hi = evaluate_kenyon_stamm_double_collateral_funding_xva(&mk(hi_a));
        assert!(r_hi.net_double_collateral_xva_bps < r0.net_double_collateral_xva_bps);

        let d_cfg = KenyonStammDoubleCollateralXvaSpec {
            uncollateralized_epe: Dual::<5>::variable(base[0], 0),
            csa_collateral_coverage_fraction: Dual::<5>::variable(base[1], 1),
            counterparty_credit_spread_bps: Dual::<5>::variable(base[2], 2),
            treasury_funding_spread_bps: Dual::<5>::variable(base[3], 3),
            collateral_ctd_spread_bps: Dual::<5>::variable(base[4], 4),
        };
        let y = evaluate_kenyon_stamm_double_collateral_funding_xva(&d_cfg)
            .net_double_collateral_xva_bps;
        let h = 1e-6;
        for j in 0..5 {
            let mut vp = base;
            let mut vm = base;
            vp[j] += h;
            vm[j] -= h;
            let fp = evaluate_kenyon_stamm_double_collateral_funding_xva(&mk(vp))
                .net_double_collateral_xva_bps;
            let fm = evaluate_kenyon_stamm_double_collateral_funding_xva(&mk(vm))
                .net_double_collateral_xva_bps;
            let fd = (fp - fm) / (2.0 * h);
            assert!(y.d[j].abs() > 1e-6);
            assert!((y.d[j] - fd).abs() < 1e-4);
        }
    }
}

#[cfg(test)]
mod brigo_liu_pallavicini_sloth_funding_bsde_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn brigo_liu_pallavicini_sloth_funding_bsde_invariants_and_ad() {
        let base = [0.062_f64, 0.038, 85.0, 45.0, 0.42];
        let mk = |v: [f64; 5]| BrigoLiuPallaviciniSlothFundingBsdeSpec {
            positive_exposure_profile: v[0],
            negative_exposure_profile: v[1],
            treasury_borrowing_spread_bps: v[2],
            borrowing_lending_asymmetry_bps: v[3],
            uncollateralized_exposure_fraction: v[4],
        };
        let r0 = evaluate_brigo_liu_pallavicini_sloth_nonlinear_funding_bsde(&mk(base));
        assert!(r0.funding_borrowing_cost_bps > r0.funding_lending_benefit_bps);
        assert!(r0.nonlinear_bsde_recursive_wedge_bps > 0.0);
        assert!(r0.total_nonlinear_bsde_xva_bps > 0.0);

        // Greater borrowing-lending rate asymmetry increases net nonlinear BSDE XVA cost
        let mut hi_as = base;
        hi_as[3] += 15.0;
        let r_hi = evaluate_brigo_liu_pallavicini_sloth_nonlinear_funding_bsde(&mk(hi_as));
        assert!(r_hi.total_nonlinear_bsde_xva_bps > r0.total_nonlinear_bsde_xva_bps);

        let d_cfg = BrigoLiuPallaviciniSlothFundingBsdeSpec {
            positive_exposure_profile: Dual::<5>::variable(base[0], 0),
            negative_exposure_profile: Dual::<5>::variable(base[1], 1),
            treasury_borrowing_spread_bps: Dual::<5>::variable(base[2], 2),
            borrowing_lending_asymmetry_bps: Dual::<5>::variable(base[3], 3),
            uncollateralized_exposure_fraction: Dual::<5>::variable(base[4], 4),
        };
        let y = evaluate_brigo_liu_pallavicini_sloth_nonlinear_funding_bsde(&d_cfg)
            .total_nonlinear_bsde_xva_bps;
        let h = 1e-6;
        for j in 0..5 {
            let mut vp = base;
            let mut vm = base;
            vp[j] += h;
            vm[j] -= h;
            let fp = evaluate_brigo_liu_pallavicini_sloth_nonlinear_funding_bsde(&mk(vp))
                .total_nonlinear_bsde_xva_bps;
            let fm = evaluate_brigo_liu_pallavicini_sloth_nonlinear_funding_bsde(&mk(vm))
                .total_nonlinear_bsde_xva_bps;
            let fd = (fp - fm) / (2.0 * h);
            assert!(y.d[j].abs() > 1e-6);
            assert!((y.d[j] - fd).abs() < 1e-4);
        }
    }
}

#[cfg(test)]
mod morini_prampolini_risky_funding_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn morini_prampolini_risky_funding_invariants_and_ad() {
        let base = [0.058_f64, 0.046, 95.0, 38.0, 0.40];
        let mk = |v: [f64; 5]| MoriniPrampoliniRiskyFundingSpec {
            positive_asset_exposure: v[0],
            negative_liability_exposure: v[1],
            bank_default_intensity_bps: v[2],
            bank_funding_liquidity_basis_bps: v[3],
            bank_recovery_rate: v[4],
        };
        let r0 = evaluate_morini_prampolini_risky_funding_dva_liquidity(&mk(base));
        assert!(r0.accounting_dva_benefit_bps > 0.0);
        assert!(r0.eliminated_dva_fva_overlap_bps > 0.0);
        assert!(r0.pure_liquidity_funding_cost_bps > 0.0);
        assert!(r0.net_risky_funding_adjustment_bps > 0.0);

        // Wider bank funding liquidity basis increases pure liquidity funding cost and net adjustment
        let mut hi_l = base;
        hi_l[3] += 20.0;
        let r_hi = evaluate_morini_prampolini_risky_funding_dva_liquidity(&mk(hi_l));
        assert!(r_hi.pure_liquidity_funding_cost_bps > r0.pure_liquidity_funding_cost_bps);
        assert!(r_hi.net_risky_funding_adjustment_bps > r0.net_risky_funding_adjustment_bps);

        let d_cfg = MoriniPrampoliniRiskyFundingSpec {
            positive_asset_exposure: Dual::<5>::variable(base[0], 0),
            negative_liability_exposure: Dual::<5>::variable(base[1], 1),
            bank_default_intensity_bps: Dual::<5>::variable(base[2], 2),
            bank_funding_liquidity_basis_bps: Dual::<5>::variable(base[3], 3),
            bank_recovery_rate: Dual::<5>::variable(base[4], 4),
        };
        let y = evaluate_morini_prampolini_risky_funding_dva_liquidity(&d_cfg)
            .net_risky_funding_adjustment_bps;
        let h = 1e-6;
        for j in 0..5 {
            let mut vp = base;
            let mut vm = base;
            vp[j] += h;
            vm[j] -= h;
            let fp = evaluate_morini_prampolini_risky_funding_dva_liquidity(&mk(vp))
                .net_risky_funding_adjustment_bps;
            let fm = evaluate_morini_prampolini_risky_funding_dva_liquidity(&mk(vm))
                .net_risky_funding_adjustment_bps;
            let fd = (fp - fm) / (2.0 * h);
            assert!(y.d[j].abs() > 1e-6);
            assert!((y.d[j] - fd).abs() < 1e-4);
        }
    }
}

#[cfg(test)]
mod duffie_huang_asymmetric_swap_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn duffie_huang_asymmetric_swap_invariants_and_ad() {
        let base = [380.0_f64, 45.0, 165.0, 0.22, 0.14];
        let mk = |v: [f64; 5]| DuffieHuangAsymmetricSwapSpec {
            default_free_swap_rate_bps: v[0],
            party_a_credit_spread_bps: v[1],
            party_b_credit_spread_bps: v[2],
            swap_rate_volatility: v[3],
            swap_duration_exposure_factor: v[4],
        };
        let r0 = evaluate_duffie_huang_asymmetric_defaultable_swap(&mk(base));
        // Famous Duffie-Huang (1996) result: 120 bps bond spread asymmetry maps to only ~0.5-2 bps swap rate impact
        assert!(
            r0.bilateral_swap_rate_concession_bps > 0.0
                && r0.bilateral_swap_rate_concession_bps < 5.0
        );
        assert!(r0.defaultable_par_swap_rate_bps < base[0]);

        // Higher counterparty B credit spread increases bilateral swap rate concession
        let mut hi_b = base;
        hi_b[2] += 80.0;
        let r_hi = evaluate_duffie_huang_asymmetric_defaultable_swap(&mk(hi_b));
        assert!(r_hi.bilateral_swap_rate_concession_bps > r0.bilateral_swap_rate_concession_bps);

        let d_cfg = DuffieHuangAsymmetricSwapSpec {
            default_free_swap_rate_bps: Dual::<5>::variable(base[0], 0),
            party_a_credit_spread_bps: Dual::<5>::variable(base[1], 1),
            party_b_credit_spread_bps: Dual::<5>::variable(base[2], 2),
            swap_rate_volatility: Dual::<5>::variable(base[3], 3),
            swap_duration_exposure_factor: Dual::<5>::variable(base[4], 4),
        };
        let y =
            evaluate_duffie_huang_asymmetric_defaultable_swap(&d_cfg).defaultable_par_swap_rate_bps;
        let h = 1e-6;
        for j in 0..5 {
            let mut vp = base;
            let mut vm = base;
            vp[j] += h;
            vm[j] -= h;
            let fp = evaluate_duffie_huang_asymmetric_defaultable_swap(&mk(vp))
                .defaultable_par_swap_rate_bps;
            let fm = evaluate_duffie_huang_asymmetric_defaultable_swap(&mk(vm))
                .defaultable_par_swap_rate_bps;
            let fd = (fp - fm) / (2.0 * h);
            assert!(y.d[j].abs() > 1e-6);
            assert!((y.d[j] - fd).abs() < 1e-4);
        }
    }
}

#[cfg(test)]
mod dumitrescu_quenez_sulem_game_bsde_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn dumitrescu_quenez_sulem_game_bsde_invariants_and_ad() {
        let base = [102.4_f64, 98.5, 106.2, 155.0, 48.0];
        let mk = |v: [f64; 5]| DumitrescuQuenezSulemGameBsdeSpec {
            continuation_derivative_value: v[0],
            holder_lower_exercise_obstacle: v[1],
            issuer_upper_cancellation_obstacle: v[2],
            bilateral_default_intensity_bps: v[3],
            imperfect_funding_spread_bps: v[4],
        };
        let r0 = evaluate_dumitrescu_quenez_sulem_defaultable_game_bsde_xva(&mk(base));
        assert!(r0.holder_early_exercise_premium > 0.0);
        assert!(r0.issuer_cancellation_value_reduction > 0.0);
        assert!(r0.drbsde_default_funding_adjustment > 0.0);
        assert!(
            r0.equilibrium_game_option_value > base[1]
                && r0.equilibrium_game_option_value < base[2]
        );

        // Higher holder lower exercise obstacle L_t increases the game option value
        let mut hi_l = base;
        hi_l[1] += 2.0;
        let r_hi = evaluate_dumitrescu_quenez_sulem_defaultable_game_bsde_xva(&mk(hi_l));
        assert!(r_hi.equilibrium_game_option_value > r0.equilibrium_game_option_value);

        let d_cfg = DumitrescuQuenezSulemGameBsdeSpec {
            continuation_derivative_value: Dual::<5>::variable(base[0], 0),
            holder_lower_exercise_obstacle: Dual::<5>::variable(base[1], 1),
            issuer_upper_cancellation_obstacle: Dual::<5>::variable(base[2], 2),
            bilateral_default_intensity_bps: Dual::<5>::variable(base[3], 3),
            imperfect_funding_spread_bps: Dual::<5>::variable(base[4], 4),
        };
        let y = evaluate_dumitrescu_quenez_sulem_defaultable_game_bsde_xva(&d_cfg)
            .equilibrium_game_option_value;
        let h = 1e-6;
        for j in 0..5 {
            let mut vp = base;
            let mut vm = base;
            vp[j] += h;
            vm[j] -= h;
            let fp = evaluate_dumitrescu_quenez_sulem_defaultable_game_bsde_xva(&mk(vp))
                .equilibrium_game_option_value;
            let fm = evaluate_dumitrescu_quenez_sulem_defaultable_game_bsde_xva(&mk(vm))
                .equilibrium_game_option_value;
            let fd = (fp - fm) / (2.0 * h);
            assert!(y.d[j].abs() > 1e-6);
            assert!((y.d[j] - fd).abs() < 1e-4);
        }
    }
}

#[cfg(test)]
mod armenti_crepey_ccp_default_fund_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn armenti_crepey_ccp_default_fund_invariants_and_ad() {
        let base = [42.0_f64, 18.5, 68.0, 0.105, 0.14];
        let mk = |v: [f64; 5]| ArmentiCrepeyCcpDefaultFundSpec {
            member_initial_margin: v[0],
            tail_expected_shortfall_beyond_im: v[1],
            initial_margin_funding_spread_bps: v[2],
            default_fund_capital_hurdle_rate: v[3],
            mutualized_default_fund_share: v[4],
        };
        let r0 = evaluate_armenti_crepey_ccp_default_fund_mva_kva(&mk(base));
        assert!(r0.initial_margin_mva > 0.0);
        assert!(r0.required_default_fund_contribution > 0.0);
        assert!(r0.default_fund_kva_and_ccva > 0.0);
        assert!(r0.total_ccp_clearing_xva > r0.initial_margin_mva);

        // Higher tail ES beyond IM increases required default fund contribution and total CCP XVA
        let mut hi_es = base;
        hi_es[1] += 5.0;
        let r_hi = evaluate_armenti_crepey_ccp_default_fund_mva_kva(&mk(hi_es));
        assert!(r_hi.required_default_fund_contribution > r0.required_default_fund_contribution);
        assert!(r_hi.total_ccp_clearing_xva > r0.total_ccp_clearing_xva);

        let d_cfg = ArmentiCrepeyCcpDefaultFundSpec {
            member_initial_margin: Dual::<5>::variable(base[0], 0),
            tail_expected_shortfall_beyond_im: Dual::<5>::variable(base[1], 1),
            initial_margin_funding_spread_bps: Dual::<5>::variable(base[2], 2),
            default_fund_capital_hurdle_rate: Dual::<5>::variable(base[3], 3),
            mutualized_default_fund_share: Dual::<5>::variable(base[4], 4),
        };
        let y = evaluate_armenti_crepey_ccp_default_fund_mva_kva(&d_cfg).total_ccp_clearing_xva;
        let h = 1e-6;
        for j in 0..5 {
            let mut vp = base;
            let mut vm = base;
            vp[j] += h;
            vm[j] -= h;
            let fp =
                evaluate_armenti_crepey_ccp_default_fund_mva_kva(&mk(vp)).total_ccp_clearing_xva;
            let fm =
                evaluate_armenti_crepey_ccp_default_fund_mva_kva(&mk(vm)).total_ccp_clearing_xva;
            let fd = (fp - fm) / (2.0 * h);
            assert!(y.d[j].abs() > 1e-6);
            assert!((y.d[j] - fd).abs() < 1e-4);
        }
    }
}

#[cfg(test)]
mod albanese_andersen_fva_wealth_transfer_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn albanese_andersen_fva_wealth_transfer_invariants_and_ad() {
        let base = [65.0_f64, 40.0, 115.0, 28.0, 4.2];
        let mk = |v: [f64; 5]| AlbaneseAndersenFvaWealthTransferSpec {
            expected_funding_borrowing_exposure: v[0],
            expected_funding_lending_exposure: v[1],
            bank_unsecured_credit_spread_bps: v[2],
            treasury_liquidity_buffer_spread_bps: v[3],
            effective_portfolio_duration: v[4],
        };
        let r0 = evaluate_albanese_andersen_fva_shareholder_wealth_transfer(&mk(base));
        assert!(r0.funding_cost_adjustment_fca > 0.0);
        assert!(r0.bondholder_dva2_windfall_fba > 0.0);
        // Shareholder net FVA charge strictly exceeds symmetrical accounting FVA by the DVA2 windfall
        assert!(r0.shareholder_net_fva_charge > r0.symmetrical_accounting_fva);

        // Wider bank credit spread increases FCA and shareholder net FVA charge
        let mut hi_s = base;
        hi_s[2] += 35.0;
        let r_hi = evaluate_albanese_andersen_fva_shareholder_wealth_transfer(&mk(hi_s));
        assert!(r_hi.shareholder_net_fva_charge > r0.shareholder_net_fva_charge);

        let d_cfg = AlbaneseAndersenFvaWealthTransferSpec {
            expected_funding_borrowing_exposure: Dual::<5>::variable(base[0], 0),
            expected_funding_lending_exposure: Dual::<5>::variable(base[1], 1),
            bank_unsecured_credit_spread_bps: Dual::<5>::variable(base[2], 2),
            treasury_liquidity_buffer_spread_bps: Dual::<5>::variable(base[3], 3),
            effective_portfolio_duration: Dual::<5>::variable(base[4], 4),
        };
        let y = evaluate_albanese_andersen_fva_shareholder_wealth_transfer(&d_cfg)
            .symmetrical_accounting_fva;
        let h = 1e-6;
        for j in 0..5 {
            let mut vp = base;
            let mut vm = base;
            vp[j] += h;
            vm[j] -= h;
            let fp = evaluate_albanese_andersen_fva_shareholder_wealth_transfer(&mk(vp))
                .symmetrical_accounting_fva;
            let fm = evaluate_albanese_andersen_fva_shareholder_wealth_transfer(&mk(vm))
                .symmetrical_accounting_fva;
            let fd = (fp - fm) / (2.0 * h);
            assert!(y.d[j].abs() > 1e-6);
            assert!((y.d[j] - fd).abs() < 1e-4);
        }
    }
}

#[cfg(test)]
mod bielecki_cialenco_iyigunler_cds_wwr_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn bielecki_cialenco_iyigunler_cds_wwr_invariants_and_ad() {
        let mk = |v: [f64; 5]| BieleckiCialencoIyigunlerCdsWwrSpec {
            reference_default_intensity: v[0],
            counterparty_default_intensity: v[1],
            contagion_intensity_multiplier: v[2],
            collateralization_fraction: v[3],
            cure_period_years: v[4],
        };
        let base = [0.022, 0.015, 3.4, 0.75, 0.04];
        let r0 = evaluate_bielecki_cialenco_iyigunler_collateralized_cds_wwr(&mk(base));
        assert!(r0.contagion_cds_spread_jump_bps > 100.0);
        assert!(r0.wwr_collateralized_cva_bps > 0.0);
        assert!(r0.residual_unhedged_wwr_share > 0.50);

        let mut hi_contagion = base;
        hi_contagion[2] = 5.0;
        let r_hi = evaluate_bielecki_cialenco_iyigunler_collateralized_cds_wwr(&mk(hi_contagion));
        assert!(r_hi.wwr_collateralized_cva_bps > r0.wwr_collateralized_cva_bps);

        let d_spec = BieleckiCialencoIyigunlerCdsWwrSpec {
            reference_default_intensity: Dual::<5>::variable(base[0], 0),
            counterparty_default_intensity: Dual::<5>::variable(base[1], 1),
            contagion_intensity_multiplier: Dual::<5>::variable(base[2], 2),
            collateralization_fraction: Dual::<5>::variable(base[3], 3),
            cure_period_years: Dual::<5>::variable(base[4], 4),
        };
        let dr = evaluate_bielecki_cialenco_iyigunler_collateralized_cds_wwr(&d_spec);
        let y = dr.wwr_collateralized_cva_bps
            + dr.cure_period_gap_exposure
            + dr.residual_unhedged_wwr_share;
        let h = 1e-6;
        for j in 0..5 {
            let mut vp = base;
            let mut vm = base;
            vp[j] += h;
            vm[j] -= h;
            let rp = evaluate_bielecki_cialenco_iyigunler_collateralized_cds_wwr(&mk(vp));
            let rm = evaluate_bielecki_cialenco_iyigunler_collateralized_cds_wwr(&mk(vm));
            let fp = rp.wwr_collateralized_cva_bps
                + rp.cure_period_gap_exposure
                + rp.residual_unhedged_wwr_share;
            let fm = rm.wwr_collateralized_cva_bps
                + rm.cure_period_gap_exposure
                + rm.residual_unhedged_wwr_share;
            let fd = (fp - fm) / (2.0 * h);
            assert!(y.d[j].abs() > 1e-6);
            assert!((y.d[j] - fd).abs() < 1e-4);
        }
    }
}

#[cfg(test)]
mod gregory_german_close_out_xva_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn gregory_german_close_out_xva_invariants_and_ad() {
        let mk = |v: [f64; 5]| GregoryGermanCloseOutXvaSpec {
            expected_positive_exposure: v[0],
            expected_negative_exposure: v[1],
            counterparty_default_prob: v[2],
            institution_default_prob: v[3],
            replacement_closeout_weight: v[4],
        };
        let base = [14.5, 11.2, 0.065, 0.048, 0.72];
        let r0 = evaluate_gregory_german_close_out_convention_xva(&mk(base));
        assert!(r0.risk_free_closeout_bcva > 0.0);
        assert!(r0.closeout_convention_wedge.abs() > 1e-4);

        let mut hi_rep = base;
        hi_rep[4] = 0.95;
        let r_hi = evaluate_gregory_german_close_out_convention_xva(&mk(hi_rep));
        assert!(r_hi.closeout_convention_wedge.abs() > r0.closeout_convention_wedge.abs());

        let d_spec = GregoryGermanCloseOutXvaSpec {
            expected_positive_exposure: Dual::<5>::variable(base[0], 0),
            expected_negative_exposure: Dual::<5>::variable(base[1], 1),
            counterparty_default_prob: Dual::<5>::variable(base[2], 2),
            institution_default_prob: Dual::<5>::variable(base[3], 3),
            replacement_closeout_weight: Dual::<5>::variable(base[4], 4),
        };
        let dr = evaluate_gregory_german_close_out_convention_xva(&d_spec);
        let y = dr.replacement_closeout_bcva
            + dr.closeout_convention_wedge
            + dr.dva_contamination_discount;
        let h = 1e-6;
        for j in 0..5 {
            let mut vp = base;
            let mut vm = base;
            vp[j] += h;
            vm[j] -= h;
            let rp = evaluate_gregory_german_close_out_convention_xva(&mk(vp));
            let rm = evaluate_gregory_german_close_out_convention_xva(&mk(vm));
            let fp = rp.replacement_closeout_bcva
                + rp.closeout_convention_wedge
                + rp.dva_contamination_discount;
            let fm = rm.replacement_closeout_bcva
                + rm.closeout_convention_wedge
                + rm.dva_contamination_discount;
            let fd = (fp - fm) / (2.0 * h);
            assert!(y.d[j].abs() > 1e-6);
            assert!((y.d[j] - fd).abs() < 1e-4);
        }
    }
}

#[cfg(test)]
mod fujii_takahashi_collateral_choice_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn fujii_takahashi_collateral_choice_invariants_and_ad() {
        let mk = |v: [f64; 5]| FujiiTakahashiCollateralChoiceSpec {
            expected_collateral_balance: v[0],
            foreign_csa_basis_spread_bps: v[1],
            csa_basis_volatility_bps: v[2],
            mtm_basis_correlation: v[3],
            horizon_years: v[4],
        };
        let base = [42.0, 24.0, 32.0, 0.38, 5.0];
        let r0 = evaluate_fujii_takahashi_multi_currency_collateral_choice(&mk(base));
        assert!(r0.expected_ctd_spread_pickup_bps > base[1]);
        assert!(r0.ctd_collateral_option_pv > 0.0);
        assert!(r0.foreign_currency_ctd_probability > 0.50);

        let mut hi_vol = base;
        hi_vol[2] = 52.0;
        let r_vol = evaluate_fujii_takahashi_multi_currency_collateral_choice(&mk(hi_vol));
        assert!(r_vol.ctd_collateral_option_pv > r0.ctd_collateral_option_pv);

        let d_spec = FujiiTakahashiCollateralChoiceSpec {
            expected_collateral_balance: Dual::<5>::variable(base[0], 0),
            foreign_csa_basis_spread_bps: Dual::<5>::variable(base[1], 1),
            csa_basis_volatility_bps: Dual::<5>::variable(base[2], 2),
            mtm_basis_correlation: Dual::<5>::variable(base[3], 3),
            horizon_years: Dual::<5>::variable(base[4], 4),
        };
        let dr = evaluate_fujii_takahashi_multi_currency_collateral_choice(&d_spec);
        let y = dr.ctd_collateral_option_pv
            + dr.expected_ctd_spread_pickup_bps * Dual::from_f64(0.1)
            + dr.foreign_currency_ctd_probability;
        let h = 1e-6;
        for j in 0..5 {
            let mut vp = base;
            let mut vm = base;
            vp[j] += h;
            vm[j] -= h;
            let rp = evaluate_fujii_takahashi_multi_currency_collateral_choice(&mk(vp));
            let rm = evaluate_fujii_takahashi_multi_currency_collateral_choice(&mk(vm));
            let fp = rp.ctd_collateral_option_pv
                + rp.expected_ctd_spread_pickup_bps * 0.1
                + rp.foreign_currency_ctd_probability;
            let fm = rm.ctd_collateral_option_pv
                + rm.expected_ctd_spread_pickup_bps * 0.1
                + rm.foreign_currency_ctd_probability;
            let fd = (fp - fm) / (2.0 * h);
            assert!(y.d[j].abs() > 1e-6);
            assert!((y.d[j] - fd).abs() < 1e-4);
        }
    }
}

#[cfg(test)]
mod elouerkhaoui_credit_trigger_csa_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn elouerkhaoui_credit_trigger_csa_invariants_and_ad() {
        let base = [340.0, 0.65, 0.14, 0.028, 0.0135];
        let mk = |v: [f64; 5]| ElouerkhaouiCreditTriggerCsaSpec {
            uncollateralized_epe_bps: v[0],
            pre_downgrade_threshold_ratio: v[1],
            downgrade_trigger_hazard: v[2],
            counterparty_default_hazard: v[3],
            unsecured_funding_spread: v[4],
        };
        let m0 = evaluate_elouerkhaoui_credit_trigger_csa_xva(&mk(base));
        assert!(m0.credit_trigger_cva_bps > 0.0);
        assert!(m0.trigger_cva_reduction_bps > 0.0);
        assert!(m0.contingent_downgrade_fva_bps > 0.0);
        assert!(
            (m0.net_credit_trigger_xva_bps
                - (m0.credit_trigger_cva_bps + m0.contingent_downgrade_fva_bps))
                .abs()
                < 1e-12
        );

        let dual_spec = ElouerkhaouiCreditTriggerCsaSpec {
            uncollateralized_epe_bps: Dual::<5>::variable(base[0], 0),
            pre_downgrade_threshold_ratio: Dual::<5>::variable(base[1], 1),
            downgrade_trigger_hazard: Dual::<5>::variable(base[2], 2),
            counterparty_default_hazard: Dual::<5>::variable(base[3], 3),
            unsecured_funding_spread: Dual::<5>::variable(base[4], 4),
        };
        let md = evaluate_elouerkhaoui_credit_trigger_csa_xva(&dual_spec);
        let target = |m: &ElouerkhaouiCreditTriggerCsaMetrics<f64>| {
            m.credit_trigger_cva_bps
                + m.contingent_downgrade_fva_bps
                + m.trigger_cva_reduction_bps
                + m.net_credit_trigger_xva_bps
        };
        let ad_val = md.credit_trigger_cva_bps
            + md.contingent_downgrade_fva_bps
            + md.trigger_cva_reduction_bps
            + md.net_credit_trigger_xva_bps;

        let eps = 1e-6;
        for j in 0..5 {
            let mut vp = base;
            let mut vm = base;
            vp[j] += eps;
            vm[j] -= eps;
            let fd = (target(&evaluate_elouerkhaoui_credit_trigger_csa_xva(&mk(vp)))
                - target(&evaluate_elouerkhaoui_credit_trigger_csa_xva(&mk(vm))))
                / (2.0 * eps);
            assert!(ad_val.d[j].abs() > 1e-6);
            assert!((ad_val.d[j] - fd).abs() < 1e-4);
        }
    }
}

#[cfg(test)]
mod bielecki_rutkowski_hedger_funding_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn bielecki_rutkowski_hedger_funding_invariants_and_ad() {
        let base = [100.0, 0.72, 85.0, -18.0, 14.0];
        let mk = |v: [f64; 5]| BieleckiRutkowskiHedgerFundingSpec {
            clean_derivative_mtm: v[0],
            collateralization_fraction: v[1],
            treasury_borrowing_lending_spread_bps: v[2],
            collateral_remuneration_basis_bps: v[3],
            hedge_repo_basis_bps: v[4],
        };
        let m0 = evaluate_bielecki_rutkowski_hedger_funding_collateral_bsde(&mk(base));
        assert!(m0.hedger_asymmetric_fva > 0.0);
        assert!(m0.collateral_remuneration_lva > 0.0);
        assert!(m0.hedge_repo_financing_drag > 0.0);
        assert!(m0.hedger_replicated_price > 90.0 && m0.hedger_replicated_price < 110.0);

        let dual_spec = BieleckiRutkowskiHedgerFundingSpec {
            clean_derivative_mtm: Dual::<5>::variable(base[0], 0),
            collateralization_fraction: Dual::<5>::variable(base[1], 1),
            treasury_borrowing_lending_spread_bps: Dual::<5>::variable(base[2], 2),
            collateral_remuneration_basis_bps: Dual::<5>::variable(base[3], 3),
            hedge_repo_basis_bps: Dual::<5>::variable(base[4], 4),
        };
        let md = evaluate_bielecki_rutkowski_hedger_funding_collateral_bsde(&dual_spec);
        // Check the differentiated replicated price itself.  Summing all
        // metrics would intentionally cancel the funding and repo terms,
        // making those valid sensitivities appear spuriously zero.
        let target = |m: &BieleckiRutkowskiHedgerFundingMetrics<f64>| m.hedger_replicated_price;
        let ad_val = md.hedger_replicated_price;

        let eps = 1e-6;
        for j in 0..5 {
            let mut vp = base;
            let mut vm = base;
            vp[j] += eps;
            vm[j] -= eps;
            let fd = (target(&evaluate_bielecki_rutkowski_hedger_funding_collateral_bsde(
                &mk(vp),
            )) - target(&evaluate_bielecki_rutkowski_hedger_funding_collateral_bsde(
                &mk(vm),
            ))) / (2.0 * eps);
            assert!(ad_val.d[j].abs() > 1e-6);
            assert!((ad_val.d[j] - fd).abs() < 1e-4);
        }
    }
}

#[cfg(test)]
mod kenyon_green_simm_mva_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn kenyon_green_simm_mva_invariants_and_ad() {
        let base = [280.0, 95.0, 15.0, 0.84, 4.2];
        let mk = |v: [f64; 5]| KenyonGreenSimmMvaSpec {
            expected_initial_margin_bps: v[0],
            hedger_funding_spread_bps: v[1],
            im_custodian_haircut_bps: v[2],
            joint_survival_probability: v[3],
            effective_duration_years: v[4],
        };
        let m0 = evaluate_kenyon_green_simm_mva_replication(&mk(base));
        assert!((m0.net_im_carrying_spread_bps - 110.0).abs() < 1e-12);
        assert!(m0.replicated_simm_mva_bps > 10.0);
        assert!(m0.im_cva_mitigation_benefit_bps > 0.0);

        let dual_spec = KenyonGreenSimmMvaSpec {
            expected_initial_margin_bps: Dual::<5>::variable(base[0], 0),
            hedger_funding_spread_bps: Dual::<5>::variable(base[1], 1),
            im_custodian_haircut_bps: Dual::<5>::variable(base[2], 2),
            joint_survival_probability: Dual::<5>::variable(base[3], 3),
            effective_duration_years: Dual::<5>::variable(base[4], 4),
        };
        let md = evaluate_kenyon_green_simm_mva_replication(&dual_spec);
        let target = |m: &KenyonGreenSimmMvaMetrics<f64>| {
            m.net_im_carrying_spread_bps
                + m.replicated_simm_mva_bps
                + m.im_cva_mitigation_benefit_bps
                + m.net_margin_drag_bps
        };
        let ad_val = md.net_im_carrying_spread_bps
            + md.replicated_simm_mva_bps
            + md.im_cva_mitigation_benefit_bps
            + md.net_margin_drag_bps;

        let eps = 1e-6;
        for j in 0..5 {
            let mut vp = base;
            let mut vm = base;
            vp[j] += eps;
            vm[j] -= eps;
            let fd = (target(&evaluate_kenyon_green_simm_mva_replication(&mk(vp)))
                - target(&evaluate_kenyon_green_simm_mva_replication(&mk(vm))))
                / (2.0 * eps);
            assert!(ad_val.d[j].abs() > 1e-6);
            assert!((ad_val.d[j] - fd).abs() < 1e-4);
        }
    }
}

#[cfg(test)]
mod castagna_funding_liquidity_xva_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn castagna_funding_liquidity_xva_invariants_and_ad() {
        let base = [420.0, 310.0, 46.0, 88.0, 3.6];
        let mk = |v: [f64; 5]| CastagnaFundingLiquidityXvaSpec {
            expected_positive_funding_bps: v[0],
            expected_negative_funding_bps: v[1],
            bank_pure_funding_liquidity_bps: v[2],
            bank_own_cds_spread_bps: v[3],
            funding_horizon_years: v[4],
        };
        let m0 = evaluate_castagna_asymmetric_funding_liquidity_value(&mk(base));
        assert!(m0.pure_funding_liquidity_va_bps > 0.0);
        assert!(m0.unhedgeable_dva_funding_overlap_bps > 0.0);
        assert!(m0.net_shareholder_funding_cost_bps > m0.pure_funding_liquidity_va_bps);

        let dual_spec = CastagnaFundingLiquidityXvaSpec {
            expected_positive_funding_bps: Dual::<5>::variable(base[0], 0),
            expected_negative_funding_bps: Dual::<5>::variable(base[1], 1),
            bank_pure_funding_liquidity_bps: Dual::<5>::variable(base[2], 2),
            bank_own_cds_spread_bps: Dual::<5>::variable(base[3], 3),
            funding_horizon_years: Dual::<5>::variable(base[4], 4),
        };
        let md = evaluate_castagna_asymmetric_funding_liquidity_value(&dual_spec);
        let target = |m: &CastagnaFundingLiquidityXvaMetrics<f64>| {
            m.pure_funding_liquidity_va_bps
                + m.unhedgeable_dva_funding_overlap_bps
                + 2.0 * m.asymmetric_funding_benefit_bps
                + m.net_shareholder_funding_cost_bps
        };
        let ad_val = md.pure_funding_liquidity_va_bps
            + md.unhedgeable_dva_funding_overlap_bps
            + 2.0 * md.asymmetric_funding_benefit_bps
            + md.net_shareholder_funding_cost_bps;

        let eps = 1e-6;
        for j in 0..5 {
            let mut vp = base;
            let mut vm = base;
            vp[j] += eps;
            vm[j] -= eps;
            let fd = (target(&evaluate_castagna_asymmetric_funding_liquidity_value(&mk(
                vp,
            ))) - target(&evaluate_castagna_asymmetric_funding_liquidity_value(&mk(
                vm,
            )))) / (2.0 * eps);
            assert!(ad_val.d[j].abs() > 1e-6);
            assert!((ad_val.d[j] - fd).abs() < 1e-4);
        }
    }

    #[test]
    fn test_brigo_buescu_morini_closeout_convention_cva_ad_and_invariants() {
        let spec = BrigoBuescuMoriniCloseoutSpec {
            risk_free_mtm_value: 0.025,
            exposure_volatility: 0.08,
            counterparty_hazard_rate: 0.028,
            institution_hazard_rate: 0.016,
            counterparty_recovery: 0.40,
            institution_recovery: 0.35,
            risk_free_rate: 0.03,
            maturity: 5.0,
        };
        let m = evaluate_brigo_buescu_morini_closeout_convention_cva(&spec);
        assert!(m.risk_free_closeout_bcva_bps.abs() > 1.0);
        assert!(m.closeout_convention_discrepancy_bps.abs() > 0.01);
        assert!(m.default_contagion_dva_jump_bps > 0.0);

        use ql_ad::Dual;
        let spec_d = BrigoBuescuMoriniCloseoutSpec {
            risk_free_mtm_value: Dual::<5>::variable(0.025, 0),
            exposure_volatility: Dual::<5>::variable(0.08, 1),
            counterparty_hazard_rate: Dual::<5>::variable(0.028, 2),
            institution_hazard_rate: Dual::<5>::variable(0.016, 3),
            counterparty_recovery: Dual::<5>::variable(0.40, 4),
            institution_recovery: Dual::<5>::from_value(0.35),
            risk_free_rate: Dual::<5>::from_value(0.03),
            maturity: Dual::<5>::from_value(5.0),
        };
        let md = evaluate_brigo_buescu_morini_closeout_convention_cva(&spec_d);
        assert!(
            (md.replacement_closeout_bcva_bps.val - m.replacement_closeout_bcva_bps).abs() < 1e-12
        );
        assert!(
            md.replacement_closeout_bcva_bps
                .d
                .iter()
                .all(|v| v.abs() > 1e-6)
        );
    }
}

#[cfg(test)]
mod evaluate_bichuch_capponi_sturm_arbitrage_free_xva_band_tests {
    use super::*;

    #[test]
    fn test_bichuch_capponi_sturm_arbitrage_free_xva_band_ad_and_invariants() {
        let spec = BichuchCapponiSturmXvaBandSpec {
            clean_derivative_value: 0.04,
            exposure_volatility: 0.09,
            csa_collateral_fraction: 0.65,
            funding_borrowing_spread: 0.014,
            funding_lending_spread: 0.004,
            counterparty_lgd_hazard: 0.018,
            institution_lgd_hazard: 0.010,
            repo_hedge_spread: 0.003,
            maturity_years: 4.0,
        };
        let m = evaluate_bichuch_capponi_sturm_arbitrage_free_xva_band(&spec);
        assert!(m.seller_ask_xva_bps > m.buyer_bid_xva_bps);
        assert!(m.arbitrage_free_band_width_bps > 10.0);
        assert!(m.mid_xva_adjusted_value.is_finite());

        use ql_ad::Dual;
        let spec_d = BichuchCapponiSturmXvaBandSpec {
            clean_derivative_value: Dual::<5>::variable(0.04, 0),
            exposure_volatility: Dual::<5>::variable(0.09, 1),
            csa_collateral_fraction: Dual::<5>::variable(0.65, 2),
            funding_borrowing_spread: Dual::<5>::variable(0.014, 3),
            funding_lending_spread: Dual::<5>::from_value(0.004),
            counterparty_lgd_hazard: Dual::<5>::variable(0.018, 4),
            institution_lgd_hazard: Dual::<5>::from_value(0.010),
            repo_hedge_spread: Dual::<5>::from_value(0.003),
            maturity_years: Dual::<5>::from_value(4.0),
        };
        let md = evaluate_bichuch_capponi_sturm_arbitrage_free_xva_band(&spec_d);
        assert!((md.seller_ask_xva_bps.val - m.seller_ask_xva_bps).abs() < 1e-12);
        assert!(md.seller_ask_xva_bps.d.iter().all(|v| v.abs() > 1e-6));
    }
}

#[cfg(test)]
mod evaluate_pykhtin_zhu_mpor_threshold_exposure_cva_tests {
    use super::*;

    #[test]
    fn test_pykhtin_zhu_mpor_threshold_exposure_cva_ad_and_invariants() {
        let spec = PykhtinZhuMporCvaSpec {
            portfolio_volatility: 0.12,
            collateral_threshold: 0.015,
            minimum_transfer_amount: 0.003,
            margin_period_of_risk_years: 0.04,
            counterparty_hazard_rate: 0.025,
            loss_given_default: 0.60,
            maturity_years: 5.0,
        };
        let m = evaluate_pykhtin_zhu_mpor_threshold_exposure_cva(&spec);
        assert!(m.uncollateralized_epe > m.collateralized_mpor_epe);
        assert!(m.mpor_exposure_volatility > 0.01);
        assert!(m.collateralized_cva_bps > 5.0);

        use ql_ad::Dual;
        let spec_d = PykhtinZhuMporCvaSpec {
            portfolio_volatility: Dual::<5>::variable(0.12, 0),
            collateral_threshold: Dual::<5>::variable(0.015, 1),
            minimum_transfer_amount: Dual::<5>::variable(0.003, 2),
            margin_period_of_risk_years: Dual::<5>::variable(0.04, 3),
            counterparty_hazard_rate: Dual::<5>::variable(0.025, 4),
            loss_given_default: Dual::<5>::from_value(0.60),
            maturity_years: Dual::<5>::from_value(5.0),
        };
        let md = evaluate_pykhtin_zhu_mpor_threshold_exposure_cva(&spec_d);
        assert!((md.collateralized_cva_bps.val - m.collateralized_cva_bps).abs() < 1e-12);
        assert!(md.collateralized_cva_bps.d.iter().all(|v| v.abs() > 1e-6));
    }
}

#[cfg(test)]
mod evaluate_capponi_frei_dynamic_collateral_optimization_xva_tests {
    use super::*;

    #[test]
    fn test_capponi_frei_dynamic_collateral_optimization_xva_ad_and_invariants() {
        let spec = CapponiFreiCollateralXvaSpec {
            gross_notional_exposure: 0.14,
            compression_efficiency: 0.42,
            funding_spread_ois: 0.012,
            initial_margin_spread: 0.004,
            counterparty_lgd_intensity: 0.018,
            collateral_posting_convexity: 0.015,
            maturity_years: 4.0,
        };
        let m = evaluate_capponi_frei_dynamic_collateral_optimization_xva(&spec);
        assert!(m.post_compression_exposure < spec.gross_notional_exposure);
        assert!(m.optimal_collateralization_ratio > 0.5 && m.optimal_collateralization_ratio < 0.8);
        assert!(m.compression_xva_savings_bps > 10.0);
        assert!(m.optimized_total_xva_bps > 15.0);

        use ql_ad::Dual;
        let spec_d = CapponiFreiCollateralXvaSpec {
            gross_notional_exposure: Dual::<5>::variable(0.14, 0),
            compression_efficiency: Dual::<5>::variable(0.42, 1),
            funding_spread_ois: Dual::<5>::variable(0.012, 2),
            initial_margin_spread: Dual::<5>::variable(0.004, 3),
            counterparty_lgd_intensity: Dual::<5>::variable(0.018, 4),
            collateral_posting_convexity: Dual::<5>::from_value(0.015),
            maturity_years: Dual::<5>::from_value(4.0),
        };
        let md = evaluate_capponi_frei_dynamic_collateral_optimization_xva(&spec_d);
        assert!((md.optimized_total_xva_bps.val - m.optimized_total_xva_bps).abs() < 1e-12);
        assert!(md.optimized_total_xva_bps.d.iter().all(|v| v.abs() > 1e-6));
    }
}

#[cfg(test)]
mod evaluate_hull_white_wrong_way_hazard_credit_cva_tests {
    use super::*;

    #[test]
    fn test_hull_white_wrong_way_hazard_credit_cva_ad_and_invariants() {
        let spec = HullWhiteWrongWayCvaSpec {
            baseline_hazard_rate: 0.022,
            expected_portfolio_value: 0.02,
            portfolio_exposure_volatility: 0.08,
            wrong_way_sensitivity_b: 4.5,
            loss_given_default: 0.60,
            maturity_years: 4.0,
        };
        let m = evaluate_hull_white_wrong_way_hazard_credit_cva(&spec);
        assert!(m.independent_baseline_cva_bps > 10.0);
        assert!(m.wrong_way_cva_multiplier > 1.2);
        assert!(m.wrong_way_cva_bps > m.independent_baseline_cva_bps);

        use ql_ad::Dual;
        let spec_d = HullWhiteWrongWayCvaSpec {
            baseline_hazard_rate: Dual::<5>::variable(0.022, 0),
            expected_portfolio_value: Dual::<5>::variable(0.02, 1),
            portfolio_exposure_volatility: Dual::<5>::variable(0.08, 2),
            wrong_way_sensitivity_b: Dual::<5>::variable(4.5, 3),
            loss_given_default: Dual::<5>::variable(0.60, 4),
            maturity_years: Dual::<5>::from_value(4.0),
        };
        let md = evaluate_hull_white_wrong_way_hazard_credit_cva(&spec_d);
        assert!((md.wrong_way_cva_bps.val - m.wrong_way_cva_bps).abs() < 1e-12);
        assert!(md.wrong_way_cva_bps.d.iter().all(|v| v.abs() > 1e-6));
    }
}

#[cfg(test)]
mod evaluate_piterbarg_choice_of_collateral_currency_csa_convexity_tests {
    use super::*;

    #[test]
    fn test_piterbarg_choice_of_collateral_currency_csa_convexity_ad_and_invariants() {
        let spec = PiterbargCollateralCurrencyCsaSpec {
            expected_collateral_basis_spread: 0.0018,
            collateral_basis_volatility: 0.0035,
            derivative_exposure_volatility: 0.12,
            payoff_collateral_correlation: -0.45,
            maturity_years: 4.0,
        };
        let m = evaluate_piterbarg_choice_of_collateral_currency_csa_convexity(&spec);
        assert!(
            m.foreign_collateral_switch_probability > 0.50
                && m.foreign_collateral_switch_probability < 1.0
        );
        assert!(m.expected_ctd_yield_advantage_bps > 18.0);
        assert!(m.csa_correlation_convexity_bps > 0.0);
        assert!(m.total_ctd_csa_adjustment_bps > m.expected_ctd_yield_advantage_bps * 4.0);

        use ql_ad::Dual;
        let spec_d = PiterbargCollateralCurrencyCsaSpec {
            expected_collateral_basis_spread: Dual::<5>::variable(0.0018, 0),
            collateral_basis_volatility: Dual::<5>::variable(0.0035, 1),
            derivative_exposure_volatility: Dual::<5>::variable(0.12, 2),
            payoff_collateral_correlation: Dual::<5>::variable(-0.45, 3),
            maturity_years: Dual::<5>::variable(4.0, 4),
        };
        let md = evaluate_piterbarg_choice_of_collateral_currency_csa_convexity(&spec_d);
        assert!(
            (md.total_ctd_csa_adjustment_bps.val - m.total_ctd_csa_adjustment_bps).abs() < 1e-12
        );
        assert!(
            md.total_ctd_csa_adjustment_bps
                .d
                .iter()
                .all(|v| v.abs() > 1e-6)
        );
    }
}

#[cfg(test)]
mod evaluate_ghamami_goldberg_bilateral_collateral_cva_tests {
    use super::*;

    #[test]
    fn test_ghamami_goldberg_bilateral_collateral_cva_ad_and_invariants() {
        let spec = GhamamiGoldbergBilateralCvaSpec {
            counterparty_hazard_rate: 0.026,
            investor_hazard_rate: 0.012,
            mpor_exposure_volatility: 0.065,
            counterparty_wrong_way_corr: 0.55,
            counterparty_hazard_volatility: 0.40,
            maturity_years: 4.0,
        };
        let m = evaluate_ghamami_goldberg_bilateral_collateral_cva(&spec);
        assert!(m.bilateral_cva_component_bps > m.bilateral_dva_component_bps);
        assert!(m.wrong_way_cva_surcharge_bps > 0.0);
        assert!(m.net_bilateral_cva_bps > 0.0);

        use ql_ad::Dual;
        let spec_d = GhamamiGoldbergBilateralCvaSpec {
            counterparty_hazard_rate: Dual::<5>::variable(0.026, 0),
            investor_hazard_rate: Dual::<5>::variable(0.012, 1),
            mpor_exposure_volatility: Dual::<5>::variable(0.065, 2),
            counterparty_wrong_way_corr: Dual::<5>::variable(0.55, 3),
            counterparty_hazard_volatility: Dual::<5>::variable(0.40, 4),
            maturity_years: Dual::<5>::from_value(4.0),
        };
        let md = evaluate_ghamami_goldberg_bilateral_collateral_cva(&spec_d);
        assert!((md.net_bilateral_cva_bps.val - m.net_bilateral_cva_bps).abs() < 1e-12);
        assert!(md.net_bilateral_cva_bps.d.iter().all(|v| v.abs() > 1e-6));
    }
}

#[cfg(test)]
mod evaluate_brigo_capponi_pallavicini_papatheodorou_collateral_cva_tests {
    use super::*;

    #[test]
    fn test_brigo_capponi_pallavicini_papatheodorou_collateral_cva_ad_and_invariants() {
        let spec = BcppCollateralRehypothecationCvaSpec {
            uncollateralized_epe: 0.085,
            collateralization_fraction: 0.80,
            rehypothecation_fraction: 0.65,
            overcollateralization_ratio: 0.15,
            counterparty_hazard_rate: 0.025,
            maturity_years: 4.0,
        };
        let m = evaluate_brigo_capponi_pallavicini_papatheodorou_collateral_cva(&spec);
        assert!(m.segregated_collateral_cva_bps > 5.0);
        assert!(m.rehypothecation_cva_surcharge_bps > 1.0);
        assert!(m.total_rehypothecated_cva_bps > m.segregated_collateral_cva_bps);
        assert!(m.cva_mitigation_efficiency > 0.60 && m.cva_mitigation_efficiency < 0.90);

        use ql_ad::Dual;
        let spec_d = BcppCollateralRehypothecationCvaSpec {
            uncollateralized_epe: Dual::<5>::variable(0.085, 0),
            collateralization_fraction: Dual::<5>::variable(0.80, 1),
            rehypothecation_fraction: Dual::<5>::variable(0.65, 2),
            overcollateralization_ratio: Dual::<5>::variable(0.15, 3),
            counterparty_hazard_rate: Dual::<5>::variable(0.025, 4),
            maturity_years: Dual::<5>::from_value(4.0),
        };
        let md = evaluate_brigo_capponi_pallavicini_papatheodorou_collateral_cva(&spec_d);
        assert!(
            (md.total_rehypothecated_cva_bps.val - m.total_rehypothecated_cva_bps).abs() < 1e-12
        );
        assert!(
            md.total_rehypothecated_cva_bps
                .d
                .iter()
                .all(|v| v.abs() > 1e-6)
        );
    }
}

#[cfg(test)]
mod evaluate_crepey_song_immersion_beyond_wrong_way_xva_tests {
    use super::*;

    #[test]
    fn test_crepey_song_immersion_beyond_wrong_way_xva_ad_and_invariants() {
        let spec = CrepeySongImmersionBeyondXvaSpec {
            pre_default_epe: 100.0,
            default_exposure_jump_ratio: 0.35,
            counterparty_hazard_rate: 0.025,
            funding_spread: 0.0085,
            counterparty_lgd: 0.60,
            maturity_years: 4.0,
        };
        let m = evaluate_crepey_song_immersion_beyond_wrong_way_xva(&spec);
        assert!(m.immersion_baseline_cva > 4.0);
        assert!(m.non_immersion_wwr_surcharge > 1.0);
        assert!(m.survival_weighted_fva > 2.0);
        assert!(m.total_beyond_immersion_xva > m.immersion_baseline_cva);

        use ql_ad::Dual;
        let spec_d = CrepeySongImmersionBeyondXvaSpec {
            pre_default_epe: Dual::<5>::variable(100.0, 0),
            default_exposure_jump_ratio: Dual::<5>::variable(0.35, 1),
            counterparty_hazard_rate: Dual::<5>::variable(0.025, 2),
            funding_spread: Dual::<5>::variable(0.0085, 3),
            counterparty_lgd: Dual::<5>::variable(0.60, 4),
            maturity_years: Dual::<5>::from_value(4.0),
        };
        let md = evaluate_crepey_song_immersion_beyond_wrong_way_xva(&spec_d);
        assert!((md.total_beyond_immersion_xva.val - m.total_beyond_immersion_xva).abs() < 1e-12);
        assert!(
            md.total_beyond_immersion_xva
                .d
                .iter()
                .all(|v| v.abs() > 1e-6)
        );
    }
}

#[cfg(test)]
mod evaluate_lou_economic_value_of_collateral_xva_tests {
    use super::*;

    #[test]
    fn test_lou_economic_value_of_collateral_xva_ad_and_invariants() {
        let spec = LouEconomicCollateralValueSpec {
            expected_collateral_balance: 100.0,
            ois_rate: 0.035,
            csa_collateral_rate: 0.037,
            bank_funding_spread: 0.0095,
            collateral_encumbrance_haircut: 0.20,
            maturity_years: 4.0,
        };
        let m = evaluate_lou_economic_value_of_collateral_xva(&spec);
        assert!(m.economic_collateral_discount_rate > spec.ois_rate);
        assert!(m.net_collateral_funding_benefit > m.csa_remuneration_cost);
        assert!(m.economic_value_of_collateral > 1.0);

        use ql_ad::Dual;
        let spec_d = LouEconomicCollateralValueSpec {
            expected_collateral_balance: Dual::<5>::variable(100.0, 0),
            ois_rate: Dual::<5>::variable(0.035, 1),
            csa_collateral_rate: Dual::<5>::variable(0.037, 2),
            bank_funding_spread: Dual::<5>::variable(0.0095, 3),
            collateral_encumbrance_haircut: Dual::<5>::variable(0.20, 4),
            maturity_years: Dual::<5>::from_value(4.0),
        };
        let md = evaluate_lou_economic_value_of_collateral_xva(&spec_d);
        assert!(
            (md.economic_value_of_collateral.val - m.economic_value_of_collateral).abs() < 1e-12
        );
        assert!(
            md.economic_value_of_collateral
                .d
                .iter()
                .all(|v| v.abs() > 1e-6)
        );
    }
}

#[cfg(test)]
mod gregory_two_faced_bilateral_cva_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn gregory_two_faced_bilateral_cva_invariants_and_ad_parity() {
        let x0 = [0.075_f64, 0.068, 0.024, 0.016, 0.28, 5.0];
        let mk = |v: [f64; 6]| GregoryTwoFacedBilateralCvaSpec {
            expected_positive_exposure: v[0],
            expected_negative_exposure: v[1],
            counterparty_hazard_rate: v[2],
            institution_hazard_rate: v[3],
            default_correlation: v[4],
            maturity_years: v[5],
        };
        let base = evaluate_gregory_two_faced_bilateral_counterparty_cva(&mk(x0));
        assert!(base.bilateral_survival_cva_bps > 0.0);
        assert!(base.bilateral_survival_dva_bps > 0.0);
        assert!(base.survival_contingency_offset_bps > 0.0);
        assert!(base.net_bilateral_cva_bps > 0.0);

        let mut hi_own = x0;
        hi_own[3] = 0.035;
        let r_own = evaluate_gregory_two_faced_bilateral_counterparty_cva(&mk(hi_own));
        assert!(r_own.bilateral_survival_dva_bps > base.bilateral_survival_dva_bps);
        assert!(r_own.net_bilateral_cva_bps < base.net_bilateral_cva_bps);

        let dual_spec = GregoryTwoFacedBilateralCvaSpec {
            expected_positive_exposure: Dual::<6>::variable(x0[0], 0),
            expected_negative_exposure: Dual::<6>::variable(x0[1], 1),
            counterparty_hazard_rate: Dual::<6>::variable(x0[2], 2),
            institution_hazard_rate: Dual::<6>::variable(x0[3], 3),
            default_correlation: Dual::<6>::variable(x0[4], 4),
            maturity_years: Dual::<6>::variable(x0[5], 5),
        };
        let ad = evaluate_gregory_two_faced_bilateral_counterparty_cva(&dual_spec);
        let h = 1e-6;
        for i in 0..6 {
            let mut xp = x0;
            let mut xm = x0;
            xp[i] += h;
            xm[i] -= h;
            let yp = evaluate_gregory_two_faced_bilateral_counterparty_cva(&mk(xp))
                .net_bilateral_cva_bps;
            let ym = evaluate_gregory_two_faced_bilateral_counterparty_cva(&mk(xm))
                .net_bilateral_cva_bps;
            let fd = (yp - ym) / (2.0 * h);
            assert!(ad.net_bilateral_cva_bps.d[i].abs() > 1e-9);
            assert!((ad.net_bilateral_cva_bps.d[i] - fd).abs() < 1e-4);
        }
    }
}

#[cfg(test)]
mod lomibao_zhu_conditional_bridge_cva_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn lomibao_zhu_conditional_bridge_cva_invariants_and_ad_parity() {
        let x0 = [12.5_f64, 8.0, 0.26, 0.022, 0.60, 2.0];
        let mk = |v: [f64; 6]| LomibaoZhuConditionalBridgeCvaSpec {
            terminal_node_exposure: v[0],
            initial_node_exposure: v[1],
            bridge_exposure_volatility: v[2],
            counterparty_hazard_rate: v[3],
            loss_given_default: v[4],
            bridge_horizon_years: v[5],
        };
        let base = evaluate_lomibao_zhu_conditional_valuation_bridge_cva(&mk(x0));
        assert!(base.bridge_convexity_epe_increment > 0.0);
        assert!(base.midpoint_bridge_epe > 0.5 * (x0[0] + x0[1]));
        assert!(base.conditional_bridge_cva > 0.0);

        let mut hi_vol = x0;
        hi_vol[2] = 0.42;
        let r_vol = evaluate_lomibao_zhu_conditional_valuation_bridge_cva(&mk(hi_vol));
        assert!(r_vol.conditional_bridge_cva > base.conditional_bridge_cva);

        let dual_spec = LomibaoZhuConditionalBridgeCvaSpec {
            terminal_node_exposure: Dual::<6>::variable(x0[0], 0),
            initial_node_exposure: Dual::<6>::variable(x0[1], 1),
            bridge_exposure_volatility: Dual::<6>::variable(x0[2], 2),
            counterparty_hazard_rate: Dual::<6>::variable(x0[3], 3),
            loss_given_default: Dual::<6>::variable(x0[4], 4),
            bridge_horizon_years: Dual::<6>::variable(x0[5], 5),
        };
        let ad = evaluate_lomibao_zhu_conditional_valuation_bridge_cva(&dual_spec);
        let h = 1e-6;
        for i in 0..6 {
            let mut xp = x0;
            let mut xm = x0;
            xp[i] += h;
            xm[i] -= h;
            let yp = evaluate_lomibao_zhu_conditional_valuation_bridge_cva(&mk(xp))
                .conditional_bridge_cva;
            let ym = evaluate_lomibao_zhu_conditional_valuation_bridge_cva(&mk(xm))
                .conditional_bridge_cva;
            let fd = (yp - ym) / (2.0 * h);
            assert!(ad.conditional_bridge_cva.d[i].abs() > 1e-9);
            assert!((ad.conditional_bridge_cva.d[i] - fd).abs() < 1e-5);
        }
    }
}

#[cfg(test)]
mod kenyon_post_crisis_basis_xva_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn kenyon_post_crisis_basis_xva_invariants_and_ad_parity() {
        let x0 = [0.034_f64, 0.0042, 0.0028, 0.62, 0.025, 5.0];
        let mk = |v: [f64; 6]| KenyonPostCrisisBasisXvaSpec {
            ois_discount_rate: v[0],
            libor_ois_basis_spread: v[1],
            basis_spread_volatility: v[2],
            basis_hazard_correlation: v[3],
            counterparty_hazard_rate: v[4],
            maturity_years: v[5],
        };
        let base = evaluate_kenyon_post_crisis_stochastic_basis_xva(&mk(x0));
        assert!(base.deterministic_basis_exposure_bps > 0.0);
        assert!(base.basis_wrong_way_cva_surcharge_bps > 0.0);
        assert!(base.total_stochastic_basis_xva_bps > 0.0);

        let mut hi_rho = x0;
        hi_rho[3] = 0.85;
        let r_rho = evaluate_kenyon_post_crisis_stochastic_basis_xva(&mk(hi_rho));
        assert!(r_rho.total_stochastic_basis_xva_bps > base.total_stochastic_basis_xva_bps);

        let dual_spec = KenyonPostCrisisBasisXvaSpec {
            ois_discount_rate: Dual::<6>::variable(x0[0], 0),
            libor_ois_basis_spread: Dual::<6>::variable(x0[1], 1),
            basis_spread_volatility: Dual::<6>::variable(x0[2], 2),
            basis_hazard_correlation: Dual::<6>::variable(x0[3], 3),
            counterparty_hazard_rate: Dual::<6>::variable(x0[4], 4),
            maturity_years: Dual::<6>::variable(x0[5], 5),
        };
        let ad = evaluate_kenyon_post_crisis_stochastic_basis_xva(&dual_spec);
        let h = 1e-6;
        for i in 0..6 {
            let mut xp = x0;
            let mut xm = x0;
            xp[i] += h;
            xm[i] -= h;
            let yp = evaluate_kenyon_post_crisis_stochastic_basis_xva(&mk(xp))
                .total_stochastic_basis_xva_bps;
            let ym = evaluate_kenyon_post_crisis_stochastic_basis_xva(&mk(xm))
                .total_stochastic_basis_xva_bps;
            let fd = (yp - ym) / (2.0 * h);
            assert!(ad.total_stochastic_basis_xva_bps.d[i].abs() > 1e-9);
            assert!((ad.total_stochastic_basis_xva_bps.d[i] - fd).abs() < 1e-4);
        }
    }
}

#[cfg(test)]
mod bielecki_crepey_markovian_bsde_xva_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn bielecki_crepey_markovian_bsde_xva_invariants_and_ad_parity() {
        let x0 = [18.0_f64, 0.65, 0.0085, 0.022, 0.032, 4.0];
        let mk = |v: [f64; 6]| BieleckiCrepeyMarkovianBsdeXvaSpec {
            clean_exposure_value: v[0],
            csa_collateralization_ratio: v[1],
            asymmetric_funding_spread: v[2],
            counterparty_default_intensity: v[3],
            unhedged_jump_residual_variance: v[4],
            maturity_years: v[5],
        };
        let base = evaluate_bielecki_crepey_markovian_bsde_bilateral_xva(&mk(x0));
        assert!(base.markovian_gap_cva > 0.0);
        assert!(base.asymmetric_bsde_funding_cost > 0.0);
        assert!(base.total_markovian_bsde_xva > base.markovian_gap_cva);

        let mut higher_csa = x0;
        higher_csa[1] = 0.85;
        let r_csa = evaluate_bielecki_crepey_markovian_bsde_bilateral_xva(&mk(higher_csa));
        assert!(r_csa.total_markovian_bsde_xva < base.total_markovian_bsde_xva);

        let dual_spec = BieleckiCrepeyMarkovianBsdeXvaSpec {
            clean_exposure_value: Dual::<6>::variable(x0[0], 0),
            csa_collateralization_ratio: Dual::<6>::variable(x0[1], 1),
            asymmetric_funding_spread: Dual::<6>::variable(x0[2], 2),
            counterparty_default_intensity: Dual::<6>::variable(x0[3], 3),
            unhedged_jump_residual_variance: Dual::<6>::variable(x0[4], 4),
            maturity_years: Dual::<6>::variable(x0[5], 5),
        };
        let ad = evaluate_bielecki_crepey_markovian_bsde_bilateral_xva(&dual_spec);
        let h = 1e-6;
        for i in 0..6 {
            let mut xp = x0;
            let mut xm = x0;
            xp[i] += h;
            xm[i] -= h;
            let yp = evaluate_bielecki_crepey_markovian_bsde_bilateral_xva(&mk(xp))
                .total_markovian_bsde_xva;
            let ym = evaluate_bielecki_crepey_markovian_bsde_bilateral_xva(&mk(xm))
                .total_markovian_bsde_xva;
            let fd = (yp - ym) / (2.0 * h);
            assert!(ad.total_markovian_bsde_xva.d[i].abs() > 1e-9);
            assert!((ad.total_markovian_bsde_xva.d[i] - fd).abs() < 1e-4);
        }
    }
}

#[cfg(test)]
mod ruiz_xva_desk_wrong_way_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn ruiz_xva_desk_wrong_way_invariants_and_ad_parity() {
        let x0 = [14.5_f64, 8.2, 0.024, 0.55, 0.48, 5.0];
        let mk = |v: [f64; 6]| RuizXvaDeskWrongWaySpec {
            independent_baseline_epe: v[0],
            exposure_profile_volatility: v[1],
            counterparty_hazard_rate: v[2],
            credit_hazard_log_volatility: v[3],
            market_credit_correlation: v[4],
            maturity_years: v[5],
        };
        let base = evaluate_ruiz_xva_desk_dynamic_wrong_way_multiplier(&mk(x0));
        assert!(base.independent_baseline_cva > 0.0);
        assert!(base.dynamic_wwr_alpha_multiplier > 1.0);
        assert!(base.wrong_way_cva_surcharge > 0.0);

        let mut hi_rho = x0;
        hi_rho[4] = 0.80;
        let r_rho = evaluate_ruiz_xva_desk_dynamic_wrong_way_multiplier(&mk(hi_rho));
        assert!(r_rho.dynamic_wwr_alpha_multiplier > base.dynamic_wwr_alpha_multiplier);

        let dual_spec = RuizXvaDeskWrongWaySpec {
            independent_baseline_epe: Dual::<6>::variable(x0[0], 0),
            exposure_profile_volatility: Dual::<6>::variable(x0[1], 1),
            counterparty_hazard_rate: Dual::<6>::variable(x0[2], 2),
            credit_hazard_log_volatility: Dual::<6>::variable(x0[3], 3),
            market_credit_correlation: Dual::<6>::variable(x0[4], 4),
            maturity_years: Dual::<6>::variable(x0[5], 5),
        };
        let ad = evaluate_ruiz_xva_desk_dynamic_wrong_way_multiplier(&dual_spec);
        let h = 1e-6;
        for i in 0..6 {
            let mut xp = x0;
            let mut xm = x0;
            xp[i] += h;
            xm[i] -= h;
            let yp =
                evaluate_ruiz_xva_desk_dynamic_wrong_way_multiplier(&mk(xp)).total_wrong_way_cva;
            let ym =
                evaluate_ruiz_xva_desk_dynamic_wrong_way_multiplier(&mk(xm)).total_wrong_way_cva;
            let fd = (yp - ym) / (2.0 * h);
            assert!(ad.total_wrong_way_cva.d[i].abs() > 1e-9);
            assert!((ad.total_wrong_way_cva.d[i] - fd).abs() < 1e-4);
        }
    }
}

#[cfg(test)]
mod canabarro_duffie_loan_equivalent_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn canabarro_duffie_loan_equivalent_invariants_and_ad_parity() {
        let x0 = [12.0_f64, 16.5, 0.32, 0.0185, 5.0];
        let mk = |v: [f64; 5]| CanabarroDuffieLoanEquivalentSpec {
            current_replacement_value: v[0],
            exposure_diffusion_volatility: v[1],
            portfolio_granularity_correlation: v[2],
            counterparty_credit_spread: v[3],
            maturity_years: v[4],
        };
        let base = evaluate_canabarro_duffie_epe_alpha_loan_equivalent_cva(&mk(x0));
        assert!(base.time_averaged_epe > x0[0]);
        assert!(base.canabarro_duffie_alpha_factor > 1.05);
        assert!(base.canabarro_duffie_cva_charge > 0.0);

        let mut hi_vol = x0;
        hi_vol[1] = 24.0;
        let r_vol = evaluate_canabarro_duffie_epe_alpha_loan_equivalent_cva(&mk(hi_vol));
        assert!(r_vol.loan_equivalent_exposure > base.loan_equivalent_exposure);

        let dual_spec = CanabarroDuffieLoanEquivalentSpec {
            current_replacement_value: Dual::<5>::variable(x0[0], 0),
            exposure_diffusion_volatility: Dual::<5>::variable(x0[1], 1),
            portfolio_granularity_correlation: Dual::<5>::variable(x0[2], 2),
            counterparty_credit_spread: Dual::<5>::variable(x0[3], 3),
            maturity_years: Dual::<5>::variable(x0[4], 4),
        };
        let ad = evaluate_canabarro_duffie_epe_alpha_loan_equivalent_cva(&dual_spec);
        let h = 1e-6;
        for i in 0..5 {
            let mut xp = x0;
            let mut xm = x0;
            xp[i] += h;
            xm[i] -= h;
            let yp = evaluate_canabarro_duffie_epe_alpha_loan_equivalent_cva(&mk(xp))
                .canabarro_duffie_cva_charge;
            let ym = evaluate_canabarro_duffie_epe_alpha_loan_equivalent_cva(&mk(xm))
                .canabarro_duffie_cva_charge;
            let fd = (yp - ym) / (2.0 * h);
            assert!(ad.canabarro_duffie_cva_charge.d[i].abs() > 1e-9);
            assert!((ad.canabarro_duffie_cva_charge.d[i] - fd).abs() < 1e-4);
        }
    }
}

#[cfg(test)]
mod de_prisco_rosen_exposure_bridge_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn de_prisco_rosen_exposure_bridge_invariants_and_ad_parity() {
        let x0 = [15.0_f64, 6.5, 9.2, 0.04, 0.022];
        let mk = |v: [f64; 5]| DePriscoRosenExposureBridgeSpec {
            coarse_grid_epe: v[0],
            intermediate_cashflow_spike: v[1],
            bridge_exposure_volatility: v[2],
            settlement_grace_period_years: v[3],
            counterparty_hazard_rate: v[4],
        };
        let base = evaluate_de_prisco_rosen_stochastic_exposure_bridge_cva(&mk(x0));
        assert!(base.bridge_exposure_increment > 0.0);
        assert!(base.bridge_corrected_epe > x0[0]);
        assert!(base.coarse_grid_cva_underestimation_pct > 5.0);

        let mut hi_sp = x0;
        hi_sp[1] = 11.0;
        let r_sp = evaluate_de_prisco_rosen_stochastic_exposure_bridge_cva(&mk(hi_sp));
        assert!(r_sp.bridge_adjusted_cva > base.bridge_adjusted_cva);

        let dual_spec = DePriscoRosenExposureBridgeSpec {
            coarse_grid_epe: Dual::<5>::variable(x0[0], 0),
            intermediate_cashflow_spike: Dual::<5>::variable(x0[1], 1),
            bridge_exposure_volatility: Dual::<5>::variable(x0[2], 2),
            settlement_grace_period_years: Dual::<5>::variable(x0[3], 3),
            counterparty_hazard_rate: Dual::<5>::variable(x0[4], 4),
        };
        let ad = evaluate_de_prisco_rosen_stochastic_exposure_bridge_cva(&dual_spec);
        let h = 1e-6;
        for i in 0..5 {
            let mut xp = x0;
            let mut xm = x0;
            xp[i] += h;
            xm[i] -= h;
            let yp = evaluate_de_prisco_rosen_stochastic_exposure_bridge_cva(&mk(xp))
                .bridge_adjusted_cva;
            let ym = evaluate_de_prisco_rosen_stochastic_exposure_bridge_cva(&mk(xm))
                .bridge_adjusted_cva;
            let fd = (yp - ym) / (2.0 * h);
            assert!(ad.bridge_adjusted_cva.d[i].abs() > 1e-9);
            assert!((ad.bridge_adjusted_cva.d[i] - fd).abs() < 1e-4);
        }
    }
}

#[cfg(test)]
mod skoglund_chen_collateral_wwr_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn skoglund_chen_collateral_wwr_invariants_and_ad_parity() {
        let x0 = [24.0_f64, 2.5, 4.8, 0.52, 0.065];
        let mk = |v: [f64; 5]| SkoglundChenCollateralWwrSpec {
            uncollateralized_epe: v[0],
            csa_threshold_and_mta: v[1],
            mpor_exposure_volatility: v[2],
            wwr_default_exposure_coupling: v[3],
            counterparty_default_probability: v[4],
        };
        let base = evaluate_skoglund_chen_collateralized_wrong_way_risk_cva(&mk(x0));
        assert!(base.independent_collateralized_epe < x0[0]);
        assert!(base.collateralized_wwr_multiplier > 1.5);
        assert!(base.skoglund_chen_wwr_cva > 0.0);

        let mut hi_wwr = x0;
        hi_wwr[3] = 0.80;
        let r_w = evaluate_skoglund_chen_collateralized_wrong_way_risk_cva(&mk(hi_wwr));
        assert!(r_w.skoglund_chen_wwr_cva > base.skoglund_chen_wwr_cva);

        let dual_spec = SkoglundChenCollateralWwrSpec {
            uncollateralized_epe: Dual::<5>::variable(x0[0], 0),
            csa_threshold_and_mta: Dual::<5>::variable(x0[1], 1),
            mpor_exposure_volatility: Dual::<5>::variable(x0[2], 2),
            wwr_default_exposure_coupling: Dual::<5>::variable(x0[3], 3),
            counterparty_default_probability: Dual::<5>::variable(x0[4], 4),
        };
        let ad = evaluate_skoglund_chen_collateralized_wrong_way_risk_cva(&dual_spec);
        let h = 1e-6;
        for i in 0..5 {
            let mut xp = x0;
            let mut xm = x0;
            xp[i] += h;
            xm[i] -= h;
            let yp = evaluate_skoglund_chen_collateralized_wrong_way_risk_cva(&mk(xp))
                .skoglund_chen_wwr_cva;
            let ym = evaluate_skoglund_chen_collateralized_wrong_way_risk_cva(&mk(xm))
                .skoglund_chen_wwr_cva;
            let fd = (yp - ym) / (2.0 * h);
            assert!(ad.skoglund_chen_wwr_cva.d[i].abs() > 1e-9);
            assert!((ad.skoglund_chen_wwr_cva.d[i] - fd).abs() < 1e-5);
        }
    }
}

#[cfg(test)]
mod redon_stochastic_hazard_wwr_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn redon_stochastic_hazard_wwr_invariants_and_ad_parity() {
        let x0 = [18.0_f64, 0.55, 0.42, 0.48, 0.025];
        let mk = |v: [f64; 5]| RedonStochasticHazardWwrSpec {
            unconditional_epe: v[0],
            hazard_intensity_volatility: v[1],
            exposure_relative_volatility: v[2],
            exposure_hazard_correlation: v[3],
            baseline_hazard_rate: v[4],
        };
        let base = evaluate_redon_stochastic_hazard_exposure_wrong_way_cva(&mk(x0));
        assert!(base.conditional_epe_wwr_multiplier > 1.0);
        assert!(base.default_conditional_epe > x0[0]);
        assert!(base.redon_wrong_way_cva > base.independent_cva_benchmark);

        let mut zero_rho = x0;
        zero_rho[3] = 0.0;
        let r0 = evaluate_redon_stochastic_hazard_exposure_wrong_way_cva(&mk(zero_rho));
        assert!((r0.conditional_epe_wwr_multiplier - 1.0).abs() < 1e-12);

        let dual_spec = RedonStochasticHazardWwrSpec {
            unconditional_epe: Dual::<5>::variable(x0[0], 0),
            hazard_intensity_volatility: Dual::<5>::variable(x0[1], 1),
            exposure_relative_volatility: Dual::<5>::variable(x0[2], 2),
            exposure_hazard_correlation: Dual::<5>::variable(x0[3], 3),
            baseline_hazard_rate: Dual::<5>::variable(x0[4], 4),
        };
        let ad = evaluate_redon_stochastic_hazard_exposure_wrong_way_cva(&dual_spec);
        let h = 1e-6;
        for i in 0..5 {
            let mut xp = x0;
            let mut xm = x0;
            xp[i] += h;
            xm[i] -= h;
            let yp = evaluate_redon_stochastic_hazard_exposure_wrong_way_cva(&mk(xp))
                .redon_wrong_way_cva;
            let ym = evaluate_redon_stochastic_hazard_exposure_wrong_way_cva(&mk(xm))
                .redon_wrong_way_cva;
            let fd = (yp - ym) / (2.0 * h);
            assert!(ad.redon_wrong_way_cva.d[i].abs() > 1e-9);
            assert!((ad.redon_wrong_way_cva.d[i] - fd).abs() < 1e-4);
        }
    }
}

#[cfg(test)]
mod sorensen_bollier_swap_default_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn sorensen_bollier_swap_default_invariants_and_ad_parity() {
        let x0 = [0.042_f64, 0.040, 0.22, 0.016, 0.009];
        let mk = |v: [f64; 5]| SorensenBollierSwapDefaultSpec {
            forward_par_swap_rate: v[0],
            contract_swap_coupon: v[1],
            swap_rate_volatility: v[2],
            counterparty_hazard_rate: v[3],
            own_institution_hazard_rate: v[4],
        };
        let base = evaluate_sorensen_bollier_swap_default_replacement_cva(&mk(x0));
        assert!(
            base.payer_swaption_replacement_value_pct
                > base.receiver_swaption_replacement_value_pct
        );
        assert!(base.unilateral_swap_cva_bps > 0.0);

        let mut hi_vol = x0;
        hi_vol[2] = 0.30;
        let r_vol = evaluate_sorensen_bollier_swap_default_replacement_cva(&mk(hi_vol));
        assert!(r_vol.unilateral_swap_cva_bps > base.unilateral_swap_cva_bps);

        let dual_spec = SorensenBollierSwapDefaultSpec {
            forward_par_swap_rate: Dual::<5>::variable(x0[0], 0),
            contract_swap_coupon: Dual::<5>::variable(x0[1], 1),
            swap_rate_volatility: Dual::<5>::variable(x0[2], 2),
            counterparty_hazard_rate: Dual::<5>::variable(x0[3], 3),
            own_institution_hazard_rate: Dual::<5>::variable(x0[4], 4),
        };
        let ad = evaluate_sorensen_bollier_swap_default_replacement_cva(&dual_spec);
        let h = 1e-6;
        for i in 0..5 {
            let mut xp = x0;
            let mut xm = x0;
            xp[i] += h;
            xm[i] -= h;
            let yp = evaluate_sorensen_bollier_swap_default_replacement_cva(&mk(xp))
                .bilateral_net_swap_cva_bps;
            let ym = evaluate_sorensen_bollier_swap_default_replacement_cva(&mk(xm))
                .bilateral_net_swap_cva_bps;
            let fd = (yp - ym) / (2.0 * h);
            assert!((ad.bilateral_net_swap_cva_bps.d[i] - fd).abs() < 1e-4);
        }
    }
}

#[cfg(test)]
mod li_mercurio_jump_at_default_wwr_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn li_mercurio_jump_at_default_wwr_invariants_and_ad_parity() {
        let x0 = [14.0_f64, 0.38, 0.022, 0.42, 0.60];
        let mk = |v: [f64; 5]| LiMercurioJumpAtDefaultWwrSpec {
            baseline_pre_default_epe: v[0],
            jump_at_default_proportion: v[1],
            pre_default_hazard_rate: v[2],
            diffusive_exposure_credit_correlation: v[3],
            loss_given_default: v[4],
        };
        let base = evaluate_li_mercurio_jumping_with_default_wrong_way_cva(&mk(x0));
        assert!(base.conditional_default_time_epe > x0[0]);
        assert!(base.jump_at_default_cva_surcharge > 0.0);
        assert!(base.total_jumping_with_default_cva > base.diffusive_wwr_cva_component);

        let mut hi_j = x0;
        hi_j[1] = 0.55;
        let r_j = evaluate_li_mercurio_jumping_with_default_wrong_way_cva(&mk(hi_j));
        assert!(r_j.total_jumping_with_default_cva > base.total_jumping_with_default_cva);

        let dual_spec = LiMercurioJumpAtDefaultWwrSpec {
            baseline_pre_default_epe: Dual::<5>::variable(x0[0], 0),
            jump_at_default_proportion: Dual::<5>::variable(x0[1], 1),
            pre_default_hazard_rate: Dual::<5>::variable(x0[2], 2),
            diffusive_exposure_credit_correlation: Dual::<5>::variable(x0[3], 3),
            loss_given_default: Dual::<5>::variable(x0[4], 4),
        };
        let ad = evaluate_li_mercurio_jumping_with_default_wrong_way_cva(&dual_spec);
        let h = 1e-6;
        for i in 0..5 {
            let mut xp = x0;
            let mut xm = x0;
            xp[i] += h;
            xm[i] -= h;
            let yp = evaluate_li_mercurio_jumping_with_default_wrong_way_cva(&mk(xp))
                .total_jumping_with_default_cva;
            let ym = evaluate_li_mercurio_jumping_with_default_wrong_way_cva(&mk(xm))
                .total_jumping_with_default_cva;
            let fd = (yp - ym) / (2.0 * h);
            assert!((ad.total_jumping_with_default_cva.d[i] - fd).abs() < 1e-5);
        }
    }
}

#[cfg(test)]
mod jarrow_yu_primary_secondary_contagion_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn jarrow_yu_primary_secondary_contagion_invariants_and_ad_parity() {
        let x0 = [0.025_f64, 0.018, 0.065, 5.0, 20.0];
        let mk = |v: [f64; 5]| JarrowYuPrimarySecondaryContagionSpec {
            primary_firm_hazard_rate: v[0],
            secondary_firm_baseline_hazard: v[1],
            contagion_hazard_jump: v[2],
            contract_maturity_years: v[3],
            reference_exposure: v[4],
        };
        let base = evaluate_jarrow_yu_primary_secondary_contagion_counterparty_cva(&mk(x0));
        assert!(
            base.secondary_unconditional_survival_prob > 0.0
                && base.secondary_unconditional_survival_prob < 1.0
        );
        assert!(base.contagion_default_prob_increment > 0.0);
        assert!(base.contagion_spread_surcharge_bps > 0.0);

        let mut hi_dl = x0;
        hi_dl[2] = 0.11;
        let r_dl = evaluate_jarrow_yu_primary_secondary_contagion_counterparty_cva(&mk(hi_dl));
        assert!(r_dl.jarrow_yu_contagion_cva > base.jarrow_yu_contagion_cva);

        let dual_spec = JarrowYuPrimarySecondaryContagionSpec {
            primary_firm_hazard_rate: Dual::<5>::variable(x0[0], 0),
            secondary_firm_baseline_hazard: Dual::<5>::variable(x0[1], 1),
            contagion_hazard_jump: Dual::<5>::variable(x0[2], 2),
            contract_maturity_years: Dual::<5>::variable(x0[3], 3),
            reference_exposure: Dual::<5>::variable(x0[4], 4),
        };
        let ad = evaluate_jarrow_yu_primary_secondary_contagion_counterparty_cva(&dual_spec);
        let h = 1e-6;
        for i in 0..5 {
            let mut xp = x0;
            let mut xm = x0;
            xp[i] += h;
            xm[i] -= h;
            let yp = evaluate_jarrow_yu_primary_secondary_contagion_counterparty_cva(&mk(xp))
                .jarrow_yu_contagion_cva;
            let ym = evaluate_jarrow_yu_primary_secondary_contagion_counterparty_cva(&mk(xm))
                .jarrow_yu_contagion_cva;
            let fd = (yp - ym) / (2.0 * h);
            assert!((ad.jarrow_yu_contagion_cva.d[i] - fd).abs() < 1e-5);
        }
    }
}

#[cfg(test)]
mod biffis_blake_pitotti_sun_longevity_cva_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn biffis_blake_pitotti_sun_longevity_cva_invariants_and_ad_parity() {
        let x0 = [4.2_f64, 1.5, 0.14, 0.022, 0.35];
        let mk = |v: [f64; 5]| BiffisBlakePitottiSunLongevitySwapCvaSpec {
            uncollateralized_longevity_epe_pct: v[0],
            csa_collateral_threshold_pct: v[1],
            longevity_improvement_volatility: v[2],
            counterparty_hazard_rate: v[3],
            longevity_credit_wwr_correlation: v[4],
        };
        let base = evaluate_biffis_blake_pitotti_sun_collateralized_longevity_swap_cva(&mk(x0));
        assert!(base.collateral_mitigated_epe_pct < x0[0]);
        assert!(base.collateralized_longevity_cva_bps < base.uncollateralized_longevity_cva_bps);
        assert!(base.total_collateral_and_cva_cost_bps > base.collateralized_longevity_cva_bps);

        let mut hi_h = x0;
        hi_h[1] = 3.5;
        let r_h = evaluate_biffis_blake_pitotti_sun_collateralized_longevity_swap_cva(&mk(hi_h));
        assert!(r_h.collateralized_longevity_cva_bps > base.collateralized_longevity_cva_bps);

        let dual_spec = BiffisBlakePitottiSunLongevitySwapCvaSpec {
            uncollateralized_longevity_epe_pct: Dual::<5>::variable(x0[0], 0),
            csa_collateral_threshold_pct: Dual::<5>::variable(x0[1], 1),
            longevity_improvement_volatility: Dual::<5>::variable(x0[2], 2),
            counterparty_hazard_rate: Dual::<5>::variable(x0[3], 3),
            longevity_credit_wwr_correlation: Dual::<5>::variable(x0[4], 4),
        };
        let ad = evaluate_biffis_blake_pitotti_sun_collateralized_longevity_swap_cva(&dual_spec);
        let h = 1e-6;
        for i in 0..5 {
            let mut xp = x0;
            let mut xm = x0;
            xp[i] += h;
            xm[i] -= h;
            let yp = evaluate_biffis_blake_pitotti_sun_collateralized_longevity_swap_cva(&mk(xp))
                .total_collateral_and_cva_cost_bps;
            let ym = evaluate_biffis_blake_pitotti_sun_collateralized_longevity_swap_cva(&mk(xm))
                .total_collateral_and_cva_cost_bps;
            let fd = (yp - ym) / (2.0 * h);
            assert!((ad.total_collateral_and_cva_cost_bps.d[i] - fd).abs() < 1e-4);
        }
    }
}

#[cfg(test)]
mod picoult_loan_equivalent_cva_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn picoult_loan_equivalent_cva_invariants_and_ad_parity() {
        let x0 = [16.5_f64, 42.0, 1.40, 145.0, 4.2];
        let mk = |v: [f64; 5]| PicoultLoanEquivalentCvaSpec {
            expected_positive_exposure: v[0],
            peak_potential_future_exposure: v[1],
            loan_equivalent_alpha_multiplier: v[2],
            counterparty_cds_spread_bps: v[3],
            effective_risky_duration: v[4],
        };
        let base = evaluate_picoult_calibrated_loan_equivalent_exposure_cva(&mk(x0));
        assert!(base.calibrated_loan_equivalent_exposure > x0[0]);
        assert!(base.picoult_market_cva > 0.0);
        assert!(base.total_cva_and_capital_charge > base.picoult_market_cva);

        let mut hi_s = x0;
        hi_s[3] = 220.0;
        let r_s = evaluate_picoult_calibrated_loan_equivalent_exposure_cva(&mk(hi_s));
        assert!(r_s.picoult_market_cva > base.picoult_market_cva);

        let dual_spec = PicoultLoanEquivalentCvaSpec {
            expected_positive_exposure: Dual::<5>::variable(x0[0], 0),
            peak_potential_future_exposure: Dual::<5>::variable(x0[1], 1),
            loan_equivalent_alpha_multiplier: Dual::<5>::variable(x0[2], 2),
            counterparty_cds_spread_bps: Dual::<5>::variable(x0[3], 3),
            effective_risky_duration: Dual::<5>::variable(x0[4], 4),
        };
        let ad = evaluate_picoult_calibrated_loan_equivalent_exposure_cva(&dual_spec);
        let h = 1e-6;
        for i in 0..5 {
            let mut xp = x0;
            let mut xm = x0;
            xp[i] += h;
            xm[i] -= h;
            let yp = evaluate_picoult_calibrated_loan_equivalent_exposure_cva(&mk(xp))
                .total_cva_and_capital_charge;
            let ym = evaluate_picoult_calibrated_loan_equivalent_exposure_cva(&mk(xm))
                .total_cva_and_capital_charge;
            let fd = (yp - ym) / (2.0 * h);
            assert!((ad.total_cva_and_capital_charge.d[i] - fd).abs() < 1e-5);
        }
    }
}

#[cfg(test)]
mod cooper_mello_risky_swap_wealth_transfer_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn cooper_mello_risky_swap_wealth_transfer_invariants_and_ad_parity() {
        let base = [0.042_f64, 165.0, 0.22, -0.25, 0.45];
        let mk = |v: [f64; 5]| CooperMelloRiskySwapWealthTransferSpec {
            risk_free_swap_rate: v[0],
            risky_bond_credit_spread_bps: v[1],
            swap_rate_volatility: v[2],
            firm_rate_correlation: v[3],
            bondholder_pari_passu_dilution_share: v[4],
        };
        let r0 = evaluate_cooper_mello_risky_swap_wealth_transfer_default_spread(&mk(base));
        // Cooper & Mello Theorem: swap credit spread is strictly less than risky bond spread
        assert!(r0.swap_to_bond_spread_ratio > 0.0 && r0.swap_to_bond_spread_ratio < 1.0);
        assert!(r0.bondholder_wealth_transfer_bps > 0.0);

        let mut hi_vol = base;
        hi_vol[2] = 0.34;
        let r_hi = evaluate_cooper_mello_risky_swap_wealth_transfer_default_spread(&mk(hi_vol));
        assert!(r_hi.equilibrium_swap_default_spread_bps > r0.equilibrium_swap_default_spread_bps);

        let dual_spec = CooperMelloRiskySwapWealthTransferSpec {
            risk_free_swap_rate: Dual::<5>::variable(base[0], 0),
            risky_bond_credit_spread_bps: Dual::<5>::variable(base[1], 1),
            swap_rate_volatility: Dual::<5>::variable(base[2], 2),
            firm_rate_correlation: Dual::<5>::variable(base[3], 3),
            bondholder_pari_passu_dilution_share: Dual::<5>::variable(base[4], 4),
        };
        let rd = evaluate_cooper_mello_risky_swap_wealth_transfer_default_spread(&dual_spec);
        let h = 1e-6;
        for i in 0..5 {
            let mut vp = base;
            let mut vm = base;
            vp[i] += h;
            vm[i] -= h;
            let fp = evaluate_cooper_mello_risky_swap_wealth_transfer_default_spread(&mk(vp))
                .equilibrium_swap_default_spread_bps;
            let fm = evaluate_cooper_mello_risky_swap_wealth_transfer_default_spread(&mk(vm))
                .equilibrium_swap_default_spread_bps;
            let fd = (fp - fm) / (2.0 * h);
            assert!(rd.equilibrium_swap_default_spread_bps.d[i].abs() > 1e-6);
            assert!((rd.equilibrium_swap_default_spread_bps.d[i] - fd).abs() < 1e-4);
        }
    }
}

#[cfg(test)]
mod lipton_sepp_structural_jump_cds_cva_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn lipton_sepp_structural_jump_cds_cva_invariants_and_ad_parity() {
        let base = [2.10_f64, 2.35, 0.42, 0.045, 25.0];
        let mk = |v: [f64; 5]| LiptonSeppStructuralJumpCdsCvaSpec {
            reference_distance_to_default: v[0],
            counterparty_distance_to_default: v[1],
            diffusive_asset_correlation: v[2],
            simultaneous_downward_jump_intensity: v[3],
            reference_cds_lgd_notional: v[4],
        };
        let r0 = evaluate_lipton_sepp_structural_correlated_jump_cds_cva(&mk(base));
        assert!(r0.cojump_wrong_way_cva_surcharge > 0.0);
        assert!(r0.total_structural_jump_cds_cva > r0.diffusive_structural_cds_cva);

        let mut hi_jump = base;
        hi_jump[3] = 0.095;
        let r_jmp = evaluate_lipton_sepp_structural_correlated_jump_cds_cva(&mk(hi_jump));
        assert!(r_jmp.total_structural_jump_cds_cva > r0.total_structural_jump_cds_cva);

        let dual_spec = LiptonSeppStructuralJumpCdsCvaSpec {
            reference_distance_to_default: Dual::<5>::variable(base[0], 0),
            counterparty_distance_to_default: Dual::<5>::variable(base[1], 1),
            diffusive_asset_correlation: Dual::<5>::variable(base[2], 2),
            simultaneous_downward_jump_intensity: Dual::<5>::variable(base[3], 3),
            reference_cds_lgd_notional: Dual::<5>::variable(base[4], 4),
        };
        let rd = evaluate_lipton_sepp_structural_correlated_jump_cds_cva(&dual_spec);
        let h = 1e-6;
        for i in 0..5 {
            let mut vp = base;
            let mut vm = base;
            vp[i] += h;
            vm[i] -= h;
            let fp = evaluate_lipton_sepp_structural_correlated_jump_cds_cva(&mk(vp))
                .total_structural_jump_cds_cva;
            let fm = evaluate_lipton_sepp_structural_correlated_jump_cds_cva(&mk(vm))
                .total_structural_jump_cds_cva;
            let fd = (fp - fm) / (2.0 * h);
            assert!(rd.total_structural_jump_cds_cva.d[i].abs() > 1e-9);
            assert!((rd.total_structural_jump_cds_cva.d[i] - fd).abs() < 1e-4);
        }
    }
}

#[cfg(test)]
mod hull_white_fva_dva_irrelevance_wedge_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn hull_white_fva_dva_irrelevance_wedge_invariants_and_ad_parity() {
        let base = [24.0_f64, 135.0, 90.0, 4.5, 0.35];
        let mk = |v: [f64; 5]| HullWhiteFvaDvaIrrelevanceWedgeSpec {
            expected_funding_exposure: v[0],
            dealer_total_funding_spread_bps: v[1],
            dealer_default_risk_spread_bps: v[2],
            effective_funding_maturity: v[3],
            dva2_accounting_offset_fraction: v[4],
        };
        let r0 = evaluate_hull_white_fva_dva_funding_spread_irrelevance_wedge(&mk(base));
        // Exact decomposition: Gross FVA = DVA2 + Pure Liquidity FVA
        assert!(
            (r0.gross_desk_fva_charge
                - (r0.dealer_default_dva2_benefit + r0.pure_liquidity_basis_fva))
                .abs()
                < 1e-12
        );
        assert!(r0.shareholder_economic_valuation_wedge > r0.pure_liquidity_basis_fva);

        let dual_spec = HullWhiteFvaDvaIrrelevanceWedgeSpec {
            expected_funding_exposure: Dual::<5>::variable(base[0], 0),
            dealer_total_funding_spread_bps: Dual::<5>::variable(base[1], 1),
            dealer_default_risk_spread_bps: Dual::<5>::variable(base[2], 2),
            effective_funding_maturity: Dual::<5>::variable(base[3], 3),
            dva2_accounting_offset_fraction: Dual::<5>::variable(base[4], 4),
        };
        let rd = evaluate_hull_white_fva_dva_funding_spread_irrelevance_wedge(&dual_spec);
        let h = 1e-6;
        for i in 0..5 {
            let mut vp = base;
            let mut vm = base;
            vp[i] += h;
            vm[i] -= h;
            let fp = evaluate_hull_white_fva_dva_funding_spread_irrelevance_wedge(&mk(vp))
                .shareholder_economic_valuation_wedge;
            let fm = evaluate_hull_white_fva_dva_funding_spread_irrelevance_wedge(&mk(vm))
                .shareholder_economic_valuation_wedge;
            let fd = (fp - fm) / (2.0 * h);
            assert!(rd.shareholder_economic_valuation_wedge.d[i].abs() > 1e-9);
            assert!((rd.shareholder_economic_valuation_wedge.d[i] - fd).abs() < 1e-4);
        }
    }
}

#[cfg(test)]
mod huge_lando_rating_based_swap_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn huge_lando_rating_based_swap_invariants_and_ad_parity() {
        let base = [180.0_f64, 45.0, 0.40, 85.0, 5.0];
        let mk = |v: [f64; 5]| HugeLandoRatingBasedSwapSpec {
            payer_default_intensity_bps: v[0],
            receiver_default_intensity_bps: v[1],
            rating_downgrade_trigger_intensity: v[2],
            swap_rate_volatility_bps: v[3],
            swap_maturity_years: v[4],
        };
        let r0 = evaluate_huge_lando_rating_based_two_sided_swap_credit(&mk(base));
        // Huge & Lando (1999): rating downgrade termination clause substantially compresses the bilateral swap spread
        assert!(r0.downgrade_clause_spread_reduction_bps > 0.0);
        assert!(r0.rating_adjusted_swap_spread_bps < r0.unmitigated_bilateral_swap_spread_bps);

        let dual_spec = HugeLandoRatingBasedSwapSpec {
            payer_default_intensity_bps: Dual::<5>::variable(base[0], 0),
            receiver_default_intensity_bps: Dual::<5>::variable(base[1], 1),
            rating_downgrade_trigger_intensity: Dual::<5>::variable(base[2], 2),
            swap_rate_volatility_bps: Dual::<5>::variable(base[3], 3),
            swap_maturity_years: Dual::<5>::variable(base[4], 4),
        };
        let rd = evaluate_huge_lando_rating_based_two_sided_swap_credit(&dual_spec);
        let h = 1e-6;
        for i in 0..5 {
            let mut vp = base;
            let mut vm = base;
            vp[i] += h;
            vm[i] -= h;
            let fp = evaluate_huge_lando_rating_based_two_sided_swap_credit(&mk(vp))
                .rating_adjusted_swap_spread_bps;
            let fm = evaluate_huge_lando_rating_based_two_sided_swap_credit(&mk(vm))
                .rating_adjusted_swap_spread_bps;
            let fd = (fp - fm) / (2.0 * h);
            assert!(rd.rating_adjusted_swap_spread_bps.d[i].abs() > 1e-9);
            assert!((rd.rating_adjusted_swap_spread_bps.d[i] - fd).abs() < 1e-4);
        }
    }
}

#[cfg(test)]
mod litzenberger_swap_default_insensitivity_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn litzenberger_swap_default_insensitivity_invariants_and_ad_parity() {
        let x0 = [160.0, 0.22, 0.045, 4.0, 5.0];
        let mk = |x: [f64; 5]| LitzenbergerSwapDefaultInsensitivitySpec {
            corporate_bond_credit_spread_bps: x[0],
            swap_rate_volatility: x[1],
            initial_swap_rate: x[2],
            reset_frequency_per_year: x[3],
            swap_maturity_years: x[4],
        };
        let base = evaluate_litzenberger_swap_default_insensitivity_asymmetric_reset_cva(&mk(x0));
        assert!(base.swap_to_bond_credit_sensitivity_ratio > 0.0);
        assert!(base.swap_to_bond_credit_sensitivity_ratio < 0.05);
        assert!(base.reset_attenuated_swap_credit_bps < base.par_swap_credit_adjustment_bps);

        let dual_spec = LitzenbergerSwapDefaultInsensitivitySpec {
            corporate_bond_credit_spread_bps: Dual::<5>::variable(x0[0], 0),
            swap_rate_volatility: Dual::<5>::variable(x0[1], 1),
            initial_swap_rate: Dual::<5>::variable(x0[2], 2),
            reset_frequency_per_year: Dual::<5>::variable(x0[3], 3),
            swap_maturity_years: Dual::<5>::variable(x0[4], 4),
        };
        let ad = evaluate_litzenberger_swap_default_insensitivity_asymmetric_reset_cva(&dual_spec);
        let h = 1e-6;
        for i in 0..5 {
            let mut xp = x0;
            let mut xm = x0;
            xp[i] += h;
            xm[i] -= h;
            let yp = evaluate_litzenberger_swap_default_insensitivity_asymmetric_reset_cva(&mk(xp))
                .reset_attenuated_swap_credit_bps;
            let ym = evaluate_litzenberger_swap_default_insensitivity_asymmetric_reset_cva(&mk(xm))
                .reset_attenuated_swap_credit_bps;
            let fd = (yp - ym) / (2.0 * h);
            assert!(ad.reset_attenuated_swap_credit_bps.d[i].abs() > 1e-9);
            assert!((ad.reset_attenuated_swap_credit_bps.d[i] - fd).abs() < 1e-4);
        }
    }
}

#[cfg(test)]
mod duffie_liu_floating_fixed_spread_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn duffie_liu_floating_fixed_spread_invariants_and_ad_parity() {
        let x0 = [150.0, -0.40, 0.015, 0.018, 5.0];
        let mk = |x: [f64; 5]| DuffieLiuFloatingFixedSpreadSpec {
            fixed_rate_credit_spread_bps: x[0],
            rate_hazard_correlation: x[1],
            short_rate_volatility: x[2],
            hazard_rate_volatility: x[3],
            maturity_years: x[4],
        };
        let base = evaluate_duffie_liu_floating_fixed_credit_spread_swap_wedge(&mk(x0));
        assert!(base.floating_minus_fixed_spread_wedge_bps < 0.0);
        assert!(base.floating_rate_credit_spread_bps < x0[0]);

        let mut pos_rho = x0;
        pos_rho[1] = 0.40;
        let r_pos = evaluate_duffie_liu_floating_fixed_credit_spread_swap_wedge(&mk(pos_rho));
        assert!(r_pos.floating_minus_fixed_spread_wedge_bps > 0.0);

        let dual_spec = DuffieLiuFloatingFixedSpreadSpec {
            fixed_rate_credit_spread_bps: Dual::<5>::variable(x0[0], 0),
            rate_hazard_correlation: Dual::<5>::variable(x0[1], 1),
            short_rate_volatility: Dual::<5>::variable(x0[2], 2),
            hazard_rate_volatility: Dual::<5>::variable(x0[3], 3),
            maturity_years: Dual::<5>::variable(x0[4], 4),
        };
        let ad = evaluate_duffie_liu_floating_fixed_credit_spread_swap_wedge(&dual_spec);
        let h = 1e-6;
        for i in 0..5 {
            let mut xp = x0;
            let mut xm = x0;
            xp[i] += h;
            xm[i] -= h;
            let yp = evaluate_duffie_liu_floating_fixed_credit_spread_swap_wedge(&mk(xp))
                .floating_rate_credit_spread_bps;
            let ym = evaluate_duffie_liu_floating_fixed_credit_spread_swap_wedge(&mk(xm))
                .floating_rate_credit_spread_bps;
            let fd = (yp - ym) / (2.0 * h);
            assert!(ad.floating_rate_credit_spread_bps.d[i].abs() > 1e-9);
            assert!((ad.floating_rate_credit_spread_bps.d[i] - fd).abs() < 1e-4);
        }
    }
}

#[cfg(test)]
mod jarrow_turnbull_defaultable_cross_currency_swap_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn jarrow_turnbull_defaultable_cross_currency_swap_invariants_and_ad_parity() {
        let x0 = [0.022, 0.012, 0.11, 0.35, 5.0];
        let mk = |x: [f64; 5]| JarrowTurnbullDefaultableCrossCurrencySwapSpec {
            counterparty_hazard_rate: x[0],
            interest_rate_volatility: x[1],
            fx_exchange_rate_volatility: x[2],
            fx_hazard_wrong_way_correlation: x[3],
            maturity_years: x[4],
        };
        let base = evaluate_jarrow_turnbull_defaultable_swap_cross_currency_credit(&mk(x0));
        assert!(base.cross_currency_swap_cva_bps > base.single_currency_irs_cva_bps);
        assert!(base.xccs_to_irs_cva_multiplier > 2.0);

        let dual_spec = JarrowTurnbullDefaultableCrossCurrencySwapSpec {
            counterparty_hazard_rate: Dual::<5>::variable(x0[0], 0),
            interest_rate_volatility: Dual::<5>::variable(x0[1], 1),
            fx_exchange_rate_volatility: Dual::<5>::variable(x0[2], 2),
            fx_hazard_wrong_way_correlation: Dual::<5>::variable(x0[3], 3),
            maturity_years: Dual::<5>::variable(x0[4], 4),
        };
        let ad = evaluate_jarrow_turnbull_defaultable_swap_cross_currency_credit(&dual_spec);
        let h = 1e-6;
        for i in 0..5 {
            let mut xp = x0;
            let mut xm = x0;
            xp[i] += h;
            xm[i] -= h;
            let yp = evaluate_jarrow_turnbull_defaultable_swap_cross_currency_credit(&mk(xp))
                .cross_currency_swap_cva_bps;
            let ym = evaluate_jarrow_turnbull_defaultable_swap_cross_currency_credit(&mk(xm))
                .cross_currency_swap_cva_bps;
            let fd = (yp - ym) / (2.0 * h);
            assert!(ad.cross_currency_swap_cva_bps.d[i].abs() > 1e-9);
            assert!((ad.cross_currency_swap_cva_bps.d[i] - fd).abs() < 1e-4);
        }
    }
}

#[cfg(test)]
mod titman_asymmetric_info_swap_choice_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn titman_asymmetric_info_swap_choice_invariants_and_ad_parity() {
        let x0 = [165.0, 75.0, 55.0, 0.016, 0.04];
        let mk = |x: [f64; 5]| TitmanAsymmetricInfoSwapChoiceSpec {
            pooling_long_term_credit_spread_bps: x[0],
            good_borrower_short_spread_bps: x[1],
            floating_rate_distress_cost_bps: x[2],
            interest_rate_volatility: x[3],
            swap_default_probability: x[4],
        };
        let base = evaluate_titman_asymmetric_information_defaultable_swap_choice(&mk(x0));
        assert!(base.swapped_short_debt_total_cost_bps < base.unhedged_short_debt_total_cost_bps);
        assert!(base.swap_financing_net_savings_bps > 0.0);

        let dual_spec = TitmanAsymmetricInfoSwapChoiceSpec {
            pooling_long_term_credit_spread_bps: Dual::<5>::variable(x0[0], 0),
            good_borrower_short_spread_bps: Dual::<5>::variable(x0[1], 1),
            floating_rate_distress_cost_bps: Dual::<5>::variable(x0[2], 2),
            interest_rate_volatility: Dual::<5>::variable(x0[3], 3),
            swap_default_probability: Dual::<5>::variable(x0[4], 4),
        };
        let ad = evaluate_titman_asymmetric_information_defaultable_swap_choice(&dual_spec);
        let h = 1e-6;
        for i in 0..5 {
            let mut xp = x0;
            let mut xm = x0;
            xp[i] += h;
            xm[i] -= h;
            let yp = evaluate_titman_asymmetric_information_defaultable_swap_choice(&mk(xp))
                .swap_financing_net_savings_bps;
            let ym = evaluate_titman_asymmetric_information_defaultable_swap_choice(&mk(xm))
                .swap_financing_net_savings_bps;
            let fd = (yp - ym) / (2.0 * h);
            assert!(ad.swap_financing_net_savings_bps.d[i].abs() > 1e-9);
            assert!((ad.swap_financing_net_savings_bps.d[i] - fd).abs() < 1e-4);
        }
    }
}

#[cfg(test)]
mod pykhtin_mpor_exposure_tests {
    use super::*;
    use ql_ad::Dual;
    #[test]
    fn pykhtin_mpor_exposure_invariants_and_ad_parity() {
        let x0 = [12.0, 4.5, 0.04, 0.025, 0.6, 0.65];
        let mk = |x: [f64; 6]| PykhtinMporExposureSpec {
            mark_to_market: x[0],
            exposure_volatility: x[1],
            mpor_years: x[2],
            hazard_rate: x[3],
            loss_given_default: x[4],
            collateral_fraction: x[5],
        };
        let base = evaluate_pykhtin_mpor_exposure(&mk(x0));
        assert!(base.cva.to_f64().is_finite());
        assert!(base.epe.to_f64().is_finite());
        assert!(mk(x0).validate().is_ok());
        let mut bad = mk(x0);
        bad.mark_to_market = f64::NAN;
        assert!(bad.validate().is_err());
        let dual_spec = PykhtinMporExposureSpec {
            mark_to_market: Dual::<6>::variable(x0[0], 0),
            exposure_volatility: Dual::<6>::variable(x0[1], 1),
            mpor_years: Dual::<6>::variable(x0[2], 2),
            hazard_rate: Dual::<6>::variable(x0[3], 3),
            loss_given_default: Dual::<6>::variable(x0[4], 4),
            collateral_fraction: Dual::<6>::variable(x0[5], 5),
        };
        let ad = evaluate_pykhtin_mpor_exposure(&dual_spec);
        let h = 1e-6;
        for i in 0..6 {
            let mut xp = x0;
            let mut xm = x0;
            xp[i] += h;
            xm[i] -= h;
            let yp = evaluate_pykhtin_mpor_exposure(&mk(xp)).cva.to_f64();
            let ym = evaluate_pykhtin_mpor_exposure(&mk(xm)).cva.to_f64();
            let fd = (yp - ym) / (2.0 * h);
            assert!(ad.cva.d[i].abs() > 1e-9);
            assert!((ad.cva.d[i] - fd).abs() < 1e-4);
        }
    }
}
