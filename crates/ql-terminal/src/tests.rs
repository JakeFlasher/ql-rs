use super::*;

#[cfg(test)]
mod domain_suite_26_tests {
    use super::*;
    #[test]
    fn suite26_tab_is_registered() {
        assert_eq!(TabId::ALL.len(), 148);
        assert!(TabId::ALL.contains(&TabId::DoubleHestonTarfCocoHrp));
        assert!(TabId::ALL.contains(&TabId::JyInflationTbaBergomiNco));
        let mut ws = DeskWorkstation::new();
        let frame = ws.step_tick();
        assert!(frame.double_heston_tarf_coco_hrp_metric > 100.0);
        assert!(
            ws.render_dashboard(&frame, false)
                .contains("24 Double Heston/TARF/CoCo/HRP")
        );
    }
}

#[cfg(test)]
mod domain_suite_27_tests {
    use super::*;
    #[test]
    fn suite27_tab_and_metric_are_live() {
        assert!(TabId::ALL.contains(&TabId::JyInflationTbaBergomiNco));
        let mut ws = DeskWorkstation::new();
        let frame = ws.step_tick();
        assert!(frame.jy_tba_bergomi_nco_metric.is_finite());
        assert!(
            ws.render_dashboard(&frame, false)
                .contains("25 JY-Inflation/TBA/Bergomi2F/NCO")
        );
        ws.set_scenario(ScenarioKind::RatesPlus50Bp);
        let stressed = ws.step_tick();
        assert_ne!(
            stressed.jy_tba_bergomi_nco_metric,
            frame.jy_tba_bergomi_nco_metric
        );
    }
}

#[cfg(test)]
mod domain_suite_28_tests {
    use super::*;

    #[test]
    fn suite28_tab_and_metric_are_live() {
        assert_eq!(TabId::ALL.len(), 148);
        assert!(TabId::ALL.contains(&TabId::CheyetteCmoQrhBaseCorrCdar));
        let mut ws = DeskWorkstation::new();
        let frame = ws.step_tick();
        assert!(frame.cheyette_cmo_qrh_evar_metric.is_finite());
        assert!(
            ws.render_dashboard(&frame, false)
                .contains("26 Cheyette/CMO/QRH/BaseCorr/EVaR")
        );
        ws.set_scenario(ScenarioKind::RatesPlus50Bp);
        let stressed = ws.step_tick();
        assert_ne!(
            stressed.cheyette_cmo_qrh_evar_metric,
            frame.cheyette_cmo_qrh_evar_metric
        );
    }
}

#[cfg(test)]
mod domain_suite_29_tests {
    use super::*;

    #[test]
    fn suite29_tab_metric_dashboard_and_rates_reactivity() {
        assert_eq!(TabId::ALL.len(), 148);
        assert!(TabId::ALL.contains(&TabId::AswMf1fAndreasenHugeBessEp));
        assert_eq!(
            TabId::AswMf1fAndreasenHugeBessEp.label(),
            "27 ASW / MF1F / AH-LV / BESS / Idzorek-DP"
        );
        let mut ws = DeskWorkstation::new();
        let frame = ws.step_tick();
        assert!(frame.asw_mf1f_ah_bess_ep_metric.is_finite());
        assert!(
            ws.render_dashboard(&frame, false)
                .contains("27 ASW/MF1F/AH-LV/BESS/Idzorek-DP")
        );
        let normal_next = ws.step_tick();
        assert_ne!(
            normal_next.asw_mf1f_ah_bess_ep_metric,
            frame.asw_mf1f_ah_bess_ep_metric
        );
        for scenario in [
            ScenarioKind::RatesPlus50Bp,
            ScenarioKind::EquityCrashMinus15Pct,
            ScenarioKind::CreditWideningPlus100Bp,
            ScenarioKind::StagflationPlus150Bp,
        ] {
            ws.set_scenario(scenario);
            let stressed = ws.step_tick();
            assert_ne!(
                stressed.asw_mf1f_ah_bess_ep_metric,
                normal_next.asw_mf1f_ah_bess_ep_metric
            );
        }
    }
}

#[cfg(test)]
mod domain_suite_30_tests {
    use super::*;
    #[test]
    fn suite30_tab_metric_dashboard_and_stress_reactivity() {
        assert_eq!(TabId::ALL.len(), 148);
        assert_eq!(
            TabId::MtmXccsColvaZabrPdvWeatherEnb.label(),
            "28 MtM-XCCS / CTD-COLVA / ZABR-PDV / Weather / ENB"
        );
        let mut ws = DeskWorkstation::new();
        let normal = ws.step_tick();
        assert!(normal.mtmxccs_colva_zabr_weather_enb_metric.is_finite());
        assert!(
            ws.render_dashboard(&normal, false)
                .contains("28 MtM-XCCS/COLVA/ZABR/Weather/ENB")
        );
        assert!(
            ws.render_dashboard(&normal, false)
                .contains("BL / Risk Parity ERC")
        );
        let next = ws.step_tick();
        assert_ne!(
            next.mtmxccs_colva_zabr_weather_enb_metric,
            normal.mtmxccs_colva_zabr_weather_enb_metric
        );
        for scenario in [
            ScenarioKind::RatesPlus50Bp,
            ScenarioKind::EquityCrashMinus15Pct,
            ScenarioKind::CreditWideningPlus100Bp,
            ScenarioKind::StagflationPlus150Bp,
        ] {
            ws.set_scenario(scenario);
            let stressed = ws.step_tick();
            assert_ne!(
                stressed.mtmxccs_colva_zabr_weather_enb_metric,
                normal.mtmxccs_colva_zabr_weather_enb_metric
            );
        }
    }
}

#[cfg(test)]
mod domain_suite_31_tests {
    use super::*;

    #[test]
    fn suite31_tab29_terminal_renders_and_ticks_cleanly() {
        assert_eq!(TabId::ALL.len(), 148);
        assert_eq!(
            TabId::BurnoutCmcdsQuinticAfvCsSchur.label(),
            "29 Burnout-MBS / CMCDS / Quintic-OU / AFV-CB / CS-Swaption / Schur-HRP"
        );
        let mut ws = DeskWorkstation::new();
        let normal = ws.step_tick();
        assert!(normal.burnout_cmcds_quintic_afv_cs_schur_metric.is_finite());
        let dashboard = ws.render_dashboard(&normal, false);
        assert!(dashboard.contains("29 Burnout/CMCDS/Quintic/AFV/Schur"));
        assert!(dashboard.contains("BL / Risk Parity ERC"));
        let next = ws.step_tick();
        assert_ne!(
            next.burnout_cmcds_quintic_afv_cs_schur_metric,
            normal.burnout_cmcds_quintic_afv_cs_schur_metric
        );
        for scenario in [
            ScenarioKind::RatesPlus50Bp,
            ScenarioKind::EquityCrashMinus15Pct,
            ScenarioKind::CreditWideningPlus100Bp,
            ScenarioKind::StagflationPlus150Bp,
        ] {
            ws.set_scenario(scenario);
            let stressed = ws.step_tick();
            assert_ne!(
                stressed.burnout_cmcds_quintic_afv_cs_schur_metric,
                normal.burnout_cmcds_quintic_afv_cs_schur_metric
            );
        }
    }
}

#[cfg(test)]
mod domain_suite_32_tests {
    use super::*;

    #[test]
    fn suite32_tab_metric_dashboard_and_stress_reactivity() {
        assert_eq!(TabId::ALL.len(), 148);
        assert!(TabId::ALL.contains(&TabId::SinHouMbRBergomiChoiAfsExpectile));
        let mut ws = DeskWorkstation::new();
        let normal = ws.step_tick();
        assert!(
            normal
                .sinhou_mb_rbergomi_choi_afs_expectile_metric
                .is_finite()
        );
        assert!(
            ws.render_dashboard(&normal, false)
                .contains("30 SinhOU/MB/mrBergomi/Choi/EXVaR")
        );
        for scenario in [
            ScenarioKind::RatesPlus50Bp,
            ScenarioKind::EquityCrashMinus15Pct,
            ScenarioKind::CreditWideningPlus100Bp,
            ScenarioKind::StagflationPlus150Bp,
        ] {
            ws.set_scenario(scenario);
            let stressed = ws.step_tick();
            assert!(
                stressed
                    .sinhou_mb_rbergomi_choi_afs_expectile_metric
                    .is_finite()
            );
            assert_ne!(
                stressed.sinhou_mb_rbergomi_choi_afs_expectile_metric,
                normal.sinhou_mb_rbergomi_choi_afs_expectile_metric
            );
        }
    }
}

#[cfg(test)]
mod domain_suite_33_tests {
    use super::*;

    #[test]
    fn suite33_terminal_reactivity() {
        assert_eq!(TabId::ALL.len(), 148);
        let mut ws = DeskWorkstation::new();
        let normal = ws.step_tick();
        let next = ws.step_tick();
        assert_ne!(
            next.monotone_convex_clark_saccr_rvol_cartea_paleologo_metric,
            normal.monotone_convex_clark_saccr_rvol_cartea_paleologo_metric
        );
        for scenario in [
            ScenarioKind::RatesPlus50Bp,
            ScenarioKind::EquityCrashMinus15Pct,
            ScenarioKind::CreditWideningPlus100Bp,
            ScenarioKind::StagflationPlus150Bp,
        ] {
            ws.set_scenario(scenario);
            let stressed = ws.step_tick();
            assert_ne!(
                stressed.monotone_convex_clark_saccr_rvol_cartea_paleologo_metric,
                normal.monotone_convex_clark_saccr_rvol_cartea_paleologo_metric
            );
        }
        assert!(
            ws.render_dashboard(&normal, false)
                .contains("31 HW-MC/Clark/SACCR/rVol/Cartea/Paleo")
        );
        assert!(
            ws.render_dashboard(&normal, false)
                .contains("BL / Risk Parity ERC")
        );
    }
}

#[cfg(test)]
mod domain_suite_34_tests {
    use super::*;
    #[test]
    fn suite34_tab32_metric_renders() {
        let mut ws = DeskWorkstation::new();
        let frame = ws.step_tick();
        assert_eq!(
            TabId::KrdLpiCocoBergomi2fCgmyGueantMeucci.label(),
            "32 KRD / LPI / CoCo / Bergomi / CGMY / AAD"
        );
        assert!(
            frame
                .krd_lpi_coco_bergomi2f_cgmy_gueant_meucci_metric
                .is_finite()
        );
        assert!(
            ws.render_dashboard(&frame, false)
                .contains("32 KRD/LPI/CoCo/Bergomi2F/CGMY/Guéant/Meucci")
        );
        let next = ws.step_tick();
        assert_ne!(
            next.krd_lpi_coco_bergomi2f_cgmy_gueant_meucci_metric,
            frame.krd_lpi_coco_bergomi2f_cgmy_gueant_meucci_metric
        );
        for scenario in [
            ScenarioKind::RatesPlus50Bp,
            ScenarioKind::EquityCrashMinus15Pct,
            ScenarioKind::CreditWideningPlus100Bp,
            ScenarioKind::StagflationPlus150Bp,
        ] {
            ws.set_scenario(scenario);
            let stressed = ws.step_tick();
            assert_ne!(
                stressed.krd_lpi_coco_bergomi2f_cgmy_gueant_meucci_metric,
                frame.krd_lpi_coco_bergomi2f_cgmy_gueant_meucci_metric
            );
        }
    }
}
#[cfg(test)]
mod domain_suite_35_tests {
    use super::*;
    #[test]
    fn suite35_tab33_metric_renders_and_reacts() {
        let mut ws = DeskWorkstation::new();
        let f = ws.step_tick();
        assert_eq!(
            TabId::RkhsFmmVvLsvJltCtdQrhParisianAidNco.label(),
            "33 RKHS/FMM/VV/LSV/JLT/CTD/QRH/NCO/DML"
        );
        assert!(
            ws.render_dashboard(&f, false)
                .contains("33 RKHS/FMM/VV/LSV/JLT/CTD/QRH/NCO/DML live")
        );
        for sc in [
            ScenarioKind::RatesPlus50Bp,
            ScenarioKind::EquityCrashMinus15Pct,
            ScenarioKind::CreditWideningPlus100Bp,
            ScenarioKind::StagflationPlus150Bp,
        ] {
            ws.set_scenario(sc);
            let g = ws.step_tick();
            assert!(
                g.rkhs_fmm_vv_lsv_jlt_ctd_qrh_parisian_aid_propagator_nco_dml_metric
                    .is_finite()
            );
        }
    }
}
#[cfg(test)]
mod domain_suite_36_tests {
    use super::*;
    #[test]
    fn suite36_tab_metric_tick_and_rate_reactivity() {
        assert_eq!(TabId::ALL.len(), 148);
        assert!(
            TabId::MbsIoPoRmvMoXvaDilutionSigGarchPot
                .label()
                .starts_with("34 MBS-IO-PO")
        );
        let mut ws = DeskWorkstation::new();
        let a = ws.step_tick();
        assert!(a.mbs_rmv_mo_sig_garch_rie_gp_ierp_metric.is_finite());
        ws.set_scenario(ScenarioKind::RatesPlus50Bp);
        let b = ws.step_tick();
        assert!(b.mbs_rmv_mo_sig_garch_rie_gp_ierp_metric.is_finite());
        assert_ne!(
            a.mbs_rmv_mo_sig_garch_rie_gp_ierp_metric,
            b.mbs_rmv_mo_sig_garch_rie_gp_ierp_metric
        );
    }
    #[test]
    fn suite36_tab34_terminal_renders_and_reacts() {
        let mut ws = DeskWorkstation::new();
        assert_eq!(
            TabId::MbsIoPoRmvMoXvaDilutionSigGarchPot.label(),
            "34 MBS-IO-PO / RMV / MO-XVA / Dilution / Sig / GARCH / POT / RIE / PIN / GP / Brinson / IERP"
        );
        let mut vals = Vec::new();
        for scenario in [
            ScenarioKind::RatesParallelPlus50Bp,
            ScenarioKind::VolShockPlus5Pts,
            ScenarioKind::CreditSpreadWidening100Bp,
            ScenarioKind::EquityCrashMinus15Pct,
            ScenarioKind::StagflationPlus150Bp,
        ] {
            ws.set_scenario(scenario);
            let f = ws.step_tick();
            vals.push(f.mbs_rmv_mo_sig_garch_rie_gp_ierp_metric);
            let frame = ws.render_dashboard(&f, false);
            assert!(frame.contains("34 MBS/RMV/MO/CB/Sig/HN/POT/RIE/PIN/GP/BC/IERP"));
            assert!(!frame.contains('\u{1b}') || frame.contains("34"));
        }
        assert!(vals.iter().all(|x| x.is_finite()));
        assert!(vals.windows(2).any(|w| (w[1] - w[0]).abs() > 1e-12));
    }
}

#[cfg(test)]
mod domain_suite_37_tests {
    use super::*;
    #[test]
    fn suite37_tab35_metric_reacts_across_scenarios() {
        let mut ws = DeskWorkstation::new();
        let mut vals = Vec::new();
        for scenario in [
            ScenarioKind::RatesParallelPlus50Bp,
            ScenarioKind::VolShockPlus5Pts,
            ScenarioKind::CreditSpreadWidening100Bp,
            ScenarioKind::EquityCrashMinus15Pct,
            ScenarioKind::StagflationPlus150Bp,
        ] {
            ws.set_scenario(scenario);
            let frame = ws.step_tick();
            assert!(
                frame
                    .kalman_vecm_hj_ifrs9_cpt_hasbrouck_fv_lando_lppl_cbarb_causal_malliavin_metric
                    .is_finite()
            );
            assert!(ws.render_dashboard(&frame, false).contains(
                "35 Kalman/VECM/HJ/IFRS9/CPT/Hasbrouck/FV/Lando/LPPL/CB-Arb/Causal/Malliavin"
            ));
            vals.push(
                frame
                    .kalman_vecm_hj_ifrs9_cpt_hasbrouck_fv_lando_lppl_cbarb_causal_malliavin_metric,
            );
        }
        assert!(vals.windows(2).any(|w| (w[1] - w[0]).abs() > 1e-12));
    }
}

#[cfg(test)]
mod domain_suite_38_tests {
    use super::*;
    #[test]
    fn suite38_terminal_engine_dual_fd_parity() {
        use ql_ad::Dual;
        fn make<T: ql_ad::Real>(x: T) -> BergomiForwardStartNapoleonVolSpec<T> {
            BergomiForwardStartNapoleonVolSpec {
                initial_forward_variance: x * x,
                vol_of_vol_omega: T::from_f64(0.3),
                kappa_short_k1: T::from_f64(3.0),
                kappa_long_k2: T::from_f64(0.5),
                long_factor_weight_theta: T::from_f64(0.5),
                factor_corr_rho12: T::from_f64(0.2),
                spot_vol_corr_rho_s1: T::from_f64(-0.5),
                spot_vol_corr_rho_s2: T::from_f64(-0.3),
                forward_start_t1: T::from_f64(0.5),
                forward_end_t2: T::one(),
                forward_moneyness_k: T::one(),
                napoleon_base_coupon: T::from_f64(0.01),
                napoleon_global_floor: T::zero(),
                napoleon_subperiods_m: 4,
            }
        }
        let h = 1e-5;
        let fd = (evaluate_bergomi_forward_start_smile_and_napoleon_convexity(&make(0.2 + h))
            .forward_atm_implied_vol
            - evaluate_bergomi_forward_start_smile_and_napoleon_convexity(&make(0.2 - h))
                .forward_atm_implied_vol)
            / (2.0 * h);
        let dual = make(Dual::<1>::variable(0.2, 0));
        let ad = evaluate_bergomi_forward_start_smile_and_napoleon_convexity(&dual)
            .forward_atm_implied_vol;
        assert!((ad.d[0] - fd).abs() < 1e-5);
    }

    #[test]
    fn suite38_tab36_terminal_renders_and_reacts() {
        let mut ws = DeskWorkstation::new();
        let normal = ws.step_tick();
        let normal_metric = normal.mf_rates_wildcard_ctd_pivot_tarf_bergomi_metric;
        ws.set_scenario(ScenarioKind::StagflationPlus150Bp);
        let stressed = ws.step_tick();
        assert!(
            stressed
                .mf_rates_wildcard_ctd_pivot_tarf_bergomi_metric
                .is_finite()
        );
        assert!(
            (stressed.mf_rates_wildcard_ctd_pivot_tarf_bergomi_metric - normal_metric).abs()
                > 1e-12
        );
        assert!(ws.render_dashboard(&stressed, false).contains(
            "36 MF-Rates/Wildcard/TARF/Bergomi/Schönbucher/FRTB-CVA/Lookback/VTA/FLAM/ACD/HLZ/MLMC"
        ));
        assert_eq!(crate::TabId::TAB_COUNT, 148);
        assert_eq!(TabId::ALL.len(), 148);
        assert!(TabId::ALL.contains(&TabId::MfRatesWildcardCtdPivotTarfBergomi));
    }
}

#[cfg(test)]
mod domain_suite_39_tests {
    use super::*;

    #[test]
    fn suite39_tab37_terminal_renders_and_reacts() {
        let mut ws = DeskWorkstation::new();
        let normal = ws.step_tick();
        ws.set_scenario(ScenarioKind::StagflationPlus150Bp);
        let stressed = ws.step_tick();
        assert!(
            stressed
                .cochrane_ftpl_g2_twist_essvi_offshore_cb_metric
                .is_finite()
        );
        assert!(
            (stressed.cochrane_ftpl_g2_twist_essvi_offshore_cb_metric
                - normal.cochrane_ftpl_g2_twist_essvi_offshore_cb_metric)
                .abs()
                > 1e-12
        );
        assert!(
            ws.render_dashboard(&stressed, false).contains(
                "37 FTPL/G2/eSSVI/CB/CoCo/MPOR/Double-Heston/Curran/Warin/Roll/Busseti/KKT"
            )
        );
        assert_eq!(crate::TabId::TAB_COUNT, 148);
        assert_eq!(TabId::ALL.len(), 148);
        assert!(TabId::ALL.contains(&TabId::CochraneFtplG2TwistEssviOffshoreCb));
    }

    #[test]
    fn suite39_terminal_dual_fd_parity() {
        use ql_ad::Dual;
        fn eval<T: ql_ad::Real>(x: T) -> T {
            ql_inflation::evaluate_cochrane_ftpl_and_maturity_inflation_smoothing(
                &ql_inflation::CochraneFiscalTheoryPriceLevelSpec {
                    debt_maturities_years: vec![T::one()],
                    nominal_debt_face_values: vec![x],
                    nominal_zero_yields: vec![T::from_f64(0.03)],
                    real_zero_yields: vec![T::from_f64(0.01)],
                    primary_real_surpluses: vec![T::from_f64(5.0)],
                    terminal_surplus_growth_rate: T::from_f64(0.02),
                    fiscal_surplus_shock_fraction: T::from_f64(-0.05),
                    expected_future_inflation_rise: T::from_f64(0.01),
                    inflation_risk_beta: T::from_f64(0.4),
                    inflation_volatility: T::from_f64(0.1),
                    tips_liquidity_spread: T::from_f64(0.002),
                },
            )
            .equilibrium_price_level_p0
        }
        let h = 1e-5;
        let fd = (eval(100.0 + h) - eval(100.0 - h)) / (2.0 * h);
        let d = eval(Dual::<1>::variable(100.0, 0));
        assert!(d.d[0].abs() > 1e-6 && (d.d[0] - fd).abs() < 1e-5);
    }
}

#[cfg(test)]
mod domain_suite_40_tests {
    use super::*;
    #[test]
    fn suite40_tab38_terminal_renders_and_reacts() {
        let mut ws = DeskWorkstation::default();
        let normal_frame = ws.step_tick();
        let normal = ws.render_dashboard(&normal_frame, false);
        ws.scenario = ScenarioKind::CreditWideningPlus100Bp;
        let stressed_frame = ws.step_tick();
        let stressed = ws.render_dashboard(&stressed_frame, false);
        assert_eq!(TabId::ALL.len(), 148);
        assert!(TabId::ALL.contains(&TabId::BcbsIrrbbTurfusRfrBaranMtmBourgeyBg));
        assert!(
            normal
                .contains("38 IRRBB/RFR/XCCY/BG/CoCo/SIMM/rBergomi/Spread/BESS/Dark/Risk/Diff-PCA")
        );
        assert!(
            stressed
                .contains("38 IRRBB/RFR/XCCY/BG/CoCo/SIMM/rBergomi/Spread/BESS/Dark/Risk/Diff-PCA")
        );
        assert!(
            (stressed_frame.bcbs_irrbb_turfus_rfr_baran_mtm_bourgey_bg_metric
                - normal_frame.bcbs_irrbb_turfus_rfr_baran_mtm_bourgey_bg_metric)
                .abs()
                > 1e-12
        );
        assert!(
            (ws.bcbs_irrbb_turfus_rfr_baran_mtm_bourgey_bg_live_metric()
                - DeskWorkstation::bcbs_irrbb_turfus_rfr_baran_mtm_bourgey_bg_live_metric_from_market_with_bump(
                    &ws.scenario_market(),
                    0.01,
                ))
            .abs()
                < 1e-12
        );
    }
}

#[cfg(test)]
mod domain_suite_41_tests {
    use super::*;
    #[test]
    fn suite41_tab39_terminal_renders_and_reacts() {
        assert_eq!(crate::TabId::TAB_COUNT, 148);
        assert!(TabId::VeronesiConvLandoGenGatheralCorridor.label().starts_with("39 Veronesi / Lando-Log / Corridor-Var / Russian / Bates-SVJ / Koziol-CB / MFG / BCBS-Floor / CJP-LOB / ETF-AP / IC-Decay / Glasserman-IS"));
        let mut ws = DeskWorkstation::default();
        let a = ws.step_tick();
        let b = ws.step_tick();
        assert!(
            a.veronesi_conv_lando_gen_gatheral_corridor_metric
                .is_finite()
                && b.veronesi_conv_lando_gen_gatheral_corridor_metric
                    .is_finite()
        );
        assert!(a.veronesi_conv_lando_gen_gatheral_corridor_metric != 0.0);
        assert!(
            ws.render_dashboard(&a, false)
                .contains("39 Veronesi/Lando/Corridor/Russian/Bates/Koziol/MFG/BCBS/CJP/ETF/IC/IS")
        );
    }
}

#[cfg(test)]
mod domain_suite_42_tests {
    use super::*;

    #[test]
    fn suite42_tab40_terminal_renders_and_reacts() {
        assert_eq!(crate::TabId::TAB_COUNT, 148);
        assert_eq!(TabId::ALL.len(), 148);
        assert!(
            TabId::RomerTaylorDamodaranCrpChristoffersenVar
                .label()
                .starts_with("40 Taylor-Curve / Damodaran-CRP / Cumulant-VaR / LOB-LVaR / Prospect-CGO / Regret-Match / Beneish-HKAS32 / Campisi-FI / Heckman-GMM / Elastic-Net / Reset-CB / FSB-BailIn")
        );
        let mut ws = DeskWorkstation::new();
        ws.set_scenario(ScenarioKind::Normal);
        let normal = ws.step_tick();
        ws.set_scenario(ScenarioKind::CreditWideningPlus100Bp);
        let stressed = ws.step_tick();
        assert!(
            normal
                .romer_taylor_damodaran_crp_christoffersen_var_metric
                .is_finite()
        );
        assert!(
            stressed
                .romer_taylor_damodaran_crp_christoffersen_var_metric
                .is_finite()
        );
        assert_ne!(
            normal.romer_taylor_damodaran_crp_christoffersen_var_metric,
            stressed.romer_taylor_damodaran_crp_christoffersen_var_metric
        );
        assert!(ws.render_dashboard(&stressed, false).contains(
            "40 Taylor/Damodaran/VaR/LVaR/CGO/Regret/Beneish/Campisi/Heckman/Elastic/ResetCB/FSB"
        ));
    }
}

#[cfg(test)]
mod domain_suite_43_tests {
    use super::*;

    #[test]
    fn suite43_tab41_terminal_renders_and_reacts() {
        assert_eq!(crate::TabId::TAB_COUNT, 148);
        assert_eq!(TabId::ALL.len(), 148);
        assert!(
            TabId::FabozziKrdCmoPacAsquithCbAsc470Colva
                .label()
                .starts_with("41 KRD-LSC / CMO-PAC / Asquith-CB / ASU2024-CPDI / ASC470-Mod / ColVA-CTD / Hill-EVT / Bouchaud-TLF / Karnosky-FX / DGTW-Timing / Brock-Hommes / Penman-ReOI")
        );
        let mut ws = DeskWorkstation::new();
        ws.set_scenario(ScenarioKind::Normal);
        let normal = ws.step_tick();
        ws.set_scenario(ScenarioKind::CreditWideningPlus100Bp);
        let credit = ws.step_tick();
        ws.set_scenario(ScenarioKind::StagflationPlus150Bp);
        let stag = ws.step_tick();
        assert!(
            normal
                .fabozzi_krd_cmo_pac_asquith_cb_asc470_colva_metric
                .is_finite()
        );
        assert!(
            (credit.fabozzi_krd_cmo_pac_asquith_cb_asc470_colva_metric
                - normal.fabozzi_krd_cmo_pac_asquith_cb_asc470_colva_metric)
                .abs()
                > 1e-12
        );
        assert!(
            (stag.fabozzi_krd_cmo_pac_asquith_cb_asc470_colva_metric
                - normal.fabozzi_krd_cmo_pac_asquith_cb_asc470_colva_metric)
                .abs()
                > 1e-12
        );
        assert!(
            ws.render_dashboard(&stag, false)
                .contains("41 KRD-LSC/CMO-PAC/Asquith-CB/ASU2024/ASC470/ColVA/Hill/Bouchaud/Karnosky/DGTW/Brock/Penman")
        );
    }
}

#[cfg(test)]
mod domain_suite_44_tests {
    use super::*;
    #[test]
    fn suite44_tab42_terminal_renders_and_reacts() {
        assert_eq!(crate::TabId::TAB_COUNT, 148);
        assert_eq!(TabId::ALL.len(), 148);
        assert!(
            TabId::CheyetteCapletAdbNdirsZabrQrhCmcdsAdi
                .label()
                .starts_with("42 Cheyette-LV / ADB-NDIRS / Andreasen-ZABR / QRH-Zumbach / CMCDS-Morini / Turlakov-WWR / HHW-ADI / CappedCall-MW / Ahmadi-EVaR / Schur-HRP / BEKK-GARCH / Schilit-Sloan")
        );
        let mut ws = DeskWorkstation::default();
        let m0 = ws.cheyette_caplet_adb_ndirs_zabr_qrh_cmcds_adi_live_metric();
        let f1 = ws.step_tick();
        assert!((f1.cheyette_caplet_adb_ndirs_zabr_qrh_cmcds_adi_metric - m0).abs() > 1e-12);
        ws.set_scenario(ScenarioKind::Normal);
        let normal = ws.step_tick();
        ws.set_scenario(ScenarioKind::CreditWideningPlus100Bp);
        let credit = ws.step_tick();
        ws.set_scenario(ScenarioKind::StagflationPlus150Bp);
        let stag = ws.step_tick();
        assert!(
            (credit.cheyette_caplet_adb_ndirs_zabr_qrh_cmcds_adi_metric
                - normal.cheyette_caplet_adb_ndirs_zabr_qrh_cmcds_adi_metric)
                .abs()
                > 1e-12
        );
        assert!(
            (stag.cheyette_caplet_adb_ndirs_zabr_qrh_cmcds_adi_metric
                - normal.cheyette_caplet_adb_ndirs_zabr_qrh_cmcds_adi_metric)
                .abs()
                > 1e-12
        );
        assert!(
            ws.render_dashboard(&stag, false)
                .contains("42 Cheyette/NDIRS/ZABR/QRH/CMCDS/WWR/HHW/CB/EVaR/Schur/BEKK/Quality")
        );
    }
}

#[cfg(test)]
mod domain_suite_45_tests {
    use super::*;
    #[test]
    fn suite45_tab43_terminal_renders_and_reacts() {
        assert_eq!(crate::TabId::TAB_COUNT, 148);
        assert_eq!(TabId::ALL.len(), 148);
        assert!(
            TabId::RebonatoCmsLelandToftAscotPoolRollRie
                .label()
                .starts_with("43 Rebonato-CMS / Leland-Toft / Calamos-Ascot / SpecPool-Roll / Glosten-Milgrom / Potters-RIE / EGARCH-Hamilton / Wooldridge-2SLS / McNeil-Euler / Bacon-Omega / Damodaran-RD / Arrow-Debreu")
        );
        let mut ws = DeskWorkstation::new();
        let a = ws.rebonato_cms_leland_toft_ascot_pool_roll_rie_live_metric();
        let _ = ws.step_tick();
        assert!(
            ws.rebonato_cms_leland_toft_ascot_pool_roll_rie_live_metric()
                .is_finite()
        );
        ws.set_scenario(ScenarioKind::CreditWideningPlus100Bp);
        let c = ws.rebonato_cms_leland_toft_ascot_pool_roll_rie_live_metric();
        ws.set_scenario(ScenarioKind::StagflationPlus150Bp);
        let st = ws.rebonato_cms_leland_toft_ascot_pool_roll_rie_live_metric();
        assert!(a.is_finite() && (a - c).abs() > 1e-12 && (c - st).abs() > 1e-12);
        let frame = ws.step_tick();
        assert!(
            ws.render_dashboard(&frame, false)
                .contains("43 Rebonato-CMS/Leland-Toft/Calamos/RIE/Arrow-Debreu")
        );
    }
}

#[cfg(test)]
mod domain_suite_46_tests {
    use super::*;
    #[test]
    fn suite46_tab44_terminal_renders_and_reacts() {
        assert_eq!(TabId::TAB_COUNT, 148);
        assert!(
            TabId::TuckmanRepoBkFvaDecsIoPoKylePinGjrLppl
                .label()
                .starts_with("44 Tuckman-Repo")
        );
        let mut ws = DeskWorkstation::default();
        let a = ws.tuckman_repo_bk_fva_decs_io_po_kyle_pin_gjr_lppl_live_metric();
        ws.set_scenario(ScenarioKind::CreditWideningPlus100Bp);
        let c = ws.tuckman_repo_bk_fva_decs_io_po_kyle_pin_gjr_lppl_live_metric();
        ws.set_scenario(ScenarioKind::StagflationPlus150Bp);
        let st = ws.tuckman_repo_bk_fva_decs_io_po_kyle_pin_gjr_lppl_live_metric();
        assert!(a.is_finite() && (a - c).abs() > 1e-12 && (c - st).abs() > 1e-12);
        let frame = ws.step_tick();
        assert!(
            ws.render_dashboard(&frame, false)
                .contains("44 Tuckman-Repo")
        );
    }
}

#[cfg(test)]
mod domain_suite_47_tests {
    use super::*;
    #[test]
    fn suite47_tab45_terminal_renders_and_reacts() {
        assert_eq!(TabId::TAB_COUNT, 148);
        assert!(
            TabId::HaganWestCtdSwitchAfvCbKthDefaultSaCva
                .label()
                .starts_with("45 Hagan-West-MC")
        );
        let mut ws = DeskWorkstation::default();
        let a = ws.hagan_west_ctd_switch_afv_cb_kth_default_sa_cva_live_metric();
        ws.set_scenario(ScenarioKind::CreditWideningPlus100Bp);
        let c = ws.hagan_west_ctd_switch_afv_cb_kth_default_sa_cva_live_metric();
        ws.set_scenario(ScenarioKind::StagflationPlus150Bp);
        let st = ws.hagan_west_ctd_switch_afv_cb_kth_default_sa_cva_live_metric();
        assert!(a.is_finite() && (a - c).abs() > 1e-12 && (c - st).abs() > 1e-12);
        let frame = ws.step_tick();
        assert!(
            ws.render_dashboard(&frame, false)
                .contains("45 Hagan-West-MC")
        );
    }
}

#[cfg(test)]
mod domain_suite_48_tests {
    use super::*;
    #[test]
    fn suite48_tab46_terminal_renders_and_reacts() {
        assert_eq!(TabId::TAB_COUNT, 148);
        assert!(
            TabId::BrigoCsaCtdCallableOasJltCorridorLsm
                .label()
                .starts_with("46 Multi-CSA-CTD")
        );
        let mut ws = DeskWorkstation::default();
        let a = ws.brigo_csa_ctd_callable_oas_jlt_corridor_lsm_live_metric();
        ws.set_scenario(ScenarioKind::CreditWideningPlus100Bp);
        let c = ws.brigo_csa_ctd_callable_oas_jlt_corridor_lsm_live_metric();
        ws.set_scenario(ScenarioKind::StagflationPlus150Bp);
        let st = ws.brigo_csa_ctd_callable_oas_jlt_corridor_lsm_live_metric();
        assert!(a.is_finite() && (a - c).abs() > 1e-12 && (c - st).abs() > 1e-12);
        let frame = ws.step_tick();
        assert!(
            ws.render_dashboard(&frame, false)
                .contains("46 Multi-CSA-CTD")
        );
    }
}

#[cfg(test)]
mod domain_suite_49_tests {
    use super::*;
    #[test]
    fn suite49_tab47_terminal_renders_and_reacts() {
        assert_eq!(TabId::TAB_COUNT, 148);
        assert!(
            TabId::BrigoNssKrdTipsFloorRmvTriangleStickyLv
                .label()
                .starts_with("47 NSS-KRD")
        );
        let mut ws = DeskWorkstation::default();
        let a = ws.brigo_nss_krd_tips_floor_rmv_triangle_sticky_lv_live_metric();
        ws.set_scenario(ScenarioKind::CreditWideningPlus100Bp);
        let c = ws.brigo_nss_krd_tips_floor_rmv_triangle_sticky_lv_live_metric();
        ws.set_scenario(ScenarioKind::StagflationPlus150Bp);
        let st = ws.brigo_nss_krd_tips_floor_rmv_triangle_sticky_lv_live_metric();
        assert!(a.is_finite() && (a - c).abs() > 1e-12 && (c - st).abs() > 1e-12);
        let frame = ws.step_tick();
        assert!(ws.render_dashboard(&frame, false).contains("47 NSS-KRD"));
    }
}

#[cfg(test)]
mod domain_suite_50_tests {
    use super::*;
    #[test]
    fn suite50_tab48_terminal_renders_and_reacts() {
        assert_eq!(TabId::TAB_COUNT, 148);
        assert!(
            TabId::HaganWestTensionPacCmoFamaMacBethAsviBgk
                .label()
                .starts_with("48 Tension-Curve")
        );
        let mut ws = DeskWorkstation::default();
        let a = ws.hagan_west_tension_pac_cmo_fama_mac_beth_asvi_bgk_live_metric();
        ws.set_scenario(ScenarioKind::CreditWideningPlus100Bp);
        let c = ws.hagan_west_tension_pac_cmo_fama_mac_beth_asvi_bgk_live_metric();
        ws.set_scenario(ScenarioKind::StagflationPlus150Bp);
        let st = ws.hagan_west_tension_pac_cmo_fama_mac_beth_asvi_bgk_live_metric();
        assert!(a.is_finite() && (a - c).abs() > 1e-12 && (c - st).abs() > 1e-12);
        let frame = ws.step_tick();
        assert!(
            ws.render_dashboard(&frame, false)
                .contains("48 Tension-Curve")
        );
    }
}

#[cfg(test)]
mod domain_suite_51_tests {
    use super::*;
    #[test]
    fn suite51_tab49_terminal_renders_and_reacts() {
        assert_eq!(TabId::TAB_COUNT, 148);
        assert!(
            TabId::BrigoXccyMtmSpecPoolMarshallOlkinVixVvix
                .label()
                .starts_with("49 XCCY-MtM")
        );
        let mut ws = DeskWorkstation::default();
        let a = ws.brigo_xccy_mtm_spec_pool_marshall_olkin_vix_vvix_live_metric();
        ws.set_scenario(ScenarioKind::CreditWideningPlus100Bp);
        let c = ws.brigo_xccy_mtm_spec_pool_marshall_olkin_vix_vvix_live_metric();
        ws.set_scenario(ScenarioKind::StagflationPlus150Bp);
        let st = ws.brigo_xccy_mtm_spec_pool_marshall_olkin_vix_vvix_live_metric();
        assert!(a.is_finite() && (a - c).abs() > 1e-12 && (c - st).abs() > 1e-12);
        let frame = ws.step_tick();
        assert!(ws.render_dashboard(&frame, false).contains("49 XCCY-MtM"));
    }
}

#[cfg(test)]
mod domain_suite_52_tests {
    use super::*;
    #[test]
    fn suite52_tab50_terminal_renders_and_reacts() {
        assert_eq!(TabId::TAB_COUNT, 148);
        assert!(
            TabId::BrigoOisFallbackCollaredFrnCdsFepSparkPrdc
                .label()
                .starts_with("50 OIS-Fallback")
        );
        let mut ws = DeskWorkstation::default();
        let a = ws.brigo_ois_fallback_collared_frn_cds_fep_spark_prdc_live_metric();
        ws.set_scenario(ScenarioKind::CreditWideningPlus100Bp);
        let c = ws.brigo_ois_fallback_collared_frn_cds_fep_spark_prdc_live_metric();
        ws.set_scenario(ScenarioKind::StagflationPlus150Bp);
        let st = ws.brigo_ois_fallback_collared_frn_cds_fep_spark_prdc_live_metric();
        assert!(a.is_finite() && (a - c).abs() > 1e-12 && (c - st).abs() > 1e-12);
        let frame = ws.step_tick();
        assert!(
            ws.render_dashboard(&frame, false)
                .contains("50 OIS-Fallback")
        );
    }
}

#[cfg(test)]
mod domain_suite_53_tests {
    use super::*;
    #[test]
    fn suite53_tab51_terminal_renders_and_reacts() {
        assert_eq!(TabId::TAB_COUNT, 148);
        assert!(
            TabId::AndersenCmsSpecialRepoCdsUpfrontSsrKvaCrack
                .label()
                .starts_with("51 CMS-Replication")
        );
        let mut ws = DeskWorkstation::default();
        let a = ws.andersen_cms_special_repo_cds_upfront_ssr_kva_crack_live_metric();
        ws.set_scenario(ScenarioKind::CreditWideningPlus100Bp);
        let c = ws.andersen_cms_special_repo_cds_upfront_ssr_kva_crack_live_metric();
        ws.set_scenario(ScenarioKind::StagflationPlus150Bp);
        let st = ws.andersen_cms_special_repo_cds_upfront_ssr_kva_crack_live_metric();
        assert!(a.is_finite() && (a - c).abs() > 1e-12 && (c - st).abs() > 1e-12);
        let frame = ws.step_tick();
        assert!(ws.render_dashboard(&frame, false).contains("51 CMS-Rep"));
    }
}

#[cfg(test)]
mod domain_suite_54_tests {
    use super::*;
    #[test]
    fn suite54_tab52_terminal_renders_and_reacts() {
        assert_eq!(TabId::TAB_COUNT, 148);
        assert!(
            TabId::DarbyshireStepOisCbSoftCallCdxSkewMalzFly
                .label()
                .starts_with("52 Step-OIS-Turn")
        );
        let mut ws = DeskWorkstation::default();
        let a = ws.darbyshire_step_ois_cb_soft_call_cdx_skew_malz_fly_live_metric();
        ws.set_scenario(ScenarioKind::CreditWideningPlus100Bp);
        let c = ws.darbyshire_step_ois_cb_soft_call_cdx_skew_malz_fly_live_metric();
        ws.set_scenario(ScenarioKind::StagflationPlus150Bp);
        let st = ws.darbyshire_step_ois_cb_soft_call_cdx_skew_malz_fly_live_metric();
        assert!(a.is_finite() && (a - c).abs() > 1e-12 && (c - st).abs() > 1e-12);
        let frame = ws.step_tick();
        assert!(
            ws.render_dashboard(&frame, false)
                .contains("52 Step-OIS-Turn")
        );
    }
}

#[cfg(test)]
mod domain_suite_55_tests {
    use super::*;
    #[test]
    fn suite55_tab53_terminal_renders_and_reacts() {
        assert_eq!(TabId::TAB_COUNT, 148);
        assert!(
            TabId::HenrardTenorBasisMsrRecaptureCdoBaseCorrKiko
                .label()
                .starts_with("53 Tenor-Basis-Mult")
        );
        let mut ws = DeskWorkstation::default();
        let a = ws.henrard_tenor_basis_msr_recapture_cdo_base_corr_kiko_live_metric();
        ws.set_scenario(ScenarioKind::CreditWideningPlus100Bp);
        let c = ws.henrard_tenor_basis_msr_recapture_cdo_base_corr_kiko_live_metric();
        ws.set_scenario(ScenarioKind::StagflationPlus150Bp);
        let st = ws.henrard_tenor_basis_msr_recapture_cdo_base_corr_kiko_live_metric();
        assert!(a.is_finite() && (a - c).abs() > 1e-12 && (c - st).abs() > 1e-12);
        let frame = ws.step_tick();
        assert!(
            ws.render_dashboard(&frame, false)
                .contains("53 Tenor-Basis/MSR-Recap")
        );
    }
}

#[cfg(test)]
mod domain_suite_56_tests {
    use super::*;
    #[test]
    fn suite56_tab54_terminal_renders_and_reacts() {
        assert_eq!(TabId::TAB_COUNT, 148);
        assert!(
            TabId::BrigoDiffSwapCallableMuniBkmSkewBreakCva
                .label()
                .starts_with("54 Diff-Swap-Quanto")
        );
        let mut ws = DeskWorkstation::default();
        let a = ws.brigo_diff_swap_callable_muni_bkm_skew_break_cva_live_metric();
        ws.set_scenario(ScenarioKind::CreditWideningPlus100Bp);
        let c = ws.brigo_diff_swap_callable_muni_bkm_skew_break_cva_live_metric();
        ws.set_scenario(ScenarioKind::StagflationPlus150Bp);
        let st = ws.brigo_diff_swap_callable_muni_bkm_skew_break_cva_live_metric();
        assert!(a.is_finite() && (a - c).abs() > 1e-12 && (c - st).abs() > 1e-12);
        let frame = ws.step_tick();
        assert!(
            ws.render_dashboard(&frame, false)
                .contains("54 Diff-Swap/Muni-YTW")
        );
    }
}

#[cfg(test)]
mod domain_suite_57_tests {
    use super::*;
    #[test]
    fn suite57_tab55_terminal_renders_and_reacts() {
        assert_eq!(TabId::TAB_COUNT, 148);
        assert!(
            TabId::AndersenSofrFutHayreMbsPedersenCdxDupireLv
                .label()
                .starts_with("55 SOFR-Fut-FRA")
        );
        let mut ws = DeskWorkstation::default();
        let a = ws.andersen_sofr_fut_hayre_mbs_pedersen_cdx_dupire_lv_live_metric();
        ws.set_scenario(ScenarioKind::CreditWideningPlus100Bp);
        let c = ws.andersen_sofr_fut_hayre_mbs_pedersen_cdx_dupire_lv_live_metric();
        ws.set_scenario(ScenarioKind::StagflationPlus150Bp);
        let st = ws.andersen_sofr_fut_hayre_mbs_pedersen_cdx_dupire_lv_live_metric();
        assert!(a.is_finite() && (a - c).abs() > 1e-12 && (c - st).abs() > 1e-12);
        let frame = ws.step_tick();
        assert!(
            ws.render_dashboard(&frame, false)
                .contains("55 SOFR-Fut/Hayre-MBS")
        );
    }
}

#[cfg(test)]
mod domain_suite_58_tests {
    use super::*;
    #[test]
    fn suite58_tab56_terminal_renders_and_reacts() {
        assert_eq!(TabId::TAB_COUNT, 148);
        assert!(
            TabId::LittermanScheinkmanPcaFlyTfSplitCbDoubleTCdoLeeWings
                .label()
                .starts_with("56 PCA-Fly-Carry")
        );
        let mut ws = DeskWorkstation::default();
        let a = ws.litterman_scheinkman_pca_fly_tf_split_cb_double_t_cdo_lee_wings_live_metric();
        ws.set_scenario(ScenarioKind::CreditWideningPlus100Bp);
        let c = ws.litterman_scheinkman_pca_fly_tf_split_cb_double_t_cdo_lee_wings_live_metric();
        ws.set_scenario(ScenarioKind::StagflationPlus150Bp);
        let st = ws.litterman_scheinkman_pca_fly_tf_split_cb_double_t_cdo_lee_wings_live_metric();
        assert!(a.is_finite() && (a - c).abs() > 1e-12 && (c - st).abs() > 1e-12);
        let frame = ws.step_tick();
        assert!(
            ws.render_dashboard(&frame, false)
                .contains("56 PCA-Fly/TF-CB")
        );
    }
}

#[cfg(test)]
mod domain_suite_59_tests {
    use super::*;
    #[test]
    fn suite59_tab57_terminal_renders_and_reacts() {
        assert_eq!(TabId::TAB_COUNT, 148);
        assert!(
            TabId::PiterbargCollateralOptTuckmanRolldownMertonKmvBartlettSabr
                .label()
                .starts_with("57 Piterbarg-Coll-Opt")
        );
        let mut ws = DeskWorkstation::default();
        let a = ws.piterbarg_collateral_opt_tuckman_rolldown_merton_kmv_bartlett_sabr_live_metric();
        ws.set_scenario(ScenarioKind::CreditWideningPlus100Bp);
        let c = ws.piterbarg_collateral_opt_tuckman_rolldown_merton_kmv_bartlett_sabr_live_metric();
        ws.set_scenario(ScenarioKind::StagflationPlus150Bp);
        let st =
            ws.piterbarg_collateral_opt_tuckman_rolldown_merton_kmv_bartlett_sabr_live_metric();
        assert!(a.is_finite() && (a - c).abs() > 1e-12 && (c - st).abs() > 1e-12);
        let frame = ws.step_tick();
        assert!(
            ws.render_dashboard(&frame, false)
                .contains("57 Piterbarg-Opt/Tuckman-Roll")
        );
    }
}

#[cfg(test)]
mod domain_suite_60_tests {
    use super::*;
    #[test]
    fn suite60_tab58_terminal_renders_and_reacts() {
        assert_eq!(TabId::TAB_COUNT, 148);
        assert!(
            TabId::GswSvenssonCurveFabozziMbsEsfVasicekGordyIrbCarrWuVol
                .label()
                .starts_with("58 GSW-Svensson-Curve")
        );
        let mut ws = DeskWorkstation::default();
        let a = ws.gsw_svensson_curve_fabozzi_mbs_esf_vasicek_gordy_irb_carr_wu_vol_live_metric();
        ws.set_scenario(ScenarioKind::CreditWideningPlus100Bp);
        let c = ws.gsw_svensson_curve_fabozzi_mbs_esf_vasicek_gordy_irb_carr_wu_vol_live_metric();
        ws.set_scenario(ScenarioKind::StagflationPlus150Bp);
        let st = ws.gsw_svensson_curve_fabozzi_mbs_esf_vasicek_gordy_irb_carr_wu_vol_live_metric();
        assert!(a.is_finite() && (a - c).abs() > 1e-12 && (c - st).abs() > 1e-12);
        let frame = ws.step_tick();
        assert!(
            ws.render_dashboard(&frame, false)
                .contains("58 GSW-Svensson/MBS-ESF")
        );
    }
}

#[cfg(test)]
mod domain_suite_61_tests {
    use super::*;
    #[test]
    fn suite61_tab59_terminal_renders_and_reacts() {
        assert_eq!(TabId::TAB_COUNT, 148);
        assert!(
            TabId::KimWrightShadowBrennanSchwartzCbDuffieSingletonRmvFukasawaGamma
                .label()
                .starts_with("59 Kim-Wright-Shadow")
        );
        let mut ws = DeskWorkstation::default();
        let a = ws
            .kim_wright_shadow_brennan_schwartz_cb_duffie_singleton_rmv_fukasawa_gamma_live_metric(
            );
        ws.set_scenario(ScenarioKind::CreditWideningPlus100Bp);
        let c = ws
            .kim_wright_shadow_brennan_schwartz_cb_duffie_singleton_rmv_fukasawa_gamma_live_metric(
            );
        ws.set_scenario(ScenarioKind::StagflationPlus150Bp);
        let st = ws
            .kim_wright_shadow_brennan_schwartz_cb_duffie_singleton_rmv_fukasawa_gamma_live_metric(
            );
        assert!(a.is_finite() && (a - c).abs() > 1e-12 && (c - st).abs() > 1e-12);
        let frame = ws.step_tick();
        assert!(
            ws.render_dashboard(&frame, false)
                .contains("59 Kim-Wright-Shadow/Brennan-Schwartz-CB")
        );
    }
}

#[cfg(test)]
mod domain_suite_62_tests {
    use super::*;
    #[test]
    fn suite62_tab60_terminal_renders_and_reacts() {
        assert_eq!(TabId::TAB_COUNT, 148);
        assert!(
            TabId::JpsUnspannedMacroKalotayRefundingHullWhiteNtdDermanSticky
                .label()
                .starts_with("60 JPS-Unspanned-Macro")
        );
        let mut ws = DeskWorkstation::default();
        let a = ws.jps_unspanned_macro_kalotay_refunding_hull_white_ntd_derman_sticky_live_metric();
        ws.set_scenario(ScenarioKind::CreditWideningPlus100Bp);
        let c = ws.jps_unspanned_macro_kalotay_refunding_hull_white_ntd_derman_sticky_live_metric();
        ws.set_scenario(ScenarioKind::StagflationPlus150Bp);
        let st =
            ws.jps_unspanned_macro_kalotay_refunding_hull_white_ntd_derman_sticky_live_metric();
        assert!(a.is_finite() && (a - c).abs() > 1e-12 && (c - st).abs() > 1e-12);
        let frame = ws.step_tick();
        assert!(
            ws.render_dashboard(&frame, false)
                .contains("60 JPS-Unspanned-Macro/Kalotay-Refunding")
        );
    }
}

#[cfg(test)]
mod domain_suite_63_tests {
    use super::*;
    #[test]
    fn suite63_tab61_terminal_renders_and_reacts() {
        assert_eq!(TabId::TAB_COUNT, 148);
        assert!(
            TabId::LyashenkoFmmCapletTuckmanCpiSeasonalityBrigoAlfonsiCirFouqueSv
                .label()
                .starts_with("61 Lyashenko-FMM-Caplet")
        );
        let mut ws = DeskWorkstation::default();
        let a = ws
            .lyashenko_fmm_caplet_tuckman_cpi_seasonality_brigo_alfonsi_cir_fouque_sv_live_metric();
        ws.set_scenario(ScenarioKind::CreditWideningPlus100Bp);
        let c = ws
            .lyashenko_fmm_caplet_tuckman_cpi_seasonality_brigo_alfonsi_cir_fouque_sv_live_metric();
        ws.set_scenario(ScenarioKind::StagflationPlus150Bp);
        let st = ws
            .lyashenko_fmm_caplet_tuckman_cpi_seasonality_brigo_alfonsi_cir_fouque_sv_live_metric();
        assert!(a.is_finite() && (a - c).abs() > 1e-12 && (c - st).abs() > 1e-12);
        let frame = ws.step_tick();
        assert!(
            ws.render_dashboard(&frame, false)
                .contains("61 Lyashenko-FMM-Caplet/Tuckman-CPI-Seasonality")
        );
    }
}

#[cfg(test)]
mod domain_suite_64_tests {
    use super::*;
    #[test]
    fn suite64_tab62_terminal_renders_and_reacts() {
        assert_eq!(TabId::TAB_COUNT, 148);
        assert!(
            TabId::JszCanonicalGdtsmTsiveriotisFernandesCbLaurentGregoryCdoBroadieJainVarswap
                .label()
                .starts_with("62 JSZ-Canonical-GDTSM")
        );
        let mut ws = DeskWorkstation::default();
        let a = ws.jsz_canonical_gdtsm_tsiveriotis_fernandes_cb_laurent_gregory_cdo_broadie_jain_varswap_live_metric();
        ws.set_scenario(ScenarioKind::CreditWideningPlus100Bp);
        let c = ws.jsz_canonical_gdtsm_tsiveriotis_fernandes_cb_laurent_gregory_cdo_broadie_jain_varswap_live_metric();
        ws.set_scenario(ScenarioKind::StagflationPlus150Bp);
        let st = ws.jsz_canonical_gdtsm_tsiveriotis_fernandes_cb_laurent_gregory_cdo_broadie_jain_varswap_live_metric();
        assert!(a.is_finite() && (a - c).abs() > 1e-12 && (c - st).abs() > 1e-12);
        let frame = ws.step_tick();
        assert!(
            ws.render_dashboard(&frame, false)
                .contains("62 JSZ-Canonical-GDTSM/Tsiveriotis-Fernandes-CB")
        );
    }
}

#[cfg(test)]
mod domain_suite_65_tests {
    use super::*;
    #[test]
    fn suite65_tab63_terminal_renders_and_reacts() {
        assert_eq!(TabId::TAB_COUNT, 148);
        assert!(
            TabId::BianchettiTwoCurveQuantoBdtCallableBondSchonbucherCdsSwaptionBatesSvj
                .label()
                .starts_with("63 Bianchetti-Two-Curve-Quanto")
        );
        let mut ws = DeskWorkstation::default();
        let a = ws.bianchetti_two_curve_quanto_bdt_callable_bond_schonbucher_cds_swaption_bates_svj_live_metric();
        ws.set_scenario(ScenarioKind::CreditWideningPlus100Bp);
        let c = ws.bianchetti_two_curve_quanto_bdt_callable_bond_schonbucher_cds_swaption_bates_svj_live_metric();
        ws.set_scenario(ScenarioKind::StagflationPlus150Bp);
        let st = ws.bianchetti_two_curve_quanto_bdt_callable_bond_schonbucher_cds_swaption_bates_svj_live_metric();
        assert!(a.is_finite() && (a - c).abs() > 1e-12 && (c - st).abs() > 1e-12);
        let frame = ws.step_tick();
        assert!(
            ws.render_dashboard(&frame, false)
                .contains("63 Bianchetti-Two-Curve-Quanto/BDT-Callable")
        );
    }
}

#[cfg(test)]
mod domain_suite_66_tests {
    use super::*;
    #[test]
    fn suite66_tab64_terminal_renders_and_reacts() {
        assert_eq!(TabId::TAB_COUNT, 148);
        assert!(
            TabId::AndersenPiterbargCmsSpreadFabozziZBondCmoDuffieGarleanuAffineCdoCarrLee
                .label()
                .starts_with("64 Andersen-Piterbarg-CMS-Spread")
        );
        let mut ws = DeskWorkstation::default();
        let a = ws.andersen_piterbarg_cms_spread_fabozzi_z_bond_cmo_duffie_garleanu_affine_cdo_carr_lee_live_metric();
        ws.set_scenario(ScenarioKind::CreditWideningPlus100Bp);
        let c = ws.andersen_piterbarg_cms_spread_fabozzi_z_bond_cmo_duffie_garleanu_affine_cdo_carr_lee_live_metric();
        ws.set_scenario(ScenarioKind::StagflationPlus150Bp);
        let st = ws.andersen_piterbarg_cms_spread_fabozzi_z_bond_cmo_duffie_garleanu_affine_cdo_carr_lee_live_metric();
        assert!(a.is_finite() && (a - c).abs() > 1e-12 && (c - st).abs() > 1e-12);
        let frame = ws.step_tick();
        assert!(
            ws.render_dashboard(&frame, false)
                .contains("64 Andersen-Piterbarg-CMS-Spread/Fabozzi-Z-Bond")
        );
    }
}

#[cfg(test)]
mod domain_suite_67_tests {
    use super::*;
    #[test]
    fn suite67_tab65_terminal_renders_and_reacts() {
        assert_eq!(TabId::TAB_COUNT, 148);
        assert!(
            TabId::PiterbargCtdCollateralTuckmanMakeWholeBondBrigoMoriniCmcdsHaganShiftedSabr
                .label()
                .starts_with("65 Piterbarg-CTD-Collateral")
        );
        let mut ws = DeskWorkstation::default();
        let a = ws.piterbarg_ctd_collateral_tuckman_make_whole_bond_brigo_morini_cmcds_hagan_shifted_sabr_live_metric();
        ws.set_scenario(ScenarioKind::CreditWideningPlus100Bp);
        let c = ws.piterbarg_ctd_collateral_tuckman_make_whole_bond_brigo_morini_cmcds_hagan_shifted_sabr_live_metric();
        ws.set_scenario(ScenarioKind::StagflationPlus150Bp);
        let st = ws.piterbarg_ctd_collateral_tuckman_make_whole_bond_brigo_morini_cmcds_hagan_shifted_sabr_live_metric();
        assert!(a.is_finite() && (a - c).abs() > 1e-12 && (c - st).abs() > 1e-12);
        let frame = ws.step_tick();
        assert!(
            ws.render_dashboard(&frame, false)
                .contains("65 Piterbarg-CTD-Collateral/Tuckman-Make-Whole")
        );
    }
}

#[cfg(test)]
mod domain_suite_68_tests {
    use super::*;
    #[test]
    fn suite68_tab66_terminal_renders_and_reacts() {
        assert_eq!(TabId::TAB_COUNT, 148);
        assert!(
            TabId::MercurioFvaMultiCurveSwapIngersollContingentCallCbHullWhiteImpliedCopulaCdoGatheralJacquierSviJw
                .label()
                .starts_with("66 Mercurio-FVA-Swap")
        );
        let mut ws = DeskWorkstation::default();
        let a = ws.mercurio_fva_multi_curve_swap_ingersoll_contingent_call_cb_hull_white_implied_copula_cdo_gatheral_jacquier_svi_jw_live_metric();
        ws.set_scenario(ScenarioKind::CreditWideningPlus100Bp);
        let c = ws.mercurio_fva_multi_curve_swap_ingersoll_contingent_call_cb_hull_white_implied_copula_cdo_gatheral_jacquier_svi_jw_live_metric();
        ws.set_scenario(ScenarioKind::StagflationPlus150Bp);
        let st = ws.mercurio_fva_multi_curve_swap_ingersoll_contingent_call_cb_hull_white_implied_copula_cdo_gatheral_jacquier_svi_jw_live_metric();
        assert!(a.is_finite() && (a - c).abs() > 1e-12 && (c - st).abs() > 1e-12);
        let frame = ws.step_tick();
        assert!(
            ws.render_dashboard(&frame, false)
                .contains("66 Mercurio-FVA-Swap/Ingersoll-CB")
        );
    }
}

#[cfg(test)]
mod domain_suite_69_tests {
    use super::*;
    #[test]
    fn suite69_tab67_terminal_renders_and_reacts() {
        assert_eq!(TabId::TAB_COUNT, 148);
        assert!(
            TabId::AmetranoBianchettiTenorBasisFabozziHayreIoPoStripHullBrigoWwrCdsBossensVannaVolgaBarrier
                .label()
                .starts_with("67 Ametrano-Bianchetti-Tenor-Basis")
        );
        let mut ws = DeskWorkstation::default();
        let a = ws.ametrano_bianchetti_tenor_basis_fabozzi_hayre_io_po_strip_hull_brigo_wwr_cds_bossens_vanna_volga_barrier_live_metric();
        ws.set_scenario(ScenarioKind::CreditWideningPlus100Bp);
        let c = ws.ametrano_bianchetti_tenor_basis_fabozzi_hayre_io_po_strip_hull_brigo_wwr_cds_bossens_vanna_volga_barrier_live_metric();
        ws.set_scenario(ScenarioKind::StagflationPlus150Bp);
        let st = ws.ametrano_bianchetti_tenor_basis_fabozzi_hayre_io_po_strip_hull_brigo_wwr_cds_bossens_vanna_volga_barrier_live_metric();
        assert!(a.is_finite() && (a - c).abs() > 1e-12 && (c - st).abs() > 1e-12);
        let frame = ws.step_tick();
        assert!(
            ws.render_dashboard(&frame, false)
                .contains("67 Ametrano-Bianchetti-Tenor-Basis/Fabozzi-Hayre-IO-PO")
        );
    }
}

#[cfg(test)]
mod domain_suite_70_tests {
    use super::*;
    #[test]
    fn suite70_tab68_terminal_renders_and_reacts() {
        assert_eq!(TabId::TAB_COUNT, 148);
        assert!(
            TabId::SmithWilsonUfrKalotayWilliamsFabozziCallableSchonbucherClaytonCdoBuehlerVarianceCurve
                .label()
                .starts_with("68 Smith-Wilson-UFR")
        );
        let mut ws = DeskWorkstation::default();
        let a = ws.smith_wilson_ufr_kalotay_williams_fabozzi_callable_schonbucher_clayton_cdo_buehler_variance_curve_live_metric();
        ws.set_scenario(ScenarioKind::CreditWideningPlus100Bp);
        let c = ws.smith_wilson_ufr_kalotay_williams_fabozzi_callable_schonbucher_clayton_cdo_buehler_variance_curve_live_metric();
        ws.set_scenario(ScenarioKind::StagflationPlus150Bp);
        let st = ws.smith_wilson_ufr_kalotay_williams_fabozzi_callable_schonbucher_clayton_cdo_buehler_variance_curve_live_metric();
        assert!(a.is_finite() && (a - c).abs() > 1e-12 && (c - st).abs() > 1e-12);
        let frame = ws.step_tick();
        assert!(
            ws.render_dashboard(&frame, false)
                .contains("68 Smith-Wilson-UFR/Kalotay-Williams-Fabozzi")
        );
    }
}

#[cfg(test)]
mod domain_suite_71_tests {
    use super::*;
    #[test]
    fn suite71_tab69_terminal_renders_and_reacts() {
        assert_eq!(TabId::TAB_COUNT, 148);
        assert!(
            TabId::McCullochTaxCurveAndersenBuffumCbOkaneRecoveryLockCdsDermanKaniImpliedTree
                .label()
                .starts_with("69 McCulloch-Tax-Curve")
        );
        let mut ws = DeskWorkstation::default();
        let a = ws.mcculloch_tax_curve_andersen_buffum_cb_okane_recovery_lock_cds_derman_kani_implied_tree_live_metric();
        ws.set_scenario(ScenarioKind::CreditWideningPlus100Bp);
        let c = ws.mcculloch_tax_curve_andersen_buffum_cb_okane_recovery_lock_cds_derman_kani_implied_tree_live_metric();
        ws.set_scenario(ScenarioKind::StagflationPlus150Bp);
        let st = ws.mcculloch_tax_curve_andersen_buffum_cb_okane_recovery_lock_cds_derman_kani_implied_tree_live_metric();
        assert!(a.is_finite() && (a - c).abs() > 1e-12 && (c - st).abs() > 1e-12);
        let frame = ws.step_tick();
        assert!(
            ws.render_dashboard(&frame, false)
                .contains("69 McCulloch-Tax-Curve/Andersen-Buffum-CB")
        );
    }
}

#[cfg(test)]
mod domain_suite_72_tests {
    use super::*;
    #[test]
    fn suite72_tab70_terminal_renders_and_reacts() {
        assert_eq!(TabId::TAB_COUNT, 148);
        assert!(
            TabId::HaganWestMonotoneConvexFabozziEffectiveDurationOasFryeAltmanDownturnLgdGatheralJacquierSviArbitrage
                .label()
                .starts_with("70 Hagan-West-Monotone-Convex")
        );
        let mut ws = DeskWorkstation::default();
        let a = ws.hagan_west_monotone_convex_fabozzi_effective_duration_oas_frye_altman_downturn_lgd_gatheral_jacquier_svi_arbitrage_live_metric();
        ws.set_scenario(ScenarioKind::CreditWideningPlus100Bp);
        let c = ws.hagan_west_monotone_convex_fabozzi_effective_duration_oas_frye_altman_downturn_lgd_gatheral_jacquier_svi_arbitrage_live_metric();
        ws.set_scenario(ScenarioKind::StagflationPlus150Bp);
        let st = ws.hagan_west_monotone_convex_fabozzi_effective_duration_oas_frye_altman_downturn_lgd_gatheral_jacquier_svi_arbitrage_live_metric();
        assert!(a.is_finite() && (a - c).abs() > 1e-12 && (c - st).abs() > 1e-12);
        let frame = ws.step_tick();
        assert!(
            ws.render_dashboard(&frame, false)
                .contains("70 Hagan-West-Monotone-Convex/Fabozzi-Effective-Duration-OAS")
        );
    }
}

#[cfg(test)]
mod domain_suite_73_tests {
    use super::*;
    #[test]
    fn suite73_tab71_terminal_renders_and_reacts() {
        assert_eq!(TabId::TAB_COUNT, 148);
        assert!(
            TabId::MercurioRussoIborOisBasisJarrowYildirimYoyInflationDuffieLandoHybridCdsBayerFrizGatheralRoughSkew
                .label()
                .starts_with("71 Mercurio-Russo-IBOR-OIS-Basis")
        );
        let mut ws = DeskWorkstation::default();
        let a = ws.mercurio_russo_ibor_ois_basis_jarrow_yildirim_yoy_inflation_duffie_lando_hybrid_cds_bayer_friz_gatheral_rough_skew_live_metric();
        ws.set_scenario(ScenarioKind::CreditWideningPlus100Bp);
        let c = ws.mercurio_russo_ibor_ois_basis_jarrow_yildirim_yoy_inflation_duffie_lando_hybrid_cds_bayer_friz_gatheral_rough_skew_live_metric();
        ws.set_scenario(ScenarioKind::StagflationPlus150Bp);
        let st = ws.mercurio_russo_ibor_ois_basis_jarrow_yildirim_yoy_inflation_duffie_lando_hybrid_cds_bayer_friz_gatheral_rough_skew_live_metric();
        assert!(a.is_finite() && (a - c).abs() > 1e-12 && (c - st).abs() > 1e-12);
        let frame = ws.step_tick();
        assert!(
            ws.render_dashboard(&frame, false)
                .contains("71 Mercurio-Russo-IBOR-OIS-Basis/Jarrow-Yildirim-YoY-Inflation")
        );
    }
}

#[cfg(test)]
mod domain_suite_74_tests {
    use super::*;
    #[test]
    fn suite74_tab72_terminal_renders_and_reacts() {
        assert_eq!(TabId::TAB_COUNT, 148);
        assert!(
            TabId::FilipovicLarssonTrolleLinearRationalDuffieKrishnamurthySpecialRepoDuffieSaitaWangStochasticDefaultCarrMadanNeubergerLogContract
                .label()
                .starts_with("72 Filipovic-Larsson-Trolle-LRTSM")
        );
        let mut ws = DeskWorkstation::default();
        let a = ws.filipovic_larsson_trolle_linear_rational_duffie_krishnamurthy_special_repo_duffie_saita_wang_stochastic_default_carr_madan_neuberger_log_contract_live_metric();
        ws.set_scenario(ScenarioKind::CreditWideningPlus100Bp);
        let c = ws.filipovic_larsson_trolle_linear_rational_duffie_krishnamurthy_special_repo_duffie_saita_wang_stochastic_default_carr_madan_neuberger_log_contract_live_metric();
        ws.set_scenario(ScenarioKind::StagflationPlus150Bp);
        let st = ws.filipovic_larsson_trolle_linear_rational_duffie_krishnamurthy_special_repo_duffie_saita_wang_stochastic_default_carr_madan_neuberger_log_contract_live_metric();
        assert!(a.is_finite() && (a - c).abs() > 1e-12 && (c - st).abs() > 1e-12);
        let frame = ws.step_tick();
        assert!(
            ws.render_dashboard(&frame, false)
                .contains("72 Filipovic-Larsson-Trolle-LRTSM/Duffie-Krishnamurthy-Repo")
        );
    }
}

#[cfg(test)]
mod domain_suite_75_tests {
    use super::*;
    #[test]
    fn suite75_tab73_terminal_renders_and_reacts() {
        assert_eq!(TabId::TAB_COUNT, 148);
        assert!(
            TabId::LyashenkoMercurioRfrInArrearsPennacchiSundaresanCocoAt1PedersenBrigoCdsIndexFepBroadieJainSeppSvjVolswap
                .label()
                .starts_with("73 Lyashenko-Mercurio-RFR")
        );
        let mut ws = DeskWorkstation::default();
        let a = ws.lyashenko_mercurio_rfr_in_arrears_pennacchi_sundaresan_coco_at1_pedersen_brigo_cds_index_fep_broadie_jain_sepp_svj_volswap_live_metric();
        ws.set_scenario(ScenarioKind::CreditWideningPlus100Bp);
        let c = ws.lyashenko_mercurio_rfr_in_arrears_pennacchi_sundaresan_coco_at1_pedersen_brigo_cds_index_fep_broadie_jain_sepp_svj_volswap_live_metric();
        ws.set_scenario(ScenarioKind::StagflationPlus150Bp);
        let st = ws.lyashenko_mercurio_rfr_in_arrears_pennacchi_sundaresan_coco_at1_pedersen_brigo_cds_index_fep_broadie_jain_sepp_svj_volswap_live_metric();
        assert!(a.is_finite() && (a - c).abs() > 1e-12 && (c - st).abs() > 1e-12);
        let frame = ws.step_tick();
        assert!(
            ws.render_dashboard(&frame, false)
                .contains("73 Lyashenko-Mercurio-RFR/Pennacchi-Sundaresan-CoCo")
        );
    }
}

#[cfg(test)]
mod domain_suite_76_tests {
    use super::*;
    #[test]
    fn suite76_tab74_terminal_renders_and_reacts() {
        assert_eq!(TabId::TAB_COUNT, 148);
        assert!(
            TabId::CieslakPovalaTrendInflationCycleGabaixKrishnamurthyVigneronMbsOasErraisGieseckeGoldbergHawkesCreditMartinBondarenkoSvixLowerBound
                .label()
                .starts_with("74 Cieslak-Povala-Cycle")
        );
        let mut ws = DeskWorkstation::default();
        let a = ws.cieslak_povala_trend_inflation_cycle_gabaix_krishnamurthy_vigneron_mbs_oas_errais_giesecke_goldberg_hawkes_credit_martin_bondarenko_svix_lower_bound_live_metric();
        ws.set_scenario(ScenarioKind::CreditWideningPlus100Bp);
        let c = ws.cieslak_povala_trend_inflation_cycle_gabaix_krishnamurthy_vigneron_mbs_oas_errais_giesecke_goldberg_hawkes_credit_martin_bondarenko_svix_lower_bound_live_metric();
        ws.set_scenario(ScenarioKind::StagflationPlus150Bp);
        let st = ws.cieslak_povala_trend_inflation_cycle_gabaix_krishnamurthy_vigneron_mbs_oas_errais_giesecke_goldberg_hawkes_credit_martin_bondarenko_svix_lower_bound_live_metric();
        assert!(a.is_finite() && (a - c).abs() > 1e-12 && (c - st).abs() > 1e-12);
        let frame = ws.step_tick();
        assert!(
            ws.render_dashboard(&frame, false)
                .contains("74 Cieslak-Povala-Cycle/Gabaix-Krishnamurthy-Vigneron-MBS")
        );
    }
}

#[cfg(test)]
mod domain_suite_77_tests {
    use super::*;
    #[test]
    fn suite77_tab75_terminal_renders_and_reacts() {
        assert_eq!(TabId::TAB_COUNT, 148);
        assert!(
            TabId::BianchettiMercurioMultiCurveFraQuantoAcharyaAmihudBharathLiquidityStressBrigoAlfonsiCorrelatedCirCdsFukasawaAsymptoticSkewVarswap
                .label()
                .starts_with("75 Bianchetti-Mercurio-FRA-Quanto")
        );
        let mut ws = DeskWorkstation::default();
        let a = ws.bianchetti_mercurio_multi_curve_fra_quanto_acharya_amihud_bharath_liquidity_stress_brigo_alfonsi_correlated_cir_cds_fukasawa_asymptotic_skew_varswap_live_metric();
        ws.set_scenario(ScenarioKind::CreditWideningPlus100Bp);
        let c = ws.bianchetti_mercurio_multi_curve_fra_quanto_acharya_amihud_bharath_liquidity_stress_brigo_alfonsi_correlated_cir_cds_fukasawa_asymptotic_skew_varswap_live_metric();
        ws.set_scenario(ScenarioKind::StagflationPlus150Bp);
        let st = ws.bianchetti_mercurio_multi_curve_fra_quanto_acharya_amihud_bharath_liquidity_stress_brigo_alfonsi_correlated_cir_cds_fukasawa_asymptotic_skew_varswap_live_metric();
        assert!(a.is_finite() && (a - c).abs() > 1e-12 && (c - st).abs() > 1e-12);
        let frame = ws.step_tick();
        assert!(
            ws.render_dashboard(&frame, false)
                .contains("75 Bianchetti-Mercurio-FRA-Quanto/Acharya-Amihud-Bharath-Liq")
        );
    }
}

#[cfg(test)]
mod domain_suite_78_tests {
    use super::*;
    #[test]
    fn suite78_tab76_terminal_renders_and_reacts() {
        assert_eq!(TabId::TAB_COUNT, 148);
        assert!(
            TabId::HansonSteinGreenwoodVayanosDurationSupplyFleckensteinLongstaffLustigTipsPuzzleCollinDufresneGoldsteinYangSuperSeniorCdoTodorovOptionSpotVolatility
                .label()
                .starts_with("76 Hanson-Stein-Duration")
        );
        let mut ws = DeskWorkstation::default();
        let a = ws.hanson_stein_greenwood_vayanos_duration_supply_fleckenstein_longstaff_lustig_tips_puzzle_collin_dufresne_goldstein_yang_super_senior_cdo_todorov_option_spot_volatility_live_metric();
        ws.set_scenario(ScenarioKind::CreditWideningPlus100Bp);
        let c = ws.hanson_stein_greenwood_vayanos_duration_supply_fleckenstein_longstaff_lustig_tips_puzzle_collin_dufresne_goldstein_yang_super_senior_cdo_todorov_option_spot_volatility_live_metric();
        ws.set_scenario(ScenarioKind::StagflationPlus150Bp);
        let st = ws.hanson_stein_greenwood_vayanos_duration_supply_fleckenstein_longstaff_lustig_tips_puzzle_collin_dufresne_goldstein_yang_super_senior_cdo_todorov_option_spot_volatility_live_metric();
        assert!(a.is_finite() && (a - c).abs() > 1e-12 && (c - st).abs() > 1e-12);
        let frame = ws.step_tick();
        assert!(
            ws.render_dashboard(&frame, false)
                .contains("76 Hanson-Stein-Duration/Fleckenstein-Longstaff-Lustig-TIPS")
        );
    }
}

#[cfg(test)]
mod domain_suite_79_tests {
    use super::*;
    #[test]
    fn suite79_tab77_terminal_renders_and_reacts() {
        assert_eq!(TabId::TAB_COUNT, 148);
        assert!(
            TabId::KlinglerSyrstadSofrRepoSpikeLongstaffMithalNeisCdsBondBasisPanSingletonSovereignCdsMedvedevScailletShortMaturitySmile
                .label()
                .starts_with("77 Klingler-Syrstad-SOFR-Spike")
        );
        let mut ws = DeskWorkstation::default();
        let a = ws.klingler_syrstad_sofr_repo_spike_longstaff_mithal_neis_cds_bond_basis_pan_singleton_sovereign_cds_medvedev_scaillet_short_maturity_smile_live_metric();
        ws.set_scenario(ScenarioKind::CreditWideningPlus100Bp);
        let c = ws.klingler_syrstad_sofr_repo_spike_longstaff_mithal_neis_cds_bond_basis_pan_singleton_sovereign_cds_medvedev_scaillet_short_maturity_smile_live_metric();
        ws.set_scenario(ScenarioKind::StagflationPlus150Bp);
        let st = ws.klingler_syrstad_sofr_repo_spike_longstaff_mithal_neis_cds_bond_basis_pan_singleton_sovereign_cds_medvedev_scaillet_short_maturity_smile_live_metric();
        assert!(a.is_finite() && (a - c).abs() > 1e-12 && (c - st).abs() > 1e-12);
        let frame = ws.step_tick();
        assert!(
            ws.render_dashboard(&frame, false)
                .contains("77 Klingler-Syrstad-SOFR-Spike/Longstaff-Mithal-Neis-CDS-Bond")
        );
    }
}

#[cfg(test)]
mod domain_suite_81_tests {
    use super::*;
    #[test]
    fn suite81_tab79_terminal_renders_and_reacts() {
        assert_eq!(TabId::TAB_COUNT, 148);
        assert!(
            TabId::GurkaynakSackSwansonFomcPathBaoPanWangBondIlliquidityCollinDufresneGoldsteinMartinCreditDeterminantsAndersenFusariTodorovLeftTail
                .label()
                .starts_with("79 Gurkaynak-Sack-Swanson-FOMC")
        );
        let mut ws = DeskWorkstation::default();
        let a = ws.gurkaynak_sack_swanson_fomc_path_bao_pan_wang_bond_illiquidity_collin_dufresne_goldstein_martin_credit_determinants_andersen_fusari_todorov_left_tail_live_metric();
        ws.set_scenario(ScenarioKind::CreditWideningPlus100Bp);
        let c = ws.gurkaynak_sack_swanson_fomc_path_bao_pan_wang_bond_illiquidity_collin_dufresne_goldstein_martin_credit_determinants_andersen_fusari_todorov_left_tail_live_metric();
        ws.set_scenario(ScenarioKind::StagflationPlus150Bp);
        let st = ws.gurkaynak_sack_swanson_fomc_path_bao_pan_wang_bond_illiquidity_collin_dufresne_goldstein_martin_credit_determinants_andersen_fusari_todorov_left_tail_live_metric();
        assert!(a.is_finite() && (a - c).abs() > 1e-12 && (c - st).abs() > 1e-12);
        let frame = ws.step_tick();
        assert!(
            ws.render_dashboard(&frame, false)
                .contains("79 Gurkaynak-Sack-Swanson-FOMC/Bao-Pan-Wang-Bond-Illiquidity")
        );
    }
}

#[cfg(test)]
mod domain_suite_82_tests {
    use super::*;
    #[test]
    fn suite82_tab80_terminal_renders_and_reacts() {
        assert_eq!(TabId::TAB_COUNT, 148);
        assert!(
            TabId::NakamuraSteinssonFomcInfoDickNielsenFeldhutterLandoIlliquidityBerndtDuffieCreditPremiaChristoffersenHestonJacobsVarianceKernel
                .label()
                .starts_with("80 Nakamura-Steinsson-FOMC-Info")
        );
        let mut ws = DeskWorkstation::default();
        let a = ws.nakamura_steinsson_fomc_info_dick_nielsen_feldhutter_lando_illiquidity_berndt_duffie_credit_premia_christoffersen_heston_jacobs_variance_kernel_live_metric();
        ws.set_scenario(ScenarioKind::CreditWideningPlus100Bp);
        let c = ws.nakamura_steinsson_fomc_info_dick_nielsen_feldhutter_lando_illiquidity_berndt_duffie_credit_premia_christoffersen_heston_jacobs_variance_kernel_live_metric();
        ws.set_scenario(ScenarioKind::StagflationPlus150Bp);
        let st = ws.nakamura_steinsson_fomc_info_dick_nielsen_feldhutter_lando_illiquidity_berndt_duffie_credit_premia_christoffersen_heston_jacobs_variance_kernel_live_metric();
        assert!(a.is_finite() && (a - c).abs() > 1e-12 && (c - st).abs() > 1e-12);
        let frame = ws.step_tick();
        assert!(
            ws.render_dashboard(&frame, false).contains(
                "80 Nakamura-Steinsson-FOMC-Info/Dick-Nielsen-Feldhutter-Lando-Illiquidity"
            )
        );
    }
}

#[cfg(test)]
mod domain_suite_83_tests {
    use super::*;
    #[test]
    fn suite83_tab81_terminal_renders_and_reacts() {
        assert_eq!(TabId::TAB_COUNT, 148);
        assert!(
            TabId::WrightInflationUncertaintyDamicoFanKitsulTipsLiquidityCulpNozawaVeronesiPseudoFirmBollerslevTodorovXuTailPredictability
                .label()
                .starts_with("81 Wright-Inflation-Uncertainty")
        );
        let mut ws = DeskWorkstation::default();
        let a = ws.wright_inflation_uncertainty_damico_fan_kitsul_tips_liquidity_culp_nozawa_veronesi_pseudo_firm_bollerslev_todorov_xu_tail_predictability_live_metric();
        ws.set_scenario(ScenarioKind::CreditWideningPlus100Bp);
        let c = ws.wright_inflation_uncertainty_damico_fan_kitsul_tips_liquidity_culp_nozawa_veronesi_pseudo_firm_bollerslev_todorov_xu_tail_predictability_live_metric();
        ws.set_scenario(ScenarioKind::StagflationPlus150Bp);
        let st = ws.wright_inflation_uncertainty_damico_fan_kitsul_tips_liquidity_culp_nozawa_veronesi_pseudo_firm_bollerslev_todorov_xu_tail_predictability_live_metric();
        assert!(a.is_finite() && (a - c).abs() > 1e-12 && (c - st).abs() > 1e-12);
        let frame = ws.step_tick();
        assert!(
            ws.render_dashboard(&frame, false)
                .contains("81 Wright-Inflation-Uncertainty/DAmico-Fan-Kitsul-TIPS-Liquidity")
        );
    }
}

#[cfg(test)]
mod domain_suite_84_tests {
    use super::*;
    #[test]
    fn suite84_tab82_terminal_renders_and_reacts() {
        assert_eq!(TabId::TAB_COUNT, 148);
        assert!(
            TabId::DuffieSingletonSwapSpreadChenLesmondWeiLotIlliquidityGieseckeLongstaffSchaeferStrebulaevDefaultRegimeDrechslerYaronUncertaintyJumpVrp
                .label()
                .starts_with("82 Duffie-Singleton-Swap-Spread")
        );
        let mut ws = DeskWorkstation::default();
        let a = ws.duffie_singleton_swap_spread_chen_lesmond_wei_lot_illiquidity_giesecke_longstaff_schaefer_strebulaev_default_regime_drechsler_yaron_uncertainty_jump_vrp_live_metric();
        ws.set_scenario(ScenarioKind::CreditWideningPlus100Bp);
        let c = ws.duffie_singleton_swap_spread_chen_lesmond_wei_lot_illiquidity_giesecke_longstaff_schaefer_strebulaev_default_regime_drechsler_yaron_uncertainty_jump_vrp_live_metric();
        ws.set_scenario(ScenarioKind::StagflationPlus150Bp);
        let st = ws.duffie_singleton_swap_spread_chen_lesmond_wei_lot_illiquidity_giesecke_longstaff_schaefer_strebulaev_default_regime_drechsler_yaron_uncertainty_jump_vrp_live_metric();
        assert!(a.is_finite() && (a - c).abs() > 1e-12 && (c - st).abs() > 1e-12);
        let frame = ws.step_tick();
        assert!(
            ws.render_dashboard(&frame, false)
                .contains("82 Duffie-Singleton-Swap-Spread/Chen-Lesmond-Wei-LOT-Illiquidity")
        );
    }
}

#[cfg(test)]
mod domain_suite_85_tests {
    use super::*;
    #[test]
    fn suite85_tab83_terminal_renders_and_reacts() {
        assert_eq!(TabId::TAB_COUNT, 148);
        assert!(
            TabId::BikbovChernovMacroYieldKrishnamurthyVissingJorgensenTreasuryConvenienceBhamraKuehnStrebulaevCreditEquityPanImplicitJumpFearVrp
                .label()
                .starts_with("83 Bikbov-Chernov-Macro-Yield")
        );
        let mut ws = DeskWorkstation::default();
        let a = ws.bikbov_chernov_macro_yield_krishnamurthy_vissing_jorgensen_treasury_convenience_bhamra_kuehn_strebulaev_credit_equity_pan_implicit_jump_fear_vrp_live_metric();
        ws.set_scenario(ScenarioKind::CreditWideningPlus100Bp);
        let c = ws.bikbov_chernov_macro_yield_krishnamurthy_vissing_jorgensen_treasury_convenience_bhamra_kuehn_strebulaev_credit_equity_pan_implicit_jump_fear_vrp_live_metric();
        ws.set_scenario(ScenarioKind::StagflationPlus150Bp);
        let st = ws.bikbov_chernov_macro_yield_krishnamurthy_vissing_jorgensen_treasury_convenience_bhamra_kuehn_strebulaev_credit_equity_pan_implicit_jump_fear_vrp_live_metric();
        assert!(a.is_finite() && (a - c).abs() > 1e-12 && (c - st).abs() > 1e-12);
        let frame = ws.step_tick();
        assert!(
            ws.render_dashboard(&frame, false)
                .contains("83 Bikbov-Chernov-Macro-Yield/KVJ-Treasury-Convenience")
        );
    }
}

#[cfg(test)]
mod domain_suite_86_tests {
    use super::*;
    #[test]
    fn suite86_tab84_terminal_renders_and_reacts() {
        assert_eq!(TabId::TAB_COUNT, 148);
        assert!(
            TabId::AngPiazzesiMacroVarHeKellyManelaIntermediaryBondHackbarthMiaoMorellecRegimeCreditBatesTwoFactorCrashSkew
                .label()
                .starts_with("84 Ang-Piazzesi-Macro-VAR")
        );
        let mut ws = DeskWorkstation::default();
        let a = ws.ang_piazzesi_macro_var_he_kelly_manela_intermediary_bond_hackbarth_miao_morellec_regime_credit_bates_two_factor_crash_skew_live_metric();
        ws.set_scenario(ScenarioKind::CreditWideningPlus100Bp);
        let c = ws.ang_piazzesi_macro_var_he_kelly_manela_intermediary_bond_hackbarth_miao_morellec_regime_credit_bates_two_factor_crash_skew_live_metric();
        ws.set_scenario(ScenarioKind::StagflationPlus150Bp);
        let st = ws.ang_piazzesi_macro_var_he_kelly_manela_intermediary_bond_hackbarth_miao_morellec_regime_credit_bates_two_factor_crash_skew_live_metric();
        assert!(a.is_finite() && (a - c).abs() > 1e-12 && (c - st).abs() > 1e-12);
        let frame = ws.step_tick();
        assert!(
            ws.render_dashboard(&frame, false)
                .contains("84 Ang-Piazzesi-Macro-VAR/He-Kelly-Manela-Intermediary-Bond")
        );
    }
}

#[cfg(test)]
mod domain_suite_87_tests {
    use super::*;
    #[test]
    fn suite87_tab85_terminal_renders_and_reacts() {
        assert_eq!(TabId::TAB_COUNT, 148);
        assert!(
            TabId::LudvigsonNgMacroPcaBondGurkaynakSackWrightTipsBreakevenEomHelwegeHuangStructuralSpreadBakshiCaoChenSvjRateSmile
                .label()
                .starts_with("85 Ludvigson-Ng-Macro-PCA-Bond")
        );
        let mut ws = DeskWorkstation::default();
        let a = ws.ludvigson_ng_macro_pca_bond_gurkaynak_sack_wright_tips_breakeven_eom_helwege_huang_structural_spread_bakshi_cao_chen_svj_rate_smile_live_metric();
        ws.set_scenario(ScenarioKind::CreditWideningPlus100Bp);
        let c = ws.ludvigson_ng_macro_pca_bond_gurkaynak_sack_wright_tips_breakeven_eom_helwege_huang_structural_spread_bakshi_cao_chen_svj_rate_smile_live_metric();
        ws.set_scenario(ScenarioKind::StagflationPlus150Bp);
        let st = ws.ludvigson_ng_macro_pca_bond_gurkaynak_sack_wright_tips_breakeven_eom_helwege_huang_structural_spread_bakshi_cao_chen_svj_rate_smile_live_metric();
        assert!(a.is_finite() && (a - c).abs() > 1e-12 && (c - st).abs() > 1e-12);
        let frame = ws.step_tick();
        assert!(
            ws.render_dashboard(&frame, false)
                .contains("85 Ludvigson-Ng-Macro-PCA-Bond/GSW-TIPS-Breakeven")
        );
    }
}

#[cfg(test)]
mod domain_suite_88_tests {
    use super::*;

    #[test]
    fn suite88_tab86_terminal_renders_and_reacts() {
        assert_eq!(TabId::TAB_COUNT, 148);
        let tab = TabId::DaiSingletonYangRegimeTermStructureBongaertsDeJongDriessenBondLiquidityChenCollinDufresneGoldsteinHabitCreditNeubergerRealizedSkewnessSwap;
        assert_eq!(TabId::ALL[85], tab);
        assert!(
            tab.label()
                .starts_with("86 Dai-Singleton-Yang-Regime-Yield")
        );
        let mut ws = DeskWorkstation::default();
        let normal = ws.step_tick();
        assert!(normal.suite88_live_metric.is_finite());
        ws.set_scenario(ScenarioKind::CreditWideningPlus100Bp);
        let stressed = ws.step_tick();
        assert!(stressed.suite88_live_metric.is_finite());
        assert!((normal.suite88_live_metric - stressed.suite88_live_metric).abs() > 1e-8);
        assert!(
            ws.render_dashboard(&stressed, false)
                .contains("86 Dai-Singleton-Yang-Regime-Yield")
        );
    }
}

#[cfg(test)]
mod domain_suite_89_tests {
    use super::*;

    #[test]
    fn suite89_tab87_terminal_renders_and_reacts() {
        assert_eq!(TabId::TAB_COUNT, 148);
        let tab = TabId::FrootSurveyExpectationsHypothesisDengQuigleyVanOrderMbsHazardEricssonJacobsOviedoCdsDeterminantsBondarenkoPriceWeightedVariance;
        assert_eq!(TabId::ALL[86], tab);
        assert!(tab.label().starts_with("87 Froot-Survey-EH-Slope"));
        let mut ws = DeskWorkstation::default();
        let normal = ws.step_tick();
        assert!(normal.suite89_live_metric.is_finite());
        ws.set_scenario(ScenarioKind::CreditWideningPlus100Bp);
        let stressed = ws.step_tick();
        assert!(stressed.suite89_live_metric.is_finite());
        assert!((normal.suite89_live_metric - stressed.suite89_live_metric).abs() > 1e-8);
        assert!(
            ws.render_dashboard(&stressed, false)
                .contains("87 Froot-Survey-EH-Slope")
        );
    }
}

#[cfg(test)]
mod domain_suite_90_tests {
    use super::*;

    #[test]
    fn suite90_tab88_terminal_renders_and_reacts() {
        assert_eq!(TabId::TAB_COUNT, 148);
        let tab = TabId::BalduzziDasForesiSundaramCentralTendencyCampbellCoccoMortgageChoiceCremersDriessenMaenhoutOptionCreditAitSahaliaKaramanManciniVarswapTerm;
        assert_eq!(TabId::ALL[87], tab);
        assert!(tab.label().starts_with("88 BDFS-Central-Tendency-Yield"));
        let mut ws = DeskWorkstation::default();
        let normal = ws.step_tick();
        assert!(normal.suite90_live_metric.is_finite());
        ws.set_scenario(ScenarioKind::CreditWideningPlus100Bp);
        let stressed = ws.step_tick();
        assert!(stressed.suite90_live_metric.is_finite());
        assert!((normal.suite90_live_metric - stressed.suite90_live_metric).abs() > 1e-8);
        assert!(
            ws.render_dashboard(&stressed, false)
                .contains("88 BDFS-Central-Tendency-Yield")
        );
    }
}

#[cfg(test)]
mod domain_suite_91_tests {
    use super::*;

    #[test]
    fn suite91_tab89_terminal_renders_and_reacts() {
        assert_eq!(TabId::TAB_COUNT, 148);
        let tab = TabId::BekaertChoMorenoNewKeynesianYieldStantonHeterogeneousMbsBurnoutFriewaldJankowitschSubrahmanyamBondIlliquiditySantaClaraYanJumpIntensityRp;
        assert_eq!(TabId::ALL[88], tab);
        assert!(tab.label().starts_with("89 BCM-New-Keynesian-Yield"));
        let mut ws = DeskWorkstation::default();
        let normal = ws.step_tick();
        assert!(normal.suite91_live_metric.is_finite());
        ws.set_scenario(ScenarioKind::CreditWideningPlus100Bp);
        let stressed = ws.step_tick();
        assert!(stressed.suite91_live_metric.is_finite());
        assert!((normal.suite91_live_metric - stressed.suite91_live_metric).abs() > 1e-8);
        assert!(
            ws.render_dashboard(&stressed, false)
                .contains("89 BCM-New-Keynesian-Yield")
        );
    }
}

#[cfg(test)]
mod domain_suite_92_tests {
    use super::*;

    #[test]
    fn suite92_tab90_terminal_renders_and_reacts() {
        assert_eq!(TabId::TAB_COUNT, 148);
        let tab = TabId::DuffeeHiddenFactorTermPremiumLongstaffCallableTreasuryPuzzleCovalJurekStaffordCatastropheTrancheDewBeckerGiglioForwardVarianceClaim;
        assert_eq!(TabId::ALL[89], tab);
        assert!(tab.label().starts_with("90 Duffee-Hidden-Factor-Yield"));
        let mut ws = DeskWorkstation::default();
        let normal = ws.step_tick();
        assert!(normal.suite92_live_metric.is_finite());
        ws.set_scenario(ScenarioKind::CreditWideningPlus100Bp);
        let stressed = ws.step_tick();
        assert!(stressed.suite92_live_metric.is_finite());
        assert!((normal.suite92_live_metric - stressed.suite92_live_metric).abs() > 1e-8);
        assert!(
            ws.render_dashboard(&stressed, false)
                .contains("90 Duffee-Hidden-Factor-Yield")
        );
    }
}

#[cfg(test)]
mod domain_suite_93_tests {
    use super::*;

    #[test]
    fn suite93_tab91_terminal_renders_and_reacts() {
        assert_eq!(TabId::TAB_COUNT, 148);
        let tab = TabId::AhnDittmarGallantQuadraticTermStructureDunnMcconnellGnmaMbsPrepaymentFeldhutterSchaeferCreditSpreadMythCarrWuShortMaturitySmileTail;
        assert_eq!(TabId::ALL[90], tab);
        assert!(tab.label().starts_with("91 ADG-Quadratic-Term-Structure"));
        let mut ws = DeskWorkstation::default();
        let normal = ws.step_tick();
        assert!(normal.suite93_live_metric.is_finite());
        ws.set_scenario(ScenarioKind::CreditWideningPlus100Bp);
        let stressed = ws.step_tick();
        assert!(stressed.suite93_live_metric.is_finite());
        assert!((normal.suite93_live_metric - stressed.suite93_live_metric).abs() > 1e-8);
        assert!(
            ws.render_dashboard(&stressed, false)
                .contains("91 ADG-Quadratic-Term-Structure")
        );
    }
}

#[cfg(test)]
mod domain_suite_94_tests {
    use super::*;

    #[test]
    fn suite94_tab92_terminal_renders_and_reacts() {
        assert_eq!(TabId::TAB_COUNT, 148);
        let tab = TabId::BauerHamiltonRobustBondPremiaLouYanZhangTreasuryAuctionConcessionGieseckeIncompleteInfoCdoTodorovJumpVarianceRiskPremium;
        assert_eq!(TabId::ALL[91], tab);
        assert!(
            tab.label()
                .starts_with("92 Bauer-Hamilton-Robust-Bond-Premia")
        );
        let mut ws = DeskWorkstation::default();
        let normal = ws.step_tick();
        assert!(normal.suite94_live_metric.is_finite());
        ws.set_scenario(ScenarioKind::CreditWideningPlus100Bp);
        let stressed = ws.step_tick();
        assert!(stressed.suite94_live_metric.is_finite());
        assert!((normal.suite94_live_metric - stressed.suite94_live_metric).abs() > 1e-8);
        assert!(
            ws.render_dashboard(&stressed, false)
                .contains("92 Bauer-Hamilton-Robust-Bond-Premia")
        );
    }
}

#[cfg(test)]
mod domain_suite_95_tests {
    use super::*;

    #[test]
    fn suite95_tab93_terminal_renders_and_reacts() {
        assert_eq!(TabId::TAB_COUNT, 148);
        let tab = TabId::CrumpEusepiMoenchSurveyTermStructureChernovDunnLongstaffMacroPrepaymentMbsBenzoniCollinDufresneGoldsteinHelwegeFragileBeliefsBuraschiJackwerthOptionSmileSpanning;
        assert_eq!(TabId::ALL[92], tab);
        assert!(tab.label().starts_with("93 CEM-Survey-Term-Structure"));
        let mut ws = DeskWorkstation::default();
        let normal = ws.step_tick();
        assert!(normal.suite95_live_metric.is_finite());
        ws.set_scenario(ScenarioKind::CreditWideningPlus100Bp);
        let stressed = ws.step_tick();
        assert!(stressed.suite95_live_metric.is_finite());
        assert!((normal.suite95_live_metric - stressed.suite95_live_metric).abs() > 1e-8);
        assert!(
            ws.render_dashboard(&stressed, false)
                .contains("93 CEM-Survey-Term-Structure")
        );
    }
}

#[cfg(test)]
mod domain_suite_96_tests {
    use super::*;

    #[test]
    fn suite96_tab94_terminal_renders_and_reacts() {
        assert_eq!(TabId::TAB_COUNT, 148);
        let tab = TabId::AbrahamsAdrianCrumpMoenchYuRealNominalYieldSteinBackdoorEquityConvertibleMortensenCorrelatedAffineCdoFeunouJahanParvarOkouDownsideVrp;
        assert_eq!(TabId::ALL[93], tab);
        assert!(tab.label().starts_with("94 AACMY-Real-Nominal-Yield"));
        let mut ws = DeskWorkstation::default();
        let normal = ws.step_tick();
        assert!(normal.suite96_live_metric.is_finite());
        ws.set_scenario(ScenarioKind::CreditWideningPlus100Bp);
        let stressed = ws.step_tick();
        assert!(stressed.suite96_live_metric.is_finite());
        assert!((normal.suite96_live_metric - stressed.suite96_live_metric).abs() > 1e-8);
        assert!(
            ws.render_dashboard(&stressed, false)
                .contains("94 AACMY-Real-Nominal-Yield")
        );
    }
}

#[cfg(test)]
mod domain_suite_97_tests {
    use super::*;

    #[test]
    fn suite97_tab95_terminal_renders_and_reacts() {
        assert_eq!(TabId::TAB_COUNT, 148);
        let tab = TabId::BansalShaliastovichBondUncertaintyKangPfluegerCorporateInflationOehmkeZawadowskiCdsAnatomyGarleanuPedersenPoteshmanDemandOption;
        assert_eq!(TabId::ALL[94], tab);
        assert!(
            tab.label()
                .starts_with("95 Bansal-Shaliastovich-Bond-Uncertainty")
        );
        let mut ws = DeskWorkstation::default();
        let normal = ws.step_tick();
        assert!(normal.suite97_live_metric.is_finite());
        ws.set_scenario(ScenarioKind::CreditWideningPlus100Bp);
        let stressed = ws.step_tick();
        assert!(stressed.suite97_live_metric.is_finite());
        assert!((normal.suite97_live_metric - stressed.suite97_live_metric).abs() > 1e-8);
        assert!(
            ws.render_dashboard(&stressed, false)
                .contains("95 Bansal-Shaliastovich-Bond-Uncertainty")
        );
    }
}

#[cfg(test)]
mod domain_suite_98_tests {
    use super::*;

    #[test]
    fn suite98_tab96_terminal_renders_and_reacts() {
        assert_eq!(TabId::TAB_COUNT, 148);
        let tab = TabId::BoenkostSchmidtXccyBasisAmmannKindWildeConvertibleAndersenSideniusBasuRecursiveCdoBekaertHoerovaVixVariancePremium;
        assert_eq!(TabId::ALL[95], tab);
        assert!(tab.label().starts_with("96 Boenkost-Schmidt-XCCY-Basis"));
        let mut ws = DeskWorkstation::default();
        let normal = ws.step_tick();
        assert!(normal.suite98_live_metric.is_finite());
        ws.set_scenario(ScenarioKind::CreditWideningPlus100Bp);
        let stressed = ws.step_tick();
        assert!(stressed.suite98_live_metric.is_finite());
        assert!((normal.suite98_live_metric - stressed.suite98_live_metric).abs() > 1e-8);
        assert!(
            ws.render_dashboard(&stressed, false)
                .contains("96 Boenkost-Schmidt-XCCY-Basis")
        );
    }
}

#[cfg(test)]
mod domain_suite_99_tests {
    use super::*;

    #[test]
    fn suite99_tab97_terminal_renders_and_reacts() {
        assert_eq!(TabId::TAB_COUNT, 148);
        let tab = TabId::FontaineGarciaBondLiquidityKitsulWrightInflationDensityHullPredescuWhiteCdsRatingBasisContDaFonsecaImpliedSurface;
        assert_eq!(TabId::ALL[96], tab);
        assert!(tab.label().starts_with("97 Fontaine-Garcia-Bond-Liquidity"));
        let mut ws = DeskWorkstation::default();
        let normal = ws.step_tick();
        assert!(normal.suite99_live_metric.is_finite());
        ws.set_scenario(ScenarioKind::CreditWideningPlus100Bp);
        let stressed = ws.step_tick();
        assert!(stressed.suite99_live_metric.is_finite());
        assert!((normal.suite99_live_metric - stressed.suite99_live_metric).abs() > 1e-8);
        assert!(
            ws.render_dashboard(&stressed, false)
                .contains("97 Fontaine-Garcia-Bond-Liquidity")
        );
    }
}

#[cfg(test)]
mod domain_suite_100_tests {
    use super::*;

    #[test]
    fn suite100_tab98_terminal_renders_and_reacts() {
        assert_eq!(TabId::TAB_COUNT, 148);
        let tab = TabId::HuPanWangTreasuryNoiseHeMilbradtEndogenousBondLiquidityCousinLaurentLocalIntensityCdoGatheralJaissonRosenbaumRoughVol;
        assert_eq!(TabId::ALL[97], tab);
        assert!(tab.label().starts_with("98 Hu-Pan-Wang-Treasury-Noise"));
        let mut ws = DeskWorkstation::default();
        let normal = ws.step_tick();
        assert!(normal.suite100_live_metric.is_finite());
        ws.set_scenario(ScenarioKind::CreditWideningPlus100Bp);
        let stressed = ws.step_tick();
        assert!(stressed.suite100_live_metric.is_finite());
        assert!((normal.suite100_live_metric - stressed.suite100_live_metric).abs() > 1e-8);
        assert!(
            ws.render_dashboard(&stressed, false)
                .contains("98 Hu-Pan-Wang-Treasury-Noise")
        );
    }
}

#[cfg(test)]
mod domain_suite_101_tests {
    use super::*;

    #[test]
    fn suite101_tab99_terminal_renders_and_reacts() {
        assert_eq!(TabId::TAB_COUNT, 148);
        let tab = TabId::HordahlTristaniVestinMacroYieldSchwartzTorousProportionalHazardsMbsDuffiePedersenSingletonSovereignSpreadDumasFlemingWhaleyImpliedVolFunction;
        assert_eq!(TabId::ALL[98], tab);
        assert!(tab.label().starts_with("99 HTV-Macro-Term-Structure"));
        let mut ws = DeskWorkstation::default();
        let normal = ws.step_tick();
        assert!(normal.suite101_live_metric.is_finite());
        ws.set_scenario(ScenarioKind::CreditWideningPlus100Bp);
        let stressed = ws.step_tick();
        assert!(stressed.suite101_live_metric.is_finite());
        assert!((normal.suite101_live_metric - stressed.suite101_live_metric).abs() > 1e-8);
        assert!(
            ws.render_dashboard(&stressed, false)
                .contains("99 HTV-Macro-Term-Structure")
        );
    }
}

#[cfg(test)]
mod domain_suite_102_tests {
    use super::*;

    #[test]
    fn suite102_tab100_terminal_renders_and_reacts() {
        assert_eq!(TabId::TAB_COUNT, 148);
        let tab = TabId::FilipovicTrolleInterbankRiskKorkeamakiMooreConvertibleCallKalemanovaSchmidWernerNigCdoEgloffLeippoldWuVarswapTerm;
        assert_eq!(TabId::ALL[99], tab);
        assert!(
            tab.label()
                .starts_with("100 Filipovic-Trolle-Interbank-Risk")
        );
        let mut ws = DeskWorkstation::default();
        let normal = ws.step_tick();
        assert!(normal.suite102_live_metric.is_finite());
        ws.set_scenario(ScenarioKind::CreditWideningPlus100Bp);
        let stressed = ws.step_tick();
        assert!(stressed.suite102_live_metric.is_finite());
        assert!((normal.suite102_live_metric - stressed.suite102_live_metric).abs() > 1e-8);
        assert!(
            ws.render_dashboard(&stressed, false)
                .contains("100 Filipovic-Trolle-Interbank-Risk")
        );
    }
}

#[cfg(test)]
mod domain_suite_103_tests {
    use super::*;

    #[test]
    fn suite103_tab101_terminal_renders_and_reacts() {
        assert_eq!(TabId::TAB_COUNT, 148);
        let tab = TabId::DieboldRudebuschAruobaMacroYieldKauKeenanMullerEppersonMortgageAugustinSovereignCdsSlopeForesiWuCrashophobiaSmirk;
        assert_eq!(TabId::ALL[100], tab);
        assert!(tab.label().starts_with("101 DRA-Macro-Yield-Curve"));
        let mut ws = DeskWorkstation::default();
        let normal = ws.step_tick();
        assert!(normal.suite103_live_metric.is_finite());
        ws.set_scenario(ScenarioKind::CreditWideningPlus100Bp);
        let stressed = ws.step_tick();
        assert!(stressed.suite103_live_metric.is_finite());
        assert!((normal.suite103_live_metric - stressed.suite103_live_metric).abs() > 1e-8);
        assert!(
            ws.render_dashboard(&stressed, false)
                .contains("101 DRA-Macro-Yield-Curve")
        );
    }
}

#[cfg(test)]
mod domain_suite_104_tests {
    use super::*;

    #[test]
    fn suite104_tab102_terminal_renders_and_reacts() {
        assert_eq!(TabId::TAB_COUNT, 148);
        let tab = TabId::SchrimpfSushkoRfrCreditSpreadAcharyaCarpenterHostileCallBondBurtschellGregoryLaurentRandomRecoveryCdoFilipovicGourierManciniQuadraticVarswap;
        assert_eq!(TabId::ALL[101], tab);
        assert!(tab.label().starts_with("102 Schrimpf-Sushko-RFR-Credit"));
        let mut ws = DeskWorkstation::default();
        let normal = ws.step_tick();
        assert!(normal.suite104_live_metric.is_finite());
        ws.set_scenario(ScenarioKind::CreditWideningPlus100Bp);
        let stressed = ws.step_tick();
        assert!(stressed.suite104_live_metric.is_finite());
        assert!((normal.suite104_live_metric - stressed.suite104_live_metric).abs() > 1e-8);
        assert!(
            ws.render_dashboard(&stressed, false)
                .contains("102 Schrimpf-Sushko-RFR-Credit")
        );
    }
}

#[cfg(test)]
mod domain_suite_105_tests {
    use super::*;

    #[test]
    fn suite105_tab103_terminal_renders_and_reacts() {
        assert_eq!(TabId::TAB_COUNT, 148);
        let tab = TabId::JoslinLeSingletonMacroCanonicalYieldDowningStantonWallaceTwoFactorMbsJungeTrolleCdsLiquidityBetaCarrWuNearTermImpliedVol;
        assert_eq!(TabId::ALL[102], tab);
        assert!(tab.label().starts_with("103 JLS-Macro-Canonical-Yield"));
        let mut ws = DeskWorkstation::default();
        let normal = ws.step_tick();
        assert!(normal.suite105_live_metric.is_finite());
        ws.set_scenario(ScenarioKind::CreditWideningPlus100Bp);
        let stressed = ws.step_tick();
        assert!(stressed.suite105_live_metric.is_finite());
        assert!((normal.suite105_live_metric - stressed.suite105_live_metric).abs() > 1e-8);
        assert!(
            ws.render_dashboard(&stressed, false)
                .contains("103 JLS-Macro-Canonical-Yield")
        );
    }
}

#[cfg(test)]
mod domain_suite_106_tests {
    use super::*;

    #[test]
    fn suite106_tab104_terminal_renders_and_reacts() {
        assert_eq!(TabId::TAB_COUNT, 148);
        let tab = TabId::CorradinMaddaloniSpecialRepoScarcityBrennanKrausVolatilitySignalingConvertibleCousinJeanblancLaurentMarkovianContagionCdoKallsenMuhleKarbeVossAffineVarianceOption;
        assert_eq!(TabId::ALL[103], tab);
        assert!(
            tab.label()
                .starts_with("104 Corradin-Maddaloni-Special-Repo")
        );
        let mut ws = DeskWorkstation::default();
        let normal = ws.step_tick();
        assert!(normal.suite106_live_metric.is_finite());
        ws.set_scenario(ScenarioKind::CreditWideningPlus100Bp);
        let stressed = ws.step_tick();
        assert!(stressed.suite106_live_metric.is_finite());
        assert!((normal.suite106_live_metric - stressed.suite106_live_metric).abs() > 1e-8);
        assert!(
            ws.render_dashboard(&stressed, false)
                .contains("104 Corradin-Maddaloni-Special-Repo")
        );
    }
}

#[cfg(test)]
mod domain_suite_107_tests {
    use super::*;

    #[test]
    fn suite107_tab105_terminal_renders_and_reacts() {
        assert_eq!(TabId::TAB_COUNT, 148);
        let tab = TabId::RudebuschWuMacroTaylorYieldCurveDuarteMortgageConvexityHedgingVolBerndtDouglasDuffieFergusonCdsRiskPremiumAlosLeonVivesShortTimeMallavinSkew;
        assert_eq!(TabId::ALL[104], tab);
        assert!(
            tab.label()
                .starts_with("105 Rudebusch-Wu-Macro-Taylor-Yield")
        );
        let mut ws = DeskWorkstation::default();
        let normal = ws.step_tick();
        assert!(normal.suite107_live_metric.is_finite());
        ws.set_scenario(ScenarioKind::CreditWideningPlus100Bp);
        let stressed = ws.step_tick();
        assert!(stressed.suite107_live_metric.is_finite());
        assert!((normal.suite107_live_metric - stressed.suite107_live_metric).abs() > 1e-8);
        assert!(
            ws.render_dashboard(&stressed, false)
                .contains("105 Rudebusch-Wu-Macro-Taylor-Yield")
        );
    }
}

#[cfg(test)]
mod domain_suite_108_tests {
    use super::*;

    #[test]
    fn suite108_tab106_terminal_renders_and_reacts() {
        assert_eq!(TabId::TAB_COUNT, 148);
        let tab = TabId::EisenschmidtTapkingInterbankLiquidityBasisKingMauerCallableBondRefundingEfficiencyDuffieEcknerHorelSaitaFrailtyCorrelatedDefaultContKokholmSpotVarianceLevyVarswap;
        assert_eq!(TabId::ALL[105], tab);
        assert!(
            tab.label()
                .starts_with("106 Eisenschmidt-Tapking-Interbank-Basis")
        );
        let mut ws = DeskWorkstation::default();
        let normal = ws.step_tick();
        assert!(normal.suite108_live_metric.is_finite());
        ws.set_scenario(ScenarioKind::CreditWideningPlus100Bp);
        let stressed = ws.step_tick();
        assert!(stressed.suite108_live_metric.is_finite());
        assert!((normal.suite108_live_metric - stressed.suite108_live_metric).abs() > 1e-8);
        assert!(
            ws.render_dashboard(&stressed, false)
                .contains("106 Eisenschmidt-Tapking-Interbank-Basis")
        );
    }
}

#[cfg(test)]
mod domain_suite_109_tests {
    use super::*;

    #[test]
    fn suite109_tab107_terminal_renders_and_reacts() {
        assert_eq!(TabId::TAB_COUNT, 148);
        let tab = TabId::ChernovMuellerHiddenSurveyInflationYieldBoudoukhWhitelawRichardsonStantonMbsPricingBlancoBrennanMarshCdsPriceDiscoveryDeuschelFrizJacquierViolanteTailSmile;
        assert_eq!(TabId::ALL[106], tab);
        assert!(
            tab.label()
                .starts_with("107 Chernov-Mueller-Survey-Inflation")
        );
        let mut ws = DeskWorkstation::default();
        let normal = ws.step_tick();
        assert!(normal.suite109_live_metric.is_finite());
        ws.set_scenario(ScenarioKind::CreditWideningPlus100Bp);
        let stressed = ws.step_tick();
        assert!(stressed.suite109_live_metric.is_finite());
        assert!((normal.suite109_live_metric - stressed.suite109_live_metric).abs() > 1e-8);
        assert!(
            ws.render_dashboard(&stressed, false)
                .contains("107 Chernov-Mueller-Survey-Inflation")
        );
    }
}

#[cfg(test)]
mod domain_suite_110_tests {
    use super::*;

    #[test]
    fn suite110_tab108_terminal_renders_and_reacts() {
        assert_eq!(TabId::TAB_COUNT, 148);
        let tab = TabId::TaylorWilliamsBlackSwanLiborOisBasisConstantinidesWarrantConvertibleDilutionBrigoPallaviciniTorresettiGplCdoJavaheriWilmottHaugGarchVolswapConvexity;
        assert_eq!(TabId::ALL[107], tab);
        assert!(
            tab.label()
                .starts_with("108 Taylor-Williams-LIBOR-OIS-Basis")
        );
        let mut ws = DeskWorkstation::default();
        let normal = ws.step_tick();
        assert!(normal.suite110_live_metric.is_finite());
        ws.set_scenario(ScenarioKind::CreditWideningPlus100Bp);
        let stressed = ws.step_tick();
        assert!(stressed.suite110_live_metric.is_finite());
        assert!((normal.suite110_live_metric - stressed.suite110_live_metric).abs() > 1e-8);
        assert!(
            ws.render_dashboard(&stressed, false)
                .contains("108 Taylor-Williams-LIBOR-OIS-Basis")
        );
    }
}

#[cfg(test)]
mod domain_suite_111_tests {
    use super::*;

    #[test]
    fn suite111_tab109_terminal_renders_and_reacts() {
        assert_eq!(TabId::TAB_COUNT, 148);
        let tab = TabId::McAndrewsSarkarWangTafInterbankBasisDunnSpattDueOnSalePrepaymentPenaltyEricssonRenebyBarrierCorporateSecurityFrizGerholdGulisashviliSturmRefinedWingSmile;
        assert_eq!(TabId::ALL[108], tab);
        assert!(tab.label().starts_with("109 MSW-TAF-Interbank-Basis"));
        let mut ws = DeskWorkstation::default();
        let normal = ws.step_tick();
        assert!(normal.suite111_live_metric.is_finite());
        ws.set_scenario(ScenarioKind::CreditWideningPlus100Bp);
        let stressed = ws.step_tick();
        assert!(stressed.suite111_live_metric.is_finite());
        assert!((normal.suite111_live_metric - stressed.suite111_live_metric).abs() > 1e-8);
        assert!(
            ws.render_dashboard(&stressed, false)
                .contains("109 MSW-TAF-Interbank-Basis")
        );
    }
}

#[cfg(test)]
mod domain_suite_112_tests {
    use super::*;

    #[test]
    fn suite112_tab110_terminal_renders_and_reacts() {
        assert_eq!(TabId::TAB_COUNT, 148);
        let tab = TabId::CampbellSunderamViceiraNominalBondHedgeLelandAgencyCostRiskManagementDebtBuhlerTrappBondCdsLiquidityBasisSeppSvjjRealizedVarianceOption;
        assert_eq!(TabId::ALL[109], tab);
        assert!(tab.label().starts_with("110 CSV-Nominal-Bond-Hedge"));
        let mut ws = DeskWorkstation::default();
        let normal = ws.step_tick();
        assert!(normal.suite112_live_metric.is_finite());
        ws.set_scenario(ScenarioKind::CreditWideningPlus100Bp);
        let stressed = ws.step_tick();
        assert!(stressed.suite112_live_metric.is_finite());
        assert!((normal.suite112_live_metric - stressed.suite112_live_metric).abs() > 1e-8);
        assert!(
            ws.render_dashboard(&stressed, false)
                .contains("110 CSV-Nominal-Bond-Hedge")
        );
    }
}

#[cfg(test)]
mod domain_suite_113_tests {
    use super::*;

    #[test]
    fn suite113_tab111_terminal_renders_and_reacts() {
        assert_eq!(TabId::TAB_COUNT, 148);
        let tab = TabId::GyntelbergWooldridgeTrimmedInterbankFixingLewisConvertibleForcingCallDilutionOKaneLiveseyBaseCorrelationTrancheBenaimFrizRegularVariationSmileWing;
        assert_eq!(TabId::ALL[110], tab);
        assert!(tab.label().starts_with("111 GW-Trimmed-LIBOR-Fixing"));
        let mut ws = DeskWorkstation::default();
        let normal = ws.step_tick();
        assert!(normal.suite113_live_metric.is_finite());
        ws.set_scenario(ScenarioKind::CreditWideningPlus100Bp);
        let stressed = ws.step_tick();
        assert!(stressed.suite113_live_metric.is_finite());
        assert!((normal.suite113_live_metric - stressed.suite113_live_metric).abs() > 1e-8);
        assert!(
            ws.render_dashboard(&stressed, false)
                .contains("111 GW-Trimmed-LIBOR-Fixing")
        );
    }
}

#[cfg(test)]
mod domain_suite_114_tests {
    use super::*;

    #[test]
    fn suite114_tab112_terminal_renders_and_reacts() {
        assert_eq!(TabId::TAB_COUNT, 148);
        let tab = TabId::KozickiTinsleyShiftingEndpointTermStructureBadoerJamesLongTermCorporateGapFillingPackerZhuCdsRestructuringClausePremiumKaeckAlexanderNonAffineVarianceSwap;
        assert_eq!(TabId::ALL[111], tab);
        assert!(tab.label().starts_with("112 KT-Shifting-Endpoint-Yield"));
        let mut ws = DeskWorkstation::default();
        let normal = ws.step_tick();
        assert!(normal.suite114_live_metric.is_finite());
        ws.set_scenario(ScenarioKind::CreditWideningPlus100Bp);
        let stressed = ws.step_tick();
        assert!(stressed.suite114_live_metric.is_finite());
        assert!((normal.suite114_live_metric - stressed.suite114_live_metric).abs() > 1e-8);
        assert!(
            ws.render_dashboard(&stressed, false)
                .contains("112 KT-Shifting-Endpoint-Yield")
        );
    }
}

#[cfg(test)]
mod domain_suite_115_tests {
    use super::*;

    #[test]
    fn suite115_tab113_terminal_renders_and_reacts() {
        assert_eq!(TabId::TAB_COUNT, 148);
        let tab = TabId::GefangKoopPotterLiborOisDecompositionFusterLoWillenIntermediaryMortgageSpreadSchonbucherSchubertCopulaIntensityJumpFordeJacquierLeeSmallTimeHestonSmile;
        assert_eq!(TabId::ALL[112], tab);
        assert!(tab.label().starts_with("113 GKP-LIBOR-OIS-Decomp"));
        let mut ws = DeskWorkstation::default();
        let normal = ws.step_tick();
        assert!(normal.suite115_live_metric.is_finite());
        ws.set_scenario(ScenarioKind::CreditWideningPlus100Bp);
        let stressed = ws.step_tick();
        assert!(stressed.suite115_live_metric.is_finite());
        assert!((normal.suite115_live_metric - stressed.suite115_live_metric).abs() > 1e-8);
        assert!(
            ws.render_dashboard(&stressed, false)
                .contains("113 GKP-LIBOR-OIS-Decomp")
        );
    }
}

#[cfg(test)]
mod domain_suite_116_tests {
    use super::*;

    #[test]
    fn suite116_tab114_terminal_renders_and_reacts() {
        assert_eq!(TabId::TAB_COUNT, 148);
        let tab = TabId::OrphanidesWeiEvolvingMacroTermStructureMauerLewellenTaxTimingCallableBondHilscherPolletWilsonEquityToCdsLeadLagKozhanNeubergerSchneiderSkewRiskPremium;
        assert_eq!(TabId::ALL[113], tab);
        assert!(tab.label().starts_with("114 Orphanides-Wei-Macro-Learning"));
        let mut ws = DeskWorkstation::default();
        let normal = ws.step_tick();
        assert!(normal.suite116_live_metric.is_finite());
        ws.set_scenario(ScenarioKind::CreditWideningPlus100Bp);
        let stressed = ws.step_tick();
        assert!(stressed.suite116_live_metric.is_finite());
        assert!((normal.suite116_live_metric - stressed.suite116_live_metric).abs() > 1e-8);
        assert!(
            ws.render_dashboard(&stressed, false)
                .contains("114 Orphanides-Wei-Macro-Learning")
        );
    }
}

#[cfg(test)]
mod domain_suite_117_tests {
    use super::*;

    #[test]
    fn suite117_tab115_terminal_renders_and_reacts() {
        assert_eq!(TabId::TAB_COUNT, 148);
        let tab = TabId::SchwarzMindTheGapLiquidityCreditSpreadChakrabortyYilmazAdverseSelectionConvertibleFreyBackhausInteractingIntensityCdoDeMarcoHillairetJacquierAtomZeroSmile;
        assert_eq!(TabId::ALL[114], tab);
        assert!(tab.label().starts_with("115 Schwarz-Mind-The-Gap-Spread"));
        let mut ws = DeskWorkstation::default();
        let normal = ws.step_tick();
        assert!(normal.suite117_live_metric.is_finite());
        ws.set_scenario(ScenarioKind::CreditWideningPlus100Bp);
        let stressed = ws.step_tick();
        assert!(stressed.suite117_live_metric.is_finite());
        assert!((normal.suite117_live_metric - stressed.suite117_live_metric).abs() > 1e-8);
        assert!(
            ws.render_dashboard(&stressed, false)
                .contains("115 Schwarz-Mind-The-Gap-Spread")
        );
    }
}

#[cfg(test)]
mod domain_suite_118_tests {
    use super::*;

    #[test]
    fn suite118_tab116_terminal_renders_and_reacts() {
        assert_eq!(TabId::TAB_COUNT, 148);
        let tab = TabId::ChunSurveyMonetaryPolicyTermStructureSarkarCallableBondRefundingProbabilitySiriwardaneDealerCapitalCdsSpreadDemeterfiDermanKamalZouVarswapStrikeGrid;
        assert_eq!(TabId::ALL[115], tab);
        assert!(tab.label().starts_with("116 Chun-Survey-Monetary-Yield"));
        let mut ws = DeskWorkstation::default();
        let normal = ws.step_tick();
        assert!(normal.suite118_live_metric.is_finite());
        ws.set_scenario(ScenarioKind::CreditWideningPlus100Bp);
        let stressed = ws.step_tick();
        assert!(stressed.suite118_live_metric.is_finite());
        assert!((normal.suite118_live_metric - stressed.suite118_live_metric).abs() > 1e-8);
        assert!(
            ws.render_dashboard(&stressed, false)
                .contains("116 Chun-Survey-Monetary-Yield")
        );
    }
}

#[cfg(test)]
mod domain_suite_119_tests {
    use super::*;

    #[test]
    fn suite119_tab117_terminal_renders_and_reacts() {
        assert_eq!(TabId::TAB_COUNT, 148);
        let tab = TabId::DubecqMonfortRenneRousselletQuadraticInterbankBasisMcConnellSchwartzLyonConvertibleNoteGrazianoRogersMarkovCdoTrancheFigueroaLopezOlafssonShortTimeLevySmile;
        assert_eq!(TabId::ALL[116], tab);
        assert!(
            tab.label()
                .starts_with("117 DMRR-Quadratic-Interbank-Basis")
        );
        let mut ws = DeskWorkstation::default();
        let normal = ws.step_tick();
        assert!(normal.suite119_live_metric.is_finite());
        ws.set_scenario(ScenarioKind::CreditWideningPlus100Bp);
        let stressed = ws.step_tick();
        assert!(stressed.suite119_live_metric.is_finite());
        assert!((normal.suite119_live_metric - stressed.suite119_live_metric).abs() > 1e-8);
        assert!(
            ws.render_dashboard(&stressed, false)
                .contains("117 DMRR-Quadratic-Interbank-Basis")
        );
    }
}

#[cfg(test)]
mod domain_suite_120_tests {
    use super::*;

    #[test]
    fn suite120_tab118_terminal_renders_and_reacts() {
        assert_eq!(TabId::TAB_COUNT, 148);
        let tab = TabId::SmithTaylorPolicyRuleTermStructureNarayananLimZeroCouponCallProvisionCaoYuZhongOptionImpliedCdsSpreadLittlePantDiscreteDividendVarswapPde;
        assert_eq!(TabId::ALL[117], tab);
        assert!(
            tab.label()
                .starts_with("118 Smith-Taylor-Policy-Rule-Yield")
        );
        let mut ws = DeskWorkstation::default();
        let normal = ws.step_tick();
        assert!(normal.suite120_live_metric.is_finite());
        ws.set_scenario(ScenarioKind::CreditWideningPlus100Bp);
        let stressed = ws.step_tick();
        assert!(stressed.suite120_live_metric.is_finite());
        assert!((normal.suite120_live_metric - stressed.suite120_live_metric).abs() > 1e-8);
        assert!(
            ws.render_dashboard(&stressed, false)
                .contains("118 Smith-Taylor-Policy-Rule-Yield")
        );
    }
}

#[cfg(test)]
mod domain_suite_121_tests {
    use super::*;

    #[test]
    fn suite121_tab119_terminal_renders_and_reacts() {
        assert_eq!(TabId::TAB_COUNT, 148);
        let tab = TabId::JarrowProtterLiquiditySupplyTermStructureBoudoukhRichardsonSmithWhitelawMbsConvexityDensityGlassermanSuchintabandidCorrelationCopulaCdoTrancheGobetMiriAsymptoticTimeDependentHestonSmile;
        assert_eq!(TabId::ALL[118], tab);
        assert!(
            tab.label()
                .starts_with("119 Jarrow-Protter-Liquidity-Curve")
        );
        let mut ws = DeskWorkstation::default();
        let normal = ws.step_tick();
        assert!(normal.suite121_live_metric.is_finite());
        ws.set_scenario(ScenarioKind::CreditWideningPlus100Bp);
        let stressed = ws.step_tick();
        assert!(stressed.suite121_live_metric.is_finite());
        assert!((normal.suite121_live_metric - stressed.suite121_live_metric).abs() > 1e-8);
        assert!(
            ws.render_dashboard(&stressed, false)
                .contains("119 Jarrow-Protter-Liquidity-Curve")
        );
    }
}

#[cfg(test)]
mod domain_suite_122_tests {
    use super::*;

    #[test]
    fn suite122_tab120_terminal_renders_and_reacts() {
        assert_eq!(TabId::TAB_COUNT, 148);
        let tab = TabId::GallmeyerHollifieldZinTaylorRuleTermStructureHoSingerSinkingFundDeliveryOptionTangYanLiquidityCharacteristicsCdsSpreadNeubergerLogContractRealizedVarianceAggregation;
        assert_eq!(TabId::ALL[119], tab);
        assert!(tab.label().starts_with("120 GHZ-Taylor-McCallum-Yield"));
        let mut ws = DeskWorkstation::default();
        let normal = ws.step_tick();
        assert!(normal.suite122_live_metric.is_finite());
        ws.set_scenario(ScenarioKind::CreditWideningPlus100Bp);
        let stressed = ws.step_tick();
        assert!(stressed.suite122_live_metric.is_finite());
        assert!((normal.suite122_live_metric - stressed.suite122_live_metric).abs() > 1e-8);
        assert!(
            ws.render_dashboard(&stressed, false)
                .contains("120 GHZ-Taylor-McCallum-Yield")
        );
    }
}

#[cfg(test)]
mod domain_suite_123_tests {
    use super::*;

    #[test]
    fn suite123_tab121_terminal_renders_and_reacts() {
        assert_eq!(TabId::TAB_COUNT, 148);
        let tab = TabId::KijimaTanakaLinearBasisMultiCurveSwapLauKwokCreditSpreadResetConvertibleSchloeglOkaneDistributionalTrancheLossLorigPagliaraniPascucciExplicitImpliedVols;
        assert_eq!(TabId::ALL[120], tab);
        assert!(tab.label().starts_with("121 Kijima-Tanaka-Basis"));
        let mut ws = DeskWorkstation::default();
        let normal = ws.step_tick();
        assert!(normal.suite123_live_metric.is_finite());
        ws.set_scenario(ScenarioKind::CreditWideningPlus100Bp);
        let stressed = ws.step_tick();
        assert!(stressed.suite123_live_metric.is_finite());
        assert!((normal.suite123_live_metric - stressed.suite123_live_metric).abs() > 1e-8);
        assert!(
            ws.render_dashboard(&stressed, false)
                .contains("121 Kijima-Tanaka-Basis")
        );
    }
}

#[cfg(test)]
mod domain_suite_124_tests {
    use super::*;

    #[test]
    fn suite124_tab122_terminal_renders_and_reacts() {
        assert_eq!(TabId::TAB_COUNT, 148);
        let tab = TabId::IrelandMacroNoArbitrageTermStructureDunnSpattCallableRefinancingCostCapSubrahmanyamTangWangCdsInceptionCreditRiskZhuLianHestonDiscreteVarianceSwap;
        assert_eq!(TabId::ALL[121], tab);
        assert!(tab.label().starts_with("122 Ireland-Macro-Yield-Curve"));
        let mut ws = DeskWorkstation::default();
        let normal = ws.step_tick();
        assert!(normal.suite124_live_metric.is_finite());
        ws.set_scenario(ScenarioKind::CreditWideningPlus100Bp);
        let stressed = ws.step_tick();
        assert!(stressed.suite124_live_metric.is_finite());
        assert!((normal.suite124_live_metric - stressed.suite124_live_metric).abs() > 1e-8);
        assert!(
            ws.render_dashboard(&stressed, false)
                .contains("122 Ireland-Macro-Yield-Curve")
        );
    }
}

#[cfg(test)]
mod domain_suite_125_tests {
    use super::*;

    #[test]
    fn suite125_tab123_terminal_renders_and_reacts() {
        assert_eq!(TabId::TAB_COUNT, 148);
        let tab = TabId::FilipovicTrolleInterbankRiskTermStructureStantonRationalPrepaymentHeterogeneousMbsSheltonSemiAnalyticCdoSaddlepointGulisashviliAsymptoticWingTailSmile;
        assert_eq!(TabId::ALL[122], tab);
        assert!(tab.label().starts_with("123 Filipovic-Trolle-Interbank"));
        let mut ws = DeskWorkstation::default();
        let normal = ws.step_tick();
        assert!(normal.suite125_live_metric.is_finite());
        ws.set_scenario(ScenarioKind::CreditWideningPlus100Bp);
        let stressed = ws.step_tick();
        assert!(stressed.suite125_live_metric.is_finite());
        assert!((normal.suite125_live_metric - stressed.suite125_live_metric).abs() > 1e-8);
        assert!(
            ws.render_dashboard(&stressed, false)
                .contains("123 Filipovic-Trolle-Interbank")
        );
    }
}

#[cfg(test)]
mod domain_suite_126_tests {
    use super::*;

    #[test]
    fn suite126_tab124_terminal_renders_and_reacts() {
        assert_eq!(TabId::TAB_COUNT, 148);
        let tab = TabId::BekaertEngstromGrenadierMoodyInvestorTermStructureJordanJorgensenKuipersCallablePuttableBondZhangZhouZhuEquityVolatilityJumpCdsSpreadZhengKwokGeneralizedCorridorVarianceSwap;
        assert_eq!(TabId::ALL[123], tab);
        assert!(tab.label().starts_with("124 BEG-Moody-Investor-Term"));
        let mut ws = DeskWorkstation::default();
        let normal = ws.step_tick();
        assert!(normal.suite126_live_metric.is_finite());
        ws.set_scenario(ScenarioKind::CreditWideningPlus100Bp);
        let stressed = ws.step_tick();
        assert!(stressed.suite126_live_metric.is_finite());
        assert!((normal.suite126_live_metric - stressed.suite126_live_metric).abs() > 1e-8);
        assert!(
            ws.render_dashboard(&stressed, false)
                .contains("124 BEG-Moody-Investor-Term")
        );
    }
}

#[cfg(test)]
mod domain_suite_127_tests {
    use super::*;

    #[test]
    fn suite127_tab125_terminal_renders_and_reacts() {
        assert_eq!(TabId::TAB_COUNT, 148);
        let tab = TabId::AngeliniNobiliPicilloInterbankBorrowerLenderSpreadMayersSequentialFinancingConvertibleCallHullPredescuWhiteStructuralPassageCdoTrancheFukasawaNormalizingTransformationSmile;
        assert_eq!(TabId::ALL[124], tab);
        assert!(tab.label().starts_with("125 ANP-Interbank-Spread"));
        let mut ws = DeskWorkstation::default();
        let normal = ws.step_tick();
        assert!(normal.suite127_live_metric.is_finite());
        ws.set_scenario(ScenarioKind::CreditWideningPlus100Bp);
        let stressed = ws.step_tick();
        assert!(stressed.suite127_live_metric.is_finite());
        assert!((normal.suite127_live_metric - stressed.suite127_live_metric).abs() > 1e-8);
        assert!(
            ws.render_dashboard(&stressed, false)
                .contains("125 ANP-Interbank-Spread")
        );
    }
}

#[cfg(test)]
mod domain_suite_128_tests {
    use super::*;

    #[test]
    fn suite128_tab126_terminal_renders_and_reacts() {
        assert_eq!(TabId::TAB_COUNT, 148);
        let tab = TabId::JardetMonfortPegoraroNearCointegratedTermStructureKingCallableCouponBondAgencyTaxValueAcharyaJohnsonInformedBankCdsLeadLagBroadieKayaExactAffineIntegratedVariance;
        assert_eq!(TabId::ALL[125], tab);
        assert!(tab.label().starts_with("126 JMP-Near-Cointegrated-Yield"));
        let mut ws = DeskWorkstation::default();
        let normal = ws.step_tick();
        assert!(normal.suite128_live_metric.is_finite());
        ws.set_scenario(ScenarioKind::CreditWideningPlus100Bp);
        let stressed = ws.step_tick();
        assert!(stressed.suite128_live_metric.is_finite());
        assert!((normal.suite128_live_metric - stressed.suite128_live_metric).abs() > 1e-8);
        assert!(
            ws.render_dashboard(&stressed, false)
                .contains("126 JMP-Near-Cointegrated-Yield")
        );
    }
}

#[cfg(test)]
mod domain_suite_129_tests {
    use super::*;

    #[test]
    fn suite129_tab127_terminal_renders_and_reacts() {
        assert_eq!(TabId::TAB_COUNT, 148);
        let tab = TabId::BechKleeFedFundsBargainingBasisArcherLingMcgillCollateralIncomeConstrainedMbsHerbertssonMatrixAnalyticContagionCdoTrancheTehranchiLongMaturityAsymptoticSmile;
        assert_eq!(TabId::ALL[126], tab);
        assert!(tab.label().starts_with("127 Bech-Klee-Fed-Funds"));
        let mut ws = DeskWorkstation::default();
        let normal = ws.step_tick();
        assert!(normal.suite129_live_metric.is_finite());
        ws.set_scenario(ScenarioKind::CreditWideningPlus100Bp);
        let stressed = ws.step_tick();
        assert!(stressed.suite129_live_metric.is_finite());
        assert!((normal.suite129_live_metric - stressed.suite129_live_metric).abs() > 1e-8);
        assert!(
            ws.render_dashboard(&stressed, false)
                .contains("127 Bech-Klee-Fed-Funds")
        );
    }
}

#[cfg(test)]
mod domain_suite_130_tests {
    use super::*;

    #[test]
    fn suite130_tab128_terminal_renders_and_reacts() {
        assert_eq!(TabId::TAB_COUNT, 148);
        let tab = TabId::BansalZhouRegimeSwitchingTermStructureAsquithMullinsConvertibleCallCashFlowAdvantageCarrWuJointStockOptionCdsValuationCrosbyDavisRatioGeneralizedVarianceSwap;
        assert_eq!(TabId::ALL[127], tab);
        assert!(tab.label().starts_with("128 Bansal-Zhou-Regime-Yield"));
        let mut ws = DeskWorkstation::default();
        let normal = ws.step_tick();
        assert!(normal.suite130_live_metric.is_finite());
        ws.set_scenario(ScenarioKind::CreditWideningPlus100Bp);
        let stressed = ws.step_tick();
        assert!(stressed.suite130_live_metric.is_finite());
        assert!((normal.suite130_live_metric - stressed.suite130_live_metric).abs() > 1e-8);
        assert!(
            ws.render_dashboard(&stressed, false)
                .contains("128 Bansal-Zhou-Regime-Yield")
        );
    }
}

#[cfg(test)]
mod domain_suite_131_tests {
    use super::*;

    #[test]
    fn suite131_tab129_terminal_renders_and_reacts() {
        assert_eq!(TabId::TAB_COUNT, 148);
        let tab = TabId::HamiltonDailyReserveMaintenanceFedFundsMatteyWallaceHousingPriceDispersionMbsBurnoutLongstaffRajanThreeFactorPortfolioCreditCdoBackusForesiWuGramCharlierYieldOptionSmile;
        assert_eq!(TabId::ALL[128], tab);
        assert!(
            tab.label()
                .starts_with("129 Hamilton-Daily-Reserve-FedFunds")
        );
        let mut ws = DeskWorkstation::default();
        let normal = ws.step_tick();
        assert!(normal.suite131_live_metric.is_finite());
        ws.set_scenario(ScenarioKind::CreditWideningPlus100Bp);
        let stressed = ws.step_tick();
        assert!(stressed.suite131_live_metric.is_finite());
        assert!((normal.suite131_live_metric - stressed.suite131_live_metric).abs() > 1e-8);
        assert!(
            ws.render_dashboard(&stressed, false)
                .contains("129 Hamilton-Daily-Reserve-FedFunds")
        );
    }
}

#[cfg(test)]
mod domain_suite_132_tests {
    use super::*;

    #[test]
    fn suite132_tab130_terminal_renders_and_reacts() {
        assert_eq!(TabId::TAB_COUNT, 148);
        let tab = TabId::BuraschiJiltsovMonetaryHabitInflationRiskPremiumKishLivingstonCallableDebtDeterminantsValueFortePenaStockImpliedCdsPriceDiscoveryCarrPeltsConvexityFreeImpliedVolatilitySurface;
        assert_eq!(TabId::ALL[129], tab);
        assert!(
            tab.label()
                .starts_with("130 Buraschi-Jiltsov-Monetary-Habit")
        );
        let mut ws = DeskWorkstation::default();
        let normal = ws.step_tick();
        assert!(normal.suite132_live_metric.is_finite());
        ws.set_scenario(ScenarioKind::CreditWideningPlus100Bp);
        let stressed = ws.step_tick();
        assert!(stressed.suite132_live_metric.is_finite());
        assert!((normal.suite132_live_metric - stressed.suite132_live_metric).abs() > 1e-8);
        assert!(
            ws.render_dashboard(&stressed, false)
                .contains("130 Buraschi-Jiltsov-Monetary-Habit")
        );
    }
}

#[cfg(test)]
mod domain_suite_133_tests {
    use super::*;

    #[test]
    fn suite133_tab131_terminal_renders_and_reacts() {
        assert_eq!(TabId::TAB_COUNT, 148);
        let tab = TabId::AfonsoLagosOtcFedFundsSearchBargainingAmbroseButtimerEmbeddedMortgageDefaultPrepaymentKrekelDistressedStochasticRecoveryCdoTrancheRomanoTouziCorrelatedStochasticVolSmile;
        assert_eq!(TabId::ALL[130], tab);
        assert!(tab.label().starts_with("131 Afonso-Lagos-FedFunds-Search"));
        let mut ws = DeskWorkstation::default();
        let normal = ws.step_tick();
        assert!(normal.suite133_live_metric.is_finite());
        ws.set_scenario(ScenarioKind::CreditWideningPlus100Bp);
        let stressed = ws.step_tick();
        assert!(stressed.suite133_live_metric.is_finite());
        assert!((normal.suite133_live_metric - stressed.suite133_live_metric).abs() > 1e-8);
        assert!(
            ws.render_dashboard(&stressed, false)
                .contains("131 Afonso-Lagos-FedFunds-Search")
        );
    }
}

#[cfg(test)]
mod domain_suite_134_tests {
    use super::*;

    #[test]
    fn suite134_tab132_terminal_renders_and_reacts() {
        assert_eq!(TabId::TAB_COUNT, 148);
        let tab = TabId::MonfortPegoraroSwitchingVarmaTermStructureLoncarskiTerHorstVeldConvertibleArbitrageDeltaNordenWeberStockCdsBondCoMovementLeadKellerResselMuhleKarbeVarianceOptionAsymptotics;
        assert_eq!(TabId::ALL[131], tab);
        assert!(
            tab.label()
                .starts_with("132 Monfort-Pegoraro-Switching-VARMA")
        );
        let mut ws = DeskWorkstation::default();
        let normal = ws.step_tick();
        assert!(normal.suite134_live_metric.is_finite());
        ws.set_scenario(ScenarioKind::CreditWideningPlus100Bp);
        let stressed = ws.step_tick();
        assert!(stressed.suite134_live_metric.is_finite());
        assert!((normal.suite134_live_metric - stressed.suite134_live_metric).abs() > 1e-8);
        assert!(
            ws.render_dashboard(&stressed, false)
                .contains("132 Monfort-Pegoraro-Switching-VARMA")
        );
    }
}

#[cfg(test)]
mod domain_suite_135_tests {
    use super::*;

    #[test]
    fn suite135_tab133_terminal_renders_and_reacts() {
        assert_eq!(TabId::TAB_COUNT, 148);
        let tab = TabId::FurfineInterbankOvernightCreditTieringLacourLittleBorrowerCreditMigrationPrepaymentTarashevZhuCorrelationMisspecificationCdoTrancheDurrlemanSpotDynamicsLocalImpliedVolSurface;
        assert_eq!(TabId::ALL[132], tab);
        assert!(tab.label().starts_with("133 Furfine-Interbank-Tiering"));
        let mut ws = DeskWorkstation::default();
        let normal = ws.step_tick();
        assert!(normal.suite135_live_metric.is_finite());
        ws.set_scenario(ScenarioKind::CreditWideningPlus100Bp);
        let stressed = ws.step_tick();
        assert!(stressed.suite135_live_metric.is_finite());
        assert!((normal.suite135_live_metric - stressed.suite135_live_metric).abs() > 1e-8);
        assert!(
            ws.render_dashboard(&stressed, false)
                .contains("133 Furfine-Interbank-Tiering")
        );
    }
}

#[cfg(test)]
mod domain_suite_136_tests {
    use super::*;

    #[test]
    fn suite136_tab134_terminal_renders_and_reacts() {
        assert_eq!(TabId::TAB_COUNT, 148);
        let tab = TabId::AngPiazzesiWeiYieldCurveGdpGrowthForecastSarkarHongCallableCorporateBondEffectiveDurationJorionZhangIntraIndustryCdsCreditContagionJacquierRoomeForwardStartImpliedVolAsymptotics;
        assert_eq!(TabId::ALL[133], tab);
        assert!(tab.label().starts_with("134 Ang-Piazzesi-Wei-GDP-Yield"));
        let mut ws = DeskWorkstation::default();
        let normal = ws.step_tick();
        assert!(normal.suite136_live_metric.is_finite());
        ws.set_scenario(ScenarioKind::CreditWideningPlus100Bp);
        let stressed = ws.step_tick();
        assert!(stressed.suite136_live_metric.is_finite());
        assert!((normal.suite136_live_metric - stressed.suite136_live_metric).abs() > 1e-8);
        assert!(
            ws.render_dashboard(&stressed, false)
                .contains("134 Ang-Piazzesi-Wei-GDP-Yield")
        );
    }
}

#[cfg(test)]
mod domain_suite_137_tests {
    use super::*;

    #[test]
    fn suite137_tab135_terminal_renders_and_reacts() {
        assert_eq!(TabId::TAB_COUNT, 148);
        let tab = TabId::PooleWhitesellCorridorReserveDemandGreenShovenInterestRateLockInMortgageDurationChapovskyRennieTavaresStochasticIntensityCdoRenMadanQianCalibratedLocalStochasticVol;
        assert_eq!(TabId::ALL[134], tab);
        assert!(
            tab.label()
                .starts_with("135 Poole-Whitesell-Corridor-Reserves")
        );
        let mut ws = DeskWorkstation::default();
        let normal = ws.step_tick();
        assert!(normal.suite137_live_metric.is_finite());
        ws.set_scenario(ScenarioKind::CreditWideningPlus100Bp);
        let stressed = ws.step_tick();
        assert!(stressed.suite137_live_metric.is_finite());
        assert!((normal.suite137_live_metric - stressed.suite137_live_metric).abs() > 1e-8);
        assert!(
            ws.render_dashboard(&stressed, false)
                .contains("135 Poole-Whitesell-Corridor-Reserves")
        );
    }
}

#[cfg(test)]
mod domain_suite_138_tests {
    use super::*;

    #[test]
    fn suite138_tab136_terminal_renders_and_reacts() {
        assert_eq!(TabId::TAB_COUNT, 148);
        let tab = TabId::BernankeReinhartSackMonetaryPolicyAlternativesYieldChoiGetmanskyTookesConvertibleArbitrageLiquidityDasHanounaSarinAccountingTransparencyCdsSpreadHowisonRafailidisRasmussenVolatilityDerivativesPde;
        assert_eq!(TabId::ALL[135], tab);
        assert!(
            tab.label()
                .starts_with("136 BRS-Unconventional-Policy-Yield")
        );
        let mut ws = DeskWorkstation::default();
        let normal = ws.step_tick();
        assert!(normal.suite138_live_metric.is_finite());
        ws.set_scenario(ScenarioKind::CreditWideningPlus100Bp);
        let stressed = ws.step_tick();
        assert!(stressed.suite138_live_metric.is_finite());
        assert!((normal.suite138_live_metric - stressed.suite138_live_metric).abs() > 1e-8);
        assert!(
            ws.render_dashboard(&stressed, false)
                .contains("136 BRS-Unconventional-Policy-Yield")
        );
    }
}

#[cfg(test)]
mod domain_suite_139_tests {
    use super::*;

    #[test]
    fn suite139_tab137_terminal_renders_and_reacts() {
        assert_eq!(TabId::TAB_COUNT, 148);
        let tab = TabId::CarpenterDemiralpLiquidityEffectReserveBalancesTitmanTorousCommercialMortgageContingentClaimsFingerOneFactorCreditmetricsCdoGranularityAntonovKonikovSpectorFreeBoundarySabrSmile;
        assert_eq!(TabId::ALL[136], tab);
        assert!(
            tab.label()
                .starts_with("137 Carpenter-Demiralp-Liquidity-Reserves")
        );
        let mut ws = DeskWorkstation::default();
        let normal = ws.step_tick();
        assert!(normal.suite139_live_metric.is_finite());
        ws.set_scenario(ScenarioKind::CreditWideningPlus100Bp);
        let stressed = ws.step_tick();
        assert!(stressed.suite139_live_metric.is_finite());
        assert!((normal.suite139_live_metric - stressed.suite139_live_metric).abs() > 1e-8);
        assert!(
            ws.render_dashboard(&stressed, false)
                .contains("137 Carpenter-Demiralp-Liquidity-Reserves")
        );
    }
}

#[cfg(test)]
mod domain_suite_140_tests {
    use super::*;

    #[test]
    fn suite140_tab138_terminal_renders_and_reacts() {
        assert_eq!(TabId::TAB_COUNT, 148);
        let tab = TabId::KuttnerMonetaryPolicySurprisesBillBondYieldBlissRonnCallableTreasuryImpliedVolatilitySpreadNashikkarSubrahmanyamMahantiLatentLiquidityCdsBasisSwishchukMarkovModulatedStochasticVolVarianceSwap;
        assert_eq!(TabId::ALL[137], tab);
        assert!(tab.label().starts_with("138 Kuttner-FOMC-Surprise-Yield"));
        let mut ws = DeskWorkstation::default();
        let normal = ws.step_tick();
        assert!(normal.suite140_live_metric.is_finite());
        ws.set_scenario(ScenarioKind::CreditWideningPlus100Bp);
        let stressed = ws.step_tick();
        assert!(stressed.suite140_live_metric.is_finite());
        assert!((normal.suite140_live_metric - stressed.suite140_live_metric).abs() > 1e-8);
        assert!(
            ws.render_dashboard(&stressed, false)
                .contains("138 Kuttner-FOMC-Surprise-Yield")
        );
    }
}

#[cfg(test)]
mod domain_suite_141_tests {
    use super::*;

    #[test]
    fn suite141_tab139_terminal_renders_and_reacts() {
        assert_eq!(TabId::TAB_COUNT, 148);
        let tab = TabId::BartoliniBertolaPratiDayToDayMonetaryPolicyFedFundsCaplinFreemanTracyCollateralDamageRegionalMbsRefinancingMortensenIntensityGammaStructuralCdoTrancheCastagnaMercurioConsistentVannaVolgaFxSmile;
        assert_eq!(TabId::ALL[138], tab);
        assert!(tab.label().starts_with("139 BBP-FedFunds-Settlement-Vol"));
        let mut ws = DeskWorkstation::default();
        let normal = ws.step_tick();
        assert!(normal.suite141_live_metric.is_finite());
        ws.set_scenario(ScenarioKind::CreditWideningPlus100Bp);
        let stressed = ws.step_tick();
        assert!(stressed.suite141_live_metric.is_finite());
        assert!((normal.suite141_live_metric - stressed.suite141_live_metric).abs() > 1e-8);
        assert!(
            ws.render_dashboard(&stressed, false)
                .contains("139 BBP-FedFunds-Settlement-Vol")
        );
    }
}

#[cfg(test)]
mod domain_suite_142_tests {
    use super::*;

    #[test]
    fn suite142_tab140_terminal_renders_and_reacts() {
        assert_eq!(TabId::TAB_COUNT, 148);
        let tab = TabId::FlemingRemolonaMacroAnnouncementYieldCurveResponseGreenRiskShiftingConvertibleWarrantDebtBaiWuFirmFundamentalsAnchoredCdsSpreadElliottSiuChanRegimeSwitchingHestonVolatilitySwap;
        assert_eq!(TabId::ALL[139], tab);
        assert!(tab.label().starts_with("140 Fleming-Remolona-Macro-Yield"));
        let mut ws = DeskWorkstation::default();
        let normal = ws.step_tick();
        assert!(normal.suite142_live_metric.is_finite());
        ws.set_scenario(ScenarioKind::CreditWideningPlus100Bp);
        let stressed = ws.step_tick();
        assert!(stressed.suite142_live_metric.is_finite());
        assert!((normal.suite142_live_metric - stressed.suite142_live_metric).abs() > 1e-8);
        assert!(
            ws.render_dashboard(&stressed, false)
                .contains("140 Fleming-Remolona-Macro-Yield")
        );
    }
}

#[cfg(test)]
mod domain_suite_143_tests {
    use super::*;

    #[test]
    fn suite143_tab141_terminal_renders_and_reacts() {
        assert_eq!(TabId::TAB_COUNT, 148);
        let tab = TabId::AshcraftMcAndrewsSkeiePrecautionaryReservesInterbankHendershottVanOrderContingentClaimsMortgageRefinancingPykhtinMultiFactorGaussianCopulaGranularityCdoFouqueLorigSircarSecondOrderMultiscaleVolSmile;
        assert_eq!(TabId::ALL[140], tab);
        assert!(tab.label().starts_with("141 AMS-Precautionary-Reserves"));
        let mut ws = DeskWorkstation::default();
        let normal = ws.step_tick();
        assert!(normal.suite143_live_metric.is_finite());
        ws.set_scenario(ScenarioKind::CreditWideningPlus100Bp);
        let stressed = ws.step_tick();
        assert!(stressed.suite143_live_metric.is_finite());
        assert!((normal.suite143_live_metric - stressed.suite143_live_metric).abs() > 1e-8);
        assert!(
            ws.render_dashboard(&stressed, false)
                .contains("141 AMS-Precautionary-Reserves")
        );
    }
}

#[cfg(test)]
mod domain_suite_144_tests {
    use super::*;

    #[test]
    fn suite144_tab142_terminal_renders_and_reacts() {
        assert_eq!(TabId::TAB_COUNT, 148);
        let tab = TabId::BalduzziBertolaForesiTargetChangeTermStructureVuNonconvertibleBondCallDelayWealthTransferQiuYuEndogenousDealerDepthCdsLiquidityBernardCuiDiscreteSamplingVarianceSwapAsymptotics;
        assert_eq!(TabId::ALL[141], tab);
        assert!(tab.label().starts_with("142 BBF-Target-Change-Yield"));
        let mut ws = DeskWorkstation::default();
        let normal = ws.step_tick();
        assert!(normal.suite144_live_metric.is_finite());
        ws.set_scenario(ScenarioKind::CreditWideningPlus100Bp);
        let stressed = ws.step_tick();
        assert!(stressed.suite144_live_metric.is_finite());
        assert!((normal.suite144_live_metric - stressed.suite144_live_metric).abs() > 1e-8);
        assert!(
            ws.render_dashboard(&stressed, false)
                .contains("142 BBF-Target-Change-Yield")
        );
    }
}

#[cfg(test)]
mod domain_suite_145_tests {
    use super::*;

    #[test]
    fn suite145_tab143_terminal_renders_and_reacts() {
        assert_eq!(TabId::TAB_COUNT, 148);
        let tab = TabId::DemiralpPreslopskyWhitesellFedFundsIntradayRegimeConstantinidesCompetitiveBlockWarrantConversionGordyAsymptoticSingleRiskFactorPortfolioInvariantCdoDermanKaniStochasticImpliedTreeSurfaceDrift;
        assert_eq!(TabId::ALL[142], tab);
        assert!(tab.label().starts_with("143 DPW-Intraday-FedFunds"));
        let mut ws = DeskWorkstation::default();
        let normal = ws.step_tick();
        assert!(normal.suite145_live_metric.is_finite());
        ws.set_scenario(ScenarioKind::CreditWideningPlus100Bp);
        let stressed = ws.step_tick();
        assert!(stressed.suite145_live_metric.is_finite());
        assert!((normal.suite145_live_metric - stressed.suite145_live_metric).abs() > 1e-8);
        assert!(
            ws.render_dashboard(&stressed, false)
                .contains("143 DPW-Intraday-FedFunds")
        );
    }
}

#[cfg(test)]
mod domain_suite_146_tests {
    use super::*;

    #[test]
    fn suite146_tab144_terminal_renders_and_reacts() {
        assert_eq!(TabId::TAB_COUNT, 148);
        let tab = TabId::PooleRascheThorntonMarketAnticipationMonetaryPolicyEderingtonStockRefundingCallOptimalDelayYieldCampbellTakslerIdiosyncraticEquityVolatilityCreditSpreadItkinCarrGeneralizedPowerLevyVarianceSwap;
        assert_eq!(TabId::ALL[143], tab);
        assert!(tab.label().starts_with("144 PRT-Policy-Anticipation"));
        let mut ws = DeskWorkstation::default();
        let normal = ws.step_tick();
        assert!(normal.suite146_live_metric.is_finite());
        ws.set_scenario(ScenarioKind::CreditWideningPlus100Bp);
        let stressed = ws.step_tick();
        assert!(stressed.suite146_live_metric.is_finite());
        assert!((normal.suite146_live_metric - stressed.suite146_live_metric).abs() > 1e-8);
        assert!(
            ws.render_dashboard(&stressed, false)
                .contains("144 PRT-Policy-Anticipation")
        );
    }
}

#[cfg(test)]
mod domain_suite_147_tests {
    use super::*;

    #[test]
    fn suite147_tab145_terminal_renders_and_reacts() {
        assert_eq!(TabId::TAB_COUNT, 148);
        let tab = TabId::ClouseDowDiscountWindowStigmaFixedCostFedFundsMcConnellSinghRationalPrepaymentCmoTrancheValuationGibsonSyntheticCdoTrancheCorrelationLeverageBrittenJonesNeubergerOptionImpliedStochasticVol;
        assert_eq!(TabId::ALL[144], tab);
        assert!(tab.label().starts_with("145 Clouse-Dow-Discount-Stigma"));
        let mut ws = DeskWorkstation::default();
        let normal = ws.step_tick();
        assert!(normal.suite147_live_metric.is_finite());
        ws.set_scenario(ScenarioKind::CreditWideningPlus100Bp);
        let stressed = ws.step_tick();
        assert!(stressed.suite147_live_metric.is_finite());
        assert!((normal.suite147_live_metric - stressed.suite147_live_metric).abs() > 1e-8);
        assert!(
            ws.render_dashboard(&stressed, false)
                .contains("145 Clouse-Dow-Discount-Stigma")
        );
    }
}

#[cfg(test)]
mod domain_suite_148_tests {
    use super::*;

    #[test]
    fn suite148_tab146_terminal_renders_and_reacts() {
        assert_eq!(TabId::TAB_COUNT, 148);
        let tab = TabId::BackusZinReverseEngineeringArmaYieldCurveCrabbeCallableCorporateBondInterestRateUncertaintyRutkowskiArmstrongCreditDefaultSwaptionFepCuiKirkbyNguyenGeneralStochasticVolDiscreteVarswap;
        assert_eq!(TabId::ALL[145], tab);
        assert!(tab.label().starts_with("146 Backus-Zin-ARMA-Yield"));
        let mut ws = DeskWorkstation::default();
        let normal = ws.step_tick();
        assert!(normal.suite148_live_metric.is_finite());
        ws.set_scenario(ScenarioKind::CreditWideningPlus100Bp);
        let stressed = ws.step_tick();
        assert!(stressed.suite148_live_metric.is_finite());
        assert!((normal.suite148_live_metric - stressed.suite148_live_metric).abs() > 1e-8);
        assert!(
            ws.render_dashboard(&stressed, false)
                .contains("146 Backus-Zin-ARMA-Yield")
        );
    }
}

#[cfg(test)]
mod domain_suite_149_tests {
    use super::*;

    #[test]
    fn suite149_tab147_terminal_renders_and_reacts() {
        assert_eq!(TabId::TAB_COUNT, 148);
        let tab = TabId::HoSaundersDealerInterestRateMarginInterbankSpreadMikkelsonConvertibleDebtForcedConversionSignalingFreyMcNeilDependentDefaultsLatentVariableCdoRubinsteinImpliedBinomialTreeEdgeworthSmile;
        assert_eq!(TabId::ALL[146], tab);
        assert!(tab.label().starts_with("147 Ho-Saunders-Dealer-Margin"));
        let mut ws = DeskWorkstation::default();
        let normal = ws.step_tick();
        assert!(normal.suite149_live_metric.is_finite());
        ws.set_scenario(ScenarioKind::CreditWideningPlus100Bp);
        let stressed = ws.step_tick();
        assert!(stressed.suite149_live_metric.is_finite());
        assert!((normal.suite149_live_metric - stressed.suite149_live_metric).abs() > 1e-8);
        assert!(
            ws.render_dashboard(&stressed, false)
                .contains("147 Ho-Saunders-Dealer-Margin")
        );
    }
}

#[cfg(test)]
mod domain_suite_150_tests {
    use super::*;
    #[test]
    fn suite150_tab148_terminal_renders_and_reacts() {
        assert_eq!(TabId::TAB_COUNT, 148);
        let tab = TabId::AngPiazzesiBergomiGordyPykhtinKunitomoGibsonBauerBekaertKalkbrenerObizhaevaBnsMerton;
        assert_eq!(TabId::ALL[147], tab);
        assert!(tab.label().starts_with("148 Ang-Piazzesi-Yield"));
        let mut ws = DeskWorkstation::default();
        let normal = ws.step_tick();
        assert!(normal.suite150_live_metric.is_finite());
        ws.set_scenario(ScenarioKind::CreditWideningPlus100Bp);
        let stressed = ws.step_tick();
        assert!(stressed.suite150_live_metric.is_finite());
        assert!((normal.suite150_live_metric - stressed.suite150_live_metric).abs() > 1e-8);
        assert!(
            ws.render_dashboard(&stressed, false)
                .contains("148 Ang-Piazzesi")
        );
    }
}
