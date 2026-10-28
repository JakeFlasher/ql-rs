#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum ScenarioKind {
    Normal,
    RatesPlus50Bp,
    EquityCrashMinus15Pct,
    CreditWideningPlus100Bp,
    StagflationPlus150Bp,
}
impl ScenarioKind {
    #[allow(non_upper_case_globals)]
    pub const RatesParallelPlus50Bp: Self = Self::RatesPlus50Bp;
    #[allow(non_upper_case_globals)]
    pub const VolShockPlus5Pts: Self = Self::EquityCrashMinus15Pct;
    #[allow(non_upper_case_globals)]
    pub const CreditSpreadWidening100Bp: Self = Self::CreditWideningPlus100Bp;
    pub fn next(self) -> Self {
        match self {
            Self::Normal => Self::RatesPlus50Bp,
            Self::RatesPlus50Bp => Self::EquityCrashMinus15Pct,
            Self::EquityCrashMinus15Pct => Self::CreditWideningPlus100Bp,
            Self::CreditWideningPlus100Bp => Self::StagflationPlus150Bp,
            Self::StagflationPlus150Bp => Self::Normal,
        }
    }
    pub fn label(self) -> &'static str {
        match self {
            Self::Normal => "NORMAL",
            Self::RatesPlus50Bp => "RATES +50BP",
            Self::EquityCrashMinus15Pct => "EQUITY -15%",
            Self::CreditWideningPlus100Bp => "CREDIT +100BP",
            Self::StagflationPlus150Bp => "STAGFLATION +150BP",
        }
    }
}
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum ChartMode {
    YieldAndInflationCurves,
    RoughHestonAndFxSmiles,
    XvaExposureProfile,
}
impl ChartMode {
    pub fn next(self) -> Self {
        match self {
            Self::YieldAndInflationCurves => Self::RoughHestonAndFxSmiles,
            Self::RoughHestonAndFxSmiles => Self::XvaExposureProfile,
            Self::XvaExposureProfile => Self::YieldAndInflationCurves,
        }
    }
    pub fn label(self) -> &'static str {
        match self {
            Self::YieldAndInflationCurves => "Yield & Inflation Curves",
            Self::RoughHestonAndFxSmiles => "Rough Heston & FX Smiles",
            Self::XvaExposureProfile => "XVA Exposure Profile",
        }
    }
}

#[derive(Clone, Debug)]
pub struct WorkstationFrameData {
    pub tick: usize,
    pub scenario: ScenarioKind,
    pub chart_mode: ChartMode,
    pub eval_micros: f64,
    pub dag_recomputed_trades: usize,
    pub dag_total_trades: usize,
    pub dag_curves_rebuilt: bool,
    pub total_npv: f64,
    pub intraday_pnl: f64,
    pub eq_delta: f64,
    pub eq_vega: f64,
    pub fx_spot_delta: f64,
    pub inflation_par_delta_sum: f64,
    pub cva: f64,
    pub dva: f64,
    pub fva: f64,
    pub mva: f64,
    pub simm_initial_margin: f64,
    pub ir_dv01_buckets: Vec<(String, f64)>,
    pub credit_cs01_buckets: Vec<(String, f64)>,
    pub jump_to_default: f64,
    pub bermudan_sabr_metric: f64,
    pub sacc_swing_qp_metric: f64,
    pub slv_rough_worst_of_metric: f64,
    pub frtb_cvar_execution_metric: f64,
    pub vix_parisian_robust_metric: f64,
    pub double_heston_tarf_coco_hrp_metric: f64,
    pub jy_tba_bergomi_nco_metric: f64,
    pub cheyette_cmo_qrh_evar_metric: f64,
    pub asw_mf1f_ah_bess_ep_metric: f64,
    pub mtmxccs_colva_zabr_weather_enb_metric: f64,
    pub burnout_cmcds_quintic_afv_cs_schur_metric: f64,
    pub sinhou_mb_rbergomi_choi_afs_expectile_metric: f64,
    pub monotone_convex_clark_saccr_rvol_cartea_paleologo_metric: f64,
    pub krd_lpi_coco_bergomi2f_cgmy_gueant_meucci_metric: f64,
    pub rkhs_fmm_vv_lsv_jlt_ctd_qrh_parisian_aid_propagator_nco_dml_metric: f64,
    pub mbs_rmv_mo_sig_garch_rie_gp_ierp_metric: f64,
    pub kalman_vecm_hj_ifrs9_cpt_hasbrouck_fv_lando_lppl_cbarb_causal_malliavin_metric: f64,
    pub mf_rates_wildcard_ctd_pivot_tarf_bergomi_metric: f64,
    pub cochrane_ftpl_g2_twist_essvi_offshore_cb_metric: f64,
    pub bcbs_irrbb_turfus_rfr_baran_mtm_bourgey_bg_metric: f64,
    pub veronesi_conv_lando_gen_gatheral_corridor_metric: f64,
    pub romer_taylor_damodaran_crp_christoffersen_var_metric: f64,
    pub fabozzi_krd_cmo_pac_asquith_cb_asc470_colva_metric: f64,
    pub cheyette_caplet_adb_ndirs_zabr_qrh_cmcds_adi_metric: f64,
    pub rebonato_cms_leland_toft_ascot_pool_roll_rie_metric: f64,
    pub tuckman_repo_bk_fva_decs_io_po_kyle_pin_gjr_lppl_metric: f64,
    pub hagan_west_ctd_switch_afv_cb_kth_default_sa_cva_metric: f64,
    pub brigo_csa_ctd_callable_oas_jlt_corridor_lsm_metric: f64,
    pub brigo_nss_krd_tips_floor_rmv_triangle_sticky_lv_metric: f64,
    pub hagan_west_tension_pac_cmo_fama_mac_beth_asvi_bgk_metric: f64,
    pub brigo_xccy_mtm_spec_pool_marshall_olkin_vix_vvix_metric: f64,
    pub brigo_ois_fallback_collared_frn_cds_fep_spark_prdc_metric: f64,
    pub andersen_cms_special_repo_cds_upfront_ssr_kva_crack_metric: f64,
    pub darbyshire_step_ois_cb_soft_call_cdx_skew_malz_fly_metric: f64,
    pub henrard_tenor_basis_msr_recapture_cdo_base_corr_kiko_metric: f64,
    pub brigo_diff_swap_callable_muni_bkm_skew_break_cva_metric: f64,
    pub andersen_sofr_fut_hayre_mbs_pedersen_cdx_dupire_lv_metric: f64,
    pub litterman_scheinkman_pca_fly_tf_split_cb_double_t_cdo_lee_wings_metric: f64,
    pub piterbarg_collateral_opt_tuckman_rolldown_merton_kmv_bartlett_sabr_metric: f64,
    pub gsw_svensson_curve_fabozzi_mbs_esf_vasicek_gordy_irb_carr_wu_vol_metric: f64,
    pub kim_wright_shadow_brennan_schwartz_cb_duffie_singleton_rmv_fukasawa_gamma_metric: f64,
    pub jps_unspanned_macro_kalotay_refunding_hull_white_ntd_derman_sticky_metric: f64,
    pub lyashenko_fmm_caplet_tuckman_cpi_seasonality_brigo_alfonsi_cir_fouque_sv_metric: f64,
    pub jsz_canonical_gdtsm_tsiveriotis_fernandes_cb_laurent_gregory_cdo_broadie_jain_varswap_metric:
        f64,
    pub bianchetti_two_curve_quanto_bdt_callable_bond_schonbucher_cds_swaption_bates_svj_metric:
        f64,
    pub andersen_piterbarg_cms_spread_fabozzi_z_bond_cmo_duffie_garleanu_affine_cdo_carr_lee_metric:
        f64,
    pub piterbarg_ctd_collateral_tuckman_make_whole_bond_brigo_morini_cmcds_hagan_shifted_sabr_metric:
        f64,
    pub mercurio_fva_multi_curve_swap_ingersoll_contingent_call_cb_hull_white_implied_copula_cdo_gatheral_jacquier_svi_jw_metric:
        f64,
    pub ametrano_bianchetti_tenor_basis_fabozzi_hayre_io_po_strip_hull_brigo_wwr_cds_bossens_vanna_volga_barrier_metric:
        f64,
    pub smith_wilson_ufr_kalotay_williams_fabozzi_callable_schonbucher_clayton_cdo_buehler_variance_curve_metric:
        f64,
    pub mcculloch_tax_curve_andersen_buffum_cb_okane_recovery_lock_cds_derman_kani_implied_tree_metric:
        f64,
    pub hagan_west_monotone_convex_fabozzi_effective_duration_oas_frye_altman_downturn_lgd_gatheral_jacquier_svi_arbitrage_metric:
        f64,
    pub mercurio_russo_ibor_ois_basis_jarrow_yildirim_yoy_inflation_duffie_lando_hybrid_cds_bayer_friz_gatheral_rough_skew_metric:
        f64,
    pub filipovic_larsson_trolle_linear_rational_duffie_krishnamurthy_special_repo_duffie_saita_wang_stochastic_default_carr_madan_neuberger_log_contract_metric:
        f64,
    pub lyashenko_mercurio_rfr_in_arrears_pennacchi_sundaresan_coco_at1_pedersen_brigo_cds_index_fep_broadie_jain_sepp_svj_volswap_metric:
        f64,
    pub cieslak_povala_trend_inflation_cycle_gabaix_krishnamurthy_vigneron_mbs_oas_errais_giesecke_goldberg_hawkes_credit_martin_bondarenko_svix_lower_bound_metric:
        f64,
    pub bianchetti_mercurio_multi_curve_fra_quanto_acharya_amihud_bharath_liquidity_stress_brigo_alfonsi_correlated_cir_cds_fukasawa_asymptotic_skew_varswap_metric:
        f64,
    pub hanson_stein_greenwood_vayanos_duration_supply_fleckenstein_longstaff_lustig_tips_puzzle_collin_dufresne_goldstein_yang_super_senior_cdo_todorov_option_spot_volatility_metric:
        f64,
    pub klingler_syrstad_sofr_repo_spike_longstaff_mithal_neis_cds_bond_basis_pan_singleton_sovereign_cds_medvedev_scaillet_short_maturity_smile_metric:
        f64,
    pub bauer_rudebusch_qe_signaling_boyarchenko_fuster_lucca_mbs_oas_azizpour_giesecke_schwenkler_default_clustering_bollerslev_todorov_jump_fear_metric:
        f64,
    pub gurkaynak_sack_swanson_fomc_path_bao_pan_wang_bond_illiquidity_collin_dufresne_goldstein_martin_credit_determinants_andersen_fusari_todorov_left_tail_metric:
        f64,
    pub nakamura_steinsson_fomc_info_dick_nielsen_feldhutter_lando_illiquidity_berndt_duffie_credit_premia_christoffersen_heston_jacobs_variance_kernel_metric:
        f64,
    pub wright_inflation_uncertainty_damico_fan_kitsul_tips_liquidity_culp_nozawa_veronesi_pseudo_firm_bollerslev_todorov_xu_tail_predictability_metric:
        f64,
    pub duffie_singleton_swap_spread_chen_lesmond_wei_lot_illiquidity_giesecke_longstaff_schaefer_strebulaev_default_regime_drechsler_yaron_uncertainty_jump_vrp_metric:
        f64,
    pub bikbov_chernov_macro_yield_krishnamurthy_vissing_jorgensen_treasury_convenience_bhamra_kuehn_strebulaev_credit_equity_pan_implicit_jump_fear_vrp_metric:
        f64,
    pub ang_piazzesi_macro_var_he_kelly_manela_intermediary_bond_hackbarth_miao_morellec_regime_credit_bates_two_factor_crash_skew_metric:
        f64,
    pub ludvigson_ng_macro_pca_bond_gurkaynak_sack_wright_tips_breakeven_eom_helwege_huang_structural_spread_bakshi_cao_chen_svj_rate_smile_metric:
        f64,
    pub suite88_live_metric: f64,
    pub suite89_live_metric: f64,
    pub suite90_live_metric: f64,
    pub suite91_live_metric: f64,
    pub suite92_live_metric: f64,
    pub suite93_live_metric: f64,
    pub suite94_live_metric: f64,
    pub suite95_live_metric: f64,
    pub suite96_live_metric: f64,
    pub suite97_live_metric: f64,
    pub suite98_live_metric: f64,
    pub suite99_live_metric: f64,
    pub suite100_live_metric: f64,
    pub suite101_live_metric: f64,
    pub suite102_live_metric: f64,
    pub suite103_live_metric: f64,
    pub suite104_live_metric: f64,
    pub suite105_live_metric: f64,
    pub suite106_live_metric: f64,
    pub suite107_live_metric: f64,
    pub suite108_live_metric: f64,
    pub suite109_live_metric: f64,
    pub suite110_live_metric: f64,
    pub suite111_live_metric: f64,
    pub suite112_live_metric: f64,
    pub suite113_live_metric: f64,
    pub suite114_live_metric: f64,
    pub suite115_live_metric: f64,
    pub suite116_live_metric: f64,
    pub suite117_live_metric: f64,
    pub suite118_live_metric: f64,
    pub suite119_live_metric: f64,
    pub suite120_live_metric: f64,
    pub suite121_live_metric: f64,
    pub suite122_live_metric: f64,
    pub suite123_live_metric: f64,
    pub suite124_live_metric: f64,
    pub suite125_live_metric: f64,
    pub suite126_live_metric: f64,
    pub suite127_live_metric: f64,
    pub suite128_live_metric: f64,
    pub suite129_live_metric: f64,
    pub suite130_live_metric: f64,
    pub suite131_live_metric: f64,
    pub suite132_live_metric: f64,
    pub suite133_live_metric: f64,
    pub suite134_live_metric: f64,
    pub suite135_live_metric: f64,
    pub suite136_live_metric: f64,
    pub suite137_live_metric: f64,
    pub suite138_live_metric: f64,
    pub suite139_live_metric: f64,
    pub suite140_live_metric: f64,
    pub suite141_live_metric: f64,
    pub suite142_live_metric: f64,
    pub suite143_live_metric: f64,
    pub suite144_live_metric: f64,
    pub suite145_live_metric: f64,
    pub suite146_live_metric: f64,
    pub suite147_live_metric: f64,
    pub suite148_live_metric: f64,
    pub suite149_live_metric: f64,
    pub suite150_live_metric: f64,
    pub blotter_rows: Vec<(String, f64, String)>,
}
