use ql_benches::harness::with_config_override;
use ql_benches::{
    benchmark_kalman_rts_vecm_hj_sdf_ifrs9_cpt_hasbrouck_fv_lando_lppl_cb_arb_causal_malliavin,
    benchmark_krd_lpi_coco_bergomi2f_cgmy_gueant_meucci_aad, run_all_benchmarks,
    suites::{
        benchmark_mbs_io_po_rmv_mo_xva_dilution_sig_garch_pot_rie_pin_gp_brinson_ierp,
        benchmark_monotone_convex_clark_saccr_rvol_cartea_paleologo_aad,
        benchmark_rkhs_fmm_vv_lsv_jlt_ctd_qrh_parisian_aid_propagator_nco_dml, suite35_workloads,
    },
};

#[test]
fn suite33_suite33_and_invariants() {
    let rows = with_config_override(1, 3, || run_all_benchmarks(1));
    assert_eq!(rows.len(), 150);
    let row = with_config_override(1, 3, || {
        benchmark_monotone_convex_clark_saccr_rvol_cartea_paleologo_aad(1)
    });
    assert!(row.parity_ok && row.max_abs_diff < 1e-4);
    assert!(row.parity_ok);
}

#[test]
fn suite35_suite35_and_invariants() {
    let row = with_config_override(1, 3, || {
        benchmark_rkhs_fmm_vv_lsv_jlt_ctd_qrh_parisian_aid_propagator_nco_dml(1)
    });
    assert_eq!(
        row.id,
        "35_rkhs_fmm_vv_lsv_jlt_ctd_qrh_parisian_aid_propagator_nco_dml"
    );
    assert!(row.parity_ok && row.max_abs_diff < 1e-4);
    let values = suite35_workloads([0.2_f64, -0.1, 0.3, -0.2]);
    assert_eq!(values.len(), 12);
    assert!(values.iter().all(|v| v.is_finite()));
}

#[test]
fn suite34_suite34_and_invariants() {
    let row = with_config_override(1, 3, || {
        benchmark_krd_lpi_coco_bergomi2f_cgmy_gueant_meucci_aad(1)
    });
    assert_eq!(row.id, "34_krd_lpi_coco_bergomi2f_cgmy_gueant_meucci_aad");
    assert!(row.parity_ok);
    assert!(row.max_abs_diff < 1e-4);
}

#[test]
fn suite36_suite36_and_invariants() {
    let row = with_config_override(1, 3, || {
        benchmark_mbs_io_po_rmv_mo_xva_dilution_sig_garch_pot_rie_pin_gp_brinson_ierp(1)
    });
    assert!(row.parity_diff < 1e-4);
}

#[test]
fn suite37_suite37_and_invariants() {
    let row = with_config_override(1, 3, || {
        benchmark_kalman_rts_vecm_hj_sdf_ifrs9_cpt_hasbrouck_fv_lando_lppl_cb_arb_causal_malliavin(
            1,
        )
    });
    assert!(row.parity_diff < 1e-4);
}

#[test]
fn suite38_suite38_and_invariants() {
    let row = with_config_override(1, 3, || {
        ql_benches::benchmark_mf_rates_wildcard_ctd_pivot_tarf_bergomi_schonbucher_frtb_cva_lookback_vta_flam_acd_hlz_mlmc(1)
    });
    assert!(row.parity_ok);
    assert!(row.parity_ok);
    assert!(row.max_abs_diff < 1e-4);
    let x_dual = [
        ql_ad::Dual::<4>::variable(0.2, 0),
        ql_ad::Dual::<4>::variable(-0.1, 1),
        ql_ad::Dual::<4>::variable(0.3, 2),
        ql_ad::Dual::<4>::variable(-0.2, 3),
    ];
    let y_dual = ql_benches::suites::suite43_workloads(x_dual);
    for (idx, item) in y_dual.iter().enumerate() {
        let grad_l1: f64 = item.d.iter().map(|v| v.abs()).sum();
        assert!(grad_l1 > 1e-9, "entry {idx} has zero Dual<4> gradient");
    }
}

#[test]
fn suite39_suite39_and_invariants() {
    let row = with_config_override(1, 3, || {
        ql_benches::benchmark_cochrane_ftpl_g2_twist_mingone_essvi_offshore_cb_acharya_coco_albanese_mpor_double_heston_curran_asian_warin_storage_roll_corwin_busseti_kelly_agrawal_kkt(1)
    });
    assert!(row.parity_ok && row.max_abs_diff < 1e-4);
}

#[test]
fn suite40_suite40_and_invariants() {
    let row = with_config_override(1, 3, || {
        ql_benches::benchmark_bcbs_irrbb_turfus_rfr_baran_mtm_bourgey_bg_feds_ponv_zeron_simm_jacquier_rbergomi_choi_spread_bess_sdp_kratz_dark_follmer_diag_diff_pca(1)
    });
    assert!(row.parity_ok && row.max_abs_diff < 1e-4);
}

#[test]
fn suite41_suite41_and_invariants() {
    let row = ql_benches::benchmark_veronesi_conv_lando_gen_gatheral_corridor_russian_stop_bates_svj_koziol_cb_mckean_mfg_bcbs_floor_cjp_lob_madhavan_etf_qian_ic_glasserman_is(1);
    assert!(row.max_abs_diff < 1e-4);
}

#[test]
fn suite42_suite42_and_invariants() {
    let row = ql_benches::benchmark_romer_taylor_damodaran_crp_christoffersen_var_foucault_lvar_barberis_pt_hart_regret_beneish_mscore_campisi_attr_heckman_gmm_elastic_net_reset_cb_fsb_bailin(1);
    assert!(row.parity_ok);
    assert!(row.max_abs_diff < 1e-4);
}

#[test]
fn suite43_suite43_and_invariants() {
    let row = ql_benches::benchmark_fabozzi_krd_cmo_pac_asquith_cb_asu2024_cpdi_rsm_asc470_gregory_colva_embrechts_hill_bouchaud_tlf_karnosky_singer_dgtw_timing_brock_hommes_penman_reoi(1);
    assert!(row.parity_ok);
    assert!(row.max_abs_diff < 1e-4);
}

#[test]
fn suite44_suite44_and_invariants() {
    use ql_ad::Dual;
    let x = [
        Dual::<4>::variable(0.2, 0),
        Dual::variable(-0.1, 1),
        Dual::variable(0.3, 2),
        Dual::variable(-0.2, 3),
    ];
    for y in ql_benches::suite44_workloads(x) {
        assert!(y.d.iter().map(|v| v.abs()).sum::<f64>() > 1e-9);
    }
    let row = ql_benches::benchmark_cheyette_caplet_adb_ndirs_andreasen_zabr_qrh_zumbach_cmcds_morini_turlakov_wwr_hhw_adi_capped_call_mw_ahmadi_evar_schur_hrp_bekk_garch_schilit_sloan(1);
    assert!(row.parity_ok && row.max_abs_diff < 1e-4);
}

#[test]
fn suite45_suite45_and_invariants() {
    use ql_ad::Dual;
    let x: [Dual<4>; 4] = [
        Dual::variable(0.2, 0),
        Dual::variable(-0.1, 1),
        Dual::variable(0.3, 2),
        Dual::variable(-0.2, 3),
    ];
    for y in ql_benches::suite45_workloads(x) {
        assert!(y.d.iter().map(|v| v.abs()).sum::<f64>() > 1e-9);
    }
    assert_eq!(ql_benches::SUITE_COUNT, 150);
    let row = ql_benches::benchmark_rebonato_cms_lm_all_engines(1);
    assert!(row.parity_ok && row.max_abs_diff < 1e-4);
}

#[test]
fn suite46_suite46_and_invariants() {
    use ql_ad::Dual;
    let x: [Dual<4>; 4] = [
        Dual::variable(0.2, 0),
        Dual::variable(-0.1, 1),
        Dual::variable(0.3, 2),
        Dual::variable(-0.2, 3),
    ];
    for y in ql_benches::suite46_workloads(x) {
        assert!(y.d.iter().map(|v| v.abs()).sum::<f64>() > 1e-9);
    }
    assert_eq!(ql_benches::SUITE_COUNT, 150);
    let row = ql_benches::benchmark_tuckman_repo_bk_fva_decs_mbs_io_po_kyle_pin_gp_aim_gjr_dcc_lppl_spectral_brinson_carino_prelec_path_sig(1);
    assert!(row.parity_ok && row.max_abs_diff < 1e-4);
}

#[test]
fn suite47_suite47_and_invariants() {
    use ql_ad::Dual;
    let x: [Dual<4>; 4] = [
        Dual::variable(0.2, 0),
        Dual::variable(-0.1, 1),
        Dual::variable(0.3, 2),
        Dual::variable(-0.2, 3),
    ];
    for y in ql_benches::suite47_workloads(x) {
        assert!(y.d.iter().map(|v| v.abs()).sum::<f64>() > 1e-9);
    }
    assert_eq!(ql_benches::SUITE_COUNT, 150);
    let row =
        ql_benches::benchmark_hagan_west_ctd_afv_kth_sacva_gs_kirk_fx_vv_napoleon_tc_meucci_krr_eva(
            1,
        );
    assert!(row.parity_ok && row.max_abs_diff < 1e-4);
}

#[test]
fn suite48_suite48_and_invariants() {
    use ql_ad::Dual;
    let x: [Dual<4>; 4] = [
        Dual::variable(0.2, 0),
        Dual::variable(-0.1, 1),
        Dual::variable(0.3, 2),
        Dual::variable(-0.2, 3),
    ];
    for y in ql_benches::suite48_workloads(x) {
        assert!(y.d.iter().map(|v| v.abs()).sum::<f64>() > 1e-9);
    }
    assert_eq!(ql_benches::SUITE_COUNT, 150);
    let row = ql_benches::benchmark_brigo_csa_ctd_fabozzi_callable_oas_lando_jlt_migration_gatheral_corridor_varswap_glasserman_lsm_rogers_dual_cartea_lob_mm_lo_mackinlay_vr_lopez_dsr_purged_cv_roncalli_spinu_erc_ilmanen_vmc_penman_reoi_mccall_bellman(1);
    assert!(row.parity_ok && row.max_abs_diff < 1e-4);
}

#[test]
fn suite49_suite49_and_invariants() {
    use ql_ad::Dual;
    let x: [Dual<4>; 4] = [
        Dual::variable(0.2, 0),
        Dual::variable(-0.1, 1),
        Dual::variable(0.3, 2),
        Dual::variable(-0.2, 3),
    ];
    for y in ql_benches::suite49_workloads(x) {
        assert!(y.d.iter().map(|v| v.abs()).sum::<f64>() > 1e-9);
    }
    assert_eq!(ql_benches::SUITE_COUNT, 150);
    let row = ql_benches::benchmark_brigo_nss_krd_tuckman_tips_floor_schonbucher_rmv_rt_rfv_gatheral_sticky_lv_gregory_simm_ccp_mva_schwartz_smith_kalman_wystup_fx_dnt_bouzoubaa_timer_meucci_bl_woodbury_gueant_ac_sinh_zou_elastic_net_nk_ree(1);
    assert!(row.parity_ok && row.max_abs_diff < 1e-4);
}

#[test]
fn suite50_suite50_and_invariants() {
    use ql_ad::Dual;
    let x: [Dual<4>; 4] = [
        Dual::variable(0.2, 0),
        Dual::variable(-0.1, 1),
        Dual::variable(0.3, 2),
        Dual::variable(-0.2, 3),
    ];
    for y in ql_benches::suite50_workloads(x) {
        assert!(y.d.iter().map(|v| v.abs()).sum::<f64>() > 1e-9);
    }
    assert_eq!(ql_benches::SUITE_COUNT, 150);
    let row = ql_benches::benchmark_hagan_west_tension_duffie_lando_pac_cmo_fama_macbeth_shanken_gatheral_asvi_bgk_discrete_barrier_bouchaud_cross_impact_karnosky_singer_merton_jump_campbell_viceira_ohlson_lid_griewank_revolve(1);
    assert!(row.parity_ok && row.max_abs_diff < 1e-4);
}

#[test]
fn suite51_suite51_and_invariants() {
    use ql_ad::Dual;
    let x: [Dual<4>; 4] = [
        Dual::variable(0.2, 0),
        Dual::variable(-0.1, 1),
        Dual::variable(0.3, 2),
        Dual::variable(-0.2, 3),
    ];
    for y in ql_benches::suite51_workloads(x) {
        assert!(y.d.iter().map(|v| v.abs()).sum::<f64>() > 1e-9);
    }
    assert_eq!(ql_benches::SUITE_COUNT, 150);
    let row = ql_benches::benchmark_brigo_xccy_mtm_fabozzi_spec_pool_io_po_lando_marshall_olkin_gatheral_vix_vvix_gregory_wwr_cva_geman_gibson_schwartz_clark_fx_fva_rubinstein_chooser_grinold_flam_tc_meucci_es_euler_james_stein_sure_campbell_cochrane_habit(1);
    assert!(row.parity_ok && row.max_abs_diff < 1e-4);
}

#[test]
fn suite52_suite52_and_invariants() {
    use ql_ad::{Dual, Dual2, TapeScope};
    let x0 = [0.2_f64, -0.1, 0.3, -0.2];
    let x: [Dual<4>; 4] = [
        Dual::variable(x0[0], 0),
        Dual::variable(x0[1], 1),
        Dual::variable(x0[2], 2),
        Dual::variable(x0[3], 3),
    ];
    let y_dual = ql_benches::suite52_workloads(x);
    for y in &y_dual {
        assert!(y.d.iter().map(|v| v.abs()).sum::<f64>() > 1e-9);
    }
    let x2: [Dual2<4>; 4] = [
        Dual2::variable(x0[0], 0),
        Dual2::variable(x0[1], 1),
        Dual2::variable(x0[2], 2),
        Dual2::variable(x0[3], 3),
    ];
    let y_dual2 = ql_benches::suite52_workloads(x2);
    for (a, b) in y_dual.iter().zip(y_dual2.iter()) {
        assert!((a.val - b.val).abs() < 1e-12);
        for k in 0..4 {
            assert!((a.d[k] - b.d1[k]).abs() < 1e-11);
        }
    }
    let guard = TapeScope::guard();
    let xt = TapeScope::with_active(|t| {
        [
            t.variable(x0[0]),
            t.variable(x0[1]),
            t.variable(x0[2]),
            t.variable(x0[3]),
        ]
    });
    let yt = ql_benches::suite52_workloads(xt);
    for (idx, out) in yt.iter().enumerate() {
        let grad = TapeScope::gradient_from(*out);
        for k in 0..4 {
            assert!((grad.gradient(xt[k]) - y_dual[idx].d[k]).abs() < 1e-11);
        }
    }
    drop(guard);
    assert_eq!(ql_benches::SUITE_COUNT, 150);
    let row = ql_benches::benchmark_brigo_ois_fallback_fabozzi_collared_frn_schonbucher_cds_swaption_fep_bergomi_2f_skew_gregory_sa_ccr_ead_eydeland_spark_spread_wystup_prdc_geske_compound_qian_alpha_decay_roncalli_enb_johansen_vecm_bansal_yaron_lrr(1);
    assert!(row.parity_ok && row.max_abs_diff < 1e-4);
}

#[test]
fn suite53_suite53_and_invariants() {
    use ql_ad::{Dual, Dual2, TapeScope};
    let x0 = [0.2_f64, -0.1, 0.3, -0.2];
    let x: [Dual<4>; 4] = [
        Dual::variable(x0[0], 0),
        Dual::variable(x0[1], 1),
        Dual::variable(x0[2], 2),
        Dual::variable(x0[3], 3),
    ];
    let y_dual = ql_benches::suite53_workloads(x);
    for y in &y_dual {
        assert!(y.d.iter().map(|v| v.abs()).sum::<f64>() > 1e-9);
    }
    let x2: [Dual2<4>; 4] = [
        Dual2::variable(x0[0], 0),
        Dual2::variable(x0[1], 1),
        Dual2::variable(x0[2], 2),
        Dual2::variable(x0[3], 3),
    ];
    let y_dual2 = ql_benches::suite53_workloads(x2);
    for (a, b) in y_dual.iter().zip(y_dual2.iter()) {
        assert!((a.val - b.val).abs() < 1e-12);
        for k in 0..4 {
            assert!((a.d[k] - b.d1[k]).abs() < 1e-11);
        }
    }
    let guard = TapeScope::guard();
    let xt = TapeScope::with_active(|t| {
        [
            t.variable(x0[0]),
            t.variable(x0[1]),
            t.variable(x0[2]),
            t.variable(x0[3]),
        ]
    });
    let yt = ql_benches::suite53_workloads(xt);
    for (idx, out) in yt.iter().enumerate() {
        let grad = TapeScope::gradient_from(*out);
        for k in 0..4 {
            assert!((grad.gradient(xt[k]) - y_dual[idx].d[k]).abs() < 1e-11);
        }
    }
    drop(guard);
    assert_eq!(ql_benches::SUITE_COUNT, 150);
    let row = ql_benches::benchmark_andersen_cms_replication_tuckman_special_repo_okane_cds_upfront_gatheral_ssr_tanaka_gregory_saccr_kva_eydeland_crack_spread_wystup_prdc_cap_haug_eso_dilution_qian_spinu_erc_rockafellar_cvar_htf_pls_krylov_piazzesi_fomc(1);
    // Timing ratios are host-dependent; the numerical parity gate is the
    // deterministic invariant checked by this test.
    assert!(row.parity_ok && row.max_abs_diff < 1e-4);
}

#[test]
fn suite54_suite54_and_invariants() {
    use ql_ad::{Dual, Dual2, TapeScope};
    let x0 = [0.2_f64, -0.1, 0.3, -0.2];
    let x: [Dual<4>; 4] = [
        Dual::variable(x0[0], 0),
        Dual::variable(x0[1], 1),
        Dual::variable(x0[2], 2),
        Dual::variable(x0[3], 3),
    ];
    let y_dual = ql_benches::suite54_workloads(x);
    for y in &y_dual {
        assert!(y.d.iter().map(|v| v.abs()).sum::<f64>() > 1e-9);
    }
    let x2: [Dual2<4>; 4] = [
        Dual2::variable(x0[0], 0),
        Dual2::variable(x0[1], 1),
        Dual2::variable(x0[2], 2),
        Dual2::variable(x0[3], 3),
    ];
    let y_dual2 = ql_benches::suite54_workloads(x2);
    for (a, b) in y_dual.iter().zip(y_dual2.iter()) {
        assert!((a.val - b.val).abs() < 1e-12);
        for k in 0..4 {
            assert!((a.d[k] - b.d1[k]).abs() < 1e-11);
        }
    }
    let guard = TapeScope::guard();
    let xt = TapeScope::with_active(|t| {
        [
            t.variable(x0[0]),
            t.variable(x0[1]),
            t.variable(x0[2]),
            t.variable(x0[3]),
        ]
    });
    let yt = ql_benches::suite54_workloads(xt);
    for (idx, out) in yt.iter().enumerate() {
        let grad = TapeScope::gradient_from(*out);
        for k in 0..4 {
            assert!((grad.gradient(xt[k]) - y_dual[idx].d[k]).abs() < 1e-11);
        }
    }
    drop(guard);
    assert_eq!(ql_benches::SUITE_COUNT, 150);
    let row = ql_benches::benchmark_darbyshire_step_ois_turn_despiegeleer_cb_soft_call_okane_cds_index_skew_gatheral_varswap_truncation_gregory_fva_overlap_geman_working_storage_wystup_malz_fx_fly_goldman_sosin_lookback_ledoit_wolf_shrinkage_almgren_chriss_cara_tsay_estar_acm_cp(1);
    assert!(row.parity_ok && row.max_abs_diff < 1e-4);
}

#[test]
fn suite55_suite55_and_invariants() {
    use ql_ad::{Dual, Dual2, TapeScope};
    let x0 = [0.2_f64, -0.1, 0.3, -0.2];
    let x: [Dual<4>; 4] = [
        Dual::variable(x0[0], 0),
        Dual::variable(x0[1], 1),
        Dual::variable(x0[2], 2),
        Dual::variable(x0[3], 3),
    ];
    let y_dual = ql_benches::suite55_workloads(x);
    for y in &y_dual {
        assert!(y.d.iter().map(|v| v.abs()).sum::<f64>() > 1e-9);
    }
    let x2: [Dual2<4>; 4] = [
        Dual2::variable(x0[0], 0),
        Dual2::variable(x0[1], 1),
        Dual2::variable(x0[2], 2),
        Dual2::variable(x0[3], 3),
    ];
    let y_dual2 = ql_benches::suite55_workloads(x2);
    for (a, b) in y_dual.iter().zip(y_dual2.iter()) {
        assert!((a.val - b.val).abs() < 1e-12);
        for k in 0..4 {
            assert!((a.d[k] - b.d1[k]).abs() < 1e-11);
        }
    }
    let guard = TapeScope::guard();
    let xt = TapeScope::with_active(|t| {
        [
            t.variable(x0[0]),
            t.variable(x0[1]),
            t.variable(x0[2]),
            t.variable(x0[3]),
        ]
    });
    let yt = ql_benches::suite55_workloads(xt);
    for (idx, out) in yt.iter().enumerate() {
        let grad = TapeScope::gradient_from(*out);
        for k in 0..4 {
            assert!((grad.gradient(xt[k]) - y_dual[idx].d[k]).abs() < 1e-11);
        }
    }
    drop(guard);
    assert_eq!(ql_benches::SUITE_COUNT, 150);
    let row = ql_benches::benchmark_henrard_tenor_basis_fabozzi_msr_recapture_okane_cdo_base_corr_gatheral_fwd_start_smile_gregory_pykhtin_csa_mta_eydeland_gas_swing_wystup_fx_kiko_stulz_rainbow_jagannathan_ma_obizhaeva_wang_newey_west_hac_gabaix_disaster(1);
    assert!(row.parity_ok && row.max_abs_diff < 1e-4);
}

#[test]
fn suite56_and_invariants() {
    use ql_ad::{Dual, Dual2, TapeScope};
    let x0 = [0.2_f64, -0.1, 0.3, -0.2];
    let x: [Dual<4>; 4] = [
        Dual::variable(x0[0], 0),
        Dual::variable(x0[1], 1),
        Dual::variable(x0[2], 2),
        Dual::variable(x0[3], 3),
    ];
    let y_dual = ql_benches::suite56_workloads(x);
    for y in &y_dual {
        assert!(y.d.iter().map(|v| v.abs()).sum::<f64>() > 1e-9);
    }
    let x2: [Dual2<4>; 4] = [
        Dual2::variable(x0[0], 0),
        Dual2::variable(x0[1], 1),
        Dual2::variable(x0[2], 2),
        Dual2::variable(x0[3], 3),
    ];
    let y_dual2 = ql_benches::suite56_workloads(x2);
    for (a, b) in y_dual.iter().zip(y_dual2.iter()) {
        assert!((a.val - b.val).abs() < 1e-12);
        for k in 0..4 {
            assert!((a.d[k] - b.d1[k]).abs() < 1e-11);
        }
    }
    let guard = TapeScope::guard();
    let xt = TapeScope::with_active(|t| {
        [
            t.variable(x0[0]),
            t.variable(x0[1]),
            t.variable(x0[2]),
            t.variable(x0[3]),
        ]
    });
    let yt = ql_benches::suite56_workloads(xt);
    for (idx, out) in yt.iter().enumerate() {
        let grad = TapeScope::gradient_from(*out);
        for k in 0..4 {
            assert!((grad.gradient(xt[k]) - y_dual[idx].d[k]).abs() < 1e-11);
        }
    }
    drop(guard);
    assert_eq!(ql_benches::SUITE_COUNT, 150);
    let row = ql_benches::benchmark_brigo_diff_swap_quanto_fabozzi_callable_muni_ytw_bielecki_step_up_bond_bkm_moment_strip_gregory_break_clause_cva_bessembinder_power_skew_wystup_fx_fader_longstaff_extendible_kan_zhou_3fund_sharpe_rbsa_diebold_mariano_hln_laubach_williams_rstar(1);
    assert!(row.parity_ok && row.max_abs_diff < 1e-4);
}

#[test]
fn suite57_and_invariants() {
    use ql_ad::{Dual, Dual2, TapeScope};
    let x0 = [0.2_f64, -0.1, 0.3, -0.2];
    let x: [Dual<4>; 4] = [
        Dual::variable(x0[0], 0),
        Dual::variable(x0[1], 1),
        Dual::variable(x0[2], 2),
        Dual::variable(x0[3], 3),
    ];
    let y_dual = ql_benches::suite57_workloads(x);
    for y in &y_dual {
        assert!(y.d.iter().map(|v| v.abs()).sum::<f64>() > 1e-9);
    }
    let x2: [Dual2<4>; 4] = [
        Dual2::variable(x0[0], 0),
        Dual2::variable(x0[1], 1),
        Dual2::variable(x0[2], 2),
        Dual2::variable(x0[3], 3),
    ];
    let y_dual2 = ql_benches::suite57_workloads(x2);
    for (a, b) in y_dual.iter().zip(y_dual2.iter()) {
        assert!((a.val - b.val).abs() < 1e-12);
        for k in 0..4 {
            assert!((a.d[k] - b.d1[k]).abs() < 1e-11);
        }
    }
    let guard = TapeScope::guard();
    let xt = TapeScope::with_active(|t| {
        [
            t.variable(x0[0]),
            t.variable(x0[1]),
            t.variable(x0[2]),
            t.variable(x0[3]),
        ]
    });
    let yt = ql_benches::suite57_workloads(xt);
    for (idx, out) in yt.iter().enumerate() {
        let grad = TapeScope::gradient_from(*out);
        for k in 0..4 {
            assert!((grad.gradient(xt[k]) - y_dual[idx].d[k]).abs() < 1e-11);
        }
    }
    drop(guard);
    assert_eq!(ql_benches::SUITE_COUNT, 150);
    let row = ql_benches::benchmark_andersen_sofr_futures_fra_hayre_mbs_scurve_pedersen_cdx_fep_gatheral_dupire_total_var_gregory_simm_mva_routledge_stockout_baba_cip_basis_carr_chou_symmetry_pastor_stambaugh_treynor_black_engle_granger_ecm_epstein_zin_sdf(1);
    assert!(row.parity_ok && row.max_abs_diff < 1e-3);
}

#[test]
fn suite58_and_invariants() {
    use ql_ad::{Dual, Dual2, TapeScope};
    let x0 = [0.2_f64, -0.1, 0.3, -0.2];
    let x: [Dual<4>; 4] = [
        Dual::variable(x0[0], 0),
        Dual::variable(x0[1], 1),
        Dual::variable(x0[2], 2),
        Dual::variable(x0[3], 3),
    ];
    let y_dual = ql_benches::suite58_workloads(x);
    for y in &y_dual {
        assert!(y.d.iter().map(|v| v.abs()).sum::<f64>() > 1e-9);
    }
    let x2: [Dual2<4>; 4] = [
        Dual2::variable(x0[0], 0),
        Dual2::variable(x0[1], 1),
        Dual2::variable(x0[2], 2),
        Dual2::variable(x0[3], 3),
    ];
    let y_dual2 = ql_benches::suite58_workloads(x2);
    for (a, b) in y_dual.iter().zip(y_dual2.iter()) {
        assert!((a.val - b.val).abs() < 1e-12);
        for k in 0..4 {
            assert!((a.d[k] - b.d1[k]).abs() < 1e-11);
        }
    }
    let guard = TapeScope::guard();
    let xt = TapeScope::with_active(|t| {
        [
            t.variable(x0[0]),
            t.variable(x0[1]),
            t.variable(x0[2]),
            t.variable(x0[3]),
        ]
    });
    let yt = ql_benches::suite58_workloads(xt);
    for (idx, out) in yt.iter().enumerate() {
        let grad = TapeScope::gradient_from(*out);
        for k in 0..4 {
            assert!((grad.gradient(xt[k]) - y_dual[idx].d[k]).abs() < 1e-11);
        }
    }
    drop(guard);
    assert_eq!(ql_benches::SUITE_COUNT, 150);
    let row = ql_benches::benchmark_litterman_scheinkman_pca_fly_tf_split_cb_hull_white_double_t_cdo_roger_lee_moment_wings_brigo_capponi_cds_contagion_schwartz_ou_futures_wystup_dcd_yield_passport_option_grs_factor_ftest_bouchaud_sqrt_impact_bns_bipower_har_cj_lettau_ludvigson_cay(1);
    assert!(row.parity_ok && row.max_abs_diff < 1e-3);
}

#[test]
fn suite59_and_invariants() {
    use ql_ad::{Dual, Dual2, TapeScope};
    let x0 = [0.2_f64, -0.1, 0.3, -0.2];
    let x: [Dual<4>; 4] = [
        Dual::variable(x0[0], 0),
        Dual::variable(x0[1], 1),
        Dual::variable(x0[2], 2),
        Dual::variable(x0[3], 3),
    ];
    let y_dual = ql_benches::suite59_workloads(x);
    for y in &y_dual {
        assert!(y.d.iter().all(|v| v.abs() > 1e-9));
    }
    let x2: [Dual2<4>; 4] = [
        Dual2::variable(x0[0], 0),
        Dual2::variable(x0[1], 1),
        Dual2::variable(x0[2], 2),
        Dual2::variable(x0[3], 3),
    ];
    let y_dual2 = ql_benches::suite59_workloads(x2);
    for (a, b) in y_dual.iter().zip(y_dual2.iter()) {
        assert!((a.val - b.val).abs() < 1e-12);
        for k in 0..4 {
            assert!((a.d[k] - b.d1[k]).abs() < 1e-11);
        }
    }
    let guard = TapeScope::guard();
    let xt = TapeScope::with_active(|t| {
        [
            t.variable(x0[0]),
            t.variable(x0[1]),
            t.variable(x0[2]),
            t.variable(x0[3]),
        ]
    });
    let yt = ql_benches::suite59_workloads(xt);
    for (idx, out) in yt.iter().enumerate() {
        let grad = TapeScope::gradient_from(*out);
        for k in 0..4 {
            assert!((grad.gradient(xt[k]) - y_dual[idx].d[k]).abs() < 1e-11);
        }
    }
    drop(guard);
    assert_eq!(ql_benches::SUITE_COUNT, 150);
    let row = ql_benches::benchmark_piterbarg_collateral_option_tuckman_rolldown_merton_kmv_dd_hagan_bartlett_sabr_pykhtin_mpor_spike_deng_locational_ftr_wystup_digital_overhedge_conze_fixed_lookback_tasche_hot_spots_es_frazzini_bab_pesaran_timmermann_lucas_mehra_prescott(1);
    assert!(row.parity_ok && row.max_abs_diff < 1e-3);
}

#[test]
fn suite60_and_invariants() {
    use ql_ad::{Dual, Dual2, TapeScope};
    let x0 = [0.2_f64, -0.1, 0.3, -0.2];
    let x: [Dual<4>; 4] = [
        Dual::variable(x0[0], 0),
        Dual::variable(x0[1], 1),
        Dual::variable(x0[2], 2),
        Dual::variable(x0[3], 3),
    ];
    let y_dual = ql_benches::suite60_workloads(x);
    for y in &y_dual {
        assert!(y.d.iter().all(|v| v.abs() > 1e-9));
    }
    let x2: [Dual2<4>; 4] = [
        Dual2::variable(x0[0], 0),
        Dual2::variable(x0[1], 1),
        Dual2::variable(x0[2], 2),
        Dual2::variable(x0[3], 3),
    ];
    let y_dual2 = ql_benches::suite60_workloads(x2);
    for (a, b) in y_dual.iter().zip(y_dual2.iter()) {
        assert!((a.val - b.val).abs() < 1e-12);
        for k in 0..4 {
            assert!((a.d[k] - b.d1[k]).abs() < 1e-11);
        }
    }
    let guard = TapeScope::guard();
    let xt = TapeScope::with_active(|t| {
        [
            t.variable(x0[0]),
            t.variable(x0[1]),
            t.variable(x0[2]),
            t.variable(x0[3]),
        ]
    });
    let yt = ql_benches::suite60_workloads(xt);
    for (idx, out) in yt.iter().enumerate() {
        let grad = TapeScope::gradient_from(*out);
        for k in 0..4 {
            assert!((grad.gradient(xt[k]) - y_dual[idx].d[k]).abs() < 1e-11);
        }
    }
    drop(guard);
    assert_eq!(ql_benches::SUITE_COUNT, 150);
    let row = ql_benches::benchmark_gsw_svensson_curve_fabozzi_mbs_esf_vasicek_gordy_irb_ga_carr_wu_vol_drift_gregory_marginal_cva_working_brennan_storage_wystup_forward_extra_rubinstein_exchange_opt_hlz_factor_fdr_holden_subrahmanyam_kyle_bollerslev_garch_kurtosis_campbell_shiller_cape(1);
    assert!(row.parity_ok && row.max_abs_diff < 1e-3);
}

#[test]
fn suite61_and_invariants() {
    use ql_ad::{Dual, Dual2, TapeScope};
    let x0 = [0.2_f64, -0.1, 0.3, -0.2];
    let x: [Dual<4>; 4] = [
        Dual::variable(x0[0], 0),
        Dual::variable(x0[1], 1),
        Dual::variable(x0[2], 2),
        Dual::variable(x0[3], 3),
    ];
    let y_dual = ql_benches::suite61_workloads(x);
    for y in &y_dual {
        assert!(y.d.iter().all(|v| v.abs() > 1e-9));
    }
    let x2: [Dual2<4>; 4] = [
        Dual2::variable(x0[0], 0),
        Dual2::variable(x0[1], 1),
        Dual2::variable(x0[2], 2),
        Dual2::variable(x0[3], 3),
    ];
    let y_dual2 = ql_benches::suite61_workloads(x2);
    for (a, b) in y_dual.iter().zip(y_dual2.iter()) {
        assert!((a.val - b.val).abs() < 1e-12);
        for k in 0..4 {
            assert!((a.d[k] - b.d1[k]).abs() < 1e-11);
        }
    }
    let guard = TapeScope::guard();
    let xt = TapeScope::with_active(|t| {
        [
            t.variable(x0[0]),
            t.variable(x0[1]),
            t.variable(x0[2]),
            t.variable(x0[3]),
        ]
    });
    let yt = ql_benches::suite61_workloads(xt);
    for (idx, out) in yt.iter().enumerate() {
        let grad = TapeScope::gradient_from(*out);
        for k in 0..4 {
            assert!((grad.gradient(xt[k]) - y_dual[idx].d[k]).abs() < 1e-11);
        }
    }
    drop(guard);
    assert_eq!(ql_benches::SUITE_COUNT, 150);
    let row = ql_benches::benchmark_kim_wright_shadow_rate_brennan_schwartz_cb_duffie_singleton_rmv_fukasawa_gamma_swap_burgard_kjaer_fva_carmona_durrleman_spark_wystup_fx_tarf_bgk_discrete_lookback_novy_marx_ff5_acerbi_spectral_es_corsi_har_rv_bll_news_noise(1);
    assert!(row.parity_ok && row.max_abs_diff < 1e-3);
}

#[test]
fn suite62_and_invariants() {
    use ql_ad::{Dual, Dual2, TapeScope};
    let x0 = [0.2_f64, -0.1, 0.3, -0.2];
    let x: [Dual<4>; 4] = [
        Dual::variable(x0[0], 0),
        Dual::variable(x0[1], 1),
        Dual::variable(x0[2], 2),
        Dual::variable(x0[3], 3),
    ];
    let y_dual = ql_benches::suite62_workloads(x);
    for y in &y_dual {
        assert!(y.d.iter().all(|v| v.abs() > 1e-9));
    }
    let x2: [Dual2<4>; 4] = [
        Dual2::variable(x0[0], 0),
        Dual2::variable(x0[1], 1),
        Dual2::variable(x0[2], 2),
        Dual2::variable(x0[3], 3),
    ];
    let y_dual2 = ql_benches::suite62_workloads(x2);
    for (a, b) in y_dual.iter().zip(y_dual2.iter()) {
        assert!((a.val - b.val).abs() < 1e-12);
        for k in 0..4 {
            assert!((a.d[k] - b.d1[k]).abs() < 1e-11);
        }
    }
    let guard = TapeScope::guard();
    let xt = TapeScope::with_active(|t| {
        [
            t.variable(x0[0]),
            t.variable(x0[1]),
            t.variable(x0[2]),
            t.variable(x0[3]),
        ]
    });
    let yt = ql_benches::suite62_workloads(xt);
    for (idx, out) in yt.iter().enumerate() {
        let grad = TapeScope::gradient_from(*out);
        for k in 0..4 {
            assert!((grad.gradient(xt[k]) - y_dual[idx].d[k]).abs() < 1e-11);
        }
    }
    drop(guard);
    assert_eq!(ql_benches::SUITE_COUNT, 150);
    let row = ql_benches::benchmark_jps_unspanned_macro_kalotay_refunding_hull_white_ntd_derman_sticky_regimes_hull_white_wwr_cva_gibson_schwartz_samuelson_reiner_quanto_fx_turnbull_wakeman_asian_amp_value_momentum_garleanu_pedersen_aim_bai_ng_icp2_bgg_accelerator(1);
    assert!(row.parity_ok && row.max_abs_diff < 1e-3);
}

#[test]
fn suite63_and_invariants() {
    use ql_ad::{Dual, Dual2, TapeScope};
    let x0 = [0.2_f64, -0.1, 0.3, -0.2];
    let x: [Dual<4>; 4] = [
        Dual::variable(x0[0], 0),
        Dual::variable(x0[1], 1),
        Dual::variable(x0[2], 2),
        Dual::variable(x0[3], 3),
    ];
    let y_dual = ql_benches::suite63_workloads(x);
    for y in &y_dual {
        assert!(y.d.iter().all(|v| v.abs() > 1e-9));
    }
    let x2: [Dual2<4>; 4] = [
        Dual2::variable(x0[0], 0),
        Dual2::variable(x0[1], 1),
        Dual2::variable(x0[2], 2),
        Dual2::variable(x0[3], 3),
    ];
    let y_dual2 = ql_benches::suite63_workloads(x2);
    for (a, b) in y_dual.iter().zip(y_dual2.iter()) {
        assert!((a.val - b.val).abs() < 1e-12);
        for k in 0..4 {
            assert!((a.d[k] - b.d1[k]).abs() < 1e-11);
        }
    }
    let guard = TapeScope::guard();
    let xt = TapeScope::with_active(|t| {
        [
            t.variable(x0[0]),
            t.variable(x0[1]),
            t.variable(x0[2]),
            t.variable(x0[3]),
        ]
    });
    let yt = ql_benches::suite63_workloads(xt);
    for (idx, out) in yt.iter().enumerate() {
        let grad = TapeScope::gradient_from(*out);
        for k in 0..4 {
            assert!((grad.gradient(xt[k]) - y_dual[idx].d[k]).abs() < 1e-11);
        }
    }
    drop(guard);
    assert_eq!(ql_benches::SUITE_COUNT, 150);
    let row = ql_benches::benchmark_lyashenko_fmm_caplet_tuckman_cpi_seasonality_brigo_alfonsi_cir_cds_fouque_multiscale_sv_gregory_bilateral_ftd_eydeland_vpp_heat_rate_wystup_fx_corridor_rubinstein_reiner_barrier_lns_gls_r2_bellini_expectile_bns_quarticity_kiyotaki_moore_cycle(1);
    assert!(row.parity_ok && row.max_abs_diff < 1e-3);
}

#[test]
fn suite64_and_invariants() {
    use ql_ad::{Dual, Dual2, TapeScope};
    let x0 = [0.2_f64, -0.1, 0.3, -0.2];
    let x: [Dual<4>; 4] = [
        Dual::variable(x0[0], 0),
        Dual::variable(x0[1], 1),
        Dual::variable(x0[2], 2),
        Dual::variable(x0[3], 3),
    ];
    let y_dual = ql_benches::suite64_workloads(x);
    for y in &y_dual {
        assert!(y.d.iter().all(|v| v.abs() > 1e-9));
    }
    let x2: [Dual2<4>; 4] = [
        Dual2::variable(x0[0], 0),
        Dual2::variable(x0[1], 1),
        Dual2::variable(x0[2], 2),
        Dual2::variable(x0[3], 3),
    ];
    let y_dual2 = ql_benches::suite64_workloads(x2);
    for (a, b) in y_dual.iter().zip(y_dual2.iter()) {
        assert!((a.val - b.val).abs() < 1e-12);
        for k in 0..4 {
            assert!((a.d[k] - b.d1[k]).abs() < 1e-11);
        }
    }
    let guard = TapeScope::guard();
    let xt = TapeScope::with_active(|t| {
        [
            t.variable(x0[0]),
            t.variable(x0[1]),
            t.variable(x0[2]),
            t.variable(x0[3]),
        ]
    });
    let yt = ql_benches::suite64_workloads(xt);
    for (idx, out) in yt.iter().enumerate() {
        let grad = TapeScope::gradient_from(*out);
        for k in 0..4 {
            assert!((grad.gradient(xt[k]) - y_dual[idx].d[k]).abs() < 1e-11);
        }
    }
    drop(guard);
    assert_eq!(ql_benches::SUITE_COUNT, 150);
    let row = ql_benches::benchmark_jsz_canonical_gdtsm_tsiveriotis_fernandes_cb_laurent_gregory_cdo_broadie_jain_varswap_albanese_sa_ccr_kva_rss_equilibrium_storage_du_tepper_verdelhan_cip_wilmott_cliquet_bsv_parametric_portfolio_ahmadi_javid_evar_engle_kroner_bekk_gabaix_disaster(1);
    assert!(row.parity_ok && row.max_abs_diff < 1e-3);
}

#[test]
fn suite65_and_invariants() {
    use ql_ad::{Dual, Dual2, TapeScope};
    let x0 = [0.2_f64, -0.1, 0.3, -0.2];
    let x: [Dual<4>; 4] = [
        Dual::variable(x0[0], 0),
        Dual::variable(x0[1], 1),
        Dual::variable(x0[2], 2),
        Dual::variable(x0[3], 3),
    ];
    let y_dual = ql_benches::suite65_workloads(x);
    for y in &y_dual {
        assert!(y.d.iter().all(|v| v.abs() > 1e-9));
    }
    let x2: [Dual2<4>; 4] = [
        Dual2::variable(x0[0], 0),
        Dual2::variable(x0[1], 1),
        Dual2::variable(x0[2], 2),
        Dual2::variable(x0[3], 3),
    ];
    let y_dual2 = ql_benches::suite65_workloads(x2);
    for (a, b) in y_dual.iter().zip(y_dual2.iter()) {
        assert!((a.val - b.val).abs() < 1e-12);
        for k in 0..4 {
            assert!((a.d[k] - b.d1[k]).abs() < 1e-11);
        }
    }
    let guard = TapeScope::guard();
    let xt = TapeScope::with_active(|t| {
        [
            t.variable(x0[0]),
            t.variable(x0[1]),
            t.variable(x0[2]),
            t.variable(x0[3]),
        ]
    });
    let yt = ql_benches::suite65_workloads(xt);
    for (idx, out) in yt.iter().enumerate() {
        let grad = TapeScope::gradient_from(*out);
        for k in 0..4 {
            assert!((grad.gradient(xt[k]) - y_dual[idx].d[k]).abs() < 1e-11);
        }
    }
    drop(guard);
    assert_eq!(ql_benches::SUITE_COUNT, 150);
    let row = ql_benches::benchmark_bianchetti_two_curve_quanto_bdt_callable_bond_schonbucher_cds_swaption_bates_svj_smile_brigo_pallavicini_ccp_xva_dmt_cointegrated_crack_piterbarg_prdc_tarn_bgk_discrete_barrier_connor_korajczyk_apt_afs_transient_impact_hamilton_markov_switching_bansal_yaron_lrr(1);
    assert!(row.parity_ok && row.max_abs_diff < 1e-3);
}

#[test]
fn suite66_and_invariants() {
    use ql_ad::{Dual, Dual2, TapeScope};
    let x0 = [0.2_f64, -0.1, 0.3, -0.2];
    let x: [Dual<4>; 4] = [
        Dual::variable(x0[0], 0),
        Dual::variable(x0[1], 1),
        Dual::variable(x0[2], 2),
        Dual::variable(x0[3], 3),
    ];
    let y_dual = ql_benches::suite66_workloads(x);
    for y in &y_dual {
        assert!(y.d.iter().all(|v| v.abs() > 1e-9));
    }
    let x2: [Dual2<4>; 4] = [
        Dual2::variable(x0[0], 0),
        Dual2::variable(x0[1], 1),
        Dual2::variable(x0[2], 2),
        Dual2::variable(x0[3], 3),
    ];
    let y_dual2 = ql_benches::suite66_workloads(x2);
    for (a, b) in y_dual.iter().zip(y_dual2.iter()) {
        assert!((a.val - b.val).abs() < 1e-12);
        for k in 0..4 {
            assert!((a.d[k] - b.d1[k]).abs() < 1e-11);
        }
    }
    let guard = TapeScope::guard();
    let xt = TapeScope::with_active(|t| {
        [
            t.variable(x0[0]),
            t.variable(x0[1]),
            t.variable(x0[2]),
            t.variable(x0[3]),
        ]
    });
    let yt = ql_benches::suite66_workloads(xt);
    for (idx, out) in yt.iter().enumerate() {
        let grad = TapeScope::gradient_from(*out);
        for k in 0..4 {
            assert!((grad.gradient(xt[k]) - y_dual[idx].d[k]).abs() < 1e-11);
        }
    }
    drop(guard);
    assert_eq!(ql_benches::SUITE_COUNT, 150);
    let row = ql_benches::benchmark_andersen_piterbarg_cms_spread_fabozzi_z_bond_cmo_duffie_garleanu_affine_cdo_carr_lee_vol_swap_green_leverage_ratio_kva_cortazar_schwartz_3f_oil_fujii_collateralized_xccs_pechtl_haug_time_switch_boudt_cornish_fisher_mvar_rockafellar_quadrangle_hasbrouck_info_share_he_krishnamurthy_sdf(1);
    assert!(row.parity_ok && row.max_abs_diff < 1e-3);
}

#[test]
fn suite67_and_invariants() {
    use ql_ad::{Dual, Dual2, TapeScope};
    let x0 = [0.2_f64, -0.1, 0.3, -0.2];
    let x: [Dual<4>; 4] = [
        Dual::variable(x0[0], 0),
        Dual::variable(x0[1], 1),
        Dual::variable(x0[2], 2),
        Dual::variable(x0[3], 3),
    ];
    let y_dual = ql_benches::suite67_workloads(x);
    for y in &y_dual {
        assert!(y.d.iter().all(|v| v.abs() > 1e-9));
    }
    let x2: [Dual2<4>; 4] = [
        Dual2::variable(x0[0], 0),
        Dual2::variable(x0[1], 1),
        Dual2::variable(x0[2], 2),
        Dual2::variable(x0[3], 3),
    ];
    let y_dual2 = ql_benches::suite67_workloads(x2);
    for (a, b) in y_dual.iter().zip(y_dual2.iter()) {
        assert!((a.val - b.val).abs() < 1e-12);
        for k in 0..4 {
            assert!((a.d[k] - b.d1[k]).abs() < 1e-11);
        }
    }
    let guard = TapeScope::guard();
    let xt = TapeScope::with_active(|t| {
        [
            t.variable(x0[0]),
            t.variable(x0[1]),
            t.variable(x0[2]),
            t.variable(x0[3]),
        ]
    });
    let yt = ql_benches::suite67_workloads(xt);
    for (idx, out) in yt.iter().enumerate() {
        let grad = TapeScope::gradient_from(*out);
        for k in 0..4 {
            assert!((grad.gradient(xt[k]) - y_dual[idx].d[k]).abs() < 1e-11);
        }
    }
    drop(guard);
    assert_eq!(ql_benches::SUITE_COUNT, 150);
    let row = ql_benches::benchmark_piterbarg_ctd_collateral_tuckman_make_whole_bond_brigo_morini_cmcds_hagan_shifted_sabr_green_kenyon_tva_eydeland_interconnector_spread_wystup_clark_fx_strangle_kunitomo_ikeda_curved_barrier_clmx_variance_decomp_kyle_multi_period_lambda_hansen_lunde_overnight_rv_goldstein_pauzner_bank_run(1);
    assert!(row.parity_ok && row.max_abs_diff < 1e-3);
}

#[test]
fn suite68_and_invariants() {
    use ql_ad::{Dual, Dual2, TapeScope};
    let x0 = [0.2_f64, -0.1, 0.3, -0.2];
    let x: [Dual<4>; 4] = [
        Dual::variable(x0[0], 0),
        Dual::variable(x0[1], 1),
        Dual::variable(x0[2], 2),
        Dual::variable(x0[3], 3),
    ];
    let y_dual = ql_benches::suite68_workloads(x);
    for y in &y_dual {
        assert!(y.d.iter().all(|v| v.abs() > 1e-9));
    }
    let x2: [Dual2<4>; 4] = [
        Dual2::variable(x0[0], 0),
        Dual2::variable(x0[1], 1),
        Dual2::variable(x0[2], 2),
        Dual2::variable(x0[3], 3),
    ];
    let y_dual2 = ql_benches::suite68_workloads(x2);
    for (a, b) in y_dual.iter().zip(y_dual2.iter()) {
        assert!((a.val - b.val).abs() < 1e-12);
        for k in 0..4 {
            assert!((a.d[k] - b.d1[k]).abs() < 1e-11);
        }
    }
    let guard = TapeScope::guard();
    let xt = TapeScope::with_active(|t| {
        [
            t.variable(x0[0]),
            t.variable(x0[1]),
            t.variable(x0[2]),
            t.variable(x0[3]),
        ]
    });
    let yt = ql_benches::suite68_workloads(xt);
    for (idx, out) in yt.iter().enumerate() {
        let grad = TapeScope::gradient_from(*out);
        for k in 0..4 {
            assert!((grad.gradient(xt[k]) - y_dual[idx].d[k]).abs() < 1e-11);
        }
    }
    drop(guard);
    assert_eq!(ql_benches::SUITE_COUNT, 150);
    let row = ql_benches::benchmark_mercurio_fva_multi_curve_swap_ingersoll_contingent_call_cb_hull_white_implied_copula_cdo_gatheral_jacquier_svi_jw_burgard_kjaer_semi_replication_xva_benth_seasonal_hdd_cdd_swap_baba_packer_fx_swap_dollar_basis_conze_viswanathan_lookback_he_litterman_bl_posterior_ghs_importance_sampling_cvar_engle_granger_johansen_vecm_gabaix_rare_disasters_resilience(1);
    assert!(row.parity_ok && row.max_abs_diff < 1e-3);
}

#[test]
fn suite69_and_invariants() {
    use ql_ad::{Dual, Dual2, TapeScope};
    let x0 = [0.2_f64, -0.1, 0.3, -0.2];
    let x: [Dual<4>; 4] = [
        Dual::variable(x0[0], 0),
        Dual::variable(x0[1], 1),
        Dual::variable(x0[2], 2),
        Dual::variable(x0[3], 3),
    ];
    let y_dual = ql_benches::suite69_workloads(x);
    for y in &y_dual {
        assert!(y.d.iter().all(|v| v.abs() > 1e-9));
    }
    let x2: [Dual2<4>; 4] = [
        Dual2::variable(x0[0], 0),
        Dual2::variable(x0[1], 1),
        Dual2::variable(x0[2], 2),
        Dual2::variable(x0[3], 3),
    ];
    let y_dual2 = ql_benches::suite69_workloads(x2);
    for (a, b) in y_dual.iter().zip(y_dual2.iter()) {
        assert!((a.val - b.val).abs() < 1e-12);
        for k in 0..4 {
            assert!((a.d[k] - b.d1[k]).abs() < 1e-11);
        }
    }
    let guard = TapeScope::guard();
    let xt = TapeScope::with_active(|t| {
        [
            t.variable(x0[0]),
            t.variable(x0[1]),
            t.variable(x0[2]),
            t.variable(x0[3]),
        ]
    });
    let yt = ql_benches::suite69_workloads(xt);
    for (idx, out) in yt.iter().enumerate() {
        let grad = TapeScope::gradient_from(*out);
        for k in 0..4 {
            assert!((grad.gradient(xt[k]) - y_dual[idx].d[k]).abs() < 1e-11);
        }
    }
    drop(guard);
    assert_eq!(ql_benches::SUITE_COUNT, 150);
    let row = ql_benches::benchmark_ametrano_bianchetti_tenor_basis_fabozzi_hayre_io_po_strip_hull_brigo_wwr_cds_bossens_vanna_volga_barrier_gregory_simm_mva_carmona_clean_dark_spread_reiner_haug_quanto_call_hart_ross_soft_barrier_pastor_stambaugh_alpha_shrinkage_obizhaeva_wang_impulse_lob_diebold_mariano_west_hln_piazzesi_schneider_nominal_tp(1);
    assert!(row.parity_ok && row.max_abs_diff < 1e-3);
}

#[test]
fn suite70_and_invariants() {
    use ql_ad::{Dual, Dual2, TapeScope};
    let x0 = [0.2_f64, -0.1, 0.3, -0.2];
    let x: [Dual<4>; 4] = [
        Dual::variable(x0[0], 0),
        Dual::variable(x0[1], 1),
        Dual::variable(x0[2], 2),
        Dual::variable(x0[3], 3),
    ];
    let y_dual = ql_benches::suite70_workloads(x);
    for y in &y_dual {
        assert!(y.d.iter().all(|v| v.abs() > 1e-9));
    }
    let x2: [Dual2<4>; 4] = [
        Dual2::variable(x0[0], 0),
        Dual2::variable(x0[1], 1),
        Dual2::variable(x0[2], 2),
        Dual2::variable(x0[3], 3),
    ];
    let y_dual2 = ql_benches::suite70_workloads(x2);
    for (a, b) in y_dual.iter().zip(y_dual2.iter()) {
        assert!((a.val - b.val).abs() < 1e-12);
        for k in 0..4 {
            assert!((a.d[k] - b.d1[k]).abs() < 1e-11);
        }
    }
    let guard = TapeScope::guard();
    let xt = TapeScope::with_active(|t| {
        [
            t.variable(x0[0]),
            t.variable(x0[1]),
            t.variable(x0[2]),
            t.variable(x0[3]),
        ]
    });
    let yt = ql_benches::suite70_workloads(xt);
    for (idx, out) in yt.iter().enumerate() {
        let grad = TapeScope::gradient_from(*out);
        for k in 0..4 {
            assert!((grad.gradient(xt[k]) - y_dual[idx].d[k]).abs() < 1e-11);
        }
    }
    drop(guard);
    assert_eq!(ql_benches::SUITE_COUNT, 150);
    let row = ql_benches::benchmark_smith_wilson_ufr_kalotay_williams_fabozzi_callable_schonbucher_clayton_cdo_buehler_variance_curve_pykhtin_rosen_marginal_cva_hilliard_reis_jump_futures_gabaix_maggiori_fx_carry_cheuk_vorst_shout_option_grossman_zhou_drawdown_kelly_gls_tasche_cornish_fisher_raroc_andrews_ploberger_wald_break_jermann_quadrini_financial_shock(1);
    assert!(row.parity_ok && row.max_abs_diff < 1e-3);
}

#[test]
fn suite71_and_invariants() {
    use ql_ad::{Dual, Dual2, TapeScope};
    let x0 = [0.2_f64, -0.1, 0.3, -0.2];
    let x: [Dual<4>; 4] = [
        Dual::variable(x0[0], 0),
        Dual::variable(x0[1], 1),
        Dual::variable(x0[2], 2),
        Dual::variable(x0[3], 3),
    ];
    let y_dual = ql_benches::suite71_workloads(x);
    for y in &y_dual {
        assert!(y.d.iter().all(|v| v.abs() > 1e-9));
    }
    let x2: [Dual2<4>; 4] = [
        Dual2::variable(x0[0], 0),
        Dual2::variable(x0[1], 1),
        Dual2::variable(x0[2], 2),
        Dual2::variable(x0[3], 3),
    ];
    let y_dual2 = ql_benches::suite71_workloads(x2);
    for (a, b) in y_dual.iter().zip(y_dual2.iter()) {
        assert!((a.val - b.val).abs() < 1e-12);
        for k in 0..4 {
            assert!((a.d[k] - b.d1[k]).abs() < 1e-11);
        }
    }
    let guard = TapeScope::guard();
    let xt = TapeScope::with_active(|t| {
        [
            t.variable(x0[0]),
            t.variable(x0[1]),
            t.variable(x0[2]),
            t.variable(x0[3]),
        ]
    });
    let yt = ql_benches::suite71_workloads(xt);
    for (idx, out) in yt.iter().enumerate() {
        let grad = TapeScope::gradient_from(*out);
        for k in 0..4 {
            assert!((grad.gradient(xt[k]) - y_dual[idx].d[k]).abs() < 1e-11);
        }
    }
    drop(guard);
    assert_eq!(ql_benches::SUITE_COUNT, 150);
    let row = ql_benches::benchmark_mcculloch_tax_curve_andersen_buffum_cb_okane_recovery_lock_cds_derman_kani_implied_tree_kenyon_green_csa_lva_boogert_de_jong_gas_ratchet_garman_kohlhagen_baw_fx_hui_haug_binary_barrier_kan_robotti_hj_distance_cartea_jaimungal_order_flow_ait_sahalia_jacod_jump_test_wachter_disaster_volatility(1);
    assert!(row.parity_ok && row.max_abs_diff < 1e-3);
}

#[test]
fn suite72_and_invariants() {
    use ql_ad::{Dual, Dual2, TapeScope};
    let x0 = [0.2_f64, -0.1, 0.3, -0.2];
    let x: [Dual<4>; 4] = [
        Dual::variable(x0[0], 0),
        Dual::variable(x0[1], 1),
        Dual::variable(x0[2], 2),
        Dual::variable(x0[3], 3),
    ];
    let y_dual = ql_benches::suite72_workloads(x);
    for y in &y_dual {
        assert!(y.d.iter().all(|v| v.abs() > 1e-9));
    }
    let x2: [Dual2<4>; 4] = [
        Dual2::variable(x0[0], 0),
        Dual2::variable(x0[1], 1),
        Dual2::variable(x0[2], 2),
        Dual2::variable(x0[3], 3),
    ];
    let y_dual2 = ql_benches::suite72_workloads(x2);
    for (a, b) in y_dual.iter().zip(y_dual2.iter()) {
        assert!((a.val - b.val).abs() < 1e-12);
        for k in 0..4 {
            assert!((a.d[k] - b.d1[k]).abs() < 1e-11);
        }
    }
    let guard = TapeScope::guard();
    let xt = TapeScope::with_active(|t| {
        [
            t.variable(x0[0]),
            t.variable(x0[1]),
            t.variable(x0[2]),
            t.variable(x0[3]),
        ]
    });
    let yt = ql_benches::suite72_workloads(xt);
    for (idx, out) in yt.iter().enumerate() {
        let grad = TapeScope::gradient_from(*out);
        for k in 0..4 {
            assert!((grad.gradient(xt[k]) - y_dual[idx].d[k]).abs() < 1e-11);
        }
    }
    drop(guard);
    assert_eq!(ql_benches::SUITE_COUNT, 150);
    let row = ql_benches::benchmark_hagan_west_monotone_convex_fabozzi_effective_duration_oas_frye_altman_downturn_lgd_gatheral_jacquier_svi_arbitrage_gregory_brigo_ftd_bilateral_cva_brennan_schwartz_mine_hysteresis_wystup_fx_fader_broadie_detemple_capped_call_meucci_entropy_pooling_cont_deguest_scandolo_robust_risk_pesaran_shin_smith_ardl_christiano_eichenbaum_evans_nk(1);
    assert!(row.parity_ok && row.max_abs_diff < 1e-3);
}

#[test]
fn suite73_and_invariants() {
    use ql_ad::{Dual, Dual2, TapeScope};
    let x0 = [0.2_f64, -0.1, 0.3, -0.2];
    let x: [Dual<4>; 4] = [
        Dual::variable(x0[0], 0),
        Dual::variable(x0[1], 1),
        Dual::variable(x0[2], 2),
        Dual::variable(x0[3], 3),
    ];
    let y_dual = ql_benches::suite73_workloads(x);
    for y in &y_dual {
        assert!(y.d.iter().all(|v| v.abs() > 1e-9));
    }
    let x2: [Dual2<4>; 4] = [
        Dual2::variable(x0[0], 0),
        Dual2::variable(x0[1], 1),
        Dual2::variable(x0[2], 2),
        Dual2::variable(x0[3], 3),
    ];
    let y_dual2 = ql_benches::suite73_workloads(x2);
    for (a, b) in y_dual.iter().zip(y_dual2.iter()) {
        assert!((a.val - b.val).abs() < 1e-12);
        for k in 0..4 {
            assert!((a.d[k] - b.d1[k]).abs() < 1e-11);
        }
    }
    let guard = TapeScope::guard();
    let xt = TapeScope::with_active(|t| {
        [
            t.variable(x0[0]),
            t.variable(x0[1]),
            t.variable(x0[2]),
            t.variable(x0[3]),
        ]
    });
    let yt = ql_benches::suite73_workloads(xt);
    for (idx, out) in yt.iter().enumerate() {
        let grad = TapeScope::gradient_from(*out);
        for k in 0..4 {
            assert!((grad.gradient(xt[k]) - y_dual[idx].d[k]).abs() < 1e-11);
        }
    }
    drop(guard);
    assert_eq!(ql_benches::SUITE_COUNT, 150);
    let row = ql_benches::benchmark_mercurio_russo_ibor_ois_basis_jarrow_yildirim_yoy_inflation_duffie_lando_hybrid_cds_bayer_friz_gatheral_rough_skew_andersen_pykhtin_sokol_mpor_bjerksund_stensland_321_crack_carr_chou_symmetry_barrier_chesney_jeanblanc_yor_parisian_demiguel_brodie_norm_shrinkage_gueant_lehalle_tapia_mm_hansen_white_spa_test_brunnermeier_sannikov_paradox(1);
    assert!(row.parity_ok && row.max_abs_diff < 1e-3);
}

#[test]
fn suite74_and_invariants() {
    use ql_ad::{Dual, Dual2, TapeScope};
    let x0 = [0.2_f64, -0.1, 0.3, -0.2];
    let x: [Dual<4>; 4] = [
        Dual::variable(x0[0], 0),
        Dual::variable(x0[1], 1),
        Dual::variable(x0[2], 2),
        Dual::variable(x0[3], 3),
    ];
    let y_dual = ql_benches::suite74_workloads(x);
    for y in &y_dual {
        assert!(y.d.iter().all(|v| v.abs() > 1e-9));
    }
    let x2: [Dual2<4>; 4] = [
        Dual2::variable(x0[0], 0),
        Dual2::variable(x0[1], 1),
        Dual2::variable(x0[2], 2),
        Dual2::variable(x0[3], 3),
    ];
    let y_dual2 = ql_benches::suite74_workloads(x2);
    for (a, b) in y_dual.iter().zip(y_dual2.iter()) {
        assert!((a.val - b.val).abs() < 1e-12);
        for k in 0..4 {
            assert!((a.d[k] - b.d1[k]).abs() < 1e-11);
        }
    }
    let guard = TapeScope::guard();
    let xt = TapeScope::with_active(|t| {
        [
            t.variable(x0[0]),
            t.variable(x0[1]),
            t.variable(x0[2]),
            t.variable(x0[3]),
        ]
    });
    let yt = ql_benches::suite74_workloads(xt);
    for (idx, out) in yt.iter().enumerate() {
        let grad = TapeScope::gradient_from(*out);
        for k in 0..4 {
            assert!((grad.gradient(xt[k]) - y_dual[idx].d[k]).abs() < 1e-11);
        }
    }
    drop(guard);
    assert_eq!(ql_benches::SUITE_COUNT, 150);
    let row = ql_benches::benchmark_filipovic_larsson_trolle_linear_rational_duffie_krishnamurthy_special_repo_duffie_saita_wang_stochastic_default_carr_madan_neuberger_log_contract_hull_white_burgard_kjaer_fva_windfall_casassus_collin_dufresne_convenience_yield_lustig_roussanov_verdelhan_fx_carry_carr_lee_corridor_varswap_garlappi_uppal_wang_multi_prior_mcneil_frey_evt_garch_patton_sjc_copula_pastor_veronesi_political_uncertainty(1);
    assert!(row.parity_ok && row.max_abs_diff < 1e-3);
}

#[test]
fn suite75_and_invariants() {
    use ql_ad::{Dual, Dual2, TapeScope};
    let x0 = [0.2_f64, -0.1, 0.3, -0.2];
    let x: [Dual<4>; 4] = [
        Dual::variable(x0[0], 0),
        Dual::variable(x0[1], 1),
        Dual::variable(x0[2], 2),
        Dual::variable(x0[3], 3),
    ];
    let y_dual = ql_benches::suite75_workloads(x);
    for y in &y_dual {
        assert!(y.d.iter().all(|v| v.abs() > 1e-9));
    }
    let x2: [Dual2<4>; 4] = [
        Dual2::variable(x0[0], 0),
        Dual2::variable(x0[1], 1),
        Dual2::variable(x0[2], 2),
        Dual2::variable(x0[3], 3),
    ];
    let y_dual2 = ql_benches::suite75_workloads(x2);
    for (a, b) in y_dual.iter().zip(y_dual2.iter()) {
        assert!((a.val - b.val).abs() < 1e-12);
        for k in 0..4 {
            assert!((a.d[k] - b.d1[k]).abs() < 1e-11);
        }
    }
    let guard = TapeScope::guard();
    let xt = TapeScope::with_active(|t| {
        [
            t.variable(x0[0]),
            t.variable(x0[1]),
            t.variable(x0[2]),
            t.variable(x0[3]),
        ]
    });
    let yt = ql_benches::suite75_workloads(xt);
    for (idx, out) in yt.iter().enumerate() {
        let grad = TapeScope::gradient_from(*out);
        for k in 0..4 {
            assert!((grad.gradient(xt[k]) - y_dual[idx].d[k]).abs() < 1e-11);
        }
    }
    drop(guard);
    assert_eq!(ql_benches::SUITE_COUNT, 150);
    let row = ql_benches::benchmark_lyashenko_mercurio_rfr_in_arrears_pennacchi_sundaresan_coco_at1_pedersen_brigo_cds_index_fep_broadie_jain_sepp_svj_volswap_brigo_capponi_pallavicini_contagion_wwr_routledge_seppi_spatt_storage_piterbarg_prdc_hybrid_broadie_glasserman_kou_discrete_barrier_brandt_santa_clara_valkanov_ppp_gatheral_schied_slynko_transient_impact_corsi_bpq_harq_lettau_ludvigson_cay(1);
    assert!(row.parity_ok && row.max_abs_diff < 1e-3);
}

#[test]
fn suite76_and_invariants() {
    use ql_ad::{Dual, Dual2, TapeScope};
    let x0 = [0.2_f64, -0.1, 0.3, -0.2];
    let x: [Dual<4>; 4] = [
        Dual::variable(x0[0], 0),
        Dual::variable(x0[1], 1),
        Dual::variable(x0[2], 2),
        Dual::variable(x0[3], 3),
    ];
    let y_dual = ql_benches::suite76_workloads(x);
    for y in &y_dual {
        assert!(y.d.iter().all(|v| v.abs() > 1e-9));
    }
    let x2: [Dual2<4>; 4] = [
        Dual2::variable(x0[0], 0),
        Dual2::variable(x0[1], 1),
        Dual2::variable(x0[2], 2),
        Dual2::variable(x0[3], 3),
    ];
    let y_dual2 = ql_benches::suite76_workloads(x2);
    for (a, b) in y_dual.iter().zip(y_dual2.iter()) {
        assert!((a.val - b.val).abs() < 1e-12);
        for k in 0..4 {
            assert!((a.d[k] - b.d1[k]).abs() < 1e-11);
        }
    }
    let guard = TapeScope::guard();
    let xt = TapeScope::with_active(|t| {
        [
            t.variable(x0[0]),
            t.variable(x0[1]),
            t.variable(x0[2]),
            t.variable(x0[3]),
        ]
    });
    let yt = ql_benches::suite76_workloads(xt);
    for (idx, out) in yt.iter().enumerate() {
        let grad = TapeScope::gradient_from(*out);
        for k in 0..4 {
            assert!((grad.gradient(xt[k]) - y_dual[idx].d[k]).abs() < 1e-11);
        }
    }
    drop(guard);
    assert_eq!(ql_benches::SUITE_COUNT, 150);
    let row = ql_benches::benchmark_cieslak_povala_trend_inflation_cycle_gabaix_krishnamurthy_vigneron_mbs_oas_errais_giesecke_goldberg_hawkes_credit_martin_bondarenko_svix_lower_bound_crepey_bichuch_capponi_xva_bsde_trolle_schwartz_usv_commodity_ivashina_scharfstein_stein_cip_wilmott_windcliff_cliquet_skew_ledoit_wolf_nonlinear_shrinkage_adrian_brunnermeier_delta_covar_bollerslev_tauchen_zhou_vrp_campbell_vuolteenaho_bad_good_beta(1);
    assert!(row.parity_ok && row.max_abs_diff < 1e-3);
}

#[test]
fn suite77_and_invariants() {
    use ql_ad::{Dual, Dual2, TapeScope};
    let x0 = [0.2_f64, -0.1, 0.3, -0.2];
    let x: [Dual<4>; 4] = [
        Dual::variable(x0[0], 0),
        Dual::variable(x0[1], 1),
        Dual::variable(x0[2], 2),
        Dual::variable(x0[3], 3),
    ];
    let y_dual = ql_benches::suite77_workloads(x);
    for y in &y_dual {
        assert!(y.d.iter().all(|v| v.abs() > 1e-9));
    }
    let x2: [Dual2<4>; 4] = [
        Dual2::variable(x0[0], 0),
        Dual2::variable(x0[1], 1),
        Dual2::variable(x0[2], 2),
        Dual2::variable(x0[3], 3),
    ];
    let y_dual2 = ql_benches::suite77_workloads(x2);
    for (a, b) in y_dual.iter().zip(y_dual2.iter()) {
        assert!((a.val - b.val).abs() < 1e-12);
        for k in 0..4 {
            assert!((a.d[k] - b.d1[k]).abs() < 1e-11);
        }
    }
    let guard = TapeScope::guard();
    let xt = TapeScope::with_active(|t| {
        [
            t.variable(x0[0]),
            t.variable(x0[1]),
            t.variable(x0[2]),
            t.variable(x0[3]),
        ]
    });
    let yt = ql_benches::suite77_workloads(xt);
    for (idx, out) in yt.iter().enumerate() {
        let grad = TapeScope::gradient_from(*out);
        for k in 0..4 {
            assert!((grad.gradient(xt[k]) - y_dual[idx].d[k]).abs() < 1e-11);
        }
    }
    drop(guard);
    assert_eq!(ql_benches::SUITE_COUNT, 150);
    let row = ql_benches::benchmark_bianchetti_mercurio_multi_curve_fra_quanto_acharya_amihud_bharath_liquidity_stress_brigo_alfonsi_correlated_cir_cds_fukasawa_asymptotic_skew_varswap_andersen_duffie_song_debt_overhang_fva_pirrong_structural_inventory_spread_lipton_castagna_fx_dnt_vanna_volga_linetsky_step_barrier_koijen_yogo_demand_system_kyle_obizhaeva_invariance_gu_kelly_xiu_oos_r2_drechsler_savov_schnabl_deposit_channel(1);
    assert!(row.parity_ok && row.max_abs_diff < 1e-3);
}

#[test]
fn suite78_and_invariants() {
    use ql_ad::{Dual, Dual2, TapeScope};
    let x0 = [0.2_f64, -0.1, 0.3, -0.2];
    let x: [Dual<4>; 4] = [
        Dual::variable(x0[0], 0),
        Dual::variable(x0[1], 1),
        Dual::variable(x0[2], 2),
        Dual::variable(x0[3], 3),
    ];
    let y_dual = ql_benches::suite78_workloads(x);
    for y in &y_dual {
        assert!(y.d.iter().all(|v| v.abs() > 1e-9));
    }
    let x2: [Dual2<4>; 4] = [
        Dual2::variable(x0[0], 0),
        Dual2::variable(x0[1], 1),
        Dual2::variable(x0[2], 2),
        Dual2::variable(x0[3], 3),
    ];
    let y_dual2 = ql_benches::suite78_workloads(x2);
    for (a, b) in y_dual.iter().zip(y_dual2.iter()) {
        assert!((a.val - b.val).abs() < 1e-12);
        for k in 0..4 {
            assert!((a.d[k] - b.d1[k]).abs() < 1e-11);
        }
    }
    let guard = TapeScope::guard();
    let xt = TapeScope::with_active(|t| {
        [
            t.variable(x0[0]),
            t.variable(x0[1]),
            t.variable(x0[2]),
            t.variable(x0[3]),
        ]
    });
    let yt = ql_benches::suite78_workloads(xt);
    for (idx, out) in yt.iter().enumerate() {
        let grad = TapeScope::gradient_from(*out);
        for k in 0..4 {
            assert!((grad.gradient(xt[k]) - y_dual[idx].d[k]).abs() < 1e-11);
        }
    }
    drop(guard);
    assert_eq!(ql_benches::SUITE_COUNT, 150);
    let row = ql_benches::benchmark_hanson_stein_greenwood_vayanos_duration_supply_fleckenstein_longstaff_lustig_tips_puzzle_collin_dufresne_goldstein_yang_super_senior_cdo_todorov_option_spot_volatility_albanese_caenazzo_crepey_bilateral_kva_acharya_lochstoer_ramadorai_hedging_pressure_brunnermeier_nagel_pedersen_fx_crash_broadie_yamamoto_fgt_asian_kelly_pruitt_su_ipca_brownlees_engle_srisk_andersen_bollerslev_diebold_labys_arfima_farhi_gabaix_disaster_fx(1);
    assert!(row.parity_ok && row.max_abs_diff < 1e-3);
}

#[test]
fn suite79_and_invariants() {
    use ql_ad::{Dual, Dual2, TapeScope};
    let x0 = [0.2_f64, -0.1, 0.3, -0.2];
    let x: [Dual<4>; 4] = [
        Dual::variable(x0[0], 0),
        Dual::variable(x0[1], 1),
        Dual::variable(x0[2], 2),
        Dual::variable(x0[3], 3),
    ];
    let y_dual = ql_benches::suite79_workloads(x);
    for y in &y_dual {
        assert!(y.d.iter().all(|v| v.abs() > 1e-9));
    }
    let x2: [Dual2<4>; 4] = [
        Dual2::variable(x0[0], 0),
        Dual2::variable(x0[1], 1),
        Dual2::variable(x0[2], 2),
        Dual2::variable(x0[3], 3),
    ];
    let y_dual2 = ql_benches::suite79_workloads(x2);
    for (a, b) in y_dual.iter().zip(y_dual2.iter()) {
        assert!((a.val - b.val).abs() < 1e-12);
        for k in 0..4 {
            assert!((a.d[k] - b.d1[k]).abs() < 1e-11);
        }
    }
    let guard = TapeScope::guard();
    let xt = TapeScope::with_active(|t| {
        [
            t.variable(x0[0]),
            t.variable(x0[1]),
            t.variable(x0[2]),
            t.variable(x0[3]),
        ]
    });
    let yt = ql_benches::suite79_workloads(xt);
    for (idx, out) in yt.iter().enumerate() {
        let grad = TapeScope::gradient_from(*out);
        for k in 0..4 {
            assert!((grad.gradient(xt[k]) - y_dual[idx].d[k]).abs() < 1e-11);
        }
    }
    drop(guard);
    assert_eq!(ql_benches::SUITE_COUNT, 150);
    let row = ql_benches::benchmark_klingler_syrstad_sofr_repo_spike_longstaff_mithal_neis_cds_bond_basis_pan_singleton_sovereign_cds_medvedev_scaillet_short_maturity_smile_duffie_zhu_ccp_netting_gorton_hayashi_rouwenhorst_inventory_basis_della_corte_ramadorai_sarno_fx_vrp_pelsser_laplace_double_barrier_moreira_muir_volatility_managed_budish_cramton_shim_fba_ait_sahalia_mykland_zhang_tsrv_gertler_karadi_credit_policy(1);
    assert!(row.parity_ok && row.max_abs_diff < 1e-3);
}

#[test]
fn suite80_and_invariants() {
    use ql_ad::{Dual, Dual2, TapeScope};
    let x0 = [0.2_f64, -0.1, 0.3, -0.2];
    let x: [Dual<4>; 4] = [
        Dual::variable(x0[0], 0),
        Dual::variable(x0[1], 1),
        Dual::variable(x0[2], 2),
        Dual::variable(x0[3], 3),
    ];
    let y_dual = ql_benches::suite80_workloads(x);
    for y in &y_dual {
        assert!(y.d.iter().all(|v| v.abs() > 1e-9));
    }
    let x2: [Dual2<4>; 4] = [
        Dual2::variable(x0[0], 0),
        Dual2::variable(x0[1], 1),
        Dual2::variable(x0[2], 2),
        Dual2::variable(x0[3], 3),
    ];
    let y_dual2 = ql_benches::suite80_workloads(x2);
    for (a, b) in y_dual.iter().zip(y_dual2.iter()) {
        assert!((a.val - b.val).abs() < 1e-12);
        for k in 0..4 {
            assert!((a.d[k] - b.d1[k]).abs() < 1e-11);
        }
    }
    let guard = TapeScope::guard();
    let xt = TapeScope::with_active(|t| {
        [
            t.variable(x0[0]),
            t.variable(x0[1]),
            t.variable(x0[2]),
            t.variable(x0[3]),
        ]
    });
    let yt = ql_benches::suite80_workloads(xt);
    for (idx, out) in yt.iter().enumerate() {
        let grad = TapeScope::gradient_from(*out);
        for k in 0..4 {
            assert!((grad.gradient(xt[k]) - y_dual[idx].d[k]).abs() < 1e-11);
        }
    }
    drop(guard);
    assert_eq!(ql_benches::SUITE_COUNT, 150);
    let row = ql_benches::benchmark_bauer_rudebusch_qe_signaling_boyarchenko_fuster_lucca_mbs_oas_azizpour_giesecke_schwenkler_default_clustering_bollerslev_todorov_jump_fear_ghamami_glasserman_clearing_mva_szymanowska_de_roon_nijman_commodity_premia_menkhoff_sarno_schmeling_schrimpf_fx_vol_milevsky_posner_reciprocal_gamma_asian_kozak_nagel_santosh_sdf_shrinkage_acharya_pedersen_philippon_richardson_ses_bnhls_realized_kernel_brunnermeier_pedersen_margin_spiral(1);
    assert!(row.parity_ok && row.max_abs_diff < 1e-3);
}

#[test]
fn suite81_and_invariants() {
    use ql_ad::{Dual, Dual2, TapeScope};
    let x0 = [0.2_f64, -0.1, 0.3, -0.2];
    let x: [Dual<4>; 4] = [
        Dual::variable(x0[0], 0),
        Dual::variable(x0[1], 1),
        Dual::variable(x0[2], 2),
        Dual::variable(x0[3], 3),
    ];
    let y_dual = ql_benches::suite81_workloads(x);
    for y in &y_dual {
        assert!(y.d.iter().all(|v| v.abs() > 1e-9));
    }
    let x2: [Dual2<4>; 4] = [
        Dual2::variable(x0[0], 0),
        Dual2::variable(x0[1], 1),
        Dual2::variable(x0[2], 2),
        Dual2::variable(x0[3], 3),
    ];
    let y_dual2 = ql_benches::suite81_workloads(x2);
    for (a, b) in y_dual.iter().zip(y_dual2.iter()) {
        assert!((a.val - b.val).abs() < 1e-12);
        for k in 0..4 {
            assert!((a.d[k] - b.d1[k]).abs() < 1e-11);
        }
    }
    let guard = TapeScope::guard();
    let xt = TapeScope::with_active(|t| {
        [
            t.variable(x0[0]),
            t.variable(x0[1]),
            t.variable(x0[2]),
            t.variable(x0[3]),
        ]
    });
    let yt = ql_benches::suite81_workloads(xt);
    for (idx, out) in yt.iter().enumerate() {
        let grad = TapeScope::gradient_from(*out);
        for k in 0..4 {
            assert!((grad.gradient(xt[k]) - y_dual[idx].d[k]).abs() < 1e-11);
        }
    }
    drop(guard);
    assert_eq!(ql_benches::SUITE_COUNT, 150);
    let row = ql_benches::benchmark_gurkaynak_sack_swanson_fomc_path_bao_pan_wang_bond_illiquidity_collin_dufresne_goldstein_martin_credit_determinants_andersen_fusari_todorov_left_tail_capponi_cheng_ccp_margin_kang_rouwenhorst_tang_two_premiums_lustig_roussanov_verdelhan_dollar_carry_geman_yor_bessel_asian_tu_zhou_markowitz_talmud_biais_foucault_moinas_fast_trading_christensen_oomen_podolskij_uhf_jumps_gabaix_granular_residual(1);
    assert!(row.parity_ok && row.max_abs_diff < 1e-3);
}

#[test]
fn suite82_and_invariants() {
    use ql_ad::{Dual, Dual2, TapeScope};
    let x0 = [0.2_f64, -0.1, 0.3, -0.2];
    let x: [Dual<4>; 4] = [
        Dual::variable(x0[0], 0),
        Dual::variable(x0[1], 1),
        Dual::variable(x0[2], 2),
        Dual::variable(x0[3], 3),
    ];
    let y_dual = ql_benches::suite82_workloads(x);
    for y in &y_dual {
        assert!(y.d.iter().all(|v| v.abs() > 1e-9));
    }
    let x2: [Dual2<4>; 4] = [
        Dual2::variable(x0[0], 0),
        Dual2::variable(x0[1], 1),
        Dual2::variable(x0[2], 2),
        Dual2::variable(x0[3], 3),
    ];
    let y_dual2 = ql_benches::suite82_workloads(x2);
    for (a, b) in y_dual.iter().zip(y_dual2.iter()) {
        assert!((a.val - b.val).abs() < 1e-12);
        for k in 0..4 {
            assert!((a.d[k] - b.d1[k]).abs() < 1e-11);
        }
    }
    let guard = TapeScope::guard();
    let xt = TapeScope::with_active(|t| {
        [
            t.variable(x0[0]),
            t.variable(x0[1]),
            t.variable(x0[2]),
            t.variable(x0[3]),
        ]
    });
    let yt = ql_benches::suite82_workloads(xt);
    for (idx, out) in yt.iter().enumerate() {
        let grad = TapeScope::gradient_from(*out);
        for k in 0..4 {
            assert!((grad.gradient(xt[k]) - y_dual[idx].d[k]).abs() < 1e-11);
        }
    }
    drop(guard);
    assert_eq!(ql_benches::SUITE_COUNT, 150);
    let row = ql_benches::benchmark_nakamura_steinsson_fomc_info_dick_nielsen_feldhutter_lando_illiquidity_berndt_duffie_credit_premia_christoffersen_heston_jacobs_variance_kernel_brigo_francischello_pallavicini_closeout_xva_boons_prado_basis_momentum_colacito_croce_gavazzoni_ready_recursive_fx_fusai_meucci_erlang_asian_freyberger_neuhierl_weber_characteristics_kelly_jiang_tail_risk_jacod_li_mykland_podolskij_vetter_preaveraging_adrian_etula_muir_broker_dealer_sdf(1);
    assert!(row.parity_ok && row.max_abs_diff < 1e-3);
}

#[test]
fn suite83_and_invariants() {
    use ql_ad::{Dual, Dual2, TapeScope};
    let x0 = [0.2_f64, -0.1, 0.3, -0.2];
    let x: [Dual<4>; 4] = [
        Dual::variable(x0[0], 0),
        Dual::variable(x0[1], 1),
        Dual::variable(x0[2], 2),
        Dual::variable(x0[3], 3),
    ];
    let y_dual = ql_benches::suite83_workloads(x);
    for y in &y_dual {
        assert!(y.d.iter().all(|v| v.abs() > 1e-9));
    }
    let x2: [Dual2<4>; 4] = [
        Dual2::variable(x0[0], 0),
        Dual2::variable(x0[1], 1),
        Dual2::variable(x0[2], 2),
        Dual2::variable(x0[3], 3),
    ];
    let y_dual2 = ql_benches::suite83_workloads(x2);
    for (a, b) in y_dual.iter().zip(y_dual2.iter()) {
        assert!((a.val - b.val).abs() < 1e-12);
        for k in 0..4 {
            assert!((a.d[k] - b.d1[k]).abs() < 1e-11);
        }
    }
    let guard = TapeScope::guard();
    let xt = TapeScope::with_active(|t| {
        [
            t.variable(x0[0]),
            t.variable(x0[1]),
            t.variable(x0[2]),
            t.variable(x0[3]),
        ]
    });
    let yt = ql_benches::suite83_workloads(xt);
    for (idx, out) in yt.iter().enumerate() {
        let grad = TapeScope::gradient_from(*out);
        for k in 0..4 {
            assert!((grad.gradient(xt[k]) - y_dual[idx].d[k]).abs() < 1e-11);
        }
    }
    drop(guard);
    assert_eq!(ql_benches::SUITE_COUNT, 150);
    let row = ql_benches::benchmark_wright_inflation_uncertainty_damico_fan_kitsul_tips_liquidity_culp_nozawa_veronesi_pseudo_firm_bollerslev_todorov_xu_tail_predictability_piterbarg_lou_multicurrency_csa_ctd_basak_pavlova_commodity_financialization_mueller_tahbaz_salehi_vedolin_fomc_fx_kou_wang_jump_first_passage_barrier_ao_li_zheng_maxser_portfolio_menkveld_multi_venue_hft_patton_sheppard_realized_semivariance_bksy_macro_volatility_lrr(1);
    assert!(row.parity_ok && row.max_abs_diff < 1e-3);
}

#[test]
fn suite84_and_invariants() {
    use ql_ad::{Dual, Dual2, TapeScope};
    let x0 = [0.2_f64, -0.1, 0.3, -0.2];
    let x: [Dual<4>; 4] = [
        Dual::variable(x0[0], 0),
        Dual::variable(x0[1], 1),
        Dual::variable(x0[2], 2),
        Dual::variable(x0[3], 3),
    ];
    let y_dual = ql_benches::suite84_workloads(x);
    for y in &y_dual {
        assert!(y.d.iter().all(|v| v.abs() > 1e-9));
    }
    let x2: [Dual2<4>; 4] = [
        Dual2::variable(x0[0], 0),
        Dual2::variable(x0[1], 1),
        Dual2::variable(x0[2], 2),
        Dual2::variable(x0[3], 3),
    ];
    let y_dual2 = ql_benches::suite84_workloads(x2);
    for (a, b) in y_dual.iter().zip(y_dual2.iter()) {
        assert!((a.val - b.val).abs() < 1e-12);
        for k in 0..4 {
            assert!((a.d[k] - b.d1[k]).abs() < 1e-11);
        }
    }
    let guard = TapeScope::guard();
    let xt = TapeScope::with_active(|t| {
        [
            t.variable(x0[0]),
            t.variable(x0[1]),
            t.variable(x0[2]),
            t.variable(x0[3]),
        ]
    });
    let yt = ql_benches::suite84_workloads(xt);
    for (idx, out) in yt.iter().enumerate() {
        let grad = TapeScope::gradient_from(*out);
        for k in 0..4 {
            assert!((grad.gradient(xt[k]) - y_dual[idx].d[k]).abs() < 1e-11);
        }
    }
    drop(guard);
    assert_eq!(ql_benches::SUITE_COUNT, 150);
    let row = ql_benches::benchmark_duffie_singleton_swap_spread_chen_lesmond_wei_lot_illiquidity_giesecke_longstaff_schaefer_strebulaev_default_regime_drechsler_yaron_uncertainty_jump_vrp_glasserman_yang_entropy_wwr_cva_hamilton_wu_affine_commodity_premia_hassan_country_size_currency_safety_linetsky_whittaker_spectral_asian_barillas_shanken_factor_squared_sharpe_giglio_kelly_pruitt_systemic_pqr_mancini_threshold_realized_variance_constantinides_duffie_heterogeneous_sdf(1);
    assert!(row.parity_ok && row.max_abs_diff < 1e-3);
}

#[test]
fn suite85_and_invariants() {
    use ql_ad::{Dual, Dual2, TapeScope};
    let x0 = [0.2_f64, -0.1, 0.3, -0.2];
    let x: [Dual<4>; 4] = [
        Dual::variable(x0[0], 0),
        Dual::variable(x0[1], 1),
        Dual::variable(x0[2], 2),
        Dual::variable(x0[3], 3),
    ];
    let y_dual = ql_benches::suite85_workloads(x);
    for y in &y_dual {
        assert!(y.d.iter().all(|v| v.abs() > 1e-9));
    }
    let x2: [Dual2<4>; 4] = [
        Dual2::variable(x0[0], 0),
        Dual2::variable(x0[1], 1),
        Dual2::variable(x0[2], 2),
        Dual2::variable(x0[3], 3),
    ];
    let y_dual2 = ql_benches::suite85_workloads(x2);
    for (a, b) in y_dual.iter().zip(y_dual2.iter()) {
        assert!((a.val - b.val).abs() < 1e-12);
        for k in 0..4 {
            assert!((a.d[k] - b.d1[k]).abs() < 1e-11);
        }
    }
    let guard = TapeScope::guard();
    let xt = TapeScope::with_active(|t| {
        [
            t.variable(x0[0]),
            t.variable(x0[1]),
            t.variable(x0[2]),
            t.variable(x0[3]),
        ]
    });
    let yt = ql_benches::suite85_workloads(xt);
    for (idx, out) in yt.iter().enumerate() {
        let grad = TapeScope::gradient_from(*out);
        for k in 0..4 {
            assert!((grad.gradient(xt[k]) - y_dual[idx].d[k]).abs() < 1e-11);
        }
    }
    drop(guard);
    assert_eq!(ql_benches::SUITE_COUNT, 150);
    let row = ql_benches::benchmark_bikbov_chernov_macro_yield_krishnamurthy_vissing_jorgensen_treasury_convenience_bhamra_kuehn_strebulaev_credit_equity_pan_implicit_jump_fear_vrp_bo_capponi_contagion_bilateral_cva_singleton_commodity_investor_flows_verdelhan_habit_fx_premium_davydov_linetsky_cev_barrier_demiguel_garlappi_uppal_naive_diversification_engle_manganelli_asymmetric_caviar_barndorff_nielsen_multipower_variation_clt_kogan_papanikolaou_ist_shock_sdf(1);
    assert!(row.parity_ok && row.max_abs_diff < 1e-3);
}

#[test]
fn suite86_and_invariants() {
    use ql_ad::{Dual, Dual2, TapeScope};
    let x0 = [0.2_f64, -0.1, 0.3, -0.2];
    let x: [Dual<4>; 4] = [
        Dual::variable(x0[0], 0),
        Dual::variable(x0[1], 1),
        Dual::variable(x0[2], 2),
        Dual::variable(x0[3], 3),
    ];
    let y_dual = ql_benches::suite86_workloads(x);
    for y in &y_dual {
        assert!(y.d.iter().all(|v| v.abs() > 1e-9));
    }
    let x2: [Dual2<4>; 4] = [
        Dual2::variable(x0[0], 0),
        Dual2::variable(x0[1], 1),
        Dual2::variable(x0[2], 2),
        Dual2::variable(x0[3], 3),
    ];
    let y_dual2 = ql_benches::suite86_workloads(x2);
    for (a, b) in y_dual.iter().zip(y_dual2.iter()) {
        assert!((a.val - b.val).abs() < 1e-12);
        for k in 0..4 {
            assert!((a.d[k] - b.d1[k]).abs() < 1e-11);
        }
    }
    let guard = TapeScope::guard();
    let xt = TapeScope::with_active(|t| {
        [
            t.variable(x0[0]),
            t.variable(x0[1]),
            t.variable(x0[2]),
            t.variable(x0[3]),
        ]
    });
    let yt = ql_benches::suite86_workloads(xt);
    for (idx, out) in yt.iter().enumerate() {
        let grad = TapeScope::gradient_from(*out);
        for k in 0..4 {
            assert!((grad.gradient(xt[k]) - y_dual[idx].d[k]).abs() < 1e-11);
        }
    }
    drop(guard);
    assert_eq!(ql_benches::SUITE_COUNT, 150);
    let row = ql_benches::benchmark_ang_piazzesi_macro_var_he_kelly_manela_intermediary_bond_hackbarth_miao_morellec_regime_credit_bates_two_factor_crash_skew_cont_minca_cds_network_xva_henderson_pearson_wang_cln_hedging_maggiori_financial_fragility_fx_kou_petrella_laplace_lookback_britten_jones_tangency_ols_back_baruch_glosten_kyle_andersen_dobrev_schaumburg_medrv_barro_rietz_rare_disaster_sdf(1);
    assert!(row.parity_ok && row.max_abs_diff < 1e-3);
}

#[test]
fn suite87_and_invariants() {
    use ql_ad::{Dual, Dual2, TapeScope};
    let x0 = [0.2_f64, -0.1, 0.3, -0.2];
    let x: [Dual<4>; 4] = [
        Dual::variable(x0[0], 0),
        Dual::variable(x0[1], 1),
        Dual::variable(x0[2], 2),
        Dual::variable(x0[3], 3),
    ];
    let y_dual = ql_benches::suite87_workloads(x);
    for y in &y_dual {
        assert!(y.d.iter().all(|v| v.abs() > 1e-9));
    }
    let x2: [Dual2<4>; 4] = [
        Dual2::variable(x0[0], 0),
        Dual2::variable(x0[1], 1),
        Dual2::variable(x0[2], 2),
        Dual2::variable(x0[3], 3),
    ];
    let y_dual2 = ql_benches::suite87_workloads(x2);
    for (a, b) in y_dual.iter().zip(y_dual2.iter()) {
        assert!((a.val - b.val).abs() < 1e-12);
        for k in 0..4 {
            assert!((a.d[k] - b.d1[k]).abs() < 1e-11);
        }
    }
    let guard = TapeScope::guard();
    let xt = TapeScope::with_active(|t| {
        [
            t.variable(x0[0]),
            t.variable(x0[1]),
            t.variable(x0[2]),
            t.variable(x0[3]),
        ]
    });
    let yt = ql_benches::suite87_workloads(xt);
    for (idx, out) in yt.iter().enumerate() {
        let grad = TapeScope::gradient_from(*out);
        for k in 0..4 {
            assert!((grad.gradient(xt[k]) - y_dual[idx].d[k]).abs() < 1e-11);
        }
    }
    drop(guard);
    assert_eq!(ql_benches::SUITE_COUNT, 150);
    let row = ql_benches::benchmark_ludvigson_ng_macro_pca_bond_gurkaynak_sack_wright_tips_breakeven_eom_helwege_huang_structural_spread_bakshi_cao_chen_svj_rate_smile_crepey_sabbagh_song_capital_xva_gorton_rouwenhorst_commodity_rebalancing_burnside_eichenbaum_rebelo_peso_carry_baldi_caramellino_iabichino_ld_barrier_jorion_bayes_stein_shrinkage_artzner_delbaen_kusuoka_coherent_risk_corsi_pirino_reno_threshold_bipower_har_gomes_kogan_zhang_production_sdf(1);
    assert!(row.parity_ok && row.max_abs_diff < 1e-3);
}

#[test]
fn suite88_and_invariants() {
    use ql_ad::{Dual, Dual2, TapeScope};
    let x0 = [0.5_f64, 0.4, 0.3, 0.6];
    let x: [Dual<4>; 4] = [
        Dual::variable(x0[0], 0),
        Dual::variable(x0[1], 1),
        Dual::variable(x0[2], 2),
        Dual::variable(x0[3], 3),
    ];
    let y_dual = ql_benches::suite88_workloads(x);
    assert!(y_dual.val.is_finite());
    assert!(y_dual.d.iter().all(|v| v.abs() > 1e-9));
    let x2: [Dual2<4>; 4] = [
        Dual2::variable(x0[0], 0),
        Dual2::variable(x0[1], 1),
        Dual2::variable(x0[2], 2),
        Dual2::variable(x0[3], 3),
    ];
    let y_dual2 = ql_benches::suite88_workloads(x2);
    assert!((y_dual.val - y_dual2.val).abs() < 1e-12);
    for k in 0..4 {
        assert!((y_dual.d[k] - y_dual2.d1[k]).abs() < 1e-9);
    }
    let guard = TapeScope::guard();
    let xt = TapeScope::with_active(|t| {
        [
            t.variable(x0[0]),
            t.variable(x0[1]),
            t.variable(x0[2]),
            t.variable(x0[3]),
        ]
    });
    let yt = ql_benches::suite88_workloads(xt);
    let grad = TapeScope::gradient_from(yt);
    for k in 0..4 {
        assert!((grad.gradient(xt[k]) - y_dual.d[k]).abs() < 1e-9);
    }
    drop(guard);
    let row = ql_benches::benchmark_dai_singleton_yang_regime_term_structure_bongaerts_de_jong_driessen_bond_liquidity_chen_collin_dufresne_goldstein_habit_credit_neuberger_realized_skewness_swap_glasserman_young_network_contagion_xva_deaton_laroque_competitive_storage_colacito_croce_long_run_fx_linetsky_spectral_lookback_giglio_xiu_three_pass_pca_predoiu_shaikhet_shreve_lob_execution_bandi_russell_microstructure_sampling_ai_kiku_growth_to_value_sdf(1);
    assert!(row.parity_ok && row.max_abs_diff < 1e-3);
}

#[test]
fn suite89_and_invariants() {
    use ql_ad::{Dual, Dual2, TapeScope};
    let x0 = [0.5_f64, 0.4, 0.3, 0.6];
    let x: [Dual<4>; 4] = [
        Dual::variable(x0[0], 0),
        Dual::variable(x0[1], 1),
        Dual::variable(x0[2], 2),
        Dual::variable(x0[3], 3),
    ];
    let y_dual = ql_benches::suite89_workloads(x);
    assert!(y_dual.val.is_finite());
    assert!(y_dual.d.iter().all(|v| v.abs() > 1e-9));
    let x2: [Dual2<4>; 4] = [
        Dual2::variable(x0[0], 0),
        Dual2::variable(x0[1], 1),
        Dual2::variable(x0[2], 2),
        Dual2::variable(x0[3], 3),
    ];
    let y_dual2 = ql_benches::suite89_workloads(x2);
    assert!((y_dual.val - y_dual2.val).abs() < 1e-12);
    for k in 0..4 {
        assert!((y_dual.d[k] - y_dual2.d1[k]).abs() < 1e-9);
    }
    let guard = TapeScope::guard();
    let xt = TapeScope::with_active(|t| {
        [
            t.variable(x0[0]),
            t.variable(x0[1]),
            t.variable(x0[2]),
            t.variable(x0[3]),
        ]
    });
    let yt = ql_benches::suite89_workloads(xt);
    let grad = TapeScope::gradient_from(yt);
    for k in 0..4 {
        assert!((grad.gradient(xt[k]) - y_dual.d[k]).abs() < 1e-9);
    }
    drop(guard);
    assert_eq!(ql_benches::SUITE_COUNT, 150);
    let row = ql_benches::benchmark_froot_survey_expectations_hypothesis_deng_quigley_van_order_mbs_hazard_ericsson_jacobs_oviedo_cds_determinants_bondarenko_price_weighted_variance_acemoglu_ozdaglar_tahbaz_salehi_network_xva_hong_yogo_commodity_open_interest_ready_roussanov_ward_commodity_fx_fusai_abrahams_sgarra_wiener_hopf_barrier_maccheroni_marinacci_ruffino_ambiguity_portfolio_cherny_madan_acceptability_index_zhang_mykland_ait_sahalia_tsrv_kaltenbrunner_lochstoer_production_lrr(1);
    assert!(row.parity_ok && row.max_abs_diff < 1e-3);
}

#[test]
fn suite90_and_invariants() {
    use ql_ad::{Dual, Dual2, TapeScope};
    let x0 = [0.5_f64, 0.4, 0.3, 0.6];
    let x: [Dual<4>; 4] = [
        Dual::variable(x0[0], 0),
        Dual::variable(x0[1], 1),
        Dual::variable(x0[2], 2),
        Dual::variable(x0[3], 3),
    ];
    let y_dual = ql_benches::suite90_workloads(x);
    assert!(y_dual.val.is_finite());
    assert!(y_dual.d.iter().all(|v| v.abs() > 1e-9));
    let x2: [Dual2<4>; 4] = [
        Dual2::variable(x0[0], 0),
        Dual2::variable(x0[1], 1),
        Dual2::variable(x0[2], 2),
        Dual2::variable(x0[3], 3),
    ];
    let y_dual2 = ql_benches::suite90_workloads(x2);
    assert!((y_dual.val - y_dual2.val).abs() < 1e-12);
    for k in 0..4 {
        assert!((y_dual.d[k] - y_dual2.d1[k]).abs() < 1e-9);
    }
    let guard = TapeScope::guard();
    let xt = TapeScope::with_active(|t| {
        [
            t.variable(x0[0]),
            t.variable(x0[1]),
            t.variable(x0[2]),
            t.variable(x0[3]),
        ]
    });
    let yt = ql_benches::suite90_workloads(xt);
    let grad = TapeScope::gradient_from(yt);
    for k in 0..4 {
        assert!((grad.gradient(xt[k]) - y_dual.d[k]).abs() < 1e-9);
    }
    drop(guard);
    assert_eq!(ql_benches::SUITE_COUNT, 150);
    let row = ql_benches::benchmark_balduzzi_das_foresi_sundaram_central_tendency_campbell_cocco_mortgage_choice_cremers_driessen_maenhout_option_credit_ait_sahalia_karaman_mancini_varswap_term_elliott_golub_jackson_cross_holdings_xva_bessembinder_futures_mean_reversion_jurek_crash_neutral_fx_carry_gerber_shiu_discounted_penalty_lookback_chamberlain_rothschild_approximate_factor_schied_schoneborn_cara_liquidation_podolskij_vetter_modulated_bipower_croce_long_run_productivity_sdf(1);
    assert!(row.parity_ok && row.max_abs_diff < 1e-3);
}

#[test]
fn suite91_and_invariants() {
    use ql_ad::{Dual, Dual2, TapeScope};
    let x0 = [0.5_f64, 0.4, 0.3, 0.6];
    let x: [Dual<4>; 4] = [
        Dual::variable(x0[0], 0),
        Dual::variable(x0[1], 1),
        Dual::variable(x0[2], 2),
        Dual::variable(x0[3], 3),
    ];
    let y_dual = ql_benches::suite91_workloads(x);
    assert!(y_dual.val.is_finite());
    assert!(y_dual.d.iter().all(|v| v.abs() > 1e-9));
    let x2: [Dual2<4>; 4] = [
        Dual2::variable(x0[0], 0),
        Dual2::variable(x0[1], 1),
        Dual2::variable(x0[2], 2),
        Dual2::variable(x0[3], 3),
    ];
    let y_dual2 = ql_benches::suite91_workloads(x2);
    assert!((y_dual.val - y_dual2.val).abs() < 1e-12);
    for k in 0..4 {
        assert!((y_dual.d[k] - y_dual2.d1[k]).abs() < 1e-9);
    }
    let guard = TapeScope::guard();
    let xt = TapeScope::with_active(|t| {
        [
            t.variable(x0[0]),
            t.variable(x0[1]),
            t.variable(x0[2]),
            t.variable(x0[3]),
        ]
    });
    let yt = ql_benches::suite91_workloads(xt);
    let grad = TapeScope::gradient_from(yt);
    for k in 0..4 {
        assert!((grad.gradient(xt[k]) - y_dual.d[k]).abs() < 1e-9);
    }
    drop(guard);
    assert_eq!(ql_benches::SUITE_COUNT, 150);
    let row = ql_benches::benchmark_bekaert_cho_moreno_new_keynesian_yield_stanton_heterogeneous_mbs_burnout_friewald_jankowitsch_subrahmanyam_bond_illiquidity_santa_clara_yan_jump_intensity_rp_duffie_scheicher_vuillemey_ccp_collateral_pindyck_inventory_convenience_yield_engel_fx_level_risk_premium_reversal_peskir_maximum_process_lookback_pastor_stambaugh_model_mispricing_follmer_knispel_coherent_entropic_risk_ait_sahalia_xiu_high_frequency_pca_garleanu_panageas_yu_displacement_sdf(1);
    assert!(row.parity_ok && row.max_abs_diff < 1e-3);
}

#[test]
fn suite92_and_invariants() {
    use ql_ad::{Dual, Dual2, TapeScope};
    let x0 = [0.5_f64, 0.4, 0.3, 0.6];
    let x: [Dual<4>; 4] = [
        Dual::variable(x0[0], 0),
        Dual::variable(x0[1], 1),
        Dual::variable(x0[2], 2),
        Dual::variable(x0[3], 3),
    ];
    let y_dual = ql_benches::suite92_workloads(x);
    assert!(y_dual.val.is_finite());
    assert!(y_dual.d.iter().all(|v| v.abs() > 1e-9));
    let x2: [Dual2<4>; 4] = [
        Dual2::variable(x0[0], 0),
        Dual2::variable(x0[1], 1),
        Dual2::variable(x0[2], 2),
        Dual2::variable(x0[3], 3),
    ];
    let y_dual2 = ql_benches::suite92_workloads(x2);
    assert!((y_dual.val - y_dual2.val).abs() < 1e-12);
    for k in 0..4 {
        assert!((y_dual.d[k] - y_dual2.d1[k]).abs() < 1e-9);
    }
    let guard = TapeScope::guard();
    let xt = TapeScope::with_active(|t| {
        [
            t.variable(x0[0]),
            t.variable(x0[1]),
            t.variable(x0[2]),
            t.variable(x0[3]),
        ]
    });
    let yt = ql_benches::suite92_workloads(xt);
    let grad = TapeScope::gradient_from(yt);
    for k in 0..4 {
        assert!((grad.gradient(xt[k]) - y_dual.d[k]).abs() < 1e-9);
    }
    drop(guard);
    assert_eq!(ql_benches::SUITE_COUNT, 150);
    let row = ql_benches::benchmark_duffee_hidden_factor_term_premium_longstaff_callable_treasury_puzzle_coval_jurek_stafford_catastrophe_tranche_dew_becker_giglio_forward_variance_claim_garleanu_pedersen_margin_capm_basis_litzenberger_rabinowitz_extraction_backwardation_backus_foresi_telmer_affine_fx_anomaly_carr_jarrow_myneni_early_exercise_premium_lettau_pelger_risk_premium_pca_gatheral_power_law_no_arbitrage_impact_mykland_zhang_block_local_volatility_papanikolaou_two_sector_ist_sdf(1);
    assert!(row.parity_ok && row.max_abs_diff < 1e-3);
}

#[test]
fn suite93_and_invariants() {
    use ql_ad::{Dual, Dual2, TapeScope};
    let x0 = [0.5_f64, 0.4, 0.3, 0.6];
    let x: [Dual<4>; 4] = [
        Dual::variable(x0[0], 0),
        Dual::variable(x0[1], 1),
        Dual::variable(x0[2], 2),
        Dual::variable(x0[3], 3),
    ];
    let y_dual = ql_benches::suite93_workloads(x);
    assert!(y_dual.val.is_finite());
    assert!(y_dual.d.iter().all(|v| v.abs() > 1e-9));
    let x2: [Dual2<4>; 4] = [
        Dual2::variable(x0[0], 0),
        Dual2::variable(x0[1], 1),
        Dual2::variable(x0[2], 2),
        Dual2::variable(x0[3], 3),
    ];
    let y_dual2 = ql_benches::suite93_workloads(x2);
    assert!((y_dual.val - y_dual2.val).abs() < 1e-12);
    for k in 0..4 {
        assert!((y_dual.d[k] - y_dual2.d1[k]).abs() < 1e-9);
    }
    let guard = TapeScope::guard();
    let xt = TapeScope::with_active(|t| {
        [
            t.variable(x0[0]),
            t.variable(x0[1]),
            t.variable(x0[2]),
            t.variable(x0[3]),
        ]
    });
    let yt = ql_benches::suite93_workloads(xt);
    let grad = TapeScope::gradient_from(yt);
    for k in 0..4 {
        assert!((grad.gradient(xt[k]) - y_dual.d[k]).abs() < 1e-9);
    }
    drop(guard);
    assert_eq!(ql_benches::SUITE_COUNT, 150);
    let row = ql_benches::benchmark_ahn_dittmar_gallant_quadratic_term_structure_dunn_mcconnell_gnma_mbs_prepayment_feldhutter_schaefer_credit_spread_myth_carr_wu_short_maturity_smile_tail_brunnermeier_oehmke_maturity_rat_race_xva_carlson_khokher_titman_exhaustible_resource_bansal_dahlquist_state_dependent_uip_beaglehole_dybvig_zhou_extreme_bridge_barrier_liu_loewenstein_transaction_cost_no_trade_aumann_serrano_economic_riskiness_index_lee_mykland_nonparametric_jump_test_berk_green_naik_growth_options_sdf(1);
    assert!(row.parity_ok && row.max_abs_diff < 1e-3);
}

#[test]
fn suite94_and_invariants() {
    use ql_ad::{Dual, Dual2, TapeScope};
    let x0 = [0.5_f64, 0.4, 0.3, 0.6];
    let x: [Dual<4>; 4] = [
        Dual::variable(x0[0], 0),
        Dual::variable(x0[1], 1),
        Dual::variable(x0[2], 2),
        Dual::variable(x0[3], 3),
    ];
    let y_dual = ql_benches::suite94_workloads(x);
    assert!(y_dual.val.is_finite());
    assert!(y_dual.d.iter().all(|v| v.abs() > 1e-9));
    let x2: [Dual2<4>; 4] = [
        Dual2::variable(x0[0], 0),
        Dual2::variable(x0[1], 1),
        Dual2::variable(x0[2], 2),
        Dual2::variable(x0[3], 3),
    ];
    let y_dual2 = ql_benches::suite94_workloads(x2);
    assert!((y_dual.val - y_dual2.val).abs() < 1e-12);
    for k in 0..4 {
        assert!((y_dual.d[k] - y_dual2.d1[k]).abs() < 1e-9);
    }
    let guard = TapeScope::guard();
    let xt = TapeScope::with_active(|t| {
        [
            t.variable(x0[0]),
            t.variable(x0[1]),
            t.variable(x0[2]),
            t.variable(x0[3]),
        ]
    });
    let yt = ql_benches::suite94_workloads(xt);
    let grad = TapeScope::gradient_from(yt);
    for k in 0..4 {
        assert!((grad.gradient(xt[k]) - y_dual.d[k]).abs() < 1e-9);
    }
    drop(guard);
    assert_eq!(ql_benches::SUITE_COUNT, 150);
    let row = ql_benches::benchmark_bauer_hamilton_robust_bond_premia_lou_yan_zhang_treasury_auction_concession_giesecke_incomplete_info_cdo_todorov_jump_variance_risk_premium_johannes_sundaresan_collateral_swap_basis_hirshleifer_residual_risk_futures_engel_short_long_run_real_fx_puzzle_broadie_detemple_multi_asset_american_max_daniel_mota_rottke_santos_hedged_factors_brunnermeier_pedersen_predatory_trading_bollerslev_li_todorov_continuous_jump_beta_garleanu_kogan_panageas_displacement_sdf(1);
    assert!(row.parity_ok && row.max_abs_diff < 1e-3);
}

#[test]
fn suite95_and_invariants() {
    use ql_ad::{Dual, Dual2, TapeScope};
    let x0 = [0.5_f64, 0.4, 0.3, 0.6];
    let x: [Dual<4>; 4] = [
        Dual::variable(x0[0], 0),
        Dual::variable(x0[1], 1),
        Dual::variable(x0[2], 2),
        Dual::variable(x0[3], 3),
    ];
    let y_dual = ql_benches::suite95_workloads(x);
    assert!(y_dual.val.is_finite());
    assert!(y_dual.d.iter().all(|v| v.abs() > 1e-9));
    let x2: [Dual2<4>; 4] = [
        Dual2::variable(x0[0], 0),
        Dual2::variable(x0[1], 1),
        Dual2::variable(x0[2], 2),
        Dual2::variable(x0[3], 3),
    ];
    let y_dual2 = ql_benches::suite95_workloads(x2);
    assert!((y_dual.val - y_dual2.val).abs() < 1e-12);
    for k in 0..4 {
        assert!((y_dual.d[k] - y_dual2.d1[k]).abs() < 1e-9);
    }
    let guard = TapeScope::guard();
    let xt = TapeScope::with_active(|t| {
        [
            t.variable(x0[0]),
            t.variable(x0[1]),
            t.variable(x0[2]),
            t.variable(x0[3]),
        ]
    });
    let yt = ql_benches::suite95_workloads(xt);
    let grad = TapeScope::gradient_from(yt);
    for k in 0..4 {
        assert!((grad.gradient(xt[k]) - y_dual.d[k]).abs() < 1e-9);
    }
    drop(guard);
    assert_eq!(ql_benches::SUITE_COUNT, 150);
    let row = ql_benches::benchmark_crump_eusepi_moench_survey_term_structure_chernov_dunn_longstaff_macro_prepayment_mbs_benzoni_collin_dufresne_goldstein_helwege_fragile_beliefs_buraschi_jackwerth_option_smile_spanning_biais_heider_hoerova_margin_incentive_xva_kogan_livdan_yaron_investment_constraint_oil_jorda_taylor_feer_conditioned_fx_carry_gobet_killed_diffusion_barrier_bias_balduzzi_lynch_predictability_transaction_cost_foster_hart_operational_no_bankruptcy_riskiness_kalnina_linton_endogenous_diurnal_noise_tsrv_belo_lin_bazdresch_labor_hiring_sdf(1);
    assert!(row.parity_ok && row.max_abs_diff < 1e-3);
}

#[test]
fn suite96_and_invariants() {
    use ql_ad::{Dual, Dual2, TapeScope};
    let x0 = [0.5_f64, 0.4, 0.3, 0.6];
    let x: [Dual<4>; 4] = [
        Dual::variable(x0[0], 0),
        Dual::variable(x0[1], 1),
        Dual::variable(x0[2], 2),
        Dual::variable(x0[3], 3),
    ];
    let y_dual = ql_benches::suite96_workloads(x);
    assert!(y_dual.val.is_finite());
    assert!(y_dual.d.iter().all(|v| v.abs() > 1e-9));
    let x2: [Dual2<4>; 4] = [
        Dual2::variable(x0[0], 0),
        Dual2::variable(x0[1], 1),
        Dual2::variable(x0[2], 2),
        Dual2::variable(x0[3], 3),
    ];
    let y_dual2 = ql_benches::suite96_workloads(x2);
    assert!((y_dual.val - y_dual2.val).abs() < 1e-12);
    for k in 0..4 {
        assert!((y_dual.d[k] - y_dual2.d1[k]).abs() < 1e-9);
    }
    let guard = TapeScope::guard();
    let xt = TapeScope::with_active(|t| {
        [
            t.variable(x0[0]),
            t.variable(x0[1]),
            t.variable(x0[2]),
            t.variable(x0[3]),
        ]
    });
    let yt = ql_benches::suite96_workloads(xt);
    let grad = TapeScope::gradient_from(yt);
    for k in 0..4 {
        assert!((grad.gradient(xt[k]) - y_dual.d[k]).abs() < 1e-9);
    }
    drop(guard);
    assert_eq!(ql_benches::SUITE_COUNT, 150);
    let row = ql_benches::benchmark_abrahams_adrian_crump_moench_yu_real_nominal_yield_stein_backdoor_equity_convertible_mortensen_correlated_affine_cdo_feunou_jahan_parvar_okou_downside_vrp_arora_gandhi_longstaff_dealer_cds_xva_ready_oil_demand_supply_futures_hassan_mano_multi_currency_forward_carry_windcliff_forsyth_vetzal_jump_cliquet_demiguel_martin_utrera_nogales_uppal_netting_foucault_hombert_rosu_news_speed_andersen_bollerslev_meddahi_rv_forecast_ai_croce_li_intangible_capital_sdf(1);
    assert!(row.parity_ok && row.max_abs_diff < 1e-3);
}

#[test]
fn suite97_and_invariants() {
    use ql_ad::{Dual, Dual2, TapeScope};
    let x0 = [0.5_f64, 0.4, 0.3, 0.6];
    let x: [Dual<4>; 4] = [
        Dual::variable(x0[0], 0),
        Dual::variable(x0[1], 1),
        Dual::variable(x0[2], 2),
        Dual::variable(x0[3], 3),
    ];
    let y_dual = ql_benches::suite97_workloads(x);
    assert!(y_dual.val.is_finite());
    assert!(y_dual.d.iter().all(|v| v.abs() > 1e-9));
    let x2: [Dual2<4>; 4] = [
        Dual2::variable(x0[0], 0),
        Dual2::variable(x0[1], 1),
        Dual2::variable(x0[2], 2),
        Dual2::variable(x0[3], 3),
    ];
    let y_dual2 = ql_benches::suite97_workloads(x2);
    assert!((y_dual.val - y_dual2.val).abs() < 1e-12);
    for k in 0..4 {
        assert!((y_dual.d[k] - y_dual2.d1[k]).abs() < 1e-9);
    }
    let guard = TapeScope::guard();
    let xt = TapeScope::with_active(|t| {
        [
            t.variable(x0[0]),
            t.variable(x0[1]),
            t.variable(x0[2]),
            t.variable(x0[3]),
        ]
    });
    let yt = ql_benches::suite97_workloads(xt);
    let grad = TapeScope::gradient_from(yt);
    for k in 0..4 {
        assert!((grad.gradient(xt[k]) - y_dual.d[k]).abs() < 1e-9);
    }
    drop(guard);
    assert_eq!(ql_benches::SUITE_COUNT, 150);
    let row = ql_benches::benchmark_bansal_shaliastovich_bond_uncertainty_kang_pflueger_corporate_inflation_oehmke_zawadowski_cds_anatomy_garleanu_pedersen_poteshman_demand_option_brigo_chourdakis_cds_vol_wwr_cva_gospodinov_ng_convenience_yield_inflation_lustig_stathopoulos_verdelhan_term_fx_carry_geman_yor_double_barrier_laplace_stambaugh_predictive_regression_allocation_natarajan_pachamanova_sim_asymmetric_var_ait_sahalia_fan_xiu_qmle_covariance_eisfeldt_papanikolaou_org_capital_sdf(1);
    assert!(row.parity_ok && row.max_abs_diff < 1e-3);
}

#[test]
fn suite98_and_invariants() {
    use ql_ad::{Dual, Dual2, TapeScope};
    let x0 = [0.5_f64, 0.4, 0.3, 0.6];
    let x: [Dual<4>; 4] = [
        Dual::variable(x0[0], 0),
        Dual::variable(x0[1], 1),
        Dual::variable(x0[2], 2),
        Dual::variable(x0[3], 3),
    ];
    let y_dual = ql_benches::suite98_workloads(x);
    assert!(y_dual.val.is_finite());
    assert!(y_dual.d.iter().all(|v| v.abs() > 1e-9));
    let x2: [Dual2<4>; 4] = [
        Dual2::variable(x0[0], 0),
        Dual2::variable(x0[1], 1),
        Dual2::variable(x0[2], 2),
        Dual2::variable(x0[3], 3),
    ];
    let y_dual2 = ql_benches::suite98_workloads(x2);
    assert!((y_dual.val - y_dual2.val).abs() < 1e-12);
    for k in 0..4 {
        assert!((y_dual.d[k] - y_dual2.d1[k]).abs() < 1e-9);
    }
    let guard = TapeScope::guard();
    let xt = TapeScope::with_active(|t| {
        [
            t.variable(x0[0]),
            t.variable(x0[1]),
            t.variable(x0[2]),
            t.variable(x0[3]),
        ]
    });
    let yt = ql_benches::suite98_workloads(xt);
    let grad = TapeScope::gradient_from(yt);
    for k in 0..4 {
        assert!((grad.gradient(xt[k]) - y_dual.d[k]).abs() < 1e-9);
    }
    drop(guard);
    assert_eq!(ql_benches::SUITE_COUNT, 150);
    let row = ql_benches::benchmark_boenkost_schmidt_xccy_basis_ammann_kind_wilde_convertible_andersen_sidenius_basu_recursive_cdo_bekaert_hoerova_vix_variance_premium_pallavicini_perini_brigo_funding_xva_geman_ohana_scarcity_volatility_evans_lyons_fx_order_flow_carr_ellis_gupta_static_barrier_asness_frazzini_pedersen_qmj_cont_kukanov_stoikov_obi_impact_todorov_tauchen_activity_signature_lin_palazzo_yang_capital_age_sdf(1);
    assert!(row.parity_ok && row.max_abs_diff < 1e-3);
}

#[test]
fn suite99_and_invariants() {
    use ql_ad::{Dual, Dual2, TapeScope};
    let x0 = [0.5_f64, 0.4, 0.3, 0.6];
    let x: [Dual<4>; 4] = [
        Dual::variable(x0[0], 0),
        Dual::variable(x0[1], 1),
        Dual::variable(x0[2], 2),
        Dual::variable(x0[3], 3),
    ];
    let y_dual = ql_benches::suite99_workloads(x);
    assert!(y_dual.val.is_finite());
    assert!(y_dual.d.iter().all(|v| v.abs() > 1e-9));
    let x2: [Dual2<4>; 4] = [
        Dual2::variable(x0[0], 0),
        Dual2::variable(x0[1], 1),
        Dual2::variable(x0[2], 2),
        Dual2::variable(x0[3], 3),
    ];
    let y_dual2 = ql_benches::suite99_workloads(x2);
    assert!((y_dual.val - y_dual2.val).abs() < 1e-12);
    for k in 0..4 {
        assert!((y_dual.d[k] - y_dual2.d1[k]).abs() < 1e-9);
    }
    let guard = TapeScope::guard();
    let xt = TapeScope::with_active(|t| {
        [
            t.variable(x0[0]),
            t.variable(x0[1]),
            t.variable(x0[2]),
            t.variable(x0[3]),
        ]
    });
    let yt = ql_benches::suite99_workloads(xt);
    let grad = TapeScope::gradient_from(yt);
    for k in 0..4 {
        assert!((grad.gradient(xt[k]) - y_dual.d[k]).abs() < 1e-9);
    }
    drop(guard);
    assert_eq!(ql_benches::SUITE_COUNT, 150);
    let row = ql_benches::benchmark_fontaine_garcia_bond_liquidity_kitsul_wright_inflation_density_hull_predescu_white_cds_rating_basis_cont_da_fonseca_implied_surface_fujii_takahashi_asymmetric_collateral_cva_bakshi_gao_rossi_commodity_factors_clarida_davis_pedersen_carry_regime_avellaneda_paras_uncertain_volatility_stambaugh_yuan_mispricing_factors_hendershott_jones_menkveld_algo_liquidity_jacod_todorov_bivariate_cojump_croce_kung_nguyen_schmid_fiscal_sdf(1);
    assert!(row.parity_ok && row.max_abs_diff < 1e-3);
}

#[test]
fn suite100_and_invariants() {
    use ql_ad::{Dual, Dual2, TapeScope};
    let x0 = [0.5_f64, 0.4, 0.3, 0.6];
    let x: [Dual<4>; 4] = [
        Dual::variable(x0[0], 0),
        Dual::variable(x0[1], 1),
        Dual::variable(x0[2], 2),
        Dual::variable(x0[3], 3),
    ];
    let y_dual = ql_benches::suite100_workloads(x);
    assert!(y_dual.val.is_finite());
    assert!(y_dual.d.iter().all(|v| v.abs() > 1e-9));
    let x2: [Dual2<4>; 4] = [
        Dual2::variable(x0[0], 0),
        Dual2::variable(x0[1], 1),
        Dual2::variable(x0[2], 2),
        Dual2::variable(x0[3], 3),
    ];
    let y_dual2 = ql_benches::suite100_workloads(x2);
    assert!((y_dual.val - y_dual2.val).abs() < 1e-12);
    for k in 0..4 {
        assert!((y_dual.d[k] - y_dual2.d1[k]).abs() < 1e-9);
    }
    let guard = TapeScope::guard();
    let xt = TapeScope::with_active(|t| {
        [
            t.variable(x0[0]),
            t.variable(x0[1]),
            t.variable(x0[2]),
            t.variable(x0[3]),
        ]
    });
    let yt = ql_benches::suite100_workloads(xt);
    let grad = TapeScope::gradient_from(yt);
    for k in 0..4 {
        assert!((grad.gradient(xt[k]) - y_dual.d[k]).abs() < 1e-9);
    }
    drop(guard);
    assert_eq!(ql_benches::SUITE_COUNT, 150);
    let row = ql_benches::benchmark_hu_pan_wang_treasury_noise_he_milbradt_endogenous_bond_liquidity_cousin_laurent_local_intensity_cdo_gatheral_jaisson_rosenbaum_rough_vol_el_karoui_peng_quenez_bsde_xva_geman_nguyen_soybean_scarcity_bakshi_panayotov_carry_predictability_vecer_tradable_account_asian_clarke_de_silva_thorley_min_variance_brogaard_hendershott_riordan_hft_discovery_christensen_podolskij_vetter_preaveraged_cov_kuehn_simutin_wang_labor_capm_sdf(1);
    assert!(row.parity_ok && row.max_abs_diff < 1e-3);
}

#[test]
fn suite101_and_invariants() {
    use ql_ad::{Dual, Dual2, TapeScope};
    let x0 = [0.5_f64, 0.4, 0.3, 0.6];
    let x: [Dual<4>; 4] = [
        Dual::variable(x0[0], 0),
        Dual::variable(x0[1], 1),
        Dual::variable(x0[2], 2),
        Dual::variable(x0[3], 3),
    ];
    let y_dual = ql_benches::suite101_workloads(x);
    assert!(y_dual.val.is_finite());
    assert!(y_dual.d.iter().all(|v| v.abs() > 1e-9));
    let x2: [Dual2<4>; 4] = [
        Dual2::variable(x0[0], 0),
        Dual2::variable(x0[1], 1),
        Dual2::variable(x0[2], 2),
        Dual2::variable(x0[3], 3),
    ];
    let y_dual2 = ql_benches::suite101_workloads(x2);
    assert!((y_dual.val - y_dual2.val).abs() < 1e-12);
    for k in 0..4 {
        assert!((y_dual.d[k] - y_dual2.d1[k]).abs() < 1e-9);
    }
    let guard = TapeScope::guard();
    let xt = TapeScope::with_active(|t| {
        [
            t.variable(x0[0]),
            t.variable(x0[1]),
            t.variable(x0[2]),
            t.variable(x0[3]),
        ]
    });
    let yt = ql_benches::suite101_workloads(xt);
    let grad = TapeScope::gradient_from(yt);
    for k in 0..4 {
        assert!((grad.gradient(xt[k]) - y_dual.d[k]).abs() < 1e-9);
    }
    drop(guard);
    assert_eq!(ql_benches::SUITE_COUNT, 150);
    let row = ql_benches::benchmark_hordahl_tristani_vestin_macro_yield_schwartz_torous_proportional_hazards_mbs_duffie_pedersen_singleton_sovereign_spread_dumas_fleming_whaley_implied_vol_function_cesari_aquilina_filipovic_american_cva_sorensen_seasonal_agricultural_futures_della_corte_riddiough_sarno_global_imbalance_fx_boyle_lau_binomial_barrier_alignment_pastor_dogmatic_prior_allocation_goh_sim_distributionally_robust_risk_ait_sahalia_mancini_tsrv_forecast_gomes_kogan_yogo_durable_output_sdf(1);
    assert!(row.parity_ok && row.max_abs_diff < 1e-3);
}

#[test]
fn suite102_and_invariants() {
    use ql_ad::{Dual, Dual2, TapeScope};
    let x0 = [0.5_f64, 0.4, 0.3, 0.6];
    let x: [Dual<4>; 4] = [
        Dual::variable(x0[0], 0),
        Dual::variable(x0[1], 1),
        Dual::variable(x0[2], 2),
        Dual::variable(x0[3], 3),
    ];
    let y_dual = ql_benches::suite102_workloads(x);
    assert!(y_dual.val.is_finite());
    assert!(y_dual.d.iter().all(|v| v.abs() > 1e-9));
    let x2: [Dual2<4>; 4] = [
        Dual2::variable(x0[0], 0),
        Dual2::variable(x0[1], 1),
        Dual2::variable(x0[2], 2),
        Dual2::variable(x0[3], 3),
    ];
    let y_dual2 = ql_benches::suite102_workloads(x2);
    assert!((y_dual.val - y_dual2.val).abs() < 1e-12);
    for k in 0..4 {
        assert!((y_dual.d[k] - y_dual2.d1[k]).abs() < 1e-9);
    }
    let guard = TapeScope::guard();
    let xt = TapeScope::with_active(|t| {
        [
            t.variable(x0[0]),
            t.variable(x0[1]),
            t.variable(x0[2]),
            t.variable(x0[3]),
        ]
    });
    let yt = ql_benches::suite102_workloads(xt);
    let grad = TapeScope::gradient_from(yt);
    for k in 0..4 {
        assert!((grad.gradient(xt[k]) - y_dual.d[k]).abs() < 1e-9);
    }
    drop(guard);
    assert_eq!(ql_benches::SUITE_COUNT, 150);
    let row = ql_benches::benchmark_filipovic_trolle_interbank_risk_korkeamaki_moore_convertible_call_kalemanova_schmid_werner_nig_cdo_egloff_leippold_wu_varswap_term_cherubini_contingent_cds_cva_fama_french_commodity_storage_basis_colacito_riddiough_sarno_business_cycle_fx_howison_steinberg_matched_asymptotic_barrier_hou_xue_zhang_q_factor_foucault_kadan_kandel_lob_resiliency_corsi_reno_persistent_leverage_har_belo_lin_vitorino_brand_capital_sdf(1);
    assert!(row.parity_ok && row.max_abs_diff < 1e-3);
}

#[test]
fn suite103_and_invariants() {
    use ql_ad::{Dual, Dual2, TapeScope};
    let x0 = [0.5_f64, 0.4, 0.3, 0.6];
    let x: [Dual<4>; 4] = [
        Dual::variable(x0[0], 0),
        Dual::variable(x0[1], 1),
        Dual::variable(x0[2], 2),
        Dual::variable(x0[3], 3),
    ];
    let y_dual = ql_benches::suite103_workloads(x);
    assert!(y_dual.val.is_finite());
    assert!(y_dual.d.iter().all(|v| v.abs() > 1e-9));
    let x2: [Dual2<4>; 4] = [
        Dual2::variable(x0[0], 0),
        Dual2::variable(x0[1], 1),
        Dual2::variable(x0[2], 2),
        Dual2::variable(x0[3], 3),
    ];
    let y_dual2 = ql_benches::suite103_workloads(x2);
    assert!((y_dual.val - y_dual2.val).abs() < 1e-12);
    for k in 0..4 {
        assert!((y_dual.d[k] - y_dual2.d1[k]).abs() < 1e-9);
    }
    let guard = TapeScope::guard();
    let xt = TapeScope::with_active(|t| {
        [
            t.variable(x0[0]),
            t.variable(x0[1]),
            t.variable(x0[2]),
            t.variable(x0[3]),
        ]
    });
    let yt = ql_benches::suite103_workloads(xt);
    let grad = TapeScope::gradient_from(yt);
    for k in 0..4 {
        assert!((grad.gradient(xt[k]) - y_dual.d[k]).abs() < 1e-9);
    }
    drop(guard);
    assert_eq!(ql_benches::SUITE_COUNT, 150);
    let h = 1e-5_f64;
    for k in 0..4 {
        let mut xp = x0;
        let mut xm = x0;
        xp[k] += h;
        xm[k] -= h;
        let fd =
            (ql_benches::suite103_workloads(xp) - ql_benches::suite103_workloads(xm)) / (2.0 * h);
        assert!((fd - y_dual.d[k]).abs() < 1e-5);
    }
    let row = ql_benches::benchmark_diebold_rudebusch_aruoba_macro_yield_kau_keenan_muller_epperson_mortgage_augustin_sovereign_cds_slope_foresi_wu_crashophobia_smirk_rosen_saunders_copula_wwr_cva_casassus_liu_tang_commodity_network_mancini_ranaldo_wrampelmeyer_fx_liquidity_kruse_noegel_forward_heston_cliquet_brodie_daubechies_de_mol_sparse_markowitz_zymler_kuhn_rustem_worst_case_var_boudt_croux_laurent_outlyingness_cov_garlappi_song_capital_utilization_sdf(1);
    assert!(row.parity_ok && row.max_abs_diff < 1e-5);
}

#[test]
fn suite104_and_invariants() {
    use ql_ad::{Dual, Dual2, TapeScope};
    let x0 = [0.5_f64, 0.4, 0.3, 0.6];
    let x: [Dual<4>; 4] = [
        Dual::variable(x0[0], 0),
        Dual::variable(x0[1], 1),
        Dual::variable(x0[2], 2),
        Dual::variable(x0[3], 3),
    ];
    let y_dual = ql_benches::suite104_workloads(x);
    assert!(y_dual.val.is_finite());
    assert!(y_dual.d.iter().all(|v| v.abs() > 1e-9));
    let x2: [Dual2<4>; 4] = [
        Dual2::variable(x0[0], 0),
        Dual2::variable(x0[1], 1),
        Dual2::variable(x0[2], 2),
        Dual2::variable(x0[3], 3),
    ];
    let y_dual2 = ql_benches::suite104_workloads(x2);
    assert!((y_dual.val - y_dual2.val).abs() < 1e-12);
    for k in 0..4 {
        assert!((y_dual.d[k] - y_dual2.d1[k]).abs() < 1e-9);
    }
    let guard = TapeScope::guard();
    let xt = TapeScope::with_active(|t| {
        [
            t.variable(x0[0]),
            t.variable(x0[1]),
            t.variable(x0[2]),
            t.variable(x0[3]),
        ]
    });
    let yt = ql_benches::suite104_workloads(xt);
    let grad = TapeScope::gradient_from(yt);
    for k in 0..4 {
        assert!((grad.gradient(xt[k]) - y_dual.d[k]).abs() < 1e-9);
    }
    drop(guard);
    let h = 1e-5_f64;
    for k in 0..4 {
        let mut xp = x0;
        let mut xm = x0;
        xp[k] += h;
        xm[k] -= h;
        let fd =
            (ql_benches::suite104_workloads(xp) - ql_benches::suite104_workloads(xm)) / (2.0 * h);
        assert!((fd - y_dual.d[k]).abs() < 1e-5);
    }
    assert_eq!(ql_benches::SUITE_COUNT, 150);
    let row = ql_benches::benchmark_schrimpf_sushko_rfr_credit_spread_acharya_carpenter_hostile_call_bond_burtschell_gregory_laurent_random_recovery_cdo_filipovic_gourier_mancini_quadratic_varswap_kenyon_stamm_double_collateral_xva_chiarella_kang_nikitopoulos_hump_oil_vol_ranaldo_soderlind_safe_haven_fx_sepp_double_exponential_jump_barrier_novy_marx_gross_profitability_rosu_dynamic_waiting_cost_lob_mancini_reno_threshold_jump_drift_kogan_papanikolaou_seru_stoffman_patent_sdf(1);
    assert!(row.parity_ok && row.max_abs_diff < 1e-5);
}

#[test]
fn suite105_and_invariants() {
    use ql_ad::{Dual, Dual2, TapeScope};
    let x0 = [0.5_f64, 0.4, 0.3, 0.6];
    let x: [Dual<4>; 4] = [
        Dual::variable(x0[0], 0),
        Dual::variable(x0[1], 1),
        Dual::variable(x0[2], 2),
        Dual::variable(x0[3], 3),
    ];
    let y_dual = ql_benches::suite105_workloads(x);
    assert!(y_dual.val.is_finite());
    assert!(y_dual.d.iter().all(|v| v.abs() > 1e-9));
    let x2: [Dual2<4>; 4] = [
        Dual2::variable(x0[0], 0),
        Dual2::variable(x0[1], 1),
        Dual2::variable(x0[2], 2),
        Dual2::variable(x0[3], 3),
    ];
    let y_dual2 = ql_benches::suite105_workloads(x2);
    assert!((y_dual.val - y_dual2.val).abs() < 1e-12);
    for k in 0..4 {
        assert!((y_dual.d[k] - y_dual2.d1[k]).abs() < 1e-9);
    }
    let guard = TapeScope::guard();
    let xt = TapeScope::with_active(|t| {
        [
            t.variable(x0[0]),
            t.variable(x0[1]),
            t.variable(x0[2]),
            t.variable(x0[3]),
        ]
    });
    let yt = ql_benches::suite105_workloads(xt);
    let grad = TapeScope::gradient_from(yt);
    for k in 0..4 {
        assert!((grad.gradient(xt[k]) - y_dual.d[k]).abs() < 1e-9);
    }
    drop(guard);
    let h = 1e-5_f64;
    for k in 0..4 {
        let mut xp = x0;
        let mut xm = x0;
        xp[k] += h;
        xm[k] -= h;
        let fd =
            (ql_benches::suite105_workloads(xp) - ql_benches::suite105_workloads(xm)) / (2.0 * h);
        assert!((fd - y_dual.d[k]).abs() < 1e-5);
    }
    assert_eq!(ql_benches::SUITE_COUNT, 150);
    let row = ql_benches::benchmark_joslin_le_singleton_macro_canonical_yield_downing_stanton_wallace_two_factor_mbs_junge_trolle_cds_liquidity_beta_carr_wu_near_term_implied_vol_brigo_liu_pallavicini_sloth_funding_bsde_carmona_coulon_structural_electricity_stack_menkhoff_sarno_schmeling_schrimpf_fx_momentum_bergomi_forward_skew_cliquet_frahm_memmel_dominating_min_variance_embrechts_puccetti_ruschendorf_rearrangement_var_hautsch_kyj_oomen_regularized_cov_kung_schmid_endogenous_rd_lrr_sdf(1);
    assert!(row.parity_ok && row.max_abs_diff < 1e-5);
}

#[test]
fn suite106_and_invariants() {
    use ql_ad::{Dual, Dual2, TapeScope};
    let x0 = [0.5_f64, 0.4, 0.3, 0.6];
    let x: [Dual<4>; 4] = [
        Dual::variable(x0[0], 0),
        Dual::variable(x0[1], 1),
        Dual::variable(x0[2], 2),
        Dual::variable(x0[3], 3),
    ];
    let y_dual = ql_benches::suite106_workloads(x);
    assert!(y_dual.val.is_finite());
    assert!(y_dual.d.iter().all(|v| v.abs() > 1e-9));
    let x2: [Dual2<4>; 4] = [
        Dual2::variable(x0[0], 0),
        Dual2::variable(x0[1], 1),
        Dual2::variable(x0[2], 2),
        Dual2::variable(x0[3], 3),
    ];
    let y_dual2 = ql_benches::suite106_workloads(x2);
    assert!((y_dual.val - y_dual2.val).abs() < 1e-12);
    for k in 0..4 {
        assert!((y_dual.d[k] - y_dual2.d1[k]).abs() < 1e-9);
    }
    let guard = TapeScope::guard();
    let xt = TapeScope::with_active(|t| {
        [
            t.variable(x0[0]),
            t.variable(x0[1]),
            t.variable(x0[2]),
            t.variable(x0[3]),
        ]
    });
    let yt = ql_benches::suite106_workloads(xt);
    let grad = TapeScope::gradient_from(yt);
    for k in 0..4 {
        assert!((grad.gradient(xt[k]) - y_dual.d[k]).abs() < 1e-9);
    }
    drop(guard);
    let h = 1e-5_f64;
    for k in 0..4 {
        let mut xp = x0;
        let mut xm = x0;
        xp[k] += h;
        xm[k] -= h;
        let fd =
            (ql_benches::suite106_workloads(xp) - ql_benches::suite106_workloads(xm)) / (2.0 * h);
        assert!((fd - y_dual.d[k]).abs() < 1e-5);
    }
    assert_eq!(ql_benches::SUITE_COUNT, 150);
    let row = ql_benches::benchmark_corradin_maddaloni_special_repo_scarcity_brennan_kraus_volatility_signaling_convertible_cousin_jeanblanc_laurent_markovian_contagion_cdo_kallsen_muhle_karbe_voss_affine_variance_option_morini_prampolini_risky_funding_dva_liquidity_bessembinder_chan_macro_hedging_futures_premium_itskhoki_mukhin_financial_shock_fx_disconnect_gobet_menozzi_stopped_diffusion_boundary_shift_daniel_hirshleifer_sun_behavioral_pead_fin_factors_goettler_parlour_rajan_dynamic_limit_order_market_fan_liao_mincheva_poet_threshold_factor_cov_lustig_van_nieuwerburgh_housing_collateral_sdf(1);
    assert!(row.parity_ok && row.max_abs_diff < 1e-5);
}

#[test]
fn suite107_and_invariants() {
    use ql_ad::{Dual, Dual2, TapeScope};
    let x0 = [0.5_f64, 0.4, 0.3, 0.6];
    let x: [Dual<4>; 4] = [
        Dual::variable(x0[0], 0),
        Dual::variable(x0[1], 1),
        Dual::variable(x0[2], 2),
        Dual::variable(x0[3], 3),
    ];
    let y_dual = ql_benches::suite107_workloads(x);
    assert!(y_dual.val.is_finite());
    assert!(y_dual.d.iter().all(|v| v.abs() > 1e-9));
    let x2: [Dual2<4>; 4] = [
        Dual2::variable(x0[0], 0),
        Dual2::variable(x0[1], 1),
        Dual2::variable(x0[2], 2),
        Dual2::variable(x0[3], 3),
    ];
    let y_dual2 = ql_benches::suite107_workloads(x2);
    assert!((y_dual.val - y_dual2.val).abs() < 1e-12);
    for k in 0..4 {
        assert!((y_dual.d[k] - y_dual2.d1[k]).abs() < 1e-9);
    }
    let guard = TapeScope::guard();
    let xt = TapeScope::with_active(|t| {
        [
            t.variable(x0[0]),
            t.variable(x0[1]),
            t.variable(x0[2]),
            t.variable(x0[3]),
        ]
    });
    let yt = ql_benches::suite107_workloads(xt);
    let grad = TapeScope::gradient_from(yt);
    for k in 0..4 {
        assert!((grad.gradient(xt[k]) - y_dual.d[k]).abs() < 1e-9);
    }
    drop(guard);
    let h = 1e-5_f64;
    for k in 0..4 {
        let mut xp = x0;
        let mut xm = x0;
        xp[k] += h;
        xm[k] -= h;
        let fd =
            (ql_benches::suite107_workloads(xp) - ql_benches::suite107_workloads(xm)) / (2.0 * h);
        assert!((fd - y_dual.d[k]).abs() < 1e-5);
    }
    assert_eq!(ql_benches::SUITE_COUNT, 150);
    let row = ql_benches::benchmark_rudebusch_wu_macro_taylor_yield_curve_duarte_mortgage_convexity_hedging_vol_berndt_douglas_duffie_ferguson_cds_risk_premium_alos_leon_vives_short_time_mallavin_skew_duffie_huang_asymmetric_defaultable_swap_benth_kallsen_meyer_brandis_non_gaussian_ou_electricity_maggiori_neiman_schreger_currency_capital_allocation_di_graziano_rogers_markov_modulated_cliquet_chopra_ziemba_mean_variance_estimation_sensitivity_basak_shapiro_var_risk_management_horizon_christensen_kinnebrock_podolskij_pre_averaging_cov_gourio_time_varying_disaster_business_cycle_sdf(1);
    assert!(row.parity_ok && row.max_abs_diff < 1e-5);
}

#[test]
fn suite108_and_invariants() {
    use ql_ad::{Dual, Dual2, TapeScope};
    let x0 = [0.5_f64, 0.4, 0.3, 0.6];
    let x: [Dual<4>; 4] = [
        Dual::variable(x0[0], 0),
        Dual::variable(x0[1], 1),
        Dual::variable(x0[2], 2),
        Dual::variable(x0[3], 3),
    ];
    let y_dual = ql_benches::suite108_workloads(x);
    assert!(y_dual.val.is_finite());
    assert!(y_dual.d.iter().all(|v| v.abs() > 1e-9));
    let x2: [Dual2<4>; 4] = [
        Dual2::variable(x0[0], 0),
        Dual2::variable(x0[1], 1),
        Dual2::variable(x0[2], 2),
        Dual2::variable(x0[3], 3),
    ];
    let y_dual2 = ql_benches::suite108_workloads(x2);
    assert!((y_dual.val - y_dual2.val).abs() < 1e-12);
    for k in 0..4 {
        assert!((y_dual.d[k] - y_dual2.d1[k]).abs() < 1e-9);
    }
    let guard = TapeScope::guard();
    let xt = TapeScope::with_active(|t| {
        [
            t.variable(x0[0]),
            t.variable(x0[1]),
            t.variable(x0[2]),
            t.variable(x0[3]),
        ]
    });
    let yt = ql_benches::suite108_workloads(xt);
    let grad = TapeScope::gradient_from(yt);
    for k in 0..4 {
        assert!((grad.gradient(xt[k]) - y_dual.d[k]).abs() < 1e-9);
    }
    drop(guard);
    let h = 1e-5_f64;
    for k in 0..4 {
        let mut xp = x0;
        let mut xm = x0;
        xp[k] += h;
        xm[k] -= h;
        let fd =
            (ql_benches::suite108_workloads(xp) - ql_benches::suite108_workloads(xm)) / (2.0 * h);
        assert!((fd - y_dual.d[k]).abs() < 1e-5);
    }
    assert_eq!(ql_benches::SUITE_COUNT, 150);
    let row = ql_benches::benchmark_eisenschmidt_tapking_interbank_liquidity_basis_king_mauer_callable_bond_refunding_efficiency_duffie_eckner_horel_saita_frailty_correlated_default_cont_kokholm_spot_variance_levy_varswap_dumitrescu_quenez_sulem_defaultable_game_bsde_xva_lucia_schwartz_seasonal_nordic_power_futures_du_im_schreger_us_treasury_cip_convenience_roberts_shortland_time_dependent_hazard_barrier_chordia_roll_subrahmanyam_liquidity_commonality_handa_schwartz_limit_order_compensating_spread_podolskij_ziggel_truncated_power_jump_test_gomes_jermann_schmid_sticky_nominal_debt_leverage_sdf(1);
    assert!(row.parity_ok && row.max_abs_diff < 1e-5);
}

#[test]
fn suite109_and_invariants() {
    use ql_ad::{Dual, Dual2, TapeScope};
    let x0 = [0.5_f64, 0.4, 0.3, 0.6];
    let x: [Dual<4>; 4] = [
        Dual::variable(x0[0], 0),
        Dual::variable(x0[1], 1),
        Dual::variable(x0[2], 2),
        Dual::variable(x0[3], 3),
    ];
    let y_dual = ql_benches::suite109_workloads(x);
    assert!(y_dual.val.is_finite());
    assert!(y_dual.d.iter().all(|v| v.abs() > 1e-9));
    let x2: [Dual2<4>; 4] = [
        Dual2::variable(x0[0], 0),
        Dual2::variable(x0[1], 1),
        Dual2::variable(x0[2], 2),
        Dual2::variable(x0[3], 3),
    ];
    let y_dual2 = ql_benches::suite109_workloads(x2);
    assert!((y_dual.val - y_dual2.val).abs() < 1e-12);
    for k in 0..4 {
        assert!((y_dual.d[k] - y_dual2.d1[k]).abs() < 1e-9);
    }
    let guard = TapeScope::guard();
    let xt = TapeScope::with_active(|t| {
        [
            t.variable(x0[0]),
            t.variable(x0[1]),
            t.variable(x0[2]),
            t.variable(x0[3]),
        ]
    });
    let yt = ql_benches::suite109_workloads(xt);
    let grad = TapeScope::gradient_from(yt);
    for k in 0..4 {
        assert!((grad.gradient(xt[k]) - y_dual.d[k]).abs() < 1e-9);
    }
    drop(guard);
    let h = 1e-5_f64;
    for k in 0..4 {
        let mut xp = x0;
        let mut xm = x0;
        xp[k] += h;
        xm[k] -= h;
        let fd =
            (ql_benches::suite109_workloads(xp) - ql_benches::suite109_workloads(xm)) / (2.0 * h);
        assert!((fd - y_dual.d[k]).abs() < 1e-5);
    }
    assert_eq!(ql_benches::SUITE_COUNT, 150);
    let row = ql_benches::benchmark_chernov_mueller_hidden_survey_inflation_yield_boudoukh_whitelaw_richardson_stanton_mbs_pricing_blanco_brennan_marsh_cds_price_discovery_deuschel_friz_jacquier_violante_tail_smile_armenti_crepey_ccp_default_fund_mva_kva_aid_campi_nguyen_touzi_structural_electricity_bacchetta_van_wincoop_infrequent_fx_portfolio_cariboni_schoutens_levy_napoleon_cliquet_mackinlay_pastor_missing_factor_portfolio_cuoco_he_issaenko_dynamic_var_limit_bollerslev_todorov_li_systemic_jump_tail_beta_favilukis_lin_sticky_wage_operating_leverage_sdf(1);
    assert!(row.parity_ok && row.max_abs_diff < 1e-5);
}

#[test]
fn suite110_and_invariants() {
    use ql_ad::{Dual, Dual2, TapeScope};
    let x0 = [0.5_f64, 0.4, 0.3, 0.6];
    let x: [Dual<4>; 4] = [
        Dual::variable(x0[0], 0),
        Dual::variable(x0[1], 1),
        Dual::variable(x0[2], 2),
        Dual::variable(x0[3], 3),
    ];
    let y_dual = ql_benches::suite110_workloads(x);
    assert!(y_dual.val.is_finite());
    assert!(y_dual.d.iter().all(|v| v.abs() > 1e-9));
    let x2: [Dual2<4>; 4] = [
        Dual2::variable(x0[0], 0),
        Dual2::variable(x0[1], 1),
        Dual2::variable(x0[2], 2),
        Dual2::variable(x0[3], 3),
    ];
    let y_dual2 = ql_benches::suite110_workloads(x2);
    assert!((y_dual.val - y_dual2.val).abs() < 1e-12);
    for k in 0..4 {
        assert!((y_dual.d[k] - y_dual2.d1[k]).abs() < 1e-9);
    }
    let guard = TapeScope::guard();
    let xt = TapeScope::with_active(|t| {
        [
            t.variable(x0[0]),
            t.variable(x0[1]),
            t.variable(x0[2]),
            t.variable(x0[3]),
        ]
    });
    let yt = ql_benches::suite110_workloads(xt);
    let grad = TapeScope::gradient_from(yt);
    for k in 0..4 {
        assert!((grad.gradient(xt[k]) - y_dual.d[k]).abs() < 1e-9);
    }
    drop(guard);
    let h = 1e-5_f64;
    for k in 0..4 {
        let mut xp = x0;
        let mut xm = x0;
        xp[k] += h;
        xm[k] -= h;
        let fd =
            (ql_benches::suite110_workloads(xp) - ql_benches::suite110_workloads(xm)) / (2.0 * h);
        assert!((fd - y_dual.d[k]).abs() < 1e-5);
    }
    assert_eq!(ql_benches::SUITE_COUNT, 150);
    let row = ql_benches::benchmark_taylor_williams_black_swan_libor_ois_basis_constantinides_warrant_convertible_dilution_brigo_pallavicini_torresetti_gpl_cdo_javaheri_wilmott_haug_garch_volswap_convexity_albanese_andersen_fva_shareholder_wealth_transfer_de_roon_nijman_veld_cross_hedging_futures_premium_andersen_bollerslev_diebold_vega_macro_fx_jump_ritchken_stretched_trinomial_barrier_novy_marx_velikov_anomaly_turnover_shrinkage_bouchaud_gefen_potters_wyart_propagator_impact_andersen_bollerslev_huang_continuous_jump_har_jermann_habit_capital_adjustment_cost_sdf(1);
    assert!(row.parity_ok && row.max_abs_diff < 1e-5);
}

#[test]
fn suite111_and_invariants() {
    use ql_ad::{Dual, Dual2, TapeScope};
    let x0 = [0.5_f64, 0.4, 0.3, 0.6];
    let x: [Dual<4>; 4] = [
        Dual::variable(x0[0], 0),
        Dual::variable(x0[1], 1),
        Dual::variable(x0[2], 2),
        Dual::variable(x0[3], 3),
    ];
    let y_dual = ql_benches::suite111_workloads(x);
    assert!(y_dual.val.is_finite());
    assert!(y_dual.d.iter().all(|v| v.abs() > 1e-9));
    let x2: [Dual2<4>; 4] = [
        Dual2::variable(x0[0], 0),
        Dual2::variable(x0[1], 1),
        Dual2::variable(x0[2], 2),
        Dual2::variable(x0[3], 3),
    ];
    let y_dual2 = ql_benches::suite111_workloads(x2);
    assert!((y_dual.val - y_dual2.val).abs() < 1e-12);
    for k in 0..4 {
        assert!((y_dual.d[k] - y_dual2.d1[k]).abs() < 1e-9);
    }
    let guard = TapeScope::guard();
    let xt = TapeScope::with_active(|t| {
        [
            t.variable(x0[0]),
            t.variable(x0[1]),
            t.variable(x0[2]),
            t.variable(x0[3]),
        ]
    });
    let yt = ql_benches::suite111_workloads(xt);
    let grad = TapeScope::gradient_from(yt);
    for k in 0..4 {
        assert!((grad.gradient(xt[k]) - y_dual.d[k]).abs() < 1e-9);
    }
    drop(guard);
    let h = 1e-5_f64;
    for k in 0..4 {
        let mut xp = x0;
        let mut xm = x0;
        xp[k] += h;
        xm[k] -= h;
        let fd =
            (ql_benches::suite111_workloads(xp) - ql_benches::suite111_workloads(xm)) / (2.0 * h);
        assert!((fd - y_dual.d[k]).abs() < 1e-5);
    }
    assert_eq!(ql_benches::SUITE_COUNT, 150);
    let row = ql_benches::benchmark_mcandrews_sarkar_wang_taf_interbank_basis_dunn_spatt_due_on_sale_prepayment_penalty_ericsson_reneby_barrier_corporate_security_friz_gerhold_gulisashvili_sturm_refined_wing_smile_bielecki_cialenco_iyigunler_collateralized_cds_wwr_pilipovic_two_factor_energy_forward_lustig_verdelhan_consumption_currency_carry_boyle_tian_equity_indexed_annuity_cliquet_frost_savarino_empirical_bayes_portfolio_hollifield_miller_sandas_limit_order_tradeoff_mancini_gobbi_threshold_cojump_covariation_tallarini_risk_sensitive_rbc_sdf(1);
    assert!(row.parity_ok && row.max_abs_diff < 1e-5);
}

#[test]
fn suite112_and_invariants() {
    use ql_ad::{Dual, Dual2, TapeScope};
    let x0 = [0.5_f64, 0.4, 0.3, 0.6];
    let x: [Dual<4>; 4] = [
        Dual::variable(x0[0], 0),
        Dual::variable(x0[1], 1),
        Dual::variable(x0[2], 2),
        Dual::variable(x0[3], 3),
    ];
    let y_dual = ql_benches::suite112_workloads(x);
    assert!(y_dual.val.is_finite());
    assert!(y_dual.d.iter().all(|v| v.abs() > 1e-9));
    let x2: [Dual2<4>; 4] = [
        Dual2::variable(x0[0], 0),
        Dual2::variable(x0[1], 1),
        Dual2::variable(x0[2], 2),
        Dual2::variable(x0[3], 3),
    ];
    let y_dual2 = ql_benches::suite112_workloads(x2);
    assert!((y_dual.val - y_dual2.val).abs() < 1e-12);
    for k in 0..4 {
        assert!((y_dual.d[k] - y_dual2.d1[k]).abs() < 1e-9);
    }
    let guard = TapeScope::guard();
    let xt = TapeScope::with_active(|t| {
        [
            t.variable(x0[0]),
            t.variable(x0[1]),
            t.variable(x0[2]),
            t.variable(x0[3]),
        ]
    });
    let yt = ql_benches::suite112_workloads(xt);
    let grad = TapeScope::gradient_from(yt);
    for k in 0..4 {
        assert!((grad.gradient(xt[k]) - y_dual.d[k]).abs() < 1e-9);
    }
    drop(guard);
    let h = 1e-5_f64;
    for k in 0..4 {
        let mut xp = x0;
        let mut xm = x0;
        xp[k] += h;
        xm[k] -= h;
        let fd =
            (ql_benches::suite112_workloads(xp) - ql_benches::suite112_workloads(xm)) / (2.0 * h);
        assert!((fd - y_dual.d[k]).abs() < 1e-5);
    }
    assert_eq!(ql_benches::SUITE_COUNT, 150);
    let row = ql_benches::benchmark_campbell_sunderam_viceira_nominal_bond_hedge_leland_agency_cost_risk_management_debt_buhler_trapp_bond_cds_liquidity_basis_sepp_svjj_realized_variance_option_gregory_german_close_out_convention_xva_cartea_figueroa_mean_reverting_jump_electricity_gourinchas_rey_external_valuation_fx_shepp_maximum_location_joint_density_claim_acerbi_szekely_expected_shortfall_backtest_biais_hillion_spatt_diagonal_order_flow_veraart_jump_quadratic_variation_inference_routledge_zin_generalized_disappointment_sdf(1);
    assert!(row.parity_ok && row.max_abs_diff < 1e-5);
}

#[test]
fn suite113_and_invariants() {
    use ql_ad::{Dual, Dual2, TapeScope};
    let x0 = [0.5_f64, 0.4, 0.3, 0.6];
    let x: [Dual<4>; 4] = [
        Dual::variable(x0[0], 0),
        Dual::variable(x0[1], 1),
        Dual::variable(x0[2], 2),
        Dual::variable(x0[3], 3),
    ];
    let y_dual = ql_benches::suite113_workloads(x);
    assert!(y_dual.val.is_finite());
    assert!(y_dual.d.iter().all(|v| v.abs() > 1e-9));
    let x2: [Dual2<4>; 4] = [
        Dual2::variable(x0[0], 0),
        Dual2::variable(x0[1], 1),
        Dual2::variable(x0[2], 2),
        Dual2::variable(x0[3], 3),
    ];
    let y_dual2 = ql_benches::suite113_workloads(x2);
    assert!((y_dual.val - y_dual2.val).abs() < 1e-12);
    for k in 0..4 {
        assert!((y_dual.d[k] - y_dual2.d1[k]).abs() < 1e-9);
    }
    let guard = TapeScope::guard();
    let xt = TapeScope::with_active(|t| {
        [
            t.variable(x0[0]),
            t.variable(x0[1]),
            t.variable(x0[2]),
            t.variable(x0[3]),
        ]
    });
    let yt = ql_benches::suite113_workloads(xt);
    let grad = TapeScope::gradient_from(yt);
    for k in 0..4 {
        assert!((grad.gradient(xt[k]) - y_dual.d[k]).abs() < 1e-9);
    }
    drop(guard);
    let h = 1e-5_f64;
    for k in 0..4 {
        let mut xp = x0;
        let mut xm = x0;
        xp[k] += h;
        xm[k] -= h;
        let fd =
            (ql_benches::suite113_workloads(xp) - ql_benches::suite113_workloads(xm)) / (2.0 * h);
        assert!((fd - y_dual.d[k]).abs() < 1e-5);
    }
    assert_eq!(ql_benches::SUITE_COUNT, 150);
    let row = ql_benches::benchmark_gyntelberg_wooldridge_trimmed_interbank_fixing_lewis_convertible_forcing_call_dilution_okane_livesey_base_correlation_tranche_benaim_friz_regular_variation_smile_wing_fujii_takahashi_multi_currency_collateral_choice_cortazar_naranjo_multifactor_oil_futures_sarno_schneider_wagner_affine_fx_risk_premium_boyle_kolkiewicz_tan_segregated_fund_reset_kandel_stambaugh_bayesian_predictive_allocation_seppi_strategic_specialist_limit_order_book_bollerslev_law_tauchen_diversification_cojump_piazzesi_schneider_tuzel_housing_composition_sdf(1);
    assert!(row.parity_ok && row.max_abs_diff < 1e-5);
}

#[test]
fn suite114_and_invariants() {
    use ql_ad::{Dual, Dual2, TapeScope};
    let x0 = [0.5_f64, 0.4, 0.3, 0.6];
    let x: [Dual<4>; 4] = [
        Dual::variable(x0[0], 0),
        Dual::variable(x0[1], 1),
        Dual::variable(x0[2], 2),
        Dual::variable(x0[3], 3),
    ];
    let y_dual = ql_benches::suite114_workloads(x);
    assert!(y_dual.val.is_finite());
    assert!(y_dual.d.iter().all(|v| v.abs() > 1e-9));
    let x2: [Dual2<4>; 4] = [
        Dual2::variable(x0[0], 0),
        Dual2::variable(x0[1], 1),
        Dual2::variable(x0[2], 2),
        Dual2::variable(x0[3], 3),
    ];
    let y_dual2 = ql_benches::suite114_workloads(x2);
    assert!((y_dual.val - y_dual2.val).abs() < 1e-12);
    for k in 0..4 {
        assert!((y_dual.d[k] - y_dual2.d1[k]).abs() < 1e-9);
    }
    let guard = TapeScope::guard();
    let xt = TapeScope::with_active(|t| {
        [
            t.variable(x0[0]),
            t.variable(x0[1]),
            t.variable(x0[2]),
            t.variable(x0[3]),
        ]
    });
    let yt = ql_benches::suite114_workloads(xt);
    let grad = TapeScope::gradient_from(yt);
    for k in 0..4 {
        assert!((grad.gradient(xt[k]) - y_dual.d[k]).abs() < 1e-9);
    }
    drop(guard);
    let h = 1e-5_f64;
    for k in 0..4 {
        let mut xp = x0;
        let mut xm = x0;
        xp[k] += h;
        xm[k] -= h;
        let fd =
            (ql_benches::suite114_workloads(xp) - ql_benches::suite114_workloads(xm)) / (2.0 * h);
        assert!((fd - y_dual.d[k]).abs() < 1e-5);
    }
    assert_eq!(ql_benches::SUITE_COUNT, 150);
    let row = ql_benches::benchmark_kozicki_tinsley_shifting_endpoint_term_structure_badoer_james_long_term_corporate_gap_filling_packer_zhu_cds_restructuring_clause_premium_kaeck_alexander_non_affine_variance_swap_elouerkhaoui_credit_trigger_csa_xva_paschke_prokopczuk_carma_commodity_spread_mueller_stathopoulos_vedolin_fx_correlation_risk_baldi_caramellino_iovino_sharp_bridge_barrier_bellini_bignozzi_elicitable_expectile_risk_buti_rindi_werner_dark_pool_lob_competition_bibinger_hautsch_malec_reiss_spectral_lmm_covariance_lochstoer_muir_slow_moving_volatility_expectations_sdf(1);
    assert!(row.parity_ok && row.max_abs_diff < 1e-5);
}

#[test]
fn suite115_and_invariants() {
    use ql_ad::{Dual, Dual2, TapeScope};
    let x0 = [0.5_f64, 0.4, 0.3, 0.6];
    let x: [Dual<4>; 4] = [
        Dual::variable(x0[0], 0),
        Dual::variable(x0[1], 1),
        Dual::variable(x0[2], 2),
        Dual::variable(x0[3], 3),
    ];
    let y_dual = ql_benches::suite115_workloads(x);
    assert!(y_dual.val.is_finite());
    assert!(y_dual.d.iter().all(|v| v.abs() > 1e-9));
    let x2: [Dual2<4>; 4] = [
        Dual2::variable(x0[0], 0),
        Dual2::variable(x0[1], 1),
        Dual2::variable(x0[2], 2),
        Dual2::variable(x0[3], 3),
    ];
    let y_dual2 = ql_benches::suite115_workloads(x2);
    assert!((y_dual.val - y_dual2.val).abs() < 1e-12);
    for k in 0..4 {
        assert!((y_dual.d[k] - y_dual2.d1[k]).abs() < 1e-9);
    }
    let guard = TapeScope::guard();
    let xt = TapeScope::with_active(|t| {
        [
            t.variable(x0[0]),
            t.variable(x0[1]),
            t.variable(x0[2]),
            t.variable(x0[3]),
        ]
    });
    let yt = ql_benches::suite115_workloads(xt);
    let grad = TapeScope::gradient_from(yt);
    for k in 0..4 {
        assert!((grad.gradient(xt[k]) - y_dual.d[k]).abs() < 1e-9);
    }
    drop(guard);
    let h = 1e-5_f64;
    for k in 0..4 {
        let mut xp = x0;
        let mut xm = x0;
        xp[k] += h;
        xm[k] -= h;
        let fd =
            (ql_benches::suite115_workloads(xp) - ql_benches::suite115_workloads(xm)) / (2.0 * h);
        assert!((fd - y_dual.d[k]).abs() < 1e-5);
    }
    assert_eq!(ql_benches::SUITE_COUNT, 150);
    let row = ql_benches::benchmark_gefang_koop_potter_libor_ois_decomposition_fuster_lo_willen_intermediary_mortgage_spread_schonbucher_schubert_copula_intensity_jump_forde_jacquier_lee_small_time_heston_smile_bielecki_rutkowski_hedger_funding_collateral_bsde_sockin_xiong_informational_friction_commodity_futures_coffey_hrung_sarkar_capital_constraint_cip_hardy_regime_switching_gmmb_ratchet_pukthuanthong_roll_subrahmanyam_cca_factor_protocol_ohara_high_frequency_quote_to_trade_toxicity_boswijk_laeven_lalu_self_exciting_jump_test_constantinides_ghosh_household_skewness_lrr_sdf(1);
    assert!(row.parity_ok && row.max_abs_diff < 1e-5);
}

#[test]
fn suite116_and_invariants() {
    use ql_ad::{Dual, Dual2, TapeScope};
    let x0 = [0.5_f64, 0.4, 0.3, 0.6];
    let x: [Dual<4>; 4] = [
        Dual::variable(x0[0], 0),
        Dual::variable(x0[1], 1),
        Dual::variable(x0[2], 2),
        Dual::variable(x0[3], 3),
    ];
    let y_dual = ql_benches::suite116_workloads(x);
    assert!(y_dual.val.is_finite());
    assert!(y_dual.d.iter().all(|v| v.abs() > 1e-9));
    let x2: [Dual2<4>; 4] = [
        Dual2::variable(x0[0], 0),
        Dual2::variable(x0[1], 1),
        Dual2::variable(x0[2], 2),
        Dual2::variable(x0[3], 3),
    ];
    let y_dual2 = ql_benches::suite116_workloads(x2);
    assert!((y_dual.val - y_dual2.val).abs() < 1e-12);
    for k in 0..4 {
        assert!((y_dual.d[k] - y_dual2.d1[k]).abs() < 1e-9);
    }
    let guard = TapeScope::guard();
    let xt = TapeScope::with_active(|t| {
        [
            t.variable(x0[0]),
            t.variable(x0[1]),
            t.variable(x0[2]),
            t.variable(x0[3]),
        ]
    });
    let yt = ql_benches::suite116_workloads(xt);
    let grad = TapeScope::gradient_from(yt);
    for k in 0..4 {
        assert!((grad.gradient(xt[k]) - y_dual.d[k]).abs() < 1e-9);
    }
    drop(guard);
    let h = 1e-5_f64;
    for k in 0..4 {
        let mut xp = x0;
        let mut xm = x0;
        xp[k] += h;
        xm[k] -= h;
        let fd =
            (ql_benches::suite116_workloads(xp) - ql_benches::suite116_workloads(xm)) / (2.0 * h);
        assert!((fd - y_dual.d[k]).abs() < 1e-5);
    }
    assert_eq!(ql_benches::SUITE_COUNT, 150);
    let row = ql_benches::benchmark_orphanides_wei_evolving_macro_term_structure_mauer_lewellen_tax_timing_callable_bond_hilscher_pollet_wilson_equity_to_cds_lead_lag_kozhan_neuberger_schneider_skew_risk_premium_kenyon_green_simm_mva_replication_benth_saltyte_benth_temperature_energy_spread_farhi_fraiberger_gabaix_ranciere_verdelhan_fx_crash_buchen_image_operator_barrier_option_wang_proportional_hazard_distortion_risk_large_hawkes_order_book_resiliency_ait_sahalia_xiu_hausman_noise_test_lettau_wachter_cash_flow_duration_sdf(1);
    assert!(row.parity_ok && row.max_abs_diff < 1e-5);
}

#[test]
fn suite117_and_invariants() {
    use ql_ad::{Dual, Dual2, TapeScope};
    let x0 = [0.5_f64, 0.4, 0.3, 0.6];
    let x: [Dual<4>; 4] = [
        Dual::variable(x0[0], 0),
        Dual::variable(x0[1], 1),
        Dual::variable(x0[2], 2),
        Dual::variable(x0[3], 3),
    ];
    let y_dual = ql_benches::suite117_workloads(x);
    assert!(y_dual.val.is_finite());
    assert!(y_dual.d.iter().all(|v| v.abs() > 1e-9));
    let x2: [Dual2<4>; 4] = [
        Dual2::variable(x0[0], 0),
        Dual2::variable(x0[1], 1),
        Dual2::variable(x0[2], 2),
        Dual2::variable(x0[3], 3),
    ];
    let y_dual2 = ql_benches::suite117_workloads(x2);
    assert!((y_dual.val - y_dual2.val).abs() < 1e-12);
    for k in 0..4 {
        assert!((y_dual.d[k] - y_dual2.d1[k]).abs() < 1e-9);
    }
    let guard = TapeScope::guard();
    let xt = TapeScope::with_active(|t| {
        [
            t.variable(x0[0]),
            t.variable(x0[1]),
            t.variable(x0[2]),
            t.variable(x0[3]),
        ]
    });
    let yt = ql_benches::suite117_workloads(xt);
    let grad = TapeScope::gradient_from(yt);
    for k in 0..4 {
        assert!((grad.gradient(xt[k]) - y_dual.d[k]).abs() < 1e-9);
    }
    drop(guard);
    let h = 1e-5_f64;
    for k in 0..4 {
        let mut xp = x0;
        let mut xm = x0;
        xp[k] += h;
        xm[k] -= h;
        let fd =
            (ql_benches::suite117_workloads(xp) - ql_benches::suite117_workloads(xm)) / (2.0 * h);
        assert!((fd - y_dual.d[k]).abs() < 1e-5);
    }
    assert_eq!(ql_benches::SUITE_COUNT, 150);
    let row = ql_benches::benchmark_schwarz_mind_the_gap_liquidity_credit_spread_chakraborty_yilmaz_adverse_selection_convertible_frey_backhaus_interacting_intensity_cdo_de_marco_hillairet_jacquier_atom_zero_smile_castagna_asymmetric_funding_liquidity_value_baker_financialization_commodity_futures_cenedese_della_corte_wang_dealer_leverage_cip_milevsky_salisbury_gmwb_withdrawal_guarantee_koijen_rodriguez_sbuelz_momentum_mean_reversion_allocation_parlour_queue_depth_limit_order_game_patton_imperfect_proxy_robust_volatility_loss_koijen_lustig_van_nieuwerburgh_bond_stock_cyclical_sdf(1);
    assert!(row.parity_ok && row.max_abs_diff < 1e-5);
}

#[test]
fn suite118_and_invariants() {
    use ql_ad::{Dual, Dual2, TapeScope};
    let x0 = [0.5_f64, 0.4, 0.3, 0.6];
    let x: [Dual<4>; 4] = [
        Dual::variable(x0[0], 0),
        Dual::variable(x0[1], 1),
        Dual::variable(x0[2], 2),
        Dual::variable(x0[3], 3),
    ];
    let y_dual = ql_benches::suite118_workloads(x);
    assert!(y_dual.val.is_finite());
    assert!(y_dual.d.iter().all(|v| v.abs() > 1e-9));
    let x2: [Dual2<4>; 4] = [
        Dual2::variable(x0[0], 0),
        Dual2::variable(x0[1], 1),
        Dual2::variable(x0[2], 2),
        Dual2::variable(x0[3], 3),
    ];
    let y_dual2 = ql_benches::suite118_workloads(x2);
    assert!((y_dual.val - y_dual2.val).abs() < 1e-12);
    for k in 0..4 {
        assert!((y_dual.d[k] - y_dual2.d1[k]).abs() < 1e-9);
    }
    let guard = TapeScope::guard();
    let xt = TapeScope::with_active(|t| {
        [
            t.variable(x0[0]),
            t.variable(x0[1]),
            t.variable(x0[2]),
            t.variable(x0[3]),
        ]
    });
    let yt = ql_benches::suite118_workloads(xt);
    let grad = TapeScope::gradient_from(yt);
    for k in 0..4 {
        assert!((grad.gradient(xt[k]) - y_dual.d[k]).abs() < 1e-9);
    }
    drop(guard);
    let h = 1e-5_f64;
    for k in 0..4 {
        let mut xp = x0;
        let mut xm = x0;
        xp[k] += h;
        xm[k] -= h;
        let fd =
            (ql_benches::suite118_workloads(xp) - ql_benches::suite118_workloads(xm)) / (2.0 * h);
        assert!((fd - y_dual.d[k]).abs() < 1e-5);
    }
    assert_eq!(ql_benches::SUITE_COUNT, 150);
    let row = ql_benches::benchmark_chun_survey_monetary_policy_term_structure_sarkar_callable_bond_refunding_probability_siriwardane_dealer_capital_cds_spread_demeterfi_derman_kamal_zou_varswap_strike_grid_brigo_buescu_morini_closeout_convention_cva_shimko_convenience_yield_spread_option_lettau_maggiori_weber_downside_risk_fx_carry_kwok_wu_yu_external_barrier_option_pflug_romisch_wasserstein_robust_risk_huberman_stanzl_no_price_manipulation_impact_meddahi_eigenfunction_realized_volatility_noise_van_binsbergen_brandt_koijen_short_dividend_strip_sdf(1);
    assert!(row.parity_ok && row.max_abs_diff < 1e-5);
}

#[test]
fn suite119_and_invariants() {
    use ql_ad::{Dual, Dual2, TapeScope};
    let x0 = [0.5_f64, 0.4, 0.3, 0.6];
    let x: [Dual<4>; 4] = [
        Dual::variable(x0[0], 0),
        Dual::variable(x0[1], 1),
        Dual::variable(x0[2], 2),
        Dual::variable(x0[3], 3),
    ];
    let y_dual = ql_benches::suite119_workloads(x);
    assert!(y_dual.val.is_finite());
    assert!(y_dual.d.iter().all(|v| v.abs() > 1e-9));
    let x2: [Dual2<4>; 4] = [
        Dual2::variable(x0[0], 0),
        Dual2::variable(x0[1], 1),
        Dual2::variable(x0[2], 2),
        Dual2::variable(x0[3], 3),
    ];
    let y_dual2 = ql_benches::suite119_workloads(x2);
    assert!((y_dual.val - y_dual2.val).abs() < 1e-12);
    for k in 0..4 {
        assert!((y_dual.d[k] - y_dual2.d1[k]).abs() < 1e-9);
    }
    let guard = TapeScope::guard();
    let xt = TapeScope::with_active(|t| {
        [
            t.variable(x0[0]),
            t.variable(x0[1]),
            t.variable(x0[2]),
            t.variable(x0[3]),
        ]
    });
    let yt = ql_benches::suite119_workloads(xt);
    let grad = TapeScope::gradient_from(yt);
    for k in 0..4 {
        assert!((grad.gradient(xt[k]) - y_dual.d[k]).abs() < 1e-9);
    }
    drop(guard);
    let h = 1e-5_f64;
    for k in 0..4 {
        let mut xp = x0;
        let mut xm = x0;
        xp[k] += h;
        xm[k] -= h;
        let fd =
            (ql_benches::suite119_workloads(xp) - ql_benches::suite119_workloads(xm)) / (2.0 * h);
        assert!((fd - y_dual.d[k]).abs() < 1e-5);
    }
    assert_eq!(ql_benches::SUITE_COUNT, 150);
    let row = ql_benches::benchmark_dubecq_monfort_renne_roussellet_quadratic_interbank_basis_mcconnell_schwartz_lyon_convertible_note_graziano_rogers_markov_cdo_tranche_figueroa_lopez_olafsson_short_time_levy_smile_bichuch_capponi_sturm_arbitrage_free_xva_band_miltersen_schwartz_convenience_futures_option_bahaj_reis_central_bank_swap_line_cip_ceiling_ballotta_participating_cliquet_surplus_option_shanken_errors_in_variables_beta_pricing_madhavan_smidt_specialist_inventory_quote_revision_kinnebrock_podolskij_bipower_clt_variance_santos_veronesi_labor_income_share_sdf(1);
    assert!(row.parity_ok && row.max_abs_diff < 1e-5);
}

#[test]
fn suite120_and_invariants() {
    use ql_ad::{Dual, Dual2, TapeScope};
    let x0 = [0.5_f64, 0.4, 0.3, 0.6];
    let x: [Dual<4>; 4] = [
        Dual::variable(x0[0], 0),
        Dual::variable(x0[1], 1),
        Dual::variable(x0[2], 2),
        Dual::variable(x0[3], 3),
    ];
    let y_dual = ql_benches::suite120_workloads(x);
    assert!(y_dual.val.is_finite());
    assert!(y_dual.d.iter().all(|v| v.abs() > 1e-9));
    let x2: [Dual2<4>; 4] = [
        Dual2::variable(x0[0], 0),
        Dual2::variable(x0[1], 1),
        Dual2::variable(x0[2], 2),
        Dual2::variable(x0[3], 3),
    ];
    let y_dual2 = ql_benches::suite120_workloads(x2);
    assert!((y_dual.val - y_dual2.val).abs() < 1e-12);
    for k in 0..4 {
        assert!((y_dual.d[k] - y_dual2.d1[k]).abs() < 1e-9);
    }
    let guard = TapeScope::guard();
    let xt = TapeScope::with_active(|t| {
        [
            t.variable(x0[0]),
            t.variable(x0[1]),
            t.variable(x0[2]),
            t.variable(x0[3]),
        ]
    });
    let yt = ql_benches::suite120_workloads(xt);
    let grad = TapeScope::gradient_from(yt);
    for k in 0..4 {
        assert!((grad.gradient(xt[k]) - y_dual.d[k]).abs() < 1e-9);
    }
    drop(guard);
    let h = 1e-5_f64;
    for k in 0..4 {
        let mut xp = x0;
        let mut xm = x0;
        xp[k] += h;
        xm[k] -= h;
        let fd =
            (ql_benches::suite120_workloads(xp) - ql_benches::suite120_workloads(xm)) / (2.0 * h);
        assert!((fd - y_dual.d[k]).abs() < 1e-5);
    }
    assert_eq!(ql_benches::SUITE_COUNT, 150);
    let row = ql_benches::benchmark_smith_taylor_policy_rule_term_structure_narayanan_lim_zero_coupon_call_provision_cao_yu_zhong_option_implied_cds_spread_little_pant_discrete_dividend_varswap_pde_pykhtin_zhu_mpor_threshold_exposure_cva_alexander_venkatramanan_compound_exchange_spread_campa_chang_target_zone_credibility_option_he_keirstead_rebholz_double_lookback_barrier_kusuoka_spectral_law_invariant_coherent_risk_glosten_harris_asymmetric_spread_decomposition_jacod_podolskij_vetter_noisy_quadratic_variation_veronesi_bayesian_regime_learning_sdf(1);
    assert!(row.parity_ok && row.max_abs_diff < 1e-5);
}

#[test]
fn suite121_and_invariants() {
    use ql_ad::{Dual, Dual2, TapeScope};
    let x0 = [0.5_f64, 0.4, 0.3, 0.6];
    let x: [Dual<4>; 4] = [
        Dual::variable(x0[0], 0),
        Dual::variable(x0[1], 1),
        Dual::variable(x0[2], 2),
        Dual::variable(x0[3], 3),
    ];
    let y_dual = ql_benches::suite121_workloads(x);
    assert!(y_dual.val.is_finite());
    assert!(y_dual.d.iter().all(|v| v.abs() > 1e-9));
    let x2: [Dual2<4>; 4] = [
        Dual2::variable(x0[0], 0),
        Dual2::variable(x0[1], 1),
        Dual2::variable(x0[2], 2),
        Dual2::variable(x0[3], 3),
    ];
    let y_dual2 = ql_benches::suite121_workloads(x2);
    assert!((y_dual.val - y_dual2.val).abs() < 1e-12);
    for k in 0..4 {
        assert!((y_dual.d[k] - y_dual2.d1[k]).abs() < 1e-9);
    }
    let guard = TapeScope::guard();
    let xt = TapeScope::with_active(|t| {
        [
            t.variable(x0[0]),
            t.variable(x0[1]),
            t.variable(x0[2]),
            t.variable(x0[3]),
        ]
    });
    let yt = ql_benches::suite121_workloads(xt);
    let grad = TapeScope::gradient_from(yt);
    for k in 0..4 {
        assert!((grad.gradient(xt[k]) - y_dual.d[k]).abs() < 1e-9);
    }
    drop(guard);
    let h = 1e-5_f64;
    for k in 0..4 {
        let mut xp = x0;
        let mut xm = x0;
        xp[k] += h;
        xm[k] -= h;
        let fd =
            (ql_benches::suite121_workloads(xp) - ql_benches::suite121_workloads(xm)) / (2.0 * h);
        assert!((fd - y_dual.d[k]).abs() < 1e-5);
    }
    assert_eq!(ql_benches::SUITE_COUNT, 150);
    let row = ql_benches::benchmark_jarrow_protter_liquidity_supply_term_structure_boudoukh_richardson_smith_whitelaw_mbs_convexity_density_glasserman_suchintabandid_correlation_copula_cdo_tranche_gobet_miri_asymptotic_time_dependent_heston_smile_capponi_frei_dynamic_collateral_optimization_xva_kaldor_working_storage_curve_convenience_yield_kouri_balance_of_payments_portfolio_exchange_rate_detemple_kitapbayev_american_step_double_barrier_detemple_zapatero_habit_formation_portfolio_hedging_stoll_dealer_inventory_holding_cost_spread_gloter_jacod_diffusions_with_measurement_errors_kogan_real_investment_irreversibility_production_sdf(1);
    assert!(row.parity_ok && row.max_abs_diff < 1e-5);
}

#[test]
fn suite122_and_invariants() {
    use ql_ad::{Dual, Dual2, TapeScope};
    let x0 = [0.5_f64, 0.4, 0.3, 0.6];
    let x: [Dual<4>; 4] = [
        Dual::variable(x0[0], 0),
        Dual::variable(x0[1], 1),
        Dual::variable(x0[2], 2),
        Dual::variable(x0[3], 3),
    ];
    let y_dual = ql_benches::suite122_workloads(x);
    assert!(y_dual.val.is_finite());
    assert!(y_dual.d.iter().all(|v| v.abs() > 1e-9));
    let x2: [Dual2<4>; 4] = [
        Dual2::variable(x0[0], 0),
        Dual2::variable(x0[1], 1),
        Dual2::variable(x0[2], 2),
        Dual2::variable(x0[3], 3),
    ];
    let y_dual2 = ql_benches::suite122_workloads(x2);
    assert!((y_dual.val - y_dual2.val).abs() < 1e-12);
    for k in 0..4 {
        assert!((y_dual.d[k] - y_dual2.d1[k]).abs() < 1e-9);
    }
    let guard = TapeScope::guard();
    let xt = TapeScope::with_active(|t| {
        [
            t.variable(x0[0]),
            t.variable(x0[1]),
            t.variable(x0[2]),
            t.variable(x0[3]),
        ]
    });
    let yt = ql_benches::suite122_workloads(xt);
    let grad = TapeScope::gradient_from(yt);
    for k in 0..4 {
        assert!((grad.gradient(xt[k]) - y_dual.d[k]).abs() < 1e-9);
    }
    drop(guard);
    let h = 1e-5_f64;
    for k in 0..4 {
        let mut xp = x0;
        let mut xm = x0;
        xp[k] += h;
        xm[k] -= h;
        let fd =
            (ql_benches::suite122_workloads(xp) - ql_benches::suite122_workloads(xm)) / (2.0 * h);
        assert!((fd - y_dual.d[k]).abs() < 1e-5);
    }
    assert_eq!(ql_benches::SUITE_COUNT, 150);
    let row = ql_benches::benchmark_gallmeyer_hollifield_zin_taylor_rule_term_structure_ho_singer_sinking_fund_delivery_option_tang_yan_liquidity_characteristics_cds_spread_neuberger_log_contract_realized_variance_aggregation_hull_white_wrong_way_hazard_credit_cva_girma_paulson_soybean_crush_cointegrated_spread_brennan_xia_international_stochastic_discount_factor_fx_buchen_konstandatos_method_of_images_barrier_dowd_blake_cairns_exponential_spectral_risk_madhavan_richardson_roomans_structural_order_flow_spread_fan_wang_wavelet_jump_realized_volatility_menzly_santos_veronesi_cash_flow_share_predictability_sdf(1);
    assert!(row.parity_ok && row.max_abs_diff < 1e-5);
}

#[test]
fn suite123_and_invariants() {
    use ql_ad::{Dual, Dual2, TapeScope};
    let x0 = [0.5_f64, 0.4, 0.3, 0.6];
    let x: [Dual<4>; 4] = [
        Dual::variable(x0[0], 0),
        Dual::variable(x0[1], 1),
        Dual::variable(x0[2], 2),
        Dual::variable(x0[3], 3),
    ];
    let y_dual = ql_benches::suite123_workloads(x);
    assert!(y_dual.val.is_finite());
    assert!(y_dual.d.iter().all(|v| v.abs() > 1e-9));
    let x2: [Dual2<4>; 4] = [
        Dual2::variable(x0[0], 0),
        Dual2::variable(x0[1], 1),
        Dual2::variable(x0[2], 2),
        Dual2::variable(x0[3], 3),
    ];
    let y_dual2 = ql_benches::suite123_workloads(x2);
    assert!((y_dual.val - y_dual2.val).abs() < 1e-12);
    for k in 0..4 {
        assert!((y_dual.d[k] - y_dual2.d1[k]).abs() < 1e-9);
    }
    let guard = TapeScope::guard();
    let xt = TapeScope::with_active(|t| {
        [
            t.variable(x0[0]),
            t.variable(x0[1]),
            t.variable(x0[2]),
            t.variable(x0[3]),
        ]
    });
    let yt = ql_benches::suite123_workloads(xt);
    let grad = TapeScope::gradient_from(yt);
    for k in 0..4 {
        assert!((grad.gradient(xt[k]) - y_dual.d[k]).abs() < 1e-9);
    }
    drop(guard);
    let h = 1e-5_f64;
    for k in 0..4 {
        let mut xp = x0;
        let mut xm = x0;
        xp[k] += h;
        xm[k] -= h;
        let fd =
            (ql_benches::suite123_workloads(xp) - ql_benches::suite123_workloads(xm)) / (2.0 * h);
        assert!((fd - y_dual.d[k]).abs() < 1e-5);
    }
    assert_eq!(ql_benches::SUITE_COUNT, 150);
    let row = ql_benches::benchmark_kijima_tanaka_linear_basis_multi_curve_swap_lau_kwok_credit_spread_reset_convertible_schloegl_okane_distributional_tranche_loss_lorig_pagliarani_pascucci_explicit_implied_vols_piterbarg_choice_of_collateral_currency_csa_convexity_brennan_supply_of_storage_convenience_yield_frenkel_levich_covered_interest_arbitrage_neutral_band_shepp_shiryaev_russian_perpetual_lookback_ferson_harvey_conditional_beta_time_varying_risk_huang_stoll_three_way_spread_decomposition_barndorff_nielsen_hansen_lunde_shephard_subsampled_rv_boldrin_christiano_fisher_habit_multisector_production_sdf(1);
    assert!(row.parity_ok && row.max_abs_diff < 1e-5);
}

#[test]
fn suite124_and_invariants() {
    use ql_ad::{Dual, Dual2, TapeScope};
    let x0 = [0.5_f64, 0.4, 0.3, 0.6];
    let x: [Dual<4>; 4] = [
        Dual::variable(x0[0], 0),
        Dual::variable(x0[1], 1),
        Dual::variable(x0[2], 2),
        Dual::variable(x0[3], 3),
    ];
    let y_dual = ql_benches::suite124_workloads(x);
    assert!(y_dual.val.is_finite());
    assert!(y_dual.d.iter().all(|v| v.abs() > 1e-9));
    let x2: [Dual2<4>; 4] = [
        Dual2::variable(x0[0], 0),
        Dual2::variable(x0[1], 1),
        Dual2::variable(x0[2], 2),
        Dual2::variable(x0[3], 3),
    ];
    let y_dual2 = ql_benches::suite124_workloads(x2);
    assert!((y_dual.val - y_dual2.val).abs() < 1e-12);
    for k in 0..4 {
        assert!((y_dual.d[k] - y_dual2.d1[k]).abs() < 1e-9);
    }
    let guard = TapeScope::guard();
    let xt = TapeScope::with_active(|t| {
        [
            t.variable(x0[0]),
            t.variable(x0[1]),
            t.variable(x0[2]),
            t.variable(x0[3]),
        ]
    });
    let yt = ql_benches::suite124_workloads(xt);
    let grad = TapeScope::gradient_from(yt);
    for k in 0..4 {
        assert!((grad.gradient(xt[k]) - y_dual.d[k]).abs() < 1e-9);
    }
    drop(guard);
    let h = 1e-5_f64;
    for k in 0..4 {
        let mut xp = x0;
        let mut xm = x0;
        xp[k] += h;
        xm[k] -= h;
        let fd =
            (ql_benches::suite124_workloads(xp) - ql_benches::suite124_workloads(xm)) / (2.0 * h);
        assert!((fd - y_dual.d[k]).abs() < 1e-5);
    }
    assert_eq!(ql_benches::SUITE_COUNT, 150);
    let row = ql_benches::benchmark_ireland_macro_no_arbitrage_term_structure_dunn_spatt_callable_refinancing_cost_cap_subrahmanyam_tang_wang_cds_inception_credit_risk_zhu_lian_heston_discrete_variance_swap_ghamami_goldberg_bilateral_collateral_cva_ng_pirrong_fundamentals_metal_spread_engel_exchange_rate_interest_rate_risk_premium_roberts_shortland_hazard_rate_barrier_kou_peng_heyde_external_risk_measure_sadka_illiquidity_permanent_variable_impact_tauchen_todorov_realized_laplace_transform_volatility_guvenen_limited_stock_market_participation_sdf(1);
    assert!(row.parity_ok && row.max_abs_diff < 1e-5);
}

#[test]
fn suite125_and_invariants() {
    use ql_ad::{Dual, Dual2, TapeScope};
    let x0 = [0.5_f64, 0.4, 0.3, 0.6];
    let x: [Dual<4>; 4] = [
        Dual::variable(x0[0], 0),
        Dual::variable(x0[1], 1),
        Dual::variable(x0[2], 2),
        Dual::variable(x0[3], 3),
    ];
    let y_dual = ql_benches::suite125_workloads(x);
    assert!(y_dual.val.is_finite());
    assert!(y_dual.d.iter().all(|v| v.abs() > 1e-9));
    let x2: [Dual2<4>; 4] = [
        Dual2::variable(x0[0], 0),
        Dual2::variable(x0[1], 1),
        Dual2::variable(x0[2], 2),
        Dual2::variable(x0[3], 3),
    ];
    let y_dual2 = ql_benches::suite125_workloads(x2);
    assert!((y_dual.val - y_dual2.val).abs() < 1e-12);
    for k in 0..4 {
        assert!((y_dual.d[k] - y_dual2.d1[k]).abs() < 1e-9);
    }
    let guard = TapeScope::guard();
    let xt = TapeScope::with_active(|t| {
        [
            t.variable(x0[0]),
            t.variable(x0[1]),
            t.variable(x0[2]),
            t.variable(x0[3]),
        ]
    });
    let yt = ql_benches::suite125_workloads(xt);
    let grad = TapeScope::gradient_from(yt);
    for k in 0..4 {
        assert!((grad.gradient(xt[k]) - y_dual.d[k]).abs() < 1e-9);
    }
    drop(guard);
    let h = 1e-5_f64;
    for k in 0..4 {
        let mut xp = x0;
        let mut xm = x0;
        xp[k] += h;
        xm[k] -= h;
        let fd =
            (ql_benches::suite125_workloads(xp) - ql_benches::suite125_workloads(xm)) / (2.0 * h);
        assert!((fd - y_dual.d[k]).abs() < 1e-5);
    }
    assert_eq!(ql_benches::SUITE_COUNT, 150);
    let row = ql_benches::benchmark_filipovic_trolle_interbank_risk_term_structure_stanton_rational_prepayment_heterogeneous_mbs_shelton_semi_analytic_cdo_saddlepoint_gulisashvili_asymptotic_wing_tail_smile_brigo_capponi_pallavicini_papatheodorou_collateral_cva_telser_futures_trading_storage_equilibrium_mcbrady_mortal_schill_opportunistic_foreign_bond_issuance_cip_wilmott_cliquet_gamma_sensitivity_pricing_balduzzi_lynch_transaction_cost_predictability_allocation_foucault_kadan_kandel_make_take_liquidity_cycles_reiss_asymptotic_equivalence_spectral_volatility_jermann_quadrini_financial_shocks_enforcement_sdf(1);
    assert!(row.parity_ok && row.max_abs_diff < 1e-5);
}

#[test]
fn suite126_and_invariants() {
    use ql_ad::{Dual, Dual2, TapeScope};
    let x0 = [0.5_f64, 0.4, 0.3, 0.6];
    let x: [Dual<4>; 4] = [
        Dual::variable(x0[0], 0),
        Dual::variable(x0[1], 1),
        Dual::variable(x0[2], 2),
        Dual::variable(x0[3], 3),
    ];
    let y_dual = ql_benches::suite126_workloads(x);
    assert!(y_dual.val.is_finite());
    assert!(y_dual.d.iter().all(|v| v.abs() > 1e-9));
    let x2: [Dual2<4>; 4] = [
        Dual2::variable(x0[0], 0),
        Dual2::variable(x0[1], 1),
        Dual2::variable(x0[2], 2),
        Dual2::variable(x0[3], 3),
    ];
    let y_dual2 = ql_benches::suite126_workloads(x2);
    assert!((y_dual.val - y_dual2.val).abs() < 1e-12);
    for k in 0..4 {
        assert!((y_dual.d[k] - y_dual2.d1[k]).abs() < 1e-9);
    }
    let guard = TapeScope::guard();
    let xt = TapeScope::with_active(|t| {
        [
            t.variable(x0[0]),
            t.variable(x0[1]),
            t.variable(x0[2]),
            t.variable(x0[3]),
        ]
    });
    let yt = ql_benches::suite126_workloads(xt);
    let grad = TapeScope::gradient_from(yt);
    for k in 0..4 {
        assert!((grad.gradient(xt[k]) - y_dual.d[k]).abs() < 1e-9);
    }
    drop(guard);
    let h = 1e-5_f64;
    for k in 0..4 {
        let mut xp = x0;
        let mut xm = x0;
        xp[k] += h;
        xm[k] -= h;
        let fd =
            (ql_benches::suite126_workloads(xp) - ql_benches::suite126_workloads(xm)) / (2.0 * h);
        assert!((fd - y_dual.d[k]).abs() < 1e-5);
    }
    assert_eq!(ql_benches::SUITE_COUNT, 150);
    let row = ql_benches::benchmark_bekaert_engstrom_grenadier_moody_investor_term_structure_jordan_jorgensen_kuipers_callable_puttable_bond_zhang_zhou_zhu_equity_volatility_jump_cds_spread_zheng_kwok_generalized_corridor_variance_swap_crepey_song_immersion_beyond_wrong_way_xva_benth_cartea_kiesel_power_forward_risk_premium_chernov_graveline_zviadadze_fx_crash_jump_intensity_boyarchenko_levendorskii_regular_levy_barrier_artzner_delbaen_eber_heath_ku_multiperiod_coherent_risk_parlour_limit_order_queue_crowding_execution_xiu_high_frequency_qmle_volatility_bekaert_engstrom_xing_uncertainty_risk_aversion_sdf(1);
    assert!(row.parity_ok && row.max_abs_diff < 1e-5);
}

#[test]
fn suite127_and_invariants() {
    use ql_ad::{Dual, Dual2, TapeScope};
    let x0 = [0.5_f64, 0.4, 0.3, 0.6];
    let x: [Dual<4>; 4] = [
        Dual::variable(x0[0], 0),
        Dual::variable(x0[1], 1),
        Dual::variable(x0[2], 2),
        Dual::variable(x0[3], 3),
    ];
    let y_dual = ql_benches::suite127_workloads(x);
    assert!(y_dual.val.is_finite());
    assert!(y_dual.d.iter().all(|v| v.abs() > 1e-9));
    let x2: [Dual2<4>; 4] = [
        Dual2::variable(x0[0], 0),
        Dual2::variable(x0[1], 1),
        Dual2::variable(x0[2], 2),
        Dual2::variable(x0[3], 3),
    ];
    let y_dual2 = ql_benches::suite127_workloads(x2);
    assert!((y_dual.val - y_dual2.val).abs() < 1e-12);
    for k in 0..4 {
        assert!((y_dual.d[k] - y_dual2.d1[k]).abs() < 1e-9);
    }
    let guard = TapeScope::guard();
    let xt = TapeScope::with_active(|t| {
        [
            t.variable(x0[0]),
            t.variable(x0[1]),
            t.variable(x0[2]),
            t.variable(x0[3]),
        ]
    });
    let yt = ql_benches::suite127_workloads(xt);
    let grad = TapeScope::gradient_from(yt);
    for k in 0..4 {
        assert!((grad.gradient(xt[k]) - y_dual.d[k]).abs() < 1e-9);
    }
    drop(guard);
    let h = 1e-5_f64;
    for k in 0..4 {
        let mut xp = x0;
        let mut xm = x0;
        xp[k] += h;
        xm[k] -= h;
        let fd =
            (ql_benches::suite127_workloads(xp) - ql_benches::suite127_workloads(xm)) / (2.0 * h);
        assert!((fd - y_dual.d[k]).abs() < 1e-5);
    }
    assert_eq!(ql_benches::SUITE_COUNT, 150);
    let row = ql_benches::benchmark_angelini_nobili_picillo_interbank_borrower_lender_spread_mayers_sequential_financing_convertible_call_hull_predescu_white_structural_passage_cdo_tranche_fukasawa_normalizing_transformation_smile_lou_economic_value_of_collateral_xva_chambers_bailey_periodic_storage_equilibrium_rime_schrimpf_syrstad_segmented_funding_cip_arbitrage_dai_kwok_holder_writer_extendible_option_jagannathan_wang_conditional_human_capital_capm_admati_pfleiderer_intraday_concentrated_trading_mykland_zhang_block_martingale_volatility_efficiency_krusell_smith_wealth_heterogeneity_precautionary_sdf(1);
    assert!(row.parity_ok && row.max_abs_diff < 1e-5);
}

#[test]
fn suite128_and_invariants() {
    use ql_ad::{Dual, Dual2, TapeScope};
    let x0 = [0.5_f64, 0.4, 0.3, 0.6];
    let x: [Dual<4>; 4] = [
        Dual::variable(x0[0], 0),
        Dual::variable(x0[1], 1),
        Dual::variable(x0[2], 2),
        Dual::variable(x0[3], 3),
    ];
    let y_dual = ql_benches::suite128_workloads(x);
    assert!(y_dual.val.is_finite());
    assert!(y_dual.d.iter().all(|v| v.abs() > 1e-9));
    let x2: [Dual2<4>; 4] = [
        Dual2::variable(x0[0], 0),
        Dual2::variable(x0[1], 1),
        Dual2::variable(x0[2], 2),
        Dual2::variable(x0[3], 3),
    ];
    let y_dual2 = ql_benches::suite128_workloads(x2);
    assert!((y_dual.val - y_dual2.val).abs() < 1e-12);
    for k in 0..4 {
        assert!((y_dual.d[k] - y_dual2.d1[k]).abs() < 1e-9);
    }
    let guard = TapeScope::guard();
    let xt = TapeScope::with_active(|t| {
        [
            t.variable(x0[0]),
            t.variable(x0[1]),
            t.variable(x0[2]),
            t.variable(x0[3]),
        ]
    });
    let yt = ql_benches::suite128_workloads(xt);
    let grad = TapeScope::gradient_from(yt);
    for k in 0..4 {
        assert!((grad.gradient(xt[k]) - y_dual.d[k]).abs() < 1e-9);
    }
    drop(guard);
    let h = 1e-5_f64;
    for k in 0..4 {
        let mut xp = x0;
        let mut xm = x0;
        xp[k] += h;
        xm[k] -= h;
        let fd =
            (ql_benches::suite128_workloads(xp) - ql_benches::suite128_workloads(xm)) / (2.0 * h);
        assert!((fd - y_dual.d[k]).abs() < 1e-5);
    }
    assert_eq!(ql_benches::SUITE_COUNT, 150);
    let row = ql_benches::benchmark_jardet_monfort_pegoraro_near_cointegrated_term_structure_king_callable_coupon_bond_agency_tax_value_acharya_johnson_informed_bank_cds_lead_lag_broadie_kaya_exact_affine_integrated_variance_gregory_two_faced_bilateral_counterparty_cva_cartea_villaplana_demand_capacity_power_forward_pasquariello_central_bank_intervention_microstructure_fx_rich_mathematical_foundations_barrier_rebate_option_rockafellar_uryasev_zabarankin_generalized_deviation_capm_biais_martimort_rochet_competing_liquidity_supply_linton_whang_quantilogram_directional_predictability_carlson_fisher_giammarino_operating_leverage_growth_option_sdf(1);
    assert!(row.parity_ok && row.max_abs_diff < 1e-5);
}

#[test]
fn suite129_and_invariants() {
    use ql_ad::{Dual, Dual2, TapeScope};
    let x0 = [0.5_f64, 0.4, 0.3, 0.6];
    let x: [Dual<4>; 4] = [
        Dual::variable(x0[0], 0),
        Dual::variable(x0[1], 1),
        Dual::variable(x0[2], 2),
        Dual::variable(x0[3], 3),
    ];
    let y_dual = ql_benches::suite129_workloads(x);
    assert!(y_dual.val.is_finite());
    assert!(y_dual.d.iter().all(|v| v.abs() > 1e-9));
    let x2: [Dual2<4>; 4] = [
        Dual2::variable(x0[0], 0),
        Dual2::variable(x0[1], 1),
        Dual2::variable(x0[2], 2),
        Dual2::variable(x0[3], 3),
    ];
    let y_dual2 = ql_benches::suite129_workloads(x2);
    assert!((y_dual.val - y_dual2.val).abs() < 1e-12);
    for k in 0..4 {
        assert!((y_dual.d[k] - y_dual2.d1[k]).abs() < 1e-9);
    }
    let guard = TapeScope::guard();
    let xt = TapeScope::with_active(|t| {
        [
            t.variable(x0[0]),
            t.variable(x0[1]),
            t.variable(x0[2]),
            t.variable(x0[3]),
        ]
    });
    let yt = ql_benches::suite129_workloads(xt);
    let grad = TapeScope::gradient_from(yt);
    for k in 0..4 {
        assert!((grad.gradient(xt[k]) - y_dual.d[k]).abs() < 1e-9);
    }
    drop(guard);
    let h = 1e-5_f64;
    for k in 0..4 {
        let mut xp = x0;
        let mut xm = x0;
        xp[k] += h;
        xm[k] -= h;
        let fd =
            (ql_benches::suite129_workloads(xp) - ql_benches::suite129_workloads(xm)) / (2.0 * h);
        assert!((fd - y_dual.d[k]).abs() < 1e-5);
    }
    assert_eq!(ql_benches::SUITE_COUNT, 150);
    let row = ql_benches::benchmark_bech_klee_fed_funds_bargaining_basis_archer_ling_mcgill_collateral_income_constrained_mbs_herbertsson_matrix_analytic_contagion_cdo_tranche_tehranchi_long_maturity_asymptotic_smile_lomibao_zhu_conditional_valuation_bridge_cva_considine_larson_inventory_uncertainty_convenience_yield_akram_rime_sarno_high_frequency_cip_arbitrage_bernard_boyle_vanduffel_cost_efficient_payoff_campbell_chan_viceira_multivariate_strategic_allocation_glosten_open_limit_order_book_upper_tail_spread_corsi_audrino_reno_har_realized_volatility_cascade_yogo_nonseparable_durable_consumption_sdf(1);
    assert!(row.parity_ok && row.max_abs_diff < 1e-5);
}

#[test]
fn suite130_and_invariants() {
    use ql_ad::{Dual, Dual2, TapeScope};
    let x0 = [0.5_f64, 0.4, 0.3, 0.6];
    let x: [Dual<4>; 4] = [
        Dual::variable(x0[0], 0),
        Dual::variable(x0[1], 1),
        Dual::variable(x0[2], 2),
        Dual::variable(x0[3], 3),
    ];
    let y_dual = ql_benches::suite130_workloads(x);
    assert!(y_dual.val.is_finite());
    assert!(y_dual.d.iter().all(|v| v.abs() > 1e-9));
    let x2: [Dual2<4>; 4] = [
        Dual2::variable(x0[0], 0),
        Dual2::variable(x0[1], 1),
        Dual2::variable(x0[2], 2),
        Dual2::variable(x0[3], 3),
    ];
    let y_dual2 = ql_benches::suite130_workloads(x2);
    assert!((y_dual.val - y_dual2.val).abs() < 1e-12);
    for k in 0..4 {
        assert!((y_dual.d[k] - y_dual2.d1[k]).abs() < 1e-9);
    }
    let guard = TapeScope::guard();
    let xt = TapeScope::with_active(|t| {
        [
            t.variable(x0[0]),
            t.variable(x0[1]),
            t.variable(x0[2]),
            t.variable(x0[3]),
        ]
    });
    let yt = ql_benches::suite130_workloads(xt);
    let grad = TapeScope::gradient_from(yt);
    for k in 0..4 {
        assert!((grad.gradient(xt[k]) - y_dual.d[k]).abs() < 1e-9);
    }
    drop(guard);
    let h = 1e-5_f64;
    for k in 0..4 {
        let mut xp = x0;
        let mut xm = x0;
        xp[k] += h;
        xm[k] -= h;
        let fd =
            (ql_benches::suite130_workloads(xp) - ql_benches::suite130_workloads(xm)) / (2.0 * h);
        assert!((fd - y_dual.d[k]).abs() < 1e-5);
    }
    assert_eq!(ql_benches::SUITE_COUNT, 150);
    let row = ql_benches::benchmark_bansal_zhou_regime_switching_term_structure_asquith_mullins_convertible_call_cash_flow_advantage_carr_wu_joint_stock_option_cds_valuation_crosby_davis_ratio_generalized_variance_swap_kenyon_post_crisis_stochastic_basis_xva_knittel_roberts_restructured_electricity_jump_garch_christiansen_ranaldo_soderlind_regime_fx_carry_beta_andersen_brotherton_ratcliffe_exact_barrier_bridge_huberman_kandel_mean_variance_spanning_test_hendershott_menkveld_intermediary_price_pressure_todorov_bollerslev_disentangled_continuous_jump_beta_pastor_veronesi_technological_revolution_adoption_sdf(1);
    assert!(row.parity_ok && row.max_abs_diff < 1e-5);
}

#[test]
fn suite131_and_invariants() {
    use ql_ad::{Dual, Dual2, TapeScope};
    let x0 = [0.5_f64, 0.4, 0.3, 0.6];
    let x: [Dual<4>; 4] = [
        Dual::variable(x0[0], 0),
        Dual::variable(x0[1], 1),
        Dual::variable(x0[2], 2),
        Dual::variable(x0[3], 3),
    ];
    let y_dual = ql_benches::suite131_workloads(x);
    assert!(y_dual.val.is_finite());
    assert!(y_dual.d.iter().all(|v| v.abs() > 1e-9));
    let x2: [Dual2<4>; 4] = [
        Dual2::variable(x0[0], 0),
        Dual2::variable(x0[1], 1),
        Dual2::variable(x0[2], 2),
        Dual2::variable(x0[3], 3),
    ];
    let y_dual2 = ql_benches::suite131_workloads(x2);
    assert!((y_dual.val - y_dual2.val).abs() < 1e-12);
    for k in 0..4 {
        assert!((y_dual.d[k] - y_dual2.d1[k]).abs() < 1e-9);
    }
    let guard = TapeScope::guard();
    let xt = TapeScope::with_active(|t| {
        [
            t.variable(x0[0]),
            t.variable(x0[1]),
            t.variable(x0[2]),
            t.variable(x0[3]),
        ]
    });
    let yt = ql_benches::suite131_workloads(xt);
    let grad = TapeScope::gradient_from(yt);
    for k in 0..4 {
        assert!((grad.gradient(xt[k]) - y_dual.d[k]).abs() < 1e-9);
    }
    drop(guard);
    let h = 1e-5_f64;
    for k in 0..4 {
        let mut xp = x0;
        let mut xm = x0;
        xp[k] += h;
        xm[k] -= h;
        let fd =
            (ql_benches::suite131_workloads(xp) - ql_benches::suite131_workloads(xm)) / (2.0 * h);
        assert!((fd - y_dual.d[k]).abs() < 1e-5);
    }
    assert_eq!(ql_benches::SUITE_COUNT, 150);
    let row = ql_benches::benchmark_hamilton_daily_reserve_maintenance_fed_funds_mattey_wallace_housing_price_dispersion_mbs_burnout_longstaff_rajan_three_factor_portfolio_credit_cdo_backus_foresi_wu_gram_charlier_yield_option_smile_bielecki_crepey_markovian_bsde_bilateral_xva_pindyck_cash_and_storage_market_equilibrium_chaboud_chiquoine_hjalmarsson_vega_algorithmic_fx_arbitrage_schoutens_symens_levy_napoleon_reverse_cliquet_ang_bekaert_international_regime_switching_allocation_foucault_order_placement_pick_off_risk_spread_andersen_bollerslev_dobrev_sequential_jump_variation_kogan_papanikolaou_stoffman_technological_innovation_inequality_sdf(1);
    assert!(row.parity_ok && row.max_abs_diff < 1e-5);
}

#[test]
fn suite132_and_invariants() {
    use ql_ad::{Dual, Dual2, TapeScope};
    let x0 = [0.5_f64, 0.4, 0.3, 0.6];
    let x: [Dual<4>; 4] = [
        Dual::variable(x0[0], 0),
        Dual::variable(x0[1], 1),
        Dual::variable(x0[2], 2),
        Dual::variable(x0[3], 3),
    ];
    let y_dual = ql_benches::suite132_workloads(x);
    assert!(y_dual.val.is_finite());
    assert!(y_dual.d.iter().all(|v| v.abs() > 1e-9));
    let x2: [Dual2<4>; 4] = [
        Dual2::variable(x0[0], 0),
        Dual2::variable(x0[1], 1),
        Dual2::variable(x0[2], 2),
        Dual2::variable(x0[3], 3),
    ];
    let y_dual2 = ql_benches::suite132_workloads(x2);
    assert!((y_dual.val - y_dual2.val).abs() < 1e-12);
    for k in 0..4 {
        assert!((y_dual.d[k] - y_dual2.d1[k]).abs() < 1e-9);
    }
    let guard = TapeScope::guard();
    let xt = TapeScope::with_active(|t| {
        [
            t.variable(x0[0]),
            t.variable(x0[1]),
            t.variable(x0[2]),
            t.variable(x0[3]),
        ]
    });
    let yt = ql_benches::suite132_workloads(xt);
    let grad = TapeScope::gradient_from(yt);
    for k in 0..4 {
        assert!((grad.gradient(xt[k]) - y_dual.d[k]).abs() < 1e-9);
    }
    drop(guard);
    let h = 1e-5_f64;
    for k in 0..4 {
        let mut xp = x0;
        let mut xm = x0;
        xp[k] += h;
        xm[k] -= h;
        let fd =
            (ql_benches::suite132_workloads(xp) - ql_benches::suite132_workloads(xm)) / (2.0 * h);
        assert!((fd - y_dual.d[k]).abs() < 1e-4);
    }
    assert_eq!(ql_benches::SUITE_COUNT, 150);
    let row = ql_benches::benchmark_buraschi_jiltsov_monetary_habit_inflation_risk_premium_kish_livingston_callable_debt_determinants_value_forte_pena_stock_implied_cds_price_discovery_carr_pelts_convexity_free_implied_volatility_surface_ruiz_xva_desk_dynamic_wrong_way_multiplier_pirrong_jermakyan_power_load_weather_forward_skew_muller_dacorogna_harch_multi_horizon_fx_volatility_rogers_zane_time_changed_curved_barrier_option_tasche_euler_expected_shortfall_capital_allocation_parlour_seppi_intermarket_liquidity_competition_barndorff_nielsen_veraart_stochastic_vol_of_vol_bansal_kiku_yaron_cash_flow_volatility_lrr_sdf(1);
    assert!(row.parity_ok && row.max_abs_diff < 1e-4);
}

#[test]
fn suite133_and_invariants() {
    use ql_ad::{Dual, Dual2, TapeScope};
    let x0 = [0.5_f64, 0.4, 0.3, 0.6];
    let x: [Dual<4>; 4] = [
        Dual::variable(x0[0], 0),
        Dual::variable(x0[1], 1),
        Dual::variable(x0[2], 2),
        Dual::variable(x0[3], 3),
    ];
    let y_dual = ql_benches::suite133_workloads(x);
    assert!(y_dual.val.is_finite());
    assert!(y_dual.d.iter().all(|v| v.abs() > 1e-9));
    let x2: [Dual2<4>; 4] = [
        Dual2::variable(x0[0], 0),
        Dual2::variable(x0[1], 1),
        Dual2::variable(x0[2], 2),
        Dual2::variable(x0[3], 3),
    ];
    let y_dual2 = ql_benches::suite133_workloads(x2);
    assert!((y_dual.val - y_dual2.val).abs() < 1e-12);
    for k in 0..4 {
        assert!((y_dual.d[k] - y_dual2.d1[k]).abs() < 1e-9);
    }
    let guard = TapeScope::guard();
    let xt = TapeScope::with_active(|t| {
        [
            t.variable(x0[0]),
            t.variable(x0[1]),
            t.variable(x0[2]),
            t.variable(x0[3]),
        ]
    });
    let yt = ql_benches::suite133_workloads(xt);
    let grad = TapeScope::gradient_from(yt);
    for k in 0..4 {
        assert!((grad.gradient(xt[k]) - y_dual.d[k]).abs() < 1e-9);
    }
    drop(guard);
    let h = 1e-5_f64;
    for k in 0..4 {
        let mut xp = x0;
        let mut xm = x0;
        xp[k] += h;
        xm[k] -= h;
        let fd =
            (ql_benches::suite133_workloads(xp) - ql_benches::suite133_workloads(xm)) / (2.0 * h);
        assert!((fd - y_dual.d[k]).abs() < 1e-4);
    }
    assert_eq!(ql_benches::SUITE_COUNT, 150);
    let row = ql_benches::benchmark_afonso_lagos_otc_fed_funds_search_bargaining_ambrose_buttimer_embedded_mortgage_default_prepayment_krekel_distressed_stochastic_recovery_cdo_tranche_romano_touzi_correlated_stochastic_vol_smile_canabarro_duffie_epe_alpha_loan_equivalent_cva_frechette_fackler_hedging_carry_backwardation_borio_iqbal_mccauley_fx_hedging_demand_cip_basis_kijima_wong_stochastic_rate_ratchet_eia_cliquet_bodie_merton_samuelson_labor_flexibility_allocation_hasbrouck_saar_fleeting_orders_low_latency_liquidity_corsi_mittnik_pigorsch_volatility_of_realized_volatility_ai_information_quality_long_run_risk_sdf(1);
    assert!(row.parity_ok && row.max_abs_diff < 1e-4);
}

#[test]
fn suite134_and_invariants() {
    use ql_ad::{Dual, Dual2, TapeScope};
    let x0 = [0.5_f64, 0.4, 0.3, 0.6];
    let x: [Dual<4>; 4] = [
        Dual::variable(x0[0], 0),
        Dual::variable(x0[1], 1),
        Dual::variable(x0[2], 2),
        Dual::variable(x0[3], 3),
    ];
    let y_dual = ql_benches::suite134_workloads(x);
    assert!(y_dual.val.is_finite());
    assert!(y_dual.d.iter().all(|v| v.abs() > 1e-9));
    let x2: [Dual2<4>; 4] = [
        Dual2::variable(x0[0], 0),
        Dual2::variable(x0[1], 1),
        Dual2::variable(x0[2], 2),
        Dual2::variable(x0[3], 3),
    ];
    let y_dual2 = ql_benches::suite134_workloads(x2);
    assert!((y_dual.val - y_dual2.val).abs() < 1e-12);
    for k in 0..4 {
        assert!((y_dual.d[k] - y_dual2.d1[k]).abs() < 1e-9);
    }
    let guard = TapeScope::guard();
    let xt = TapeScope::with_active(|t| {
        [
            t.variable(x0[0]),
            t.variable(x0[1]),
            t.variable(x0[2]),
            t.variable(x0[3]),
        ]
    });
    let yt = ql_benches::suite134_workloads(xt);
    let grad = TapeScope::gradient_from(yt);
    for k in 0..4 {
        assert!((grad.gradient(xt[k]) - y_dual.d[k]).abs() < 1e-9);
    }
    drop(guard);
    let h = 1e-5_f64;
    for k in 0..4 {
        let mut xp = x0;
        let mut xm = x0;
        xp[k] += h;
        xm[k] -= h;
        let fd =
            (ql_benches::suite134_workloads(xp) - ql_benches::suite134_workloads(xm)) / (2.0 * h);
        assert!((fd - y_dual.d[k]).abs() < 1e-4);
    }
    assert_eq!(ql_benches::SUITE_COUNT, 150);
    let row = ql_benches::benchmark_monfort_pegoraro_switching_varma_term_structure_loncarski_ter_horst_veld_convertible_arbitrage_delta_norden_weber_stock_cds_bond_co_movement_lead_keller_ressel_muhle_karbe_variance_option_asymptotics_de_prisco_rosen_stochastic_exposure_bridge_cva_swindle_generation_stack_multi_fuel_spread_melvin_taylor_fx_crisis_liquidity_carry_drawdown_zvan_forsyth_vetzal_penalty_pde_discrete_barrier_ferguson_shockley_debt_proxy_beta_anomaly_harris_minimum_tick_size_discrete_spread_depth_brandt_diebold_no_arbitrage_range_covariance_hall_capital_accumulation_intangible_tobin_q_sdf(1);
    assert!(row.parity_ok && row.max_abs_diff < 1e-4);
}

#[test]
fn suite135_and_invariants() {
    use ql_ad::{Dual, Dual2, TapeScope};
    let x0 = [0.5_f64, 0.4, 0.3, 0.6];
    let x: [Dual<4>; 4] = [
        Dual::variable(x0[0], 0),
        Dual::variable(x0[1], 1),
        Dual::variable(x0[2], 2),
        Dual::variable(x0[3], 3),
    ];
    let y_dual = ql_benches::suite135_workloads(x);
    assert!(y_dual.val.is_finite());
    assert!(y_dual.d.iter().all(|v| v.abs() > 1e-9));
    let x2: [Dual2<4>; 4] = [
        Dual2::variable(x0[0], 0),
        Dual2::variable(x0[1], 1),
        Dual2::variable(x0[2], 2),
        Dual2::variable(x0[3], 3),
    ];
    let y_dual2 = ql_benches::suite135_workloads(x2);
    assert!((y_dual.val - y_dual2.val).abs() < 1e-12);
    for k in 0..4 {
        assert!((y_dual.d[k] - y_dual2.d1[k]).abs() < 1e-9);
    }
    let guard = TapeScope::guard();
    let xt = TapeScope::with_active(|t| {
        [
            t.variable(x0[0]),
            t.variable(x0[1]),
            t.variable(x0[2]),
            t.variable(x0[3]),
        ]
    });
    let yt = ql_benches::suite135_workloads(xt);
    let grad = TapeScope::gradient_from(yt);
    for k in 0..4 {
        assert!((grad.gradient(xt[k]) - y_dual.d[k]).abs() < 1e-9);
    }
    drop(guard);
    let h = 1e-5_f64;
    for k in 0..4 {
        let mut xp = x0;
        let mut xm = x0;
        xp[k] += h;
        xm[k] -= h;
        let fd =
            (ql_benches::suite135_workloads(xp) - ql_benches::suite135_workloads(xm)) / (2.0 * h);
        assert!((fd - y_dual.d[k]).abs() < 1e-4);
    }
    assert_eq!(ql_benches::SUITE_COUNT, 150);
    let row = ql_benches::benchmark_furfine_interbank_overnight_credit_tiering_lacour_little_borrower_credit_migration_prepayment_tarashev_zhu_correlation_misspecification_cdo_tranche_durrleman_spot_dynamics_local_implied_vol_surface_skoglund_chen_collateralized_wrong_way_risk_cva_carter_rausser_schmitz_systematic_hedging_backwardation_frankel_froot_chartist_fundamentalist_fx_dynamics_bernard_li_locally_capped_cliquet_convexity_cvitanic_karatzas_convex_duality_constrained_portfolio_chakravarty_medium_size_stealth_trading_price_impact_huang_tauchen_relative_jump_contribution_z_statistic_storesletten_telmer_yaron_countercyclical_idiosyncratic_olg_sdf(1);
    assert!(row.parity_ok && row.max_abs_diff < 1e-4);
}

#[test]
fn suite136_and_invariants() {
    use ql_ad::{Dual, Dual2, TapeScope};
    let x0 = [0.5_f64, 0.4, 0.3, 0.6];
    let x: [Dual<4>; 4] = [
        Dual::variable(x0[0], 0),
        Dual::variable(x0[1], 1),
        Dual::variable(x0[2], 2),
        Dual::variable(x0[3], 3),
    ];
    let y_dual = ql_benches::suite136_workloads(x);
    assert!(y_dual.val.is_finite());
    assert!(y_dual.d.iter().all(|v| v.abs() > 1e-9));
    let x2: [Dual2<4>; 4] = [
        Dual2::variable(x0[0], 0),
        Dual2::variable(x0[1], 1),
        Dual2::variable(x0[2], 2),
        Dual2::variable(x0[3], 3),
    ];
    let y_dual2 = ql_benches::suite136_workloads(x2);
    assert!((y_dual.val - y_dual2.val).abs() < 1e-12);
    for k in 0..4 {
        assert!((y_dual.d[k] - y_dual2.d1[k]).abs() < 1e-9);
    }
    let guard = TapeScope::guard();
    let xt = TapeScope::with_active(|t| {
        [
            t.variable(x0[0]),
            t.variable(x0[1]),
            t.variable(x0[2]),
            t.variable(x0[3]),
        ]
    });
    let yt = ql_benches::suite136_workloads(xt);
    let grad = TapeScope::gradient_from(yt);
    for k in 0..4 {
        assert!((grad.gradient(xt[k]) - y_dual.d[k]).abs() < 1e-9);
    }
    drop(guard);
    let h = 1e-5_f64;
    for k in 0..4 {
        let mut xp = x0;
        let mut xm = x0;
        xp[k] += h;
        xm[k] -= h;
        let fd =
            (ql_benches::suite136_workloads(xp) - ql_benches::suite136_workloads(xm)) / (2.0 * h);
        assert!((fd - y_dual.d[k]).abs() < 1e-4);
    }
    assert_eq!(ql_benches::SUITE_COUNT, 150);
    let row = ql_benches::benchmark_ang_piazzesi_wei_yield_curve_gdp_growth_forecast_sarkar_hong_callable_corporate_bond_effective_duration_jorion_zhang_intra_industry_cds_credit_contagion_jacquier_roome_forward_start_implied_vol_asymptotics_redon_stochastic_hazard_exposure_wrong_way_cva_emery_liu_cointegrated_spark_spread_mean_reversion_sarno_valente_time_varying_fundamentals_fx_selection_jeannin_pistorius_wiener_hopf_levy_barrier_greeks_gordy_juneja_nested_simulation_portfolio_risk_allocation_madhavan_cheng_upstairs_downstairs_block_liquidity_mcaleer_medeiros_multiple_regime_smooth_transition_har_mankiw_zeldes_stockholder_consumption_segmentation_sdf(1);
    assert!(row.parity_ok && row.max_abs_diff < 1e-4);
}

#[test]
fn suite137_and_invariants() {
    use ql_ad::{Dual, Dual2, TapeScope};
    let x0 = [0.5_f64, 0.4, 0.3, 0.6];
    let x: [Dual<4>; 4] = [
        Dual::variable(x0[0], 0),
        Dual::variable(x0[1], 1),
        Dual::variable(x0[2], 2),
        Dual::variable(x0[3], 3),
    ];
    let y_dual = ql_benches::suite137_workloads(x);
    assert!(y_dual.val.is_finite());
    assert!(y_dual.d.iter().all(|v| v.abs() > 1e-9));
    let x2: [Dual2<4>; 4] = [
        Dual2::variable(x0[0], 0),
        Dual2::variable(x0[1], 1),
        Dual2::variable(x0[2], 2),
        Dual2::variable(x0[3], 3),
    ];
    let y_dual2 = ql_benches::suite137_workloads(x2);
    assert!((y_dual.val - y_dual2.val).abs() < 1e-12);
    for k in 0..4 {
        assert!((y_dual.d[k] - y_dual2.d1[k]).abs() < 1e-9);
    }
    let guard = TapeScope::guard();
    let xt = TapeScope::with_active(|t| {
        [
            t.variable(x0[0]),
            t.variable(x0[1]),
            t.variable(x0[2]),
            t.variable(x0[3]),
        ]
    });
    let yt = ql_benches::suite137_workloads(xt);
    let grad = TapeScope::gradient_from(yt);
    for k in 0..4 {
        assert!((grad.gradient(xt[k]) - y_dual.d[k]).abs() < 1e-9);
    }
    drop(guard);
    let h = 1e-5_f64;
    for k in 0..4 {
        let mut xp = x0;
        let mut xm = x0;
        xp[k] += h;
        xm[k] -= h;
        let fd =
            (ql_benches::suite137_workloads(xp) - ql_benches::suite137_workloads(xm)) / (2.0 * h);
        assert!((fd - y_dual.d[k]).abs() < 1e-4);
    }
    assert_eq!(ql_benches::SUITE_COUNT, 150);
    let row = ql_benches::benchmark_poole_whitesell_corridor_reserve_demand_green_shoven_interest_rate_lock_in_mortgage_duration_chapovsky_rennie_tavares_stochastic_intensity_cdo_ren_madan_qian_calibrated_local_stochastic_vol_sorensen_bollier_swap_default_replacement_cva_heinkel_howe_hughes_commodity_convenience_yield_jeanne_rose_noise_trader_exchange_rate_regime_ballotta_haberman_floating_ratchet_annuity_cliquet_heaton_lucas_background_income_risk_portfolio_choice_seppi_upstairs_block_market_equilibrium_price_impact_gobbi_mancini_semimartingale_jump_truncation_covariation_campbell_mankiw_rule_of_thumb_consumption_sdf(1);
    assert!(row.parity_ok && row.max_abs_diff < 1e-4);
}

#[test]
fn suite138_and_invariants() {
    use ql_ad::{Dual, Dual2, TapeScope};
    let x0 = [0.5_f64, 0.4, 0.3, 0.6];
    let x: [Dual<4>; 4] = [
        Dual::variable(x0[0], 0),
        Dual::variable(x0[1], 1),
        Dual::variable(x0[2], 2),
        Dual::variable(x0[3], 3),
    ];
    let y_dual = ql_benches::suite138_workloads(x);
    assert!(y_dual.val.is_finite());
    assert!(y_dual.d.iter().all(|v| v.abs() > 1e-9));
    let x2: [Dual2<4>; 4] = [
        Dual2::variable(x0[0], 0),
        Dual2::variable(x0[1], 1),
        Dual2::variable(x0[2], 2),
        Dual2::variable(x0[3], 3),
    ];
    let y_dual2 = ql_benches::suite138_workloads(x2);
    assert!((y_dual.val - y_dual2.val).abs() < 1e-12);
    for k in 0..4 {
        assert!((y_dual.d[k] - y_dual2.d1[k]).abs() < 1e-9);
    }
    let guard = TapeScope::guard();
    let xt = TapeScope::with_active(|t| {
        [
            t.variable(x0[0]),
            t.variable(x0[1]),
            t.variable(x0[2]),
            t.variable(x0[3]),
        ]
    });
    let yt = ql_benches::suite138_workloads(xt);
    let grad = TapeScope::gradient_from(yt);
    for k in 0..4 {
        assert!((grad.gradient(xt[k]) - y_dual.d[k]).abs() < 1e-9);
    }
    drop(guard);
    let h = 1e-5_f64;
    for k in 0..4 {
        let mut xp = x0;
        let mut xm = x0;
        xp[k] += h;
        xm[k] -= h;
        let fd =
            (ql_benches::suite138_workloads(xp) - ql_benches::suite138_workloads(xm)) / (2.0 * h);
        assert!((fd - y_dual.d[k]).abs() < 1e-4);
    }
    assert_eq!(ql_benches::SUITE_COUNT, 150);
    let row = ql_benches::benchmark_bernanke_reinhart_sack_monetary_policy_alternatives_yield_choi_getmansky_tookes_convertible_arbitrage_liquidity_das_hanouna_sarin_accounting_transparency_cds_spread_howison_rafailidis_rasmussen_volatility_derivatives_pde_li_mercurio_jumping_with_default_wrong_way_cva_caldana_fusai_characteristic_function_spread_option_froot_ramadorai_institutional_cross_border_fx_flow_gobet_euler_scheme_killed_diffusion_barrier_campbell_polk_vuolteenaho_growth_or_glamour_beta_barclay_warner_stealth_trading_medium_lot_concentration_barndorff_nielsen_shephard_winkel_levy_multipower_variation_abel_catching_up_with_the_joneses_habit_sdf(1);
    assert!(row.parity_ok && row.max_abs_diff < 1e-4);
}

#[test]
fn suite139_and_invariants() {
    use ql_ad::{Dual, Dual2, TapeScope};
    let x0 = [0.5_f64, 0.4, 0.3, 0.6];
    let x: [Dual<4>; 4] = [
        Dual::variable(x0[0], 0),
        Dual::variable(x0[1], 1),
        Dual::variable(x0[2], 2),
        Dual::variable(x0[3], 3),
    ];
    let y_dual = ql_benches::suite139_workloads(x);
    assert!(y_dual.val.is_finite());
    assert!(y_dual.d.iter().all(|v| v.abs() > 1e-9));
    let x2: [Dual2<4>; 4] = [
        Dual2::variable(x0[0], 0),
        Dual2::variable(x0[1], 1),
        Dual2::variable(x0[2], 2),
        Dual2::variable(x0[3], 3),
    ];
    let y_dual2 = ql_benches::suite139_workloads(x2);
    assert!((y_dual.val - y_dual2.val).abs() < 1e-12);
    for k in 0..4 {
        assert!((y_dual.d[k] - y_dual2.d1[k]).abs() < 1e-9);
    }
    let guard = TapeScope::guard();
    let xt = TapeScope::with_active(|t| {
        [
            t.variable(x0[0]),
            t.variable(x0[1]),
            t.variable(x0[2]),
            t.variable(x0[3]),
        ]
    });
    let yt = ql_benches::suite139_workloads(xt);
    let grad = TapeScope::gradient_from(yt);
    for k in 0..4 {
        assert!((grad.gradient(xt[k]) - y_dual.d[k]).abs() < 1e-9);
    }
    drop(guard);
    let h = 1e-5_f64;
    for k in 0..4 {
        let mut xp = x0;
        let mut xm = x0;
        xp[k] += h;
        xm[k] -= h;
        let fd =
            (ql_benches::suite139_workloads(xp) - ql_benches::suite139_workloads(xm)) / (2.0 * h);
        assert!((fd - y_dual.d[k]).abs() < 1e-4);
    }
    assert_eq!(ql_benches::SUITE_COUNT, 150);
    let row = ql_benches::benchmark_carpenter_demiralp_liquidity_effect_reserve_balances_titman_torous_commercial_mortgage_contingent_claims_finger_one_factor_creditmetrics_cdo_granularity_antonov_konikov_spector_free_boundary_sabr_smile_jarrow_yu_primary_secondary_contagion_counterparty_cva_kolb_is_normal_backwardation_normal_commodity_futures_mancini_griffoli_ranaldo_excess_liquidity_fx_swap_cip_haastrecht_lord_pelsser_schrager_stochastic_rate_vol_cliquet_viceira_labor_income_retirement_portfolio_choice_saar_institutional_order_flow_search_price_impact_mykland_zhang_econometrics_of_high_frequency_data_anova_gali_keeping_up_with_the_joneses_consumption_externalities_sdf(1);
    assert!(row.parity_ok && row.max_abs_diff < 1e-4);
}

#[test]
fn suite140_and_invariants() {
    use ql_ad::{Dual, Dual2, TapeScope};
    let x0 = [0.5_f64, 0.4, 0.3, 0.6];
    let x: [Dual<4>; 4] = [
        Dual::variable(x0[0], 0),
        Dual::variable(x0[1], 1),
        Dual::variable(x0[2], 2),
        Dual::variable(x0[3], 3),
    ];
    let y_dual = ql_benches::suite140_workloads(x);
    assert!(y_dual.val.is_finite());
    assert!(y_dual.d.iter().all(|v| v.abs() > 1e-9));
    let x2: [Dual2<4>; 4] = [
        Dual2::variable(x0[0], 0),
        Dual2::variable(x0[1], 1),
        Dual2::variable(x0[2], 2),
        Dual2::variable(x0[3], 3),
    ];
    let y_dual2 = ql_benches::suite140_workloads(x2);
    assert!((y_dual.val - y_dual2.val).abs() < 1e-12);
    for k in 0..4 {
        assert!((y_dual.d[k] - y_dual2.d1[k]).abs() < 1e-9);
    }
    let guard = TapeScope::guard();
    let xt = TapeScope::with_active(|t| {
        [
            t.variable(x0[0]),
            t.variable(x0[1]),
            t.variable(x0[2]),
            t.variable(x0[3]),
        ]
    });
    let yt = ql_benches::suite140_workloads(xt);
    let grad = TapeScope::gradient_from(yt);
    for k in 0..4 {
        assert!((grad.gradient(xt[k]) - y_dual.d[k]).abs() < 1e-9);
    }
    drop(guard);
    let h = 1e-5_f64;
    for k in 0..4 {
        let mut xp = x0;
        let mut xm = x0;
        xp[k] += h;
        xm[k] -= h;
        let fd =
            (ql_benches::suite140_workloads(xp) - ql_benches::suite140_workloads(xm)) / (2.0 * h);
        assert!((fd - y_dual.d[k]).abs() < 1e-4);
    }
    assert_eq!(ql_benches::SUITE_COUNT, 150);
    let row = ql_benches::benchmark_kuttner_monetary_policy_surprises_bill_bond_yield_bliss_ronn_callable_treasury_implied_volatility_spread_nashikkar_subrahmanyam_mahanti_latent_liquidity_cds_basis_swishchuk_markov_modulated_stochastic_vol_variance_swap_biffis_blake_pitotti_sun_collateralized_longevity_swap_cva_alexander_cointegration_tracking_commodity_spread_mark_exchange_rate_fundamentals_long_horizon_predictability_pelsser_analytical_contour_double_barrier_option_kalkbrener_axiomatic_capital_allocation_coherent_risk_chan_lakonishok_institutional_trade_package_price_impact_kristensen_nonparametric_filtered_spot_volatility_cecchetti_lam_mark_markov_switching_dividend_sdf(1);
    assert!(row.parity_ok && row.max_abs_diff < 1e-4);
}

#[test]
fn suite141_and_invariants() {
    use ql_ad::{Dual, Dual2, TapeScope};
    let x0 = [0.5_f64, 0.4, 0.3, 0.6];
    let x: [Dual<4>; 4] = [
        Dual::variable(x0[0], 0),
        Dual::variable(x0[1], 1),
        Dual::variable(x0[2], 2),
        Dual::variable(x0[3], 3),
    ];
    let y_dual = ql_benches::suite141_workloads(x);
    assert!(y_dual.val.is_finite());
    assert!(y_dual.d.iter().all(|v| v.abs() > 1e-9));
    let x2: [Dual2<4>; 4] = [
        Dual2::variable(x0[0], 0),
        Dual2::variable(x0[1], 1),
        Dual2::variable(x0[2], 2),
        Dual2::variable(x0[3], 3),
    ];
    let y_dual2 = ql_benches::suite141_workloads(x2);
    assert!((y_dual.val - y_dual2.val).abs() < 1e-12);
    for k in 0..4 {
        assert!((y_dual.d[k] - y_dual2.d1[k]).abs() < 1e-9);
    }
    let guard = TapeScope::guard();
    let xt = TapeScope::with_active(|t| {
        [
            t.variable(x0[0]),
            t.variable(x0[1]),
            t.variable(x0[2]),
            t.variable(x0[3]),
        ]
    });
    let yt = ql_benches::suite141_workloads(xt);
    let grad = TapeScope::gradient_from(yt);
    for k in 0..4 {
        assert!((grad.gradient(xt[k]) - y_dual.d[k]).abs() < 1e-9);
    }
    drop(guard);
    let h = 1e-5_f64;
    for k in 0..4 {
        let mut xp = x0;
        let mut xm = x0;
        xp[k] += h;
        xm[k] -= h;
        let fd =
            (ql_benches::suite141_workloads(xp) - ql_benches::suite141_workloads(xm)) / (2.0 * h);
        assert!((fd - y_dual.d[k]).abs() < 1e-4);
    }
    assert_eq!(ql_benches::SUITE_COUNT, 150);
    let row = ql_benches::benchmark_bartolini_bertola_prati_day_to_day_monetary_policy_fed_funds_caplin_freeman_tracy_collateral_damage_regional_mbs_refinancing_mortensen_intensity_gamma_structural_cdo_tranche_castagna_mercurio_consistent_vanna_volga_fx_smile_picoult_calibrated_loan_equivalent_exposure_cva_wright_williams_welfare_effects_commodity_storage_taylor_peel_sarno_nonlinear_mean_reversion_real_exchange_rate_bacinello_millossovich_olivieri_pitacco_surrender_ratchet_cliquet_benzoni_collin_dufresne_goldstein_cointegrated_labor_income_portfolio_chordia_subrahmanyam_order_imbalance_autocorrelation_return_veraart_realized_multipower_variation_stochastic_volatility_backus_routledge_zin_exotic_preferences_ambiguity_sdf(1);
    assert!(row.parity_ok && row.max_abs_diff < 1e-4);
}

#[test]
fn suite142_and_invariants() {
    use ql_ad::{Dual, Dual2, TapeScope};
    let x0 = [0.5_f64, 0.4, 0.3, 0.6];
    let x: [Dual<4>; 4] = [
        Dual::variable(x0[0], 0),
        Dual::variable(x0[1], 1),
        Dual::variable(x0[2], 2),
        Dual::variable(x0[3], 3),
    ];
    let y_dual = ql_benches::suite142_workloads(x);
    assert!(y_dual.val.is_finite());
    assert!(y_dual.d.iter().all(|v| v.abs() > 1e-9));
    let x2: [Dual2<4>; 4] = [
        Dual2::variable(x0[0], 0),
        Dual2::variable(x0[1], 1),
        Dual2::variable(x0[2], 2),
        Dual2::variable(x0[3], 3),
    ];
    let y_dual2 = ql_benches::suite142_workloads(x2);
    assert!((y_dual.val - y_dual2.val).abs() < 1e-12);
    for k in 0..4 {
        assert!((y_dual.d[k] - y_dual2.d1[k]).abs() < 1e-9);
    }
    let guard = TapeScope::guard();
    let xt = TapeScope::with_active(|t| {
        [
            t.variable(x0[0]),
            t.variable(x0[1]),
            t.variable(x0[2]),
            t.variable(x0[3]),
        ]
    });
    let yt = ql_benches::suite142_workloads(xt);
    let grad = TapeScope::gradient_from(yt);
    for k in 0..4 {
        assert!((grad.gradient(xt[k]) - y_dual.d[k]).abs() < 1e-9);
    }
    drop(guard);
    let h = 1e-5_f64;
    for k in 0..4 {
        let mut xp = x0;
        let mut xm = x0;
        xp[k] += h;
        xm[k] -= h;
        let fd =
            (ql_benches::suite142_workloads(xp) - ql_benches::suite142_workloads(xm)) / (2.0 * h);
        assert!((fd - y_dual.d[k]).abs() < 1e-4);
    }
    assert_eq!(ql_benches::SUITE_COUNT, 150);
    let row = ql_benches::benchmark_fleming_remolona_macro_announcement_yield_curve_response_green_risk_shifting_convertible_warrant_debt_bai_wu_firm_fundamentals_anchored_cds_spread_elliott_siu_chan_regime_switching_heston_volatility_swap_cooper_mello_risky_swap_wealth_transfer_default_spread_routledge_seppi_spatt_equilibrium_spark_spread_storage_bekaert_hodrick_predictable_fx_forward_excess_return_figlewski_gao_adaptive_mesh_barrier_option_lehmann_modest_apt_factor_mimicking_portfolio_dufour_engle_waiting_time_duration_price_impact_lee_hannig_infinite_activity_levy_small_jump_test_weil_kreps_porteus_nonexpected_utility_risk_free_puzzle_sdf(1);
    assert!(row.parity_ok && row.max_abs_diff < 1e-4);
}

#[test]
fn suite143_and_invariants() {
    use ql_ad::{Dual, Dual2, TapeScope};
    let x0 = [0.5_f64, 0.4, 0.3, 0.6];
    let x: [Dual<4>; 4] = [
        Dual::variable(x0[0], 0),
        Dual::variable(x0[1], 1),
        Dual::variable(x0[2], 2),
        Dual::variable(x0[3], 3),
    ];
    let y_dual = ql_benches::suite143_workloads(x);
    assert!(y_dual.val.is_finite());
    assert!(y_dual.d.iter().all(|v| v.abs() > 1e-9));
    let x2: [Dual2<4>; 4] = [
        Dual2::variable(x0[0], 0),
        Dual2::variable(x0[1], 1),
        Dual2::variable(x0[2], 2),
        Dual2::variable(x0[3], 3),
    ];
    let y_dual2 = ql_benches::suite143_workloads(x2);
    assert!((y_dual.val - y_dual2.val).abs() < 1e-12);
    for k in 0..4 {
        assert!((y_dual.d[k] - y_dual2.d1[k]).abs() < 1e-9);
    }
    let guard = TapeScope::guard();
    let xt = TapeScope::with_active(|t| {
        [
            t.variable(x0[0]),
            t.variable(x0[1]),
            t.variable(x0[2]),
            t.variable(x0[3]),
        ]
    });
    let yt = ql_benches::suite143_workloads(xt);
    let grad = TapeScope::gradient_from(yt);
    for k in 0..4 {
        assert!((grad.gradient(xt[k]) - y_dual.d[k]).abs() < 1e-9);
    }
    drop(guard);
    let h = 1e-5_f64;
    for k in 0..4 {
        let mut xp = x0;
        let mut xm = x0;
        xp[k] += h;
        xm[k] -= h;
        let fd =
            (ql_benches::suite143_workloads(xp) - ql_benches::suite143_workloads(xm)) / (2.0 * h);
        assert!((fd - y_dual.d[k]).abs() < 1e-4);
    }
    assert_eq!(ql_benches::SUITE_COUNT, 150);
    let row = ql_benches::benchmark_ashcraft_mcandrews_skeie_precautionary_reserves_interbank_hendershott_van_order_contingent_claims_mortgage_refinancing_pykhtin_multi_factor_gaussian_copula_granularity_cdo_fouque_lorig_sircar_second_order_multiscale_vol_smile_lipton_sepp_structural_correlated_jump_cds_cva_working_supply_of_storage_negative_cost_carry_curve_dumas_spatially_separated_shipping_cost_real_fx_bauer_kling_russ_universal_variable_annuity_gmb_ratchet_wachter_exact_complete_market_mean_reverting_allocation_keim_madhavan_upstairs_block_information_leakage_impact_todorov_multipower_characteristic_jump_stochastic_vol_constantinides_internal_habit_persistence_equity_puzzle_sdf(1);
    assert!(row.parity_ok && row.max_abs_diff < 1e-4);
}

#[test]
fn suite144_and_invariants() {
    use ql_ad::{Dual, Dual2, TapeScope};
    let x0 = [0.5_f64, 0.4, 0.3, 0.6];
    let x: [Dual<4>; 4] = [
        Dual::variable(x0[0], 0),
        Dual::variable(x0[1], 1),
        Dual::variable(x0[2], 2),
        Dual::variable(x0[3], 3),
    ];
    let y_dual = ql_benches::suite144_workloads(x);
    assert!(y_dual.val.is_finite());
    assert!(y_dual.d.iter().all(|v| v.abs() > 1e-9));
    let x2: [Dual2<4>; 4] = [
        Dual2::variable(x0[0], 0),
        Dual2::variable(x0[1], 1),
        Dual2::variable(x0[2], 2),
        Dual2::variable(x0[3], 3),
    ];
    let y_dual2 = ql_benches::suite144_workloads(x2);
    assert!((y_dual.val - y_dual2.val).abs() < 1e-12);
    for k in 0..4 {
        assert!((y_dual.d[k] - y_dual2.d1[k]).abs() < 1e-9);
    }
    let guard = TapeScope::guard();
    let xt = TapeScope::with_active(|t| {
        [
            t.variable(x0[0]),
            t.variable(x0[1]),
            t.variable(x0[2]),
            t.variable(x0[3]),
        ]
    });
    let yt = ql_benches::suite144_workloads(xt);
    let grad = TapeScope::gradient_from(yt);
    for k in 0..4 {
        assert!((grad.gradient(xt[k]) - y_dual.d[k]).abs() < 1e-9);
    }
    drop(guard);
    let h = 1e-5_f64;
    for k in 0..4 {
        let mut xp = x0;
        let mut xm = x0;
        xp[k] += h;
        xm[k] -= h;
        let fd =
            (ql_benches::suite144_workloads(xp) - ql_benches::suite144_workloads(xm)) / (2.0 * h);
        assert!((fd - y_dual.d[k]).abs() < 1e-4);
    }
    assert_eq!(ql_benches::SUITE_COUNT, 150);
    let row = ql_benches::benchmark_balduzzi_bertola_foresi_target_change_term_structure_vu_nonconvertible_bond_call_delay_wealth_transfer_qiu_yu_endogenous_dealer_depth_cds_liquidity_bernard_cui_discrete_sampling_variance_swap_asymptotics_hull_white_fva_dva_funding_spread_irrelevance_wedge_borovkova_geman_seasonal_forward_curve_commodity_spread_flood_rose_virtual_fundamentals_exchange_rate_regime_carr_protected_paris_corridor_barrier_extension_cherny_weighted_var_concave_distortion_capital_allocation_jones_kaul_lipson_trade_frequency_versus_size_volatility_zhang_multiscale_realized_volatility_efficient_estimator_labadie_stochastic_inflation_cash_in_advance_equity_premium_sdf(1);
    assert!(row.parity_ok && row.max_abs_diff < 1e-4);
}

#[test]
fn suite145_and_invariants() {
    use ql_ad::{Dual, Dual2, TapeScope};
    let x0 = [0.5_f64, 0.4, 0.3, 0.6];
    let x: [Dual<4>; 4] = [
        Dual::variable(x0[0], 0),
        Dual::variable(x0[1], 1),
        Dual::variable(x0[2], 2),
        Dual::variable(x0[3], 3),
    ];
    let y_dual = ql_benches::suite145_workloads(x);
    assert!(y_dual.val.is_finite());
    assert!(y_dual.d.iter().all(|v| v.abs() > 1e-9));
    let x2: [Dual2<4>; 4] = [
        Dual2::variable(x0[0], 0),
        Dual2::variable(x0[1], 1),
        Dual2::variable(x0[2], 2),
        Dual2::variable(x0[3], 3),
    ];
    let y_dual2 = ql_benches::suite145_workloads(x2);
    assert!((y_dual.val - y_dual2.val).abs() < 1e-12);
    for k in 0..4 {
        assert!((y_dual.d[k] - y_dual2.d1[k]).abs() < 1e-9);
    }
    let guard = TapeScope::guard();
    let xt = TapeScope::with_active(|t| {
        [
            t.variable(x0[0]),
            t.variable(x0[1]),
            t.variable(x0[2]),
            t.variable(x0[3]),
        ]
    });
    let yt = ql_benches::suite145_workloads(xt);
    let grad = TapeScope::gradient_from(yt);
    for k in 0..4 {
        assert!((grad.gradient(xt[k]) - y_dual.d[k]).abs() < 1e-9);
    }
    drop(guard);
    let h = 1e-5_f64;
    for k in 0..4 {
        let mut xp = x0;
        let mut xm = x0;
        xp[k] += h;
        xm[k] -= h;
        let fd =
            (ql_benches::suite145_workloads(xp) - ql_benches::suite145_workloads(xm)) / (2.0 * h);
        assert!((fd - y_dual.d[k]).abs() < 1e-4);
    }
    assert_eq!(ql_benches::SUITE_COUNT, 150);
    let row = ql_benches::benchmark_demiralp_preslopsky_whitesell_fed_funds_intraday_regime_constantinides_competitive_block_warrant_conversion_gordy_asymptotic_single_risk_factor_portfolio_invariant_cdo_derman_kani_stochastic_implied_tree_surface_drift_huge_lando_rating_based_two_sided_swap_credit_hirshleifer_producer_quantity_risk_futures_premium_obstfeld_rogoff_redux_net_foreign_asset_exchange_rate_tanskanen_lukkarinen_participating_bonus_ratchet_cliquet_barberis_parameter_uncertainty_predictable_long_run_allocation_holthausen_leftwich_mayers_block_speed_permanent_temporary_curci_corsi_discrete_sine_transform_realized_volatility_jermann_production_capital_adjustment_habit_sdf(1);
    assert!(row.parity_ok && row.max_abs_diff < 1e-4);
}

#[test]
fn suite146_and_invariants() {
    use ql_ad::{Dual, Dual2, TapeScope};
    let x0 = [0.5_f64, 0.4, 0.3, 0.6];
    let x: [Dual<4>; 4] = [
        Dual::variable(x0[0], 0),
        Dual::variable(x0[1], 1),
        Dual::variable(x0[2], 2),
        Dual::variable(x0[3], 3),
    ];
    let y_dual = ql_benches::suite146_workloads(x);
    assert!(y_dual.val.is_finite());
    assert!(y_dual.d.iter().all(|v| v.abs() > 1e-9));
    let x2: [Dual2<4>; 4] = [
        Dual2::variable(x0[0], 0),
        Dual2::variable(x0[1], 1),
        Dual2::variable(x0[2], 2),
        Dual2::variable(x0[3], 3),
    ];
    let y_dual2 = ql_benches::suite146_workloads(x2);
    assert!((y_dual.val - y_dual2.val).abs() < 1e-12);
    for k in 0..4 {
        assert!((y_dual.d[k] - y_dual2.d1[k]).abs() < 1e-9);
    }
    let guard = TapeScope::guard();
    let xt = TapeScope::with_active(|t| {
        [
            t.variable(x0[0]),
            t.variable(x0[1]),
            t.variable(x0[2]),
            t.variable(x0[3]),
        ]
    });
    let yt = ql_benches::suite146_workloads(xt);
    let grad = TapeScope::gradient_from(yt);
    for k in 0..4 {
        assert!((grad.gradient(xt[k]) - y_dual.d[k]).abs() < 1e-9);
    }
    drop(guard);
    let h = 1e-5_f64;
    for k in 0..4 {
        let mut xp = x0;
        let mut xm = x0;
        xp[k] += h;
        xm[k] -= h;
        let fd =
            (ql_benches::suite146_workloads(xp) - ql_benches::suite146_workloads(xm)) / (2.0 * h);
        assert!((fd - y_dual.d[k]).abs() < 1e-4);
    }
    assert_eq!(ql_benches::SUITE_COUNT, 150);
    let row = ql_benches::benchmark_poole_rasche_thornton_market_anticipation_monetary_policy_ederington_stock_refunding_call_optimal_delay_yield_campbell_taksler_idiosyncratic_equity_volatility_credit_spread_itkin_carr_generalized_power_levy_variance_swap_litzenberger_swap_default_insensitivity_asymmetric_reset_cva_fama_french_business_cycle_metals_inventory_spread_krugman_target_zone_honeymoon_smooth_pasting_fx_band_lo_lee_hui_time_dependent_moving_barrier_mirror_bound_jouini_schachermayer_touzi_law_invariant_inf_convolution_risk_subramanian_jarrow_liquidity_discount_block_execution_horizon_mykland_zhang_anova_diffusion_discretization_volatility_hansen_sargent_tallarini_robust_permanent_income_pricing_sdf(1);
    assert!(row.parity_ok && row.max_abs_diff < 1e-4);
}

#[test]
fn suite147_and_invariants() {
    use ql_ad::{Dual, Dual2, TapeScope};
    let x0 = [0.5_f64, 0.4, 0.3, 0.6];
    let x: [Dual<4>; 4] = [
        Dual::variable(x0[0], 0),
        Dual::variable(x0[1], 1),
        Dual::variable(x0[2], 2),
        Dual::variable(x0[3], 3),
    ];
    let y_dual = ql_benches::suite147_workloads(x);
    assert!(y_dual.val.is_finite());
    assert!(y_dual.d.iter().all(|v| v.abs() > 1e-9));
    let x2: [Dual2<4>; 4] = [
        Dual2::variable(x0[0], 0),
        Dual2::variable(x0[1], 1),
        Dual2::variable(x0[2], 2),
        Dual2::variable(x0[3], 3),
    ];
    let y_dual2 = ql_benches::suite147_workloads(x2);
    assert!((y_dual.val - y_dual2.val).abs() < 1e-12);
    for k in 0..4 {
        assert!((y_dual.d[k] - y_dual2.d1[k]).abs() < 1e-9);
    }
    let guard = TapeScope::guard();
    let xt = TapeScope::with_active(|t| {
        [
            t.variable(x0[0]),
            t.variable(x0[1]),
            t.variable(x0[2]),
            t.variable(x0[3]),
        ]
    });
    let yt = ql_benches::suite147_workloads(xt);
    let grad = TapeScope::gradient_from(yt);
    for k in 0..4 {
        assert!((grad.gradient(xt[k]) - y_dual.d[k]).abs() < 1e-9);
    }
    drop(guard);
    let h = 1e-5_f64;
    for k in 0..4 {
        let mut xp = x0;
        let mut xm = x0;
        xp[k] += h;
        xm[k] -= h;
        let fd =
            (ql_benches::suite147_workloads(xp) - ql_benches::suite147_workloads(xm)) / (2.0 * h);
        assert!((fd - y_dual.d[k]).abs() < 1e-4);
    }
    assert_eq!(ql_benches::SUITE_COUNT, 150);
    let row = ql_benches::benchmark_clouse_dow_discount_window_stigma_fixed_cost_fed_funds_mcconnell_singh_rational_prepayment_cmo_tranche_valuation_gibson_synthetic_cdo_tranche_correlation_leverage_britten_jones_neuberger_option_implied_stochastic_vol_duffie_liu_floating_fixed_credit_spread_swap_wedge_roll_orange_juice_weather_surprise_futures_efficiency_meese_rogoff_out_of_sample_structural_fx_disconnect_persson_aase_guaranteed_minimum_return_life_cliquet_kim_omberg_dynamic_nonmyopic_mean_reverting_allocation_hasbrouck_var_trade_innovation_information_share_patton_volatility_forecast_robust_qlike_mse_loss_alvarez_jermann_endogenous_solvency_constraint_sdf(1);
    assert!(row.parity_ok && row.max_abs_diff < 1e-4);
}

#[test]
fn suite148_and_invariants() {
    use ql_ad::{Dual, Dual2, TapeScope};
    let x0 = [0.5_f64, 0.4, 0.3, 0.6];
    let x: [Dual<4>; 4] = [
        Dual::variable(x0[0], 0),
        Dual::variable(x0[1], 1),
        Dual::variable(x0[2], 2),
        Dual::variable(x0[3], 3),
    ];
    let y_dual = ql_benches::suite148_workloads(x);
    assert!(y_dual.val.is_finite());
    assert!(y_dual.d.iter().all(|v| v.abs() > 1e-9));
    let x2: [Dual2<4>; 4] = [
        Dual2::variable(x0[0], 0),
        Dual2::variable(x0[1], 1),
        Dual2::variable(x0[2], 2),
        Dual2::variable(x0[3], 3),
    ];
    let y_dual2 = ql_benches::suite148_workloads(x2);
    assert!((y_dual.val - y_dual2.val).abs() < 1e-12);
    for k in 0..4 {
        assert!((y_dual.d[k] - y_dual2.d1[k]).abs() < 1e-9);
    }
    let guard = TapeScope::guard();
    let xt = TapeScope::with_active(|t| {
        [
            t.variable(x0[0]),
            t.variable(x0[1]),
            t.variable(x0[2]),
            t.variable(x0[3]),
        ]
    });
    let yt = ql_benches::suite148_workloads(xt);
    let grad = TapeScope::gradient_from(yt);
    for k in 0..4 {
        assert!((grad.gradient(xt[k]) - y_dual.d[k]).abs() < 1e-9);
    }
    drop(guard);
    let h = 1e-5_f64;
    for k in 0..4 {
        let mut xp = x0;
        let mut xm = x0;
        xp[k] += h;
        xm[k] -= h;
        let fd =
            (ql_benches::suite148_workloads(xp) - ql_benches::suite148_workloads(xm)) / (2.0 * h);
        assert!((fd - y_dual.d[k]).abs() < 1e-4);
    }
    assert_eq!(ql_benches::SUITE_COUNT, 150);
    let row = ql_benches::benchmark_backus_zin_reverse_engineering_arma_yield_curve_crabbe_callable_corporate_bond_interest_rate_uncertainty_rutkowski_armstrong_credit_default_swaption_fep_cui_kirkby_nguyen_general_stochastic_vol_discrete_varswap_jarrow_turnbull_defaultable_swap_cross_currency_credit_dempster_hong_spread_option_fast_fourier_transform_svensson_target_zone_realignment_expected_depreciation_drift_hui_time_dependent_black_scholes_barrier_option_fischer_one_sided_moment_coherent_risk_allocation_breen_hodrick_korajczyk_equity_turnover_net_order_flow_impact_ait_sahalia_mykland_effects_of_random_discrete_sampling_sundaresan_intertemporal_habit_formation_consumption_smoothness_sdf(1);
    assert!(row.parity_ok && row.max_abs_diff < 1e-4);
}

#[test]
fn suite149_and_invariants() {
    use ql_ad::{Dual, Dual2, TapeScope};
    let x0 = [0.5_f64, 0.4, 0.3, 0.6];
    let x: [Dual<4>; 4] = [
        Dual::variable(x0[0], 0),
        Dual::variable(x0[1], 1),
        Dual::variable(x0[2], 2),
        Dual::variable(x0[3], 3),
    ];
    let y_dual = ql_benches::suite149_workloads(x);
    assert!(y_dual.val.is_finite());
    assert!(y_dual.d.iter().all(|v| v.abs() > 1e-9));
    let x2: [Dual2<4>; 4] = [
        Dual2::variable(x0[0], 0),
        Dual2::variable(x0[1], 1),
        Dual2::variable(x0[2], 2),
        Dual2::variable(x0[3], 3),
    ];
    let y_dual2 = ql_benches::suite149_workloads(x2);
    assert!((y_dual.val - y_dual2.val).abs() < 1e-12);
    for k in 0..4 {
        assert!((y_dual.d[k] - y_dual2.d1[k]).abs() < 1e-9);
    }
    let guard = TapeScope::guard();
    let xt = TapeScope::with_active(|t| {
        [
            t.variable(x0[0]),
            t.variable(x0[1]),
            t.variable(x0[2]),
            t.variable(x0[3]),
        ]
    });
    let yt = ql_benches::suite149_workloads(xt);
    let grad = TapeScope::gradient_from(yt);
    for k in 0..4 {
        assert!((grad.gradient(xt[k]) - y_dual.d[k]).abs() < 1e-9);
    }
    drop(guard);
    let h = 1e-5_f64;
    for k in 0..4 {
        let mut xp = x0;
        let mut xm = x0;
        xp[k] += h;
        xm[k] -= h;
        let fd =
            (ql_benches::suite149_workloads(xp) - ql_benches::suite149_workloads(xm)) / (2.0 * h);
        assert!((fd - y_dual.d[k]).abs() < 1e-4);
    }
    assert_eq!(ql_benches::SUITE_COUNT, 150);
    let row = ql_benches::benchmark_ho_saunders_dealer_interest_rate_margin_interbank_spread_mikkelson_convertible_debt_forced_conversion_signaling_frey_mcneil_dependent_defaults_latent_variable_cdo_rubinstein_implied_binomial_tree_edgeworth_smile_titman_asymmetric_information_defaultable_swap_choice_dusak_commodity_futures_systematic_capm_risk_premium_dornbusch_sticky_price_exchange_rate_overshooting_boyle_schwartz_equity_linked_life_insurance_guarantee_cliquet_brennan_schwartz_lagnado_strategic_asset_allocation_easley_ohara_trade_size_adverse_selection_separating_equilibrium_barndorff_nielsen_shephard_realized_volatility_error_clt_mankiw_idiosyncratic_shock_concentration_equity_premium_sdf(1);
    assert!(row.parity_ok && row.max_abs_diff < 1e-4);
}

#[test]
fn suite150_and_invariants() {
    let x = [0.5_f64, 0.4, 0.3, 0.6];
    let xd = [
        ql_ad::Dual::<4>::variable(x[0], 0),
        ql_ad::Dual::<4>::variable(x[1], 1),
        ql_ad::Dual::<4>::variable(x[2], 2),
        ql_ad::Dual::<4>::variable(x[3], 3),
    ];
    let y = ql_benches::suite150_workloads(xd);
    assert!(y.val.is_finite());
    for d in y.d {
        assert!(d.abs() > 1e-9);
    }
    assert_eq!(ql_benches::SUITE_COUNT, 150);
}
