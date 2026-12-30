use ql_ad::{Dual, Dual2, Real, TapeScope, TapeVar};
use ql_xva::*;

fn sec_sbm_delta_only_bucket<T: Real>(
    bucket_id: u8,
    delta_sensitivities: Vec<T>,
    delta_risk_weights: Vec<f64>,
    intra_bucket_corr: Vec<Vec<f64>>,
) -> FrtbSecSbmBucket<T> {
    FrtbSecSbmBucket {
        bucket_id,
        delta_sensitivities,
        delta_risk_weights,
        vega_sensitivities: vec![],
        vega_risk_weights: vec![],
        curvature_up_pnl: vec![],
        curvature_down_pnl: vec![],
        curvature_shock_weights: vec![],
        intra_bucket_corr,
        vega_intra_bucket_corr: None,
    }
}

fn build_ctp_sbm_spec<T: Real>([x0, x1, x2]: [T; 3], corr_ctp: &[Vec<f64>]) -> FrtbSecSbmSpec<T> {
    FrtbSecSbmSpec {
        risk_class: FrtbSecSbmRiskClass::CsrSecCtp,
        buckets: vec![
            FrtbSecSbmBucket {
                bucket_id: 4,
                delta_sensitivities: vec![x0, x1],
                delta_risk_weights: vec![0.05, 0.05],
                vega_sensitivities: vec![x0 * T::from_f64(0.3), x1 * T::from_f64(0.2)],
                vega_risk_weights: vec![0.55, 0.55],
                curvature_up_pnl: vec![x0 * T::from_f64(0.042), x1 * T::from_f64(0.045)],
                curvature_down_pnl: vec![-x0 * T::from_f64(0.058), -x1 * T::from_f64(0.056)],
                curvature_shock_weights: vec![0.05, 0.05],
                intra_bucket_corr: corr_ctp.to_vec(),
                vega_intra_bucket_corr: None,
            },
            FrtbSecSbmBucket {
                bucket_id: 12, // Same sector as bucket 4, HY (`gamma_4_12 = 0.5 * 1.0 = 0.5`)
                delta_sensitivities: vec![x2],
                delta_risk_weights: vec![0.10],
                vega_sensitivities: vec![x2 * T::from_f64(0.25)],
                vega_risk_weights: vec![0.55],
                curvature_up_pnl: vec![x2 * T::from_f64(0.088)],
                curvature_down_pnl: vec![-x2 * T::from_f64(0.115)],
                curvature_shock_weights: vec![0.10],
                intra_bucket_corr: vec![vec![1.0]],
                vega_intra_bucket_corr: None,
            },
        ],
        custom_inter_bucket_corr: None,
    }
}

fn build_enclosure_base_drc<T: Real>() -> FrtbCtpDrcSpec<T> {
    let tranche_app = SecTrancheCapitalApproach::SecIrba {
        pool_segment: SecIrbaPoolSegment::Wholesale,
        k_irb: T::from_f64(0.045),
        pool_lgd: T::from_f64(0.45),
        effective_pool_n: T::from_f64(125.0),
        is_senior: false,
        is_stc: false,
    };
    FrtbCtpDrcSpec {
        positions: vec![
            FrtbCtpPosition {
                position_id: "base_cdx_mezz".into(),
                bucket_id: 1,
                pool_id: "CDX.NA.IG".into(),
                maturity_years: 5.0,
                instrument: FrtbCtpInstrumentKind::Tranche {
                    is_long: true,
                    attachment: T::from_f64(0.03),
                    detachment: T::from_f64(0.07),
                    pool_notional: T::from_f64(25_000_000.0),
                    market_value: T::from_f64(920_000.0),
                    approach: tranche_app,
                },
            },
            FrtbCtpPosition {
                position_id: "base_cdx_sr".into(),
                bucket_id: 1,
                pool_id: "CDX.NA.IG".into(),
                maturity_years: 5.0,
                instrument: FrtbCtpInstrumentKind::Tranche {
                    is_long: true,
                    attachment: T::from_f64(0.07),
                    detachment: T::from_f64(0.15),
                    pool_notional: T::from_f64(20_000_000.0),
                    market_value: T::from_f64(1_510_000.0),
                    approach: tranche_app,
                },
            },
            FrtbCtpPosition {
                position_id: "base_hy_idx".into(),
                bucket_id: 2,
                pool_id: "CDX.NA.HY".into(),
                maturity_years: 3.0,
                instrument: FrtbCtpInstrumentKind::UntranchedIndex {
                    is_long: true,
                    index_notional: T::from_f64(12_000_000.0),
                    mtm_pnl: T::from_f64(-180_000.0),
                    lgd: 0.75,
                    default_risk_weight: 0.15,
                },
            },
        ],
    }
}

fn build_enclosure_base_sbm<T: Real>() -> FrtbSecSbmSpec<T> {
    let v = |xs: &[f64]| xs.iter().map(|&x| T::from_f64(x)).collect();
    FrtbSecSbmSpec {
        risk_class: FrtbSecSbmRiskClass::CsrSecCtp,
        buckets: vec![
            FrtbSecSbmBucket {
                bucket_id: 4,
                delta_sensitivities: v(&[420_000.0, 310_000.0, -95_000.0]),
                delta_risk_weights: vec![0.05, 0.05, 0.05],
                vega_sensitivities: v(&[85_000.0, 62_000.0]),
                vega_risk_weights: vec![0.55, 0.55],
                curvature_up_pnl: v(&[18_500.0, 14_200.0, -4_900.0]),
                curvature_down_pnl: v(&[-23_400.0, -17_800.0, 4_600.0]),
                curvature_shock_weights: vec![0.05, 0.05, 0.05],
                intra_bucket_corr: vec![
                    vec![1.0, 0.65, 0.396],
                    vec![0.65, 1.0, 0.2574],
                    vec![0.396, 0.2574, 1.0],
                ],
                vega_intra_bucket_corr: Some(vec![vec![1.0, 0.65], vec![0.65, 1.0]]),
            },
            FrtbSecSbmBucket {
                bucket_id: 12,
                delta_sensitivities: v(&[260_000.0, -70_000.0]),
                delta_risk_weights: vec![0.10, 0.10],
                vega_sensitivities: v(&[44_000.0]),
                vega_risk_weights: vec![0.55],
                curvature_up_pnl: v(&[23_500.0, -7_200.0]),
                curvature_down_pnl: v(&[-29_800.0, 6_800.0]),
                curvature_shock_weights: vec![0.10, 0.10],
                intra_bucket_corr: vec![vec![1.0, 0.35], vec![0.35, 1.0]],
                vega_intra_bucket_corr: Some(vec![vec![1.0]]),
            },
            sec_sbm_delta_only_bucket(
                16, // `Other` bucket
                v(&[55_000.0, -30_000.0]),
                vec![0.13, 0.13],
                vec![],
            ),
        ],
        custom_inter_bucket_corr: None,
    }
}

#[test]
fn cre41_42_44_tranche_monotonicity_stc_floors_and_erba_schedules() {
    // 1. SEC-IRBA Wholesale granular (`N = 80 >= 25`) vs non-granular (`N = 12 < 25`)
    // and Retail across equity `[0, 0.03]`, mezzanine `[0.03, 0.07]`, senior `[0.07, 1.0]`.
    let irba_eq = SecTrancheCapitalApproach::SecIrba {
        pool_segment: SecIrbaPoolSegment::Wholesale,
        k_irb: 0.05,
        pool_lgd: 0.45,
        effective_pool_n: 80.0,
        is_senior: false,
        is_stc: false,
    };
    let irba_mezz = irba_eq;
    let irba_sr = SecTrancheCapitalApproach::SecIrba {
        pool_segment: SecIrbaPoolSegment::Wholesale,
        k_irb: 0.05,
        pool_lgd: 0.45,
        effective_pool_n: 80.0,
        is_senior: true,
        is_stc: false,
    };
    let irba_sr_stc = SecTrancheCapitalApproach::SecIrba {
        pool_segment: SecIrbaPoolSegment::Wholesale,
        k_irb: 0.05,
        pool_lgd: 0.45,
        effective_pool_n: 80.0,
        is_senior: true,
        is_stc: true,
    };

    let rw_eq = compute_sec_tranche_risk_weight(0.0, 0.03, 3.0, &irba_eq).unwrap();
    let rw_mezz = compute_sec_tranche_risk_weight(0.03, 0.07, 3.0, &irba_mezz).unwrap();
    let rw_sr = compute_sec_tranche_risk_weight(0.07, 1.00, 3.0, &irba_sr).unwrap();
    let rw_sr_stc = compute_sec_tranche_risk_weight(0.07, 1.00, 3.0, &irba_sr_stc).unwrap();

    // Equity `[0, 0.03]` lies strictly below `K_IRB = 0.05` => `K_SSFA = 1.0`, `RW = 12.5` (`1250%`).
    assert!((rw_eq.k_tranche.unwrap() - 1.0).abs() < 1e-15);
    assert!((rw_eq.risk_weight_pct_1250 - 12.5).abs() < 1e-15);
    assert!((rw_eq.drc_fractional_weight - 1.0).abs() < 1e-15);

    // Strict monotonicity: equity > mezzanine > senior.
    assert!(rw_eq.risk_weight_pct_1250 > rw_mezz.risk_weight_pct_1250);
    assert!(rw_mezz.risk_weight_pct_1250 > rw_sr.risk_weight_pct_1250);

    // Senior `[0.25, 1.0]` on low-K_IRB pool hits exact `15%` (`0.15`) non-STC floor vs `10%` (`0.10`) STC floor.
    let low_k_non_stc = SecTrancheCapitalApproach::SecIrba {
        pool_segment: SecIrbaPoolSegment::Retail,
        k_irb: 0.015,
        pool_lgd: 0.30,
        effective_pool_n: 500.0,
        is_senior: true,
        is_stc: false,
    };
    let low_k_stc_sr = SecTrancheCapitalApproach::SecIrba {
        pool_segment: SecIrbaPoolSegment::Retail,
        k_irb: 0.015,
        pool_lgd: 0.30,
        effective_pool_n: 500.0,
        is_senior: true,
        is_stc: true,
    };
    let low_k_stc_nonsr = SecTrancheCapitalApproach::SecIrba {
        pool_segment: SecIrbaPoolSegment::Retail,
        k_irb: 0.015,
        pool_lgd: 0.30,
        effective_pool_n: 500.0,
        is_senior: false,
        is_stc: true,
    };
    let rep_non_stc = compute_sec_tranche_risk_weight(0.20, 1.0, 2.0, &low_k_non_stc).unwrap();
    let rep_stc_sr = compute_sec_tranche_risk_weight(0.20, 1.0, 2.0, &low_k_stc_sr).unwrap();
    let rep_stc_nonsr = compute_sec_tranche_risk_weight(0.20, 1.0, 2.0, &low_k_stc_nonsr).unwrap();

    assert!((rep_non_stc.risk_weight_pct_1250 - 0.15).abs() < 1e-15);
    assert!((rep_non_stc.drc_fractional_weight - 0.15 / 12.5).abs() < 1e-15);
    assert!((rep_stc_sr.risk_weight_pct_1250 - 0.10).abs() < 1e-15);
    assert!((rep_stc_sr.drc_fractional_weight - 0.10 / 12.5).abs() < 1e-15);
    // Non-senior STC still has 15% floor (`CRE44.29`).
    assert!((rep_stc_nonsr.risk_weight_pct_1250 - 0.15).abs() < 1e-15);
    assert!(rw_sr_stc.risk_weight_pct_1250 <= rw_sr.risk_weight_pct_1250);

    // 2. SEC-SA delinquency adjustment `K_A = (1 - W) K_SA + 0.5 W` and resecuritization `100%` floor.
    let sa_eq = SecTrancheCapitalApproach::SecSa {
        k_sa: 0.04,
        delinquent_ratio_w: 0.05,
        is_senior: false,
        is_stc: false,
        is_resecuritization: false,
    };
    let sa_mezz = sa_eq;
    let sa_sr = SecTrancheCapitalApproach::SecSa {
        k_sa: 0.04,
        delinquent_ratio_w: 0.05,
        is_senior: true,
        is_stc: false,
        is_resecuritization: false,
    };
    let sa_resec = SecTrancheCapitalApproach::SecSa {
        k_sa: 0.04,
        delinquent_ratio_w: 0.0,
        is_senior: true,
        is_stc: false,
        is_resecuritization: true,
    };
    let r_sa_eq = compute_sec_tranche_risk_weight(0.0, 0.03, 2.5, &sa_eq).unwrap();
    let r_sa_mezz = compute_sec_tranche_risk_weight(0.03, 0.08, 2.5, &sa_mezz).unwrap();
    let r_sa_sr = compute_sec_tranche_risk_weight(0.25, 1.0, 2.5, &sa_sr).unwrap();
    let r_sa_resec = compute_sec_tranche_risk_weight(0.25, 1.0, 2.5, &sa_resec).unwrap();
    assert!(r_sa_eq.risk_weight_pct_1250 > r_sa_mezz.risk_weight_pct_1250);
    assert!(r_sa_mezz.risk_weight_pct_1250 > r_sa_sr.risk_weight_pct_1250);
    assert!((r_sa_resec.risk_weight_pct_1250 - 1.00).abs() < 1e-15);
    assert!((r_sa_resec.supervisory_p.unwrap() - 1.5).abs() < 1e-15);

    // 3. SEC-ERBA (`CRE42`): 1Y-5Y maturity interpolation, thickness adjustment, and STC schedule.
    let erba_bbb_mezz = SecTrancheCapitalApproach::SecErba {
        rating: SecErbaRating::Bbb,
        is_senior: false,
        is_stc: false,
    };
    // BBB non-STC thin non-senior: 1Y = 2.20, 5Y = 3.10 => at M_T = 3Y (`w5 = 0.5`), thin = 2.65.
    // Thickness `D - A = 0.20` => `2.65 * (1 - 0.20) = 2.12` (> sr_3y = 0.975, > 0.15).
    let r_erba = compute_sec_tranche_risk_weight(0.05, 0.25, 3.0, &erba_bbb_mezz).unwrap();
    assert!((r_erba.risk_weight_pct_1250 - 2.12).abs() < 1e-12);

    // Maturity clamping `< 1Y -> 1Y` and `> 5Y -> 5Y`, plus short-term rating lookup.
    let erba_aaa_stc = SecTrancheCapitalApproach::SecErba {
        rating: SecErbaRating::Aaa,
        is_senior: true,
        is_stc: true,
    };
    let r_clamped_lo = compute_sec_tranche_risk_weight(0.10, 1.0, 0.25, &erba_aaa_stc).unwrap();
    let r_clamped_hi = compute_sec_tranche_risk_weight(0.10, 1.0, 8.0, &erba_aaa_stc).unwrap();
    assert!((r_clamped_lo.clamped_maturity_years - 1.0).abs() < 1e-15);
    assert!((r_clamped_hi.clamped_maturity_years - 5.0).abs() < 1e-15);
    assert!((r_clamped_lo.risk_weight_pct_1250 - 0.10).abs() < 1e-15);

    let erba_st = SecTrancheCapitalApproach::SecErba {
        rating: SecErbaRating::ShortTermA2,
        is_senior: true,
        is_stc: true,
    };
    let r_st = compute_sec_tranche_risk_weight(0.10, 1.0, 0.5, &erba_st).unwrap();
    assert!((r_st.risk_weight_pct_1250 - 0.30).abs() < 1e-15);
}

#[test]
fn cre41_resecuritization_uses_preaggregated_capital_without_delinquency_risk() {
    let c = Dual2::<2>::from_f64;
    let k = Dual2::variable(0.083, 0);
    let eval = |w| {
        compute_sec_tranche_risk_weight(
            c(0.13),
            c(0.21),
            c(2.),
            &SecTrancheCapitalApproach::SecSa {
                k_sa: k,
                delinquent_ratio_w: Dual2::variable(w, 1),
                is_senior: false,
                is_stc: false,
                is_resecuritization: true,
            },
        )
    };
    assert!(matches!(
        eval(0.01),
        Err(FrtbSecCtpError::InvalidSupervisoryParameter(_))
    ));
    let report = eval(0.).unwrap();
    let expected = compute_sec_tranche_k_ssfa(k, c(1.5), c(0.13), c(0.21)).unwrap();
    assert_eq!(
        report.k_tranche.unwrap().into_parts(),
        expected.into_parts()
    );
    assert_eq!(report.risk_weight_pct_1250.d1[1], 0.);
    assert_eq!(report.risk_weight_pct_1250.d2[1], [0., 0.]);
}

#[test]
fn cre44_retail_parameter_includes_lgd_and_the_correct_maturity_slopes() {
    let c = Dual2::<3>::from_f64;
    for (senior, p, k_slope, lgd_slope, maturity_slope) in [
        (true, 0.7796, -7.48, 0.71, 0.24),
        (false, 0.8566, -5.78, 0.55, 0.27),
    ] {
        for stc in [false, true] {
            let factor = if stc { 0.5 } else { 1. };
            let parameter = compute_sec_tranche_supervisory_p_irba(
                SecIrbaPoolSegment::Retail,
                Dual2::variable(0.03, 0),
                Dual2::variable(0.4, 1),
                c(100.),
                Dual2::variable(3., 2),
                senior,
                stc,
            )
            .unwrap();
            assert!((parameter.val - factor * p).abs() < 1e-14);
            assert_eq!(
                parameter.d1,
                [
                    factor * k_slope,
                    factor * lgd_slope,
                    factor * maturity_slope
                ]
            );
            assert_eq!(parameter.d2, [[0.; 3]; 3]);
            let report = compute_sec_tranche_risk_weight(
                0.06,
                0.10,
                3.,
                &SecTrancheCapitalApproach::SecIrba {
                    pool_segment: SecIrbaPoolSegment::Retail,
                    k_irb: 0.03,
                    pool_lgd: 0.4,
                    effective_pool_n: 100.,
                    is_senior: senior,
                    is_stc: stc,
                },
            )
            .unwrap();
            let decay: f64 = 0.03 * factor * p;
            let k = decay * ((-0.03 / decay).exp() - (-0.07 / decay).exp()) / 0.04;
            assert!((report.k_tranche.unwrap() - k).abs() < 1e-14);
            assert!((report.drc_fractional_weight - k).abs() < 1e-14);
        }
    }
}

#[test]
fn cre44_checked_supervisory_parameter_rejects_impossible_inputs_and_bad_output_lanes() {
    let call = |n, maturity| {
        compute_sec_tranche_supervisory_p_irba(
            SecIrbaPoolSegment::Wholesale,
            0.02,
            0.6,
            n,
            maturity,
            true,
            false,
        )
    };
    for (n, m) in [(0.99, 1.), (1., 0.9), (1., 5.1)] {
        assert!(matches!(
            call(n, m),
            Err(FrtbSecCtpError::InvalidSupervisoryParameter(_))
        ));
    }
    for n in [1., 25.] {
        assert!(call(n, 1.).is_ok());
        assert!(call(n, 5.).is_ok());
    }
    let mut k = Dual::<1>::from_f64(0.03);
    k.d[0] = f64::MAX;
    let c = Dual::<1>::from_f64;
    assert!(matches!(
        compute_sec_tranche_supervisory_p_irba(
            SecIrbaPoolSegment::Retail,
            k,
            c(0.5),
            c(100.),
            c(3.),
            true,
            false
        ),
        Err(FrtbSecCtpError::NonFiniteInput(_))
    ));
}

#[test]
fn k_ssfa_taylor_singularity_guard_dual2_hessian_and_full_pool_conservation() {
    // 1. Smooth transition across `|z| = 1e-5` (`|z| = 1e-7`, `0.999e-5`, `1.001e-5`, `1e-4`).
    // Here `a = -1 / (p * K_A) = -1 / (1.0 * 0.05) = -20`, so `z = -20 * (D - A)`.
    let k_a = 0.05_f64;
    let p = 1.0_f64;
    let a_att = 0.08_f64;

    // `|z| = 1e-7` => `D - A = 5e-9`; `|z| = 1e-4` => `D - A = 5e-6`.
    let k_z_1e7 = compute_sec_tranche_k_ssfa(k_a, p, a_att, a_att + 5e-9).unwrap();
    let k_z_1e4 = compute_sec_tranche_k_ssfa(k_a, p, a_att, a_att + 5e-6).unwrap();
    // Exact analytic limit as `D -> A` (`z -> 0`) is `exp(a * (A - K_A))` = `exp(-20 * 0.03) = exp(-0.6)`.
    let exact_zero_thickness = (-0.6_f64).exp();
    assert!((k_z_1e7 - exact_zero_thickness).abs() < 1e-7);
    assert!((k_z_1e4 - exact_zero_thickness).abs() < 1e-4);

    // Keep the historical thin-tranche check and cross the decay-ratio
    // series boundary at z = 0.5.
    for (width, step) in [(5e-7, 1e-6), (0.025, 1e-12)] {
        let below = compute_sec_tranche_k_ssfa(k_a, p, a_att, a_att + width * (1. - step)).unwrap();
        let above = compute_sec_tranche_k_ssfa(k_a, p, a_att, a_att + width * (1. + step)).unwrap();
        assert!((below - above).abs() < 1e-11);
    }

    // 2. Dual2 first and second derivatives at BOTH `|z| = 1e-7` and `|z| = 1e-4` vs central FD!
    for &span in &[5e-9_f64, 5e-7_f64, 5e-6_f64, 0.04_f64] {
        let mut k_d2 = Dual2::<2>::from_f64(k_a);
        k_d2.d1[0] = 1.0;
        let mut p_d2 = Dual2::<2>::from_f64(p);
        p_d2.d1[1] = 1.0;
        let a_d2 = Dual2::<2>::from_f64(a_att);
        let d_d2 = Dual2::<2>::from_f64(a_att + span);

        let val_d2 = compute_sec_tranche_k_ssfa(k_d2, p_d2, a_d2, d_d2).unwrap();

        let hk = 5e-5;
        let hp = 5e-4;
        let f = |kk: f64, pp: f64| compute_sec_tranche_k_ssfa(kk, pp, a_att, a_att + span).unwrap();
        let f0 = f(k_a, p);
        let df_dk = (-f(k_a + 2.0 * hk, p) + 8.0 * f(k_a + hk, p) - 8.0 * f(k_a - hk, p)
            + f(k_a - 2.0 * hk, p))
            / (12.0 * hk);
        let df_dp = (-f(k_a, p + 2.0 * hp) + 8.0 * f(k_a, p + hp) - 8.0 * f(k_a, p - hp)
            + f(k_a, p - 2.0 * hp))
            / (12.0 * hp);
        let d2f_dk2 = (-f(k_a + 2.0 * hk, p) + 16.0 * f(k_a + hk, p) - 30.0 * f0
            + 16.0 * f(k_a - hk, p)
            - f(k_a - 2.0 * hk, p))
            / (12.0 * hk * hk);
        let d2f_dp2 = (-f(k_a, p + 2.0 * hp) + 16.0 * f(k_a, p + hp) - 30.0 * f0
            + 16.0 * f(k_a, p - hp)
            - f(k_a, p - 2.0 * hp))
            / (12.0 * hp * hp);
        let d2_cross = |s: f64| {
            let hks = hk * s;
            let hps = hp * s;
            (f(k_a + hks, p + hps) - f(k_a + hks, p - hps) - f(k_a - hks, p + hps)
                + f(k_a - hks, p - hps))
                / (4.0 * hks * hps)
        };
        let d2f_dkdp = (4.0 * d2_cross(1.0) - d2_cross(2.0)) / 3.0;

        assert!((val_d2.d1[0] - df_dk).abs() < 1e-7, "span={span} d1[0]");
        assert!((val_d2.d1[1] - df_dp).abs() < 1e-7, "span={span} d1[1]");
        assert!(
            (val_d2.d2[0][0] - d2f_dk2).abs() / d2f_dk2.abs().max(1.0) < 1e-6,
            "span={span}: AD d2_kk={} vs FD={d2f_dk2}",
            val_d2.d2[0][0]
        );
        assert!(
            (val_d2.d2[1][1] - d2f_dp2).abs() / d2f_dp2.abs().max(1.0) < 1e-6,
            "span={span}: AD d2_pp={} vs FD={d2f_dp2}",
            val_d2.d2[1][1]
        );
        assert!(
            (val_d2.d2[0][1] - d2f_dkdp).abs() / d2f_dkdp.abs().max(1.0) < 1e-6,
            "span={span}: AD d2_kp={} vs FD={d2f_dkdp}",
            val_d2.d2[0][1]
        );

        // Also differentiate wrt detachment `D` at `|z| = 1e-7` and `|z| = 1e-4`!
        let mut det_d2 = Dual2::<1>::from_f64(a_att + span);
        det_d2.d1[0] = 1.0;
        let out_det = compute_sec_tranche_k_ssfa(
            Dual2::<1>::from_f64(k_a),
            Dual2::<1>::from_f64(p),
            Dual2::<1>::from_f64(a_att),
            det_d2,
        )
        .unwrap();
        let a_exp = -1.0 / (p * k_a);
        let z = a_exp * span;
        let phi1_d2_analytic = if z.abs() < 1e-3 {
            1.0 / 3.0 + 0.25 * z + 0.1 * z * z + (1.0 / 36.0) * z * z * z
        } else {
            (z.exp() * (z * z - 2.0 * z + 2.0) - 2.0) / (z * z * z)
        };
        let exact_d2_det = (a_exp * (a_att - k_a)).exp() * a_exp * a_exp * phi1_d2_analytic;
        assert!(
            (out_det.d2[0][0] - exact_d2_det).abs() < 1e-9,
            "span={span}: AD d2_DD={} vs analytic={exact_d2_det}",
            out_det.d2[0][0]
        );
        let d0 = a_att + span;
        let hd_jvp = (span * 0.45).min(1e-5);
        let g_d1 = |dd: f64| {
            let mut d_in = Dual::<1>::from_f64(dd);
            d_in.d[0] = 1.0;
            compute_sec_tranche_k_ssfa(
                Dual::<1>::from_f64(k_a),
                Dual::<1>::from_f64(p),
                Dual::<1>::from_f64(a_att),
                d_in,
            )
            .unwrap()
            .d[0]
        };
        let fd_jvp_d2 = (g_d1(d0 + hd_jvp) - g_d1(d0 - hd_jvp)) / (2.0 * hd_jvp);
        assert!(
            (out_det.d2[0][0] - fd_jvp_d2).abs() / fd_jvp_d2.abs().max(1.0) < 1e-6,
            "span={span}: AD d2_DD={} vs JVP-FD={fd_jvp_d2}",
            out_det.d2[0][0]
        );
        if span >= 1e-3 {
            let hd = 5e-4;
            let g = |dd: f64| compute_sec_tranche_k_ssfa(k_a, p, a_att, dd).unwrap();
            let fd_d2 = (-g(d0 + 2.0 * hd) + 16.0 * g(d0 + hd) - 30.0 * g(d0) + 16.0 * g(d0 - hd)
                - g(d0 - 2.0 * hd))
                / (12.0 * hd * hd);
            assert!(
                (out_det.d2[0][0] - fd_d2).abs() / fd_d2.abs().max(1.0) < 1e-8,
                "span={span}: AD d2_DD={} vs FD={fd_d2}",
                out_det.d2[0][0]
            );
        }
    }

    // 3. Full-pool `[0, 1]` telescoping conservation check across a 5-tranche partition
    // (including `[0.02, 0.06]` straddling `K_A = 0.045`).
    let k_pool = 0.045;
    let p_sup = 0.65;
    let knots = [0.0, 0.02, 0.06, 0.12, 0.30, 1.0];
    let mut weighted_sum = 0.0;
    for w in knots.windows(2) {
        let kj = compute_sec_tranche_k_ssfa(k_pool, p_sup, w[0], w[1]).unwrap();
        weighted_sum += (w[1] - w[0]) * kj;
    }
    let full_pool_k = compute_sec_tranche_k_ssfa(k_pool, p_sup, 0.0, 1.0).unwrap();
    let closed_form_full =
        k_pool + p_sup * k_pool * (1.0 - (-(1.0 - k_pool) / (p_sup * k_pool)).exp());
    assert!((weighted_sum - full_pool_k).abs() < 1e-15);
    assert!((weighted_sum - closed_form_full).abs() < 1e-15);
}

#[test]
fn mar22_sec_non_ctp_contiguous_synthesis_vs_non_contiguous_gap_and_45_buckets() {
    let app_mezz = SecTrancheCapitalApproach::SecIrba {
        pool_segment: SecIrbaPoolSegment::Wholesale,
        k_irb: 0.04,
        pool_lgd: 0.45,
        effective_pool_n: 60.0,
        is_senior: false,
        is_stc: false,
    };
    let bucket_rmbs_eu = sec_non_ctp_bucket_id(SecNonCtpBucketKind::Regional {
        asset_class: SecNonCtpAssetClass::Rmbs,
        region: SecNonCtpRegion::Europe,
    });
    assert_eq!(bucket_rmbs_eu, 3);

    // 1. Exact contiguous synthesis (`MAR22.31`):
    // Long `[0.03, 0.06]` (`10M`) + Long `[0.06, 0.10]` (`10M`) + Short `[0.03, 0.10]` (`10M`) -> 0 DRC.
    let contiguous_spec = FrtbSecNonCtpDrcSpec {
        positions: vec![
            FrtbSecNonCtpPosition {
                position_id: "long_3_6".into(),
                pool_id: "RMBS_POOL_1".into(),
                bucket_id: bucket_rmbs_eu,
                is_long: true,
                attachment: 0.03,
                detachment: 0.06,
                pool_notional: 10_000_000.0,
                market_value: 285_000.0,
                maturity_years: 2.5,
                approach: app_mezz,
            },
            FrtbSecNonCtpPosition {
                position_id: "long_6_10".into(),
                pool_id: "RMBS_POOL_1".into(),
                bucket_id: bucket_rmbs_eu,
                is_long: true,
                attachment: 0.06,
                detachment: 0.10,
                pool_notional: 10_000_000.0,
                market_value: 390_000.0,
                maturity_years: 2.5,
                approach: app_mezz,
            },
            FrtbSecNonCtpPosition {
                position_id: "short_3_10".into(),
                pool_id: "RMBS_POOL_1".into(),
                bucket_id: bucket_rmbs_eu,
                is_long: false,
                attachment: 0.03,
                detachment: 0.10,
                pool_notional: 10_000_000.0,
                market_value: 675_000.0,
                maturity_years: 2.5,
                approach: app_mezz,
            },
        ],
    };
    let rep_contig = try_compute_frtb_sec_non_ctp_drc(&contiguous_spec).unwrap();
    assert!(
        rep_contig.total_drc.abs() < 1e-12,
        "expected identically zero DRC from contiguous synthesis, got {}",
        rep_contig.total_drc
    );
    for p in &rep_contig.positions {
        assert_eq!(p.net_maturity_scaled_jtd, 0.0);
    }

    let mut tiny_gap = contiguous_spec.clone();
    tiny_gap.positions[1].attachment = 0.06_f64.next_up();
    let r = try_compute_frtb_sec_non_ctp_drc(&tiny_gap).unwrap();
    assert_eq!(r.positions[0].net_maturity_scaled_jtd, 285_000.);
    assert_eq!(r.positions[2].net_maturity_scaled_jtd, -675_000.);

    // 2. Non-contiguous gap: `[0.03, 0.05]` + `[0.06, 0.10]` leaves `[0.05, 0.06]` uncovered,
    // so it MUST NOT synthesize `[0.03, 0.10]`!
    let mut non_contiguous_spec = contiguous_spec.clone();
    non_contiguous_spec.positions[0].detachment = 0.05;
    let rep_gap = try_compute_frtb_sec_non_ctp_drc(&non_contiguous_spec).unwrap();
    assert!(
        rep_gap.total_drc > 10_000.0,
        "non-contiguous slices must not offset short [0.03, 0.10]: got DRC={}",
        rep_gap.total_drc
    );
    assert!((rep_gap.positions[0].net_maturity_scaled_jtd - 285_000.0).abs() < 1e-10);
    assert!((rep_gap.positions[2].net_maturity_scaled_jtd + 675_000.0).abs() < 1e-10);

    // 3. Different underlying pools in the same bucket MUST NOT offset via synthesis.
    let mut diff_pool_spec = contiguous_spec;
    diff_pool_spec.positions[2].pool_id = "RMBS_POOL_2".into();
    let rep_diff_pool = try_compute_frtb_sec_non_ctp_drc(&diff_pool_spec).unwrap();
    assert!(rep_diff_pool.total_drc > 10_000.0);

    // 4. Verify bijective 45-bucket mapping (`Bucket 1` + `11 x 4 = 44` regional buckets = `1..=45`).
    let mut ids = std::collections::BTreeSet::new();
    ids.insert(sec_non_ctp_bucket_id(SecNonCtpBucketKind::CorporatesGlobal));
    for ac in [
        SecNonCtpAssetClass::Rmbs,
        SecNonCtpAssetClass::Cmbs,
        SecNonCtpAssetClass::AutoLoansLeases,
        SecNonCtpAssetClass::CreditCards,
        SecNonCtpAssetClass::StudentLoans,
        SecNonCtpAssetClass::SmeLoans,
        SecNonCtpAssetClass::ConsumerLoans,
        SecNonCtpAssetClass::TradeReceivables,
        SecNonCtpAssetClass::WholeBusinessOrInfrastructure,
        SecNonCtpAssetClass::Abcp,
        SecNonCtpAssetClass::OtherSecuritization,
    ] {
        for reg in [
            SecNonCtpRegion::Asia,
            SecNonCtpRegion::Europe,
            SecNonCtpRegion::NorthAmerica,
            SecNonCtpRegion::OtherRegions,
        ] {
            ids.insert(sec_non_ctp_bucket_id(SecNonCtpBucketKind::Regional {
                asset_class: ac,
                region: reg,
            }));
        }
    }
    assert_eq!(ids.len(), 45);
    assert_eq!(*ids.first().unwrap(), 1);
    assert_eq!(*ids.last().unwrap(), 45);
}

fn make_tranche(id: &str, is_long: bool, a: f64, d: f64, mv: f64, is_sr: bool) -> FrtbCtpPosition {
    FrtbCtpPosition {
        position_id: id.into(),
        bucket_id: 1,
        pool_id: "CDX.NA.IG.S41".into(),
        maturity_years: 5.0,
        instrument: FrtbCtpInstrumentKind::Tranche {
            is_long,
            attachment: a,
            detachment: d,
            pool_notional: 10_000_000.0,
            market_value: mv,
            approach: SecTrancheCapitalApproach::SecSa {
                k_sa: 0.04,
                delinquent_ratio_w: 0.0,
                is_senior: is_sr,
                is_stc: false,
                is_resecuritization: false,
            },
        },
    }
}

#[test]
fn mar22_non_ctp_sectors_have_distinct_regional_buckets_and_global_corporates() {
    use SecNonCtpSector::*;
    let mut ids = std::collections::BTreeSet::from([SecNonCtpSector::CORPORATES_GLOBAL_ID]);
    for sector in [
        Abcp,
        AutoLoansLeases,
        Rmbs,
        CreditCards,
        Cmbs,
        Clo,
        CdoSquared,
        SmeLoans,
        StudentLoans,
        OtherRetail,
        OtherWholesale,
    ] {
        for region in [
            SecNonCtpRegion::Asia,
            SecNonCtpRegion::Europe,
            SecNonCtpRegion::NorthAmerica,
            SecNonCtpRegion::OtherRegions,
        ] {
            assert!(ids.insert(sector.bucket_id(region)));
        }
    }
    assert!(ids.into_iter().eq(1..=45));
    assert_eq!(Rmbs.bucket_id(SecNonCtpRegion::Europe), 3);
}

#[test]
fn mar22_resolved_credit_hedges_use_signed_market_value_independently_of_face() {
    use FrtbCtpInstrumentKind as Hedge;
    let n = Dual2::<2>::variable(1_000., 0);
    let mv = Dual2::<2>::variable(42., 1);
    let position = |id: &str, instrument| FrtbCtpPosition {
        position_id: id.into(),
        bucket_id: 1,
        pool_id: id.into(),
        maturity_years: 0.5,
        instrument,
    };
    let direct = Hedge::try_index_at_market_value(true, n, mv, 0.2).unwrap();
    let single = Hedge::try_constituent_at_market_value(false, "A", n, mv, 0.2, 0.5).unwrap();
    let r = try_compute_frtb_ctp_drc(&FrtbCtpDrcSpec {
        positions: vec![position("i", direct), position("s", single)],
    })
    .unwrap();
    assert_eq!(
        r.positions[0].gross_maturity_scaled_jtd.into_parts(),
        (mv * 0.5).into_parts()
    );
    assert_eq!(
        r.positions[1].gross_maturity_scaled_jtd.into_parts(),
        (mv * -0.5).into_parts()
    );
    assert!((r.total_drc.val - 2.1).abs() < 1e-14);
    assert_eq!(r.total_drc.d1[0], 0.);
    assert!((r.total_drc.d1[1] - 0.05).abs() < 1e-14);
    for (notional, mark, rw) in [
        (0., 1., 0.2),
        (100., -1., 0.2),
        (100., 5., 1.1),
        (100., f64::NAN, 0.1),
    ] {
        assert!(Hedge::try_index_at_market_value(false, notional, mark, rw).is_err());
        assert!(
            Hedge::try_constituent_at_market_value(true, "A", notional, mark, rw, 0.5).is_err()
        );
    }
    for (id, w) in [("", 1.), ("X", 0.), ("X", f64::NAN)] {
        assert!(Hedge::try_constituent_at_market_value(true, id, 100., 20., 0.1, w).is_err());
    }
    let mut poisoned = mv;
    poisoned.d2[1][1] = f64::INFINITY;
    assert!(matches!(
        Hedge::try_index_at_market_value(false, n, poisoned, 0.2),
        Err(FrtbSecCtpError::NonFiniteInput(_))
    ));
}

#[test]
fn mar22_local_uniform_weight_preserves_small_net_default_charge() {
    let c = Dual2::<1>::from_f64;
    let l = Dual2::variable(1e22, 0);
    let s = c(1e42);
    let sec = |id: &str, is_long, amount| FrtbSecNonCtpPosition {
        position_id: id.into(),
        pool_id: id.into(),
        bucket_id: 1,
        is_long,
        attachment: c(0.),
        detachment: c(0.1),
        pool_notional: amount,
        market_value: amount,
        maturity_years: 2.,
        approach: SecTrancheCapitalApproach::SecSa {
            k_sa: c(0.2),
            delinquent_ratio_w: c(0.),
            is_senior: false,
            is_stc: false,
            is_resecuritization: false,
        },
    };
    let index = |id: &str, is_long, amount| FrtbCtpPosition {
        position_id: id.into(),
        pool_id: id.into(),
        bucket_id: 1,
        maturity_years: 2.,
        instrument: FrtbCtpInstrumentKind::try_index_at_market_value(is_long, amount, amount, 1.)
            .unwrap(),
    };
    let a = try_compute_frtb_sec_non_ctp_drc(&FrtbSecNonCtpDrcSpec {
        positions: vec![sec("long", true, l), sec("short", false, s)],
    })
    .unwrap();
    let b = try_compute_frtb_ctp_drc(&FrtbCtpDrcSpec {
        positions: vec![index("series18", true, l), index("series19", false, s)],
    })
    .unwrap();
    for k in [a.total_drc, b.total_drc] {
        assert!((k.val - 100.).abs() < 1e-12);
        assert!((k.d1[0] / 2e-20 - 1.).abs() < 1e-14);
        assert!((k.d2[0][0] / 2e-42 - 1.).abs() < 1e-14);
    }
    let mut low = index("lower", true, c(1.));
    low.instrument =
        FrtbCtpInstrumentKind::try_index_at_market_value(true, c(1.), c(1.), 0.5).unwrap();
    let mixed = try_compute_frtb_ctp_drc(&FrtbCtpDrcSpec {
        positions: vec![index("series18", true, l), index("series19", false, s), low],
    })
    .unwrap()
    .total_drc;
    // The added dollar costs half its face but increases the short hedge by a dollar.
    assert!((mixed.val - 99.5).abs() < 1e-12);
    assert!((mixed.d1[0] / 2e-20 - 1.).abs() < 1e-14);
    assert!((mixed.d2[0][0] / 2e-42 - 1.).abs() < 1e-14);
}

#[test]
fn common_tranche_weight_retains_independent_derivatives() {
    let c = Dual2::<2>::from_f64;
    let position = |id: &str, is_long, amount, lane| FrtbSecNonCtpPosition {
        position_id: id.into(),
        pool_id: id.into(),
        bucket_id: 1,
        is_long,
        attachment: c(0.),
        detachment: Dual2::variable(0.1, lane),
        pool_notional: c(1_000.),
        market_value: c(amount),
        maturity_years: 2.,
        approach: SecTrancheCapitalApproach::SecErba {
            rating: SecErbaRating::Bbb,
            is_senior: false,
            is_stc: false,
        },
    };
    let r = try_compute_frtb_sec_non_ctp_drc(&FrtbSecNonCtpDrcSpec {
        positions: vec![position("a", true, 40., 0), position("b", false, 100., 1)],
    })
    .unwrap();
    let slope = 2.2 / 12.5;
    assert!((r.total_drc.d1[0] + slope * 40.).abs() < 1e-14);
    assert!((r.total_drc.d1[1] - slope * 100. * 40. / 140.).abs() < 1e-14);
    assert_eq!(r.total_drc.d2, [[0.; 2]; 2]);
}

#[test]
fn mar22_dense_tranches_preserve_lexicographic_offsets_and_interval_bounds() {
    // Every pair of 33 endpoints is connected. The complete span admits
    // 2^31 structural paths. The first active one uses all adjacent slices.
    let mut positions = Vec::new();
    let mut adjacent = Vec::new();
    for i in 0..32 {
        for j in (i + 1..=32).rev() {
            let full = i == 0 && j == 32;
            positions.push(make_tranche(
                &format!("{i}-{j}"),
                !full,
                i as f64 / 32.,
                j as f64 / 32.,
                100.,
                false,
            ));
            adjacent.push(full || j == i + 1);
        }
    }
    let base = FrtbCtpDrcSpec { positions };
    let r = try_compute_frtb_ctp_drc(&base).unwrap();
    for (p, matched) in r.positions.iter().zip(adjacent) {
        assert_eq!(p.net_maturity_scaled_jtd, if matched { 0. } else { 100. });
    }
    let sbm = FrtbSecSbmSpec {
        risk_class: FrtbSecSbmRiskClass::CsrSecCtp,
        buckets: vec![],
        custom_inter_bucket_corr: None,
    };
    let ((lo, hi), _) = enclose_ctp_drc_and_sbm_interval(&base, &sbm, &[], &[]).unwrap();
    assert!(lo <= r.total_drc && r.total_drc <= hi);
    assert!(hi - lo < 1e-9 * r.total_drc);

    let hedge = FrtbCtpHedgeLotSpec {
        hedge_id: "protection".into(),
        unit_drc_positions: vec![make_tranche("extra", false, 0., 1., 100., false)],
        unit_sbm_deltas: vec![],
    };
    let ((lo, hi), _) = enclose_ctp_drc_and_sbm_interval(
        &base,
        &sbm,
        std::slice::from_ref(&hedge),
        &[(-0.75, 1.25)],
    )
    .unwrap();
    for lot in [-0.75, -0.5, 0., 0.25, 1., 1.25] {
        let (r, _) =
            evaluate_ctp_drc_and_sbm_at_lots(&base, &sbm, std::slice::from_ref(&hedge), &[lot])
                .unwrap();
        assert!(lo <= r.total_drc && r.total_drc <= hi);
    }
}

#[test]
fn mar22_thin_adjacent_tranches_are_distinct() {
    let spec = FrtbCtpDrcSpec {
        positions: vec![
            make_tranche("small", true, 0., 3e-13, 1e-6, false),
            make_tranche("next", false, 3e-13, 6e-13, 1e-6, false),
            make_tranche("wide", true, 6e-13, 0.1, 200., false),
        ],
    };
    let r = try_compute_frtb_ctp_drc(&spec).unwrap();
    for p in r.positions {
        assert_eq!(p.net_maturity_scaled_jtd, p.gross_maturity_scaled_jtd);
    }
}

#[test]
fn mar22_ctp_exhaustive_index_replication_hbr_and_half_negative_bucket_floor() {
    // 1. Exhaustive `[0, 0.03] + [0.03, 0.07] + [0.07, 0.15] + [0.15, 1.00]` long tranches (`10M` each)
    // offset a short untranched index (`10M`) identically to zero!
    let full_rep_spec = FrtbCtpDrcSpec {
        positions: vec![
            make_tranche("tr_0_3", true, 0.00, 0.03, 210_000.0, false),
            make_tranche("tr_3_7", true, 0.03, 0.07, 360_000.0, false),
            make_tranche("tr_7_15", true, 0.07, 0.15, 780_000.0, false),
            make_tranche("tr_15_100", true, 0.15, 1.00, 8_490_000.0, true),
            FrtbCtpPosition {
                position_id: "short_cdx_ig".into(),
                bucket_id: 1,
                pool_id: "CDX.NA.IG.S41".into(),
                maturity_years: 5.0,
                instrument: FrtbCtpInstrumentKind::UntranchedIndex {
                    is_long: false,
                    index_notional: 10_000_000.0,
                    mtm_pnl: -160_000.0,
                    lgd: 0.75,
                    default_risk_weight: 0.03,
                },
            },
        ],
    };
    let rep_zero = try_compute_frtb_ctp_drc(&full_rep_spec).unwrap();
    assert_eq!(rep_zero.total_drc, 0.0);
    assert_eq!(rep_zero.total_long_jtd, 0.0);
    assert_eq!(rep_zero.total_abs_short_jtd, 0.0);

    let mut partial = full_rep_spec.clone();
    partial.positions[0] = make_tranche("partial", true, 1e-13, 0.03, 210_000., false);
    let unhedged = try_compute_frtb_ctp_drc(&partial).unwrap();
    assert_eq!(unhedged.positions[0].net_maturity_scaled_jtd, 210_000.);
    assert_eq!(unhedged.positions[4].net_maturity_scaled_jtd, -7_340_000.);

    // Exhaustive `[0, 1]` tranches ALSO offset a complete 100%-weight single-name constituent basket!
    let mut sn_rep_positions = full_rep_spec.positions[..4].to_vec();
    for k in 0..5 {
        sn_rep_positions.push(FrtbCtpPosition {
            position_id: format!("sn_{k}"),
            bucket_id: 1,
            pool_id: "CDX.NA.IG.S41".into(),
            maturity_years: 5.0,
            instrument: FrtbCtpInstrumentKind::SingleNameConstituent {
                is_long: false,
                constituent_id: format!("CORP_{k}"),
                notional: 2_000_000.0, // `2M / 0.20 = 10M` index equivalent!
                mtm_pnl: 0.0,
                lgd: 0.75,
                default_risk_weight: 0.03,
                index_decomposition_weight: 0.20,
            },
        });
    }
    let mut constituents = FrtbCtpDrcSpec {
        positions: sn_rep_positions,
    };
    let rep_sn_zero = try_compute_frtb_ctp_drc(&constituents).unwrap();
    assert_eq!(rep_sn_zero.total_drc, 0.0);
    if let FrtbCtpInstrumentKind::SingleNameConstituent {
        index_decomposition_weight,
        ..
    } = &mut constituents.positions[4].instrument
    {
        *index_decomposition_weight -= 5e-8;
    }
    // Missing weight exceeds any rounding error. It cannot certify full replication.
    let partial = try_compute_frtb_ctp_drc(&constituents).unwrap();
    assert_eq!(partial.positions[0].net_maturity_scaled_jtd, 210_000.);

    // Dropping `[0.07, 0.15]` breaks `[0, 1]` completeness so index replication does NOT fire.
    let mut incomplete = full_rep_spec.positions;
    incomplete.remove(2);
    let rep_incomplete = try_compute_frtb_ctp_drc(&FrtbCtpDrcSpec {
        positions: incomplete,
    })
    .unwrap();
    assert!(rep_incomplete.total_drc > 0.0);

    // 2. Portfolio-wide `HBR_CTP` & `0.5` negative-bucket floor (`MAR22.44-45`):
    // Bucket 1 (net long): Long JTD = 100 (`LGD=1.0, N=100, RW=0.20` -> `WL_1 = 20.0`, `WS_1 = 0`).
    // Bucket 2 (net short): Short JTD = 100 (`LGD=1.0, N=100, RW=0.20` -> `WL_2 = 0`, `WS_2 = 20.0`).
    // Portfolio-wide `HBR_CTP = 100 / (100 + 100) = 0.5`!
    // Bucket 1: `N_1 = 20.0 - 0.5 * 0 = +20.0` => `DRC_1 = +20.0`.
    // Bucket 2: `N_2 = 0 - 0.5 * 20.0 = -10.0` => `DRC_2 = max(-10.0, 0.5 * -10.0) = -5.0`!
    // Total `DRC_CTP = max(20.0 - 5.0, 0) = 15.0` (exact 50% cross-bucket relief from Bucket 2!).
    let cross_bucket_spec = FrtbCtpDrcSpec {
        positions: vec![
            FrtbCtpPosition {
                position_id: "b1_long".into(),
                bucket_id: 1,
                pool_id: "CDX_HY".into(),
                maturity_years: 3.0,
                instrument: FrtbCtpInstrumentKind::UntranchedIndex {
                    is_long: true,
                    index_notional: 100.0,
                    mtm_pnl: 0.0,
                    lgd: 1.0,
                    default_risk_weight: 0.20,
                },
            },
            FrtbCtpPosition {
                position_id: "b2_short".into(),
                bucket_id: 2,
                pool_id: "ITRAXX_XO".into(),
                maturity_years: 3.0,
                instrument: FrtbCtpInstrumentKind::UntranchedIndex {
                    is_long: false,
                    index_notional: 100.0,
                    mtm_pnl: 0.0,
                    lgd: 1.0,
                    default_risk_weight: 0.20,
                },
            },
        ],
    };
    let rep_cross = try_compute_frtb_ctp_drc(&cross_bucket_spec).unwrap();
    assert!((rep_cross.portfolio_hbr - 0.5).abs() < 1e-15);
    assert!((rep_cross.buckets[0].raw_weighted_net - 20.0).abs() < 1e-14);
    assert!((rep_cross.buckets[0].drc_b - 20.0).abs() < 1e-14);
    assert!((rep_cross.buckets[1].raw_weighted_net + 10.0).abs() < 1e-14);
    assert!((rep_cross.buckets[1].drc_b + 5.0).abs() < 1e-14);
    assert!((rep_cross.total_drc - 15.0).abs() < 1e-14);

    // Increase Bucket 2 risk weight & notional so `0.5 * N_2` exceeds `N_1`: overall total floors at `0.0`!
    let mut floored_zero_spec = cross_bucket_spec;
    floored_zero_spec.positions[0].instrument = FrtbCtpInstrumentKind::UntranchedIndex {
        is_long: true,
        index_notional: 100.0,
        mtm_pnl: 0.0,
        lgd: 1.0,
        default_risk_weight: 0.02, // `WL_1 = 2.0`
    };
    floored_zero_spec.positions[1].instrument = FrtbCtpInstrumentKind::UntranchedIndex {
        is_long: false,
        index_notional: 100.0,
        mtm_pnl: 0.0,
        lgd: 1.0,
        default_risk_weight: 0.50, // `WS_2 = 50.0`, `HBR = 0.5` => `N_2 = -25.0` => `DRC_2 = -12.5`
    };
    let rep_floored = try_compute_frtb_ctp_drc(&floored_zero_spec).unwrap();
    assert!((rep_floored.buckets[1].drc_b + 12.5).abs() < 1e-14);
    assert_eq!(rep_floored.total_drc, 0.0);
}

#[test]
fn securitisation_sbm_preserves_scale_and_checks_rwa() {
    for size in [1.0, 1e160, 1e-170] {
        let x = Dual2::<1>::variable(size, 0);
        let y = Dual2::<1>::from_f64(2. * size);
        let s = FrtbSecSbmSpec {
            risk_class: FrtbSecSbmRiskClass::CsrSecCtp,
            buckets: vec![sec_sbm_delta_only_bucket(
                2,
                vec![x, y],
                vec![1., 1.],
                vec![vec![1., 0.], vec![0., 1.]],
            )],
            custom_inter_bucket_corr: None,
        };
        let report = try_compute_frtb_sec_sbm(&s).unwrap();
        let k = 5.0_f64.sqrt();
        assert!((report.charge.val / size - k).abs() < 1e-13);
        assert!((report.charge.d1[0] - 1. / k).abs() < 1e-13);
        assert!((report.charge.d2[0][0] * size - 4. / k.powi(3)).abs() < 1e-13);
        assert!((report.rwa.val / size - 12.5 * k).abs() < 1e-12);
    }
    let too_large = FrtbSecSbmSpec {
        risk_class: FrtbSecSbmRiskClass::CsrSecCtp,
        buckets: vec![sec_sbm_delta_only_bucket(16, vec![2e307], vec![1.], vec![])],
        custom_inter_bucket_corr: None,
    };
    assert!(matches!(
        try_compute_frtb_sec_sbm(&too_large),
        Err(FrtbSecCtpError::NonFiniteInput(_))
    ));
}

#[test]
fn unrepresentable_curvature_cannot_disappear_in_direction_choice() {
    let _guard = TapeScope::guard();
    let large = TapeScope::with_active(|t| t.input(-1.4e308));
    let small = TapeVar::from_f64(-1.);
    let zero = TapeVar::from_f64(0.);
    for (up, down) in [(large, small), (small, large)] {
        let mut sec = build_ctp_sbm_spec([zero; 3], &[vec![1., 0.], vec![0., 1.]]);
        let b = &mut sec.buckets[0];
        b.curvature_up_pnl.fill(up);
        b.curvature_down_pnl.fill(down);
        let legacy = FrtbSaSpec {
            buckets: vec![FrtbSensitivityBucket {
                risk_class: FrtbRiskClass::Girr,
                bucket_id: 1,
                delta_sensitivities: b.delta_sensitivities.clone(),
                delta_risk_weights: b.delta_risk_weights.clone(),
                vega_sensitivities: b.vega_sensitivities.clone(),
                vega_risk_weights: b.vega_risk_weights.clone(),
                curvature_up_pnl: b.curvature_up_pnl.clone(),
                curvature_down_pnl: b.curvature_down_pnl.clone(),
                curvature_shock_weights: b.curvature_shock_weights.clone(),
                intra_bucket_corr: b.intra_bucket_corr.clone(),
            }],
            inter_bucket_corr: vec![],
            drc_obligors: vec![],
            exotic_residual_notionals: vec![],
            other_residual_notionals: vec![],
        };
        let before = TapeScope::with_active(|t| t.len());
        assert!(matches!(
            try_compute_frtb_sa(&legacy),
            Err(FrtbSaError::NonFiniteInput(_))
        ));
        assert_eq!(TapeScope::with_active(|t| t.len()), before);
        assert!(matches!(
            try_compute_frtb_sec_sbm(&sec),
            Err(FrtbSecCtpError::NonFiniteInput(_))
        ));
        assert_eq!(TapeScope::with_active(|t| t.len()), before);
    }
    // A negative infinity would have zero positive part and could disappear
    // in both the one-factor norm and the Other bucket's positive sum.
    let pnl = -large;
    for delta in [large, pnl] {
        for id in [1, 16] {
            let mut b = sec_sbm_delta_only_bucket(id, vec![delta], vec![1e-300], vec![vec![1.]]);
            b.curvature_up_pnl = vec![pnl];
            b.curvature_down_pnl = vec![pnl];
            b.curvature_shock_weights = vec![1.];
            let sec = FrtbSecSbmSpec {
                risk_class: FrtbSecSbmRiskClass::CsrSecCtp,
                buckets: vec![b],
                custom_inter_bucket_corr: None,
            };
            let before = TapeScope::with_active(|t| t.len());
            assert!(matches!(
                try_compute_frtb_sec_sbm(&sec),
                Err(FrtbSecCtpError::NonFiniteInput(_))
            ));
            assert_eq!(TapeScope::with_active(|t| t.len()), before);
        }
    }
}

#[test]
fn separate_curvature_baselines_keep_all_risk_types_in_one_scenario() {
    let c = Dual2::<1>::from_f64;
    let matrix = |rho| vec![vec![1., rho], vec![rho, 1.]];
    let rho_delta = 0.35 * 0.65 * 0.99;
    let mut bucket =
        sec_sbm_delta_only_bucket(1, vec![c(100.), c(-90.)], vec![1., 1.], matrix(rho_delta));
    bucket.vega_sensitivities = vec![c(30.), c(40.)];
    bucket.vega_risk_weights = vec![1.; 2];
    bucket.vega_intra_bucket_corr = Some(matrix(0.5));
    bucket.curvature_up_pnl = vec![Dual2::variable(-100., 0), c(-100.)];
    bucket.curvature_down_pnl = vec![c(-50.); 2];
    bucket.curvature_shock_weights = vec![0.; 2];
    let spec = FrtbSecSbmSpec {
        risk_class: FrtbSecSbmRiskClass::CsrSecCtp,
        buckets: vec![bucket],
        custom_inter_bucket_corr: None,
    };
    let eval = |correlations: &[Vec<Vec<f64>>]| {
        try_compute_frtb_sec_sbm_with_curvature_correlations(&spec, correlations)
    };
    let [explicit, default] = [
        eval(&[matrix(rho_delta)]).unwrap(),
        try_compute_frtb_sec_sbm(&spec).unwrap(),
    ]
    .map(|r| {
        let scenarios = [r.low, r.medium, r.high]
            .map(|s| [s.delta, s.vega, s.curvature, s.total].map(Dual2::into_parts));
        (
            r.risk_class,
            scenarios,
            r.charge.into_parts(),
            r.rwa.into_parts(),
        )
    });
    assert_eq!(explicit, default);
    // Distinct names on different tenors and curves. Curvature keeps only name risk.
    let r = eval(&[matrix(0.35)]).unwrap();
    let mut max_total = 0.0_f64;
    for (sc, lambda) in [(&r.low, 0.75), (&r.medium, 1.), (&r.high, 1.25)] {
        let d = (18_100.0_f64 - 18_000. * lambda * rho_delta).sqrt();
        let v = (2_500.0_f64 + 2_400. * lambda * 0.5).sqrt();
        let corr = lambda * 0.35 * 0.35;
        let k = (20_000.0_f64 * (1. + corr)).sqrt();
        let grad = -100. * (1. + corr) / k;
        assert!((sc.total.val - (d + v + k)).abs() < 1e-12);
        assert!((sc.curvature.d1[0] - grad).abs() < 1e-13);
        assert!((sc.curvature.d2[0][0] - (1. - grad * grad) / k).abs() < 1e-13);
        max_total = max_total.max(d + v + k);
    }
    assert!((r.charge.val - max_total).abs() < 1e-12);
    // Delta peaks at low correlation. Vega and curvature peak at high.
    assert!(r.charge.val < r.low.delta.val + r.high.vega.val + r.high.curvature.val);
    assert!(matches!(
        eval(&[]),
        Err(FrtbSecCtpError::DimensionMismatch(_))
    ));
    assert!(matches!(
        eval(&[vec![vec![1.]]]),
        Err(FrtbSecCtpError::DimensionMismatch(_))
    ));
    assert!(matches!(
        eval(&[matrix(1.1)]),
        Err(FrtbSecCtpError::InvalidCorrelationMatrix(_))
    ));
}

#[test]
fn ctp_curvature_uses_base_squares_for_both_scenario_correlations() {
    let mut spec = build_ctp_sbm_spec([0.; 3], &[vec![1., 0.5], vec![0.5, 1.]]);
    for b in &mut spec.buckets {
        b.curvature_up_pnl.fill(-100.);
        b.curvature_down_pnl.fill(-50.);
    }
    let report = try_compute_frtb_sec_sbm(&spec).unwrap();
    for (sc, scale) in [(report.low, 0.75), (report.medium, 1.), (report.high, 1.25)] {
        // One pair within bucket 4 and two pairs across buckets 4 and 12.
        let expected = 100. * (3.0_f64 + 6. * scale * 0.5 * 0.5).sqrt();
        assert!((sc.curvature - expected).abs() < 1e-12);
    }
}

#[test]
fn mar21_ctp_delta_uses_name_tenor_and_basis_only() {
    let weights = [4, 4, 8, 5, 4, 3, 2, 6, 13, 13, 16, 10, 12, 12, 12, 13];
    for (i, pct) in weights.into_iter().enumerate() {
        assert_eq!(
            csr_sec_ctp_default_risk_weight(i as u8 + 1).unwrap(),
            pct as f64 / 100.
        );
    }
    for same_tranche in [true, false] {
        assert_eq!(
            csr_sec_ctp_intra_correlation(same_tranche, true, true, true),
            1.
        );
        assert_eq!(
            csr_sec_ctp_intra_correlation(same_tranche, false, false, false),
            0.35 * 0.65 * 0.99
        );
    }
}

fn sec_factor(name: &str, a: f64, d: f64) -> FrtbSecSbmFactorMeta {
    FrtbSecSbmFactorMeta {
        tranche_attachment: a,
        tranche_detachment: d,
        name_id: name.into(),
        tenor_years: 3.,
        curve_id: "BOND".into(),
    }
}

#[test]
fn mar21_non_ctp_requires_over_eighty_percent_of_both_tranches_in_one_pool() {
    let base = sec_factor("A", 0., 0.10);
    for (other, rho) in [
        (sec_factor("B", 0., 0.10), 0.40),
        (sec_factor("A", 0.01, 0.11), 1.),
        (sec_factor("A", 0.02, 0.12), 0.40),
        (sec_factor("A", 0., 0.08), 0.40),
        (sec_factor("A", 0., 0.09), 1.),
        (sec_factor("A", 0.10, 0.20), 0.40),
    ] {
        let m = build_csr_sec_intra_corr_matrix(
            FrtbSecSbmRiskClass::CsrSecNonCtp,
            &[base.clone(), other],
        );
        assert_eq!(m, vec![vec![1., rho], vec![rho, 1.]]);
    }
}

#[test]
fn mar21_non_ctp_exact_overlap_retains_risk_and_neighboring_contacts() {
    let class = FrtbSecSbmRiskClass::CsrSecNonCtp;
    let spec = FrtbSecSbmSpec {
        risk_class: class,
        buckets: vec![sec_sbm_delta_only_bucket(
            1,
            vec![1., -1.],
            vec![1., 1.],
            vec![],
        )],
        custom_inter_bucket_corr: None,
    };
    // Both tranches cover 35% of the pool. At a 9% second attachment
    // they share exactly 28%, which does not pass the strict 80% test.
    for (a, rho) in [
        (0.09_f64.next_down(), 1.),
        (0.09, 0.4),
        (0.09_f64.next_up(), 0.4),
    ] {
        let factors = vec![sec_factor("A", 0.02, 0.37), sec_factor("A", a, 0.44)];
        let m = build_csr_sec_intra_corr_matrix(class, &factors);
        assert_eq!(m[0][1], rho, "attachment {a:?}");
        let report = try_compute_frtb_sec_sbm_with_factors(&spec, &[factors]).unwrap();
        assert!((report.medium.delta.powi(2) - 2. * (1. - rho)).abs() < 1e-14);
    }
}

#[test]
fn mar21_non_transitive_overlap_uses_a_floor_only_for_derived_correlations() {
    let fs = vec![
        sec_factor("A", 0., 0.10),
        sec_factor("A", 0.01, 0.11),
        sec_factor("A", 0.02, 0.12),
    ];
    let class = FrtbSecSbmRiskClass::CsrSecNonCtp;
    let m = build_csr_sec_intra_corr_matrix(class, &fs);
    assert_eq!(m[0], [1., 1., 0.4]);
    assert_eq!(m[1], [1., 1., 1.]);
    let c = Dual2::<1>::from_f64;
    let mut spec = FrtbSecSbmSpec {
        risk_class: class,
        buckets: vec![sec_sbm_delta_only_bucket(
            1,
            vec![c(1.), c(-2.), c(1.)],
            vec![1.; 3],
            m,
        )],
        custom_inter_bucket_corr: None,
    };
    // det = -0.36. The caller matrix is still rejected, including a conflicting override.
    assert!(matches!(
        try_compute_frtb_sec_sbm(&spec),
        Err(FrtbSecCtpError::InvalidCorrelationMatrix(_))
    ));
    let eval = |s: &FrtbSecSbmSpec<Dual2<1>>| {
        try_compute_frtb_sec_sbm_with_factors(s, std::slice::from_ref(&fs))
    };
    assert!(matches!(
        eval(&spec),
        Err(FrtbSecCtpError::InvalidCorrelationMatrix(_))
    ));
    spec.buckets[0].intra_bucket_corr.clear();
    assert_eq!(eval(&spec).unwrap().charge.into_parts(), c(0.).into_parts());
    spec.buckets[0].delta_sensitivities[2] = Dual2::variable(4., 0);
    let delta = eval(&spec).unwrap().medium.delta;
    // sqrt(x² - 3.2 x + 1) at x = 4.
    let k = 4.2_f64.sqrt();
    assert!((delta.val - k).abs() < 1e-14);
    assert!((delta.d1[0] - 2.4 / k).abs() < 1e-14);
    assert!((delta.d2[0][0] + 1.56 / k.powi(3)).abs() < 1e-14);
}

#[test]
fn mar21_factor_correlations_validate_metadata_and_drop_tenor_and_basis_for_curvature() {
    let mut b = sec_sbm_delta_only_bucket(1, vec![1., 1.], vec![1., 1.], vec![]);
    b.curvature_up_pnl = vec![-1., -1.];
    b.curvature_down_pnl = vec![0., 0.];
    b.curvature_shock_weights = vec![0., 0.];
    let mut spec = FrtbSecSbmSpec {
        risk_class: FrtbSecSbmRiskClass::CsrSecCtp,
        buckets: vec![b],
        custom_inter_bucket_corr: None,
    };
    let fs = [vec![
        sec_factor("A", 0., 0.10),
        FrtbSecSbmFactorMeta {
            tenor_years: 5.,
            curve_id: "CDS".into(),
            ..sec_factor("A", 0.10, 0.15)
        },
    ]];
    for (class, delta_rho, curv_rho) in [
        (FrtbSecSbmRiskClass::CsrSecCtp, 0.65 * 0.99, 1.),
        (FrtbSecSbmRiskClass::CsrSecNonCtp, 0.40 * 0.80 * 0.999, 0.40),
    ] {
        spec.risk_class = class;
        let r = try_compute_frtb_sec_sbm_with_factors(&spec, &fs).unwrap();
        assert!((r.medium.delta.powi(2) - 2. - 2. * delta_rho).abs() < 1e-14);
        assert!((r.medium.curvature.powi(2) - 2. - 2. * curv_rho * curv_rho).abs() < 1e-14);
    }
    let eval = |f| try_compute_frtb_sec_sbm_with_factors(&spec, &[vec![fs[0][0].clone(), f]]);
    assert!(matches!(
        eval(sec_factor(" ", 0., 1.)),
        Err(FrtbSecCtpError::InvalidSupervisoryParameter(_))
    ));
    assert!(matches!(
        eval(sec_factor("A", 0.1, 0.1)),
        Err(FrtbSecCtpError::InvalidTrancheBounds(_))
    ));
    assert!(matches!(
        eval(sec_factor("A", f64::NAN, 1.)),
        Err(FrtbSecCtpError::NonFiniteInput(_))
    ));
    let mut bad = fs[0][1].clone();
    bad.tenor_years = 2.;
    assert!(matches!(
        eval(bad),
        Err(FrtbSecCtpError::InvalidSupervisoryParameter(_))
    ));
    for missing in [&[][..], &[vec![]]] {
        assert!(matches!(
            try_compute_frtb_sec_sbm_with_factors(&spec, missing),
            Err(FrtbSecCtpError::DimensionMismatch(_))
        ));
    }
    spec.buckets[0].vega_sensitivities = vec![1.; 2];
    spec.buckets[0].vega_risk_weights = vec![1.; 2];
    assert!(matches!(
        try_compute_frtb_sec_sbm_with_factors(&spec, &fs),
        Err(FrtbSecCtpError::DimensionMismatch(_))
    ));
    spec.buckets[0].vega_intra_bucket_corr = Some(vec![vec![1., 0.], vec![0., 1.]]);
    assert_eq!(
        try_compute_frtb_sec_sbm_with_factors(&spec, &fs)
            .unwrap()
            .medium
            .vega,
        2.0_f64.sqrt()
    );
}

#[test]
fn mar21_ctp_other_is_uncorrelated_and_non_ctp_other_is_additive() {
    let bucket = |id, x: f64| {
        let mut b = sec_sbm_delta_only_bucket(id, vec![x], vec![1.], vec![vec![1.]]);
        b.vega_sensitivities = vec![x];
        b.vega_risk_weights = vec![1.];
        b.curvature_up_pnl = vec![-x];
        b.curvature_down_pnl = vec![0.];
        b.curvature_shock_weights = vec![0.];
        b
    };
    for (risk_class, other, expected) in [
        (FrtbSecSbmRiskClass::CsrSecCtp, 16, 5.),
        (FrtbSecSbmRiskClass::CsrSecNonCtp, 25, 7.),
    ] {
        let mut spec = FrtbSecSbmSpec {
            risk_class,
            buckets: vec![bucket(other, 4.), bucket(1, 3.)],
            custom_inter_bucket_corr: None,
        };
        for _ in 0..2 {
            let r = try_compute_frtb_sec_sbm(&spec).unwrap();
            for sc in [r.low, r.medium, r.high] {
                assert_eq!([sc.delta, sc.vega, sc.curvature], [expected; 3]);
            }
            if other == 16 {
                let drc = FrtbCtpDrcSpec { positions: vec![] };
                let (_, (lo, hi)) =
                    enclose_ctp_drc_and_sbm_interval(&drc, &spec, &[], &[]).unwrap();
                assert!(lo <= 15. && 15. <= hi && hi - lo < 1e-12);
            }
            spec.buckets.reverse();
        }
    }
}

#[test]
fn finite_large_hedge_lot_midpoint_does_not_overflow() {
    let base = FrtbSecSbmSpec {
        risk_class: FrtbSecSbmRiskClass::CsrSecCtp,
        buckets: vec![sec_sbm_delta_only_bucket(16, vec![1.], vec![1.], vec![])],
        custom_inter_bucket_corr: None,
    };
    let hedge = FrtbCtpHedgeLotSpec {
        hedge_id: "small lot".into(),
        unit_drc_positions: vec![],
        unit_sbm_deltas: vec![FrtbCtpBucketSensitivityDelta {
            bucket_id: 16,
            delta_per_lot: vec![1e-308],
            vega_per_lot: vec![],
            curvature_up_pnl_per_lot: vec![],
            curvature_down_pnl_per_lot: vec![],
        }],
    };
    let (_, (lo, hi)) = enclose_ctp_drc_and_sbm_interval(
        &FrtbCtpDrcSpec { positions: vec![] },
        &base,
        &[hedge],
        &[(1e308, 1e308)],
    )
    .unwrap();
    assert!(lo <= 2. && 2. <= hi && hi - lo < 1e-12);
}

#[test]
fn mar21_ctp_includes_other_before_testing_the_alternative_cap() {
    let pair = |id, x| {
        sec_sbm_delta_only_bucket(
            id,
            vec![x; 2],
            vec![1.; 2],
            vec![vec![1., 0.], vec![0., 1.]],
        )
    };
    let spec = FrtbSecSbmSpec {
        risk_class: FrtbSecSbmRiskClass::CsrSecCtp,
        buckets: vec![
            pair(1, 2.),
            sec_sbm_delta_only_bucket(16, vec![3., -2.], vec![1.; 2], vec![]),
            pair(2, -2.),
        ],
        custom_inter_bucket_corr: Some(vec![(1, 2, 1.)]),
    };
    let r = try_compute_frtb_sec_sbm(&spec).unwrap();
    // 8 + 25 + 8 - 2*4*4 = 9. Removing bucket 16 first would trigger the cap.
    assert!((r.medium.delta - 3.).abs() < 1e-13);
    assert!((r.high.delta - 3.).abs() < 1e-13);
    let drc = FrtbCtpDrcSpec { positions: vec![] };
    let (_, (lo, hi)) = enclose_ctp_drc_and_sbm_interval(&drc, &spec, &[], &[]).unwrap();
    assert!(lo <= 3. && 3. <= hi && hi - lo < 1e-12);
}

#[test]
fn mar21_sec_sbm_non_ctp_and_ctp_dual2_sensitivities_vs_central_fd() {
    // 1. `CsrSecNonCtp`: `gamma_bc = 0` across Buckets `1..=24` + Bucket `25` (`Other`) simple sum.
    let rw_b1 = csr_sec_non_ctp_default_risk_weight(1).unwrap();
    let rw_b8 = csr_sec_non_ctp_default_risk_weight(8).unwrap();
    let rw_b25 = csr_sec_non_ctp_default_risk_weight(25).unwrap();
    assert!((rw_b1 - 0.009).abs() < 1e-15);
    assert!((rw_b8 - 0.014).abs() < 1e-15);
    assert!((rw_b25 - 0.035).abs() < 1e-15);

    let f_meta = vec![
        FrtbSecSbmFactorMeta {
            tranche_attachment: 0.10,
            tranche_detachment: 1.00,
            name_id: "RMBS_DEAL_A".into(),
            tenor_years: 3.0,
            curve_id: "BOND".into(),
        },
        FrtbSecSbmFactorMeta {
            tranche_attachment: 0.10,
            tranche_detachment: 1.00,
            name_id: "RMBS_DEAL_A".into(),
            tenor_years: 5.0,
            curve_id: "BOND".into(),
        },
    ];
    let corr_non_ctp = build_csr_sec_intra_corr_matrix(FrtbSecSbmRiskClass::CsrSecNonCtp, &f_meta);
    assert!((corr_non_ctp[0][1] - 0.80).abs() < 1e-15);

    let non_ctp_spec = FrtbSecSbmSpec {
        risk_class: FrtbSecSbmRiskClass::CsrSecNonCtp,
        buckets: vec![
            sec_sbm_delta_only_bucket(1, vec![1_000.0, 500.0], vec![rw_b1, rw_b1], corr_non_ctp),
            sec_sbm_delta_only_bucket(8, vec![2_000.0], vec![rw_b8], vec![vec![1.0]]),
            // `Other` cancels NOTHING: `|400*rw| + |-600*rw|`!
            sec_sbm_delta_only_bucket(25, vec![400.0, -600.0], vec![rw_b25, rw_b25], vec![]),
        ],
        custom_inter_bucket_corr: None,
    };
    let rep_non_ctp = try_compute_frtb_sec_sbm(&non_ctp_spec).unwrap();
    let ws1_0 = 1_000.0 * rw_b1;
    let ws1_1 = 500.0 * rw_b1;
    let k1_med = (ws1_0 * ws1_0 + ws1_1 * ws1_1 + 2.0 * 0.80 * ws1_0 * ws1_1).sqrt();
    let k8_med = 2_000.0 * rw_b8;
    let k25_other = (400.0 + 600.0) * rw_b25;
    let expected_med = (k1_med * k1_med + k8_med * k8_med).sqrt() + k25_other;
    assert!((rep_non_ctp.medium.delta - expected_med).abs() < 1e-13);

    // 2. CTP delta, vega and curvature with a common name and different tenors and curves.
    let ctp_factors = vec![
        FrtbSecSbmFactorMeta {
            tranche_attachment: 0.03,
            tranche_detachment: 0.07,
            name_id: "ACME".into(),
            tenor_years: 5.0,
            curve_id: "CDS".into(),
        },
        FrtbSecSbmFactorMeta {
            tranche_attachment: 0.07,
            tranche_detachment: 0.15,
            name_id: "ACME".into(),
            tenor_years: 3.0,
            curve_id: "BOND".into(),
        },
    ];
    let corr_ctp = build_csr_sec_intra_corr_matrix(FrtbSecSbmRiskClass::CsrSecCtp, &ctp_factors);
    assert!((corr_ctp[0][1] - 0.65 * 0.99).abs() < 1e-15);

    let eval_ctp_sbm = |pts: [Dual2<3>; 3]| -> FrtbSecSbmReport<Dual2<3>> {
        try_compute_frtb_sec_sbm(&build_ctp_sbm_spec(pts, &corr_ctp)).unwrap()
    };

    let base_pts = [120.0_f64, 85.0_f64, 60.0_f64];
    let seeded: [Dual2<3>; 3] = std::array::from_fn(|i| {
        let mut d = Dual2::<3>::from_f64(base_pts[i]);
        d.d1[i] = 1.0;
        d
    });
    let rep_ad = eval_ctp_sbm(seeded);
    assert!(rep_ad.high.total.val() > rep_ad.medium.total.val());
    assert!(rep_ad.medium.total.val() > rep_ad.low.total.val());

    let eval_f64 = |pts: [f64; 3]| -> f64 {
        try_compute_frtb_sec_sbm(&build_ctp_sbm_spec(pts, &corr_ctp))
            .unwrap()
            .charge
    };

    let h1 = 1e-4;
    let h2 = 5e-2;
    let f0 = eval_f64(base_pts);
    for i in 0..3 {
        let mut p_up = base_pts;
        let mut p_dn = base_pts;
        p_up[i] += h1;
        p_dn[i] -= h1;
        let fd_grad = (eval_f64(p_up) - eval_f64(p_dn)) / (2.0 * h1);

        let mut p_p1 = base_pts;
        let mut p_m1 = base_pts;
        let mut p_p2 = base_pts;
        let mut p_m2 = base_pts;
        p_p1[i] += h2;
        p_m1[i] -= h2;
        p_p2[i] += 2.0 * h2;
        p_m2[i] -= 2.0 * h2;
        let fd_hess_ii = (-eval_f64(p_p2) + 16.0 * eval_f64(p_p1) - 30.0 * f0
            + 16.0 * eval_f64(p_m1)
            - eval_f64(p_m2))
            / (12.0 * h2 * h2);
        assert!(
            (rep_ad.charge.d1[i] - fd_grad).abs() < 1e-8,
            "SBM d1[{i}]: AD={} vs FD={fd_grad}",
            rep_ad.charge.d1[i]
        );
        assert!(
            (rep_ad.charge.d2[i][i] - fd_hess_ii).abs() < 1e-8,
            "SBM d2[{i}][{i}]: AD={} vs FD={fd_hess_ii}",
            rep_ad.charge.d2[i][i]
        );
    }

    // Reverse-mode `TapeScope` gradient & Hessian consistency on `try_compute_frtb_sec_sbm`!
    let guard = TapeScope::guard_with_hessian();
    let tv: [TapeVar<f64>; 3] =
        TapeScope::with_active(|t| std::array::from_fn(|i| t.input(base_pts[i])));
    let out_tv = try_compute_frtb_sec_sbm(&build_ctp_sbm_spec(tv, &corr_ctp)).unwrap();
    let mut tape = guard.stop().unwrap();
    let (tape_val, tape_grad, tape_hess) = tape.value_grad_and_hessian(&out_tv.charge, &tv);
    tape.clear();
    assert!((tape_val - rep_ad.charge.val()).abs() < 1e-12);
    for i in 0..3 {
        assert!((tape_grad[i] - rep_ad.charge.d1[i]).abs() < 1e-12);
        for j in 0..3 {
            assert!((tape_hess[i][j] - rep_ad.charge.d2[i][j]).abs() < 1e-11);
        }
    }
}

#[test]
fn outward_interval_enclosure_contains_250_random_interior_and_corner_ctp_hedges() {
    let tranche_app = SecTrancheCapitalApproach::SecIrba {
        pool_segment: SecIrbaPoolSegment::Wholesale,
        k_irb: 0.045,
        pool_lgd: 0.45,
        effective_pool_n: 125.0,
        is_senior: false,
        is_stc: false,
    };
    let base_drc: FrtbCtpDrcSpec<f64> = build_enclosure_base_drc();
    let base_sbm: FrtbSecSbmSpec<f64> = build_enclosure_base_sbm();

    let hedges = vec![
        FrtbCtpHedgeLotSpec {
            hedge_id: "short_cdx_mezz_lot".into(),
            unit_drc_positions: vec![FrtbCtpPosition {
                position_id: "h0_mezz".into(),
                bucket_id: 1,
                pool_id: "CDX.NA.IG".into(),
                maturity_years: 5.0,
                instrument: FrtbCtpInstrumentKind::Tranche {
                    is_long: false,
                    attachment: 0.03,
                    detachment: 0.07,
                    pool_notional: 5_000_000.0,
                    market_value: 184_000.0,
                    approach: tranche_app,
                },
            }],
            unit_sbm_deltas: vec![FrtbCtpBucketSensitivityDelta {
                bucket_id: 4,
                delta_per_lot: vec![-84_000.0, -12_000.0, 5_000.0],
                vega_per_lot: vec![-17_000.0, -2_000.0],
                curvature_up_pnl_per_lot: vec![-3_700.0, -500.0, 200.0],
                curvature_down_pnl_per_lot: vec![4_680.0, 600.0, -200.0],
            }],
        },
        FrtbCtpHedgeLotSpec {
            hedge_id: "short_cdx_ig_index_lot".into(),
            unit_drc_positions: vec![FrtbCtpPosition {
                position_id: "h1_ig_idx".into(),
                bucket_id: 1,
                pool_id: "CDX.NA.IG".into(),
                maturity_years: 5.0,
                instrument: FrtbCtpInstrumentKind::UntranchedIndex {
                    is_long: false,
                    index_notional: 5_000_000.0,
                    mtm_pnl: 0.0,
                    lgd: 0.75,
                    default_risk_weight: 0.03,
                },
            }],
            unit_sbm_deltas: vec![FrtbCtpBucketSensitivityDelta {
                bucket_id: 4,
                delta_per_lot: vec![-40_000.0, -55_000.0, 20_000.0],
                vega_per_lot: vec![],
                curvature_up_pnl_per_lot: vec![-1_900.0, -2_600.0, 950.0],
                curvature_down_pnl_per_lot: vec![2_100.0, 2_850.0, -1_020.0],
            }],
        },
        FrtbCtpHedgeLotSpec {
            hedge_id: "short_hy_index_lot".into(),
            unit_drc_positions: vec![FrtbCtpPosition {
                position_id: "h2_hy_idx".into(),
                bucket_id: 2,
                pool_id: "CDX.NA.HY".into(),
                maturity_years: 3.0,
                instrument: FrtbCtpInstrumentKind::UntranchedIndex {
                    is_long: false,
                    index_notional: 5_000_000.0,
                    mtm_pnl: 0.0,
                    lgd: 0.75,
                    default_risk_weight: 0.15,
                },
            }],
            unit_sbm_deltas: vec![FrtbCtpBucketSensitivityDelta {
                bucket_id: 12,
                delta_per_lot: vec![-90_000.0, 15_000.0],
                vega_per_lot: vec![-11_000.0],
                curvature_up_pnl_per_lot: vec![-8_200.0, 1_400.0],
                curvature_down_pnl_per_lot: vec![10_300.0, -1_300.0],
            }],
        },
        FrtbCtpHedgeLotSpec {
            hedge_id: "bespoke_other_hedge".into(),
            unit_drc_positions: vec![FrtbCtpPosition {
                position_id: "h3_itraxx".into(),
                bucket_id: 3, // Net-short third bucket testing 0.5 negative-bucket floor inside box!
                pool_id: "ITRAXX.MAIN".into(),
                maturity_years: 5.0,
                instrument: FrtbCtpInstrumentKind::UntranchedIndex {
                    is_long: false,
                    index_notional: 4_000_000.0,
                    mtm_pnl: 0.0,
                    lgd: 0.75,
                    default_risk_weight: 0.04,
                },
            }],
            unit_sbm_deltas: vec![FrtbCtpBucketSensitivityDelta {
                bucket_id: 16,
                delta_per_lot: vec![-25_000.0, 12_000.0],
                vega_per_lot: vec![],
                curvature_up_pnl_per_lot: vec![],
                curvature_down_pnl_per_lot: vec![],
            }],
        },
    ];

    let lot_bounds = [(0.0, 4.0), (0.0, 3.0), (0.0, 4.0), (-0.5, 2.5)];
    let ((drc_lo, drc_hi), (sbm_lo, sbm_hi)) =
        enclose_ctp_drc_and_sbm_interval(&base_drc, &base_sbm, &hedges, &lot_bounds).unwrap();
    assert!(drc_lo >= 0.0 && drc_lo <= drc_hi);
    assert!(sbm_lo >= 0.0 && sbm_lo <= sbm_hi);

    // 1. Check all `2^4 = 16` exact vertices of the hyper-rectangle + point-box tightness!
    for mask in 0..16_u32 {
        let corner: [f64; 4] = std::array::from_fn(|h| {
            if (mask >> h) & 1 == 0 {
                lot_bounds[h].0
            } else {
                lot_bounds[h].1
            }
        });
        let (d_rep, s_rep) =
            evaluate_ctp_drc_and_sbm_at_lots(&base_drc, &base_sbm, &hedges, &corner).unwrap();
        assert!(
            drc_lo <= d_rep.total_drc && d_rep.total_drc <= drc_hi,
            "corner {mask}: drc={} outside [{drc_lo}, {drc_hi}]",
            d_rep.total_drc
        );
        assert!(
            sbm_lo <= s_rep.charge && s_rep.charge <= sbm_hi,
            "corner {mask}: sbm={} outside [{sbm_lo}, {sbm_hi}]",
            s_rep.charge
        );

        let pt_bounds: Vec<(f64, f64)> = corner.iter().map(|&x| (x, x)).collect();
        let ((p_drc_lo, p_drc_hi), (p_sbm_lo, p_sbm_hi)) =
            enclose_ctp_drc_and_sbm_interval(&base_drc, &base_sbm, &hedges, &pt_bounds).unwrap();
        assert!(p_drc_lo <= d_rep.total_drc && d_rep.total_drc <= p_drc_hi);
        assert!(p_sbm_lo <= s_rep.charge && s_rep.charge <= p_sbm_hi);
        assert!((p_drc_hi - p_drc_lo) <= 1e-9 * d_rep.total_drc.max(1.0));
        assert!((p_sbm_hi - p_sbm_lo) <= 1e-9 * s_rep.charge.max(1.0));
    }

    // 2. Check 250 deterministic pseudo-random interior hedge combinations (`xorshift64*`).
    let mut state = 0x9E37_79B9_7F4A_7C15_u64;
    let mut next_u01 = || -> f64 {
        state ^= state >> 12;
        state ^= state << 25;
        state ^= state >> 27;
        let z = state.wrapping_mul(0x2545_F491_4F6C_DD1D);
        ((z >> 11) as f64) * (1.0 / ((1_u64 << 53) as f64))
    };

    for sample_idx in 0..250 {
        let lots: [f64; 4] = std::array::from_fn(|h| {
            let u = next_u01();
            lot_bounds[h].0 + u * (lot_bounds[h].1 - lot_bounds[h].0)
        });
        let (d_rep, s_rep) =
            evaluate_ctp_drc_and_sbm_at_lots(&base_drc, &base_sbm, &hedges, &lots).unwrap();
        assert!(
            drc_lo <= d_rep.total_drc && d_rep.total_drc <= drc_hi,
            "sample {sample_idx} lots={lots:?}: DRC={} outside [{drc_lo}, {drc_hi}]",
            d_rep.total_drc
        );
        assert!(
            sbm_lo <= s_rep.charge && s_rep.charge <= sbm_hi,
            "sample {sample_idx} lots={lots:?}: SbM={} outside [{sbm_lo}, {sbm_hi}]",
            s_rep.charge
        );
    }

    // Also verify `Dual<4>` lot sensitivities of `evaluate_ctp_drc_and_sbm_at_lots` at an interior point!
    let interior = [1.35_f64, 0.90_f64, 1.40_f64, 0.65_f64];
    let seeded_lots: [Dual<4>; 4] = std::array::from_fn(|h| {
        let mut v = Dual::<4>::from_f64(interior[h]);
        v.d[h] = 1.0;
        v
    });
    let base_drc_dual: FrtbCtpDrcSpec<Dual<4>> = build_enclosure_base_drc();
    let base_sbm_dual: FrtbSecSbmSpec<Dual<4>> = build_enclosure_base_sbm();
    let (drc_dual, sbm_dual) =
        evaluate_ctp_drc_and_sbm_at_lots(&base_drc_dual, &base_sbm_dual, &hedges, &seeded_lots)
            .unwrap();
    let eps = 1e-6;
    for h in 0..4 {
        let mut l_up = interior;
        let mut l_dn = interior;
        l_up[h] += eps;
        l_dn[h] -= eps;
        let (du, su) =
            evaluate_ctp_drc_and_sbm_at_lots(&base_drc, &base_sbm, &hedges, &l_up).unwrap();
        let (dd, sd) =
            evaluate_ctp_drc_and_sbm_at_lots(&base_drc, &base_sbm, &hedges, &l_dn).unwrap();
        assert!(
            (drc_dual.total_drc.d[h] - (du.total_drc - dd.total_drc) / (2.0 * eps)).abs() < 1e-4
        );
        assert!((sbm_dual.charge.d[h] - (su.charge - sd.charge) / (2.0 * eps)).abs() < 1e-4);
    }
}

#[test]
fn validation_and_error_contracts_cover_all_variants() {
    // 1. InvalidTrancheBounds
    let err_bounds = compute_sec_tranche_k_ssfa(0.05, 1.0, 0.10, 0.10).unwrap_err();
    assert!(matches!(
        err_bounds,
        FrtbSecCtpError::InvalidTrancheBounds(_)
    ));

    // 2. InvalidSupervisoryParameter (resecuritization + STC forbidden; K_IRB <= 0)
    let bad_resec = SecTrancheCapitalApproach::SecSa {
        k_sa: 0.04,
        delinquent_ratio_w: 0.0,
        is_senior: true,
        is_stc: true,
        is_resecuritization: true,
    };
    let err_sup = compute_sec_tranche_risk_weight(0.1, 0.5, 2.0, &bad_resec).unwrap_err();
    assert!(matches!(
        err_sup,
        FrtbSecCtpError::InvalidSupervisoryParameter(_)
    ));

    // 3. NonFiniteInput
    let err_nan = compute_sec_tranche_k_ssfa(f64::NAN, 1.0, 0.0, 0.1).unwrap_err();
    assert!(matches!(err_nan, FrtbSecCtpError::NonFiniteInput(_)));

    // 4. InvalidBucketId (`bucket_id = 46` on SecNonCtp, `bucket_id = 17` on CsrSecCtp)
    let err_bkt = try_compute_frtb_sec_non_ctp_drc(&FrtbSecNonCtpDrcSpec {
        positions: vec![FrtbSecNonCtpPosition {
            position_id: "p1".into(),
            pool_id: "pool".into(),
            bucket_id: 46,
            is_long: true,
            attachment: 0.0,
            detachment: 0.1,
            pool_notional: 100.0,
            market_value: 10.0,
            maturity_years: 1.0,
            approach: SecTrancheCapitalApproach::SecErba {
                rating: SecErbaRating::Aaa,
                is_senior: true,
                is_stc: false,
            },
        }],
    })
    .unwrap_err();
    assert!(matches!(err_bkt, FrtbSecCtpError::InvalidBucketId(_)));

    // 5. DimensionMismatch
    let err_dim = try_compute_frtb_sec_sbm(&FrtbSecSbmSpec {
        risk_class: FrtbSecSbmRiskClass::CsrSecCtp,
        buckets: vec![sec_sbm_delta_only_bucket(
            1,
            vec![10.0, 20.0],
            vec![0.04],
            vec![vec![1.0, 0.5], vec![0.5, 1.0]],
        )],
        custom_inter_bucket_corr: None,
    })
    .unwrap_err();
    assert!(matches!(err_dim, FrtbSecCtpError::DimensionMismatch(_)));

    // 6. InvalidCorrelationMatrix (non-PSD 3x3 equicorrelation `-0.6` < `-0.5`, and nonzero Non-CTP gamma)
    let err_corr = try_compute_frtb_sec_sbm(&FrtbSecSbmSpec {
        risk_class: FrtbSecSbmRiskClass::CsrSecCtp,
        buckets: vec![sec_sbm_delta_only_bucket(
            1,
            vec![10.0, 20.0, 30.0],
            vec![0.04, 0.04, 0.04],
            vec![
                vec![1.0, -0.6, -0.6],
                vec![-0.6, 1.0, -0.6],
                vec![-0.6, -0.6, 1.0],
            ],
        )],
        custom_inter_bucket_corr: None,
    })
    .unwrap_err();
    assert!(matches!(
        err_corr,
        FrtbSecCtpError::InvalidCorrelationMatrix(_)
    ));

    let err_non_ctp_gamma = try_compute_frtb_sec_sbm(&FrtbSecSbmSpec {
        risk_class: FrtbSecSbmRiskClass::CsrSecNonCtp,
        buckets: vec![
            sec_sbm_delta_only_bucket(1, vec![10.0], vec![0.009], vec![vec![1.0]]),
            sec_sbm_delta_only_bucket(2, vec![10.0], vec![0.015], vec![vec![1.0]]),
        ],
        custom_inter_bucket_corr: Some(vec![(1, 2, 0.15)]),
    })
    .unwrap_err();
    assert!(matches!(
        err_non_ctp_gamma,
        FrtbSecCtpError::InvalidCorrelationMatrix(_)
    ));

    // Verify std::error::Error + Display formatting.
    let dyn_err: &dyn std::error::Error = &err_corr;
    assert!(!dyn_err.to_string().is_empty());
}

#[test]
fn sec_non_ctp_drc_rejects_cross_bucket_pool_id_conflict() {
    let approach = SecTrancheCapitalApproach::SecErba {
        rating: SecErbaRating::Bbb,
        is_senior: false,
        is_stc: false,
    };
    let conflict = FrtbSecNonCtpDrcSpec {
        positions: vec![
            FrtbSecNonCtpPosition {
                position_id: "long_b1".into(),
                pool_id: "SHARED_POOL".into(),
                bucket_id: 1,
                is_long: true,
                attachment: 0.0,
                detachment: 0.05,
                pool_notional: 100.0,
                market_value: 5.0,
                maturity_years: 1.0,
                approach,
            },
            FrtbSecNonCtpPosition {
                position_id: "short_b2".into(),
                pool_id: "SHARED_POOL".into(),
                bucket_id: 2,
                is_long: false,
                attachment: 0.0,
                detachment: 0.05,
                pool_notional: 100.0,
                market_value: 5.0,
                maturity_years: 1.0,
                approach,
            },
        ],
    };
    let err = try_compute_frtb_sec_non_ctp_drc(&conflict).unwrap_err();
    assert!(matches!(err, FrtbSecCtpError::InvalidBucketId(_)));

    // Same pool_id inside the same bucket remains valid and offsets identically.
    let mut same_bucket = conflict;
    same_bucket.positions[1].bucket_id = 1;
    let rep = try_compute_frtb_sec_non_ctp_drc(&same_bucket).unwrap();
    assert!(rep.total_drc.abs() < 1e-12);
}

#[test]
fn ctp_interval_uses_the_same_lot_scaled_jtd_as_the_primal() {
    let empty = FrtbCtpDrcSpec { positions: vec![] };
    let sbm = FrtbSecSbmSpec {
        risk_class: FrtbSecSbmRiskClass::CsrSecCtp,
        buckets: vec![],
        custom_inter_bucket_corr: None,
    };
    for instrument in [
        FrtbCtpInstrumentKind::UntranchedIndex {
            is_long: true,
            index_notional: 1.8282630035073548e16,
            mtm_pnl: -1.305315081156887e16,
            lgd: 0.7139646093875771,
            default_risk_weight: 1.,
        },
        FrtbCtpInstrumentKind::SingleNameConstituent {
            is_long: true,
            notional: 1.8282630035073548e16,
            mtm_pnl: -1.305315081156887e16,
            lgd: 0.7139646093875771,
            default_risk_weight: 1.,
            constituent_id: "a".into(),
            index_decomposition_weight: 1.,
        },
        FrtbCtpInstrumentKind::try_index_at_market_value(true, 1e-200, 1e200, 1.).unwrap(),
        FrtbCtpInstrumentKind::try_index_at_market_value(true, 1e200, 1e-200, 1.).unwrap(),
    ] {
        let h = [FrtbCtpHedgeLotSpec {
            hedge_id: "h".into(),
            unit_sbm_deltas: vec![],
            unit_drc_positions: vec![FrtbCtpPosition {
                position_id: "a".into(),
                bucket_id: 1,
                pool_id: "q".into(),
                maturity_years: 2.,
                instrument,
            }],
        }];
        let value = evaluate_ctp_drc_and_sbm_at_lots(&empty, &sbm, &h, &[53.])
            .unwrap()
            .0
            .total_drc;
        let ((lo, hi), _) =
            enclose_ctp_drc_and_sbm_interval(&empty, &sbm, &h, &[(53., 53.)]).unwrap();
        assert!((lo..=hi).contains(&value), "{value} outside [{lo},{hi}]");
        if value != 128. {
            assert!((hi - lo) / value < 1e-12);
        }
    }
}

#[test]
fn repeated_tranche_index_and_constituent_faces_keep_the_unhedged_amount() {
    let c = Dual2::<1>::from_f64;
    let x = Dual2::variable(1., 0);
    for kind in 0..3 {
        let pos = |id: &str, side, v| FrtbCtpPosition {
            position_id: id.into(),
            bucket_id: 1,
            pool_id: "p".into(),
            maturity_years: 2.,
            instrument: match kind {
                0 => FrtbCtpInstrumentKind::try_index_at_market_value(side, v, v, 1.).unwrap(),
                1 => FrtbCtpInstrumentKind::try_constituent_at_market_value(
                    side, "name", v, v, 1., 1.,
                )
                .unwrap(),
                _ => FrtbCtpInstrumentKind::Tranche {
                    is_long: side,
                    attachment: c(0.),
                    detachment: c(0.1),
                    pool_notional: v,
                    market_value: v,
                    approach: SecTrancheCapitalApproach::SecSa {
                        k_sa: c(0.2),
                        delinquent_ratio_w: c(0.),
                        is_senior: false,
                        is_stc: false,
                        is_resecuritization: false,
                    },
                },
            },
        };
        let large = c(1e200);
        for small in [1., 1e-200] {
            let b = FrtbCtpDrcSpec {
                positions: vec![
                    pos("a", true, large),
                    pos("b", true, x * small),
                    pos("c", false, large),
                ],
            };
            let k = try_compute_frtb_ctp_drc(&b).unwrap().total_drc;
            assert_eq!(k.into_parts(), (x * small).into_parts());
        }
        let b = FrtbCtpDrcSpec {
            positions: vec![pos("a", true, large), pos("b", false, x)],
        };
        let k = try_compute_frtb_ctp_drc(&b).unwrap().total_drc;
        assert_eq!(k.d1, [-1.]);
    }
}

#[test]
fn curvature_enclosure_follows_priced_hedge_order_including_other() {
    for id in [1, 16] {
        let empty = FrtbCtpDrcSpec { positions: vec![] };
        let mut bucket = sec_sbm_delta_only_bucket(id, vec![0.], vec![0.], vec![vec![1.]]);
        bucket.curvature_up_pnl = vec![0.];
        bucket.curvature_down_pnl = vec![0.];
        bucket.curvature_shock_weights = vec![0.7139646093875771];
        let sbm = FrtbSecSbmSpec {
            risk_class: FrtbSecSbmRiskClass::CsrSecCtp,
            buckets: vec![bucket],
            custom_inter_bucket_corr: None,
        };
        let h = [FrtbCtpHedgeLotSpec {
            hedge_id: "h".into(),
            unit_drc_positions: vec![],
            unit_sbm_deltas: vec![FrtbCtpBucketSensitivityDelta {
                bucket_id: id,
                delta_per_lot: vec![1.8282630035073548e16],
                vega_per_lot: vec![],
                curvature_up_pnl_per_lot: vec![1.305315081156887e16],
                curvature_down_pnl_per_lot: vec![0.],
            }],
        }];
        let exact = evaluate_ctp_drc_and_sbm_at_lots(&empty, &sbm, &h, &[53.])
            .unwrap()
            .1
            .charge;
        let (_, (lo, hi)) =
            enclose_ctp_drc_and_sbm_interval(&empty, &sbm, &h, &[(53., 53.)]).unwrap();
        assert_eq!(exact, 128.);
        assert!((lo..=hi).contains(&exact), "{exact} outside [{lo},{hi}]");
    }
}

#[test]
fn sbm_singleton_bounds_cover_large_and_tiny_cash_scales() {
    for amount in [1e-200, 1., 1e200] {
        let empty = FrtbCtpDrcSpec { positions: vec![] };
        let mut bucket = sec_sbm_delta_only_bucket(1, vec![amount], vec![0.1], vec![vec![1.]]);
        bucket.curvature_up_pnl = vec![-amount];
        bucket.curvature_down_pnl = vec![0.];
        bucket.curvature_shock_weights = vec![0.1];
        let sbm = FrtbSecSbmSpec {
            risk_class: FrtbSecSbmRiskClass::CsrSecCtp,
            buckets: vec![bucket],
            custom_inter_bucket_corr: None,
        };
        let value = try_compute_frtb_sec_sbm(&sbm).unwrap().charge;
        let (_, (lo, hi)) = enclose_ctp_drc_and_sbm_interval(&empty, &sbm, &[], &[]).unwrap();
        assert!((lo..=hi).contains(&value));
        assert!((hi - lo) / value < 1e-12, "{value} in [{lo},{hi}]");
    }
}

#[test]
fn ssfa_wide_slice_preserves_a_small_pool_charge_and_its_greeks() {
    // At p=1 the full pool gives k(2−exp(1−1/k)).
    let c = Dual2::<1>::from_f64;
    for k in [1e-2, 1e-30, 1e-103, 1e-210, 1e-310] {
        let q = compute_sec_tranche_k_ssfa(Dual2::variable(k, 0), c(1.), c(0.), c(1.)).unwrap();
        let decay = (1. - 1. / k).exp();
        assert!((q.val / k - (2. - decay)).abs() < 1e-14);
        assert!((q.d1[0] - 2.).abs() < 1e-14);
        if decay == 0. {
            assert_eq!(q.d2[0][0], 0.);
        } else {
            assert!((q.d2[0][0] * k.powi(3) / decay + 1.).abs() < 1e-13);
        }
    }
    let k = 1e-310;
    let x = Dual2::<1>::variable(1., 0) * k;
    let a = compute_sec_tranche_k_ssfa(x, c(1.), x * 2., x * 3.).unwrap();
    // Common rescaling leaves both dimensionless boundaries unchanged.
    assert!((a.val - ((-1_f64).exp() - (-2_f64).exp())).abs() < 1e-13);
    assert_eq!((a.d1[0], a.d2[0][0]), (0., 0.));
}
