#![allow(dead_code, unused_imports)]
use super::*;

#[cfg(test)]
mod domain_suite_25_tests {
    use super::*;
    use ql_curves::{FlatForwardCurve, YieldTermStructure};
    use ql_time::Date;
    #[test]
    fn kth_heterogeneous_recovery_partition_of_unity() {
        let d = Date::from_ymd(2024, 1, 1).unwrap();
        let disc = FlatForwardCurve::new(d, 0.03);
        let c1 =
            crate::SurvivalProbabilityCurve::new(d, vec![1., 2., 3.], vec![0.015, 0.015, 0.015]);
        let c2 =
            crate::SurvivalProbabilityCurve::new(d, vec![1., 2., 3.], vec![0.045, 0.045, 0.045]);
        let c3 =
            crate::SurvivalProbabilityCurve::new(d, vec![1., 2., 3.], vec![0.075, 0.075, 0.075]);
        let curves = vec![c1.clone(), c2.clone(), c3.clone()];
        let recs = vec![0.10, 0.45, 0.80];
        let times = vec![0.5, 1.0, 1.5, 2.0, 2.5, 3.0];
        let accruals = vec![0.5; 6];
        let mut sum_prot = 0.0;
        for k in 1..=3 {
            let s = KthToDefaultBasketSpec {
                k,
                notional: 100.0,
                running_spread: 0.01,
                correlation: 0.0,
                recovery_rates: recs.clone(),
                payment_times: times.clone(),
                accruals: accruals.clone(),
            };
            let val = price_kth_to_default_basket(&s, &curves, &disc).protection_leg_npv;
            sum_prot += val;
        }
        let mut single_sum = 0.0;
        for (c, r) in curves.iter().zip(recs.iter()) {
            let mut prev = 1.0;
            for &t in &times {
                let q = c.survival_probability(t);
                single_sum += 100.0 * (1.0 - r) * disc.discount_factor(t) * (prev - q);
                prev = q;
            }
        }
        assert!((sum_prot - single_sum).abs() < 1e-10);
    }
}

#[cfg(test)]
mod domain_suite_28_tests {
    use super::*;
    use ql_ad::Dual;
    #[test]
    fn base_correlation_reprices_tranches_and_matches_fd() {
        let times = vec![1.0, 2.0, 3.0, 4.0, 5.0];
        let (p1, a1) = base_tranche_legs(0.03, 0.20, 0.02, 0.4, 0.03, &times);
        let (p2, a2) = base_tranche_legs(0.07, 0.32, 0.02, 0.4, 0.03, &times);
        let s1 = p1 / a1;
        let s2 = (p2 - p1) / (a2 - a1);
        let quotes = vec![
            BaseCorrelationTrancheQuote {
                attachment: 0.0,
                detachment: 0.03,
                running_spread: s1,
                upfront: 0.0,
            },
            BaseCorrelationTrancheQuote {
                attachment: 0.03,
                detachment: 0.07,
                running_spread: s2,
                upfront: 0.0,
            },
        ];
        let bc = bootstrap_base_correlation_curve(&quotes, 0.02, 0.4, 0.03, &times);
        assert!((bc.base_correlations[0] - 0.20).abs() < 1e-4);
        assert!((bc.base_correlations[1] - 0.32).abs() < 1e-4);
        let (npv2, fair2, _) = price_mezzanine_tranche_base_correlation(&bc, 0.03, 0.07, s2, 100.0);
        assert!(npv2.abs() < 1e-4 && (fair2 - s2).abs() < 1e-5);
        let h = 1e-5;
        let eval_s1 = |sp: f64| {
            let mut q = quotes.clone();
            q[0].running_spread = sp;
            bootstrap_base_correlation_curve(&q, 0.02, 0.4, 0.03, &times).base_correlations[0]
        };
        let fd = (eval_s1(s1 + h) - eval_s1(s1 - h)) / (2.0 * h);
        type D = Dual<1>;
        let qd = vec![
            BaseCorrelationTrancheQuote {
                attachment: 0.0,
                detachment: 0.03,
                running_spread: D::variable(s1, 0),
                upfront: D::zero(),
            },
            BaseCorrelationTrancheQuote {
                attachment: 0.03,
                detachment: 0.07,
                running_spread: D::from_value(s2),
                upfront: D::zero(),
            },
        ];
        let bcd = bootstrap_base_correlation_curve(
            &qd,
            D::from_value(0.02),
            D::from_value(0.4),
            D::from_value(0.03),
            &times,
        );
        assert!((bcd.base_correlations[0].d[0] - fd).abs() < 1e-4);
    }
}

#[cfg(test)]
mod domain_suite_34_tests {
    use super::*;
    use ql_ad::Dual;
    #[test]
    fn okane_dual_fd_parity_and_tail() {
        let make = |nu| OKaneBespokeBaseCorrelationSpec {
            index_detachments: vec![0.03, 0.07, 0.10, 0.15],
            index_base_correlations: vec![0.35, 0.40, 0.45, 0.50],
            index_expected_loss: 0.04,
            bespoke_hazard_rates: vec![0.02; 5],
            bespoke_recovery_rate: 0.4,
            bespoke_attachment: 0.03,
            bespoke_detachment: 0.10,
            strike_mapping_exponent_gamma: 1.0,
            student_t_dof_nu: nu,
            maturity: 5.0,
            risk_free_rate: 0.02,
        };
        let r = price_okane_bespoke_tranche_and_student_t_basket(&make(6.0));
        let h = 1e-5;
        let fd = (price_okane_bespoke_tranche_and_student_t_basket(&make(6.0 + h))
            .student_t_copula_senior_tranche_loss
            - price_okane_bespoke_tranche_and_student_t_basket(&make(6.0 - h))
                .student_t_copula_senior_tranche_loss)
            / (2.0 * h);
        let ad =
            price_okane_bespoke_tranche_and_student_t_basket(&OKaneBespokeBaseCorrelationSpec {
                index_detachments: vec![
                    Dual::<1>::from_value(0.03),
                    Dual::<1>::from_value(0.07),
                    Dual::<1>::from_value(0.10),
                    Dual::<1>::from_value(0.15),
                ],
                index_base_correlations: vec![
                    Dual::<1>::from_value(0.35),
                    Dual::<1>::from_value(0.40),
                    Dual::<1>::from_value(0.45),
                    Dual::<1>::from_value(0.50),
                ],
                index_expected_loss: Dual::<1>::from_value(0.04),
                bespoke_hazard_rates: vec![Dual::<1>::from_value(0.02); 5],
                bespoke_recovery_rate: Dual::<1>::from_value(0.4),
                bespoke_attachment: Dual::<1>::from_value(0.03),
                bespoke_detachment: Dual::<1>::from_value(0.10),
                strike_mapping_exponent_gamma: Dual::<1>::from_value(1.0),
                student_t_dof_nu: Dual::<1>::variable(6.0, 0),
                maturity: Dual::<1>::from_value(5.0),
                risk_free_rate: Dual::<1>::from_value(0.02),
            });
        assert!(r.student_t_tail_dependence_lambda.val() > 0.0);
        assert!(
            r.student_t_copula_senior_tranche_loss.val()
                > r.gaussian_copula_senior_tranche_loss.val()
        );
        assert!((ad.student_t_copula_senior_tranche_loss.d[0] - fd).abs() < 1e-5);
        let v = vasicek_lhp_closed_form_base_tranche_loss(0.02, 0.4, 0.1, 0.2);
        let vd = vasicek_lhp_closed_form_base_tranche_loss(
            Dual::<1>::variable(0.02, 0),
            Dual::<1>::from_value(0.4),
            Dual::<1>::from_value(0.1),
            Dual::<1>::from_value(0.2),
        );
        assert!(v.val().is_finite() && vd.d[0].is_finite());
    }
}

#[cfg(test)]
mod laurent_gregory_cdo_suite64_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn laurent_gregory_recursive_cdo_invariants_and_ad_parity() {
        let base = LaurentGregoryRecursiveCdoSpec {
            attachment_point_ka: 0.03_f64,
            detachment_point_kd: 0.07,
            recovery_rate_rec: 0.40,
            tier_hazard_rates_lambda: [0.008, 0.020, 0.045],
            tier_factor_correlations_rho: [0.25, 0.35, 0.45],
            risk_free_rate_r: 0.04,
            maturity_years_t: 5.0,
        };
        let r0 = evaluate_laurent_gregory_fft_recursion_synthetic_cdo_tranche(&base);
        assert!(r0.terminal_expected_tranche_loss_fraction > 0.0);
        assert!(r0.tranche_protection_leg_pv > 0.0);
        assert!(r0.risky_tranche_annuity_pv01 > 2.0);
        assert!(r0.fair_tranche_running_spread_bps > 50.0);

        let inputs = [
            base.attachment_point_ka,
            base.detachment_point_kd,
            base.recovery_rate_rec,
            base.tier_hazard_rates_lambda[0],
            base.tier_factor_correlations_rho[0],
            base.risk_free_rate_r,
            base.maturity_years_t,
        ];
        let mut dual_in = [Dual::<7>::from_f64(0.0); 7];
        for i in 0..7 {
            dual_in[i] = Dual::variable(inputs[i], i);
        }
        let spec_ad = LaurentGregoryRecursiveCdoSpec {
            attachment_point_ka: dual_in[0],
            detachment_point_kd: dual_in[1],
            recovery_rate_rec: dual_in[2],
            tier_hazard_rates_lambda: [
                dual_in[3],
                Dual::from_f64(base.tier_hazard_rates_lambda[1]),
                Dual::from_f64(base.tier_hazard_rates_lambda[2]),
            ],
            tier_factor_correlations_rho: [
                dual_in[4],
                Dual::from_f64(base.tier_factor_correlations_rho[1]),
                Dual::from_f64(base.tier_factor_correlations_rho[2]),
            ],
            risk_free_rate_r: dual_in[5],
            maturity_years_t: dual_in[6],
        };
        let r_ad = evaluate_laurent_gregory_fft_recursion_synthetic_cdo_tranche(&spec_ad);
        let eps = 1e-6;
        for i in 0..7 {
            let mut p = inputs;
            let mut m = inputs;
            p[i] += eps;
            m[i] -= eps;
            let mk = |v: [f64; 7]| LaurentGregoryRecursiveCdoSpec {
                attachment_point_ka: v[0],
                detachment_point_kd: v[1],
                recovery_rate_rec: v[2],
                tier_hazard_rates_lambda: [
                    v[3],
                    base.tier_hazard_rates_lambda[1],
                    base.tier_hazard_rates_lambda[2],
                ],
                tier_factor_correlations_rho: [
                    v[4],
                    base.tier_factor_correlations_rho[1],
                    base.tier_factor_correlations_rho[2],
                ],
                risk_free_rate_r: v[5],
                maturity_years_t: v[6],
            };
            let rp = evaluate_laurent_gregory_fft_recursion_synthetic_cdo_tranche(&mk(p));
            let rm = evaluate_laurent_gregory_fft_recursion_synthetic_cdo_tranche(&mk(m));
            let fd = (rp.fair_tranche_running_spread_bps - rm.fair_tranche_running_spread_bps)
                / (2.0 * eps);
            assert!(
                r_ad.fair_tranche_running_spread_bps.d[i].abs() > 1e-6,
                "zero derivative at {i}"
            );
            assert!((r_ad.fair_tranche_running_spread_bps.d[i] - fd).abs() < 1e-3);
        }
    }
}

#[cfg(test)]
mod errais_giesecke_goldberg_hawkes_credit_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn errais_giesecke_goldberg_hawkes_credit_invariants_and_ad_parity() {
        let base = ErraisGieseckeGoldbergHawkesCreditSpec {
            initial_default_intensity_lambda0: 0.035_f64,
            long_run_baseline_intensity_mu: 0.025_f64,
            mean_reversion_speed_kappa: 1.40_f64,
            self_exciting_contagion_impact_delta: 0.95_f64,
            expected_loss_per_default_ell: 0.60_f64,
            horizon_years_t: 5.0_f64,
            tranche_detachment_fraction_d: 0.12_f64,
        };
        let r0 = evaluate_errais_giesecke_goldberg_hawkes_contagion_credit_loss(&base);
        assert!(r0.contagion_branching_ratio_eta > 0.0 && r0.contagion_branching_ratio_eta < 1.0);
        assert!(r0.contagion_adjusted_tranche_risk_charge > r0.expected_cumulative_portfolio_loss);

        let x0 = [
            base.initial_default_intensity_lambda0,
            base.long_run_baseline_intensity_mu,
            base.mean_reversion_speed_kappa,
            base.self_exciting_contagion_impact_delta,
            base.expected_loss_per_default_ell,
            base.horizon_years_t,
            base.tranche_detachment_fraction_d,
        ];
        let mut xd = [Dual::<7>::from_f64(0.0); 7];
        for i in 0..7 {
            xd[i] = Dual::variable(x0[i], i);
        }
        let rad = evaluate_errais_giesecke_goldberg_hawkes_contagion_credit_loss(
            &ErraisGieseckeGoldbergHawkesCreditSpec {
                initial_default_intensity_lambda0: xd[0],
                long_run_baseline_intensity_mu: xd[1],
                mean_reversion_speed_kappa: xd[2],
                self_exciting_contagion_impact_delta: xd[3],
                expected_loss_per_default_ell: xd[4],
                horizon_years_t: xd[5],
                tranche_detachment_fraction_d: xd[6],
            },
        );
        let h = 1e-6;
        for i in 0..7 {
            let mut xp = x0;
            let mut xm = x0;
            xp[i] += h;
            xm[i] -= h;
            let rp = evaluate_errais_giesecke_goldberg_hawkes_contagion_credit_loss(
                &ErraisGieseckeGoldbergHawkesCreditSpec {
                    initial_default_intensity_lambda0: xp[0],
                    long_run_baseline_intensity_mu: xp[1],
                    mean_reversion_speed_kappa: xp[2],
                    self_exciting_contagion_impact_delta: xp[3],
                    expected_loss_per_default_ell: xp[4],
                    horizon_years_t: xp[5],
                    tranche_detachment_fraction_d: xp[6],
                },
            );
            let rm = evaluate_errais_giesecke_goldberg_hawkes_contagion_credit_loss(
                &ErraisGieseckeGoldbergHawkesCreditSpec {
                    initial_default_intensity_lambda0: xm[0],
                    long_run_baseline_intensity_mu: xm[1],
                    mean_reversion_speed_kappa: xm[2],
                    self_exciting_contagion_impact_delta: xm[3],
                    expected_loss_per_default_ell: xm[4],
                    horizon_years_t: xm[5],
                    tranche_detachment_fraction_d: xm[6],
                },
            );
            let fd = (rp.contagion_adjusted_tranche_risk_charge
                - rm.contagion_adjusted_tranche_risk_charge)
                / (2.0 * h);
            assert!(rad.contagion_adjusted_tranche_risk_charge.d[i].abs() > 1e-9);
            assert!((rad.contagion_adjusted_tranche_risk_charge.d[i] - fd).abs() < 1e-6);
        }
    }
}

#[cfg(test)]
mod collin_dufresne_goldstein_yang_super_senior_cdo_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn collin_dufresne_goldstein_yang_super_senior_cdo_invariants_and_ad_parity() {
        let base = CollinDufresneGoldsteinYangSuperSeniorCdoSpec {
            idiosyncratic_hazard_rate_lambda_i: 0.015_f64,
            catastrophic_macro_jump_intensity_lambda_m: 0.018_f64,
            macro_crisis_conditional_default_prob_p_m: 0.36_f64,
            loss_given_default_lgd: 0.60_f64,
            super_senior_attachment_a: 0.15_f64,
            super_senior_detachment_d: 0.30_f64,
            risk_free_rate_r: 0.036_f64,
            maturity_years_t: 5.0_f64,
        };
        let r0 = evaluate_collin_dufresne_goldstein_yang_super_senior_cdo(&base);
        assert!(r0.super_senior_conditional_tranche_loss_fraction > 0.0);
        assert!(r0.super_senior_tranche_par_spread_bps > 0.0);

        let x0 = [
            base.idiosyncratic_hazard_rate_lambda_i,
            base.catastrophic_macro_jump_intensity_lambda_m,
            base.macro_crisis_conditional_default_prob_p_m,
            base.loss_given_default_lgd,
            base.super_senior_attachment_a,
            base.super_senior_detachment_d,
            base.risk_free_rate_r,
            base.maturity_years_t,
        ];
        let mut xd = [Dual::<8>::from_f64(0.0); 8];
        for i in 0..8 {
            xd[i] = Dual::variable(x0[i], i);
        }
        let rad = evaluate_collin_dufresne_goldstein_yang_super_senior_cdo(
            &CollinDufresneGoldsteinYangSuperSeniorCdoSpec {
                idiosyncratic_hazard_rate_lambda_i: xd[0],
                catastrophic_macro_jump_intensity_lambda_m: xd[1],
                macro_crisis_conditional_default_prob_p_m: xd[2],
                loss_given_default_lgd: xd[3],
                super_senior_attachment_a: xd[4],
                super_senior_detachment_d: xd[5],
                risk_free_rate_r: xd[6],
                maturity_years_t: xd[7],
            },
        );
        let h = 1e-6;
        for i in 0..8 {
            let mut xp = x0;
            let mut xm = x0;
            xp[i] += h;
            xm[i] -= h;
            let rp = evaluate_collin_dufresne_goldstein_yang_super_senior_cdo(
                &CollinDufresneGoldsteinYangSuperSeniorCdoSpec {
                    idiosyncratic_hazard_rate_lambda_i: xp[0],
                    catastrophic_macro_jump_intensity_lambda_m: xp[1],
                    macro_crisis_conditional_default_prob_p_m: xp[2],
                    loss_given_default_lgd: xp[3],
                    super_senior_attachment_a: xp[4],
                    super_senior_detachment_d: xp[5],
                    risk_free_rate_r: xp[6],
                    maturity_years_t: xp[7],
                },
            );
            let rm = evaluate_collin_dufresne_goldstein_yang_super_senior_cdo(
                &CollinDufresneGoldsteinYangSuperSeniorCdoSpec {
                    idiosyncratic_hazard_rate_lambda_i: xm[0],
                    catastrophic_macro_jump_intensity_lambda_m: xm[1],
                    macro_crisis_conditional_default_prob_p_m: xm[2],
                    loss_given_default_lgd: xm[3],
                    super_senior_attachment_a: xm[4],
                    super_senior_detachment_d: xm[5],
                    risk_free_rate_r: xm[6],
                    maturity_years_t: xm[7],
                },
            );
            let fd = (rp.super_senior_tranche_par_spread_bps
                - rm.super_senior_tranche_par_spread_bps)
                / (2.0 * h);
            assert!(rad.super_senior_tranche_par_spread_bps.d[i].abs() > 1e-9);
            assert!((rad.super_senior_tranche_par_spread_bps.d[i] - fd).abs() < 1e-5);
        }
    }
}

#[cfg(test)]
mod azizpour_giesecke_schwenkler_clustering_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn azizpour_giesecke_schwenkler_clustering_invariants_and_ad_parity() {
        let base = AzizpourGieseckeSchwenklerDefaultClusteringSpec {
            baseline_macro_intensity_lambda0: 0.45_f64,
            latent_frailty_intensity_y: 0.32_f64,
            contagion_self_excitation_delta: 0.55_f64,
            contagion_decay_speed_kappa: 1.40_f64,
            recent_default_cluster_shock_n: 1.20_f64,
            loss_given_default_lgd: 0.60_f64,
            senior_tranche_attachment_k: 0.12_f64,
            horizon_years_t: 5.0_f64,
        };
        let r0 = evaluate_azizpour_giesecke_schwenkler_default_clustering(&base);
        assert!(
            r0.expected_clustered_default_count
                > base.baseline_macro_intensity_lambda0 * base.horizon_years_t
        );
        assert!(
            r0.contagion_frailty_clustering_share > 0.30
                && r0.contagion_frailty_clustering_share < 1.0
        );
        assert!(r0.senior_tranche_clustered_loss_bps > 0.0);

        let x0 = [
            base.baseline_macro_intensity_lambda0,
            base.latent_frailty_intensity_y,
            base.contagion_self_excitation_delta,
            base.contagion_decay_speed_kappa,
            base.recent_default_cluster_shock_n,
            base.loss_given_default_lgd,
            base.senior_tranche_attachment_k,
            base.horizon_years_t,
        ];
        let mut xd = [Dual::<8>::from_f64(0.0); 8];
        for i in 0..8 {
            xd[i] = Dual::variable(x0[i], i);
        }
        let rad = evaluate_azizpour_giesecke_schwenkler_default_clustering(
            &AzizpourGieseckeSchwenklerDefaultClusteringSpec {
                baseline_macro_intensity_lambda0: xd[0],
                latent_frailty_intensity_y: xd[1],
                contagion_self_excitation_delta: xd[2],
                contagion_decay_speed_kappa: xd[3],
                recent_default_cluster_shock_n: xd[4],
                loss_given_default_lgd: xd[5],
                senior_tranche_attachment_k: xd[6],
                horizon_years_t: xd[7],
            },
        );
        let h = 1e-6;
        for i in 0..8 {
            let mut xp = x0;
            let mut xm = x0;
            xp[i] += h;
            xm[i] -= h;
            let rp = evaluate_azizpour_giesecke_schwenkler_default_clustering(
                &AzizpourGieseckeSchwenklerDefaultClusteringSpec {
                    baseline_macro_intensity_lambda0: xp[0],
                    latent_frailty_intensity_y: xp[1],
                    contagion_self_excitation_delta: xp[2],
                    contagion_decay_speed_kappa: xp[3],
                    recent_default_cluster_shock_n: xp[4],
                    loss_given_default_lgd: xp[5],
                    senior_tranche_attachment_k: xp[6],
                    horizon_years_t: xp[7],
                },
            );
            let rm = evaluate_azizpour_giesecke_schwenkler_default_clustering(
                &AzizpourGieseckeSchwenklerDefaultClusteringSpec {
                    baseline_macro_intensity_lambda0: xm[0],
                    latent_frailty_intensity_y: xm[1],
                    contagion_self_excitation_delta: xm[2],
                    contagion_decay_speed_kappa: xm[3],
                    recent_default_cluster_shock_n: xm[4],
                    loss_given_default_lgd: xm[5],
                    senior_tranche_attachment_k: xm[6],
                    horizon_years_t: xm[7],
                },
            );
            let fd = (rp.senior_tranche_clustered_loss_bps - rm.senior_tranche_clustered_loss_bps)
                / (2.0 * h);
            assert!(rad.senior_tranche_clustered_loss_bps.d[i].abs() > 1e-9);
            assert!((rad.senior_tranche_clustered_loss_bps.d[i] - fd).abs() < 1e-4);
        }
    }
}

#[cfg(test)]
mod berndt_duffie_credit_risk_premium_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn berndt_duffie_credit_risk_premium_invariants_and_ad_parity() {
        let base = BerndtDuffieCreditRiskPremiumSpec {
            moodys_kmv_physical_edf_intensity: 0.0085_f64,
            physical_loss_given_default_lgd: 0.58_f64,
            risk_neutral_lgd_markup_xi: 1.12_f64,
            macro_cycle_distress_z: 0.40_f64,
            default_event_jump_risk_aversion_gamma: 7.5_f64,
            cds_maturity_years_t: 5.0_f64,
        };
        let r0 = evaluate_berndt_duffie_credit_risk_premium_ratio(&base);
        assert!(r0.default_risk_premium_coverage_ratio > 2.0);
        assert!(r0.par_cds_spread_bps > r0.actuarial_expected_loss_spread_bps);
        assert!(r0.credit_risk_premium_wedge_bps > 0.0);

        let x0 = [
            base.moodys_kmv_physical_edf_intensity,
            base.physical_loss_given_default_lgd,
            base.risk_neutral_lgd_markup_xi,
            base.macro_cycle_distress_z,
            base.default_event_jump_risk_aversion_gamma,
            base.cds_maturity_years_t,
        ];
        let mut xd = [Dual::<6>::from_f64(0.0); 6];
        for i in 0..6 {
            xd[i] = Dual::variable(x0[i], i);
        }
        let rad =
            evaluate_berndt_duffie_credit_risk_premium_ratio(&BerndtDuffieCreditRiskPremiumSpec {
                moodys_kmv_physical_edf_intensity: xd[0],
                physical_loss_given_default_lgd: xd[1],
                risk_neutral_lgd_markup_xi: xd[2],
                macro_cycle_distress_z: xd[3],
                default_event_jump_risk_aversion_gamma: xd[4],
                cds_maturity_years_t: xd[5],
            });
        let h = 1e-6;
        for i in 0..6 {
            let mut xp = x0;
            let mut xm = x0;
            xp[i] += h;
            xm[i] -= h;
            let rp = evaluate_berndt_duffie_credit_risk_premium_ratio(
                &BerndtDuffieCreditRiskPremiumSpec {
                    moodys_kmv_physical_edf_intensity: xp[0],
                    physical_loss_given_default_lgd: xp[1],
                    risk_neutral_lgd_markup_xi: xp[2],
                    macro_cycle_distress_z: xp[3],
                    default_event_jump_risk_aversion_gamma: xp[4],
                    cds_maturity_years_t: xp[5],
                },
            );
            let rm = evaluate_berndt_duffie_credit_risk_premium_ratio(
                &BerndtDuffieCreditRiskPremiumSpec {
                    moodys_kmv_physical_edf_intensity: xm[0],
                    physical_loss_given_default_lgd: xm[1],
                    risk_neutral_lgd_markup_xi: xm[2],
                    macro_cycle_distress_z: xm[3],
                    default_event_jump_risk_aversion_gamma: xm[4],
                    cds_maturity_years_t: xm[5],
                },
            );
            let fd =
                (rp.credit_risk_premium_wedge_bps - rm.credit_risk_premium_wedge_bps) / (2.0 * h);
            assert!(rad.credit_risk_premium_wedge_bps.d[i].abs() > 1e-9);
            assert!((rad.credit_risk_premium_wedge_bps.d[i] - fd).abs() < 1e-4);
        }
    }
}

#[cfg(test)]
mod giesecke_longstaff_schaefer_strebulaev_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn glss_default_regime_invariants_and_ad_parity() {
        let base = GieseckeLongstaffSchaeferStrebulaevDefaultSpec {
            low_regime_hazard_rate_lambda_l: 0.0035_f64,
            high_regime_hazard_rate_lambda_h: 0.0420_f64,
            equity_market_volatility_sigma_eq: 0.24_f64,
            trailing_equity_return_r_eq: -0.05_f64,
            real_gdp_growth_rate_g: 0.015_f64,
            loss_given_default_lgd: 0.55_f64,
        };
        let r0 = evaluate_giesecke_longstaff_schaefer_strebulaev_default_regime(&base);
        assert!(
            r0.high_default_regime_probability > 0.0 && r0.high_default_regime_probability < 1.0
        );
        assert!(r0.secular_regime_credit_spread_bps > r0.actuarial_expected_loss_bps);

        let x0 = [
            base.low_regime_hazard_rate_lambda_l,
            base.high_regime_hazard_rate_lambda_h,
            base.equity_market_volatility_sigma_eq,
            base.trailing_equity_return_r_eq,
            base.real_gdp_growth_rate_g,
            base.loss_given_default_lgd,
        ];
        let mut xd = [Dual::<6>::from_f64(0.0); 6];
        for i in 0..6 {
            xd[i] = Dual::variable(x0[i], i);
        }
        let rad = evaluate_giesecke_longstaff_schaefer_strebulaev_default_regime(
            &GieseckeLongstaffSchaeferStrebulaevDefaultSpec {
                low_regime_hazard_rate_lambda_l: xd[0],
                high_regime_hazard_rate_lambda_h: xd[1],
                equity_market_volatility_sigma_eq: xd[2],
                trailing_equity_return_r_eq: xd[3],
                real_gdp_growth_rate_g: xd[4],
                loss_given_default_lgd: xd[5],
            },
        );
        let h = 1e-6;
        for i in 0..6 {
            let mut xp = x0;
            let mut xm = x0;
            xp[i] += h;
            xm[i] -= h;
            let rp = evaluate_giesecke_longstaff_schaefer_strebulaev_default_regime(
                &GieseckeLongstaffSchaeferStrebulaevDefaultSpec {
                    low_regime_hazard_rate_lambda_l: xp[0],
                    high_regime_hazard_rate_lambda_h: xp[1],
                    equity_market_volatility_sigma_eq: xp[2],
                    trailing_equity_return_r_eq: xp[3],
                    real_gdp_growth_rate_g: xp[4],
                    loss_given_default_lgd: xp[5],
                },
            );
            let rm = evaluate_giesecke_longstaff_schaefer_strebulaev_default_regime(
                &GieseckeLongstaffSchaeferStrebulaevDefaultSpec {
                    low_regime_hazard_rate_lambda_l: xm[0],
                    high_regime_hazard_rate_lambda_h: xm[1],
                    equity_market_volatility_sigma_eq: xm[2],
                    trailing_equity_return_r_eq: xm[3],
                    real_gdp_growth_rate_g: xm[4],
                    loss_given_default_lgd: xm[5],
                },
            );
            let fd = (rp.secular_regime_credit_spread_bps - rm.secular_regime_credit_spread_bps)
                / (2.0 * h);
            assert!(rad.secular_regime_credit_spread_bps.d[i].abs() > 1e-9);
            assert!((rad.secular_regime_credit_spread_bps.d[i] - fd).abs() < 1e-4);
        }
    }
}

#[cfg(test)]
mod hackbarth_miao_morellec_regime_credit_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn hmm_regime_credit_invariants_and_ad_parity() {
        let base = HackbarthMiaoMorellecRegimeCreditSpec {
            idiosyncratic_cashflow_coverage_x: 2.15_f64,
            expansion_cashflow_multiplier_alpha_h: 1.22_f64,
            recession_cashflow_multiplier_alpha_l: 0.78_f64,
            expansion_to_recession_hazard_lambda_hl: 0.24_f64,
            recession_to_expansion_hazard_lambda_lh: 0.65_f64,
            idiosyncratic_volatility_sigma_x: 0.25_f64,
        };
        let r0 = evaluate_hackbarth_miao_morellec_regime_capital_structure_spread(&base);
        assert!(r0.recession_default_threshold_xl > r0.expansion_default_threshold_xh);
        assert!(
            r0.regime_weighted_default_probability > 0.0
                && r0.regime_weighted_default_probability < 1.0
        );
        assert!(r0.hackbarth_miao_morellec_credit_spread_bps > 25.0);

        let x0 = [
            base.idiosyncratic_cashflow_coverage_x,
            base.expansion_cashflow_multiplier_alpha_h,
            base.recession_cashflow_multiplier_alpha_l,
            base.expansion_to_recession_hazard_lambda_hl,
            base.recession_to_expansion_hazard_lambda_lh,
            base.idiosyncratic_volatility_sigma_x,
        ];
        let mut xd = [Dual::<6>::from_f64(0.0); 6];
        for i in 0..6 {
            xd[i] = Dual::variable(x0[i], i);
        }
        let rad = evaluate_hackbarth_miao_morellec_regime_capital_structure_spread(
            &HackbarthMiaoMorellecRegimeCreditSpec {
                idiosyncratic_cashflow_coverage_x: xd[0],
                expansion_cashflow_multiplier_alpha_h: xd[1],
                recession_cashflow_multiplier_alpha_l: xd[2],
                expansion_to_recession_hazard_lambda_hl: xd[3],
                recession_to_expansion_hazard_lambda_lh: xd[4],
                idiosyncratic_volatility_sigma_x: xd[5],
            },
        );
        let h = 1e-7;
        for i in 0..6 {
            let mut xp = x0;
            let mut xm = x0;
            xp[i] += h;
            xm[i] -= h;
            let rp = evaluate_hackbarth_miao_morellec_regime_capital_structure_spread(
                &HackbarthMiaoMorellecRegimeCreditSpec {
                    idiosyncratic_cashflow_coverage_x: xp[0],
                    expansion_cashflow_multiplier_alpha_h: xp[1],
                    recession_cashflow_multiplier_alpha_l: xp[2],
                    expansion_to_recession_hazard_lambda_hl: xp[3],
                    recession_to_expansion_hazard_lambda_lh: xp[4],
                    idiosyncratic_volatility_sigma_x: xp[5],
                },
            );
            let rm = evaluate_hackbarth_miao_morellec_regime_capital_structure_spread(
                &HackbarthMiaoMorellecRegimeCreditSpec {
                    idiosyncratic_cashflow_coverage_x: xm[0],
                    expansion_cashflow_multiplier_alpha_h: xm[1],
                    recession_cashflow_multiplier_alpha_l: xm[2],
                    expansion_to_recession_hazard_lambda_hl: xm[3],
                    recession_to_expansion_hazard_lambda_lh: xm[4],
                    idiosyncratic_volatility_sigma_x: xm[5],
                },
            );
            let fd = (rp.hackbarth_miao_morellec_credit_spread_bps
                - rm.hackbarth_miao_morellec_credit_spread_bps)
                / (2.0 * h);
            assert!(rad.hackbarth_miao_morellec_credit_spread_bps.d[i].abs() > 1e-9);
            assert!((rad.hackbarth_miao_morellec_credit_spread_bps.d[i] - fd).abs() < 1e-4);
        }
    }
}

#[cfg(test)]
mod giesecke_incomplete_info_cdo_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn giesecke_incomplete_info_cdo_invariants_and_ad_parity() {
        let base = GieseckeIncompleteInformationCorrelatedDefaultCdoConfig {
            asset_volatility: 0.24,
            random_barrier_rate_lambda: 1.8,
            observed_running_min_drawdown: -0.18,
            barrier_frailty_clayton_theta: 0.65,
            horizon_years: 1.0,
        };
        let r0 = evaluate_giesecke_incomplete_information_correlated_default_cdo(&base);
        assert!(
            r0.conditional_marginal_default_prob > 0.0
                && r0.conditional_marginal_default_prob < 1.0
        );
        assert!(r0.bayesian_barrier_contagion_multiplier > 1.0);
        assert!(
            r0.tranche_profile[0].incomplete_info_expected_loss
                > r0.tranche_profile[0].complete_info_benchmark_loss
        );

        let inputs = [
            base.asset_volatility,
            base.random_barrier_rate_lambda,
            base.observed_running_min_drawdown,
            base.barrier_frailty_clayton_theta,
            base.horizon_years,
        ];
        let rad = evaluate_giesecke_incomplete_information_correlated_default_cdo(
            &GieseckeIncompleteInformationCorrelatedDefaultCdoConfig {
                asset_volatility: Dual::<5>::variable(inputs[0], 0),
                random_barrier_rate_lambda: Dual::<5>::variable(inputs[1], 1),
                observed_running_min_drawdown: Dual::<5>::variable(inputs[2], 2),
                barrier_frailty_clayton_theta: Dual::<5>::variable(inputs[3], 3),
                horizon_years: Dual::<5>::variable(inputs[4], 4),
            },
        );
        let eps = 1e-6;
        for j in 0..5 {
            let mut p = inputs;
            let mut m = inputs;
            p[j] += eps;
            m[j] -= eps;
            let rp = evaluate_giesecke_incomplete_information_correlated_default_cdo(
                &GieseckeIncompleteInformationCorrelatedDefaultCdoConfig {
                    asset_volatility: p[0],
                    random_barrier_rate_lambda: p[1],
                    observed_running_min_drawdown: p[2],
                    barrier_frailty_clayton_theta: p[3],
                    horizon_years: p[4],
                },
            );
            let rm = evaluate_giesecke_incomplete_information_correlated_default_cdo(
                &GieseckeIncompleteInformationCorrelatedDefaultCdoConfig {
                    asset_volatility: m[0],
                    random_barrier_rate_lambda: m[1],
                    observed_running_min_drawdown: m[2],
                    barrier_frailty_clayton_theta: m[3],
                    horizon_years: m[4],
                },
            );
            let fd = (rp.short_maturity_incomplete_info_spread_bps
                - rm.short_maturity_incomplete_info_spread_bps)
                / (2.0 * eps);
            assert!((rad.short_maturity_incomplete_info_spread_bps.d[j] - fd).abs() < 1e-4);
        }
    }
}

#[cfg(test)]
mod mortensen_correlated_affine_intensity_cdo_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn mortensen_correlated_affine_intensity_cdo_invariants_and_ad_parity() {
        let cfg = MortensenCorrelatedAffineIntensityCdoConfig::default();
        let rep = evaluate_mortensen_correlated_affine_intensity_cdo(&cfg);
        assert!(
            rep.five_year_unconditional_survival > 0.0
                && rep.five_year_unconditional_survival < 1.0
        );
        assert!(rep.implied_default_correlation > 0.0 && rep.implied_default_correlation < 1.0);
        assert!(rep.equity_tranche_spread_bps > rep.mezzanine_tranche_spread_bps);
        assert!(rep.mezzanine_tranche_spread_bps > rep.senior_tranche_spread_bps);
        assert!(rep.senior_tranche_spread_bps > 0.0);

        let inputs = [
            cfg.systemic_intensity_level,
            cfg.idiosyncratic_intensity_level,
            cfg.systemic_factor_loading,
            cfg.systemic_jump_arrival_rate,
            cfg.systemic_jump_mean_size,
            cfg.loss_given_default,
        ];
        let dual_cfg = MortensenCorrelatedAffineIntensityCdoConfig {
            systemic_intensity_level: Dual::<6>::variable(inputs[0], 0),
            idiosyncratic_intensity_level: Dual::<6>::variable(inputs[1], 1),
            systemic_factor_loading: Dual::<6>::variable(inputs[2], 2),
            systemic_jump_arrival_rate: Dual::<6>::variable(inputs[3], 3),
            systemic_jump_mean_size: Dual::<6>::variable(inputs[4], 4),
            loss_given_default: Dual::<6>::variable(inputs[5], 5),
        };
        let ad_rep = evaluate_mortensen_correlated_affine_intensity_cdo(&dual_cfg);
        let ad_obj = ad_rep.equity_tranche_spread_bps
            + ad_rep.mezzanine_tranche_spread_bps
            + ad_rep.senior_tranche_spread_bps
            + ad_rep.implied_default_correlation * Dual::from_f64(100.0);

        for j in 0..6 {
            let eps = (inputs[j].abs() * 1e-6).max(1e-12);
            let mut p = inputs;
            let mut m = inputs;
            p[j] += eps;
            m[j] -= eps;
            let rp = evaluate_mortensen_correlated_affine_intensity_cdo(
                &MortensenCorrelatedAffineIntensityCdoConfig {
                    systemic_intensity_level: p[0],
                    idiosyncratic_intensity_level: p[1],
                    systemic_factor_loading: p[2],
                    systemic_jump_arrival_rate: p[3],
                    systemic_jump_mean_size: p[4],
                    loss_given_default: p[5],
                },
            );
            let rm = evaluate_mortensen_correlated_affine_intensity_cdo(
                &MortensenCorrelatedAffineIntensityCdoConfig {
                    systemic_intensity_level: m[0],
                    idiosyncratic_intensity_level: m[1],
                    systemic_factor_loading: m[2],
                    systemic_jump_arrival_rate: m[3],
                    systemic_jump_mean_size: m[4],
                    loss_given_default: m[5],
                },
            );
            let fp = rp.equity_tranche_spread_bps
                + rp.mezzanine_tranche_spread_bps
                + rp.senior_tranche_spread_bps
                + rp.implied_default_correlation * 100.0;
            let fm = rm.equity_tranche_spread_bps
                + rm.mezzanine_tranche_spread_bps
                + rm.senior_tranche_spread_bps
                + rm.implied_default_correlation * 100.0;
            let fd = (fp - fm) / (2.0 * eps);
            assert!(ad_obj.d[j].abs() > 1e-9);
            assert!((ad_obj.d[j] - fd).abs() <= 1e-5 * fd.abs().max(1.0));
        }
    }
}

#[cfg(test)]
mod andersen_sidenius_basu_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn andersen_sidenius_basu_invariants_and_ad_parity() {
        let cfg = AndersenSideniusBasuCdoConfig {
            portfolio_hazard_rate: 0.016,
            systemic_factor_loading: 0.48,
            baseline_lgd: 0.60,
            downturn_lgd_sensitivity: 0.45,
            mezzanine_detachment: 0.07,
        };
        let rep = evaluate_andersen_sidenius_basu_recursive_cdo(&cfg);
        assert!(rep.conditional_downturn_lgd > cfg.baseline_lgd);
        assert!(rep.expected_portfolio_loss_pct > 0.03);
        assert!(rep.mezzanine_tranche_spread_bps > rep.senior_tranche_spread_bps);
        assert!(rep.senior_tranche_spread_bps > 0.0);
        assert!(rep.systemic_index_hedge_ratio > 1.0);
        assert!(rep.quadrature_node_tranche_losses[0] > rep.quadrature_node_tranche_losses[1]);
        assert!(rep.quadrature_node_tranche_losses[1] > rep.quadrature_node_tranche_losses[2]);
        assert!(rep.quadrature_node_tranche_losses[2] > rep.quadrature_node_tranche_losses[3]);

        let base = [
            cfg.portfolio_hazard_rate,
            cfg.systemic_factor_loading,
            cfg.baseline_lgd,
            cfg.downturn_lgd_sensitivity,
            cfg.mezzanine_detachment,
        ];
        let mut dual_in = [Dual::<5>::from_f64(0.0); 5];
        for i in 0..5 {
            let mut d = [0.0; 5];
            d[i] = 1.0;
            dual_in[i] = Dual { val: base[i], d };
        }
        let d_rep = evaluate_andersen_sidenius_basu_recursive_cdo(&AndersenSideniusBasuCdoConfig {
            portfolio_hazard_rate: dual_in[0],
            systemic_factor_loading: dual_in[1],
            baseline_lgd: dual_in[2],
            downturn_lgd_sensitivity: dual_in[3],
            mezzanine_detachment: dual_in[4],
        });
        let ad_obj = d_rep.conditional_downturn_lgd * Dual::from_f64(2.0)
            + d_rep.expected_portfolio_loss_pct * Dual::from_f64(5.0)
            + d_rep.mezzanine_tranche_spread_bps * Dual::from_f64(0.01)
            + d_rep.senior_tranche_spread_bps * Dual::from_f64(0.02)
            + d_rep.systemic_index_hedge_ratio;

        let h = 1e-6;
        for j in 0..5 {
            let mut p = base;
            let mut m = base;
            p[j] += h;
            m[j] -= h;
            let rp =
                evaluate_andersen_sidenius_basu_recursive_cdo(&AndersenSideniusBasuCdoConfig {
                    portfolio_hazard_rate: p[0],
                    systemic_factor_loading: p[1],
                    baseline_lgd: p[2],
                    downturn_lgd_sensitivity: p[3],
                    mezzanine_detachment: p[4],
                });
            let rm =
                evaluate_andersen_sidenius_basu_recursive_cdo(&AndersenSideniusBasuCdoConfig {
                    portfolio_hazard_rate: m[0],
                    systemic_factor_loading: m[1],
                    baseline_lgd: m[2],
                    downturn_lgd_sensitivity: m[3],
                    mezzanine_detachment: m[4],
                });
            let fp = rp.conditional_downturn_lgd * 2.0
                + rp.expected_portfolio_loss_pct * 5.0
                + rp.mezzanine_tranche_spread_bps * 0.01
                + rp.senior_tranche_spread_bps * 0.02
                + rp.systemic_index_hedge_ratio;
            let fm = rm.conditional_downturn_lgd * 2.0
                + rm.expected_portfolio_loss_pct * 5.0
                + rm.mezzanine_tranche_spread_bps * 0.01
                + rm.senior_tranche_spread_bps * 0.02
                + rm.systemic_index_hedge_ratio;
            let fd = (fp - fm) / (2.0 * h);
            assert!((ad_obj.d[j] - fd).abs() <= 1e-5 * fd.abs().max(1.0));
            assert!(ad_obj.d[j].abs() > 1e-9);
        }
    }
}

#[cfg(test)]
mod cousin_laurent_local_intensity_cdo_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn cousin_laurent_local_intensity_cdo_invariants_and_ad() {
        let base = [0.022_f64, 0.38, 0.03, 0.07, 0.40];
        let cfg = CousinLaurentLocalIntensityCdoConfig {
            base_portfolio_hazard_rate: base[0],
            contagion_convexity_slope: base[1],
            attachment_point: base[2],
            detachment_point: base[3],
            recovery_rate: base[4],
        };
        let r0 = evaluate_cousin_laurent_local_intensity_cdo_tranche(&cfg);
        assert!(r0.expected_portfolio_loss_fraction > 0.0);
        assert!(r0.local_contagion_amplification > 1.0);
        assert!(r0.tranche_par_spread_bps > 0.0);

        let senior = evaluate_cousin_laurent_local_intensity_cdo_tranche(
            &CousinLaurentLocalIntensityCdoConfig {
                attachment_point: 0.07,
                detachment_point: 0.15,
                ..cfg
            },
        );
        assert!(senior.tranche_par_spread_bps < r0.tranche_par_spread_bps);

        let dual_cfg = CousinLaurentLocalIntensityCdoConfig {
            base_portfolio_hazard_rate: Dual::<5>::variable(base[0], 0),
            contagion_convexity_slope: Dual::<5>::variable(base[1], 1),
            attachment_point: Dual::<5>::variable(base[2], 2),
            detachment_point: Dual::<5>::variable(base[3], 3),
            recovery_rate: Dual::<5>::variable(base[4], 4),
        };
        let rd = evaluate_cousin_laurent_local_intensity_cdo_tranche(&dual_cfg);
        let y = rd.expected_portfolio_loss_fraction
            + rd.local_contagion_amplification
            + rd.expected_tranche_loss_fraction
            + rd.tranche_par_spread_bps * Dual::from_f64(0.01);
        let h = 1e-6;
        for j in 0..5 {
            let mut bp = base;
            let mut bm = base;
            bp[j] += h;
            bm[j] -= h;
            let rp = evaluate_cousin_laurent_local_intensity_cdo_tranche(
                &CousinLaurentLocalIntensityCdoConfig {
                    base_portfolio_hazard_rate: bp[0],
                    contagion_convexity_slope: bp[1],
                    attachment_point: bp[2],
                    detachment_point: bp[3],
                    recovery_rate: bp[4],
                },
            );
            let rm = evaluate_cousin_laurent_local_intensity_cdo_tranche(
                &CousinLaurentLocalIntensityCdoConfig {
                    base_portfolio_hazard_rate: bm[0],
                    contagion_convexity_slope: bm[1],
                    attachment_point: bm[2],
                    detachment_point: bm[3],
                    recovery_rate: bm[4],
                },
            );
            let fp = rp.expected_portfolio_loss_fraction
                + rp.local_contagion_amplification
                + rp.expected_tranche_loss_fraction
                + rp.tranche_par_spread_bps * 0.01;
            let fm = rm.expected_portfolio_loss_fraction
                + rm.local_contagion_amplification
                + rm.expected_tranche_loss_fraction
                + rm.tranche_par_spread_bps * 0.01;
            let fd = (fp - fm) / (2.0 * h);
            assert!(y.d[j].abs() > 1e-6);
            assert!((y.d[j] - fd).abs() < 1e-4);
        }
    }
}

#[cfg(test)]
mod kalemanova_schmid_werner_nig_cdo_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn kalemanova_schmid_werner_nig_cdo_invariants_and_ad() {
        let base = [1.65_f64, -0.45, 0.32, 0.045, 0.07];
        let cfg = KalemanovaSchmidWernerNigCdoConfig {
            nig_tail_heaviness_alpha: base[0],
            nig_skewness_beta: base[1],
            factor_correlation_rho: base[2],
            portfolio_default_probability: base[3],
            tranche_detachment_point: base[4],
        };
        let r0 = evaluate_kalemanova_schmid_werner_nig_copula_cdo_tranche(&cfg);
        assert!(r0.systemic_factor_excess_kurtosis > 0.0);
        assert!(r0.nig_tail_loss_amplification > 1.0);
        assert!(r0.equity_tranche_expected_loss > 0.0 && r0.equity_tranche_expected_loss < 1.0);

        let heavier_tails = evaluate_kalemanova_schmid_werner_nig_copula_cdo_tranche(
            &KalemanovaSchmidWernerNigCdoConfig {
                nig_tail_heaviness_alpha: 1.10,
                ..cfg
            },
        );
        assert!(heavier_tails.systemic_factor_excess_kurtosis > r0.systemic_factor_excess_kurtosis);

        let dual_cfg = KalemanovaSchmidWernerNigCdoConfig {
            nig_tail_heaviness_alpha: Dual::<5>::variable(base[0], 0),
            nig_skewness_beta: Dual::<5>::variable(base[1], 1),
            factor_correlation_rho: Dual::<5>::variable(base[2], 2),
            portfolio_default_probability: Dual::<5>::variable(base[3], 3),
            tranche_detachment_point: Dual::<5>::variable(base[4], 4),
        };
        let rd = evaluate_kalemanova_schmid_werner_nig_copula_cdo_tranche(&dual_cfg);
        let y = rd.systemic_factor_excess_kurtosis
            + rd.nig_tail_loss_amplification
            + rd.equity_tranche_expected_loss
            + rd.base_correlation_skew_wedge;
        let h = 1e-6;
        for j in 0..5 {
            let mut bp = base;
            let mut bm = base;
            bp[j] += h;
            bm[j] -= h;
            let rp = evaluate_kalemanova_schmid_werner_nig_copula_cdo_tranche(
                &KalemanovaSchmidWernerNigCdoConfig {
                    nig_tail_heaviness_alpha: bp[0],
                    nig_skewness_beta: bp[1],
                    factor_correlation_rho: bp[2],
                    portfolio_default_probability: bp[3],
                    tranche_detachment_point: bp[4],
                },
            );
            let rm = evaluate_kalemanova_schmid_werner_nig_copula_cdo_tranche(
                &KalemanovaSchmidWernerNigCdoConfig {
                    nig_tail_heaviness_alpha: bm[0],
                    nig_skewness_beta: bm[1],
                    factor_correlation_rho: bm[2],
                    portfolio_default_probability: bm[3],
                    tranche_detachment_point: bm[4],
                },
            );
            let fp = rp.systemic_factor_excess_kurtosis
                + rp.nig_tail_loss_amplification
                + rp.equity_tranche_expected_loss
                + rp.base_correlation_skew_wedge;
            let fm = rm.systemic_factor_excess_kurtosis
                + rm.nig_tail_loss_amplification
                + rm.equity_tranche_expected_loss
                + rm.base_correlation_skew_wedge;
            let fd = (fp - fm) / (2.0 * h);
            assert!(y.d[j].abs() > 1e-6);
            assert!((y.d[j] - fd).abs() < 1e-5);
        }
    }
}

#[cfg(test)]
mod burtschell_gregory_laurent_random_recovery_cdo_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn burtschell_gregory_laurent_random_recovery_cdo_invariants_and_ad() {
        let base = [0.052_f64, 0.60, 0.34, 0.42, 0.12];
        let mk = |v: [f64; 5]| BurtschellGregoryLaurentRandomRecoveryCdoSpec {
            portfolio_default_probability: v[0],
            baseline_loss_given_default: v[1],
            factor_default_correlation_rho: v[2],
            recovery_mark_down_sensitivity: v[3],
            senior_tranche_attachment: v[4],
        };
        let r0 = evaluate_burtschell_gregory_laurent_random_recovery_cdo(&mk(base));
        assert!(
            r0.stressed_tail_loss_given_default > base[1]
                && r0.stressed_tail_loss_given_default < 1.0
        );
        assert!(r0.senior_tranche_expected_loss_bps > 0.0);
        assert!(r0.equity_tranche_loss_relocation_bps > 0.0);
        assert!(r0.implied_base_correlation_upward_shift > 0.0);

        // Higher pro-cyclical recovery markdown sensitivity increases senior tranche expected loss
        let mut hi_g = base;
        hi_g[3] += 0.20;
        let r_hi = evaluate_burtschell_gregory_laurent_random_recovery_cdo(&mk(hi_g));
        assert!(r_hi.senior_tranche_expected_loss_bps > r0.senior_tranche_expected_loss_bps);

        let d_cfg = BurtschellGregoryLaurentRandomRecoveryCdoSpec {
            portfolio_default_probability: Dual::<5>::variable(base[0], 0),
            baseline_loss_given_default: Dual::<5>::variable(base[1], 1),
            factor_default_correlation_rho: Dual::<5>::variable(base[2], 2),
            recovery_mark_down_sensitivity: Dual::<5>::variable(base[3], 3),
            senior_tranche_attachment: Dual::<5>::variable(base[4], 4),
        };
        let y = evaluate_burtschell_gregory_laurent_random_recovery_cdo(&d_cfg)
            .senior_tranche_expected_loss_bps;
        let h = 1e-6;
        for j in 0..5 {
            let mut vp = base;
            let mut vm = base;
            vp[j] += h;
            vm[j] -= h;
            let fp = evaluate_burtschell_gregory_laurent_random_recovery_cdo(&mk(vp))
                .senior_tranche_expected_loss_bps;
            let fm = evaluate_burtschell_gregory_laurent_random_recovery_cdo(&mk(vm))
                .senior_tranche_expected_loss_bps;
            let fd = (fp - fm) / (2.0 * h);
            assert!(y.d[j].abs() > 1e-6);
            assert!((y.d[j] - fd).abs() < 1e-4);
        }
    }
}

#[cfg(test)]
mod cousin_jeanblanc_laurent_markovian_cdo_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn cousin_jeanblanc_laurent_markovian_cdo_invariants_and_ad() {
        let base = [0.018_f64, 0.36, 0.045, 0.07, 0.28];
        let mk = |v: [f64; 5]| CousinJeanblancLaurentMarkovianCdoSpec {
            baseline_default_intensity: v[0],
            contagion_amplification_beta: v[1],
            realized_default_fraction: v[2],
            tranche_attachment_point: v[3],
            index_cds_spread_sensitivity: v[4],
        };
        let r0 = evaluate_cousin_jeanblanc_laurent_markovian_contagion_cdo(&mk(base));
        assert!(r0.state_contagion_loss_intensity_bps > 0.0);
        assert!(r0.tranche_default_jump_exposure > 0.0);
        assert!(r0.markovian_index_cds_hedge_ratio > 0.0);
        assert!(r0.fair_contagion_tranche_spread_bps > 0.0);

        // Higher contagion amplification beta increases state loss intensity and tranche spread
        let mut hi_b = base;
        hi_b[1] += 0.15;
        let r_hi = evaluate_cousin_jeanblanc_laurent_markovian_contagion_cdo(&mk(hi_b));
        assert!(r_hi.state_contagion_loss_intensity_bps > r0.state_contagion_loss_intensity_bps);
        assert!(r_hi.fair_contagion_tranche_spread_bps > r0.fair_contagion_tranche_spread_bps);

        let d_cfg = CousinJeanblancLaurentMarkovianCdoSpec {
            baseline_default_intensity: Dual::<5>::variable(base[0], 0),
            contagion_amplification_beta: Dual::<5>::variable(base[1], 1),
            realized_default_fraction: Dual::<5>::variable(base[2], 2),
            tranche_attachment_point: Dual::<5>::variable(base[3], 3),
            index_cds_spread_sensitivity: Dual::<5>::variable(base[4], 4),
        };
        let y = evaluate_cousin_jeanblanc_laurent_markovian_contagion_cdo(&d_cfg)
            .fair_contagion_tranche_spread_bps;
        let h = 1e-6;
        for j in 0..5 {
            let mut vp = base;
            let mut vm = base;
            vp[j] += h;
            vm[j] -= h;
            let fp = evaluate_cousin_jeanblanc_laurent_markovian_contagion_cdo(&mk(vp))
                .fair_contagion_tranche_spread_bps;
            let fm = evaluate_cousin_jeanblanc_laurent_markovian_contagion_cdo(&mk(vm))
                .fair_contagion_tranche_spread_bps;
            let fd = (fp - fm) / (2.0 * h);
            assert!(y.d[j].abs() > 1e-6);
            assert!((y.d[j] - fd).abs() < 1e-4);
        }
    }
}

#[cfg(test)]
mod duffie_eckner_horel_saita_frailty_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn duffie_eckner_horel_saita_frailty_invariants_and_ad() {
        let base = [0.014_f64, 0.35, 0.22, 0.68, 0.10];
        let mk = |v: [f64; 5]| DuffieEcknerHorelSaitaFrailtySpec {
            observable_covariate_hazard: v[0],
            posterior_frailty_factor_mean: v[1],
            posterior_frailty_variance: v[2],
            frailty_loading_gamma: v[3],
            portfolio_tail_loss_threshold: v[4],
        };
        let r0 = evaluate_duffie_eckner_horel_saita_frailty_correlated_default(&mk(base));
        assert!(r0.frailty_tail_clustering_multiplier > 1.0);
        assert!(r0.frailty_senior_tail_loss_bps > 0.0);
        assert!(r0.omitted_frailty_tail_bias_bps > 0.0);

        // Higher frailty loading gamma dramatically increases tail clustering and senior tail loss
        let mut hi_g = base;
        hi_g[3] += 0.20;
        let r_hi = evaluate_duffie_eckner_horel_saita_frailty_correlated_default(&mk(hi_g));
        assert!(r_hi.frailty_senior_tail_loss_bps > r0.frailty_senior_tail_loss_bps);

        let d_cfg = DuffieEcknerHorelSaitaFrailtySpec {
            observable_covariate_hazard: Dual::<5>::variable(base[0], 0),
            posterior_frailty_factor_mean: Dual::<5>::variable(base[1], 1),
            posterior_frailty_variance: Dual::<5>::variable(base[2], 2),
            frailty_loading_gamma: Dual::<5>::variable(base[3], 3),
            portfolio_tail_loss_threshold: Dual::<5>::variable(base[4], 4),
        };
        let y = evaluate_duffie_eckner_horel_saita_frailty_correlated_default(&d_cfg)
            .frailty_senior_tail_loss_bps;
        let h = 1e-6;
        for j in 0..5 {
            let mut vp = base;
            let mut vm = base;
            vp[j] += h;
            vm[j] -= h;
            let fp = evaluate_duffie_eckner_horel_saita_frailty_correlated_default(&mk(vp))
                .frailty_senior_tail_loss_bps;
            let fm = evaluate_duffie_eckner_horel_saita_frailty_correlated_default(&mk(vm))
                .frailty_senior_tail_loss_bps;
            let fd = (fp - fm) / (2.0 * h);
            assert!(y.d[j].abs() > 1e-6);
            assert!((y.d[j] - fd).abs() < 1e-4);
        }
    }
}

#[cfg(test)]
mod brigo_pallavicini_torresetti_gpl_cdo_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn brigo_pallavicini_torresetti_gpl_cdo_invariants_and_ad() {
        let base = [0.012_f64, 0.0045, 0.0012, 0.60, 0.15];
        let mk = |v: [f64; 5]| BrigoPallaviciniTorresettiGplCdoSpec {
            idiosyncratic_poisson_intensity: v[0],
            sector_cluster_poisson_intensity: v[1],
            systemic_armageddon_intensity: v[2],
            portfolio_loss_given_default: v[3],
            senior_tranche_attachment: v[4],
        };
        let r0 = evaluate_brigo_pallavicini_torresetti_gpl_cdo(&mk(base));
        assert!(r0.expected_portfolio_loss_bps > 0.0);
        assert!(r0.cluster_loss_variance_share > 0.80 && r0.cluster_loss_variance_share < 1.0);
        assert!(r0.senior_tranche_par_spread_bps > 5.0);

        // Higher systemic armageddon Poisson intensity increases senior tranche par spread
        let mut hi_s = base;
        hi_s[2] += 0.0008;
        let r_hi = evaluate_brigo_pallavicini_torresetti_gpl_cdo(&mk(hi_s));
        assert!(r_hi.senior_tranche_par_spread_bps > r0.senior_tranche_par_spread_bps);

        let d_cfg = BrigoPallaviciniTorresettiGplCdoSpec {
            idiosyncratic_poisson_intensity: Dual::<5>::variable(base[0], 0),
            sector_cluster_poisson_intensity: Dual::<5>::variable(base[1], 1),
            systemic_armageddon_intensity: Dual::<5>::variable(base[2], 2),
            portfolio_loss_given_default: Dual::<5>::variable(base[3], 3),
            senior_tranche_attachment: Dual::<5>::variable(base[4], 4),
        };
        let y = evaluate_brigo_pallavicini_torresetti_gpl_cdo(&d_cfg).senior_tranche_par_spread_bps;
        let h = 1e-6;
        for j in 0..5 {
            let mut vp = base;
            let mut vm = base;
            vp[j] += h;
            vm[j] -= h;
            let fp = evaluate_brigo_pallavicini_torresetti_gpl_cdo(&mk(vp))
                .senior_tranche_par_spread_bps;
            let fm = evaluate_brigo_pallavicini_torresetti_gpl_cdo(&mk(vm))
                .senior_tranche_par_spread_bps;
            let fd = (fp - fm) / (2.0 * h);
            assert!(y.d[j].abs() > 1e-6);
            assert!((y.d[j] - fd).abs() < 1e-3);
        }
    }
}

#[cfg(test)]
mod ericsson_reneby_corporate_security_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn ericsson_reneby_corporate_security_invariants_and_ad() {
        let mk = |v: [f64; 5]| EricssonRenebyCorporateSecuritySpec {
            firm_asset_value: v[0],
            default_barrier_value: v[1],
            asset_volatility: v[2],
            risk_free_rate: v[3],
            debt_maturity_years: v[4],
        };
        let base = [100.0, 58.0, 0.24, 0.042, 5.0];
        let r0 = evaluate_ericsson_reneby_barrier_corporate_security(&mk(base));
        assert!(r0.first_passage_default_prob > 0.0 && r0.first_passage_default_prob < 1.0);
        assert!(r0.down_and_out_equity_value > 0.0);
        assert!(r0.credit_yield_spread_bps > 0.0);

        let mut hi_vol = base;
        hi_vol[2] = 0.34;
        let r_vol = evaluate_ericsson_reneby_barrier_corporate_security(&mk(hi_vol));
        assert!(r_vol.first_passage_default_prob > r0.first_passage_default_prob);
        assert!(r_vol.credit_yield_spread_bps > r0.credit_yield_spread_bps);

        let d_spec = EricssonRenebyCorporateSecuritySpec {
            firm_asset_value: Dual::<5>::variable(base[0], 0),
            default_barrier_value: Dual::<5>::variable(base[1], 1),
            asset_volatility: Dual::<5>::variable(base[2], 2),
            risk_free_rate: Dual::<5>::variable(base[3], 3),
            debt_maturity_years: Dual::<5>::variable(base[4], 4),
        };
        let dr = evaluate_ericsson_reneby_barrier_corporate_security(&d_spec);
        let y = dr.credit_yield_spread_bps + dr.down_and_out_equity_value + dr.risky_debt_value;
        let h = 1e-6;
        for j in 0..5 {
            let mut vp = base;
            let mut vm = base;
            vp[j] += h;
            vm[j] -= h;
            let rp = evaluate_ericsson_reneby_barrier_corporate_security(&mk(vp));
            let rm = evaluate_ericsson_reneby_barrier_corporate_security(&mk(vm));
            let fp =
                rp.credit_yield_spread_bps + rp.down_and_out_equity_value + rp.risky_debt_value;
            let fm =
                rm.credit_yield_spread_bps + rm.down_and_out_equity_value + rm.risky_debt_value;
            let fd = (fp - fm) / (2.0 * h);
            assert!(y.d[j].abs() > 1e-6);
            assert!((y.d[j] - fd).abs() < 1e-3);
        }
    }
}

#[cfg(test)]
mod okane_livesey_base_correlation_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn okane_livesey_base_correlation_invariants_and_ad() {
        let mk = |v: [f64; 5]| OKaneLiveseyBaseCorrelationSpec {
            portfolio_expected_loss: v[0],
            attachment_point_ka: v[1],
            detachment_point_kd: v[2],
            base_correlation_attachment: v[3],
            base_correlation_detachment: v[4],
        };
        let base = [0.042, 0.03, 0.07, 0.21, 0.34];
        let r0 = evaluate_okane_livesey_base_correlation_tranche(&mk(base));
        assert!(r0.equity_base_expected_loss_kd > r0.equity_base_expected_loss_ka);
        assert!(
            r0.mezzanine_tranche_loss_fraction > 0.0 && r0.mezzanine_tranche_loss_fraction < 1.0
        );
        assert!(r0.mezzanine_tranche_spread_bps > 100.0);

        let mut steeper_skew = base;
        steeper_skew[4] = 0.45; // higher detachment correlation lowers EL(0, K_D) -> Tighter mezzanine spread
        let r_skew = evaluate_okane_livesey_base_correlation_tranche(&mk(steeper_skew));
        assert!(r_skew.mezzanine_tranche_spread_bps < r0.mezzanine_tranche_spread_bps);

        let d_spec = OKaneLiveseyBaseCorrelationSpec {
            portfolio_expected_loss: Dual::<5>::variable(base[0], 0),
            attachment_point_ka: Dual::<5>::variable(base[1], 1),
            detachment_point_kd: Dual::<5>::variable(base[2], 2),
            base_correlation_attachment: Dual::<5>::variable(base[3], 3),
            base_correlation_detachment: Dual::<5>::variable(base[4], 4),
        };
        let dr = evaluate_okane_livesey_base_correlation_tranche(&d_spec);
        let y = dr.mezzanine_tranche_spread_bps
            + dr.equity_base_expected_loss_ka * Dual::from_f64(100.0)
            + dr.equity_base_expected_loss_kd * Dual::from_f64(100.0);
        let h = 1e-6;
        for j in 0..5 {
            let mut vp = base;
            let mut vm = base;
            vp[j] += h;
            vm[j] -= h;
            let rp = evaluate_okane_livesey_base_correlation_tranche(&mk(vp));
            let rm = evaluate_okane_livesey_base_correlation_tranche(&mk(vm));
            let fp = rp.mezzanine_tranche_spread_bps
                + rp.equity_base_expected_loss_ka * 100.0
                + rp.equity_base_expected_loss_kd * 100.0;
            let fm = rm.mezzanine_tranche_spread_bps
                + rm.equity_base_expected_loss_ka * 100.0
                + rm.equity_base_expected_loss_kd * 100.0;
            let fd = (fp - fm) / (2.0 * h);
            assert!(y.d[j].abs() > 1e-5);
            assert!((y.d[j] - fd).abs() < 1e-3);
        }
    }
}

#[cfg(test)]
mod schonbucher_schubert_copula_jump_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn schonbucher_schubert_copula_jump_invariants_and_ad() {
        let base = [0.022, 0.88, 0.91, 0.65, 0.60];
        let mk = |v: [f64; 5]| SchonbucherSchubertCopulaJumpSpec {
            obligor_baseline_hazard: v[0],
            defaulted_entity_survival_u: v[1],
            surviving_obligor_survival_u: v[2],
            clayton_tail_dependence_theta: v[3],
            loss_given_default: v[4],
        };
        let m0 = evaluate_schonbucher_schubert_copula_intensity_jump(&mk(base));
        let mut more_unexpected_default = base;
        more_unexpected_default[1] = 0.94;
        let m_more_unexpected =
            evaluate_schonbucher_schubert_copula_intensity_jump(&mk(more_unexpected_default));
        assert!(m_more_unexpected.hazard_jump_multiplier > m0.hazard_jump_multiplier);
        assert!(m0.hazard_jump_multiplier > 1.2);
        assert!(m0.post_default_hazard_rate > base[0]);
        assert!(m0.cds_spread_jump_bps > 20.0);
        assert!(
            m0.conditional_survival_drop_ratio > 0.0 && m0.conditional_survival_drop_ratio < 1.0
        );

        let dual_spec = SchonbucherSchubertCopulaJumpSpec {
            obligor_baseline_hazard: Dual::<5>::variable(base[0], 0),
            defaulted_entity_survival_u: Dual::<5>::variable(base[1], 1),
            surviving_obligor_survival_u: Dual::<5>::variable(base[2], 2),
            clayton_tail_dependence_theta: Dual::<5>::variable(base[3], 3),
            loss_given_default: Dual::<5>::variable(base[4], 4),
        };
        let md = evaluate_schonbucher_schubert_copula_intensity_jump(&dual_spec);
        let target = |m: &SchonbucherSchubertCopulaJumpMetrics<f64>| {
            100.0 * m.post_default_hazard_rate
                + 10.0 * m.hazard_jump_multiplier
                + m.cds_spread_jump_bps
                + 100.0 * m.conditional_survival_drop_ratio
        };
        let ad_val = Dual::<5>::from_f64(100.0) * md.post_default_hazard_rate
            + Dual::<5>::from_f64(10.0) * md.hazard_jump_multiplier
            + md.cds_spread_jump_bps
            + Dual::<5>::from_f64(100.0) * md.conditional_survival_drop_ratio;

        let eps = 1e-6;
        for j in 0..5 {
            let mut vp = base;
            let mut vm = base;
            vp[j] += eps;
            vm[j] -= eps;
            let fd = (target(&evaluate_schonbucher_schubert_copula_intensity_jump(&mk(
                vp,
            ))) - target(&evaluate_schonbucher_schubert_copula_intensity_jump(&mk(
                vm,
            )))) / (2.0 * eps);
            assert!(ad_val.d[j].abs() > 1e-6);
            assert!((ad_val.d[j] - fd).abs() < 1e-4);
        }
    }
}

#[cfg(test)]
mod frey_backhaus_interacting_cdo_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn frey_backhaus_interacting_cdo_invariants_and_ad() {
        let base = [0.018, 0.24, 0.04, 0.07, 0.60];
        let mk = |v: [f64; 5]| FreyBackhausInteractingCdoSpec {
            baseline_default_intensity: v[0],
            contagion_interaction_alpha: v[1],
            current_default_fraction: v[2],
            tranche_attachment_point: v[3],
            loss_given_default: v[4],
        };
        let m0 = evaluate_frey_backhaus_interacting_intensity_cdo(&mk(base));
        assert!(m0.interacting_obligor_intensity > base[0]);
        assert!(m0.expected_5y_portfolio_loss_fraction > base[2] * base[4]);
        assert!(m0.interacting_tranche_spread_bps > 50.0);
        assert!(m0.dynamic_cds_index_hedge_ratio > 0.5);

        let dual_spec = FreyBackhausInteractingCdoSpec {
            baseline_default_intensity: Dual::<5>::variable(base[0], 0),
            contagion_interaction_alpha: Dual::<5>::variable(base[1], 1),
            current_default_fraction: Dual::<5>::variable(base[2], 2),
            tranche_attachment_point: Dual::<5>::variable(base[3], 3),
            loss_given_default: Dual::<5>::variable(base[4], 4),
        };
        let md = evaluate_frey_backhaus_interacting_intensity_cdo(&dual_spec);
        let target = |m: &FreyBackhausInteractingCdoMetrics<f64>| {
            1000.0 * m.interacting_obligor_intensity
                + 100.0 * m.expected_5y_portfolio_loss_fraction
                + m.interacting_tranche_spread_bps
                + 100.0 * m.dynamic_cds_index_hedge_ratio
        };
        let ad_val = Dual::<5>::from_f64(1000.0) * md.interacting_obligor_intensity
            + Dual::<5>::from_f64(100.0) * md.expected_5y_portfolio_loss_fraction
            + md.interacting_tranche_spread_bps
            + Dual::<5>::from_f64(100.0) * md.dynamic_cds_index_hedge_ratio;

        let eps = 1e-6;
        for j in 0..5 {
            let mut vp = base;
            let mut vm = base;
            vp[j] += eps;
            vm[j] -= eps;
            let fd = (target(&evaluate_frey_backhaus_interacting_intensity_cdo(&mk(vp)))
                - target(&evaluate_frey_backhaus_interacting_intensity_cdo(&mk(vm))))
                / (2.0 * eps);
            assert!(ad_val.d[j].abs() > 1e-6);
            assert!((ad_val.d[j] - fd).abs() < 1e-4);
        }
    }
}

#[cfg(test)]
mod evaluate_graziano_rogers_markov_cdo_tranche_tests {
    use super::*;

    #[test]
    fn test_graziano_rogers_markov_cdo_tranche_ad_and_invariants() {
        let spec = GrazianoRogersMarkovCdoSpec {
            calm_regime_intensity: 0.012,
            stressed_regime_intensity: 0.085,
            transition_rate_to_stressed: 0.25,
            transition_rate_to_calm: 0.85,
            initial_stressed_regime_prob: 0.18,
            attachment_point: 0.03,
            detachment_point: 0.07,
            loss_given_default: 0.60,
            risk_free_rate: 0.035,
            maturity_years: 5.0,
        };
        let m = evaluate_graziano_rogers_markov_cdo_tranche(&spec);
        assert!(m.expected_portfolio_loss > 0.02);
        assert!(m.expected_tranche_loss_fraction > 0.1 && m.expected_tranche_loss_fraction < 0.95);
        assert!(m.markov_tranche_spread_bps > 100.0);
        assert!(m.regime_switching_convexity_bps > 0.0);

        use ql_ad::Dual;
        let spec_d = GrazianoRogersMarkovCdoSpec {
            calm_regime_intensity: Dual::<5>::variable(0.012, 0),
            stressed_regime_intensity: Dual::<5>::variable(0.085, 1),
            transition_rate_to_stressed: Dual::<5>::variable(0.25, 2),
            transition_rate_to_calm: Dual::<5>::from_value(0.85),
            initial_stressed_regime_prob: Dual::<5>::variable(0.18, 3),
            attachment_point: Dual::<5>::from_value(0.03),
            detachment_point: Dual::<5>::from_value(0.07),
            loss_given_default: Dual::<5>::variable(0.60, 4),
            risk_free_rate: Dual::<5>::from_value(0.035),
            maturity_years: Dual::<5>::from_value(5.0),
        };
        let md = evaluate_graziano_rogers_markov_cdo_tranche(&spec_d);
        assert!((md.markov_tranche_spread_bps.val - m.markov_tranche_spread_bps).abs() < 1e-12);
        assert!(
            md.markov_tranche_spread_bps
                .d
                .iter()
                .all(|v| v.abs() > 1e-6)
        );
    }
}

#[cfg(test)]
mod evaluate_glasserman_suchintabandid_correlation_copula_cdo_tranche_tests {
    use super::*;

    #[test]
    fn test_glasserman_suchintabandid_correlation_copula_cdo_tranche_ad_and_invariants() {
        let spec = GlassermanSuchintabandidCdoSpec {
            marginal_default_prob: 0.085,
            asset_correlation: 0.24,
            systemic_factor_skewness: 0.45,
            attachment_point: 0.03,
            detachment_point: 0.07,
            loss_given_default: 0.60,
            maturity_years: 5.0,
        };
        let m = evaluate_glasserman_suchintabandid_correlation_copula_cdo_tranche(&spec);
        assert!(m.expected_portfolio_loss > 0.04);
        assert!(m.portfolio_loss_volatility > 0.02);
        assert!(m.expanded_tranche_loss_fraction > 0.1 && m.expanded_tranche_loss_fraction < 0.9);
        assert!(m.fair_tranche_spread_bps > 200.0);

        use ql_ad::Dual;
        let spec_d = GlassermanSuchintabandidCdoSpec {
            marginal_default_prob: Dual::<5>::variable(0.085, 0),
            asset_correlation: Dual::<5>::variable(0.24, 1),
            systemic_factor_skewness: Dual::<5>::variable(0.45, 2),
            attachment_point: Dual::<5>::variable(0.03, 3),
            detachment_point: Dual::<5>::from_value(0.07),
            loss_given_default: Dual::<5>::variable(0.60, 4),
            maturity_years: Dual::<5>::from_value(5.0),
        };
        let md = evaluate_glasserman_suchintabandid_correlation_copula_cdo_tranche(&spec_d);
        assert!((md.fair_tranche_spread_bps.val - m.fair_tranche_spread_bps).abs() < 1e-12);
        assert!(md.fair_tranche_spread_bps.d.iter().all(|v| v.abs() > 1e-6));
    }
}

#[cfg(test)]
mod evaluate_schloegl_okane_distributional_tranche_loss_tests {
    use super::*;

    #[test]
    fn test_schloegl_okane_distributional_tranche_loss_ad_and_invariants() {
        let spec = SchloeglOKaneTrancheSpec {
            portfolio_default_probability: 0.045,
            asset_correlation: 0.24,
            student_t_inv_dof: 0.125,
            attachment_point: 0.07,
            detachment_point: 0.12,
            recovery_rate: 0.40,
        };
        let m = evaluate_schloegl_okane_distributional_tranche_loss(&spec);
        assert!(m.gaussian_lhp_tranche_loss > 0.0 && m.gaussian_lhp_tranche_loss < 1.0);
        assert!(m.student_t_lhp_tranche_loss > m.gaussian_lhp_tranche_loss);
        assert!(m.tail_copula_spread_surcharge_bps > 0.0);
        assert!(m.student_t_tranche_spread_bps > m.tail_copula_spread_surcharge_bps);

        use ql_ad::Dual;
        let spec_d = SchloeglOKaneTrancheSpec {
            portfolio_default_probability: Dual::<5>::variable(0.045, 0),
            asset_correlation: Dual::<5>::variable(0.24, 1),
            student_t_inv_dof: Dual::<5>::variable(0.125, 2),
            attachment_point: Dual::<5>::variable(0.07, 3),
            detachment_point: Dual::<5>::variable(0.12, 4),
            recovery_rate: Dual::<5>::from_value(0.40),
        };
        let md = evaluate_schloegl_okane_distributional_tranche_loss(&spec_d);
        assert!(
            (md.student_t_tranche_spread_bps.val - m.student_t_tranche_spread_bps).abs() < 1e-12
        );
        assert!(
            md.student_t_tranche_spread_bps
                .d
                .iter()
                .all(|v| v.abs() > 1e-6)
        );
    }
}

#[cfg(test)]
mod evaluate_shelton_semi_analytic_cdo_saddlepoint_tests {
    use super::*;

    #[test]
    fn test_shelton_semi_analytic_cdo_saddlepoint_ad_and_invariants() {
        let spec = SheltonSaddlepointCdoSpec {
            expected_portfolio_loss: 0.030,
            portfolio_loss_volatility: 0.035,
            portfolio_loss_skewness: 0.85,
            attachment_point: 0.060,
            detachment_point: 0.100,
            maturity_years: 5.0,
        };
        let m = evaluate_shelton_semi_analytic_cdo_saddlepoint(&spec);
        assert!(m.gaussian_baseline_tranche_loss > 0.0);
        assert!(m.saddlepoint_tranche_loss > m.gaussian_baseline_tranche_loss);
        assert!(m.saddlepoint_skew_surcharge_bps > 0.0);
        assert!(m.saddlepoint_tranche_spread_bps > m.saddlepoint_skew_surcharge_bps);

        use ql_ad::Dual;
        let spec_d = SheltonSaddlepointCdoSpec {
            expected_portfolio_loss: Dual::<5>::variable(0.030, 0),
            portfolio_loss_volatility: Dual::<5>::variable(0.035, 1),
            portfolio_loss_skewness: Dual::<5>::variable(0.85, 2),
            attachment_point: Dual::<5>::variable(0.060, 3),
            detachment_point: Dual::<5>::variable(0.100, 4),
            maturity_years: Dual::<5>::from_value(5.0),
        };
        let md = evaluate_shelton_semi_analytic_cdo_saddlepoint(&spec_d);
        assert!(
            (md.saddlepoint_tranche_spread_bps.val - m.saddlepoint_tranche_spread_bps).abs()
                < 1e-12
        );
        assert!(
            md.saddlepoint_tranche_spread_bps
                .d
                .iter()
                .all(|v| v.abs() > 1e-6)
        );
    }
}

#[cfg(test)]
mod evaluate_hull_predescu_white_structural_passage_cdo_tranche_tests {
    use super::*;

    #[test]
    fn test_hull_predescu_white_structural_passage_cdo_tranche_ad_and_invariants() {
        let spec = HullPredescuWhiteStructuralCdoSpec {
            unconditional_default_prob: 0.055,
            baseline_asset_correlation: 0.20,
            systemic_stress_corr_increment: 0.18,
            systemic_factor_realization: -0.60,
            attachment_point: 0.03,
            loss_given_default: 0.60,
        };
        let m = evaluate_hull_predescu_white_structural_passage_cdo_tranche(&spec);
        assert!(m.effective_structural_correlation > spec.baseline_asset_correlation);
        assert!(m.conditional_portfolio_loss > 0.02);
        assert!(m.structural_tranche_expected_loss > 0.01);
        assert!(m.structural_tranche_spread_bps > 20.0);

        use ql_ad::Dual;
        let spec_d = HullPredescuWhiteStructuralCdoSpec {
            unconditional_default_prob: Dual::<5>::variable(0.055, 0),
            baseline_asset_correlation: Dual::<5>::variable(0.20, 1),
            systemic_stress_corr_increment: Dual::<5>::variable(0.18, 2),
            systemic_factor_realization: Dual::<5>::variable(-0.60, 3),
            attachment_point: Dual::<5>::variable(0.03, 4),
            loss_given_default: Dual::<5>::from_value(0.60),
        };
        let md = evaluate_hull_predescu_white_structural_passage_cdo_tranche(&spec_d);
        assert!(
            (md.structural_tranche_spread_bps.val - m.structural_tranche_spread_bps).abs() < 1e-12
        );
        assert!(
            md.structural_tranche_spread_bps
                .d
                .iter()
                .all(|v| v.abs() > 1e-6)
        );
    }
}

#[cfg(test)]
mod herbertsson_matrix_contagion_cdo_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn herbertsson_matrix_contagion_cdo_invariants_and_ad_parity() {
        let x0 = [0.012_f64, 0.0085, 0.06, 0.04, 0.60, 5.0];
        let mk = |v: [f64; 6]| HerbertssonMatrixContagionCdoSpec {
            baseline_hazard_rate: v[0],
            contagion_jump_intensity: v[1],
            tranche_attachment: v[2],
            tranche_width: v[3],
            loss_given_default: v[4],
            maturity_years: v[5],
        };
        let base = evaluate_herbertsson_matrix_analytic_contagion_cdo_tranche(&mk(x0));
        assert!(base.contagion_amplified_hazard_rate > x0[0]);
        assert!(
            base.expected_tranche_loss_fraction > 0.0 && base.expected_tranche_loss_fraction < 1.0
        );
        assert!(base.matrix_analytic_tranche_spread_bps > 0.0);

        let mut hi_cont = x0;
        hi_cont[1] = 0.018;
        let r_cont = evaluate_herbertsson_matrix_analytic_contagion_cdo_tranche(&mk(hi_cont));
        assert!(
            r_cont.matrix_analytic_tranche_spread_bps > base.matrix_analytic_tranche_spread_bps
        );

        let dual_spec = HerbertssonMatrixContagionCdoSpec {
            baseline_hazard_rate: Dual::<6>::variable(x0[0], 0),
            contagion_jump_intensity: Dual::<6>::variable(x0[1], 1),
            tranche_attachment: Dual::<6>::variable(x0[2], 2),
            tranche_width: Dual::<6>::variable(x0[3], 3),
            loss_given_default: Dual::<6>::variable(x0[4], 4),
            maturity_years: Dual::<6>::variable(x0[5], 5),
        };
        let ad = evaluate_herbertsson_matrix_analytic_contagion_cdo_tranche(&dual_spec);
        let h = 1e-6;
        for i in 0..6 {
            let mut xp = x0;
            let mut xm = x0;
            xp[i] += h;
            xm[i] -= h;
            let yp = evaluate_herbertsson_matrix_analytic_contagion_cdo_tranche(&mk(xp))
                .matrix_analytic_tranche_spread_bps;
            let ym = evaluate_herbertsson_matrix_analytic_contagion_cdo_tranche(&mk(xm))
                .matrix_analytic_tranche_spread_bps;
            let fd = (yp - ym) / (2.0 * h);
            assert!(ad.matrix_analytic_tranche_spread_bps.d[i].abs() > 1e-9);
            assert!((ad.matrix_analytic_tranche_spread_bps.d[i] - fd).abs() < 1e-3);
        }
    }
}

#[cfg(test)]
mod longstaff_rajan_three_factor_cdo_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn longstaff_rajan_three_factor_cdo_invariants_and_ad_parity() {
        let x0 = [0.85_f64, 0.16, 0.018, 0.07, 0.10, 5.0];
        let mk = |v: [f64; 6]| LongstaffRajanThreeFactorCdoSpec {
            idiosyncratic_jump_intensity: v[0],
            sector_cluster_jump_intensity: v[1],
            catastrophic_macro_jump_intensity: v[2],
            tranche_attachment: v[3],
            tranche_detachment: v[4],
            maturity_years: v[5],
        };
        let base = evaluate_longstaff_rajan_three_factor_portfolio_credit_cdo(&mk(x0));
        assert!(base.total_portfolio_loss_rate_bps > 100.0);
        assert!(base.systemic_cluster_loss_share > 0.3 && base.systemic_cluster_loss_share < 0.95);
        assert!(base.three_factor_tranche_spread_bps > 50.0);

        let mut hi_cat = x0;
        hi_cat[2] = 0.035;
        let r_cat = evaluate_longstaff_rajan_three_factor_portfolio_credit_cdo(&mk(hi_cat));
        assert!(r_cat.three_factor_tranche_spread_bps > base.three_factor_tranche_spread_bps);

        let dual_spec = LongstaffRajanThreeFactorCdoSpec {
            idiosyncratic_jump_intensity: Dual::<6>::variable(x0[0], 0),
            sector_cluster_jump_intensity: Dual::<6>::variable(x0[1], 1),
            catastrophic_macro_jump_intensity: Dual::<6>::variable(x0[2], 2),
            tranche_attachment: Dual::<6>::variable(x0[3], 3),
            tranche_detachment: Dual::<6>::variable(x0[4], 4),
            maturity_years: Dual::<6>::variable(x0[5], 5),
        };
        let ad = evaluate_longstaff_rajan_three_factor_portfolio_credit_cdo(&dual_spec);
        let h = 1e-6;
        for i in 0..6 {
            let mut xp = x0;
            let mut xm = x0;
            xp[i] += h;
            xm[i] -= h;
            let yp = evaluate_longstaff_rajan_three_factor_portfolio_credit_cdo(&mk(xp))
                .three_factor_tranche_spread_bps;
            let ym = evaluate_longstaff_rajan_three_factor_portfolio_credit_cdo(&mk(xm))
                .three_factor_tranche_spread_bps;
            let fd = (yp - ym) / (2.0 * h);
            assert!(ad.three_factor_tranche_spread_bps.d[i].abs() > 1e-9);
            assert!((ad.three_factor_tranche_spread_bps.d[i] - fd).abs() < 1e-4);
        }
    }
}

#[cfg(test)]
mod krekel_stochastic_recovery_cdo_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn krekel_stochastic_recovery_cdo_invariants_and_ad_parity() {
        let x0 = [0.12_f64, 0.40, 0.38, 0.45, 0.15, 0.30];
        let mk = |v: [f64; 6]| KrekelStochasticRecoveryCdoSpec {
            portfolio_default_probability: v[0],
            baseline_mean_recovery: v[1],
            asset_default_correlation: v[2],
            stochastic_recovery_markdown_beta: v[3],
            senior_tranche_attachment: v[4],
            senior_tranche_detachment: v[5],
        };
        let base = evaluate_krekel_distressed_stochastic_recovery_cdo_tranche(&mk(x0));
        assert!(base.tail_stressed_recovery_rate < x0[1]);
        assert!(base.stochastic_lgd_amplification > 1.0);
        assert!(base.krekel_senior_tranche_spread_bps > 0.0);

        let mut fixed_rec = x0;
        fixed_rec[3] = 0.0;
        let r_fix = evaluate_krekel_distressed_stochastic_recovery_cdo_tranche(&mk(fixed_rec));
        assert!(base.krekel_senior_tranche_spread_bps > r_fix.krekel_senior_tranche_spread_bps);

        let dual_spec = KrekelStochasticRecoveryCdoSpec {
            portfolio_default_probability: Dual::<6>::variable(x0[0], 0),
            baseline_mean_recovery: Dual::<6>::variable(x0[1], 1),
            asset_default_correlation: Dual::<6>::variable(x0[2], 2),
            stochastic_recovery_markdown_beta: Dual::<6>::variable(x0[3], 3),
            senior_tranche_attachment: Dual::<6>::variable(x0[4], 4),
            senior_tranche_detachment: Dual::<6>::variable(x0[5], 5),
        };
        let ad = evaluate_krekel_distressed_stochastic_recovery_cdo_tranche(&dual_spec);
        let h = 1e-6;
        for i in 0..6 {
            let mut xp = x0;
            let mut xm = x0;
            xp[i] += h;
            xm[i] -= h;
            let yp = evaluate_krekel_distressed_stochastic_recovery_cdo_tranche(&mk(xp))
                .krekel_senior_tranche_spread_bps;
            let ym = evaluate_krekel_distressed_stochastic_recovery_cdo_tranche(&mk(xm))
                .krekel_senior_tranche_spread_bps;
            let fd = (yp - ym) / (2.0 * h);
            assert!(ad.krekel_senior_tranche_spread_bps.d[i].abs() > 1e-9);
            assert!((ad.krekel_senior_tranche_spread_bps.d[i] - fd).abs() < 1e-3);
        }
    }
}

#[cfg(test)]
mod tarashev_zhu_cdo_misspecification_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn tarashev_zhu_cdo_misspecification_invariants_and_ad_parity() {
        let x0 = [0.045_f64, 0.28, 0.14, 0.85, 0.12];
        let mk = |v: [f64; 5]| TarashevZhuCdoMisspecificationSpec {
            portfolio_default_probability: v[0],
            equicorrelation_parameter: v[1],
            correlation_heterogeneity_dispersion: v[2],
            systemic_tail_kurtosis_excess: v[3],
            senior_tranche_attachment: v[4],
        };
        let base = evaluate_tarashev_zhu_correlation_misspecification_cdo_tranche(&mk(x0));
        assert!(base.gaussian_equicorrelation_spread_bps > 0.0);
        assert!(base.tail_specification_error_bps > 0.0);
        assert!(
            base.corrected_senior_tranche_spread_bps > base.gaussian_equicorrelation_spread_bps
        );

        let mut hi_tail = x0;
        hi_tail[3] = 1.40;
        let r_tl = evaluate_tarashev_zhu_correlation_misspecification_cdo_tranche(&mk(hi_tail));
        assert!(
            r_tl.corrected_senior_tranche_spread_bps > base.corrected_senior_tranche_spread_bps
        );

        let dual_spec = TarashevZhuCdoMisspecificationSpec {
            portfolio_default_probability: Dual::<5>::variable(x0[0], 0),
            equicorrelation_parameter: Dual::<5>::variable(x0[1], 1),
            correlation_heterogeneity_dispersion: Dual::<5>::variable(x0[2], 2),
            systemic_tail_kurtosis_excess: Dual::<5>::variable(x0[3], 3),
            senior_tranche_attachment: Dual::<5>::variable(x0[4], 4),
        };
        let ad = evaluate_tarashev_zhu_correlation_misspecification_cdo_tranche(&dual_spec);
        let h = 1e-6;
        for i in 0..5 {
            let mut xp = x0;
            let mut xm = x0;
            xp[i] += h;
            xm[i] -= h;
            let yp = evaluate_tarashev_zhu_correlation_misspecification_cdo_tranche(&mk(xp))
                .corrected_senior_tranche_spread_bps;
            let ym = evaluate_tarashev_zhu_correlation_misspecification_cdo_tranche(&mk(xm))
                .corrected_senior_tranche_spread_bps;
            let fd = (yp - ym) / (2.0 * h);
            assert!(ad.corrected_senior_tranche_spread_bps.d[i].abs() > 1e-9);
            assert!((ad.corrected_senior_tranche_spread_bps.d[i] - fd).abs() < 1e-3);
        }
    }
}

#[cfg(test)]
mod chapovsky_rennie_tavares_cdo_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn chapovsky_rennie_tavares_cdo_invariants_and_ad_parity() {
        let x0 = [0.018_f64, 0.032, 0.08, 0.03, 0.07];
        let mk = |v: [f64; 5]| ChapovskyRennieTavaresCdoSpec {
            baseline_systemic_hazard_rate: v[0],
            systemic_intensity_volatility: v[1],
            systemic_jump_arrival_rate: v[2],
            tranche_attachment_point: v[3],
            tranche_detachment_point: v[4],
        };
        let base = evaluate_chapovsky_rennie_tavares_stochastic_intensity_cdo(&mk(x0));
        assert!(base.integrated_hazard_log_volatility > 0.0);
        assert!(base.expected_tranche_loss_fraction > 0.0);
        assert!(base.fair_tranche_spread_bps > 0.0);

        let mut hi_haz = x0;
        hi_haz[0] = 0.028;
        let r_haz = evaluate_chapovsky_rennie_tavares_stochastic_intensity_cdo(&mk(hi_haz));
        assert!(r_haz.fair_tranche_spread_bps > base.fair_tranche_spread_bps);

        let dual_spec = ChapovskyRennieTavaresCdoSpec {
            baseline_systemic_hazard_rate: Dual::<5>::variable(x0[0], 0),
            systemic_intensity_volatility: Dual::<5>::variable(x0[1], 1),
            systemic_jump_arrival_rate: Dual::<5>::variable(x0[2], 2),
            tranche_attachment_point: Dual::<5>::variable(x0[3], 3),
            tranche_detachment_point: Dual::<5>::variable(x0[4], 4),
        };
        let ad = evaluate_chapovsky_rennie_tavares_stochastic_intensity_cdo(&dual_spec);
        let h = 1e-6;
        for i in 0..5 {
            let mut xp = x0;
            let mut xm = x0;
            xp[i] += h;
            xm[i] -= h;
            let yp = evaluate_chapovsky_rennie_tavares_stochastic_intensity_cdo(&mk(xp))
                .fair_tranche_spread_bps;
            let ym = evaluate_chapovsky_rennie_tavares_stochastic_intensity_cdo(&mk(xm))
                .fair_tranche_spread_bps;
            let fd = (yp - ym) / (2.0 * h);
            assert!((ad.fair_tranche_spread_bps.d[i] - fd).abs() < 1e-3);
        }
    }
}

#[cfg(test)]
mod finger_creditmetrics_granularity_cdo_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn finger_creditmetrics_granularity_cdo_invariants_and_ad_parity() {
        let x0 = [0.042_f64, 0.24, 125.0, 0.10, 0.60];
        let mk = |v: [f64; 5]| FingerCreditMetricsGranularityCdoSpec {
            obligor_default_probability: v[0],
            asset_factor_correlation: v[1],
            effective_obligor_count: v[2],
            senior_tranche_attachment: v[3],
            loss_given_default: v[4],
        };
        let base = evaluate_finger_one_factor_creditmetrics_cdo_granularity(&mk(x0));
        assert!(base.asymptotic_infinite_pool_loss_std > 0.0);
        assert!(base.finite_pool_granularity_variance > 0.0);
        assert!(base.granularity_adjusted_senior_spread_bps > base.infinite_pool_senior_spread_bps);

        let mut coarse_n = x0;
        coarse_n[2] = 40.0;
        let r_coarse = evaluate_finger_one_factor_creditmetrics_cdo_granularity(&mk(coarse_n));
        assert!(
            r_coarse.granularity_adjusted_senior_spread_bps
                > base.granularity_adjusted_senior_spread_bps
        );

        let dual_spec = FingerCreditMetricsGranularityCdoSpec {
            obligor_default_probability: Dual::<5>::variable(x0[0], 0),
            asset_factor_correlation: Dual::<5>::variable(x0[1], 1),
            effective_obligor_count: Dual::<5>::variable(x0[2], 2),
            senior_tranche_attachment: Dual::<5>::variable(x0[3], 3),
            loss_given_default: Dual::<5>::variable(x0[4], 4),
        };
        let ad = evaluate_finger_one_factor_creditmetrics_cdo_granularity(&dual_spec);
        let h = 1e-6;
        for i in 0..5 {
            let mut xp = x0;
            let mut xm = x0;
            xp[i] += h;
            xm[i] -= h;
            let yp = evaluate_finger_one_factor_creditmetrics_cdo_granularity(&mk(xp))
                .granularity_adjusted_senior_spread_bps;
            let ym = evaluate_finger_one_factor_creditmetrics_cdo_granularity(&mk(xm))
                .granularity_adjusted_senior_spread_bps;
            let fd = (yp - ym) / (2.0 * h);
            assert!((ad.granularity_adjusted_senior_spread_bps.d[i] - fd).abs() < 1e-4);
        }
    }
}

#[cfg(test)]
mod mortensen_intensity_gamma_cdo_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn mortensen_intensity_gamma_cdo_invariants_and_ad_parity() {
        let x0 = [0.019_f64, 0.42, 1.85, 0.06, 0.12];
        let mk = |v: [f64; 5]| MortensenIntensityGammaCdoSpec {
            obligor_mean_hazard_rate: v[0],
            systemic_intensity_loading: v[1],
            gamma_process_shape_nu: v[2],
            tranche_attachment_point: v[3],
            tranche_detachment_point: v[4],
        };
        let base = evaluate_mortensen_intensity_gamma_structural_cdo_tranche(&mk(x0));
        assert!(base.integrated_systemic_intensity_variance > 0.0);
        assert!(
            base.implied_default_time_correlation > 0.0
                && base.implied_default_time_correlation < 1.0
        );
        assert!(base.mortensen_tranche_spread_bps > 0.0);

        let mut hi_lam = x0;
        hi_lam[0] = 0.028;
        let r_lam = evaluate_mortensen_intensity_gamma_structural_cdo_tranche(&mk(hi_lam));
        assert!(r_lam.mortensen_tranche_spread_bps > base.mortensen_tranche_spread_bps);

        let dual_spec = MortensenIntensityGammaCdoSpec {
            obligor_mean_hazard_rate: Dual::<5>::variable(x0[0], 0),
            systemic_intensity_loading: Dual::<5>::variable(x0[1], 1),
            gamma_process_shape_nu: Dual::<5>::variable(x0[2], 2),
            tranche_attachment_point: Dual::<5>::variable(x0[3], 3),
            tranche_detachment_point: Dual::<5>::variable(x0[4], 4),
        };
        let ad = evaluate_mortensen_intensity_gamma_structural_cdo_tranche(&dual_spec);
        let h = 1e-6;
        for i in 0..5 {
            let mut xp = x0;
            let mut xm = x0;
            xp[i] += h;
            xm[i] -= h;
            let yp = evaluate_mortensen_intensity_gamma_structural_cdo_tranche(&mk(xp))
                .mortensen_tranche_spread_bps
                + evaluate_mortensen_intensity_gamma_structural_cdo_tranche(&mk(xp))
                    .implied_default_time_correlation;
            let ym = evaluate_mortensen_intensity_gamma_structural_cdo_tranche(&mk(xm))
                .mortensen_tranche_spread_bps
                + evaluate_mortensen_intensity_gamma_structural_cdo_tranche(&mk(xm))
                    .implied_default_time_correlation;
            let fd = (yp - ym) / (2.0 * h);
            let ad_d =
                ad.mortensen_tranche_spread_bps.d[i] + ad.implied_default_time_correlation.d[i];
            assert!((ad_d - fd).abs() < 1e-3);
        }
    }
}

#[cfg(test)]
mod pykhtin_multi_factor_gaussian_copula_cdo_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn pykhtin_multi_factor_gaussian_copula_cdo_invariants_and_ad_parity() {
        let base = [0.025_f64, 0.24, 0.55, 6.0, 160.0];
        let mk = |v: [f64; 5]| PykhtinMultiFactorCdoSpec {
            portfolio_default_probability: v[0],
            intra_sector_correlation: v[1],
            inter_sector_correlation: v[2],
            effective_sector_count: v[3],
            effective_obligor_count: v[4],
        };
        let r0 = evaluate_pykhtin_multi_factor_gaussian_copula_granularity_cdo(&mk(base));
        assert!(r0.multi_factor_granularity_adjustment > 0.0);
        assert!(r0.total_multi_factor_credit_var > r0.single_factor_tail_loss);

        let mut more_div = base;
        more_div[3] = 14.0;
        let r_div = evaluate_pykhtin_multi_factor_gaussian_copula_granularity_cdo(&mk(more_div));
        assert!(r_div.effective_single_factor_correlation < r0.effective_single_factor_correlation);
        assert!(r_div.total_multi_factor_credit_var < r0.total_multi_factor_credit_var);

        let dual_spec = PykhtinMultiFactorCdoSpec {
            portfolio_default_probability: Dual::<5>::variable(base[0], 0),
            intra_sector_correlation: Dual::<5>::variable(base[1], 1),
            inter_sector_correlation: Dual::<5>::variable(base[2], 2),
            effective_sector_count: Dual::<5>::variable(base[3], 3),
            effective_obligor_count: Dual::<5>::variable(base[4], 4),
        };
        let rd = evaluate_pykhtin_multi_factor_gaussian_copula_granularity_cdo(&dual_spec);
        let h = 1e-6;
        for i in 0..5 {
            let mut vp = base;
            let mut vm = base;
            vp[i] += h;
            vm[i] -= h;
            let fp = evaluate_pykhtin_multi_factor_gaussian_copula_granularity_cdo(&mk(vp))
                .total_multi_factor_credit_var;
            let fm = evaluate_pykhtin_multi_factor_gaussian_copula_granularity_cdo(&mk(vm))
                .total_multi_factor_credit_var;
            let fd = (fp - fm) / (2.0 * h);
            assert!(rd.total_multi_factor_credit_var.d[i].abs() > 1e-9);
            assert!((rd.total_multi_factor_credit_var.d[i] - fd).abs() < 1e-4);
        }
    }
}

#[cfg(test)]
mod gordy_asrf_portfolio_invariant_cdo_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn gordy_asrf_portfolio_invariant_cdo_invariants_and_ad_parity() {
        let base = [0.020_f64, 0.45, 0.18, 0.012, 0.25];
        let mk = |v: [f64; 5]| GordyAsrfPortfolioInvariantCdoSpec {
            unconditional_default_probability: v[0],
            loss_given_default: v[1],
            systemic_asset_correlation: v[2],
            herfindahl_exposure_index: v[3],
            systematic_lgd_sensitivity: v[4],
        };
        let r0 = evaluate_gordy_asymptotic_single_risk_factor_portfolio_invariant_cdo(&mk(base));
        assert!(r0.unexpected_loss_capital_charge > 0.0);
        assert!(r0.herfindahl_granularity_addon > 0.0);
        assert!(r0.total_finite_portfolio_capital > r0.unexpected_loss_capital_charge);

        let mut conc = base;
        conc[3] = 0.045;
        let r_conc =
            evaluate_gordy_asymptotic_single_risk_factor_portfolio_invariant_cdo(&mk(conc));
        assert!(r_conc.herfindahl_granularity_addon > r0.herfindahl_granularity_addon);

        let dual_spec = GordyAsrfPortfolioInvariantCdoSpec {
            unconditional_default_probability: Dual::<5>::variable(base[0], 0),
            loss_given_default: Dual::<5>::variable(base[1], 1),
            systemic_asset_correlation: Dual::<5>::variable(base[2], 2),
            herfindahl_exposure_index: Dual::<5>::variable(base[3], 3),
            systematic_lgd_sensitivity: Dual::<5>::variable(base[4], 4),
        };
        let rd = evaluate_gordy_asymptotic_single_risk_factor_portfolio_invariant_cdo(&dual_spec);
        let h = 1e-6;
        for i in 0..5 {
            let mut vp = base;
            let mut vm = base;
            vp[i] += h;
            vm[i] -= h;
            let fp = evaluate_gordy_asymptotic_single_risk_factor_portfolio_invariant_cdo(&mk(vp))
                .total_finite_portfolio_capital;
            let fm = evaluate_gordy_asymptotic_single_risk_factor_portfolio_invariant_cdo(&mk(vm))
                .total_finite_portfolio_capital;
            let fd = (fp - fm) / (2.0 * h);
            assert!(rd.total_finite_portfolio_capital.d[i].abs() > 1e-9);
            assert!((rd.total_finite_portfolio_capital.d[i] - fd).abs() < 1e-4);
        }
    }
}

#[cfg(test)]
mod gibson_synthetic_cdo_leverage_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn gibson_synthetic_cdo_leverage_invariants_and_ad_parity() {
        let x0 = [0.035, 0.60, 0.25, 0.03, 0.07];
        let mk = |x: [f64; 5]| GibsonSyntheticCdoLeverageSpec {
            portfolio_default_probability: x[0],
            loss_given_default: x[1],
            pairwise_asset_correlation: x[2],
            equity_detachment_point: x[3],
            mezzanine_detachment_point: x[4],
        };
        let base = evaluate_gibson_synthetic_cdo_tranche_correlation_leverage(&mk(x0));
        assert!(base.equity_tranche_leverage_multiple > 5.0);
        assert!(base.equity_tranche_expected_loss > base.mezzanine_tranche_expected_loss);

        let mut hi_rho = x0;
        hi_rho[2] = 0.45;
        let r_rho = evaluate_gibson_synthetic_cdo_tranche_correlation_leverage(&mk(hi_rho));
        // Long equity is long correlation (higher correlation lowers equity expected loss):
        assert!(r_rho.equity_tranche_expected_loss < base.equity_tranche_expected_loss);

        let dual_spec = GibsonSyntheticCdoLeverageSpec {
            portfolio_default_probability: Dual::<5>::variable(x0[0], 0),
            loss_given_default: Dual::<5>::variable(x0[1], 1),
            pairwise_asset_correlation: Dual::<5>::variable(x0[2], 2),
            equity_detachment_point: Dual::<5>::variable(x0[3], 3),
            mezzanine_detachment_point: Dual::<5>::variable(x0[4], 4),
        };
        let ad = evaluate_gibson_synthetic_cdo_tranche_correlation_leverage(&dual_spec);
        let h = 1e-6;
        for i in 0..5 {
            let mut xp = x0;
            let mut xm = x0;
            xp[i] += h;
            xm[i] -= h;
            let yp = evaluate_gibson_synthetic_cdo_tranche_correlation_leverage(&mk(xp))
                .mezzanine_tranche_expected_loss;
            let ym = evaluate_gibson_synthetic_cdo_tranche_correlation_leverage(&mk(xm))
                .mezzanine_tranche_expected_loss;
            let fd = (yp - ym) / (2.0 * h);
            assert!(ad.mezzanine_tranche_expected_loss.d[i].abs() > 1e-9);
            assert!((ad.mezzanine_tranche_expected_loss.d[i] - fd).abs() < 1e-4);
        }
    }
}

#[cfg(test)]
mod frey_mcneil_dependent_defaults_cdo_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn frey_mcneil_dependent_defaults_cdo_invariants_and_ad_parity() {
        let x0 = [0.03, 0.24, 0.20, 0.12, 0.60];
        let mk = |x: [f64; 5]| FreyMcNeilDependentDefaultsCdoSpec {
            marginal_default_probability: x[0],
            latent_factor_correlation: x[1],
            inverse_tail_degrees_of_freedom: x[2],
            senior_attachment_point: x[3],
            loss_given_default: x[4],
        };
        let base = evaluate_frey_mcneil_dependent_defaults_latent_variable_cdo(&mk(x0));
        assert!(base.upper_tail_dependence_coefficient > 0.0);
        assert!(base.mixture_copula_tail_loss_quantile > base.gaussian_copula_tail_loss_quantile);

        let mut heavier_tail = x0;
        heavier_tail[2] = 0.30;
        let r_heavy =
            evaluate_frey_mcneil_dependent_defaults_latent_variable_cdo(&mk(heavier_tail));
        assert!(r_heavy.senior_tranche_spread_bps > base.senior_tranche_spread_bps);

        let dual_spec = FreyMcNeilDependentDefaultsCdoSpec {
            marginal_default_probability: Dual::<5>::variable(x0[0], 0),
            latent_factor_correlation: Dual::<5>::variable(x0[1], 1),
            inverse_tail_degrees_of_freedom: Dual::<5>::variable(x0[2], 2),
            senior_attachment_point: Dual::<5>::variable(x0[3], 3),
            loss_given_default: Dual::<5>::variable(x0[4], 4),
        };
        let ad = evaluate_frey_mcneil_dependent_defaults_latent_variable_cdo(&dual_spec);
        let h = 1e-6;
        for i in 0..5 {
            let mut xp = x0;
            let mut xm = x0;
            xp[i] += h;
            xm[i] -= h;
            let yp = evaluate_frey_mcneil_dependent_defaults_latent_variable_cdo(&mk(xp))
                .senior_tranche_spread_bps;
            let ym = evaluate_frey_mcneil_dependent_defaults_latent_variable_cdo(&mk(xm))
                .senior_tranche_spread_bps;
            let fd = (yp - ym) / (2.0 * h);
            assert!(ad.senior_tranche_spread_bps.d[i].abs() > 1e-9);
            assert!((ad.senior_tranche_spread_bps.d[i] - fd).abs() < 1e-4);
        }
    }
}
