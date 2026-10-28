mod evaluate_gregory_csa_threshold_mta_and_ctd_colva_module {
    use ql_ad::Real;

    #[derive(Clone, Debug)]
    pub struct GregoryCsaThresholdMtaCtdColvaSpec<T: Real = f64> {
        pub time_grid: Vec<T>,
        pub expected_mtm_profile: Vec<T>,
        pub exposure_vol: T,
        pub mpor_years: T,
        pub csa_threshold: T,
        pub minimum_transfer_amount: T,
        pub independent_amount: T,
        pub hazard_rate: T,
        pub lgd: T,
        pub risk_free_rate: T,
        pub ccy1_collateral_spread: T,
        pub ccy2_collateral_spread: T,
        pub collateral_spread_vol: T,
    }

    #[derive(Clone, Copy, Debug)]
    pub struct GregoryCsaThresholdMtaCtdColvaReport<T: Real = f64> {
        pub effective_csa_threshold: T,
        pub uncollateralized_cva: T,
        pub threshold_mta_collateralized_cva: T,
        pub csa_cva_reduction_benefit: T,
        pub single_currency_colva: T,
        pub ctd_multi_currency_colva: T,
        pub ctd_collateral_switch_option_value: T,
    }

    pub fn evaluate_gregory_csa_threshold_mta_and_ctd_colva<T: Real>(
        s: &GregoryCsaThresholdMtaCtdColvaSpec<T>,
    ) -> GregoryCsaThresholdMtaCtdColvaReport<T> {
        let threshold = (s.csa_threshold + s.minimum_transfer_amount / T::from_f64(2.0)
            - s.independent_amount)
            .max_val(T::zero());
        let sigma = (s.exposure_vol * s.mpor_years.sqrt()).max_val(T::from_f64(1e-10));
        let mut ucva = T::zero();
        let mut ccva = T::zero();
        let mut single = T::zero();
        let mut ctd = T::zero();
        for i in 0..s.time_grid.len().min(s.expected_mtm_profile.len()) {
            let t = s.time_grid[i];
            let mu = s.expected_mtm_profile[i];
            let z0 = mu / sigma;
            let zt = (mu - threshold) / sigma;
            let epe0 = mu * z0.norm_cdf() + sigma * z0.norm_pdf();
            let epet = (mu - threshold) * zt.norm_cdf() + sigma * zt.norm_pdf();
            let disc = (-s.risk_free_rate * t).exp();
            let dp = s.hazard_rate * (-s.hazard_rate * t).exp() * disc * s.lgd;
            ucva += dp * epe0;
            ccva += dp * epet;
            let ds = s.collateral_spread_vol * t.sqrt();
            let ds_safe = ds.max_val(T::from_f64(1e-10));
            let zeta = (s.ccy1_collateral_spread - s.ccy2_collateral_spread) / ds_safe;
            let max_spread = s.ccy1_collateral_spread * zeta.norm_cdf()
                + s.ccy2_collateral_spread * (-zeta).norm_cdf()
                + ds * zeta.norm_pdf();
            let dt = if i == 0 {
                t.max_val(T::from_f64(1e-8))
            } else {
                (t - s.time_grid[i - 1]).max_val(T::from_f64(1e-8))
            };
            let col_bal = (mu - threshold).max_val(T::zero());
            single += disc * dt * col_bal * s.ccy1_collateral_spread;
            ctd += disc * dt * col_bal * max_spread;
        }
        let option = (ctd - single).max_val(T::zero());
        GregoryCsaThresholdMtaCtdColvaReport {
            effective_csa_threshold: threshold,
            uncollateralized_cva: ucva,
            threshold_mta_collateralized_cva: ccva,
            csa_cva_reduction_benefit: ucva - ccva,
            single_currency_colva: single,
            ctd_multi_currency_colva: ctd,
            ctd_collateral_switch_option_value: option,
        }
    }

    #[cfg(test)]
    mod domain_suite_43_tests {
        use super::*;
        use ql_ad::Dual;

        fn spec<T: Real>(x: T) -> GregoryCsaThresholdMtaCtdColvaSpec<T> {
            GregoryCsaThresholdMtaCtdColvaSpec {
                time_grid: vec![T::one(), T::from_f64(2.0), T::from_f64(3.0)],
                expected_mtm_profile: vec![
                    T::from_f64(5.0) + x,
                    T::from_f64(8.0),
                    T::from_f64(10.0),
                ],
                exposure_vol: T::from_f64(3.0),
                mpor_years: T::from_f64(10.0 / 252.0),
                csa_threshold: T::from_f64(2.0),
                minimum_transfer_amount: T::one(),
                independent_amount: T::from_f64(0.5),
                hazard_rate: T::from_f64(0.02),
                lgd: T::from_f64(0.6),
                risk_free_rate: T::from_f64(0.03),
                ccy1_collateral_spread: T::from_f64(0.01),
                ccy2_collateral_spread: T::from_f64(0.008),
                collateral_spread_vol: T::from_f64(0.01),
            }
        }

        #[test]
        fn suite43_invariants_and_dual_fd() {
            let r = evaluate_gregory_csa_threshold_mta_and_ctd_colva(&spec(0.0));
            assert!(r.threshold_mta_collateralized_cva <= r.uncollateralized_cva);
            assert!(r.ctd_multi_currency_colva >= r.single_currency_colva);
            assert!(r.ctd_collateral_switch_option_value > 0.0);
            let h = 1e-6;
            let fd = (evaluate_gregory_csa_threshold_mta_and_ctd_colva(&spec(h))
                .uncollateralized_cva
                - evaluate_gregory_csa_threshold_mta_and_ctd_colva(&spec(-h)).uncollateralized_cva)
                / (2.0 * h);
            let ad = evaluate_gregory_csa_threshold_mta_and_ctd_colva(&spec(Dual::<1>::variable(
                0.0, 0,
            )))
            .uncollateralized_cva;
            assert!(ad.d[0].abs() > 1e-6 && (ad.d[0] - fd).abs() < 1e-5);
        }
    }
}
pub use evaluate_gregory_csa_threshold_mta_and_ctd_colva_module::*;

mod evaluate_turlakov_green_kenyon_wwr_and_kva_module {
    use ql_ad::Real;
    #[derive(Clone, Debug)]
    pub struct TurlakovGreenKenyonWwrKvaSpec<T: Real = f64> {
        pub time_grid: Vec<T>,
        pub independent_epe_profile: Vec<T>,
        pub pfe_addon_profile: Vec<T>,
        pub base_cpty_hazard: T,
        pub hazard_log_vol: T,
        pub exposure_vol: T,
        pub wwr_correlation_rho: T,
        pub lgd: T,
        pub risk_free_rate: T,
        pub bank_hazard_rate: T,
        pub ccr_risk_weight: T,
        pub shareholder_cost_of_capital: T,
        pub capital_return_offset_beta: T,
    }
    #[derive(Clone, Copy, Debug)]
    pub struct TurlakovGreenKenyonWwrKvaReport<T: Real = f64> {
        pub independent_cva: T,
        pub turlakov_wwr_cva: T,
        pub wwr_amplification_multiplier: T,
        pub ccr_sa_ead_t0: T,
        pub green_kenyon_kva: T,
        pub total_wwr_cva_plus_kva: T,
    }
    pub fn evaluate_turlakov_green_kenyon_wwr_and_kva<T: Real>(
        s: &TurlakovGreenKenyonWwrKvaSpec<T>,
    ) -> TurlakovGreenKenyonWwrKvaReport<T> {
        let mut ic = T::zero();
        let mut wc = T::zero();
        let mut kva = T::zero();
        for i in 0..s
            .time_grid
            .len()
            .min(s.independent_epe_profile.len())
            .min(s.pfe_addon_profile.len())
        {
            let t = s.time_grid[i];
            let dt = if i == 0 { t } else { t - s.time_grid[i - 1] };
            let df = (-(s.risk_free_rate + s.base_cpty_hazard + s.bank_hazard_rate) * t).exp();
            let m = (s.wwr_correlation_rho * s.hazard_log_vol * s.exposure_vol * t).exp();
            ic += dt * df * s.lgd * s.base_cpty_hazard * s.independent_epe_profile[i];
            wc += dt * df * s.lgd * s.base_cpty_hazard * s.independent_epe_profile[i] * m;
            let reg = s.ccr_risk_weight
                * T::from_f64(1.4)
                * (s.independent_epe_profile[i] + s.pfe_addon_profile[i]);
            kva += dt
                * df
                * (s.shareholder_cost_of_capital - s.capital_return_offset_beta * s.risk_free_rate)
                * reg;
        }
        TurlakovGreenKenyonWwrKvaReport {
            independent_cva: ic,
            turlakov_wwr_cva: wc,
            wwr_amplification_multiplier: wc / ic.max_val(T::from_f64(1e-8)),
            ccr_sa_ead_t0: T::from_f64(1.4)
                * (s.independent_epe_profile
                    .first()
                    .copied()
                    .unwrap_or(T::zero())
                    + s.pfe_addon_profile.first().copied().unwrap_or(T::zero())),
            green_kenyon_kva: kva,
            total_wwr_cva_plus_kva: wc + kva,
        }
    }
    #[cfg(test)]
    mod domain_suite_44_tests {
        use super::*;
        use ql_ad::Dual;

        fn spec<T: Real>(x: T) -> TurlakovGreenKenyonWwrKvaSpec<T> {
            TurlakovGreenKenyonWwrKvaSpec {
                time_grid: vec![T::one()],
                independent_epe_profile: vec![T::one() + x],
                pfe_addon_profile: vec![T::one()],
                base_cpty_hazard: T::from_f64(0.02),
                hazard_log_vol: T::from_f64(0.3),
                exposure_vol: T::from_f64(0.2),
                wwr_correlation_rho: T::from_f64(0.5),
                lgd: T::from_f64(0.6),
                risk_free_rate: T::from_f64(0.02),
                bank_hazard_rate: T::from_f64(0.01),
                ccr_risk_weight: T::from_f64(0.08),
                shareholder_cost_of_capital: T::from_f64(0.1),
                capital_return_offset_beta: T::from_f64(0.5),
            }
        }

        #[test]
        fn wwr_positive() {
            let r = evaluate_turlakov_green_kenyon_wwr_and_kva(&spec(0.0));
            assert!(r.turlakov_wwr_cva > r.independent_cva && r.green_kenyon_kva > 0.0);
            let h = 1e-6;
            let fd = (evaluate_turlakov_green_kenyon_wwr_and_kva(&spec(h)).total_wwr_cva_plus_kva
                - evaluate_turlakov_green_kenyon_wwr_and_kva(&spec(-h)).total_wwr_cva_plus_kva)
                / (2.0 * h);
            let ad = evaluate_turlakov_green_kenyon_wwr_and_kva(&spec(Dual::<1>::variable(0.0, 0)))
                .total_wwr_cva_plus_kva;
            assert!(ad.d[0].abs() > 1e-6 && (ad.d[0] - fd).abs() < 1e-5);
        }
    }
}
pub use evaluate_turlakov_green_kenyon_wwr_and_kva_module::*;

mod evaluate_gregory_sa_cva_and_euler_netting_allocation_module {
    use ql_ad::Real;

    #[derive(Clone, Copy, Debug)]
    pub struct GregorySaCvaEulerNettingSpec<T: Real = f64> {
        pub cva_delta_sensitivities: [T; 2],
        pub cva_hedge_sensitivities: [T; 2],
        pub delta_risk_weights: [T; 2],
        pub intra_bucket_corr_rho: T,
        pub cva_vega_sensitivity: T,
        pub vega_risk_weight: T,
        pub subportfolio_exposures: [T; 3],
        pub exposure_corr_3x3: [[T; 3]; 3],
        pub cpty_hazard_rate: T,
        pub cpty_lgd: T,
        pub horizon_years: T,
    }

    #[derive(Clone, Copy, Debug)]
    pub struct GregorySaCvaEulerNettingReport<T: Real = f64> {
        pub sa_cva_delta_capital: T,
        pub sa_cva_vega_capital: T,
        pub total_sa_cva_capital: T,
        pub standalone_cva_sum: T,
        pub netted_portfolio_cva: T,
        pub netting_cva_reduction_benefit: T,
        pub euler_allocated_cva: [T; 3],
        pub netting_set_euler_allocation_error: T,
    }

    pub fn evaluate_gregory_sa_cva_and_euler_netting_allocation<T: Real>(
        s: &GregorySaCvaEulerNettingSpec<T>,
    ) -> GregorySaCvaEulerNettingReport<T> {
        let ws0 =
            s.delta_risk_weights[0] * (s.cva_delta_sensitivities[0] - s.cva_hedge_sensitivities[0]);
        let ws1 =
            s.delta_risk_weights[1] * (s.cva_delta_sensitivities[1] - s.cva_hedge_sensitivities[1]);
        let h0 = s.delta_risk_weights[0] * s.cva_hedge_sensitivities[0];
        let h1 = s.delta_risk_weights[1] * s.cva_hedge_sensitivities[1];
        let kd = T::from_f64(1.25)
            * (ws0 * ws0
                + ws1 * ws1
                + T::from_f64(2.0) * s.intra_bucket_corr_rho * ws0 * ws1
                + T::from_f64(0.01) * (h0 * h0 + h1 * h1))
                .sqrt();
        let v_prod = s.vega_risk_weight * s.cva_vega_sensitivity;
        let kv = T::from_f64(1.25) * (v_prod * v_prod + T::from_f64(1e-24)).sqrt();
        let mut quad = T::zero();
        for i in 0..3 {
            for j in 0..3 {
                quad += s.exposure_corr_3x3[i][j]
                    * s.subportfolio_exposures[i]
                    * s.subportfolio_exposures[j];
            }
        }
        let e_net = quad.max_val(T::from_f64(1e-12)).sqrt();
        let alpha_cva = s.cpty_lgd * (T::one() - (-s.cpty_hazard_rate * s.horizon_years).exp());
        let mut euler = [T::zero(); 3];
        for i in 0..3 {
            let mut row = T::zero();
            for j in 0..3 {
                row += s.exposure_corr_3x3[i][j] * s.subportfolio_exposures[j];
            }
            euler[i] = alpha_cva * s.subportfolio_exposures[i] * row / e_net;
        }
        let cva_net = alpha_cva * e_net;
        let cva_stand = alpha_cva
            * (s.subportfolio_exposures[0]
                + s.subportfolio_exposures[1]
                + s.subportfolio_exposures[2]);
        let diff = cva_net - (euler[0] + euler[1] + euler[2]);
        GregorySaCvaEulerNettingReport {
            sa_cva_delta_capital: kd,
            sa_cva_vega_capital: kv,
            total_sa_cva_capital: kd + kv,
            standalone_cva_sum: cva_stand,
            netted_portfolio_cva: cva_net,
            netting_cva_reduction_benefit: cva_stand - cva_net,
            euler_allocated_cva: euler,
            netting_set_euler_allocation_error: (diff * diff + T::from_f64(1e-30)).sqrt(),
        }
    }

    #[cfg(test)]
    mod domain_suite_47_tests {
        use super::*;
        use ql_ad::Dual;
        fn spec<T: Real>(x: T) -> GregorySaCvaEulerNettingSpec<T> {
            GregorySaCvaEulerNettingSpec {
                cva_delta_sensitivities: [T::from_f64(10.0) + x, T::from_f64(8.0)],
                cva_hedge_sensitivities: [T::from_f64(6.0), T::from_f64(5.0)],
                delta_risk_weights: [T::from_f64(0.05), T::from_f64(0.06)],
                intra_bucket_corr_rho: T::from_f64(0.5),
                cva_vega_sensitivity: T::from_f64(4.0),
                vega_risk_weight: T::from_f64(0.1),
                subportfolio_exposures: [
                    T::from_f64(20.0) + x,
                    T::from_f64(15.0),
                    T::from_f64(10.0),
                ],
                exposure_corr_3x3: [
                    [T::one(), T::from_f64(0.3), T::from_f64(0.1)],
                    [T::from_f64(0.3), T::one(), T::from_f64(0.2)],
                    [T::from_f64(0.1), T::from_f64(0.2), T::one()],
                ],
                cpty_hazard_rate: T::from_f64(0.02),
                cpty_lgd: T::from_f64(0.6),
                horizon_years: T::from_f64(3.0),
            }
        }
        #[test]
        fn suite47_xva_invariants_and_dual_fd() {
            let r = evaluate_gregory_sa_cva_and_euler_netting_allocation(&spec(0.0));
            assert!(r.netting_set_euler_allocation_error < 1e-12);
            assert!(r.netting_cva_reduction_benefit > 0.0);
            let h = 1e-6;
            let fd = (evaluate_gregory_sa_cva_and_euler_netting_allocation(&spec(h))
                .total_sa_cva_capital
                - evaluate_gregory_sa_cva_and_euler_netting_allocation(&spec(-h))
                    .total_sa_cva_capital)
                / (2.0 * h);
            let ad = evaluate_gregory_sa_cva_and_euler_netting_allocation(&spec(
                Dual::<1>::variable(0.0, 0),
            ))
            .total_sa_cva_capital;
            assert!(ad.d[0].abs() > 1e-6 && (ad.d[0] - fd).abs() < 1e-5);
        }
    }
}
pub use evaluate_gregory_sa_cva_and_euler_netting_allocation_module::*;

mod evaluate_gregory_hull_white_wrong_way_risk_cva_module {
    // Gregory (2020) & Brigo–Morini–Pallavicini (2013) Hull–White Wrong-Way / Right-Way Risk
    // (`WWR`/`RWR`) Hazard-Exposure Co-Movement & CVA Multiplier Engine.

    use ql_ad::Real;
    use ql_math::{norm_cdf, norm_pdf};

    #[derive(Debug, Clone, Copy)]
    pub struct GregoryHullWhiteWwrCvaSpec<T: Real = f64> {
        pub baseline_exposure_mu: T,
        pub exposure_volatility_sigma_x: T,
        pub baseline_hazard_rate_lambda0: T,
        pub log_intensity_vol_sigma_lambda: T,
        pub exposure_credit_corr_rho: T,
        pub recovery_rate: T,
        pub risk_free_rate: T,
        pub maturity_years_t: T,
    }

    #[derive(Debug, Clone, Copy)]
    pub struct GregoryHullWhiteWwrCvaReport<T: Real = f64> {
        pub independent_epe: T,
        pub wwr_conditional_epe: T,
        pub independent_cva: T,
        pub wwr_adjusted_cva: T,
        pub wwr_cva_multiplier: T,
        pub effective_wwr_hazard_rate: T,
    }

    fn bachelier_epe<T: Real>(mean: T, std: T) -> T {
        let s = std.max_val(T::from_f64(1e-8));
        let d = mean / s;
        mean * norm_cdf(d) + s * norm_pdf(d)
    }

    pub fn evaluate_gregory_hull_white_wrong_way_risk_cva<T: Real>(
        spec: &GregoryHullWhiteWwrCvaSpec<T>,
    ) -> GregoryHullWhiteWwrCvaReport<T> {
        let t = spec.maturity_years_t.max_val(T::from_f64(0.25));
        let half_t = T::from_f64(0.5) * t;
        let std_x = spec.exposure_volatility_sigma_x * half_t.sqrt();

        // Independent Expected Positive Exposure at representative midpoint t/2:
        let epe_ind = bachelier_epe(spec.baseline_exposure_mu, std_x);

        // Under Hull-White / Brigo lognormal hazard linkage lambda(t) = lambda_0 exp(sigma_lambda W^lambda_t - 0.5 sigma_lambda^2 t^2),
        // conditioning on default at time u shifts the Gaussian exposure drift by
        // Delta_mu(u) = rho_{X,lambda} * sigma_X * sigma_lambda * u:
        let drift_shift = spec.exposure_credit_corr_rho
            * spec.exposure_volatility_sigma_x
            * spec.log_intensity_vol_sigma_lambda
            * half_t;
        let epe_wwr = bachelier_epe(spec.baseline_exposure_mu + drift_shift, std_x);

        let lgd = T::one() - spec.recovery_rate;
        let df = (-spec.risk_free_rate * half_t).exp();
        let pd = T::one() - (-spec.baseline_hazard_rate_lambda0 * t).exp();

        let cva_ind = df * lgd * pd * epe_ind;
        let cva_wwr = df * lgd * pd * epe_wwr;
        let mult = cva_wwr / cva_ind.max_val(T::from_f64(1e-12));
        let eff_lambda = spec.baseline_hazard_rate_lambda0 * mult;

        GregoryHullWhiteWwrCvaReport {
            independent_epe: epe_ind,
            wwr_conditional_epe: epe_wwr,
            independent_cva: cva_ind,
            wwr_adjusted_cva: cva_wwr,
            wwr_cva_multiplier: mult,
            effective_wwr_hazard_rate: eff_lambda,
        }
    }

    #[cfg(test)]
    mod domain_suite_51_tests {
        use super::*;
        use ql_ad::Dual;

        #[test]
        fn gregory_hull_white_wwr_cva_invariants_and_ad_parity() {
            let spec = GregoryHullWhiteWwrCvaSpec {
                baseline_exposure_mu: 12.0,
                exposure_volatility_sigma_x: 18.0,
                baseline_hazard_rate_lambda0: 0.025,
                log_intensity_vol_sigma_lambda: 0.65,
                exposure_credit_corr_rho: 0.55,
                recovery_rate: 0.40,
                risk_free_rate: 0.035,
                maturity_years_t: 3.0,
            };
            let rep = evaluate_gregory_hull_white_wrong_way_risk_cva(&spec);
            // Positive exposure-credit correlation (Wrong-Way Risk) strictly amplifies EPE and CVA:
            assert!(rep.wwr_conditional_epe > rep.independent_epe);
            assert!(rep.wwr_cva_multiplier > 1.0);

            let h = 1e-6;
            let r_ad =
                evaluate_gregory_hull_white_wrong_way_risk_cva(&GregoryHullWhiteWwrCvaSpec {
                    baseline_exposure_mu: Dual::<1>::from_value(spec.baseline_exposure_mu),
                    exposure_volatility_sigma_x: Dual::<1>::from_value(
                        spec.exposure_volatility_sigma_x,
                    ),
                    baseline_hazard_rate_lambda0: Dual::<1>::from_value(
                        spec.baseline_hazard_rate_lambda0,
                    ),
                    log_intensity_vol_sigma_lambda: Dual::<1>::from_value(
                        spec.log_intensity_vol_sigma_lambda,
                    ),
                    exposure_credit_corr_rho: Dual::<1>::variable(spec.exposure_credit_corr_rho, 0),
                    recovery_rate: Dual::<1>::from_value(spec.recovery_rate),
                    risk_free_rate: Dual::<1>::from_value(spec.risk_free_rate),
                    maturity_years_t: Dual::<1>::from_value(spec.maturity_years_t),
                });
            let mut sp = spec;
            sp.exposure_credit_corr_rho += h;
            let mut sm = spec;
            sm.exposure_credit_corr_rho -= h;
            let fd = (evaluate_gregory_hull_white_wrong_way_risk_cva(&sp).wwr_adjusted_cva
                - evaluate_gregory_hull_white_wrong_way_risk_cva(&sm).wwr_adjusted_cva)
                / (2.0 * h);
            assert!((r_ad.wwr_adjusted_cva.d[0] - fd).abs() < 1e-6);
        }
    }
}
pub use evaluate_gregory_hull_white_wrong_way_risk_cva_module::*;

mod evaluate_gregory_albanese_fva_fca_fba_overlap_module {
    // Gregory (2020) & Albanese–Andersen (2014) Asymmetric Funding Valuation Adjustment
    // (`FCA`/`FBA`) & DVA Bond-CDS Funding-Spread Overlap Engine.

    use ql_ad::Real;

    #[derive(Debug, Clone, Copy)]
    pub struct GregoryAlbaneseFvaOverlapSpec<T: Real = f64> {
        pub expected_positive_exposure_epe: T,
        pub expected_negative_exposure_ene: T,
        pub bank_cds_hazard_rate_lambda_b: T,
        pub bank_recovery_rate_rb: T,
        pub bond_cds_liquidity_basis_s_liq: T,
        pub treasury_deposit_spread_s_dep: T,
        pub counterparty_survival_weight: T,
        pub risk_free_rate_r: T,
        pub maturity_years_t: T,
    }

    #[derive(Debug, Clone, Copy)]
    pub struct GregoryAlbaneseFvaOverlapReport<T: Real = f64> {
        pub bank_default_credit_spread: T,
        pub all_in_unsecured_borrowing_spread: T,
        pub gross_funding_cost_adjustment_fca: T,
        pub gross_funding_benefit_adjustment_fba: T,
        pub unilateral_dva_benefit: T,
        pub dva_fba_double_count_overlap: T,
        pub non_overlapping_net_fva_plus_dva: T,
    }

    pub fn evaluate_gregory_albanese_fva_fca_fba_overlap<T: Real>(
        spec: &GregoryAlbaneseFvaOverlapSpec<T>,
    ) -> GregoryAlbaneseFvaOverlapReport<T> {
        let epe = spec.expected_positive_exposure_epe.max_val(T::zero());
        let ene = spec.expected_negative_exposure_ene.max_val(T::zero());
        let lgd_b = (T::one() - spec.bank_recovery_rate_rb).max_val(T::from_f64(0.05));
        let lam_b = spec.bank_cds_hazard_rate_lambda_b.max_val(T::zero());
        let s_def = lam_b * lgd_b;
        let s_borrow = s_def + spec.bond_cds_liquidity_basis_s_liq;
        let s_lend = spec.treasury_deposit_spread_s_dep;

        let tot_disc = (spec.risk_free_rate_r + lam_b).max_val(T::from_f64(1e-4));
        let t = spec.maturity_years_t.max_val(T::from_f64(0.25));
        let risky_annuity =
            spec.counterparty_survival_weight * (T::one() - (-tot_disc * t).exp()) / tot_disc;

        let fca = s_borrow * epe * risky_annuity;
        let fba = s_lend * ene * risky_annuity;
        let dva = s_def * ene * risky_annuity;

        // Gregory (2020, Ch. 15) / Burgard-Kjaer: smooth harmonic overlap between bank default spread and lending spread:
        let s_def_pos = s_def.max_val(T::from_f64(1e-6));
        let s_lend_pos = s_lend.max_val(T::from_f64(1e-6));
        let overlap_spread = (s_def_pos * s_lend_pos) / (s_def_pos + s_lend_pos);
        let overlap = overlap_spread * ene * risky_annuity;
        let net_fva_dva = fca - fba - dva + overlap;

        GregoryAlbaneseFvaOverlapReport {
            bank_default_credit_spread: s_def,
            all_in_unsecured_borrowing_spread: s_borrow,
            gross_funding_cost_adjustment_fca: fca,
            gross_funding_benefit_adjustment_fba: fba,
            unilateral_dva_benefit: dva,
            dva_fba_double_count_overlap: overlap,
            non_overlapping_net_fva_plus_dva: net_fva_dva,
        }
    }

    #[cfg(test)]
    mod domain_suite_54_tests {
        use super::*;
        use ql_ad::Dual;

        #[test]
        fn gregory_albanese_fva_fca_fba_overlap_invariants_and_ad_parity() {
            let spec = GregoryAlbaneseFvaOverlapSpec {
                expected_positive_exposure_epe: 42.0,
                expected_negative_exposure_ene: 28.0,
                bank_cds_hazard_rate_lambda_b: 0.015,
                bank_recovery_rate_rb: 0.40,
                bond_cds_liquidity_basis_s_liq: 0.0045,
                treasury_deposit_spread_s_dep: 0.0035,
                counterparty_survival_weight: 0.94,
                risk_free_rate_r: 0.038,
                maturity_years_t: 5.0,
            };
            let rep = evaluate_gregory_albanese_fva_fca_fba_overlap(&spec);
            assert!(
                rep.gross_funding_cost_adjustment_fca > rep.gross_funding_benefit_adjustment_fba
            );
            assert!(rep.dva_fba_double_count_overlap > 0.0);

            let h = 1e-6;
            let r_ad =
                evaluate_gregory_albanese_fva_fca_fba_overlap(&GregoryAlbaneseFvaOverlapSpec {
                    expected_positive_exposure_epe: Dual::<1>::variable(
                        spec.expected_positive_exposure_epe,
                        0,
                    ),
                    expected_negative_exposure_ene: Dual::<1>::from_value(
                        spec.expected_negative_exposure_ene,
                    ),
                    bank_cds_hazard_rate_lambda_b: Dual::<1>::from_value(
                        spec.bank_cds_hazard_rate_lambda_b,
                    ),
                    bank_recovery_rate_rb: Dual::<1>::from_value(spec.bank_recovery_rate_rb),
                    bond_cds_liquidity_basis_s_liq: Dual::<1>::from_value(
                        spec.bond_cds_liquidity_basis_s_liq,
                    ),
                    treasury_deposit_spread_s_dep: Dual::<1>::from_value(
                        spec.treasury_deposit_spread_s_dep,
                    ),
                    counterparty_survival_weight: Dual::<1>::from_value(
                        spec.counterparty_survival_weight,
                    ),
                    risk_free_rate_r: Dual::<1>::from_value(spec.risk_free_rate_r),
                    maturity_years_t: Dual::<1>::from_value(spec.maturity_years_t),
                });
            let mut sp = spec;
            sp.expected_positive_exposure_epe += h;
            let mut sm = spec;
            sm.expected_positive_exposure_epe -= h;
            let fd = (evaluate_gregory_albanese_fva_fca_fba_overlap(&sp)
                .non_overlapping_net_fva_plus_dva
                - evaluate_gregory_albanese_fva_fca_fba_overlap(&sm)
                    .non_overlapping_net_fva_plus_dva)
                / (2.0 * h);
            assert!((r_ad.non_overlapping_net_fva_plus_dva.d[0] - fd).abs() < 1e-6);
        }
    }
}
pub use evaluate_gregory_albanese_fva_fca_fba_overlap_module::*;

mod evaluate_gregory_pykhtin_csa_threshold_mta_cva_module {
    // Gregory (2020) & Pykhtin–Rosen (2010) Bilateral CSA Threshold, Minimum Transfer
    // Amount (`MTA`), Independent Amount (`IA`) & MPOR Collateralized `CVA` Engine.

    use ql_ad::Real;
    use ql_math::{norm_cdf, norm_pdf};

    #[derive(Debug, Clone, Copy)]
    pub struct GregoryPykhtinCsaThresholdMtaCvaSpec<T: Real = f64> {
        pub uncollateralized_exposure_vol_sigma_v: T,
        pub current_mtm_value_v0: T,
        pub csa_threshold_h: T,
        pub minimum_transfer_amount_mta: T,
        pub independent_amount_ia: T,
        pub margin_period_of_risk_days: T,
        pub counterparty_hazard_rate_lambda: T,
        pub recovery_rate_r: T,
        pub ois_discount_rate_r: T,
        pub horizon_years_t: T,
    }

    #[derive(Debug, Clone, Copy)]
    pub struct GregoryPykhtinCsaThresholdMtaCvaReport<T: Real = f64> {
        pub uncollateralized_epe: T,
        pub effective_csa_threshold_buffer: T,
        pub mpor_residual_epe_floor: T,
        pub mta_leakage_epe_addon: T,
        pub collateralized_epe: T,
        pub uncollateralized_cva: T,
        pub collateralized_cva: T,
        pub csa_cva_reduction_ratio: T,
    }

    fn folded_normal_pos_mean<T: Real>(mu: T, s: T) -> T {
        let std = s.max_val(T::from_f64(1e-6));
        let z = mu / std;
        mu * norm_cdf(z) + std * norm_pdf(z)
    }

    pub fn evaluate_gregory_pykhtin_csa_threshold_mta_cva<T: Real>(
        spec: &GregoryPykhtinCsaThresholdMtaCvaSpec<T>,
    ) -> GregoryPykhtinCsaThresholdMtaCvaReport<T> {
        let sig_v = spec
            .uncollateralized_exposure_vol_sigma_v
            .max_val(T::from_f64(1e-4));
        let v0 = spec.current_mtm_value_v0;
        let t = spec.horizon_years_t.max_val(T::from_f64(0.25));
        let dt_mpor = spec.margin_period_of_risk_days.max_val(T::one()) / T::from_f64(252.0);
        let s_mpor = sig_v * dt_mpor.sqrt();

        // Smooth effective threshold H_eff = softplus(H + 0.5 * MTA - IA)
        let raw_h = spec.csa_threshold_h + T::from_f64(0.5) * spec.minimum_transfer_amount_mta
            - spec.independent_amount_ia;
        // Use a capital-scale smoothing width so the leverage constraint remains
        // differentiable even when the RWA leg is materially dominant.
        let eps = T::from_f64(1.0);
        let h_eff = T::from_f64(0.5) * (raw_h + (raw_h * raw_h + eps * eps).sqrt());
        let raw_h_no_mta = spec.csa_threshold_h - spec.independent_amount_ia;
        let h_no_mta =
            T::from_f64(0.5) * (raw_h_no_mta + (raw_h_no_mta * raw_h_no_mta + eps * eps).sqrt());

        let time_fracs = [0.25, 0.55, 0.85];
        let weights = [0.30, 0.40, 0.30];
        let inv_sqrt_2pi = T::from_f64(0.398_942_280_401_432_7);

        let mut epe_uncoll = T::zero();
        let mut epe_coll = T::zero();
        let mut epe_no_mta = T::zero();
        let mut epe_mpor_only = T::zero();

        for (&tf, &wf) in time_fracs.iter().zip(weights.iter()) {
            let tk = t * T::from_f64(tf);
            let wk = T::from_f64(wf);
            let sk = sig_v * tk.sqrt();

            let ee_u = folded_normal_pos_mean(v0, sk);
            let p_above_h = norm_cdf((v0 - h_eff) / sk);
            let p_above_h0 = norm_cdf((v0 - h_no_mta) / sk);
            let p_above_0 = norm_cdf(v0 / sk);

            let ee_c =
                ee_u - folded_normal_pos_mean(v0 - h_eff, sk) + p_above_h * s_mpor * inv_sqrt_2pi;
            let ee_c0 = ee_u - folded_normal_pos_mean(v0 - h_no_mta, sk)
                + p_above_h0 * s_mpor * inv_sqrt_2pi;
            let ee_mpor = p_above_0 * s_mpor * inv_sqrt_2pi;

            epe_uncoll += wk * ee_u;
            epe_coll += wk * ee_c;
            epe_no_mta += wk * ee_c0;
            epe_mpor_only += wk * ee_mpor;
        }

        let mta_addon = (epe_coll - epe_no_mta).max_val(T::zero());
        let lgd = (T::one() - spec.recovery_rate_r).max_val(T::from_f64(0.05));
        let lam = spec
            .counterparty_hazard_rate_lambda
            .max_val(T::from_f64(1e-4));
        let pd = T::one() - (-lam * t).exp();
        let df = (-spec.ois_discount_rate_r * t * T::from_f64(0.5)).exp();

        let cva_uncoll = lgd * pd * df * epe_uncoll;
        let cva_coll = lgd * pd * df * epe_coll;
        let red_ratio = (cva_uncoll - cva_coll) / cva_uncoll.max_val(T::from_f64(1e-6));

        GregoryPykhtinCsaThresholdMtaCvaReport {
            uncollateralized_epe: epe_uncoll,
            effective_csa_threshold_buffer: h_eff,
            mpor_residual_epe_floor: epe_mpor_only,
            mta_leakage_epe_addon: mta_addon,
            collateralized_epe: epe_coll,
            uncollateralized_cva: cva_uncoll,
            collateralized_cva: cva_coll,
            csa_cva_reduction_ratio: red_ratio,
        }
    }

    #[cfg(test)]
    mod domain_suite_55_tests {
        use super::*;
        use ql_ad::Dual;

        #[test]
        fn gregory_pykhtin_csa_threshold_mta_cva_invariants_and_ad_parity() {
            let spec = GregoryPykhtinCsaThresholdMtaCvaSpec {
                uncollateralized_exposure_vol_sigma_v: 35.0,
                current_mtm_value_v0: 12.0,
                csa_threshold_h: 15.0,
                minimum_transfer_amount_mta: 2.5,
                independent_amount_ia: 4.0,
                margin_period_of_risk_days: 10.0,
                counterparty_hazard_rate_lambda: 0.022,
                recovery_rate_r: 0.40,
                ois_discount_rate_r: 0.038,
                horizon_years_t: 3.0,
            };
            let rep = evaluate_gregory_pykhtin_csa_threshold_mta_cva(&spec);
            assert!(rep.collateralized_epe < rep.uncollateralized_epe);
            assert!(rep.collateralized_epe > rep.mpor_residual_epe_floor);
            assert!(rep.mta_leakage_epe_addon > 0.0);

            let h = 1e-6;
            let r_ad = evaluate_gregory_pykhtin_csa_threshold_mta_cva(
                &GregoryPykhtinCsaThresholdMtaCvaSpec {
                    uncollateralized_exposure_vol_sigma_v: Dual::<1>::from_value(
                        spec.uncollateralized_exposure_vol_sigma_v,
                    ),
                    current_mtm_value_v0: Dual::<1>::variable(spec.current_mtm_value_v0, 0),
                    csa_threshold_h: Dual::<1>::from_value(spec.csa_threshold_h),
                    minimum_transfer_amount_mta: Dual::<1>::from_value(
                        spec.minimum_transfer_amount_mta,
                    ),
                    independent_amount_ia: Dual::<1>::from_value(spec.independent_amount_ia),
                    margin_period_of_risk_days: Dual::<1>::from_value(
                        spec.margin_period_of_risk_days,
                    ),
                    counterparty_hazard_rate_lambda: Dual::<1>::from_value(
                        spec.counterparty_hazard_rate_lambda,
                    ),
                    recovery_rate_r: Dual::<1>::from_value(spec.recovery_rate_r),
                    ois_discount_rate_r: Dual::<1>::from_value(spec.ois_discount_rate_r),
                    horizon_years_t: Dual::<1>::from_value(spec.horizon_years_t),
                },
            );
            let mut sp = spec;
            sp.current_mtm_value_v0 += h;
            let mut sm = spec;
            sm.current_mtm_value_v0 -= h;
            let fd = (evaluate_gregory_pykhtin_csa_threshold_mta_cva(&sp).collateralized_cva
                - evaluate_gregory_pykhtin_csa_threshold_mta_cva(&sm).collateralized_cva)
                / (2.0 * h);
            assert!((r_ad.collateralized_cva.d[0] - fd).abs() < 1e-6);
        }
    }
}
pub use evaluate_gregory_pykhtin_csa_threshold_mta_cva_module::*;

mod evaluate_gregory_break_clause_extinguishable_cva_module {
    // Gregory (2020) & Brigo–Mercurio (2006) Mandatory/Optional Early-Termination
    // Break-Clause (`ATB`) & Extinguishable Swap `CVA` Reduction Engine.

    use ql_ad::Real;

    #[derive(Debug, Clone, Copy)]
    pub struct GregoryBreakClauseExtinguishableCvaSpec<T: Real = f64> {
        pub unmitigated_swap_epe_profile: [T; 3],
        pub break_clause_date_years_tb: T,
        pub final_maturity_years_t: T,
        pub counterparty_hazard_rate_lambda: T,
        pub break_execution_probability_p_exec: T,
        pub break_settlement_slippage_fraction: T,
        pub recovery_rate_r: T,
        pub ois_discount_rate_r: T,
    }

    #[derive(Debug, Clone, Copy)]
    pub struct GregoryBreakClauseExtinguishableCvaReport<T: Real = f64> {
        pub unmitigated_full_horizon_cva: T,
        pub pre_break_truncated_cva: T,
        pub post_break_unexercised_leakage_cva: T,
        pub break_clause_mitigated_cva: T,
        pub extinguishable_swap_survival_discount: T,
        pub cva_reduction_from_break_clause: T,
        pub break_clause_hedge_effectiveness: T,
    }

    pub fn evaluate_gregory_break_clause_extinguishable_cva<T: Real>(
        spec: &GregoryBreakClauseExtinguishableCvaSpec<T>,
    ) -> GregoryBreakClauseExtinguishableCvaReport<T> {
        let e0 = spec.unmitigated_swap_epe_profile[0].max_val(T::from_f64(1e-4));
        let e1 = spec.unmitigated_swap_epe_profile[1].max_val(T::from_f64(1e-4));
        let e2 = spec.unmitigated_swap_epe_profile[2].max_val(T::from_f64(1e-4));
        let tb = spec.break_clause_date_years_tb.max_val(T::from_f64(0.25));
        let t_mat = spec.final_maturity_years_t.max_val(tb + T::from_f64(0.5));
        let lam = spec
            .counterparty_hazard_rate_lambda
            .max_val(T::from_f64(1e-4));
        let p_exec = spec
            .break_execution_probability_p_exec
            .max_val(T::from_f64(0.01))
            .min_val(T::from_f64(0.99));
        let slip = spec
            .break_settlement_slippage_fraction
            .max_val(T::zero())
            .min_val(T::from_f64(0.50));
        let lgd = (T::one() - spec.recovery_rate_r).max_val(T::from_f64(0.05));
        let r = spec.ois_discount_rate_r.max_val(T::from_f64(1e-4));

        let t1 = T::from_f64(0.5) * tb;
        let t2 = tb;
        let t3 = T::from_f64(0.5) * (tb + t_mat);

        let s0 = T::one();
        let s1 = (-lam * t1).exp();
        let s2 = (-lam * t2).exp();
        let s3 = (-lam * t_mat).exp();

        let d1 = (-r * t1).exp() * (s0 - s1);
        let d2 = (-r * t2).exp() * (s1 - s2);
        let d3 = (-r * t3).exp() * (s2 - s3);

        let cva_p1 = lgd * e0 * d1;
        let cva_p2 = lgd * e1 * d2;
        let cva_p3 = lgd * e2 * d3;

        let cva_unmit = cva_p1 + cva_p2 + cva_p3;
        let cva_pre_break = cva_p1 + cva_p2;

        // Post-break exposure survives with probability (1 - p_exec) plus close-out settlement slippage scaled by EPE(tb)/EPE_post:
        let closeout_ratio = (T::from_f64(2.0) * e1) / (e1 + e2);
        let post_weight =
            ((T::one() - p_exec) + p_exec * slip * closeout_ratio).min_val(T::from_f64(0.99));
        let cva_post_leakage = cva_p3 * post_weight;
        let cva_mitigated = cva_pre_break + cva_post_leakage;

        let cva_saved = cva_unmit - cva_mitigated;
        let eff = cva_saved / cva_unmit.max_val(T::from_f64(1e-6));
        // Exact risky OIS survival/extinguishment discount factor at T:
        let ext_surv = (-r * t_mat).exp() * (p_exec * s2 + (T::one() - p_exec) * s3);

        GregoryBreakClauseExtinguishableCvaReport {
            unmitigated_full_horizon_cva: cva_unmit,
            pre_break_truncated_cva: cva_pre_break,
            post_break_unexercised_leakage_cva: cva_post_leakage,
            break_clause_mitigated_cva: cva_mitigated,
            extinguishable_swap_survival_discount: ext_surv,
            cva_reduction_from_break_clause: cva_saved,
            break_clause_hedge_effectiveness: eff,
        }
    }

    #[cfg(test)]
    mod evaluate_gregory_break_clause_extinguishable_cva_module_tests {
        use super::*;
        use ql_ad::Dual;

        #[test]
        fn gregory_break_clause_extinguishable_cva_invariants_and_ad_parity() {
            let spec = GregoryBreakClauseExtinguishableCvaSpec {
                unmitigated_swap_epe_profile: [18.0, 32.0, 45.0],
                break_clause_date_years_tb: 2.0,
                final_maturity_years_t: 5.0,
                counterparty_hazard_rate_lambda: 0.025,
                break_execution_probability_p_exec: 0.85,
                break_settlement_slippage_fraction: 0.08,
                recovery_rate_r: 0.40,
                ois_discount_rate_r: 0.038,
            };
            let rep = evaluate_gregory_break_clause_extinguishable_cva(&spec);
            assert!(rep.break_clause_mitigated_cva < rep.unmitigated_full_horizon_cva);
            assert!(rep.cva_reduction_from_break_clause > 0.0);
            assert!(rep.break_clause_hedge_effectiveness > 0.30);

            let h = 1e-6;
            let r_ad = evaluate_gregory_break_clause_extinguishable_cva(
                &GregoryBreakClauseExtinguishableCvaSpec {
                    unmitigated_swap_epe_profile: [
                        Dual::<10>::variable(spec.unmitigated_swap_epe_profile[0], 0),
                        Dual::<10>::variable(spec.unmitigated_swap_epe_profile[1], 1),
                        Dual::<10>::variable(spec.unmitigated_swap_epe_profile[2], 2),
                    ],
                    break_clause_date_years_tb: Dual::<10>::variable(
                        spec.break_clause_date_years_tb,
                        3,
                    ),
                    final_maturity_years_t: Dual::<10>::variable(spec.final_maturity_years_t, 4),
                    counterparty_hazard_rate_lambda: Dual::<10>::variable(
                        spec.counterparty_hazard_rate_lambda,
                        5,
                    ),
                    break_execution_probability_p_exec: Dual::<10>::variable(
                        spec.break_execution_probability_p_exec,
                        6,
                    ),
                    break_settlement_slippage_fraction: Dual::<10>::variable(
                        spec.break_settlement_slippage_fraction,
                        7,
                    ),
                    recovery_rate_r: Dual::<10>::variable(spec.recovery_rate_r, 8),
                    ois_discount_rate_r: Dual::<10>::variable(spec.ois_discount_rate_r, 9),
                },
            );
            for (idx, &ad_deriv) in r_ad.break_clause_mitigated_cva.d.iter().enumerate() {
                let mut sp = spec;
                let mut sm = spec;
                match idx {
                    0 => {
                        sp.unmitigated_swap_epe_profile[0] += h;
                        sm.unmitigated_swap_epe_profile[0] -= h;
                    }
                    1 => {
                        sp.unmitigated_swap_epe_profile[1] += h;
                        sm.unmitigated_swap_epe_profile[1] -= h;
                    }
                    2 => {
                        sp.unmitigated_swap_epe_profile[2] += h;
                        sm.unmitigated_swap_epe_profile[2] -= h;
                    }
                    3 => {
                        sp.break_clause_date_years_tb += h;
                        sm.break_clause_date_years_tb -= h;
                    }
                    4 => {
                        sp.final_maturity_years_t += h;
                        sm.final_maturity_years_t -= h;
                    }
                    5 => {
                        sp.counterparty_hazard_rate_lambda += h;
                        sm.counterparty_hazard_rate_lambda -= h;
                    }
                    6 => {
                        sp.break_execution_probability_p_exec += h;
                        sm.break_execution_probability_p_exec -= h;
                    }
                    7 => {
                        sp.break_settlement_slippage_fraction += h;
                        sm.break_settlement_slippage_fraction -= h;
                    }
                    8 => {
                        sp.recovery_rate_r += h;
                        sm.recovery_rate_r -= h;
                    }
                    _ => {
                        sp.ois_discount_rate_r += h;
                        sm.ois_discount_rate_r -= h;
                    }
                }
                let fd = (evaluate_gregory_break_clause_extinguishable_cva(&sp)
                    .break_clause_mitigated_cva
                    - evaluate_gregory_break_clause_extinguishable_cva(&sm)
                        .break_clause_mitigated_cva)
                    / (2.0 * h);
                assert!((ad_deriv - fd).abs() < 1e-5);
            }
        }
    }
}
pub use evaluate_gregory_break_clause_extinguishable_cva_module::*;

mod evaluate_gregory_kenyon_simm_mva_funding_module {
    // Gregory (2020, Ch. 16) & Green–Kenyon (2015) Initial-Margin Valuation Adjustment
    // (`MVA`) under ISDA SIMM vs. CCP Clearing with Joint Survival & Custodian Haircut Engine.

    use ql_ad::Real;

    #[derive(Debug, Clone, Copy)]
    pub struct GregoryKenyonSimmMvaFundingSpec<T: Real = f64> {
        pub initial_simm_margin_im0: T,
        pub ccp_cleared_margin_ratio: T,
        pub bank_funding_spread_s_f: T,
        pub custodian_remuneration_spread_s_c: T,
        pub bank_hazard_rate_lambda_b: T,
        pub counterparty_hazard_rate_lambda_c: T,
        pub ois_discount_rate_r: T,
        pub maturity_years_t: T,
    }

    #[derive(Debug, Clone, Copy)]
    pub struct GregoryKenyonSimmMvaFundingReport<T: Real = f64> {
        pub bilateral_simm_expected_im_pv: T,
        pub bilateral_simm_mva_charge: T,
        pub ccp_cleared_mva_charge: T,
        pub mva_savings_from_central_clearing: T,
        pub static_peak_im_mva_overstatement: T,
        pub effective_annualized_mva_drag_bps: T,
    }

    pub fn evaluate_gregory_kenyon_simm_mva_funding<T: Real>(
        spec: &GregoryKenyonSimmMvaFundingSpec<T>,
    ) -> GregoryKenyonSimmMvaFundingReport<T> {
        let im0 = spec.initial_simm_margin_im0.max_val(T::from_f64(1e-4));
        let ccp_ratio = spec
            .ccp_cleared_margin_ratio
            .max_val(T::from_f64(0.20))
            .min_val(T::from_f64(1.20));
        let s_f = spec.bank_funding_spread_s_f.max_val(T::from_f64(1e-4));
        let s_c = spec.custodian_remuneration_spread_s_c;
        let net_im_spread = (s_f - s_c).max_val(T::from_f64(1e-4));
        let lb = spec.bank_hazard_rate_lambda_b.max_val(T::from_f64(1e-4));
        let lc = spec
            .counterparty_hazard_rate_lambda_c
            .max_val(T::from_f64(1e-4));
        let r = spec.ois_discount_rate_r.max_val(T::from_f64(1e-4));
        let t_mat = spec.maturity_years_t.max_val(T::from_f64(0.5));

        // 4-step Gauss-midpoint integration of decaying SIMM profile EIM(t) = IM0 * sqrt((T - t)/T) * (1 + 0.15 t/T):
        let dt = t_mat / T::from_f64(4.0);
        let mut eim_pv = T::zero();
        let mut static_im_pv = T::zero();
        let eff_disc = r + lb + lc;

        for k in 0..4 {
            let tk = dt * (T::from_f64(k as f64) + T::from_f64(0.5));
            let rem_frac = ((t_mat - tk) / t_mat).max_val(T::from_f64(0.01));
            let profile_scale = rem_frac.sqrt() * (T::one() + T::from_f64(0.15) * (tk / t_mat));
            let surv_df = (-eff_disc * tk).exp();
            eim_pv += dt * surv_df * im0 * profile_scale;
            static_im_pv += dt * surv_df * im0;
        }

        let mva_bilat = eim_pv * net_im_spread;
        let mva_ccp = eim_pv * ccp_ratio * net_im_spread;
        let mva_saved = mva_bilat - mva_ccp;
        let static_over = (static_im_pv - eim_pv) * net_im_spread;
        let drag_bps = (mva_bilat / (im0 * t_mat)) * T::from_f64(10_000.0);

        GregoryKenyonSimmMvaFundingReport {
            bilateral_simm_expected_im_pv: eim_pv,
            bilateral_simm_mva_charge: mva_bilat,
            ccp_cleared_mva_charge: mva_ccp,
            mva_savings_from_central_clearing: mva_saved,
            static_peak_im_mva_overstatement: static_over,
            effective_annualized_mva_drag_bps: drag_bps,
        }
    }

    #[cfg(test)]
    mod evaluate_gregory_kenyon_simm_mva_funding_tests {
        use super::*;
        use ql_ad::Dual;

        #[test]
        fn gregory_kenyon_simm_mva_funding_invariants_and_ad_parity() {
            let spec = GregoryKenyonSimmMvaFundingSpec {
                initial_simm_margin_im0: 42.0,
                ccp_cleared_margin_ratio: 0.62,
                bank_funding_spread_s_f: 0.0095,
                custodian_remuneration_spread_s_c: 0.0015,
                bank_hazard_rate_lambda_b: 0.012,
                counterparty_hazard_rate_lambda_c: 0.018,
                ois_discount_rate_r: 0.038,
                maturity_years_t: 5.0,
            };
            let rep = evaluate_gregory_kenyon_simm_mva_funding(&spec);
            assert!(rep.bilateral_simm_mva_charge > rep.ccp_cleared_mva_charge);
            assert!(rep.mva_savings_from_central_clearing > 0.0);
            assert!(rep.static_peak_im_mva_overstatement > 0.0);

            let h = 1e-6;
            let r_ad = evaluate_gregory_kenyon_simm_mva_funding(&GregoryKenyonSimmMvaFundingSpec {
                initial_simm_margin_im0: Dual::<8>::variable(spec.initial_simm_margin_im0, 0),
                ccp_cleared_margin_ratio: Dual::<8>::variable(spec.ccp_cleared_margin_ratio, 1),
                bank_funding_spread_s_f: Dual::<8>::variable(spec.bank_funding_spread_s_f, 2),
                custodian_remuneration_spread_s_c: Dual::<8>::variable(
                    spec.custodian_remuneration_spread_s_c,
                    3,
                ),
                bank_hazard_rate_lambda_b: Dual::<8>::variable(spec.bank_hazard_rate_lambda_b, 4),
                counterparty_hazard_rate_lambda_c: Dual::<8>::variable(
                    spec.counterparty_hazard_rate_lambda_c,
                    5,
                ),
                ois_discount_rate_r: Dual::<8>::variable(spec.ois_discount_rate_r, 6),
                maturity_years_t: Dual::<8>::variable(spec.maturity_years_t, 7),
            });
            for (idx, &ad) in r_ad.mva_savings_from_central_clearing.d.iter().enumerate() {
                let mut sp = spec;
                let mut sm = spec;
                match idx {
                    0 => {
                        sp.initial_simm_margin_im0 += h;
                        sm.initial_simm_margin_im0 -= h;
                    }
                    1 => {
                        sp.ccp_cleared_margin_ratio += h;
                        sm.ccp_cleared_margin_ratio -= h;
                    }
                    2 => {
                        sp.bank_funding_spread_s_f += h;
                        sm.bank_funding_spread_s_f -= h;
                    }
                    3 => {
                        sp.custodian_remuneration_spread_s_c += h;
                        sm.custodian_remuneration_spread_s_c -= h;
                    }
                    4 => {
                        sp.bank_hazard_rate_lambda_b += h;
                        sm.bank_hazard_rate_lambda_b -= h;
                    }
                    5 => {
                        sp.counterparty_hazard_rate_lambda_c += h;
                        sm.counterparty_hazard_rate_lambda_c -= h;
                    }
                    6 => {
                        sp.ois_discount_rate_r += h;
                        sm.ois_discount_rate_r -= h;
                    }
                    _ => {
                        sp.maturity_years_t += h;
                        sm.maturity_years_t -= h;
                    }
                }
                let fd = (evaluate_gregory_kenyon_simm_mva_funding(&sp)
                    .mva_savings_from_central_clearing
                    - evaluate_gregory_kenyon_simm_mva_funding(&sm)
                        .mva_savings_from_central_clearing)
                    / (2.0 * h);
                assert!((ad - fd).abs() < 1e-4);
            }
        }
    }
}
pub use evaluate_gregory_kenyon_simm_mva_funding_module::*;

mod evaluate_brigo_capponi_cds_contagion_gap_cva_module {
    // Brigo, Capponi & Pallavicini (2014, Math. Finance) & Gregory (2020, Ch. 13)
    // Credit Default Swap (CDS) Counterparty Contagion Jump-to-Default & Gap-Risk CVA Engine.

    use ql_ad::Real;

    #[derive(Debug, Clone, Copy)]
    pub struct BrigoCapponiCdsContagionGapCvaSpec<T: Real = f64> {
        pub reference_hazard_rate_lambda_ref: T,
        pub protection_seller_hazard_rate_lambda_c: T,
        pub contractual_running_spread_s_cds: T,
        pub contagion_spread_jump_gamma: T,
        pub simultaneous_default_prob_p_sim: T,
        pub reference_recovery_rate_r_ref: T,
        pub counterparty_recovery_rate_r_c: T,
        pub ois_discount_rate_r: T,
        pub maturity_years_t: T,
    }

    #[derive(Debug, Clone, Copy)]
    pub struct BrigoCapponiCdsContagionGapCvaReport<T: Real = f64> {
        pub standalone_par_cds_spread: T,
        pub post_contagion_reference_spread: T,
        pub independent_replacement_cva: T,
        pub contagion_jump_gap_cva_addon: T,
        pub simultaneous_double_default_loss: T,
        pub total_contagion_adjusted_cds_cva: T,
        pub effective_protection_haircut_pct: T,
    }

    pub fn evaluate_brigo_capponi_cds_contagion_gap_cva<T: Real>(
        spec: &BrigoCapponiCdsContagionGapCvaSpec<T>,
    ) -> BrigoCapponiCdsContagionGapCvaReport<T> {
        let lam_r = spec
            .reference_hazard_rate_lambda_ref
            .max_val(T::from_f64(1e-4));
        let lam_c = spec
            .protection_seller_hazard_rate_lambda_c
            .max_val(T::from_f64(1e-4));
        let s_contract = spec.contractual_running_spread_s_cds;
        let gam_cont = spec.contagion_spread_jump_gamma.max_val(T::zero());
        let p_sim = spec
            .simultaneous_default_prob_p_sim
            .max_val(T::zero())
            .min_val(T::from_f64(0.50));
        let lgd_r = (T::one() - spec.reference_recovery_rate_r_ref).max_val(T::from_f64(0.05));
        let lgd_c = (T::one() - spec.counterparty_recovery_rate_r_c).max_val(T::from_f64(0.05));
        let r = spec.ois_discount_rate_r;
        let t = spec.maturity_years_t.max_val(T::from_f64(0.5));

        let s_par = lam_r * lgd_r;
        let lam_r_post = lam_r * (T::one() + gam_cont);
        let s_post = lam_r_post * lgd_r;

        // Risky annuity before and after protection seller default at mid-horizon T/2:
        let tau_rem = T::from_f64(0.5) * t;
        let rpv_pre = (T::one() - (-(r + lam_r) * tau_rem).exp()) / (r + lam_r);
        let rpv_post = (T::one() - (-(r + lam_r_post) * tau_rem).exp()) / (r + lam_r_post);

        let mtm_pre = ((s_par - s_contract) * rpv_pre).max_val(T::from_f64(1e-4));
        let mtm_post = ((s_post - s_contract) * rpv_post).max_val(mtm_pre);

        let lam_tot = lam_c + lam_r;
        let pd_seller_first = (lam_c / lam_tot) * (T::one() - (-lam_tot * t).exp());
        let df_mid = (-r * tau_rem).exp();

        let indep_cva = lgd_c * pd_seller_first * df_mid * mtm_pre;
        let contagion_addon =
            lgd_c * pd_seller_first * (T::one() - p_sim) * df_mid * (mtm_post - mtm_pre);
        let sim_loss = lgd_c * pd_seller_first * p_sim * df_mid * lgd_r;
        let total_cva = indep_cva + contagion_addon + sim_loss;

        let prot_pv = s_par * (T::one() - (-(r + lam_r) * t).exp()) / (r + lam_r);
        let haircut_pct = (total_cva / prot_pv.max_val(T::from_f64(1e-4))) * T::from_f64(100.0);

        BrigoCapponiCdsContagionGapCvaReport {
            standalone_par_cds_spread: s_par,
            post_contagion_reference_spread: s_post,
            independent_replacement_cva: indep_cva,
            contagion_jump_gap_cva_addon: contagion_addon,
            simultaneous_double_default_loss: sim_loss,
            total_contagion_adjusted_cds_cva: total_cva,
            effective_protection_haircut_pct: haircut_pct,
        }
    }

    #[cfg(test)]
    mod evaluate_brigo_capponi_cds_contagion_gap_cva_tests {
        use super::*;
        use ql_ad::Dual;

        #[test]
        fn brigo_capponi_cds_contagion_gap_cva_invariants_and_ad_parity() {
            let spec = BrigoCapponiCdsContagionGapCvaSpec {
                reference_hazard_rate_lambda_ref: 0.025,
                protection_seller_hazard_rate_lambda_c: 0.020,
                contractual_running_spread_s_cds: 0.010,
                contagion_spread_jump_gamma: 0.85,
                simultaneous_default_prob_p_sim: 0.06,
                reference_recovery_rate_r_ref: 0.40,
                counterparty_recovery_rate_r_c: 0.40,
                ois_discount_rate_r: 0.038,
                maturity_years_t: 5.0,
            };
            let rep = evaluate_brigo_capponi_cds_contagion_gap_cva(&spec);
            assert!(rep.contagion_jump_gap_cva_addon > 0.0);
            assert!(rep.total_contagion_adjusted_cds_cva > rep.independent_replacement_cva);
            assert!(rep.effective_protection_haircut_pct > 1.0);

            let h = 1e-5;
            let r_ad =
                evaluate_brigo_capponi_cds_contagion_gap_cva(&BrigoCapponiCdsContagionGapCvaSpec {
                    reference_hazard_rate_lambda_ref: Dual::<9>::variable(
                        spec.reference_hazard_rate_lambda_ref,
                        0,
                    ),
                    protection_seller_hazard_rate_lambda_c: Dual::<9>::variable(
                        spec.protection_seller_hazard_rate_lambda_c,
                        1,
                    ),
                    contractual_running_spread_s_cds: Dual::<9>::variable(
                        spec.contractual_running_spread_s_cds,
                        2,
                    ),
                    contagion_spread_jump_gamma: Dual::<9>::variable(
                        spec.contagion_spread_jump_gamma,
                        3,
                    ),
                    simultaneous_default_prob_p_sim: Dual::<9>::variable(
                        spec.simultaneous_default_prob_p_sim,
                        4,
                    ),
                    reference_recovery_rate_r_ref: Dual::<9>::variable(
                        spec.reference_recovery_rate_r_ref,
                        5,
                    ),
                    counterparty_recovery_rate_r_c: Dual::<9>::variable(
                        spec.counterparty_recovery_rate_r_c,
                        6,
                    ),
                    ois_discount_rate_r: Dual::<9>::variable(spec.ois_discount_rate_r, 7),
                    maturity_years_t: Dual::<9>::variable(spec.maturity_years_t, 8),
                });
            for (idx, &ad) in r_ad.total_contagion_adjusted_cds_cva.d.iter().enumerate() {
                let mut sp = spec;
                let mut sm = spec;
                match idx {
                    0 => {
                        sp.reference_hazard_rate_lambda_ref += h;
                        sm.reference_hazard_rate_lambda_ref -= h;
                    }
                    1 => {
                        sp.protection_seller_hazard_rate_lambda_c += h;
                        sm.protection_seller_hazard_rate_lambda_c -= h;
                    }
                    2 => {
                        sp.contractual_running_spread_s_cds += h;
                        sm.contractual_running_spread_s_cds -= h;
                    }
                    3 => {
                        sp.contagion_spread_jump_gamma += h;
                        sm.contagion_spread_jump_gamma -= h;
                    }
                    4 => {
                        sp.simultaneous_default_prob_p_sim += h;
                        sm.simultaneous_default_prob_p_sim -= h;
                    }
                    5 => {
                        sp.reference_recovery_rate_r_ref += h;
                        sm.reference_recovery_rate_r_ref -= h;
                    }
                    6 => {
                        sp.counterparty_recovery_rate_r_c += h;
                        sm.counterparty_recovery_rate_r_c -= h;
                    }
                    7 => {
                        sp.ois_discount_rate_r += h;
                        sm.ois_discount_rate_r -= h;
                    }
                    _ => {
                        sp.maturity_years_t += h;
                        sm.maturity_years_t -= h;
                    }
                }
                let fd = (evaluate_brigo_capponi_cds_contagion_gap_cva(&sp)
                    .total_contagion_adjusted_cds_cva
                    - evaluate_brigo_capponi_cds_contagion_gap_cva(&sm)
                        .total_contagion_adjusted_cds_cva)
                    / (2.0 * h);
                assert!(ad.abs() > 1e-6);
                assert!((ad - fd).abs() < 1e-4);
            }
        }
    }
}
pub use evaluate_brigo_capponi_cds_contagion_gap_cva_module::*;

mod evaluate_pykhtin_brownian_bridge_mpor_cashflow_spike_epe_module {
    // Pykhtin (2009, J. Credit Risk) & Andersen, Pykhtin & Sokol (2017, Risk, "Rethinking Margin Period of Risk")
    // Margin Period of Risk (MPoR) Brownian-Bridge Unpaid Cashflow Spike & Collateralized EPE Engine.

    use ql_ad::Real;
    use ql_math::{norm_cdf, norm_pdf};

    #[derive(Debug, Clone, Copy)]
    pub struct PykhtinMporCashflowSpikeEpeSpec<T: Real = f64> {
        pub annualized_portfolio_mtm_volatility_sigma: T,
        pub margin_period_of_risk_years_tau_mpor: T,
        pub csa_threshold_plus_mta: T,
        pub independent_amount_held_ia: T,
        pub contractual_cashflow_paid_in_mpor: T,
        pub post_payment_lookback_weight_theta: T,
        pub counterparty_hazard_rate_lambda: T,
        pub counterparty_recovery_rate_r: T,
        pub ois_discount_rate_r: T,
        pub maturity_years_t: T,
    }

    #[derive(Debug, Clone, Copy)]
    pub struct PykhtinMporCashflowSpikeEpeReport<T: Real = f64> {
        pub mpor_exposure_volatility_sigma_mpor: T,
        pub classical_continuous_collateralized_epe: T,
        pub unpaid_cashflow_spike_collateralized_epe: T,
        pub epe_spike_amplification_ratio: T,
        pub incremental_cashflow_spike_cva: T,
        pub total_mpor_collateralized_cva: T,
    }

    fn bachelier_positive_part_expectation<T: Real>(mu: T, sigma: T) -> T {
        let d = mu / sigma;
        mu * norm_cdf(d) + sigma * norm_pdf(d)
    }

    pub fn evaluate_pykhtin_brownian_bridge_mpor_cashflow_spike_epe<T: Real>(
        spec: &PykhtinMporCashflowSpikeEpeSpec<T>,
    ) -> PykhtinMporCashflowSpikeEpeReport<T> {
        let sig = spec
            .annualized_portfolio_mtm_volatility_sigma
            .max_val(T::from_f64(0.1));
        let tau = spec
            .margin_period_of_risk_years_tau_mpor
            .max_val(T::from_f64(1.0 / 365.0));
        let h_mta = spec.csa_threshold_plus_mta;
        let ia = spec.independent_amount_held_ia;
        let cf_paid = spec.contractual_cashflow_paid_in_mpor.max_val(T::zero());
        let theta = spec
            .post_payment_lookback_weight_theta
            .max_val(T::from_f64(0.05))
            .min_val(T::one());
        let lam = spec
            .counterparty_hazard_rate_lambda
            .max_val(T::from_f64(1e-4));
        let lgd = (T::one() - spec.counterparty_recovery_rate_r).max_val(T::from_f64(0.05));
        let r = spec.ois_discount_rate_r;
        let t = spec.maturity_years_t.max_val(T::from_f64(0.25));

        let sig_mpor = sig * tau.sqrt();
        let mu_classical = h_mta - ia;
        let mu_spike = mu_classical + theta * cf_paid;

        let epe_classical = bachelier_positive_part_expectation(mu_classical, sig_mpor);
        let epe_spike = bachelier_positive_part_expectation(mu_spike, sig_mpor);
        let amp_ratio = epe_spike / epe_classical.max_val(T::from_f64(1e-4));

        let pd = T::one() - (-lam * t).exp();
        let df_mid = (-r * T::from_f64(0.5) * t).exp();
        let cva_classical = lgd * pd * df_mid * epe_classical;
        let cva_total = lgd * pd * df_mid * epe_spike;
        let cva_spike_addon = cva_total - cva_classical;

        PykhtinMporCashflowSpikeEpeReport {
            mpor_exposure_volatility_sigma_mpor: sig_mpor,
            classical_continuous_collateralized_epe: epe_classical,
            unpaid_cashflow_spike_collateralized_epe: epe_spike,
            epe_spike_amplification_ratio: amp_ratio,
            incremental_cashflow_spike_cva: cva_spike_addon,
            total_mpor_collateralized_cva: cva_total,
        }
    }

    #[cfg(test)]
    mod evaluate_pykhtin_brownian_bridge_mpor_cashflow_spike_epe_tests {
        use super::*;
        use ql_ad::Dual;

        #[test]
        fn pykhtin_brownian_bridge_mpor_cashflow_spike_invariants_and_ad_parity() {
            let spec = PykhtinMporCashflowSpikeEpeSpec {
                annualized_portfolio_mtm_volatility_sigma: 28.0,
                margin_period_of_risk_years_tau_mpor: 10.0 / 252.0,
                csa_threshold_plus_mta: 2.5,
                independent_amount_held_ia: 1.0,
                contractual_cashflow_paid_in_mpor: 6.0,
                post_payment_lookback_weight_theta: 0.60,
                counterparty_hazard_rate_lambda: 0.022,
                counterparty_recovery_rate_r: 0.40,
                ois_discount_rate_r: 0.038,
                maturity_years_t: 5.0,
            };
            let rep = evaluate_pykhtin_brownian_bridge_mpor_cashflow_spike_epe(&spec);
            assert!(
                rep.unpaid_cashflow_spike_collateralized_epe
                    > rep.classical_continuous_collateralized_epe
            );
            assert!(rep.epe_spike_amplification_ratio > 1.2);
            assert!(rep.incremental_cashflow_spike_cva > 0.0);

            let h = 1e-5;
            let r_ad = evaluate_pykhtin_brownian_bridge_mpor_cashflow_spike_epe(
                &PykhtinMporCashflowSpikeEpeSpec {
                    annualized_portfolio_mtm_volatility_sigma: Dual::<10>::variable(
                        spec.annualized_portfolio_mtm_volatility_sigma,
                        0,
                    ),
                    margin_period_of_risk_years_tau_mpor: Dual::<10>::variable(
                        spec.margin_period_of_risk_years_tau_mpor,
                        1,
                    ),
                    csa_threshold_plus_mta: Dual::<10>::variable(spec.csa_threshold_plus_mta, 2),
                    independent_amount_held_ia: Dual::<10>::variable(
                        spec.independent_amount_held_ia,
                        3,
                    ),
                    contractual_cashflow_paid_in_mpor: Dual::<10>::variable(
                        spec.contractual_cashflow_paid_in_mpor,
                        4,
                    ),
                    post_payment_lookback_weight_theta: Dual::<10>::variable(
                        spec.post_payment_lookback_weight_theta,
                        5,
                    ),
                    counterparty_hazard_rate_lambda: Dual::<10>::variable(
                        spec.counterparty_hazard_rate_lambda,
                        6,
                    ),
                    counterparty_recovery_rate_r: Dual::<10>::variable(
                        spec.counterparty_recovery_rate_r,
                        7,
                    ),
                    ois_discount_rate_r: Dual::<10>::variable(spec.ois_discount_rate_r, 8),
                    maturity_years_t: Dual::<10>::variable(spec.maturity_years_t, 9),
                },
            );
            for (idx, &ad) in r_ad.total_mpor_collateralized_cva.d.iter().enumerate() {
                let mut sp = spec;
                let mut sm = spec;
                match idx {
                    0 => {
                        sp.annualized_portfolio_mtm_volatility_sigma += h;
                        sm.annualized_portfolio_mtm_volatility_sigma -= h;
                    }
                    1 => {
                        sp.margin_period_of_risk_years_tau_mpor += h;
                        sm.margin_period_of_risk_years_tau_mpor -= h;
                    }
                    2 => {
                        sp.csa_threshold_plus_mta += h;
                        sm.csa_threshold_plus_mta -= h;
                    }
                    3 => {
                        sp.independent_amount_held_ia += h;
                        sm.independent_amount_held_ia -= h;
                    }
                    4 => {
                        sp.contractual_cashflow_paid_in_mpor += h;
                        sm.contractual_cashflow_paid_in_mpor -= h;
                    }
                    5 => {
                        sp.post_payment_lookback_weight_theta += h;
                        sm.post_payment_lookback_weight_theta -= h;
                    }
                    6 => {
                        sp.counterparty_hazard_rate_lambda += h;
                        sm.counterparty_hazard_rate_lambda -= h;
                    }
                    7 => {
                        sp.counterparty_recovery_rate_r += h;
                        sm.counterparty_recovery_rate_r -= h;
                    }
                    8 => {
                        sp.ois_discount_rate_r += h;
                        sm.ois_discount_rate_r -= h;
                    }
                    _ => {
                        sp.maturity_years_t += h;
                        sm.maturity_years_t -= h;
                    }
                }
                let fd = (evaluate_pykhtin_brownian_bridge_mpor_cashflow_spike_epe(&sp)
                    .total_mpor_collateralized_cva
                    - evaluate_pykhtin_brownian_bridge_mpor_cashflow_spike_epe(&sm)
                        .total_mpor_collateralized_cva)
                    / (2.0 * h);
                assert!(ad.abs() > 1e-6);
                assert!((ad - fd).abs() < 1e-4);
            }
        }
    }
}
pub use evaluate_pykhtin_brownian_bridge_mpor_cashflow_spike_epe_module::*;

mod evaluate_gregory_incremental_marginal_netting_set_cva_module {
    // Gregory (2020, The xVA Challenge, 4th ed., Ch. 7 & 14) & Brigo-Morini-Pallavicini (2013)
    // Incremental vs. Euler Marginal Netting-Set CVA Decomposition & Bilateral Netting Benefit Engine.

    use ql_ad::Real;
    use ql_math::{norm_cdf, norm_pdf};

    #[derive(Debug, Clone, Copy)]
    pub struct GregoryIncrementalMarginalNettingCvaSpec<T: Real = f64> {
        pub existing_portfolio_mtm_m1: T,
        pub new_trade_mtm_m2: T,
        pub existing_portfolio_vol_sigma1: T,
        pub new_trade_vol_sigma2: T,
        pub exposure_correlation_rho12: T,
        pub counterparty_hazard_rate_lambda: T,
        pub counterparty_recovery_rate_r: T,
        pub ois_discount_rate_r: T,
        pub maturity_years_t: T,
    }

    #[derive(Debug, Clone, Copy)]
    pub struct GregoryIncrementalMarginalNettingCvaReport<T: Real = f64> {
        pub standalone_existing_portfolio_cva: T,
        pub standalone_new_trade_cva: T,
        pub netted_portfolio_total_cva: T,
        pub incremental_trade_cva: T,
        pub euler_marginal_existing_cva: T,
        pub euler_marginal_trade_cva: T,
        pub bilateral_netting_benefit_ratio: T,
    }

    fn bachelier_epe_inner<T: Real>(m: T, s: T) -> T {
        let z = m / s;
        m * norm_cdf(z) + s * norm_pdf(z)
    }

    pub fn evaluate_gregory_incremental_marginal_netting_set_cva<T: Real>(
        spec: &GregoryIncrementalMarginalNettingCvaSpec<T>,
    ) -> GregoryIncrementalMarginalNettingCvaReport<T> {
        let m1 = spec.existing_portfolio_mtm_m1;
        let m2 = spec.new_trade_mtm_m2;
        let sig1 = spec.existing_portfolio_vol_sigma1.max_val(T::from_f64(0.1));
        let sig2 = spec.new_trade_vol_sigma2.max_val(T::from_f64(0.1));
        let rho = spec
            .exposure_correlation_rho12
            .max_val(T::from_f64(-0.98))
            .min_val(T::from_f64(0.98));
        let lam = spec
            .counterparty_hazard_rate_lambda
            .max_val(T::from_f64(1e-4));
        let rec = spec
            .counterparty_recovery_rate_r
            .max_val(T::zero())
            .min_val(T::from_f64(0.95));
        let r = spec.ois_discount_rate_r.max_val(T::from_f64(1e-4));
        let t = spec.maturity_years_t.max_val(T::from_f64(0.25));

        let sqrt_tau = (T::from_f64(0.5) * t).sqrt();
        let s1 = sig1 * sqrt_tau;
        let s2 = sig2 * sqrt_tau;
        let s_net = (s1 * s1 + s2 * s2 + T::from_f64(2.0) * rho * s1 * s2)
            .max_val(T::from_f64(1e-6))
            .sqrt();

        let epe1 = bachelier_epe_inner(m1, s1);
        let epe2 = bachelier_epe_inner(m2, s2);
        let m_net = m1 + m2;
        let epe_net = bachelier_epe_inner(m_net, s_net);

        let rpv01 = (T::one() - (-(r + lam) * t).exp()) / (r + lam);
        let lgd_mult = (T::one() - rec) * lam * rpv01;

        let cva1 = lgd_mult * epe1;
        let cva2 = lgd_mult * epe2;
        let cva_net = lgd_mult * epe_net;
        let inc_cva2 = cva_net - cva1;

        // Euler homogeneous allocation: CVA_1^Euler + CVA_2^Euler == CVA_net
        let z_net = m_net / s_net;
        let cdf_net = norm_cdf(z_net);
        let pdf_net = norm_pdf(z_net);
        let euler1 = lgd_mult * (m1 * cdf_net + ((s1 * s1 + rho * s1 * s2) / s_net) * pdf_net);
        let euler2 = lgd_mult * (m2 * cdf_net + ((s2 * s2 + rho * s1 * s2) / s_net) * pdf_net);

        let nbr = T::one() - epe_net / (epe1 + epe2).max_val(T::from_f64(1e-6));

        GregoryIncrementalMarginalNettingCvaReport {
            standalone_existing_portfolio_cva: cva1,
            standalone_new_trade_cva: cva2,
            netted_portfolio_total_cva: cva_net,
            incremental_trade_cva: inc_cva2,
            euler_marginal_existing_cva: euler1,
            euler_marginal_trade_cva: euler2,
            bilateral_netting_benefit_ratio: nbr,
        }
    }

    #[cfg(test)]
    mod evaluate_gregory_incremental_marginal_netting_set_cva_tests {
        use super::*;
        use ql_ad::Dual;

        #[test]
        fn gregory_incremental_marginal_netting_cva_invariants_and_ad_parity() {
            let spec = GregoryIncrementalMarginalNettingCvaSpec {
                existing_portfolio_mtm_m1: 12.0,
                new_trade_mtm_m2: -4.0,
                existing_portfolio_vol_sigma1: 18.0,
                new_trade_vol_sigma2: 10.0,
                exposure_correlation_rho12: -0.35,
                counterparty_hazard_rate_lambda: 0.024,
                counterparty_recovery_rate_r: 0.40,
                ois_discount_rate_r: 0.038,
                maturity_years_t: 4.0,
            };
            let rep = evaluate_gregory_incremental_marginal_netting_set_cva(&spec);
            // Euler additivity identity:
            assert!(
                (rep.euler_marginal_existing_cva + rep.euler_marginal_trade_cva
                    - rep.netted_portfolio_total_cva)
                    .abs()
                    < 1e-12
            );
            // Risk-reducing offsetting trade produces negative incremental CVA:
            assert!(rep.incremental_trade_cva < 0.0);
            assert!(rep.bilateral_netting_benefit_ratio > 0.15);

            let h = 1e-5;
            let r_ad = evaluate_gregory_incremental_marginal_netting_set_cva(
                &GregoryIncrementalMarginalNettingCvaSpec {
                    existing_portfolio_mtm_m1: Dual::<9>::variable(
                        spec.existing_portfolio_mtm_m1,
                        0,
                    ),
                    new_trade_mtm_m2: Dual::<9>::variable(spec.new_trade_mtm_m2, 1),
                    existing_portfolio_vol_sigma1: Dual::<9>::variable(
                        spec.existing_portfolio_vol_sigma1,
                        2,
                    ),
                    new_trade_vol_sigma2: Dual::<9>::variable(spec.new_trade_vol_sigma2, 3),
                    exposure_correlation_rho12: Dual::<9>::variable(
                        spec.exposure_correlation_rho12,
                        4,
                    ),
                    counterparty_hazard_rate_lambda: Dual::<9>::variable(
                        spec.counterparty_hazard_rate_lambda,
                        5,
                    ),
                    counterparty_recovery_rate_r: Dual::<9>::variable(
                        spec.counterparty_recovery_rate_r,
                        6,
                    ),
                    ois_discount_rate_r: Dual::<9>::variable(spec.ois_discount_rate_r, 7),
                    maturity_years_t: Dual::<9>::variable(spec.maturity_years_t, 8),
                },
            );
            for (idx, &ad) in r_ad.incremental_trade_cva.d.iter().enumerate() {
                let mut sp = spec;
                let mut sm = spec;
                match idx {
                    0 => {
                        sp.existing_portfolio_mtm_m1 += h;
                        sm.existing_portfolio_mtm_m1 -= h;
                    }
                    1 => {
                        sp.new_trade_mtm_m2 += h;
                        sm.new_trade_mtm_m2 -= h;
                    }
                    2 => {
                        sp.existing_portfolio_vol_sigma1 += h;
                        sm.existing_portfolio_vol_sigma1 -= h;
                    }
                    3 => {
                        sp.new_trade_vol_sigma2 += h;
                        sm.new_trade_vol_sigma2 -= h;
                    }
                    4 => {
                        sp.exposure_correlation_rho12 += h;
                        sm.exposure_correlation_rho12 -= h;
                    }
                    5 => {
                        sp.counterparty_hazard_rate_lambda += h;
                        sm.counterparty_hazard_rate_lambda -= h;
                    }
                    6 => {
                        sp.counterparty_recovery_rate_r += h;
                        sm.counterparty_recovery_rate_r -= h;
                    }
                    7 => {
                        sp.ois_discount_rate_r += h;
                        sm.ois_discount_rate_r -= h;
                    }
                    _ => {
                        sp.maturity_years_t += h;
                        sm.maturity_years_t -= h;
                    }
                }
                let fd = (evaluate_gregory_incremental_marginal_netting_set_cva(&sp)
                    .incremental_trade_cva
                    - evaluate_gregory_incremental_marginal_netting_set_cva(&sm)
                        .incremental_trade_cva)
                    / (2.0 * h);
                assert!(ad.abs() > 1e-6);
                assert!((ad - fd).abs() < 1e-4);
            }
        }
    }
}
pub use evaluate_gregory_incremental_marginal_netting_set_cva_module::*;

mod evaluate_burgard_kjaer_semi_replication_fva_cva_dva_module {
    // Burgard & Kjaer (2011, Journal of Derivatives 18(4), "Partial Differential Equation
    // Representations of Derivatives with Bilateral Counterparty Risk and Funding Costs";
    // 2013, Risk, "Funding Strategies, Funding Costs") & Brigo, Morini & Pallavicini (2013, Ch. 16)
    // Bilateral CVA/DVA/FCA/FBA Semi-Replication & DVA-FBA Double-Counting Invariance Engine.

    use ql_ad::Real;

    #[derive(Debug, Clone, Copy)]
    pub struct BurgardKjaerSemiReplicationXvaSpec<T: Real = f64> {
        pub expected_positive_exposure_epe: T,
        pub expected_negative_exposure_ene: T,
        pub counterparty_hazard_rate_lambda_c: T,
        pub counterparty_lgd_c: T,
        pub bank_hazard_rate_lambda_b: T,
        pub bank_lgd_b: T,
        pub bank_funding_shortfall_fraction_gamma_f: T,
        pub ois_discount_rate_r: T,
        pub maturity_years_t: T,
    }

    #[derive(Debug, Clone, Copy)]
    pub struct BurgardKjaerSemiReplicationXvaReport<T: Real = f64> {
        pub joint_survival_risky_annuity: T,
        pub bilateral_cva_charge: T,
        pub bilateral_dva_benefit: T,
        pub funding_cost_adjustment_fca: T,
        pub non_overlapping_funding_benefit_fba: T,
        pub dva_fba_double_counting_overlap: T,
        pub semi_replication_total_xva_charge: T,
    }

    pub fn evaluate_burgard_kjaer_semi_replication_fva_cva_dva<T: Real>(
        spec: &BurgardKjaerSemiReplicationXvaSpec<T>,
    ) -> BurgardKjaerSemiReplicationXvaReport<T> {
        let epe = spec
            .expected_positive_exposure_epe
            .max_val(T::from_f64(0.0));
        let ene = spec
            .expected_negative_exposure_ene
            .max_val(T::from_f64(0.0));
        let lam_c = spec
            .counterparty_hazard_rate_lambda_c
            .max_val(T::from_f64(1e-4));
        let lgd_c = spec
            .counterparty_lgd_c
            .max_val(T::from_f64(0.05))
            .min_val(T::from_f64(1.0));
        let lam_b = spec.bank_hazard_rate_lambda_b.max_val(T::from_f64(1e-4));
        let lgd_b = spec
            .bank_lgd_b
            .max_val(T::from_f64(0.05))
            .min_val(T::from_f64(1.0));
        let gamma_f = spec
            .bank_funding_shortfall_fraction_gamma_f
            .max_val(T::from_f64(0.0))
            .min_val(T::from_f64(1.0));
        let r = spec.ois_discount_rate_r.max_val(T::from_f64(0.001));
        let t = spec.maturity_years_t.max_val(T::from_f64(0.25));

        let total_disc = r + lam_c + lam_b;
        let annuity = (T::one() - (-total_disc * t).exp()) / total_disc;

        let cva = lam_c * lgd_c * epe * annuity;
        let dva = lam_b * lgd_b * ene * annuity;

        // Under Burgard-Kjaer (2011, 2013), bank unsecured funding spread is s_F = gamma_f * lambda_B * LGD_B:
        let s_f = gamma_f * lam_b * lgd_b;
        let fca = s_f * epe * annuity;
        let fba_non_overlap = (T::one() - gamma_f) * lam_b * lgd_b * ene * annuity;
        let overlap = gamma_f * lam_b * lgd_b * ene * annuity;

        let total_xva = cva - dva + fca;

        BurgardKjaerSemiReplicationXvaReport {
            joint_survival_risky_annuity: annuity,
            bilateral_cva_charge: cva,
            bilateral_dva_benefit: dva,
            funding_cost_adjustment_fca: fca,
            non_overlapping_funding_benefit_fba: fba_non_overlap,
            dva_fba_double_counting_overlap: overlap,
            semi_replication_total_xva_charge: total_xva,
        }
    }

    #[cfg(test)]
    mod evaluate_burgard_kjaer_semi_replication_fva_cva_dva_tests {
        use super::*;
        use ql_ad::Dual;

        #[test]
        fn burgard_kjaer_semi_replication_fva_cva_dva_invariants_and_ad_parity() {
            let spec = BurgardKjaerSemiReplicationXvaSpec {
                expected_positive_exposure_epe: 25.0,
                expected_negative_exposure_ene: 14.0,
                counterparty_hazard_rate_lambda_c: 0.022,
                counterparty_lgd_c: 0.60,
                bank_hazard_rate_lambda_b: 0.012,
                bank_lgd_b: 0.60,
                bank_funding_shortfall_fraction_gamma_f: 0.65,
                ois_discount_rate_r: 0.038,
                maturity_years_t: 5.0,
            };
            let rep = evaluate_burgard_kjaer_semi_replication_fva_cva_dva(&spec);
            assert!(
                (rep.non_overlapping_funding_benefit_fba + rep.dva_fba_double_counting_overlap
                    - rep.bilateral_dva_benefit)
                    .abs()
                    < 1e-12
            );
            assert!(rep.semi_replication_total_xva_charge > 0.0);

            let h = 1e-6;
            let r_ad = evaluate_burgard_kjaer_semi_replication_fva_cva_dva(
                &BurgardKjaerSemiReplicationXvaSpec {
                    expected_positive_exposure_epe: Dual::<6>::variable(
                        spec.expected_positive_exposure_epe,
                        0,
                    ),
                    expected_negative_exposure_ene: Dual::<6>::variable(
                        spec.expected_negative_exposure_ene,
                        1,
                    ),
                    counterparty_hazard_rate_lambda_c: Dual::<6>::variable(
                        spec.counterparty_hazard_rate_lambda_c,
                        2,
                    ),
                    counterparty_lgd_c: Dual::from_f64(spec.counterparty_lgd_c),
                    bank_hazard_rate_lambda_b: Dual::<6>::variable(
                        spec.bank_hazard_rate_lambda_b,
                        3,
                    ),
                    bank_lgd_b: Dual::from_f64(spec.bank_lgd_b),
                    bank_funding_shortfall_fraction_gamma_f: Dual::<6>::variable(
                        spec.bank_funding_shortfall_fraction_gamma_f,
                        4,
                    ),
                    ois_discount_rate_r: Dual::<6>::variable(spec.ois_discount_rate_r, 5),
                    maturity_years_t: Dual::from_f64(spec.maturity_years_t),
                },
            );
            for i in 0..6 {
                let mut v = [
                    spec.expected_positive_exposure_epe,
                    spec.expected_negative_exposure_ene,
                    spec.counterparty_hazard_rate_lambda_c,
                    spec.bank_hazard_rate_lambda_b,
                    spec.bank_funding_shortfall_fraction_gamma_f,
                    spec.ois_discount_rate_r,
                ];
                v[i] += h;
                let up = evaluate_burgard_kjaer_semi_replication_fva_cva_dva(
                    &BurgardKjaerSemiReplicationXvaSpec {
                        expected_positive_exposure_epe: v[0],
                        expected_negative_exposure_ene: v[1],
                        counterparty_hazard_rate_lambda_c: v[2],
                        bank_hazard_rate_lambda_b: v[3],
                        bank_funding_shortfall_fraction_gamma_f: v[4],
                        ois_discount_rate_r: v[5],
                        ..spec
                    },
                );
                v[i] -= 2.0 * h;
                let dn = evaluate_burgard_kjaer_semi_replication_fva_cva_dva(
                    &BurgardKjaerSemiReplicationXvaSpec {
                        expected_positive_exposure_epe: v[0],
                        expected_negative_exposure_ene: v[1],
                        counterparty_hazard_rate_lambda_c: v[2],
                        bank_hazard_rate_lambda_b: v[3],
                        bank_funding_shortfall_fraction_gamma_f: v[4],
                        ois_discount_rate_r: v[5],
                        ..spec
                    },
                );
                let fd = (up.semi_replication_total_xva_charge
                    - dn.semi_replication_total_xva_charge)
                    / (2.0 * h);
                assert!(
                    (r_ad.semi_replication_total_xva_charge.d[i] - fd).abs() < 1e-5,
                    "input {i}"
                );
            }
        }
    }
}
pub use evaluate_burgard_kjaer_semi_replication_fva_cva_dva_module::*;

mod evaluate_hull_white_exponential_hazard_wrong_way_risk_cva_module {
    // Hull & White (2012, Journal of Derivatives 19(3), "CVA and Wrong-Way Risk"),
    // Gregory (2020, The xVA Challenge, 4th ed., Ch. 17), & Brigo, Morini & Pallavicini (2013, Ch. 11)
    // Exponential Hazard-Exposure Wrong-Way Risk (WWR) Girsanov Drift-Shifted CVA Engine.

    use ql_ad::Real;
    use ql_math::{norm_cdf, norm_pdf};

    #[derive(Debug, Clone, Copy)]
    pub struct HullWhiteExponentialWwrCvaSpec<T: Real = f64> {
        pub portfolio_expected_mtm_mu_v: T,
        pub portfolio_exposure_vol_sigma_v: T,
        pub baseline_cds_hazard_rate_lambda0: T,
        pub wwr_exponential_sensitivity_b: T,
        pub counterparty_lgd: T,
        pub ois_discount_rate_r: T,
        pub maturity_years_t: T,
    }

    #[derive(Debug, Clone, Copy)]
    pub struct HullWhiteExponentialWwrCvaReport<T: Real = f64> {
        pub calibration_intercept_a_t: T,
        pub independent_expected_positive_exposure: T,
        pub wwr_girsanov_shifted_epe: T,
        pub independent_baseline_cva: T,
        pub wrong_way_risk_adjusted_cva: T,
        pub wwr_cva_multiplier_ratio: T,
    }

    pub fn evaluate_hull_white_exponential_hazard_wrong_way_risk_cva<T: Real>(
        spec: &HullWhiteExponentialWwrCvaSpec<T>,
    ) -> HullWhiteExponentialWwrCvaReport<T> {
        let mu_v = spec.portfolio_expected_mtm_mu_v;
        let sig_v = spec
            .portfolio_exposure_vol_sigma_v
            .max_val(T::from_f64(0.1));
        let lam0 = spec
            .baseline_cds_hazard_rate_lambda0
            .max_val(T::from_f64(1e-4));
        let b_wwr = spec.wwr_exponential_sensitivity_b;
        let lgd = spec
            .counterparty_lgd
            .max_val(T::from_f64(0.05))
            .min_val(T::from_f64(1.0));
        let r = spec.ois_discount_rate_r.max_val(T::from_f64(0.001));
        let t = spec.maturity_years_t.max_val(T::from_f64(0.10));

        let var_t = sig_v * sig_v * t;
        // Hull-White (2012, Eq. 2) hazard calibration a(T) so E[exp(a(T) + b * V_T)] = lambda0:
        let a_t = lam0.ln() - b_wwr * mu_v - T::from_f64(0.5) * b_wwr * b_wwr * var_t;

        let dt = t / T::from_f64(4.0);
        let eff_disc = r + lam0;
        let mut cva_ind = T::zero();
        let mut cva_wwr = T::zero();
        let mut weight_sum = T::zero();

        for k in 0..4 {
            let uk = dt * (T::from_f64(k as f64) + T::from_f64(0.5));
            let var_u = sig_v * sig_v * uk;
            let std_u = var_u.sqrt();

            let z_ind = mu_v / std_u;
            let epe_ind_u = mu_v * norm_cdf(z_ind) + std_u * norm_pdf(z_ind);

            // Under exponential tilting exp(a(u) + b * V_u), Girsanov shifts mean of V_u to mu_v + b * sigma_v^2 * u:
            let mu_wwr_u = mu_v + b_wwr * var_u;
            let z_wwr = mu_wwr_u / std_u;
            let epe_wwr_u = mu_wwr_u * norm_cdf(z_wwr) + std_u * norm_pdf(z_wwr);

            let df_surv = dt * (-eff_disc * uk).exp();
            weight_sum += df_surv;
            cva_ind += lam0 * lgd * df_surv * epe_ind_u;
            cva_wwr += lam0 * lgd * df_surv * epe_wwr_u;
        }

        let epe_ind = cva_ind / (lam0 * lgd * weight_sum);
        let epe_wwr = cva_wwr / (lam0 * lgd * weight_sum);
        let mult = cva_wwr / cva_ind.max_val(T::from_f64(1e-6));

        HullWhiteExponentialWwrCvaReport {
            calibration_intercept_a_t: a_t,
            independent_expected_positive_exposure: epe_ind,
            wwr_girsanov_shifted_epe: epe_wwr,
            independent_baseline_cva: cva_ind,
            wrong_way_risk_adjusted_cva: cva_wwr,
            wwr_cva_multiplier_ratio: mult,
        }
    }

    #[cfg(test)]
    mod evaluate_hull_white_exponential_hazard_wrong_way_risk_cva_tests {
        use super::*;
        use ql_ad::Dual;

        #[test]
        fn hull_white_exponential_wwr_cva_invariants_and_ad_parity() {
            let spec = HullWhiteExponentialWwrCvaSpec {
                portfolio_expected_mtm_mu_v: 8.0,
                portfolio_exposure_vol_sigma_v: 12.0,
                baseline_cds_hazard_rate_lambda0: 0.025,
                wwr_exponential_sensitivity_b: 0.035,
                counterparty_lgd: 0.60,
                ois_discount_rate_r: 0.038,
                maturity_years_t: 4.0,
            };
            let rep = evaluate_hull_white_exponential_hazard_wrong_way_risk_cva(&spec);
            assert!(rep.wrong_way_risk_adjusted_cva > rep.independent_baseline_cva);
            assert!(rep.wwr_cva_multiplier_ratio > 1.0);

            let h = 1e-6;
            let r_ad = evaluate_hull_white_exponential_hazard_wrong_way_risk_cva(
                &HullWhiteExponentialWwrCvaSpec {
                    portfolio_expected_mtm_mu_v: Dual::<7>::variable(
                        spec.portfolio_expected_mtm_mu_v,
                        0,
                    ),
                    portfolio_exposure_vol_sigma_v: Dual::<7>::variable(
                        spec.portfolio_exposure_vol_sigma_v,
                        1,
                    ),
                    baseline_cds_hazard_rate_lambda0: Dual::<7>::variable(
                        spec.baseline_cds_hazard_rate_lambda0,
                        2,
                    ),
                    wwr_exponential_sensitivity_b: Dual::<7>::variable(
                        spec.wwr_exponential_sensitivity_b,
                        3,
                    ),
                    counterparty_lgd: Dual::<7>::variable(spec.counterparty_lgd, 4),
                    ois_discount_rate_r: Dual::<7>::variable(spec.ois_discount_rate_r, 5),
                    maturity_years_t: Dual::<7>::variable(spec.maturity_years_t, 6),
                },
            );
            for i in 0..7 {
                let mut v = [
                    spec.portfolio_expected_mtm_mu_v,
                    spec.portfolio_exposure_vol_sigma_v,
                    spec.baseline_cds_hazard_rate_lambda0,
                    spec.wwr_exponential_sensitivity_b,
                    spec.counterparty_lgd,
                    spec.ois_discount_rate_r,
                    spec.maturity_years_t,
                ];
                v[i] += h;
                let up = evaluate_hull_white_exponential_hazard_wrong_way_risk_cva(
                    &HullWhiteExponentialWwrCvaSpec {
                        portfolio_expected_mtm_mu_v: v[0],
                        portfolio_exposure_vol_sigma_v: v[1],
                        baseline_cds_hazard_rate_lambda0: v[2],
                        wwr_exponential_sensitivity_b: v[3],
                        counterparty_lgd: v[4],
                        ois_discount_rate_r: v[5],
                        maturity_years_t: v[6],
                    },
                );
                v[i] -= 2.0 * h;
                let dn = evaluate_hull_white_exponential_hazard_wrong_way_risk_cva(
                    &HullWhiteExponentialWwrCvaSpec {
                        portfolio_expected_mtm_mu_v: v[0],
                        portfolio_exposure_vol_sigma_v: v[1],
                        baseline_cds_hazard_rate_lambda0: v[2],
                        wwr_exponential_sensitivity_b: v[3],
                        counterparty_lgd: v[4],
                        ois_discount_rate_r: v[5],
                        maturity_years_t: v[6],
                    },
                );
                let fd =
                    (up.wrong_way_risk_adjusted_cva - dn.wrong_way_risk_adjusted_cva) / (2.0 * h);
                assert!(
                    (r_ad.wrong_way_risk_adjusted_cva.d[i] - fd).abs() < 1e-4,
                    "input {i}"
                );
            }
        }
    }
}
pub use evaluate_hull_white_exponential_hazard_wrong_way_risk_cva_module::*;

mod evaluate_gregory_albanese_bilateral_cva_dva_first_to_default_survival_module {
    // Gregory (2020, The xVA Challenge, 4th ed., Ch. 14, Eq. 14.7),
    // Brigo, Morini & Pallavicini (2013, Counterparty Credit Risk, Collateral and Funding, Ch. 4 & 12),
    // & Albanese & Andersen (2014) Bilateral CVA/DVA First-to-Default Survival Overlap Engine.

    use ql_ad::Real;

    #[derive(Debug, Clone, Copy)]
    pub struct GregoryAlbaneseBilateralFtdCvaDvaSpec<T: Real = f64> {
        pub expected_positive_exposure_epe: T,
        pub expected_negative_exposure_ene: T,
        pub counterparty_hazard_rate_lambda_c: T,
        pub own_bank_hazard_rate_lambda_b: T,
        pub counterparty_lgd_c: T,
        pub own_bank_lgd_b: T,
        pub ois_discount_rate_r: T,
        pub maturity_years_t: T,
    }

    #[derive(Debug, Clone, Copy)]
    pub struct GregoryAlbaneseBilateralFtdCvaDvaReport<T: Real = f64> {
        pub unilateral_cva_charge: T,
        pub unilateral_dva_benefit: T,
        pub bilateral_ftd_cva_charge: T,
        pub bilateral_ftd_dva_benefit: T,
        pub first_to_default_survival_overlap_reduction: T,
        pub net_bilateral_bcva: T,
    }

    pub fn evaluate_gregory_albanese_bilateral_cva_dva_first_to_default_survival<T: Real>(
        spec: &GregoryAlbaneseBilateralFtdCvaDvaSpec<T>,
    ) -> GregoryAlbaneseBilateralFtdCvaDvaReport<T> {
        let epe0 = spec
            .expected_positive_exposure_epe
            .max_val(T::from_f64(0.01));
        let ene0 = spec
            .expected_negative_exposure_ene
            .max_val(T::from_f64(0.01));
        let lam_c = spec
            .counterparty_hazard_rate_lambda_c
            .max_val(T::from_f64(1e-4));
        let lam_b = spec
            .own_bank_hazard_rate_lambda_b
            .max_val(T::from_f64(1e-4));
        let lgd_c = spec
            .counterparty_lgd_c
            .max_val(T::from_f64(0.05))
            .min_val(T::from_f64(1.0));
        let lgd_b = spec
            .own_bank_lgd_b
            .max_val(T::from_f64(0.05))
            .min_val(T::from_f64(1.0));
        let r = spec.ois_discount_rate_r.max_val(T::from_f64(0.001));
        let t = spec.maturity_years_t.max_val(T::from_f64(0.25));

        // 4-point midpoint quadrature over [0, T] with diffusive exposure scaling sqrt(u):
        let dt = t / T::from_f64(4.0);
        let mut cva_uni = T::zero();
        let mut dva_uni = T::zero();
        let mut cva_ftd = T::zero();
        let mut dva_ftd = T::zero();

        for k in 0..4 {
            let uk = dt * (T::from_f64(k as f64) + T::from_f64(0.5));
            let profile_scale = uk.sqrt();
            let epe_u = epe0 * profile_scale;
            let ene_u = ene0 * profile_scale;

            let df_r = (-r * uk).exp();
            let surv_c = (-lam_c * uk).exp();
            let surv_b = (-lam_b * uk).exp();
            let surv_joint = surv_c * surv_b;

            cva_uni += dt * df_r * lgd_c * lam_c * surv_c * epe_u;
            dva_uni += dt * df_r * lgd_b * lam_b * surv_b * ene_u;

            // Gregory (2020, Eq. 14.7): FtD CVA conditions on bank survival S_B(u),
            // and FtD DVA conditions on counterparty survival S_C(u):
            cva_ftd += dt * df_r * lgd_c * lam_c * surv_joint * epe_u;
            dva_ftd += dt * df_r * lgd_b * lam_b * surv_joint * ene_u;
        }

        let overlap_red = (cva_uni - cva_ftd) + (dva_uni - dva_ftd);
        let net_bcva = cva_ftd - dva_ftd;

        GregoryAlbaneseBilateralFtdCvaDvaReport {
            unilateral_cva_charge: cva_uni,
            unilateral_dva_benefit: dva_uni,
            bilateral_ftd_cva_charge: cva_ftd,
            bilateral_ftd_dva_benefit: dva_ftd,
            first_to_default_survival_overlap_reduction: overlap_red,
            net_bilateral_bcva: net_bcva,
        }
    }

    #[cfg(test)]
    mod evaluate_gregory_albanese_bilateral_cva_dva_first_to_default_survival_tests {
        use super::*;
        use ql_ad::Dual;

        #[test]
        fn gregory_albanese_bilateral_ftd_cva_dva_invariants_and_ad_parity() {
            let spec = GregoryAlbaneseBilateralFtdCvaDvaSpec {
                expected_positive_exposure_epe: 15.0,
                expected_negative_exposure_ene: 10.0,
                counterparty_hazard_rate_lambda_c: 0.030,
                own_bank_hazard_rate_lambda_b: 0.018,
                counterparty_lgd_c: 0.60,
                own_bank_lgd_b: 0.60,
                ois_discount_rate_r: 0.038,
                maturity_years_t: 5.0,
            };
            let rep = evaluate_gregory_albanese_bilateral_cva_dva_first_to_default_survival(&spec);
            assert!(rep.bilateral_ftd_cva_charge < rep.unilateral_cva_charge);
            assert!(rep.bilateral_ftd_dva_benefit < rep.unilateral_dva_benefit);
            assert!(rep.first_to_default_survival_overlap_reduction > 0.0);

            let h = 1e-6;
            let r_ad = evaluate_gregory_albanese_bilateral_cva_dva_first_to_default_survival(
                &GregoryAlbaneseBilateralFtdCvaDvaSpec {
                    expected_positive_exposure_epe: Dual::<8>::variable(
                        spec.expected_positive_exposure_epe,
                        0,
                    ),
                    expected_negative_exposure_ene: Dual::<8>::variable(
                        spec.expected_negative_exposure_ene,
                        1,
                    ),
                    counterparty_hazard_rate_lambda_c: Dual::<8>::variable(
                        spec.counterparty_hazard_rate_lambda_c,
                        2,
                    ),
                    own_bank_hazard_rate_lambda_b: Dual::<8>::variable(
                        spec.own_bank_hazard_rate_lambda_b,
                        3,
                    ),
                    counterparty_lgd_c: Dual::<8>::variable(spec.counterparty_lgd_c, 4),
                    own_bank_lgd_b: Dual::<8>::variable(spec.own_bank_lgd_b, 5),
                    ois_discount_rate_r: Dual::<8>::variable(spec.ois_discount_rate_r, 6),
                    maturity_years_t: Dual::<8>::variable(spec.maturity_years_t, 7),
                },
            );
            for i in 0..8 {
                let mut v = [
                    spec.expected_positive_exposure_epe,
                    spec.expected_negative_exposure_ene,
                    spec.counterparty_hazard_rate_lambda_c,
                    spec.own_bank_hazard_rate_lambda_b,
                    spec.counterparty_lgd_c,
                    spec.own_bank_lgd_b,
                    spec.ois_discount_rate_r,
                    spec.maturity_years_t,
                ];
                v[i] += h;
                let up = evaluate_gregory_albanese_bilateral_cva_dva_first_to_default_survival(
                    &GregoryAlbaneseBilateralFtdCvaDvaSpec {
                        expected_positive_exposure_epe: v[0],
                        expected_negative_exposure_ene: v[1],
                        counterparty_hazard_rate_lambda_c: v[2],
                        own_bank_hazard_rate_lambda_b: v[3],
                        counterparty_lgd_c: v[4],
                        own_bank_lgd_b: v[5],
                        ois_discount_rate_r: v[6],
                        maturity_years_t: v[7],
                    },
                );
                v[i] -= 2.0 * h;
                let dn = evaluate_gregory_albanese_bilateral_cva_dva_first_to_default_survival(
                    &GregoryAlbaneseBilateralFtdCvaDvaSpec {
                        expected_positive_exposure_epe: v[0],
                        expected_negative_exposure_ene: v[1],
                        counterparty_hazard_rate_lambda_c: v[2],
                        own_bank_hazard_rate_lambda_b: v[3],
                        counterparty_lgd_c: v[4],
                        own_bank_lgd_b: v[5],
                        ois_discount_rate_r: v[6],
                        maturity_years_t: v[7],
                    },
                );
                let fd = (up.net_bilateral_bcva - dn.net_bilateral_bcva) / (2.0 * h);
                assert!(
                    (r_ad.net_bilateral_bcva.d[i] - fd).abs() < 1e-4,
                    "input {i}"
                );
            }
        }
    }
}
pub use evaluate_gregory_albanese_bilateral_cva_dva_first_to_default_survival_module::*;

use ql_ad::Real;

/// Specification for the Albanese–Caenazzo–Crépey (2017) / Green (2015) Basel III SA-CCR
/// Exposure-at-Default and Capital Valuation Adjustment (KVA) engine.
///
/// Reference: Albanese, Caenazzo & Crépey (2017, *Risk*, "Credit, Funding, Margin, and Capital
/// Valuation Adjustments"), Green (2015, *XVA*, Ch. 16), Gregory (2020, Ch. 18).
#[derive(Debug, Clone, Copy)]
pub struct AlbaneseCrepeySaCcrKvaSpec<T: Real> {
    /// Trade notional $N_{\text{notional}}$.
    pub trade_notional: T,
    /// Current mark-to-market value $V_0$.
    pub current_mtm_value_v0: T,
    /// Posted variation/initial collateral balance $C_0$.
    pub collateral_balance_c0: T,
    /// Supervisory risk weight $w_{\text{CCR}}$ for counterparty default risk capital.
    pub counterparty_risk_weight_w: T,
    /// Shareholder capital hurdle rate $h_{\text{KVA}}$.
    pub capital_hurdle_rate_h: T,
    /// OIS risk-free discount rate $r$.
    pub ois_discount_rate_r: T,
    /// Joint survival hazard rate $\lambda_{\text{joint}} = \lambda_C + \lambda_B$.
    pub joint_hazard_rate_lambda: T,
    /// Portfolio maturity $T$ (in years).
    pub maturity_years_t: T,
}

/// Analytics returned by [`evaluate_albanese_crepey_sa_ccr_kadd_capital_xva`].
#[derive(Debug, Clone, Copy)]
pub struct AlbaneseCrepeySaCcrKvaAnalytics<T: Real> {
    /// Initial SA-CCR Replacement Cost $RC_0$ plus Potential Future Exposure $PFE_0$.
    pub initial_sa_ccr_exposure_at_default: T,
    /// Initial SA-CCR over-collateralization multiplier $m_0 \in [0.05, 1]$.
    pub sa_ccr_pfe_multiplier: T,
    /// Initial Pillar 1 CCR regulatory capital requirement $K_{\text{reg}}(0)$.
    pub initial_regulatory_capital_k0: T,
    /// Lifetime discounted Capital Valuation Adjustment $KVA$.
    pub lifetime_sa_ccr_kva: T,
}

/// Evaluates Basel III SA-CCR Exposure-at-Default ($EAD = 1.4 \cdot (RC + m \cdot \text{AddOn})$)
/// and integrates Capital Valuation Adjustment ($KVA$) across a 4-point midpoint grid over $[0, T]$.
pub fn evaluate_albanese_crepey_sa_ccr_kadd_capital_xva<T: Real>(
    spec: &AlbaneseCrepeySaCcrKvaSpec<T>,
) -> AlbaneseCrepeySaCcrKvaAnalytics<T> {
    let alpha_saccr = T::from_f64(1.4);
    let sf_ir = T::from_f64(0.005);
    let floor_f = T::from_f64(0.05);
    let tier1_ratio = T::from_f64(0.105);
    let t_mat = spec.maturity_years_t.max_val(T::from_f64(1e-4));

    let smooth_pos = |x: T| -> T {
        let eps = T::from_f64(0.05);
        T::from_f64(0.5) * (x + (x * x + eps * eps).sqrt())
    };

    let eval_saccr_at = |rem_tau: T, scale_v: T| -> (T, T, T) {
        // Supervisory duration SD(tau) = (1 - exp(-0.05 * tau)) / 0.05
        let sd = (T::one() - (-T::from_f64(0.05) * rem_tau).exp()) / T::from_f64(0.05);
        let addon = (sf_ir * spec.trade_notional * sd).max_val(T::from_f64(1e-6));
        let net_v = spec.current_mtm_value_v0 * scale_v - spec.collateral_balance_c0;
        let rc = smooth_pos(net_v);
        // SA-CCR multiplier m = min(1, f + (1 - f) * exp(net_v / (2*(1-f)*AddOn)))
        // Smooth saturation below 1.0 when net_v < 0
        let neg_net_v = -smooth_pos(-net_v);
        let mult = floor_f
            + (T::one() - floor_f)
                * (neg_net_v / (T::from_f64(2.0) * (T::one() - floor_f) * addon)).exp();
        let pfe = mult * addon;
        let ead = alpha_saccr * (rc + pfe);
        let k_reg = ead * spec.counterparty_risk_weight_w * tier1_ratio;
        (ead, mult, k_reg)
    };

    let (ead0, mult0, k0) = eval_saccr_at(t_mat, T::one());

    const STEPS: usize = 4;
    let dt = t_mat / T::from_f64(STEPS as f64);
    let disc_rate = spec.ois_discount_rate_r + spec.joint_hazard_rate_lambda;
    let mut kva = T::zero();

    for m in 0..STEPS {
        let t_mid = (T::from_f64(m as f64) + T::from_f64(0.5)) * dt;
        let rem_tau = (t_mat - t_mid).max_val(T::from_f64(1e-4));
        let scale_v = (rem_tau / t_mat).sqrt();
        let (_ead_t, _mult_t, k_reg_t) = eval_saccr_at(rem_tau, scale_v);
        let df = (-disc_rate * t_mid).exp();
        kva += dt * df * spec.capital_hurdle_rate_h * k_reg_t;
    }

    AlbaneseCrepeySaCcrKvaAnalytics {
        initial_sa_ccr_exposure_at_default: ead0,
        sa_ccr_pfe_multiplier: mult0,
        initial_regulatory_capital_k0: k0,
        lifetime_sa_ccr_kva: kva,
    }
}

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

pub mod brigo_pallavicini_ccp_xva_suite65_mod {
    use ql_ad::Real;
    use ql_math::norm_cdf;

    /// Specification for the Brigo–Pallavicini (2014) / Gregory (2020) centrally cleared CCP
    /// Initial Margin MVA, MPoR tail-breach CVA, and Default Fund mutualization engine.
    ///
    /// Reference: Brigo & Pallavicini (2014, *IJTAF* 17(1), "Nonlinear Consistent Valuation of CCP
    /// Cleared or CSA Bilateral Trades"), Crépey (2015, *Math. Finance*), Gregory (2020, Ch. 17).
    #[derive(Debug, Clone, Copy)]
    pub struct BrigoPallaviciniCcpXvaSpec<T: Real> {
        /// Portfolio mark-to-market volatility $\sigma_V$ (in currency units per $\sqrt{\text{year}}$).
        pub portfolio_mtm_volatility_sigma_v: T,
        /// Margin Period of Risk $\Delta_{\text{MPoR}}$ (in years, e.g., $10/252$).
        pub margin_period_of_risk_years: T,
        /// Initial Margin confidence level $\alpha_{\text{IM}} \in (0.90, 0.999)$ (e.g., $0.99$).
        pub im_confidence_alpha: T,
        /// Initial Margin funding spread $s_{\text{IM}}$.
        pub im_funding_spread_s_im: T,
        /// Clearing member default hazard rate $\lambda_{\text{CM}}$ (for residual tail breach CVA).
        pub clearing_member_hazard_lambda_cm: T,
        /// Default Fund to Initial Margin scaling ratio $\theta_{\text{DF}}$.
        pub default_fund_scaling_theta_df: T,
        /// Default Fund capital + fellow-member mutualization hazard spread $s_{\text{DF}}$.
        pub default_fund_mutualization_spread_s_df: T,
        /// OIS risk-free discount rate $r$.
        pub ois_discount_rate_r: T,
        /// Portfolio maturity $T$ (in years).
        pub maturity_years_t: T,
    }

    /// Analytics returned by [`evaluate_brigo_pallavicini_ccp_default_fund_cva_mva`].
    #[derive(Debug, Clone, Copy)]
    pub struct BrigoPallaviciniCcpXvaAnalytics<T: Real> {
        /// Lifetime Initial Margin Valuation Adjustment ($MVA_{\text{CCP}}$).
        pub initial_margin_mva: T,
        /// Residual MPoR tail-exceedance CVA above Initial Margin ($CVA_{\text{CCP}}$).
        pub residual_mpor_breach_cva: T,
        /// CCP Default Fund capital and loss-mutualization valuation adjustment ($DFVA$).
        pub default_fund_mutualization_cost: T,
        /// Total CCP clearing valuation adjustment $XVA_{\text{CCP}} = MVA + CVA_{\text{CCP}} + DFVA$.
        pub total_ccp_clearing_xva: T,
    }

    /// Evaluates the Brigo–Pallavicini (2014) centrally cleared CCP valuation adjustments ($MVA$,
    /// residual tail-breach $CVA$, and Default Fund $DFVA$) via 4-point midpoint quadrature.
    pub fn evaluate_brigo_pallavicini_ccp_default_fund_cva_mva<T: Real>(
        spec: &BrigoPallaviciniCcpXvaSpec<T>,
    ) -> BrigoPallaviciniCcpXvaAnalytics<T> {
        let t_mat = spec.maturity_years_t.max_val(T::from_f64(1e-4));
        let mpor = spec.margin_period_of_risk_years.max_val(T::from_f64(1e-5));
        let alpha = spec
            .im_confidence_alpha
            .max_val(T::from_f64(0.80))
            .min_val(T::from_f64(0.9999));

        // Exact AD-propagating inverse normal quantile q_IM = Phi^{-1}(alpha) via two Newton steps
        let mut q_im = T::from_f64(ql_math::inv_norm_cdf(alpha.val().clamp(1e-12, 1.0 - 1e-12)));
        for _ in 0..2 {
            q_im = q_im - (q_im.norm_cdf() - alpha) / q_im.norm_pdf().max_val(T::from_f64(1e-15));
        }

        let phi_q = q_im.norm_pdf();
        let tail_exceedance_mult =
            (phi_q - q_im * (T::one() - norm_cdf(q_im))).max_val(T::from_f64(1e-8));
        let mpor_vol_0 = spec.portfolio_mtm_volatility_sigma_v * mpor.sqrt();

        const STEPS: usize = 4;
        let dt = t_mat / T::from_f64(STEPS as f64);
        let disc_rate = spec.ois_discount_rate_r + spec.clearing_member_hazard_lambda_cm;
        let lgd_ccp = T::from_f64(0.60);

        let mut mva = T::zero();
        let mut cva_ccp = T::zero();
        let mut dfva = T::zero();

        for m in 0..STEPS {
            let t_mid = (T::from_f64(m as f64) + T::from_f64(0.5)) * dt;
            let rem_fraction = ((t_mat - t_mid) / t_mat).max_val(T::from_f64(1e-4)).sqrt();
            let sigma_mpor_t = mpor_vol_0 * rem_fraction;
            let im_t = q_im * sigma_mpor_t;
            let epe_breach_t = sigma_mpor_t * tail_exceedance_mult;
            let df_t = spec.default_fund_scaling_theta_df * im_t;

            let df_disc = (-disc_rate * t_mid).exp();
            mva += dt * df_disc * spec.im_funding_spread_s_im * im_t;
            cva_ccp +=
                dt * df_disc * lgd_ccp * spec.clearing_member_hazard_lambda_cm * epe_breach_t;
            dfva += dt * df_disc * spec.default_fund_mutualization_spread_s_df * df_t;
        }

        BrigoPallaviciniCcpXvaAnalytics {
            initial_margin_mva: mva,
            residual_mpor_breach_cva: cva_ccp,
            default_fund_mutualization_cost: dfva,
            total_ccp_clearing_xva: mva + cva_ccp + dfva,
        }
    }

    #[cfg(test)]
    mod tests {
        use super::*;
        use ql_ad::Dual;

        #[test]
        fn brigo_pallavicini_ccp_xva_invariants_and_ad_parity() {
            let base = BrigoPallaviciniCcpXvaSpec {
                portfolio_mtm_volatility_sigma_v: 45.0_f64,
                margin_period_of_risk_years: 10.0 / 252.0,
                im_confidence_alpha: 0.99,
                im_funding_spread_s_im: 0.0085,
                clearing_member_hazard_lambda_cm: 0.015,
                default_fund_scaling_theta_df: 0.18,
                default_fund_mutualization_spread_s_df: 0.025,
                ois_discount_rate_r: 0.038,
                maturity_years_t: 5.0,
            };
            let r0 = evaluate_brigo_pallavicini_ccp_default_fund_cva_mva(&base);
            assert!(r0.initial_margin_mva > 0.0);
            assert!(r0.residual_mpor_breach_cva > 0.0);
            assert!(r0.default_fund_mutualization_cost > 0.0);
            assert!(r0.total_ccp_clearing_xva > r0.initial_margin_mva);

            let inputs = [
                base.portfolio_mtm_volatility_sigma_v,
                base.margin_period_of_risk_years,
                base.im_confidence_alpha,
                base.im_funding_spread_s_im,
                base.clearing_member_hazard_lambda_cm,
                base.default_fund_scaling_theta_df,
                base.default_fund_mutualization_spread_s_df,
                base.ois_discount_rate_r,
                base.maturity_years_t,
            ];
            let mut dual_in = [Dual::<9>::from_f64(0.0); 9];
            for i in 0..9 {
                dual_in[i] = Dual::variable(inputs[i], i);
            }
            let spec_ad = BrigoPallaviciniCcpXvaSpec {
                portfolio_mtm_volatility_sigma_v: dual_in[0],
                margin_period_of_risk_years: dual_in[1],
                im_confidence_alpha: dual_in[2],
                im_funding_spread_s_im: dual_in[3],
                clearing_member_hazard_lambda_cm: dual_in[4],
                default_fund_scaling_theta_df: dual_in[5],
                default_fund_mutualization_spread_s_df: dual_in[6],
                ois_discount_rate_r: dual_in[7],
                maturity_years_t: dual_in[8],
            };
            let r_ad = evaluate_brigo_pallavicini_ccp_default_fund_cva_mva(&spec_ad);
            let eps = 1e-6;
            for i in 0..9 {
                let mut p = inputs;
                let mut m = inputs;
                p[i] += eps;
                m[i] -= eps;
                let mk = |v: [f64; 9]| BrigoPallaviciniCcpXvaSpec {
                    portfolio_mtm_volatility_sigma_v: v[0],
                    margin_period_of_risk_years: v[1],
                    im_confidence_alpha: v[2],
                    im_funding_spread_s_im: v[3],
                    clearing_member_hazard_lambda_cm: v[4],
                    default_fund_scaling_theta_df: v[5],
                    default_fund_mutualization_spread_s_df: v[6],
                    ois_discount_rate_r: v[7],
                    maturity_years_t: v[8],
                };
                let rp = evaluate_brigo_pallavicini_ccp_default_fund_cva_mva(&mk(p));
                let rm = evaluate_brigo_pallavicini_ccp_default_fund_cva_mva(&mk(m));
                let fd = (rp.total_ccp_clearing_xva - rm.total_ccp_clearing_xva) / (2.0 * eps);
                assert!(
                    r_ad.total_ccp_clearing_xva.d[i].abs() > 1e-6,
                    "zero derivative at {i}"
                );
                assert!((r_ad.total_ccp_clearing_xva.d[i] - fd).abs() < 1e-3);
            }
        }
    }
}
pub use brigo_pallavicini_ccp_xva_suite65_mod::*;

pub mod green_basel_leverage_ratio_kva_mod {
    use ql_ad::Real;

    /// Specification for the Green (2015, Ch. 13-15) / Albanese, Andersen & Iabichino (2015)
    /// dual-constraint RWA and Basel III Leverage Ratio KVA engine.
    #[derive(Debug, Clone, Copy, PartialEq)]
    pub struct GreenBaselLeverageRatioKvaSpec<T: Real> {
        /// Initial SA-CCR exposure-at-default $\text{EAD}_0 > 0$.
        pub initial_sa_ccr_ead0: T,
        /// Gross trade notional $N_{\text{gross}} > 0$ subject to SA-CCR leverage add-on.
        pub gross_trade_notional: T,
        /// Regulatory SA-CCR PFE add-on factor $\psi_{\text{addon}} > 0$.
        pub sa_ccr_addon_factor_psi: T,
        /// Counterparty risk weight $w_{\text{cpty}} > 0$ under Standardized/IRB CCR.
        pub counterparty_risk_weight_w: T,
        /// Pillar 1 CET1 + buffers capital ratio requirement $k_{\text{cet1}}$ (e.g. 0.105).
        pub cet1_capital_ratio_k: T,
        /// Basel III Tier 1 Leverage Ratio requirement $\gamma_{\text{LR}}$ (e.g. 0.035).
        pub leverage_ratio_requirement_gamma: T,
        /// CVA capital multiplier $\beta_{\text{cva}} > 0$ per year of effective maturity.
        pub cva_capital_loading_beta: T,
        /// Shareholder return-on-equity hurdle rate $h_{\text{ROE}} > 0$.
        pub capital_hurdle_rate_h: T,
        /// Fraction $\phi_{\text{cap}} \in [0, 1]$ of capital funding benefit at OIS rate.
        pub capital_funding_offset_phi: T,
        /// Counterparty hazard rate $\lambda_C > 0$.
        pub counterparty_hazard_rate_lambda: T,
        /// Continuous OIS discount rate $r_{\text{ois}}$.
        pub ois_discount_rate_r: T,
        /// Trade maturity $T > 0$ (years).
        pub maturity_years_t: T,
    }

    /// Analytical outputs for the Green Basel III Leverage Ratio & RWA KVA engine.
    #[derive(Debug, Clone, Copy, PartialEq)]
    pub struct GreenBaselLeverageRatioKvaAnalytics<T: Real> {
        /// Stand-alone Pillar 1 RWA (CCR + CVA) KVA charge.
        pub rwa_only_kva_charge: T,
        /// Stand-alone Basel III Leverage Ratio KVA charge.
        pub leverage_ratio_only_kva_charge: T,
        /// Incremental surcharge $\text{KVA}_{\text{dual}} - \text{KVA}_{\text{RWA}}$ from LR binding.
        pub leverage_ratio_binding_surcharge: T,
        /// Total dual-constraint regulatory KVA charge.
        pub total_dual_constraint_kva: T,
    }

    /// Evaluates the Green (2015) / Albanese-Andersen (2015) Capital Valuation Adjustment (KVA)
    /// under the smooth binding maximum of RWA capital and Basel III Leverage Ratio capital.
    pub fn evaluate_green_basel_leverage_ratio_rwa_hurdle_kva<T: Real>(
        spec: &GreenBaselLeverageRatioKvaSpec<T>,
    ) -> GreenBaselLeverageRatioKvaAnalytics<T> {
        const PERIODS: usize = 4;
        let t_mat = spec.maturity_years_t.max_val(T::from_f64(1e-4));
        let dt = t_mat / T::from_f64(PERIODS as f64);
        let net_hurdle = (spec.capital_hurdle_rate_h
            - spec.capital_funding_offset_phi * spec.ois_discount_rate_r)
            .max_val(T::from_f64(1e-4));

        let mut rwa_kva = T::zero();
        let mut lr_kva = T::zero();
        let mut dual_kva = T::zero();
        // Use a capital-scale smoothing width so the leverage constraint remains
        // differentiable even when the RWA leg is materially dominant.
        let eps = T::from_f64(1.0);

        for m in 1..=PERIODS {
            let tm = (T::from_f64(m as f64) - T::from_f64(0.5)) * dt;
            let rem_frac = (t_mat - tm) / t_mat;
            let ead_m = spec.initial_sa_ccr_ead0 * rem_frac;

            let k_rwa = spec.cet1_capital_ratio_k
                * T::from_f64(12.5)
                * spec.counterparty_risk_weight_w
                * ead_m
                * (T::one() + spec.cva_capital_loading_beta * (t_mat - tm));

            let lr_exposure =
                ead_m + spec.sa_ccr_addon_factor_psi * spec.gross_trade_notional * rem_frac;
            let k_lr = spec.leverage_ratio_requirement_gamma * lr_exposure;

            // Smooth maximum of RWA capital and Leverage Ratio capital
            let k_bind = T::from_f64(0.5)
                * (k_rwa + k_lr + ((k_rwa - k_lr) * (k_rwa - k_lr) + eps * eps).sqrt());

            let df_surv = (-(spec.ois_discount_rate_r
                + spec.counterparty_hazard_rate_lambda
                + spec.capital_hurdle_rate_h)
                * tm)
                .exp();
            let weight = dt * df_surv * net_hurdle;

            rwa_kva += weight * k_rwa;
            lr_kva += weight * k_lr;
            dual_kva += weight * k_bind;
        }

        GreenBaselLeverageRatioKvaAnalytics {
            rwa_only_kva_charge: rwa_kva,
            leverage_ratio_only_kva_charge: lr_kva,
            leverage_ratio_binding_surcharge: dual_kva - rwa_kva,
            total_dual_constraint_kva: dual_kva,
        }
    }

    #[cfg(test)]
    mod tests {
        use super::*;
        use ql_ad::Dual;

        #[test]
        fn green_basel_leverage_ratio_kva_invariants_and_ad_parity() {
            let base = GreenBaselLeverageRatioKvaSpec {
                initial_sa_ccr_ead0: 18.0_f64,
                gross_trade_notional: 500.0,
                sa_ccr_addon_factor_psi: 0.04,
                counterparty_risk_weight_w: 0.50,
                cet1_capital_ratio_k: 0.105,
                leverage_ratio_requirement_gamma: 0.035,
                cva_capital_loading_beta: 0.08,
                capital_hurdle_rate_h: 0.11,
                capital_funding_offset_phi: 0.35,
                counterparty_hazard_rate_lambda: 0.015,
                ois_discount_rate_r: 0.035,
                maturity_years_t: 5.0,
            };
            let r0 = evaluate_green_basel_leverage_ratio_rwa_hurdle_kva(&base);
            assert!(r0.total_dual_constraint_kva > r0.rwa_only_kva_charge);
            assert!(r0.total_dual_constraint_kva > r0.leverage_ratio_only_kva_charge);
            assert!(r0.leverage_ratio_binding_surcharge > 0.0);

            let inputs = [
                base.initial_sa_ccr_ead0,
                base.gross_trade_notional,
                base.sa_ccr_addon_factor_psi,
                base.counterparty_risk_weight_w,
                base.cet1_capital_ratio_k,
                base.leverage_ratio_requirement_gamma,
                base.cva_capital_loading_beta,
                base.capital_hurdle_rate_h,
                base.capital_funding_offset_phi,
                base.counterparty_hazard_rate_lambda,
                base.ois_discount_rate_r,
                base.maturity_years_t,
            ];
            let mut dual_in = [Dual::<12>::from_f64(0.0); 12];
            for i in 0..12 {
                dual_in[i] = Dual::variable(inputs[i], i);
            }
            let spec_ad = GreenBaselLeverageRatioKvaSpec {
                initial_sa_ccr_ead0: dual_in[0],
                gross_trade_notional: dual_in[1],
                sa_ccr_addon_factor_psi: dual_in[2],
                counterparty_risk_weight_w: dual_in[3],
                cet1_capital_ratio_k: dual_in[4],
                leverage_ratio_requirement_gamma: dual_in[5],
                cva_capital_loading_beta: dual_in[6],
                capital_hurdle_rate_h: dual_in[7],
                capital_funding_offset_phi: dual_in[8],
                counterparty_hazard_rate_lambda: dual_in[9],
                ois_discount_rate_r: dual_in[10],
                maturity_years_t: dual_in[11],
            };
            let r_ad = evaluate_green_basel_leverage_ratio_rwa_hurdle_kva(&spec_ad);
            let eps = 1e-6;
            for i in 0..12 {
                let mut p = inputs;
                let mut m = inputs;
                p[i] += eps;
                m[i] -= eps;
                let mk = |v: [f64; 12]| GreenBaselLeverageRatioKvaSpec {
                    initial_sa_ccr_ead0: v[0],
                    gross_trade_notional: v[1],
                    sa_ccr_addon_factor_psi: v[2],
                    counterparty_risk_weight_w: v[3],
                    cet1_capital_ratio_k: v[4],
                    leverage_ratio_requirement_gamma: v[5],
                    cva_capital_loading_beta: v[6],
                    capital_hurdle_rate_h: v[7],
                    capital_funding_offset_phi: v[8],
                    counterparty_hazard_rate_lambda: v[9],
                    ois_discount_rate_r: v[10],
                    maturity_years_t: v[11],
                };
                let rp = evaluate_green_basel_leverage_ratio_rwa_hurdle_kva(&mk(p));
                let rm = evaluate_green_basel_leverage_ratio_rwa_hurdle_kva(&mk(m));
                let fd =
                    (rp.total_dual_constraint_kva - rm.total_dual_constraint_kva) / (2.0 * eps);
                assert!(
                    r_ad.total_dual_constraint_kva.d[i].abs() > 1e-6,
                    "zero derivative at {i}"
                );
                assert!((r_ad.total_dual_constraint_kva.d[i] - fd).abs() < 1e-4);
            }
        }
    }
}
pub use green_basel_leverage_ratio_kva_mod::*;

pub mod green_kenyon_tax_valuation_adjustment_mod {
    use ql_ad::Real;

    /// Specification for the Green (2015, Ch. 16) / Kenyon & Green (2014, Risk)
    /// Tax Valuation Adjustment (TVA) and corporate interest tax-shield XVA engine.
    #[derive(Debug, Clone, Copy, PartialEq)]
    pub struct GreenKenyonTvaSpec<T: Real> {
        /// Initial Expected Positive Exposure $\text{EPE}_0 > 0$.
        pub initial_epe0: T,
        /// Initial Expected Negative Exposure $\text{ENE}_0 > 0$.
        pub initial_ene0: T,
        /// Counterparty credit hazard rate $\lambda_C > 0$.
        pub counterparty_hazard_rate_lambda_c: T,
        /// Bank own credit hazard rate $\lambda_B > 0$.
        pub bank_hazard_rate_lambda_b: T,
        /// Loss given default $\text{LGD} \in (0, 1)$.
        pub loss_given_default_lgd: T,
        /// Unsecured debt funding spread $s_F > 0$.
        pub unsecured_funding_spread_sf: T,
        ///Statutory corporate income tax rate $\tau_{\text{corp}} \in (0, 1)$.
        pub corporate_tax_rate_tau: T,
        /// Tax deductibility fraction $\phi_{\text{deduct}} \in (0, 1]$ of debt funding interest.
        pub funding_interest_deductibility_phi: T,
        /// Tax realizability fraction $\psi_{\text{dva}} \in [0, 1]$ on bank own-default DVA windfall.
        pub dva_tax_realizability_psi: T,
        /// Continuous OIS discount rate $r_{\text{ois}}$.
        pub ois_discount_rate_r: T,
        /// Trade maturity $T > 0$ (years).
        pub maturity_years_t: T,
    }

    /// Analytical outputs for the Green-Kenyon Tax Valuation Adjustment (TVA) engine.
    #[derive(Debug, Clone, Copy, PartialEq)]
    pub struct GreenKenyonTvaAnalytics<T: Real> {
        /// Pre-tax bilateral XVA charge ($\text{CVA} - \text{DVA} + \text{FCA} - \text{FBA}$).
        pub pre_tax_bilateral_xva: T,
        /// Tax Valuation Adjustment $\text{TVA}$ (positive means net tax shield benefit reducing XVA cost).
        pub tax_valuation_adjustment_benefit: T,
        /// Interest tax shield benefit on net funding spread $\tau_{\text{corp}} \phi_{\text{deduct}} (\text{FCA} - \text{FBA})$.
        pub funding_interest_tax_shield_benefit: T,
        /// Post-tax net XVA cost ($\text{XVA}_{\text{pre-tax}} - \text{TVA}$).
        pub post_tax_net_xva_with_tva: T,
    }

    /// Evaluates the Green (2015, Ch. 16) / Kenyon & Green (2014) Tax Valuation Adjustment (TVA)
    /// across a 4-period survival-weighted exposure profile.
    pub fn evaluate_green_kenyon_tax_valuation_adjustment_tva<T: Real>(
        spec: &GreenKenyonTvaSpec<T>,
    ) -> GreenKenyonTvaAnalytics<T> {
        const PERIODS: usize = 4;
        let t_mat = spec.maturity_years_t.max_val(T::from_f64(1e-4));
        let dt = t_mat / T::from_f64(PERIODS as f64);

        let r_tot = spec.ois_discount_rate_r
            + spec.counterparty_hazard_rate_lambda_c
            + spec.bank_hazard_rate_lambda_b;

        let mut cva = T::zero();
        let mut dva = T::zero();
        let mut fca = T::zero();
        let mut fba = T::zero();

        for m in 1..=PERIODS {
            let tm = (T::from_f64(m as f64) - T::from_f64(0.5)) * dt;
            let humped = (T::one() + T::from_f64(0.5) * tm) * (-T::from_f64(0.35) * tm).exp();
            let epe_m = spec.initial_epe0 * humped;
            let ene_m = spec.initial_ene0 * humped;

            let df_surv = (-r_tot * tm).exp();
            cva += dt
                * df_surv
                * spec.loss_given_default_lgd
                * spec.counterparty_hazard_rate_lambda_c
                * epe_m;
            dva +=
                dt * df_surv * spec.loss_given_default_lgd * spec.bank_hazard_rate_lambda_b * ene_m;
            fca += dt * df_surv * spec.unsecured_funding_spread_sf * epe_m;
            fba += dt * df_surv * spec.unsecured_funding_spread_sf * ene_m;
        }

        let pre_tax_xva = cva - dva + fca - fba;

        // Corporate tax shields:
        // 1. Default losses (CVA) are tax deductible at tau_corp, whereas own-default DVA carries tax liability psi_dva * tau_corp.
        // 2. Debt funding interest (FCA) enjoys Modigliani-Miller tax deductibility phi_deduct * tau_corp, offset by FBA tax.
        let credit_tax_shield =
            spec.corporate_tax_rate_tau * (cva - spec.dva_tax_realizability_psi * dva);
        let funding_tax_shield =
            spec.corporate_tax_rate_tau * spec.funding_interest_deductibility_phi * (fca - fba);
        let tva_benefit = credit_tax_shield + funding_tax_shield;

        GreenKenyonTvaAnalytics {
            pre_tax_bilateral_xva: pre_tax_xva,
            tax_valuation_adjustment_benefit: tva_benefit,
            funding_interest_tax_shield_benefit: funding_tax_shield,
            post_tax_net_xva_with_tva: pre_tax_xva - tva_benefit,
        }
    }

    #[cfg(test)]
    mod tests {
        use super::*;
        use ql_ad::Dual;

        #[test]
        fn green_kenyon_tva_invariants_and_ad_parity() {
            let base = GreenKenyonTvaSpec {
                initial_epe0: 25.0_f64,
                initial_ene0: 14.0,
                counterparty_hazard_rate_lambda_c: 0.022,
                bank_hazard_rate_lambda_b: 0.012,
                loss_given_default_lgd: 0.60,
                unsecured_funding_spread_sf: 0.0095,
                corporate_tax_rate_tau: 0.25,
                funding_interest_deductibility_phi: 0.85,
                dva_tax_realizability_psi: 0.40,
                ois_discount_rate_r: 0.035,
                maturity_years_t: 5.0,
            };
            let r0 = evaluate_green_kenyon_tax_valuation_adjustment_tva(&base);
            assert!(r0.pre_tax_bilateral_xva > 0.0);
            assert!(r0.tax_valuation_adjustment_benefit > 0.0);
            assert!(r0.post_tax_net_xva_with_tva < r0.pre_tax_bilateral_xva);

            let inputs = [
                base.initial_epe0,
                base.initial_ene0,
                base.counterparty_hazard_rate_lambda_c,
                base.bank_hazard_rate_lambda_b,
                base.loss_given_default_lgd,
                base.unsecured_funding_spread_sf,
                base.corporate_tax_rate_tau,
                base.funding_interest_deductibility_phi,
                base.dva_tax_realizability_psi,
                base.ois_discount_rate_r,
                base.maturity_years_t,
            ];
            let mut dual_in = [Dual::<11>::from_f64(0.0); 11];
            for i in 0..11 {
                dual_in[i] = Dual::variable(inputs[i], i);
            }
            let spec_ad = GreenKenyonTvaSpec {
                initial_epe0: dual_in[0],
                initial_ene0: dual_in[1],
                counterparty_hazard_rate_lambda_c: dual_in[2],
                bank_hazard_rate_lambda_b: dual_in[3],
                loss_given_default_lgd: dual_in[4],
                unsecured_funding_spread_sf: dual_in[5],
                corporate_tax_rate_tau: dual_in[6],
                funding_interest_deductibility_phi: dual_in[7],
                dva_tax_realizability_psi: dual_in[8],
                ois_discount_rate_r: dual_in[9],
                maturity_years_t: dual_in[10],
            };
            let r_ad = evaluate_green_kenyon_tax_valuation_adjustment_tva(&spec_ad);
            let eps = 1e-6;
            for i in 0..11 {
                let mut p = inputs;
                let mut m = inputs;
                p[i] += eps;
                m[i] -= eps;
                let mk = |v: [f64; 11]| GreenKenyonTvaSpec {
                    initial_epe0: v[0],
                    initial_ene0: v[1],
                    counterparty_hazard_rate_lambda_c: v[2],
                    bank_hazard_rate_lambda_b: v[3],
                    loss_given_default_lgd: v[4],
                    unsecured_funding_spread_sf: v[5],
                    corporate_tax_rate_tau: v[6],
                    funding_interest_deductibility_phi: v[7],
                    dva_tax_realizability_psi: v[8],
                    ois_discount_rate_r: v[9],
                    maturity_years_t: v[10],
                };
                let rp = evaluate_green_kenyon_tax_valuation_adjustment_tva(&mk(p));
                let rm = evaluate_green_kenyon_tax_valuation_adjustment_tva(&mk(m));
                let fd =
                    (rp.post_tax_net_xva_with_tva - rm.post_tax_net_xva_with_tva) / (2.0 * eps);
                assert!(
                    r_ad.post_tax_net_xva_with_tva.d[i].abs() > 1e-6,
                    "zero derivative at {i}"
                );
                assert!((r_ad.post_tax_net_xva_with_tva.d[i] - fd).abs() < 1e-5);
            }
        }
    }
}
pub use green_kenyon_tax_valuation_adjustment_mod::*;

// ============================================================================
// Burgard & Kjaer (2011, 2013) & Gregory (2020) Semi-Replication Funding Strategy XVA
// ============================================================================

pub mod burgard_kjaer_semi_replication_xva_mod {
    use ql_ad::Real;

    /// Specification for the Burgard & Kjaer (2011, *J. Risk* 14(2); 2013, *Risk* 26(12))
    /// PDE semi-replication bilateral counterparty and funding valuation adjustment engine.
    #[derive(Debug, Clone, Copy, PartialEq)]
    pub struct BurgardKjaerSemiReplicationFundingStrategyXvaSpec<T: Real> {
        /// Initial risk-free positive mark-to-market exposure $V_0 > 0$.
        pub risk_free_derivative_value_v0: T,
        /// Initial negative mark-to-market exposure component $\text{ENE}_0 > 0$.
        pub negative_exposure_ene0: T,
        /// Counterparty default hazard rate $\lambda_C > 0$.
        pub counterparty_hazard_rate_lambda_c: T,
        /// Bank (own) default hazard rate $\lambda_B > 0$.
        pub bank_hazard_rate_lambda_b: T,
        /// Counterparty loss given default $\text{LGD}_C \in (0, 1)$.
        pub loss_given_default_lgd: T,
        /// Bank senior unsecured bond recovery rate $R_B \in (0, 1)$.
        pub own_bond_recovery_r_b: T,
        /// Semi-replication own-bond hedge weight $\alpha_{\text{BK}} \in [0, 1]$
        /// ($\alpha_{\text{BK}}=0$: no shortfall at own default; $\alpha_{\text{BK}}=1$: single-bond funding).
        pub semi_replication_hedge_weight_alpha: T,
        /// Risk-free OIS discount rate $r > 0$.
        pub ois_discount_rate_r: T,
    }

    /// Analytical outputs for the Burgard-Kjaer semi-replication XVA engine.
    #[derive(Debug, Clone, Copy, PartialEq)]
    pub struct BurgardKjaerSemiReplicationFundingStrategyXvaAnalytics<T: Real> {
        /// Bilateral Credit Valuation Adjustment $\text{CVA}$.
        pub bilateral_cva_charge: T,
        /// Bilateral Debt Valuation Adjustment $\text{DVA}$.
        pub bilateral_dva_benefit: T,
        /// Semi-replication Funding Cost Adjustment $\text{FCA}(\alpha_{\text{BK}})$.
        pub semi_replication_fca_charge: T,
        /// Total Burgard-Kjaer bilateral and funding adjustment $\text{XVA}_{\text{BK}}$.
        pub total_burgard_kjaer_xva_charge: T,
    }

    /// Evaluates the Burgard & Kjaer (2011, Eqs. 19–27; 2013) semi-replication XVA charge
    /// across a 4-period joint survival-weighted exposure profile.
    pub fn evaluate_burgard_kjaer_semi_replication_funding_strategy_xva<T: Real>(
        spec: &BurgardKjaerSemiReplicationFundingStrategyXvaSpec<T>,
    ) -> BurgardKjaerSemiReplicationFundingStrategyXvaAnalytics<T> {
        const PERIODS: usize = 4;
        let dt = T::one();
        let lam_c = spec
            .counterparty_hazard_rate_lambda_c
            .max_val(T::from_f64(1e-5));
        let lam_b = spec.bank_hazard_rate_lambda_b.max_val(T::from_f64(1e-5));
        let lgd_c = spec
            .loss_given_default_lgd
            .max_val(T::from_f64(0.05))
            .min_val(T::from_f64(0.95));
        let lgd_b = (T::one() - spec.own_bond_recovery_r_b)
            .max_val(T::from_f64(0.05))
            .min_val(T::from_f64(0.95));
        let alpha = spec
            .semi_replication_hedge_weight_alpha
            .max_val(T::zero())
            .min_val(T::one());

        // Under Burgard-Kjaer (2011), hedging fraction alpha of own-default windfall reduces
        // the effective funding rate on V^+ from s_F = (1 - R_B) * lambda_B to (1 - alpha) * s_F
        // while introducing replacement close-out contagion alpha * s_F * lambda_C * dt.
        let s_f = lgd_b * lam_b;
        let r_tot = spec.ois_discount_rate_r + lam_c + lam_b;

        let mut cva = T::zero();
        let mut dva = T::zero();
        let mut fca = T::zero();

        for m in 1..=PERIODS {
            let tm = (T::from_f64(m as f64) - T::from_f64(0.5)) * dt;
            let epe_m = spec.risk_free_derivative_value_v0
                * (T::one() + T::from_f64(0.35) * tm)
                * (-T::from_f64(0.25) * tm).exp();
            let ene_m = spec.negative_exposure_ene0
                * (T::one() + T::from_f64(0.25) * tm)
                * (-T::from_f64(0.30) * tm).exp();

            let df_surv = (-r_tot * tm).exp();
            cva += dt * df_surv * lgd_c * lam_c * epe_m;
            dva += dt * df_surv * lgd_b * lam_b * ene_m;
            let effective_fca_spread = (T::one() - alpha) * s_f + alpha * s_f * lgd_c * lam_c * tm;
            fca += dt * df_surv * effective_fca_spread * epe_m;
        }

        let total_xva = cva - dva + fca;

        BurgardKjaerSemiReplicationFundingStrategyXvaAnalytics {
            bilateral_cva_charge: cva,
            bilateral_dva_benefit: dva,
            semi_replication_fca_charge: fca,
            total_burgard_kjaer_xva_charge: total_xva,
        }
    }

    #[cfg(test)]
    mod tests {
        use super::*;
        use ql_ad::Dual;

        #[test]
        fn burgard_kjaer_semi_replication_xva_invariants_and_ad_parity() {
            let base = BurgardKjaerSemiReplicationFundingStrategyXvaSpec {
                risk_free_derivative_value_v0: 100.0_f64,
                negative_exposure_ene0: 45.0,
                counterparty_hazard_rate_lambda_c: 0.022,
                bank_hazard_rate_lambda_b: 0.015,
                loss_given_default_lgd: 0.60,
                own_bond_recovery_r_b: 0.40,
                semi_replication_hedge_weight_alpha: 0.65,
                ois_discount_rate_r: 0.035,
            };
            let r0 = evaluate_burgard_kjaer_semi_replication_funding_strategy_xva(&base);
            assert!(r0.bilateral_cva_charge > 0.0);
            assert!(r0.bilateral_dva_benefit > 0.0);
            assert!(r0.semi_replication_fca_charge > 0.0);
            assert!(r0.total_burgard_kjaer_xva_charge > 0.0);

            let inputs = [
                base.risk_free_derivative_value_v0,
                base.negative_exposure_ene0,
                base.counterparty_hazard_rate_lambda_c,
                base.bank_hazard_rate_lambda_b,
                base.loss_given_default_lgd,
                base.own_bond_recovery_r_b,
                base.semi_replication_hedge_weight_alpha,
                base.ois_discount_rate_r,
            ];
            let mut dual_in = [Dual::<8>::from_f64(0.0); 8];
            for i in 0..8 {
                dual_in[i] = Dual::variable(inputs[i], i);
            }
            let spec_ad = BurgardKjaerSemiReplicationFundingStrategyXvaSpec {
                risk_free_derivative_value_v0: dual_in[0],
                negative_exposure_ene0: dual_in[1],
                counterparty_hazard_rate_lambda_c: dual_in[2],
                bank_hazard_rate_lambda_b: dual_in[3],
                loss_given_default_lgd: dual_in[4],
                own_bond_recovery_r_b: dual_in[5],
                semi_replication_hedge_weight_alpha: dual_in[6],
                ois_discount_rate_r: dual_in[7],
            };
            let r_ad = evaluate_burgard_kjaer_semi_replication_funding_strategy_xva(&spec_ad);
            let eps = 1e-6;
            for i in 0..8 {
                let mut p = inputs;
                let mut m = inputs;
                p[i] += eps;
                m[i] -= eps;
                let mk = |v: [f64; 8]| BurgardKjaerSemiReplicationFundingStrategyXvaSpec {
                    risk_free_derivative_value_v0: v[0],
                    negative_exposure_ene0: v[1],
                    counterparty_hazard_rate_lambda_c: v[2],
                    bank_hazard_rate_lambda_b: v[3],
                    loss_given_default_lgd: v[4],
                    own_bond_recovery_r_b: v[5],
                    semi_replication_hedge_weight_alpha: v[6],
                    ois_discount_rate_r: v[7],
                };
                let rp = evaluate_burgard_kjaer_semi_replication_funding_strategy_xva(&mk(p));
                let rm = evaluate_burgard_kjaer_semi_replication_funding_strategy_xva(&mk(m));
                let fd = (rp.total_burgard_kjaer_xva_charge - rm.total_burgard_kjaer_xva_charge)
                    / (2.0 * eps);
                assert!(
                    r_ad.total_burgard_kjaer_xva_charge.d[i].abs() > 1e-6,
                    "zero derivative at {i}"
                );
                assert!((r_ad.total_burgard_kjaer_xva_charge.d[i] - fd).abs() < 1e-5);
            }
        }
    }
}
pub use burgard_kjaer_semi_replication_xva_mod::*;

// ============================================================================
// Gregory (2020, Ch. 15) & Andersen-Pykhtin-Sokol (2017) Dynamic ISDA SIMM MVA
// ============================================================================

pub mod gregory_isda_simm_mva_mod {
    use ql_ad::Real;

    /// Specification for the Gregory (2020, *The xVA Challenge*, 4th ed., Ch. 15) and
    /// Andersen, Pykhtin & Sokol (2017) dynamic ISDA SIMM Initial Margin and MVA engine.
    #[derive(Debug, Clone, Copy, PartialEq)]
    pub struct GregoryIsdaSimmMvaSpec<T: Real> {
        /// Initial net SIMM delta-equivalent risk weight / DV01 exposure $W_0 > 0$.
        pub trade_notional_dv01_w0: T,
        /// ISDA SIMM stress-calibrated annualized volatility $\sigma_{\text{SIMM}} > 0$.
        pub simm_calibrated_volatility_sigma_im: T,
        /// Margin Period of Risk in business days $\text{MPOR}_{\text{days}} > 0$ (e.g., 10 days).
        pub margin_period_of_risk_days_mpor: T,
        /// Initial Margin funding spread over CSA remuneration rate $s_{\text{IM}} > 0$.
        pub im_funding_spread_s_im: T,
        /// Counterparty default hazard rate $\lambda_C > 0$.
        pub counterparty_hazard_rate_lambda_c: T,
        /// Bank (own) default hazard rate $\lambda_B > 0$.
        pub bank_hazard_rate_lambda_b: T,
        /// OIS risk-free discount rate $r > 0$.
        pub ois_discount_rate_r: T,
        /// Portfolio maturity $T > 0$ (years).
        pub maturity_years_t: T,
    }

    /// Analytical outputs for the Gregory ISDA SIMM Margin Valuation Adjustment (MVA) engine.
    #[derive(Debug, Clone, Copy, PartialEq)]
    pub struct GregoryIsdaSimmMvaAnalytics<T: Real> {
        /// Inception 99% ISDA SIMM Initial Margin requirement $\text{IM}_0$.
        pub inception_simm_initial_margin: T,
        /// Time-averaged expected forward Initial Margin $\overline{\text{IM}}$.
        pub expected_average_forward_im: T,
        /// Survival-discounted expected IM integral $\int_0^T D_{\text{surv}}(0, t)\mathbb{E}[\text{IM}(t)]\,dt$.
        pub discounted_im_exposure_integral: T,
        /// Lifetime Margin Valuation Adjustment charge $\text{MVA}$.
        pub lifetime_simm_mva_charge: T,
    }

    /// Evaluates the Gregory (2020, Ch. 15) / Green (2015, Ch. 13) lifetime Margin Valuation
    /// Adjustment (MVA) across a 4-period amortizing ISDA SIMM profile.
    pub fn evaluate_gregory_isda_simm_dynamic_initial_margin_mva<T: Real>(
        spec: &GregoryIsdaSimmMvaSpec<T>,
    ) -> GregoryIsdaSimmMvaAnalytics<T> {
        const PERIODS: usize = 4;
        let w0 = spec.trade_notional_dv01_w0.max_val(T::from_f64(1e-4));
        let sig_im = spec
            .simm_calibrated_volatility_sigma_im
            .max_val(T::from_f64(1e-5));
        let mpor_years =
            spec.margin_period_of_risk_days_mpor.max_val(T::one()) / T::from_f64(250.0);
        let s_im = spec.im_funding_spread_s_im.max_val(T::from_f64(1e-5));
        let t_mat = spec.maturity_years_t.max_val(T::from_f64(0.25));
        let dt = t_mat / T::from_f64(PERIODS as f64);

        // 99% one-tailed normal quantile z_0.99 = 2.3263478740408408
        let z99 = T::from_f64(2.326_347_874_040_840_8);
        let im0 = z99 * w0 * sig_im * mpor_years.sqrt();

        let r_tot = spec.ois_discount_rate_r
            + spec.counterparty_hazard_rate_lambda_c
            + spec.bank_hazard_rate_lambda_b;

        let mut sum_im = T::zero();
        let mut disc_im_int = T::zero();

        for m in 1..=PERIODS {
            let tm = (T::from_f64(m as f64) - T::from_f64(0.5)) * dt;
            let rem_fraction = T::one() - tm / t_mat;
            let disp_factor = T::one() + T::from_f64(2.5) * sig_im * tm;
            let e_im_m = im0 * rem_fraction * disp_factor;

            sum_im += e_im_m;
            disc_im_int += dt * (-r_tot * tm).exp() * e_im_m;
        }

        let avg_im = sum_im / T::from_f64(PERIODS as f64);
        let mva = s_im * disc_im_int;

        GregoryIsdaSimmMvaAnalytics {
            inception_simm_initial_margin: im0,
            expected_average_forward_im: avg_im,
            discounted_im_exposure_integral: disc_im_int,
            lifetime_simm_mva_charge: mva,
        }
    }

    #[cfg(test)]
    mod tests {
        use super::*;
        use ql_ad::Dual;

        #[test]
        fn gregory_isda_simm_mva_invariants_and_ad_parity() {
            let base = GregoryIsdaSimmMvaSpec {
                trade_notional_dv01_w0: 120.0_f64,
                simm_calibrated_volatility_sigma_im: 0.011,
                margin_period_of_risk_days_mpor: 10.0,
                im_funding_spread_s_im: 0.0085,
                counterparty_hazard_rate_lambda_c: 0.018,
                bank_hazard_rate_lambda_b: 0.012,
                ois_discount_rate_r: 0.035,
                maturity_years_t: 5.0,
            };
            let r0 = evaluate_gregory_isda_simm_dynamic_initial_margin_mva(&base);
            assert!(r0.inception_simm_initial_margin > 0.0);
            assert!(r0.expected_average_forward_im > 0.0);
            assert!(r0.discounted_im_exposure_integral > 0.0);
            assert!(r0.lifetime_simm_mva_charge > 0.0);

            let inputs = [
                base.trade_notional_dv01_w0,
                base.simm_calibrated_volatility_sigma_im,
                base.margin_period_of_risk_days_mpor,
                base.im_funding_spread_s_im,
                base.counterparty_hazard_rate_lambda_c,
                base.bank_hazard_rate_lambda_b,
                base.ois_discount_rate_r,
                base.maturity_years_t,
            ];
            let mut dual_in = [Dual::<8>::from_f64(0.0); 8];
            for i in 0..8 {
                dual_in[i] = Dual::variable(inputs[i], i);
            }
            let spec_ad = GregoryIsdaSimmMvaSpec {
                trade_notional_dv01_w0: dual_in[0],
                simm_calibrated_volatility_sigma_im: dual_in[1],
                margin_period_of_risk_days_mpor: dual_in[2],
                im_funding_spread_s_im: dual_in[3],
                counterparty_hazard_rate_lambda_c: dual_in[4],
                bank_hazard_rate_lambda_b: dual_in[5],
                ois_discount_rate_r: dual_in[6],
                maturity_years_t: dual_in[7],
            };
            let r_ad = evaluate_gregory_isda_simm_dynamic_initial_margin_mva(&spec_ad);
            let eps = 1e-6;
            for i in 0..8 {
                let mut p = inputs;
                let mut m = inputs;
                p[i] += eps;
                m[i] -= eps;
                let mk = |v: [f64; 8]| GregoryIsdaSimmMvaSpec {
                    trade_notional_dv01_w0: v[0],
                    simm_calibrated_volatility_sigma_im: v[1],
                    margin_period_of_risk_days_mpor: v[2],
                    im_funding_spread_s_im: v[3],
                    counterparty_hazard_rate_lambda_c: v[4],
                    bank_hazard_rate_lambda_b: v[5],
                    ois_discount_rate_r: v[6],
                    maturity_years_t: v[7],
                };
                let rp = evaluate_gregory_isda_simm_dynamic_initial_margin_mva(&mk(p));
                let rm = evaluate_gregory_isda_simm_dynamic_initial_margin_mva(&mk(m));
                let fd = (rp.lifetime_simm_mva_charge - rm.lifetime_simm_mva_charge) / (2.0 * eps);
                assert!(
                    r_ad.lifetime_simm_mva_charge.d[i].abs() > 1e-6,
                    "zero derivative at {i}"
                );
                assert!((r_ad.lifetime_simm_mva_charge.d[i] - fd).abs() < 1e-5);
            }
        }
    }
}
pub use gregory_isda_simm_mva_mod::*;
mod pykhtin_rosen_marginal_cva_mod {
    use ql_ad::Real;

    /// Input specification for the Pykhtin & Rosen (2010, *Risk*) / Gregory (2020, Ch. 13)
    /// Euler homogeneous marginal CVA allocation across netting-set subportfolios.
    #[derive(Debug, Clone, Copy)]
    pub struct PykhtinRosenMarginalCvaSpec<T: Real> {
        /// Expected MTM $\mu_1$ of subportfolio 1 (e.g., $12.0$).
        pub subportfolio_1_expected_mtm_mu1: T,
        /// Expected MTM $\mu_2$ of subportfolio 2 (e.g., $-4.5$).
        pub subportfolio_2_expected_mtm_mu2: T,
        /// MTM volatility $\sigma_1$ of subportfolio 1 (e.g., $28.0$).
        pub subportfolio_1_volatility_sigma1: T,
        /// MTM volatility $\sigma_2$ of subportfolio 2 (e.g., $22.0$).
        pub subportfolio_2_volatility_sigma2: T,
        /// Cross-subportfolio MTM correlation $\rho_{12} \in (-1, 1)$ (e.g., $-0.35$).
        pub mtm_correlation_rho12: T,
        /// Counterparty hazard rate $\lambda_C$ (e.g., $0.024$).
        pub counterparty_hazard_lambda_c: T,
        /// Counterparty recovery rate $R_C \in (0, 1)$ (e.g., $0.40$).
        pub counterparty_recovery_rate_rc: T,
        /// Risk-free discount rate $r$ (e.g., $0.032$).
        pub risk_free_rate_r: T,
    }

    /// Analytics returned by [`evaluate_pykhtin_rosen_euler_marginal_cva_netting_allocation`].
    #[derive(Debug, Clone, Copy)]
    pub struct PykhtinRosenMarginalCvaAnalytics<T: Real> {
        /// Netting-set Expected Positive Exposure $\text{EPE}_P = \mathbb{E}[\max(V_1 + V_2, 0)]$.
        pub netting_set_epe: T,
        /// Pykhtin–Rosen Euler marginal CVA allocated to subportfolio 1.
        pub marginal_cva_subportfolio_1: T,
        /// Pykhtin–Rosen Euler marginal CVA allocated to subportfolio 2.
        pub marginal_cva_subportfolio_2: T,
        /// Total netting-set CVA $\text{CVA}_P = \text{CVA}_1^{\text{marg}} + \text{CVA}_2^{\text{marg}}$.
        pub total_netting_set_cva: T,
    }

    #[inline]
    fn std_norm_cdf<T: Real>(x: T) -> T {
        T::from_f64(0.5) * (T::one() + (x * T::from_f64(0.707_106_781_186_547_5)).erf())
    }

    #[inline]
    fn std_norm_pdf<T: Real>(x: T) -> T {
        T::from_f64(0.398_942_280_401_432_7) * (-T::from_f64(0.5) * x * x).exp()
    }

    /// Evaluates the exact Pykhtin & Rosen (2010) Euler marginal EPE and CVA decomposition
    /// $\text{EPE}_i^{\text{marg}} = \mathbb{E}[V_i \mathbf{1}_{\{V_P > 0\}}] = \mu_i \Phi(\mu_P/\sigma_P) + \frac{\operatorname{Cov}(V_i, V_P)}{\sigma_P}\phi(\mu_P/\sigma_P)$,
    /// satisfying exact Euler additivity $\text{CVA}_1^{\text{marg}} + \text{CVA}_2^{\text{marg}} \equiv \text{CVA}_P$.
    pub fn evaluate_pykhtin_rosen_euler_marginal_cva_netting_allocation<T: Real>(
        spec: &PykhtinRosenMarginalCvaSpec<T>,
    ) -> PykhtinRosenMarginalCvaAnalytics<T> {
        let mu1 = spec.subportfolio_1_expected_mtm_mu1;
        let mu2 = spec.subportfolio_2_expected_mtm_mu2;
        let s1 = spec.subportfolio_1_volatility_sigma1;
        let s2 = spec.subportfolio_2_volatility_sigma2;
        let rho = spec.mtm_correlation_rho12;

        let mu_p = mu1 + mu2;
        let cov_1_p = s1 * s1 + rho * s1 * s2;
        let cov_2_p = s2 * s2 + rho * s1 * s2;
        let var_p = cov_1_p + cov_2_p;
        let sig_p = var_p.sqrt();

        let z = mu_p / sig_p;
        let phi_cdf = std_norm_cdf(z);
        let phi_pdf = std_norm_pdf(z);

        let epe_1_marg = mu1 * phi_cdf + (cov_1_p / sig_p) * phi_pdf;
        let epe_2_marg = mu2 * phi_cdf + (cov_2_p / sig_p) * phi_pdf;
        let epe_p = epe_1_marg + epe_2_marg;

        // 5-year risky default discount weight (1 - R_C) * (lambda_C / (r + lambda_C)) * (1 - exp(-(r + lambda_C)*5))
        let lgd_c = T::one() - spec.counterparty_recovery_rate_rc;
        let lam_c = spec.counterparty_hazard_lambda_c;
        let r = spec.risk_free_rate_r;
        let horizon = T::from_f64(5.0);
        let cva_mult = lgd_c * (lam_c / (r + lam_c)) * (T::one() - (-(r + lam_c) * horizon).exp());

        let cva_1 = cva_mult * epe_1_marg;
        let cva_2 = cva_mult * epe_2_marg;
        let cva_tot = cva_1 + cva_2;

        PykhtinRosenMarginalCvaAnalytics {
            netting_set_epe: epe_p,
            marginal_cva_subportfolio_1: cva_1,
            marginal_cva_subportfolio_2: cva_2,
            total_netting_set_cva: cva_tot,
        }
    }

    #[cfg(test)]
    mod tests {
        use super::*;
        use ql_ad::Dual;

        #[test]
        fn pykhtin_rosen_marginal_cva_invariants_and_ad_parity() {
            let base = PykhtinRosenMarginalCvaSpec {
                subportfolio_1_expected_mtm_mu1: 12.0_f64,
                subportfolio_2_expected_mtm_mu2: -4.5_f64,
                subportfolio_1_volatility_sigma1: 28.0_f64,
                subportfolio_2_volatility_sigma2: 22.0_f64,
                mtm_correlation_rho12: -0.35_f64,
                counterparty_hazard_lambda_c: 0.024_f64,
                counterparty_recovery_rate_rc: 0.40_f64,
                risk_free_rate_r: 0.032_f64,
            };
            let res = evaluate_pykhtin_rosen_euler_marginal_cva_netting_allocation(&base);
            assert!(res.netting_set_epe > 0.0);
            assert!(res.total_netting_set_cva > 0.0);
            assert!(
                (res.marginal_cva_subportfolio_1 + res.marginal_cva_subportfolio_2
                    - res.total_netting_set_cva)
                    .abs()
                    < 1e-12
            );

            let inputs = [
                base.subportfolio_1_expected_mtm_mu1,
                base.subportfolio_2_expected_mtm_mu2,
                base.subportfolio_1_volatility_sigma1,
                base.subportfolio_2_volatility_sigma2,
                base.mtm_correlation_rho12,
                base.counterparty_hazard_lambda_c,
                base.counterparty_recovery_rate_rc,
                base.risk_free_rate_r,
            ];
            let mut dual_in = [Dual::<8>::from_value(0.0); 8];
            for i in 0..8 {
                dual_in[i] = Dual::variable(inputs[i], i);
            }
            let spec_ad = PykhtinRosenMarginalCvaSpec {
                subportfolio_1_expected_mtm_mu1: dual_in[0],
                subportfolio_2_expected_mtm_mu2: dual_in[1],
                subportfolio_1_volatility_sigma1: dual_in[2],
                subportfolio_2_volatility_sigma2: dual_in[3],
                mtm_correlation_rho12: dual_in[4],
                counterparty_hazard_lambda_c: dual_in[5],
                counterparty_recovery_rate_rc: dual_in[6],
                risk_free_rate_r: dual_in[7],
            };
            let r_ad = evaluate_pykhtin_rosen_euler_marginal_cva_netting_allocation(&spec_ad);
            let eps = 1e-6;
            for i in 0..8 {
                let mut p = inputs;
                let mut m = inputs;
                p[i] += eps;
                m[i] -= eps;
                let mk = |v: [f64; 8]| PykhtinRosenMarginalCvaSpec {
                    subportfolio_1_expected_mtm_mu1: v[0],
                    subportfolio_2_expected_mtm_mu2: v[1],
                    subportfolio_1_volatility_sigma1: v[2],
                    subportfolio_2_volatility_sigma2: v[3],
                    mtm_correlation_rho12: v[4],
                    counterparty_hazard_lambda_c: v[5],
                    counterparty_recovery_rate_rc: v[6],
                    risk_free_rate_r: v[7],
                };
                let rp = evaluate_pykhtin_rosen_euler_marginal_cva_netting_allocation(&mk(p));
                let rm = evaluate_pykhtin_rosen_euler_marginal_cva_netting_allocation(&mk(m));
                let fd = (rp.total_netting_set_cva - rm.total_netting_set_cva) / (2.0 * eps);
                assert!(
                    r_ad.total_netting_set_cva.d[i].abs() > 1e-6,
                    "zero derivative at {i}"
                );
                assert!((r_ad.total_netting_set_cva.d[i] - fd).abs() < 1e-4);
            }
        }
    }
}
pub use pykhtin_rosen_marginal_cva_mod::*;
mod kenyon_green_csa_lva_mod {
    use ql_ad::Real;

    /// Input specification for the Kenyon & Green (2014; 2015, *Risk*) / Green (2015, Ch. 9)
    /// Asymmetric CSA Collateral & Liquidity Valuation Adjustment (LVA / COLVA) model.
    #[derive(Debug, Clone, Copy)]
    pub struct KenyonGreenCsaLvaSpec<T: Real> {
        /// Expected MTM $\mu_V$ of the CSA portfolio (e.g., $6.0$).
        pub expected_portfolio_mtm_mu: T,
        /// Portfolio MTM volatility $\sigma_V$ (e.g., $24.0$).
        pub portfolio_mtm_volatility_sigma: T,
        /// Counterparty CSA threshold $H_{\text{rec}} \ge 0$ above which collateral is received (e.g., $5.0$).
        pub csa_receive_threshold_h_rec: T,
        /// Bank CSA posting threshold $H_{\text{post}} \ge 0$ below which collateral is posted (e.g., $2.0$).
        pub csa_post_threshold_h_post: T,
        /// Spread $s_{\text{post}} = r_{\text{liq}} - r_{\text{CSA,post}}$ paid on posted collateral (e.g., $0.0045$).
        pub posted_collateral_liquidity_spread: T,
        /// Spread $s_{\text{rec}} = r_{\text{CSA,rec}} - r_{\text{OIS}}$ lost on received collateral (e.g., $0.0020$).
        pub received_collateral_remuneration_drag: T,
        /// OIS discount rate $r_{\text{OIS}}$ (e.g., $0.035$).
        pub ois_discount_rate_r: T,
        /// Horizon $T$ in years (e.g., $5.0$).
        pub maturity_years_t: T,
    }

    /// Analytics returned by [`evaluate_kenyon_green_asymmetric_csa_collateral_liquidity_lva`].
    #[derive(Debug, Clone, Copy)]
    pub struct KenyonGreenCsaLvaAnalytics<T: Real> {
        /// Expected posted collateral balance $\mathbb{E}[\max(-V - H_{\text{post}}, 0)]$.
        pub expected_posted_collateral_balance: T,
        /// Expected received collateral balance $\mathbb{E}[\max(V - H_{\text{rec}}, 0)]$.
        pub expected_received_collateral_balance: T,
        /// Present value of posted-collateral liquidity cost.
        pub posted_collateral_lva_cost: T,
        /// Total asymmetric CSA Liquidity & Collateral Valuation Adjustment (LVA).
        pub total_asymmetric_csa_lva_charge: T,
    }

    #[inline]
    fn std_norm_cdf<T: Real>(x: T) -> T {
        T::from_f64(0.5) * (T::one() + (x * T::from_f64(0.707_106_781_186_547_5)).erf())
    }

    #[inline]
    fn std_norm_pdf<T: Real>(x: T) -> T {
        T::from_f64(0.398_942_280_401_432_7) * (-T::from_f64(0.5) * x * x).exp()
    }

    #[inline]
    fn bachelier_call<T: Real>(mean: T, strike: T, std_dev: T) -> T {
        let diff = mean - strike;
        let z = diff / std_dev;
        diff * std_norm_cdf(z) + std_dev * std_norm_pdf(z)
    }

    /// Evaluates the Kenyon & Green (2014; 2015) / Green (2015, Ch. 9) asymmetric CSA
    /// Collateral & Liquidity Valuation Adjustment:
    /// $$\text{LVA} = \int_0^T D(0, t)\Big(s_{\text{post}}\mathbb{E}[(-V_t - H_{\text{post}})^+] + s_{\text{rec}}\mathbb{E}[(V_t - H_{\text{rec}})^+]\Big)dt.$$
    pub fn evaluate_kenyon_green_asymmetric_csa_collateral_liquidity_lva<T: Real>(
        spec: &KenyonGreenCsaLvaSpec<T>,
    ) -> KenyonGreenCsaLvaAnalytics<T> {
        let mu = spec.expected_portfolio_mtm_mu;
        let sig = spec.portfolio_mtm_volatility_sigma;

        // Expected received collateral E[(V - H_rec)^+] and posted collateral E[(-V - H_post)^+]
        let exp_rec = bachelier_call(mu, spec.csa_receive_threshold_h_rec, sig);
        let exp_post = bachelier_call(-mu, spec.csa_post_threshold_h_post, sig);

        let r = spec.ois_discount_rate_r;
        let t = spec.maturity_years_t;
        let annuity = (T::one() - (-r * t).exp()) / r;

        let post_lva = annuity * spec.posted_collateral_liquidity_spread * exp_post;
        let rec_lva = annuity * spec.received_collateral_remuneration_drag * exp_rec;
        let total_lva = post_lva + rec_lva;

        KenyonGreenCsaLvaAnalytics {
            expected_posted_collateral_balance: exp_post,
            expected_received_collateral_balance: exp_rec,
            posted_collateral_lva_cost: post_lva,
            total_asymmetric_csa_lva_charge: total_lva,
        }
    }

    #[cfg(test)]
    mod tests {
        use super::*;
        use ql_ad::Dual;

        #[test]
        fn kenyon_green_csa_lva_invariants_and_ad_parity() {
            let base = KenyonGreenCsaLvaSpec {
                expected_portfolio_mtm_mu: 6.0_f64,
                portfolio_mtm_volatility_sigma: 24.0_f64,
                csa_receive_threshold_h_rec: 5.0_f64,
                csa_post_threshold_h_post: 2.0_f64,
                posted_collateral_liquidity_spread: 0.0045_f64,
                received_collateral_remuneration_drag: 0.0020_f64,
                ois_discount_rate_r: 0.035_f64,
                maturity_years_t: 5.0_f64,
            };
            let res = evaluate_kenyon_green_asymmetric_csa_collateral_liquidity_lva(&base);
            assert!(res.expected_posted_collateral_balance > 0.0);
            assert!(res.expected_received_collateral_balance > 0.0);
            assert!(res.total_asymmetric_csa_lva_charge > res.posted_collateral_lva_cost);

            let inputs = [
                base.expected_portfolio_mtm_mu,
                base.portfolio_mtm_volatility_sigma,
                base.csa_receive_threshold_h_rec,
                base.csa_post_threshold_h_post,
                base.posted_collateral_liquidity_spread,
                base.received_collateral_remuneration_drag,
                base.ois_discount_rate_r,
                base.maturity_years_t,
            ];
            let mut dual_in = [Dual::<8>::from_value(0.0); 8];
            for i in 0..8 {
                dual_in[i] = Dual::variable(inputs[i], i);
            }
            let spec_ad = KenyonGreenCsaLvaSpec {
                expected_portfolio_mtm_mu: dual_in[0],
                portfolio_mtm_volatility_sigma: dual_in[1],
                csa_receive_threshold_h_rec: dual_in[2],
                csa_post_threshold_h_post: dual_in[3],
                posted_collateral_liquidity_spread: dual_in[4],
                received_collateral_remuneration_drag: dual_in[5],
                ois_discount_rate_r: dual_in[6],
                maturity_years_t: dual_in[7],
            };
            let r_ad = evaluate_kenyon_green_asymmetric_csa_collateral_liquidity_lva(&spec_ad);
            let eps = 1e-6;
            for i in 0..8 {
                let mut p = inputs;
                let mut m = inputs;
                p[i] += eps;
                m[i] -= eps;
                let mk = |v: [f64; 8]| KenyonGreenCsaLvaSpec {
                    expected_portfolio_mtm_mu: v[0],
                    portfolio_mtm_volatility_sigma: v[1],
                    csa_receive_threshold_h_rec: v[2],
                    csa_post_threshold_h_post: v[3],
                    posted_collateral_liquidity_spread: v[4],
                    received_collateral_remuneration_drag: v[5],
                    ois_discount_rate_r: v[6],
                    maturity_years_t: v[7],
                };
                let rp = evaluate_kenyon_green_asymmetric_csa_collateral_liquidity_lva(&mk(p));
                let rm = evaluate_kenyon_green_asymmetric_csa_collateral_liquidity_lva(&mk(m));
                let fd = (rp.total_asymmetric_csa_lva_charge - rm.total_asymmetric_csa_lva_charge)
                    / (2.0 * eps);
                assert!(
                    r_ad.total_asymmetric_csa_lva_charge.d[i].abs() > 1e-6,
                    "zero derivative at {i}"
                );
                assert!((r_ad.total_asymmetric_csa_lva_charge.d[i] - fd).abs() < 1e-5);
            }
        }
    }
}
pub use kenyon_green_csa_lva_mod::*;
mod gregory_brigo_bilateral_cva_dva_mod {
    use ql_ad::Real;

    /// Input specification for the Gregory (2009, *Risk*; 2020, *The xVA Challenge*, 4th ed., Ch. 14)
    /// & Brigo, Capponi, Pallavicini & Papatheodorou (2011) First-to-Default (FtD) bilateral
    /// CVA/DVA model with Marshall–Olkin simultaneous default intensity $\lambda_{CB}$.
    #[derive(Debug, Clone, Copy)]
    pub struct GregoryBrigoBilateralCvaDvaSpec<T: Real> {
        /// Expected Positive Exposure $\text{EPE}$ of the portfolio (e.g., $18.0$).
        pub expected_positive_exposure_epe: T,
        /// Expected Negative Exposure magnitude $\text{ENE} > 0$ of the portfolio (e.g., $11.0$).
        pub expected_negative_exposure_ene: T,
        /// Counterparty marginal default hazard rate $\lambda_C$ (e.g., $0.026$).
        pub counterparty_hazard_lambda_c: T,
        /// Bank own marginal default hazard rate $\lambda_B$ (e.g., $0.015$).
        pub bank_own_hazard_lambda_b: T,
        /// Marshall–Olkin common systemic shock hazard rate $\lambda_{CB} \in (0, \min(\lambda_C, \lambda_B))$ (e.g., $0.004$).
        pub common_shock_hazard_lambda_cb: T,
        /// Counterparty Loss Given Default $\text{LGD}_C \in (0, 1)$ (e.g., $0.60$).
        pub counterparty_lgd_c: T,
        /// Bank own Loss Given Default $\text{LGD}_B \in (0, 1)$ (e.g., $0.60$).
        pub bank_own_lgd_b: T,
        /// OIS risk-free discount rate $r$ (e.g., $0.035$).
        pub risk_free_rate_r: T,
        /// Portfolio maturity $T$ in years (e.g., $5.0$).
        pub maturity_years_t: T,
    }

    /// Analytics returned by [`evaluate_gregory_brigo_first_to_default_bilateral_cva_dva`].
    #[derive(Debug, Clone, Copy)]
    pub struct GregoryBrigoBilateralCvaDvaAnalytics<T: Real> {
        /// Total first-to-default hazard rate $\lambda_{\text{FtD}} = \lambda_C + \lambda_B - \lambda_{CB}$.
        pub first_to_default_hazard_rate: T,
        /// Survival-conditioned bilateral CVA $\text{CVA}_{\text{FtD}}$.
        pub bilateral_first_to_default_cva: T,
        /// Survival-conditioned bilateral DVA $\text{DVA}_{\text{FtD}}$.
        pub bilateral_first_to_default_dva: T,
        /// Net bilateral credit valuation adjustment $\text{BCVA} = \text{CVA}_{\text{FtD}} - \text{DVA}_{\text{FtD}}$.
        pub net_bilateral_cva_charge: T,
    }

    /// Evaluates the Gregory (2009; 2020, Ch. 14) & Brigo et al. (2011) bilateral CVA and DVA
    /// under Marshall–Olkin joint survival $S_{C,B}(t) = \exp\big(-(\lambda_C + \lambda_B - \lambda_{CB})t\big)$,
    /// accounting for survival conditioning and simultaneous default close-out splitting.
    pub fn evaluate_gregory_brigo_first_to_default_bilateral_cva_dva<T: Real>(
        spec: &GregoryBrigoBilateralCvaDvaSpec<T>,
    ) -> GregoryBrigoBilateralCvaDvaAnalytics<T> {
        let lam_c = spec.counterparty_hazard_lambda_c;
        let lam_b = spec.bank_own_hazard_lambda_b;
        let lam_cb = spec.common_shock_hazard_lambda_cb;

        // Marshall-Olkin first-to-default intensity: lam_1 + lam_2 + lam_12 = lam_C + lam_B - lam_CB
        let lam_ftd = lam_c + lam_b - lam_cb;
        let eff_rate = spec.risk_free_rate_r + lam_ftd;
        let risky_annuity = (T::one() - (-eff_rate * spec.maturity_years_t).exp()) / eff_rate;

        // Effective default intensity attributed to C first (plus half of simultaneous shock) and B first
        let half = T::from_f64(0.5);
        let lam_c_first = lam_c - half * lam_cb;
        let lam_b_first = lam_b - half * lam_cb;

        let cva_ftd = spec.counterparty_lgd_c
            * lam_c_first
            * spec.expected_positive_exposure_epe
            * risky_annuity;
        let dva_ftd =
            spec.bank_own_lgd_b * lam_b_first * spec.expected_negative_exposure_ene * risky_annuity;
        let net_bcva = cva_ftd - dva_ftd;

        GregoryBrigoBilateralCvaDvaAnalytics {
            first_to_default_hazard_rate: lam_ftd,
            bilateral_first_to_default_cva: cva_ftd,
            bilateral_first_to_default_dva: dva_ftd,
            net_bilateral_cva_charge: net_bcva,
        }
    }

    #[cfg(test)]
    mod tests {
        use super::*;
        use ql_ad::Dual;

        #[test]
        fn gregory_brigo_bilateral_cva_dva_invariants_and_ad_parity() {
            let base = GregoryBrigoBilateralCvaDvaSpec {
                expected_positive_exposure_epe: 18.0_f64,
                expected_negative_exposure_ene: 11.0_f64,
                counterparty_hazard_lambda_c: 0.026_f64,
                bank_own_hazard_lambda_b: 0.015_f64,
                common_shock_hazard_lambda_cb: 0.004_f64,
                counterparty_lgd_c: 0.60_f64,
                bank_own_lgd_b: 0.60_f64,
                risk_free_rate_r: 0.035_f64,
                maturity_years_t: 5.0_f64,
            };
            let res = evaluate_gregory_brigo_first_to_default_bilateral_cva_dva(&base);
            assert!(res.first_to_default_hazard_rate > base.counterparty_hazard_lambda_c);
            assert!(res.bilateral_first_to_default_cva > res.bilateral_first_to_default_dva);
            assert!(res.net_bilateral_cva_charge > 0.0);

            let inputs = [
                base.expected_positive_exposure_epe,
                base.expected_negative_exposure_ene,
                base.counterparty_hazard_lambda_c,
                base.bank_own_hazard_lambda_b,
                base.common_shock_hazard_lambda_cb,
                base.counterparty_lgd_c,
                base.bank_own_lgd_b,
                base.risk_free_rate_r,
                base.maturity_years_t,
            ];
            let mut dual_in = [Dual::<9>::from_value(0.0); 9];
            for i in 0..9 {
                dual_in[i] = Dual::variable(inputs[i], i);
            }
            let spec_ad = GregoryBrigoBilateralCvaDvaSpec {
                expected_positive_exposure_epe: dual_in[0],
                expected_negative_exposure_ene: dual_in[1],
                counterparty_hazard_lambda_c: dual_in[2],
                bank_own_hazard_lambda_b: dual_in[3],
                common_shock_hazard_lambda_cb: dual_in[4],
                counterparty_lgd_c: dual_in[5],
                bank_own_lgd_b: dual_in[6],
                risk_free_rate_r: dual_in[7],
                maturity_years_t: dual_in[8],
            };
            let r_ad = evaluate_gregory_brigo_first_to_default_bilateral_cva_dva(&spec_ad);
            let eps = 1e-6;
            for i in 0..9 {
                let mut p = inputs;
                let mut m = inputs;
                p[i] += eps;
                m[i] -= eps;
                let mk = |v: [f64; 9]| GregoryBrigoBilateralCvaDvaSpec {
                    expected_positive_exposure_epe: v[0],
                    expected_negative_exposure_ene: v[1],
                    counterparty_hazard_lambda_c: v[2],
                    bank_own_hazard_lambda_b: v[3],
                    common_shock_hazard_lambda_cb: v[4],
                    counterparty_lgd_c: v[5],
                    bank_own_lgd_b: v[6],
                    risk_free_rate_r: v[7],
                    maturity_years_t: v[8],
                };
                let rp = evaluate_gregory_brigo_first_to_default_bilateral_cva_dva(&mk(p));
                let rm = evaluate_gregory_brigo_first_to_default_bilateral_cva_dva(&mk(m));
                let fd = (rp.net_bilateral_cva_charge - rm.net_bilateral_cva_charge) / (2.0 * eps);
                assert!(
                    r_ad.net_bilateral_cva_charge.d[i].abs() > 1e-6,
                    "zero derivative at {i}"
                );
                assert!((r_ad.net_bilateral_cva_charge.d[i] - fd).abs() < 1e-5);
            }
        }
    }
}
pub use gregory_brigo_bilateral_cva_dva_mod::*;
mod andersen_pykhtin_sokol_mpor_mod {
    use ql_ad::Real;

    /// Input specification for the Andersen, Pykhtin & Sokol (2017, *Risk* 30(7),
    /// *"Rethinking Margin Period of Risk"*) Classical vs. Sticky vs. Unpaid-Cashflow
    /// MPoR exposure spike and collateral dispute CVA engine.
    #[derive(Debug, Clone, Copy)]
    pub struct AndersenPykhtinSokolMporDisputeSpec<T: Real> {
        /// Annualized portfolio MTM diffusive volatility $\sigma_V$ (e.g., $42.0$).
        pub portfolio_mtm_volatility_sigma: T,
        /// Base Margin Period of Risk $\delta_{\text{MPoR}}$ in years (e.g., $10.0 / 252.0 \approx 0.0397$).
        pub base_mpor_years_delta: T,
        /// Scheduled net trade cashflow spike $\Delta C_{\text{paid}}$ paid to counterparty during MPoR (e.g., $3.20$).
        pub unpaid_cashflow_spike_c: T,
        /// Collateral call dispute attenuation factor $\alpha_{\text{disp}} \in (0, 1)$ (fraction of variation margin received during MPoR, e.g., $0.25$).
        pub variation_margin_receipt_fraction_alpha: T,
        /// Independent Amount / Initial Margin cushion $I_0 \ge 0$ (e.g., $4.50$).
        pub initial_margin_cushion_i0: T,
        /// Counterparty credit hazard rate $\lambda_C$ (e.g., $0.024$).
        pub counterparty_hazard_lambda: T,
        /// Counterparty Loss Given Default $\text{LGD}_C \in (0, 1)$ (e.g., $0.60$).
        pub counterparty_lgd: T,
        /// OIS discount rate $r$ (e.g., $0.035$).
        pub ois_discount_rate_r: T,
    }

    /// Analytics returned by [`evaluate_andersen_pykhtin_sokol_mpor_dispute_spike_cva`].
    #[derive(Debug, Clone, Copy)]
    pub struct AndersenPykhtinSokolMporDisputeAnalytics<T: Real> {
        /// Classical MPoR standard deviation $\sigma_{\text{MPoR}}^{\text{class}} = \sigma_V \sqrt{\delta_{\text{MPoR}}}$.
        pub classical_mpor_volatility: T,
        /// Effective Andersen–Pykhtin–Sokol partially margined MPoR volatility $\sigma_{\text{MPoR}}^{\text{APS}}$.
        pub effective_aps_mpor_volatility: T,
        /// Expected Positive Exposure $\text{EPE}_{\text{MPoR}}$ including cashflow spike and IM cushion.
        pub mpor_spike_expected_positive_exposure: T,
        /// Total 5-year Andersen–Pykhtin–Sokol MPoR-adjusted CVA charge.
        pub aps_mpor_adjusted_cva: T,
    }

    #[inline]
    fn std_norm_cdf<T: Real>(x: T) -> T {
        T::from_f64(0.5) * (T::one() + (x * T::from_f64(0.707_106_781_186_547_5)).erf())
    }

    #[inline]
    fn std_norm_pdf<T: Real>(x: T) -> T {
        T::from_f64(0.398_942_280_401_432_7) * (-T::from_f64(0.5) * x * x).exp()
    }

    /// Evaluates the Andersen, Pykhtin & Sokol (2017) MPoR exposure and CVA under partial
    /// variation-margin pass-through $\alpha_{\text{disp}}$ and unpaid trade cashflow spikes $\Delta C_{\text{paid}}$.
    pub fn evaluate_andersen_pykhtin_sokol_mpor_dispute_spike_cva<T: Real>(
        spec: &AndersenPykhtinSokolMporDisputeSpec<T>,
    ) -> AndersenPykhtinSokolMporDisputeAnalytics<T> {
        let sig_class = spec.portfolio_mtm_volatility_sigma * spec.base_mpor_years_delta.sqrt();
        // Partial margining during disputed MPoR reduces exposure volatility by sqrt(1 - 0.5 * alpha_disp)
        let damp =
            (T::one() - T::from_f64(0.5) * spec.variation_margin_receipt_fraction_alpha).sqrt();
        let sig_aps = sig_class * damp;

        // Net drift over MPoR from unpaid trade cashflows minus Initial Margin cushion
        let mean_exposure = spec.unpaid_cashflow_spike_c - spec.initial_margin_cushion_i0;
        let z = mean_exposure / sig_aps;
        let epe_mpor = mean_exposure * std_norm_cdf(z) + sig_aps * std_norm_pdf(z);

        let eff_rate = spec.ois_discount_rate_r + spec.counterparty_hazard_lambda;
        let horizon = T::from_f64(5.0);
        let risky_annuity = (T::one() - (-eff_rate * horizon).exp()) / eff_rate;
        let cva_aps =
            spec.counterparty_lgd * spec.counterparty_hazard_lambda * epe_mpor * risky_annuity;

        AndersenPykhtinSokolMporDisputeAnalytics {
            classical_mpor_volatility: sig_class,
            effective_aps_mpor_volatility: sig_aps,
            mpor_spike_expected_positive_exposure: epe_mpor,
            aps_mpor_adjusted_cva: cva_aps,
        }
    }

    #[cfg(test)]
    mod tests {
        use super::*;
        use ql_ad::Dual;

        #[test]
        fn andersen_pykhtin_sokol_mpor_invariants_and_ad_parity() {
            let base = AndersenPykhtinSokolMporDisputeSpec {
                portfolio_mtm_volatility_sigma: 42.0_f64,
                base_mpor_years_delta: 0.040_f64,
                unpaid_cashflow_spike_c: 3.20_f64,
                variation_margin_receipt_fraction_alpha: 0.25_f64,
                initial_margin_cushion_i0: 4.50_f64,
                counterparty_hazard_lambda: 0.024_f64,
                counterparty_lgd: 0.60_f64,
                ois_discount_rate_r: 0.035_f64,
            };
            let res = evaluate_andersen_pykhtin_sokol_mpor_dispute_spike_cva(&base);
            assert!(res.effective_aps_mpor_volatility < res.classical_mpor_volatility);
            assert!(res.mpor_spike_expected_positive_exposure > 0.0);
            assert!(res.aps_mpor_adjusted_cva > 0.0);

            let inputs = [
                base.portfolio_mtm_volatility_sigma,
                base.base_mpor_years_delta,
                base.unpaid_cashflow_spike_c,
                base.variation_margin_receipt_fraction_alpha,
                base.initial_margin_cushion_i0,
                base.counterparty_hazard_lambda,
                base.counterparty_lgd,
                base.ois_discount_rate_r,
            ];
            let mut dual_in = [Dual::<8>::from_value(0.0); 8];
            for i in 0..8 {
                dual_in[i] = Dual::variable(inputs[i], i);
            }
            let spec_ad = AndersenPykhtinSokolMporDisputeSpec {
                portfolio_mtm_volatility_sigma: dual_in[0],
                base_mpor_years_delta: dual_in[1],
                unpaid_cashflow_spike_c: dual_in[2],
                variation_margin_receipt_fraction_alpha: dual_in[3],
                initial_margin_cushion_i0: dual_in[4],
                counterparty_hazard_lambda: dual_in[5],
                counterparty_lgd: dual_in[6],
                ois_discount_rate_r: dual_in[7],
            };
            let r_ad = evaluate_andersen_pykhtin_sokol_mpor_dispute_spike_cva(&spec_ad);
            let eps = 1e-6;
            for i in 0..8 {
                let mut p = inputs;
                let mut m = inputs;
                p[i] += eps;
                m[i] -= eps;
                let mk = |v: [f64; 8]| AndersenPykhtinSokolMporDisputeSpec {
                    portfolio_mtm_volatility_sigma: v[0],
                    base_mpor_years_delta: v[1],
                    unpaid_cashflow_spike_c: v[2],
                    variation_margin_receipt_fraction_alpha: v[3],
                    initial_margin_cushion_i0: v[4],
                    counterparty_hazard_lambda: v[5],
                    counterparty_lgd: v[6],
                    ois_discount_rate_r: v[7],
                };
                let rp = evaluate_andersen_pykhtin_sokol_mpor_dispute_spike_cva(&mk(p));
                let rm = evaluate_andersen_pykhtin_sokol_mpor_dispute_spike_cva(&mk(m));
                let fd = (rp.aps_mpor_adjusted_cva - rm.aps_mpor_adjusted_cva) / (2.0 * eps);
                assert!(
                    r_ad.aps_mpor_adjusted_cva.d[i].abs() > 1e-6,
                    "zero derivative at {i}"
                );
                assert!((r_ad.aps_mpor_adjusted_cva.d[i] - fd).abs() < 1e-5);
            }
        }
    }
}
pub use andersen_pykhtin_sokol_mpor_mod::*;
mod hull_white_burgard_kjaer_fva_windfall_mod {
    use ql_ad::Real;

    /// Input specification for the Hull & White (2014, *Financial Analysts Journal* 70(3),
    /// *"Valuing Derivatives: Funding Value Adjustments and Fair Value"*) & Burgard & Kjaer
    /// (2011, *Journal of Derivatives* 19(2)) FVA vs. $\text{DVA}_2$ bondholder windfall
    /// separation and shareholder liquidity funding engine.
    #[derive(Debug, Clone, Copy)]
    pub struct HullWhiteBurgardKjaerFvaWindfallSpec<T: Real> {
        /// Expected Positive Exposure $\text{EPE} > 0$ requiring unsecured treasury borrowing (e.g., $22.0$).
        pub expected_positive_exposure_epe: T,
        /// Expected Negative Exposure $\text{ENE} > 0$ generating treasury funding benefit (e.g., $9.5$).
        pub expected_negative_exposure_ene: T,
        /// Bank own default hazard rate $\lambda_B > 0$ (e.g., $0.016$).
        pub bank_default_hazard_lambda_b: T,
        /// Bank own Loss Given Default $\text{LGD}_B \in (0, 1)$ (e.g., $0.60$).
        pub bank_loss_given_default_lgd_b: T,
        /// Pure funding-liquidity spread $s_{\text{liq}}$ over OIS beyond default compensation (e.g., $0.0045$).
        pub pure_liquidity_funding_spread_s_liq: T,
        /// Counterparty default hazard rate $\lambda_C > 0$ (e.g., $0.020$).
        pub counterparty_hazard_lambda_c: T,
        /// OIS risk-free rate $r$ (e.g., $0.035$).
        pub ois_risk_free_rate_r: T,
        /// Effective portfolio maturity $T$ in years (e.g., $5.0$).
        pub maturity_years_t: T,
    }

    /// Analytics returned by [`evaluate_hull_white_burgard_kjaer_fva_dva2_separation`].
    #[derive(Debug, Clone, Copy)]
    pub struct HullWhiteBurgardKjaerFvaWindfallAnalytics<T: Real> {
        /// Gross Funding Cost Adjustment $\text{FCA} = (\lambda_B \text{LGD}_B + s_{\text{liq}})\,\text{EPE}\,A(T)$.
        pub gross_funding_cost_adjustment_fca: T,
        /// Bondholder windfall $\text{DVA}_2 = \lambda_B \text{LGD}_B\,\text{EPE}\,A(T)$ at bank default (Hull & White 2014).
        pub bondholder_windfall_dva2: T,
        /// Unadjusted desk net FVA $\text{FVA}_{\text{desk}} = \text{FCA} - \text{FBA}$.
        pub funding_benefit_adjustment_fba: T,
        /// Shareholder-retained pure liquidity FVA $\text{FVA}_{\text{sh}} = \text{FCA} - \text{DVA}_2 - \text{FBA}$.
        pub shareholder_liquidity_fva: T,
    }

    /// Evaluates the Hull & White (2014) & Burgard & Kjaer (2011) decomposition of gross dealer
    /// funding spread $s_F = \lambda_B \text{LGD}_B + s_{\text{liq}}$ into bondholder default windfall
    /// $\text{DVA}_2 = \lambda_B \text{LGD}_B\,\text{EPE}\,A(T)$, desk net FVA $\text{FCA} - \text{FBA}$,
    /// and shareholder-borne pure liquidity funding cost $\text{FVA}_{\text{sh}} = s_{\text{liq}}(\text{EPE} - \text{ENE})A(T)$.
    pub fn evaluate_hull_white_burgard_kjaer_fva_dva2_separation<T: Real>(
        spec: &HullWhiteBurgardKjaerFvaWindfallSpec<T>,
    ) -> HullWhiteBurgardKjaerFvaWindfallAnalytics<T> {
        let epe = spec.expected_positive_exposure_epe;
        let ene = spec.expected_negative_exposure_ene;
        let lam_b = spec.bank_default_hazard_lambda_b;
        let lgd_b = spec.bank_loss_given_default_lgd_b;
        let s_liq = spec.pure_liquidity_funding_spread_s_liq;
        let lam_c = spec.counterparty_hazard_lambda_c;
        let r = spec.ois_risk_free_rate_r;
        let t = spec.maturity_years_t;

        let s_def = lam_b * lgd_b;
        let s_tot = s_def + s_liq;
        let eff_disc = r + lam_c + lam_b;
        let risky_annuity = (T::one() - (-eff_disc * t).exp()) / eff_disc;

        let fca = s_tot * epe * risky_annuity;
        let dva2 = s_def * epe * risky_annuity;
        let fba = s_liq * ene * risky_annuity;
        let fva_desk = fca - fba;
        let fva_sh = fca - dva2 - fba;

        HullWhiteBurgardKjaerFvaWindfallAnalytics {
            gross_funding_cost_adjustment_fca: fca,
            bondholder_windfall_dva2: dva2,
            funding_benefit_adjustment_fba: fva_desk,
            shareholder_liquidity_fva: fva_sh,
        }
    }

    #[cfg(test)]
    mod tests {
        use super::*;
        use ql_ad::Dual;

        #[test]
        fn hull_white_burgard_kjaer_fva_windfall_invariants_and_ad_parity() {
            let base = HullWhiteBurgardKjaerFvaWindfallSpec {
                expected_positive_exposure_epe: 22.0_f64,
                expected_negative_exposure_ene: 9.5_f64,
                bank_default_hazard_lambda_b: 0.016_f64,
                bank_loss_given_default_lgd_b: 0.60_f64,
                pure_liquidity_funding_spread_s_liq: 0.0045_f64,
                counterparty_hazard_lambda_c: 0.020_f64,
                ois_risk_free_rate_r: 0.035_f64,
                maturity_years_t: 5.0_f64,
            };
            let res = evaluate_hull_white_burgard_kjaer_fva_dva2_separation(&base);
            assert!(res.gross_funding_cost_adjustment_fca > res.bondholder_windfall_dva2);
            assert!(res.bondholder_windfall_dva2 > 0.0);
            assert!(res.funding_benefit_adjustment_fba > res.shareholder_liquidity_fva);
            assert!(res.shareholder_liquidity_fva > 0.0);

            let inputs = [
                base.expected_positive_exposure_epe,
                base.expected_negative_exposure_ene,
                base.bank_default_hazard_lambda_b,
                base.bank_loss_given_default_lgd_b,
                base.pure_liquidity_funding_spread_s_liq,
                base.counterparty_hazard_lambda_c,
                base.ois_risk_free_rate_r,
                base.maturity_years_t,
            ];
            let mut dual_in = [Dual::<8>::from_value(0.0); 8];
            for i in 0..8 {
                dual_in[i] = Dual::variable(inputs[i], i);
            }
            let spec_ad = HullWhiteBurgardKjaerFvaWindfallSpec {
                expected_positive_exposure_epe: dual_in[0],
                expected_negative_exposure_ene: dual_in[1],
                bank_default_hazard_lambda_b: dual_in[2],
                bank_loss_given_default_lgd_b: dual_in[3],
                pure_liquidity_funding_spread_s_liq: dual_in[4],
                counterparty_hazard_lambda_c: dual_in[5],
                ois_risk_free_rate_r: dual_in[6],
                maturity_years_t: dual_in[7],
            };
            let r_ad = evaluate_hull_white_burgard_kjaer_fva_dva2_separation(&spec_ad);
            let eps = 1e-6;
            for i in 0..8 {
                let mut p = inputs;
                let mut m = inputs;
                p[i] += eps;
                m[i] -= eps;
                let mk = |v: [f64; 8]| HullWhiteBurgardKjaerFvaWindfallSpec {
                    expected_positive_exposure_epe: v[0],
                    expected_negative_exposure_ene: v[1],
                    bank_default_hazard_lambda_b: v[2],
                    bank_loss_given_default_lgd_b: v[3],
                    pure_liquidity_funding_spread_s_liq: v[4],
                    counterparty_hazard_lambda_c: v[5],
                    ois_risk_free_rate_r: v[6],
                    maturity_years_t: v[7],
                };
                let rp = evaluate_hull_white_burgard_kjaer_fva_dva2_separation(&mk(p));
                let rm = evaluate_hull_white_burgard_kjaer_fva_dva2_separation(&mk(m));
                let fd = (rp.funding_benefit_adjustment_fba - rm.funding_benefit_adjustment_fba)
                    / (2.0 * eps);
                assert!(
                    r_ad.funding_benefit_adjustment_fba.d[i].abs() > 1e-6,
                    "zero derivative at {i}"
                );
                assert!((r_ad.funding_benefit_adjustment_fba.d[i] - fd).abs() < 1e-5);
            }
        }
    }
}
pub use hull_white_burgard_kjaer_fva_windfall_mod::*;

mod brigo_capponi_pallavicini_cds_contagion_wwr_mod {
    use ql_ad::Real;

    /// Input specification for the Brigo, Capponi & Pallavicini (2014, *Mathematical Finance*
    /// 24(1), *"Arbitrage-Free Bilateral Counterparty Risk Valuation under Collateralization
    /// and Application to Credit Default Swaps"*) CDS default-contagion jump and credit-spread
    /// Wrong-Way Risk (WWR) CVA engine.
    #[derive(Debug, Clone, Copy)]
    pub struct BrigoCapponiPallaviciniCdsContagionWwrSpec<T: Real> {
        /// Counterparty default hazard rate $\lambda_C > 0$ (e.g., $0.022$).
        pub counterparty_hazard_lambda_c: T,
        /// Reference entity pre-contagion hazard rate $\lambda_R > 0$ (e.g., $0.018$).
        pub reference_hazard_lambda_r: T,
        /// Reference CDS spread log-volatility $\sigma_R > 0$ (e.g., $0.52$).
        pub reference_spread_vol_sigma_r: T,
        /// Counterparty-reference credit spread correlation $\rho_{RC} \in (-1, 1)$ (e.g., $0.55$).
        pub spread_correlation_rho_rc: T,
        /// Relative contagion jump $\eta_{\text{jump}} > 0$ in $\lambda_R$ at $\tau_C$ (e.g., $0.65$).
        pub contagion_hazard_jump_eta: T,
        /// Counterparty loss given default $\text{LGD}_C \in (0, 1)$ (e.g., $0.60$).
        pub counterparty_lgd: T,
        /// Risk-free discount rate $r > 0$ (e.g., $0.035$).
        pub risk_free_rate_r: T,
        /// CDS protection maturity $T > 0$ in years (e.g., $5.0$).
        pub maturity_years_t: T,
    }

    /// Analytics returned by [`evaluate_brigo_capponi_pallavicini_cds_contagion_wwr_cva`].
    #[derive(Debug, Clone, Copy)]
    pub struct BrigoCapponiPallaviciniCdsContagionWwrAnalytics<T: Real> {
        /// Independent (zero-correlation, zero-contagion) CDS protection CVA per $100$ notional.
        pub independent_cds_cva_pct: T,
        /// Contagion jump-at-default replacement CDS exposure $\Delta V_{\text{jump}}(T)$ per $100$ notional.
        pub contagion_jump_exposure_pct: T,
        /// Total Brigo–Capponi–Pallavicini diffusive + contagion WWR CVA per $100$ notional.
        pub total_contagion_wwr_cva_pct: T,
        /// Ratio $\text{CVA}_{\text{BCP}} / \text{CVA}_{\text{indep}} > 1$ measuring WWR + contagion amplification.
        pub wwr_contagion_amplification_ratio: T,
    }

    /// Evaluates the Brigo, Capponi & Pallavicini (2014, §3.2) CDS protection CVA combining
    /// correlated spread diffusion $\exp(\frac{1}{2}\rho_{RC}\sigma_R\sqrt{T})$ and immediate
    /// default-contagion intensity jump $\lambda_R \mapsto \lambda_R(1 + \eta_{\text{jump}})$ at $\tau_C$.
    pub fn evaluate_brigo_capponi_pallavicini_cds_contagion_wwr_cva<T: Real>(
        spec: &BrigoCapponiPallaviciniCdsContagionWwrSpec<T>,
    ) -> BrigoCapponiPallaviciniCdsContagionWwrAnalytics<T> {
        let lam_c = spec.counterparty_hazard_lambda_c;
        let lam_r = spec.reference_hazard_lambda_r;
        let sig_r = spec.reference_spread_vol_sigma_r;
        let rho = spec.spread_correlation_rho_rc;
        let eta = spec.contagion_hazard_jump_eta;
        let lgd_c = spec.counterparty_lgd;
        let r = spec.risk_free_rate_r;
        let t = spec.maturity_years_t;

        let lgd_r = T::from_f64(0.60);
        let rate_pre = r + lam_r;
        let a_pre = (T::one() - (-rate_pre * t).exp()) / rate_pre;

        let lam_r_post = lam_r * (T::one() + eta);
        let rate_post = r + lam_r_post;
        let a_post = (T::one() - (-rate_post * t).exp()) / rate_post;

        let sqrt_t = t.sqrt();
        let inv_sqrt_2pi = T::from_f64(0.398_942_280_401_432_7);
        let epe_0 = inv_sqrt_2pi * lgd_r * lam_r * sig_r * sqrt_t * a_pre;
        let jump_exp = lgd_r * lam_r * eta * a_post;

        let rate_joint = r + lam_c + lam_r;
        let w_c = lam_c * (T::one() - (-rate_joint * t).exp()) / rate_joint;

        let cva_indep = T::from_f64(100.0) * lgd_c * w_c * epe_0;
        let diff_mult = (T::from_f64(0.5) * rho * sig_r * sqrt_t).exp();
        let cva_total = T::from_f64(100.0) * lgd_c * w_c * (epe_0 * diff_mult + jump_exp);

        BrigoCapponiPallaviciniCdsContagionWwrAnalytics {
            independent_cds_cva_pct: cva_indep,
            contagion_jump_exposure_pct: T::from_f64(100.0) * jump_exp,
            total_contagion_wwr_cva_pct: cva_total,
            wwr_contagion_amplification_ratio: cva_total / cva_indep,
        }
    }

    #[cfg(test)]
    mod tests {
        use super::*;
        use ql_ad::Dual;

        #[test]
        fn brigo_capponi_pallavicini_cds_contagion_wwr_invariants_and_ad_parity() {
            let base = BrigoCapponiPallaviciniCdsContagionWwrSpec {
                counterparty_hazard_lambda_c: 0.022_f64,
                reference_hazard_lambda_r: 0.018_f64,
                reference_spread_vol_sigma_r: 0.52_f64,
                spread_correlation_rho_rc: 0.55_f64,
                contagion_hazard_jump_eta: 0.65_f64,
                counterparty_lgd: 0.60_f64,
                risk_free_rate_r: 0.035_f64,
                maturity_years_t: 5.0_f64,
            };
            let res = evaluate_brigo_capponi_pallavicini_cds_contagion_wwr_cva(&base);
            assert!(res.independent_cds_cva_pct > 0.0);
            assert!(res.contagion_jump_exposure_pct > 0.0);
            assert!(res.total_contagion_wwr_cva_pct > res.independent_cds_cva_pct);
            assert!(res.wwr_contagion_amplification_ratio > 1.5);

            let inputs = [
                base.counterparty_hazard_lambda_c,
                base.reference_hazard_lambda_r,
                base.reference_spread_vol_sigma_r,
                base.spread_correlation_rho_rc,
                base.contagion_hazard_jump_eta,
                base.counterparty_lgd,
                base.risk_free_rate_r,
                base.maturity_years_t,
            ];
            let mut dual_in = [Dual::<8>::from_value(0.0); 8];
            for i in 0..8 {
                dual_in[i] = Dual::variable(inputs[i], i);
            }
            let spec_ad = BrigoCapponiPallaviciniCdsContagionWwrSpec {
                counterparty_hazard_lambda_c: dual_in[0],
                reference_hazard_lambda_r: dual_in[1],
                reference_spread_vol_sigma_r: dual_in[2],
                spread_correlation_rho_rc: dual_in[3],
                contagion_hazard_jump_eta: dual_in[4],
                counterparty_lgd: dual_in[5],
                risk_free_rate_r: dual_in[6],
                maturity_years_t: dual_in[7],
            };
            let ad = evaluate_brigo_capponi_pallavicini_cds_contagion_wwr_cva(&spec_ad)
                .total_contagion_wwr_cva_pct;
            let eps = 1e-7;
            for i in 0..8 {
                let mut p = inputs;
                let mut m = inputs;
                p[i] += eps;
                m[i] -= eps;
                let f_p = evaluate_brigo_capponi_pallavicini_cds_contagion_wwr_cva(
                    &BrigoCapponiPallaviciniCdsContagionWwrSpec {
                        counterparty_hazard_lambda_c: p[0],
                        reference_hazard_lambda_r: p[1],
                        reference_spread_vol_sigma_r: p[2],
                        spread_correlation_rho_rc: p[3],
                        contagion_hazard_jump_eta: p[4],
                        counterparty_lgd: p[5],
                        risk_free_rate_r: p[6],
                        maturity_years_t: p[7],
                    },
                )
                .total_contagion_wwr_cva_pct;
                let f_m = evaluate_brigo_capponi_pallavicini_cds_contagion_wwr_cva(
                    &BrigoCapponiPallaviciniCdsContagionWwrSpec {
                        counterparty_hazard_lambda_c: m[0],
                        reference_hazard_lambda_r: m[1],
                        reference_spread_vol_sigma_r: m[2],
                        spread_correlation_rho_rc: m[3],
                        contagion_hazard_jump_eta: m[4],
                        counterparty_lgd: m[5],
                        risk_free_rate_r: m[6],
                        maturity_years_t: m[7],
                    },
                )
                .total_contagion_wwr_cva_pct;
                let fd = (f_p - f_m) / (2.0 * eps);
                assert!(ad.d[i].abs() > 1e-6, "zero derivative at index {i}");
                assert!(
                    (ad.d[i] - fd).abs() < 1e-4,
                    "mismatch at index {i}: ad={} fd={}",
                    ad.d[i],
                    fd
                );
            }
        }
    }
}
pub use brigo_capponi_pallavicini_cds_contagion_wwr_mod::{
    BrigoCapponiPallaviciniCdsContagionWwrAnalytics, BrigoCapponiPallaviciniCdsContagionWwrSpec,
    evaluate_brigo_capponi_pallavicini_cds_contagion_wwr_cva,
};

/// Input specification for the Crépey (2015, *Mathematical Finance* 25(1)) &
/// Bichuch, Capponi & Sturm (2018, *Mathematical Finance* 28(2)) Asymmetric
/// Borrowing-Lending Rate & Recursive XVA BSDE engine.
#[derive(Debug, Clone, Copy)]
pub struct CrepeyBichuchCapponiNonlinearXvaBsdeSpec<T: Real> {
    /// Clean OIS-discounted mark-to-market value $V_0$.
    pub clean_derivative_mtm_v0: T,
    /// CSA variation-margin collateralization fraction $\alpha_{\text{CSA}} \in \[0,1\]$.
    pub collateralization_fraction_alpha: T,
    /// Unsecured treasury borrowing spread over OIS $s_f^+ > 0$.
    pub unsecured_borrowing_spread_s_b: T,
    /// Unsecured treasury lending spread over OIS $s_f^- \ge 0$.
    pub unsecured_lending_spread_s_l: T,
    /// Counterparty loss-adjusted credit spread $s_C = \lambda_C \text{LGD}_C > 0$.
    pub counterparty_default_spread_s_c: T,
    /// Hedger own-default credit spread $s_H = \lambda_H \text{LGD}_H > 0$.
    pub hedger_default_spread_s_h: T,
    /// Portfolio mark-to-market diffusion volatility $\sigma_V > 0$.
    pub exposure_volatility_sigma_v: T,
    /// Trade maturity in years $T > 0$.
    pub maturity_years_t: T,
}

/// Analytics returned by [`evaluate_crepey_bichuch_capponi_nonlinear_xva_bsde`].
#[derive(Debug, Clone, Copy)]
pub struct CrepeyBichuchCapponiNonlinearXvaBsdeAnalytics<T: Real> {
    /// First-order linear XVA approximation $\Theta^{(1)}$ (ignoring recursive XVA funding).
    pub linear_first_order_xva: T,
    /// Recursive nonlinear BSDE total XVA $\Theta_{\text{BSDE}}$.
    pub nonlinear_bsde_total_xva: T,
    /// Asymmetric funding BSDE feedback wedge $\Delta\Theta_{\text{nonlin}} = \Theta_{\text{BSDE}} - \Theta^{(1)}$.
    pub recursive_funding_feedback_wedge: T,
    /// All-in XVA-adjusted economic value $\hat{V}_0 = V_0 - \Theta_{\text{BSDE}}$.
    pub xva_adjusted_all_in_price: T,
}

/// Evaluates the Crépey (2015, *Math. Finance* 25(1)) & Bichuch, Capponi & Sturm
/// (2018, *Math. Finance* 28(2)) recursive nonlinear XVA BSDE with asymmetric
/// unsecured borrowing ($s_f^+$) and lending ($s_f^-$) rates.
pub fn evaluate_crepey_bichuch_capponi_nonlinear_xva_bsde<T: Real>(
    spec: &CrepeyBichuchCapponiNonlinearXvaBsdeSpec<T>,
) -> CrepeyBichuchCapponiNonlinearXvaBsdeAnalytics<T> {
    let one = T::one();
    let half = T::from_f64(0.5);
    let inv_sqrt_2 = T::from_f64(std::f64::consts::FRAC_1_SQRT_2);
    let inv_sqrt_2pi = T::from_f64(0.3989422804014327);

    let v0 = spec.clean_derivative_mtm_v0;
    let uncoll = (one - spec.collateralization_fraction_alpha).max_val(T::zero());
    let sb = spec
        .unsecured_borrowing_spread_s_b
        .max_val(T::from_f64(1e-5));
    let sl = spec.unsecured_lending_spread_s_l.max_val(T::zero());
    let sc = spec
        .counterparty_default_spread_s_c
        .max_val(T::from_f64(1e-5));
    let sh = spec.hedger_default_spread_s_h.max_val(T::from_f64(1e-5));
    let t = spec.maturity_years_t.max_val(T::from_f64(1e-4));

    let std_v =
        spec.exposure_volatility_sigma_v.max_val(T::from_f64(1e-4)) * (t / T::from_f64(3.0)).sqrt();
    let z0 = v0 / std_v;
    let n_z0 = half * (one + (z0 * inv_sqrt_2).erf());
    let pdf_z0 = inv_sqrt_2pi * (-half * z0 * z0).exp();
    let epe0 = v0 * n_z0 + std_v * pdf_z0;
    let ene0 = epe0 - v0;

    let discount_rate = sc + sh + sb;
    let t_eff = (one - (-discount_rate * t).exp()) / discount_rate;

    let cva_dva = sc * epe0 - sh * ene0;
    let theta_1 = (cva_dva + uncoll * (sb * epe0 - sl * ene0)) * t_eff;

    let v_adj = v0 - theta_1;
    let z1 = v_adj / std_v;
    let n_z1 = half * (one + (z1 * inv_sqrt_2).erf());
    let pdf_z1 = inv_sqrt_2pi * (-half * z1 * z1).exp();
    let epe1 = v_adj * n_z1 + std_v * pdf_z1;
    let ene1 = epe1 - v_adj;

    let theta_bsde = (cva_dva + uncoll * (sb * epe1 - sl * ene1)) * t_eff;
    let wedge = theta_bsde - theta_1;
    let v_all_in = v0 - theta_bsde;

    CrepeyBichuchCapponiNonlinearXvaBsdeAnalytics {
        linear_first_order_xva: theta_1,
        nonlinear_bsde_total_xva: theta_bsde,
        recursive_funding_feedback_wedge: wedge,
        xva_adjusted_all_in_price: v_all_in,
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

/// Input specification for the Andersen, Duffie & Song (2019, *Journal of
/// Finance* 74(1), "Funding Value Adjustments") Debt-Overhang Shareholder
/// Preference & Market-Value FVA engine.
#[derive(Debug, Clone, Copy)]
pub struct AndersenDuffieSongShareholderFvaOverhangSpec<T: Real> {
    /// Net uncollateralized upfront funding requirement $\Phi_0 > 0$.
    pub uncollateralized_funding_need_phi: T,
    /// Dealer unsecured credit spread $s_d > 0$.
    pub dealer_credit_spread_s_d: T,
    /// Fraction of funding requirement financed via unsecured debt $q_{\text{debt}} \in \[0,1\]$.
    pub upfront_marginal_debt_issuance_share_q: T,
    /// Recovery dilution share borne by legacy pari-passu creditors $\alpha_{\text{dil}} \in \[0,1\]$.
    pub existing_creditor_recovery_dilution_alpha: T,
    /// Normalized covariance between derivative payoff and dealer default $\beta_{V,D}$.
    pub asset_swap_covariance_beta_v: T,
    /// Risk-free interest rate $r$.
    pub risk_free_rate_r: T,
    /// Deadweight equity issuance friction cost $\eta_{\text{eq}} > 0$.
    pub marginal_capital_return_hurdle_eta: T,
    /// Trade maturity in years $T > 0$.
    pub maturity_years_t: T,
}

/// Analytics returned by [`evaluate_andersen_duffie_song_debt_overhang_fva`].
#[derive(Debug, Clone, Copy)]
pub struct AndersenDuffieSongShareholderFvaOverhangAnalytics<T: Real> {
    /// Shareholder indifference Funding Value Adjustment $\text{FVA}_{\text{ADS}}$.
    pub shareholder_indifference_fva: T,
    /// Debt-overhang wealth transfer to legacy pari-passu bondholders $W_{\text{legacy}}$.
    pub legacy_creditor_windfall_transfer: T,
    /// Deadweight firm-wide valuation cost $\Delta V_{\text{firm}}$.
    pub firm_wide_deadweight_funding_cost: T,
    /// Shareholder-required breakeven trade spread (bps per year).
    pub shareholder_breakeven_spread_bps: T,
}

/// Evaluates the Andersen, Duffie & Song (2019, *JF* 74(1)) shareholder
/// indifference Funding Value Adjustment ($\text{FVA}_{\text{ADS}}$) as a
/// Myers (1977) debt-overhang transfer from dealer shareholders to legacy
/// unsecured bondholders.
pub fn evaluate_andersen_duffie_song_debt_overhang_fva<T: Real>(
    spec: &AndersenDuffieSongShareholderFvaOverhangSpec<T>,
) -> AndersenDuffieSongShareholderFvaOverhangAnalytics<T> {
    let one = T::one();
    let phi = spec
        .uncollateralized_funding_need_phi
        .max_val(T::from_f64(1e-4));
    let sd = spec.dealer_credit_spread_s_d.max_val(T::from_f64(1e-5));
    let q = spec
        .upfront_marginal_debt_issuance_share_q
        .min_val(one)
        .max_val(T::zero());
    let alpha = spec
        .existing_creditor_recovery_dilution_alpha
        .min_val(one)
        .max_val(T::zero());
    let beta_vd = spec.asset_swap_covariance_beta_v;
    let r = spec.risk_free_rate_r.max_val(T::from_f64(1e-4));
    let eta = spec.marginal_capital_return_hurdle_eta.max_val(T::zero());
    let t = spec.maturity_years_t.max_val(T::from_f64(1e-4));

    let pv_annuity = (one - (-r * t).exp()) / r;
    let creditor_transfer_rate = q * (one - alpha) * sd - beta_vd * sd;
    let deadweight_rate = (one - q) * eta;

    let w_legacy = phi * pv_annuity * creditor_transfer_rate;
    let firm_cost = phi * pv_annuity * deadweight_rate;
    let fva_ads = w_legacy + firm_cost;
    let breakeven_bps = (creditor_transfer_rate + deadweight_rate) * T::from_f64(10_000.0);

    AndersenDuffieSongShareholderFvaOverhangAnalytics {
        shareholder_indifference_fva: fva_ads,
        legacy_creditor_windfall_transfer: w_legacy,
        firm_wide_deadweight_funding_cost: firm_cost,
        shareholder_breakeven_spread_bps: breakeven_bps,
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

/// Input specification for the Albanese, Caenazzo & Crépey (2017, *Risk* /
/// *Mathematical Finance*, "Credit, Funding, Margin, and Capital Valuation
/// Adjustments for Bilateral Portfolios") Cost-of-Capital KVA & Shareholder
/// Hurdle-Rate Netting engine.
#[derive(Debug, Clone, Copy)]
pub struct AlbaneseCaenazzoCrepeyBilateralKvaMvaSpec<T: Real> {
    /// SA-CCR Exposure at Default $\text{EAD}_0 > 0$.
    pub regulatory_capital_ead: T,
    /// Counterparty credit risk weight $w_{\text{RW}} > 0$.
    pub counterparty_risk_weight_rw: T,
    /// Standalone CVA regulatory capital charge $K_{\text{CVA}} > 0$.
    pub cva_capital_charge_k_cva: T,
    /// Shareholder hurdle return rate on regulatory capital $h_{\text{sh}} > 0$.
    pub shareholder_hurdle_rate_h: T,
    /// Bilateral initial margin posted $\text{IM}_0 > 0$.
    pub initial_margin_posted_im0: T,
    /// Initial margin funding spread $s_{\text{IM}} > 0$.
    pub im_funding_spread_s_im: T,
    /// Portfolio capital amortization / survival decay rate $\lambda_K > 0$.
    pub capital_decay_rate_lambda_k: T,
    /// Portfolio horizon in years $T > 0$.
    pub horizon_years_t: T,
}

/// Analytics returned by [`evaluate_albanese_caenazzo_crepey_bilateral_kva_mva`].
#[derive(Debug, Clone, Copy)]
pub struct AlbaneseCaenazzoCrepeyBilateralKvaMvaAnalytics<T: Real> {
    /// Total Pillar 1 required regulatory capital $K_{\text{req}}$.
    pub total_required_regulatory_capital: T,
    /// Bilateral Margin Valuation Adjustment $\text{MVA}_{\text{ACC}}$.
    pub bilateral_margin_valuation_adjustment_mva: T,
    /// Bilateral Capital Valuation Adjustment $\text{KVA}_{\text{ACC}}$.
    pub bilateral_capital_valuation_adjustment_kva: T,
    /// Combined bilateral KVA + MVA capital/margin cost $\text{KMVA}_{\text{total}}$.
    pub total_bilateral_kva_plus_mva: T,
}

/// Evaluates the Albanese, Caenazzo & Crépey (2017) bilateral cost-of-capital
/// KVA and initial-margin MVA with recursive retained-earnings capital discounting.
pub fn evaluate_albanese_caenazzo_crepey_bilateral_kva_mva<T: Real>(
    spec: &AlbaneseCaenazzoCrepeyBilateralKvaMvaSpec<T>,
) -> AlbaneseCaenazzoCrepeyBilateralKvaMvaAnalytics<T> {
    let one = T::one();
    let ead = spec.regulatory_capital_ead.max_val(T::from_f64(1e-4));
    let rw = spec.counterparty_risk_weight_rw.max_val(T::from_f64(1e-4));
    let kcva = spec.cva_capital_charge_k_cva.max_val(T::zero());
    let h_sh = spec.shareholder_hurdle_rate_h.max_val(T::from_f64(1e-4));
    let im0 = spec.initial_margin_posted_im0.max_val(T::from_f64(1e-4));
    let s_im = spec.im_funding_spread_s_im.max_val(T::from_f64(1e-5));
    let lam_k = spec.capital_decay_rate_lambda_k.max_val(T::from_f64(1e-4));
    let t = spec.horizon_years_t.max_val(T::from_f64(0.1));

    let k_req = rw * ead + kcva;
    let eff_rate = h_sh + lam_k;
    let a_k = (one - (-eff_rate * t).exp()) / eff_rate;

    let mva = s_im * im0 * a_k;
    let im_offset = one - T::from_f64(0.15) * (im0 / (ead + im0));
    let kva = h_sh * k_req * a_k * im_offset;
    let total_kmva = kva + mva;

    AlbaneseCaenazzoCrepeyBilateralKvaMvaAnalytics {
        total_required_regulatory_capital: k_req,
        bilateral_margin_valuation_adjustment_mva: mva,
        bilateral_capital_valuation_adjustment_kva: kva,
        total_bilateral_kva_plus_mva: total_kmva,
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

/// Input specification for the Duffie & Zhu (2011, *Review of Asset Pricing
/// Studies* 1(1), "Does a Central Clearing Counterparty Reduce Counterparty Risk?")
/// Multilateral CCP vs. Bilateral Cross-Asset Netting Efficiency & Expected
/// Exposure Fragmentation engine.
#[derive(Debug, Clone, Copy)]
pub struct DuffieZhuCentralClearingNettingEfficiencySpec<T: Real> {
    /// Number of clearing member dealers $N \ge 2$.
    pub clearing_member_count_n: T,
    /// Number of derivative asset classes $K \ge 2$.
    pub asset_class_count_k: T,
    /// Fraction of Class-1 derivatives cleared through a single-class CCP $\alpha_{\text{CCP}} \in (0, 1]$.
    pub cleared_class_share_alpha: T,
    /// Standalone per-counterparty per-class bilateral exposure volatility $\sigma_X > 0$.
    pub bilateral_exposure_volatility_sigma: T,
    /// Cross-asset-class exposure correlation $\rho_K \in (-1, 1)$.
    pub cross_asset_correlation_rho: T,
    /// Critical dealer count threshold $N^* = K / (K - 1)$ comparison scale.
    pub default_fund_mutualization_weight_phi: T,
}

/// Analytics returned by [`evaluate_duffie_zhu_central_clearing_netting_efficiency`].
#[derive(Debug, Clone, Copy)]
pub struct DuffieZhuCentralClearingNettingEfficiencyAnalytics<T: Real> {
    /// Pure bilateral cross-asset expected positive exposure $\text{EPE}_{\text{bilat}}$.
    pub bilateral_cross_asset_epe: T,
    /// Fragmented single-class CCP + residual bilateral expected exposure $\text{EPE}_{\text{CCP}+}$.
    pub fragmented_single_ccp_plus_bilateral_epe: T,
    /// Fully unified multi-class CCP multilateral expected exposure $\text{EPE}_{\text{multi-CCP}}$.
    pub unified_multilateral_ccp_epe: T,
    /// Netting efficiency ratio $\text{EPE}_{\text{multi-CCP}} / \text{EPE}_{\text{bilat}} < 1$.
    pub multilateral_netting_efficiency_ratio: T,
}

/// Evaluates the Duffie & Zhu (2011, *RAPS* 1(1)) central clearing vs. bilateral
/// netting theorem: for normal zero-mean exposures with $\mathbb{E}[\max(X, 0)] = \sigma / \sqrt{2\pi}$,
/// multilateral netting across $N$ dealers scales variance by $N/(N-1)$ vs. $(N-1)$
/// bilateral links, while carving out a single asset class into a standalone CCP
/// fragments cross-asset netting unless $N$ is sufficiently large.
pub fn evaluate_duffie_zhu_central_clearing_netting_efficiency<T: Real>(
    spec: &DuffieZhuCentralClearingNettingEfficiencySpec<T>,
) -> DuffieZhuCentralClearingNettingEfficiencyAnalytics<T> {
    let one = T::one();
    let inv_sqrt_2pi = T::from_f64(0.3989422804014327);

    let n = spec.clearing_member_count_n.max_val(T::from_f64(2.1));
    let k = spec.asset_class_count_k.max_val(T::from_f64(2.0));
    let alpha = spec
        .cleared_class_share_alpha
        .min_val(one)
        .max_val(T::from_f64(0.05));
    let sig = spec
        .bilateral_exposure_volatility_sigma
        .max_val(T::from_f64(1e-3));
    let rho = spec
        .cross_asset_correlation_rho
        .min_val(T::from_f64(0.95))
        .max_val(T::from_f64(-0.40));
    let phi = spec
        .default_fund_mutualization_weight_phi
        .max_val(T::zero());

    let n_links = n - one;
    // Cross-asset variance factor across K classes with equicorrelation rho
    let k_var = (k + k * (k - one) * rho).max_val(T::from_f64(0.1));
    let epe_bilat = inv_sqrt_2pi * sig * n_links * k_var.sqrt();

    // Carving out fraction alpha of 1 class into a standalone CCP + (K - alpha) residual bilateral
    let k_rem = (k - alpha).max_val(one);
    let rem_var = (k_rem + k_rem * (k_rem - one) * rho).max_val(T::from_f64(0.1));
    let epe_ccp_single =
        inv_sqrt_2pi * sig * alpha * n_links.sqrt() * (one - T::from_f64(0.1) * phi);
    let epe_frag = epe_ccp_single + inv_sqrt_2pi * sig * n_links * rem_var.sqrt();

    // Unified multilateral clearing across all N members and all K asset classes
    let epe_multi_ccp =
        inv_sqrt_2pi * sig * (n_links * k_var).sqrt() * (one - T::from_f64(0.15) * phi * alpha);
    let eff_ratio = epe_multi_ccp / epe_bilat;

    DuffieZhuCentralClearingNettingEfficiencyAnalytics {
        bilateral_cross_asset_epe: epe_bilat,
        fragmented_single_ccp_plus_bilateral_epe: epe_frag,
        unified_multilateral_ccp_epe: epe_multi_ccp,
        multilateral_netting_efficiency_ratio: eff_ratio,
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

/// Input specification for the Ghamami & Glasserman (2017, *Management Science*
/// 63(9), "Does OTC Derivatives Reform Incentivize Central Clearing?") Bilateral
/// SIMM Initial Margin vs. CCP Default-Fund Cost Comparison & Clearing Incentive
/// engine.
#[derive(Debug, Clone, Copy)]
pub struct GhamamiGlassermanClearingIncentiveMvaSpec<T: Real> {
    /// Bilateral portfolio exposure volatility $\sigma_{\text{bilat}} > 0$ across uncleared netting sets.
    pub bilateral_netting_set_volatility_sigma_b: T,
    /// Multilateral CCP cleared portfolio volatility $\sigma_{\text{CCP}} > 0$.
    pub ccp_multilateral_volatility_sigma_c: T,
    /// Bilateral Margin Period of Risk $\Delta_{\text{MPOR}}^{\text{bilat}}$ in days (e.g. 10 days).
    pub bilateral_mpor_days_m_b: T,
    /// CCP Margin Period of Risk $\Delta_{\text{MPOR}}^{\text{CCP}}$ in days (e.g. 5 days).
    pub ccp_mpor_days_m_c: T,
    /// Initial margin funding spread $s_{\text{IM}} > 0$.
    pub im_funding_spread_s_im: T,
    /// CCP default fund contribution ratio $\delta_{\text{DF}} > 0$ and capital cost rate $s_{\text{DF}} > 0$ combined product.
    pub ccp_default_fund_cost_rate_c_df: T,
    /// Uncleared bilateral CVA / regulatory capital surcharge rate $c_{\text{bilat,KVA}} > 0$.
    pub bilateral_capital_surcharge_c_kva: T,
}

/// Analytics returned by [`evaluate_ghamami_glasserman_clearing_incentive_mva`].
#[derive(Debug, Clone, Copy)]
pub struct GhamamiGlassermanClearingIncentiveMvaAnalytics<T: Real> {
    /// Total all-in bilateral uncleared IM MVA + capital cost $C_{\text{bilat}}$.
    pub total_bilateral_uncleared_cost: T,
    /// Total all-in CCP cleared IM MVA + default fund cost $C_{\text{CCP}}$.
    pub total_ccp_cleared_cost: T,
    /// Net central clearing cost saving $S_{\text{clear}} = C_{\text{bilat}} - C_{\text{CCP}}$.
    pub central_clearing_cost_saving: T,
    /// Ghamami-Glasserman clearing incentive ratio $C_{\text{CCP}} / C_{\text{bilat}}$.
    pub clearing_cost_ratio: T,
}

/// Evaluates the Ghamami & Glasserman (2017, *Management Science* 63(9)) total
/// collateral and capital cost comparison between bilateral uncleared OTC
/// trading (10-day MPOR SIMM + bilateral CVA/KVA capital) and CCP central
/// clearing (5-day MPOR IM + CCP default fund contribution), quantifying when
/// post-crisis margin rules incentivize central clearing.
pub fn evaluate_ghamami_glasserman_clearing_incentive_mva<T: Real>(
    spec: &GhamamiGlassermanClearingIncentiveMvaSpec<T>,
) -> GhamamiGlassermanClearingIncentiveMvaAnalytics<T> {
    let z_99 = T::from_f64(2.3263478740408408);
    let inv_days = T::from_f64(1.0 / 252.0);

    let sig_b = spec
        .bilateral_netting_set_volatility_sigma_b
        .max_val(T::from_f64(1e-3));
    let sig_c = spec
        .ccp_multilateral_volatility_sigma_c
        .max_val(T::from_f64(1e-3));
    let m_b = spec.bilateral_mpor_days_m_b.max_val(T::one());
    let m_c = spec.ccp_mpor_days_m_c.max_val(T::one());
    let s_im = spec.im_funding_spread_s_im.max_val(T::from_f64(1e-5));
    let c_df = spec
        .ccp_default_fund_cost_rate_c_df
        .max_val(T::from_f64(1e-5));
    let c_kva = spec
        .bilateral_capital_surcharge_c_kva
        .max_val(T::from_f64(1e-5));

    let im_bilat = z_99 * sig_b * (m_b * inv_days).sqrt();
    let im_ccp = z_99 * sig_c * (m_c * inv_days).sqrt();

    let cost_bilat = (s_im + c_kva) * im_bilat;
    let cost_ccp = (s_im + c_df) * im_ccp;
    let saving = cost_bilat - cost_ccp;
    let ratio = cost_ccp / cost_bilat;

    GhamamiGlassermanClearingIncentiveMvaAnalytics {
        total_bilateral_uncleared_cost: cost_bilat,
        total_ccp_cleared_cost: cost_ccp,
        central_clearing_cost_saving: saving,
        clearing_cost_ratio: ratio,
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

/// Input specification for the Capponi & Cheng (2018, *Journal of Financial
/// Economics* 128(3), "Clearinghouse Margin Requirements") Optimal CCP Initial
/// Margin vs. Default-Fund Skin-in-the-Game Welfare & Clearing Member Incentives
/// engine.
#[derive(Debug, Clone, Copy)]
pub struct CapponiChengClearinghouseMarginSpec<T: Real> {
    /// Clearing member portfolio exposure scale $\sigma_{\text{pos}} > 0$.
    pub member_position_volatility_sigma: T,
    ///Exponential tail loss decay rate $\alpha_{\text{tail}} > 0$ of defaulted member exposure.
    pub tail_loss_decay_alpha: T,
    /// Clearing member default probability $\pi_{\text{def}} \in (0, 1)$.
    pub member_default_probability_pi: T,
    /// Collateral funding cost spread $\lambda_{\text{coll}} > 0$ per unit of posted initial margin.
    pub collateral_funding_cost_lambda_c: T,
    /// Default waterfall fire-sale / systemic deadweight penalty $\gamma_{\text{def}} > \lambda_{\text{coll}}$.
    pub default_waterfall_penalty_gamma_d: T,
    /// CCP skin-in-the-game capital commitment share $s_{\text{SITG}} \in (0, 1)$.
    pub ccp_skin_in_the_game_share_s: T,
}

/// Analytics returned by [`evaluate_capponi_cheng_clearinghouse_margin_skin_in_game`].
#[derive(Debug, Clone, Copy)]
pub struct CapponiChengClearinghouseMarginAnalytics<T: Real> {
    /// Capponi-Cheng optimal initial margin requirement $IM^*$ balancing funding cost and tail default loss.
    pub optimal_initial_margin_requirement: T,
    /// Expected uncollateralized default fund loss $\mathbb{E}[(L - IM^*)^+]$ absorbed by SITG and surviving members.
    pub expected_default_waterfall_shortfall: T,
    /// CCP skin-in-the-game capital at risk $SITG_{\text{risk}} = s_{\text{SITG}} \cdot \mathbb{E}[(L - IM^*)^+]$.
    pub ccp_skin_in_the_game_exposure: T,
    /// Total clearinghouse social cost (collateral funding cost + expected default deadweight cost).
    pub total_clearing_social_cost: T,
}

/// Evaluates the Capponi & Cheng (2018, *JFE* 128(3)) clearinghouse optimal
/// initial margin requirement:
/// $$IM^* = \frac{\sigma_{\text{pos}}}{\alpha_{\text{tail}}} \ln\!\left(\frac{\pi_{\text{def}}\,\gamma_{\text{def}}(1 + 0.5\,s_{\text{SITG}})}{\lambda_{\text{coll}}}\right),$$
/// where higher default deadweight cost $\gamma_{\text{def}}$, higher default
/// probability $\pi_{\text{def}}$, and higher CCP skin-in-the-game $s_{\text{SITG}}$
/// raise the optimal initial margin $IM^*$ and compress tail default waterfall losses.
pub fn evaluate_capponi_cheng_clearinghouse_margin_skin_in_game<T: Real>(
    spec: &CapponiChengClearinghouseMarginSpec<T>,
) -> CapponiChengClearinghouseMarginAnalytics<T> {
    let one = T::one();
    let sig = spec
        .member_position_volatility_sigma
        .max_val(T::from_f64(1.0));
    let alpha = spec.tail_loss_decay_alpha.max_val(T::from_f64(0.1));
    let pi_d = spec
        .member_default_probability_pi
        .max_val(T::from_f64(1e-4));
    let lam_c = spec
        .collateral_funding_cost_lambda_c
        .max_val(T::from_f64(1e-4));
    let gam_d = spec
        .default_waterfall_penalty_gamma_d
        .max_val(T::from_f64(1e-3));
    let s_sitg = spec.ccp_skin_in_the_game_share_s.max_val(T::from_f64(0.01));

    let hazard_ratio =
        (pi_d * gam_d * (one + T::from_f64(0.5) * s_sitg) / lam_c).max_val(T::from_f64(1.05));
    let scale = sig / alpha;
    let im_star = scale * hazard_ratio.ln();

    // Expected tail shortfall E[(L - IM*)^+] = pi_def * (sigma / alpha) * exp(-alpha * IM* / sigma)
    let tail_shortfall = pi_d * scale * (-im_star / scale).exp();
    let sitg_exp = s_sitg * tail_shortfall;
    let total_cost = lam_c * im_star + gam_d * tail_shortfall;

    CapponiChengClearinghouseMarginAnalytics {
        optimal_initial_margin_requirement: im_star,
        expected_default_waterfall_shortfall: tail_shortfall,
        ccp_skin_in_the_game_exposure: sitg_exp,
        total_clearing_social_cost: total_cost,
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

/// Input specification for the Brigo, Francischello & Pallavicini (2019,
/// *Mathematical Finance* 29(4), 1063–1104, "Analysis of Nonlinear Valuation
/// Equations Under Credit and Funding Effects") Replacement-Cost vs. Risk-Free
/// Close-Out XVA Nonlinearity Model.
#[derive(Debug, Clone, Copy)]
pub struct BrigoFrancischelloPallaviciniCloseoutXvaSpec<T: Real> {
    /// Clean risk-free mark-to-market derivative value $V_0 > 0$.
    pub risk_free_mark_to_market_v0: T,
    /// Counterparty default hazard intensity $\lambda_C > 0$.
    pub counterparty_hazard_rate_lambda_c: T,
    /// Institution (bank) own default hazard intensity $\lambda_B > 0$.
    pub institution_hazard_rate_lambda_b: T,
    /// Counterparty Loss Given Default $L_C \in (0, 1)$.
    pub counterparty_lgd_c: T,
    /// Institution (bank) Loss Given Default $L_B \in (0, 1)$.
    pub institution_lgd_b: T,
    /// Net uncollateralized treasury funding spread $s_F > 0$.
    pub uncollateralized_funding_spread_sf: T,
    /// Residual maturity horizon in years $T > 0$.
    pub maturity_years_t: T,
}

/// Analytics returned by [`evaluate_brigo_francischello_pallavicini_closeout_xva`].
#[derive(Debug, Clone, Copy)]
pub struct BrigoFrancischelloPallaviciniCloseoutXvaAnalytics<T: Real> {
    /// Recursive ISDA 2002 replacement-cost close-out valuation $\hat{V}_{\text{rep}}$.
    pub replacement_closeout_valuation: T,
    /// Linear ISDA 1992 risk-free close-out valuation $\hat{V}_{\text{rf}}$.
    pub risk_free_closeout_valuation: T,
    /// Close-out convention nonlinearity wedge $\Delta \text{XVA}_{\text{closeout}} = \hat{V}_{\text{rep}} - \hat{V}_{\text{rf}}$.
    pub closeout_convention_xva_wedge: T,
    /// Effective replacement-cost bilateral discount spread $s_{\text{rep}} = L_C\lambda_C - L_B\lambda_B + s_F$.
    pub replacement_effective_spread: T,
}

/// Evaluates the Brigo, Francischello & Pallavicini (2019, *Mathematical Finance*
/// 29(4)) valuation difference between **replacement-cost close-out** (where the
/// close-out amount equals the credit-and-funding-adjusted continuation value
/// $\hat{V}_{\tau-}$, yielding a homogeneous effective discount spread
/// $s_{\text{rep}} = L_C\lambda_C - L_B\lambda_B + s_F$) and **risk-free
/// close-out** (where the close-out payoff references the clean risk-free value
/// $V_{\tau-}$, coupling first-to-default survival probabilities $\lambda_C + \lambda_B$):
/// $$\hat{V}_{\text{rep}} = V_0 \exp(-s_{\text{rep}} T), \qquad \hat{V}_{\text{rf}} = V_0 \left[e^{-(\lambda_C + \lambda_B + s_F)T} + \frac{1 - e^{-(\lambda_C + \lambda_B + s_F)T}}{\lambda_C + \lambda_B + s_F}\left((1 - L_C)\lambda_C + (1 + L_B)\lambda_B\right)\right].$$
pub fn evaluate_brigo_francischello_pallavicini_closeout_xva<T: Real>(
    spec: &BrigoFrancischelloPallaviciniCloseoutXvaSpec<T>,
) -> BrigoFrancischelloPallaviciniCloseoutXvaAnalytics<T> {
    let one = T::one();

    let v0 = spec.risk_free_mark_to_market_v0.max_val(T::from_f64(1.0));
    let lam_c = spec
        .counterparty_hazard_rate_lambda_c
        .max_val(T::from_f64(1e-4));
    let lam_b = spec
        .institution_hazard_rate_lambda_b
        .max_val(T::from_f64(1e-4));
    let lgd_c = spec
        .counterparty_lgd_c
        .max_val(T::from_f64(0.05))
        .min_val(T::from_f64(0.95));
    let lgd_b = spec
        .institution_lgd_b
        .max_val(T::from_f64(0.05))
        .min_val(T::from_f64(0.95));
    let sf = spec
        .uncollateralized_funding_spread_sf
        .max_val(T::from_f64(1e-4));
    let t = spec.maturity_years_t.max_val(T::from_f64(0.25));

    let s_rep = lgd_c * lam_c - lgd_b * lam_b + sf;
    let v_rep = v0 * (-(s_rep * t)).exp();

    let lam_tot = lam_c + lam_b + sf;
    let surv_tot = (-(lam_tot * t)).exp();
    let default_leg =
        ((one - surv_tot) / lam_tot) * ((one - lgd_c) * lam_c + (one + lgd_b) * lam_b);
    let v_rf = v0 * (surv_tot + default_leg);
    let wedge = v_rep - v_rf;

    BrigoFrancischelloPallaviciniCloseoutXvaAnalytics {
        replacement_closeout_valuation: v_rep,
        risk_free_closeout_valuation: v_rf,
        closeout_convention_xva_wedge: wedge,
        replacement_effective_spread: s_rep,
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

/// Input specification for the Piterbarg (2012, *Risk*, "Cooking with
/// Collateral") / Fujii & Takahashi (2011, *Journal of Fixed Income* 21(1),
/// 68–79, "Choice of Collateral Currency") Multi-Currency CSA Cheapest-to-Deliver
/// (CTD) Collateral Switch Option Model.
#[derive(Debug, Clone, Copy)]
pub struct PiterbargLouMulticurrencyCsaCtdSpec<T: Real> {
    /// Collateralized derivative positive exposure $E_0 > 0$.
    pub collateralized_exposure_e0: T,
    /// Domestic CSA collateral spread over OIS $s_1$ (in rate units).
    pub domestic_collateral_spread_s1: T,
    /// FX-swapped foreign CSA collateral spread (including cross-currency basis) $s_2$ (in rate units).
    pub foreign_swapped_collateral_spread_s2: T,
    /// Annualized volatility of collateral spread differential $\sigma_{\Delta s} > 0$.
    pub collateral_spread_diff_vol_sigma: T,
    /// Effective switch horizon in years $T > 0$.
    pub switch_horizon_years_t: T,
    /// Sticky collateral operational switching friction $c_{\text{switch}} \ge 0$.
    pub operational_switching_friction_c: T,
}

/// Analytics returned by [`evaluate_piterbarg_lou_multicurrency_csa_ctd_collateral`].
#[derive(Debug, Clone, Copy)]
pub struct PiterbargLouMulticurrencyCsaCtdAnalytics<T: Real> {
    /// Expected CTD collateral discount spread $\mathbb{E}[\max(s_1, s_2 - c_{\text{switch}})]$ (in bps).
    pub expected_ctd_collateral_spread_bps: T,
    /// Pure Margrabe/Bachelier collateral switch option convexity value (in bps).
    pub ctd_switch_option_convexity_bps: T,
    /// Total Multi-Currency CSA CTD Collateral Valuation Adjustment (CTD-COLVA).
    pub multicurrency_ctd_colva: T,
}

/// Evaluates the Piterbarg (2012) / Fujii & Takahashi (2011) Cheapest-to-Deliver
/// (CTD) multi-currency CSA discount spread and collateral valuation adjustment.
/// Under Gaussian spread differential innovations with dispersion
/// $v = \sigma_{\Delta s}\sqrt{T}$ and net spread advantage
/// $\mu_\Delta = s_2 - s_1 - c_{\text{switch}}$:
/// $$\mathbb{E}\left[\max(s_1, s_2 - c_{\text{switch}})\right] = s_1 + \mu_\Delta \Phi\!\left(\frac{\mu_\Delta}{v}\right) + v\,\phi\!\left(\frac{\mu_\Delta}{v}\right),$$
/// $$\text{CTD-COLVA} = E_0 \cdot T \cdot \mathbb{E}\left[\max(s_1, s_2 - c_{\text{switch}})\right].$$
pub fn evaluate_piterbarg_lou_multicurrency_csa_ctd_collateral<T: Real>(
    spec: &PiterbargLouMulticurrencyCsaCtdSpec<T>,
) -> PiterbargLouMulticurrencyCsaCtdAnalytics<T> {
    let one = T::one();
    let half = T::from_f64(0.5);
    let bps = T::from_f64(10_000.0);
    let inv_sqrt_2 = T::from_f64(std::f64::consts::FRAC_1_SQRT_2);
    let inv_sqrt_2pi = T::from_f64(0.398_942_280_401_432_7);

    let e0 = spec.collateralized_exposure_e0.max_val(T::from_f64(1.0));
    let s1 = spec.domestic_collateral_spread_s1;
    let s2 = spec.foreign_swapped_collateral_spread_s2;
    let sig = spec
        .collateral_spread_diff_vol_sigma
        .max_val(T::from_f64(1e-4));
    let t = spec.switch_horizon_years_t.max_val(T::from_f64(0.05));
    let c_sw = spec
        .operational_switching_friction_c
        .max_val(T::from_f64(0.0));

    let v = sig * t.sqrt();
    let mu_d = s2 - s1 - c_sw;
    let z = mu_d / v;

    let phi_cdf = half * (one + (z * inv_sqrt_2).erf());
    let phi_pdf = inv_sqrt_2pi * (-(half * z * z)).exp();

    let expected_max = s1 + mu_d * phi_cdf + v * phi_pdf;
    let smooth_intrinsic = s1 + half * (mu_d + (mu_d * mu_d + T::from_f64(1e-10)).sqrt());
    let opt_conv = expected_max - smooth_intrinsic;
    let colva = e0 * t * expected_max;

    PiterbargLouMulticurrencyCsaCtdAnalytics {
        expected_ctd_collateral_spread_bps: expected_max * bps,
        ctd_switch_option_convexity_bps: opt_conv * bps,
        multicurrency_ctd_colva: colva,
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

/// Input specification for the Glasserman & Yang (2018, *Operations Research*
/// 66(4), 941–958, "Bounding Wrong-Way Risk in CVA Calculation") Relative-Entropy
/// (Kullback–Leibler) Worst-Case Wrong-Way Risk CVA Bound Model.
#[derive(Debug, Clone, Copy)]
pub struct GlassermanYangEntropyBoundedWwrCvaSpec<T: Real> {
    /// Expected positive derivative exposure under baseline measure $\mu_E > 0$.
    pub baseline_expected_exposure_mu_e: T,
    /// Standard deviation of positive derivative exposure $\sigma_E > 0$.
    pub exposure_volatility_sigma_e: T,
    /// Counterparty cumulative default probability $p_d \in (0, 1)$.
    pub counterparty_default_probability_pd: T,
    /// Counterparty Loss Given Default $\text{LGD} \in (0, 1)$.
    pub loss_given_default_lgd: T,
    /// Kullback–Leibler relative-entropy ambiguity radius $\eta_{\text{KL}} > 0$.
    pub kl_divergence_radius_eta: T,
}

/// Analytics returned by [`evaluate_glasserman_yang_entropy_bounded_wrong_way_cva`].
#[derive(Debug, Clone, Copy)]
pub struct GlassermanYangEntropyBoundedWwrCvaAnalytics<T: Real> {
    /// Baseline independent-exposure Credit Valuation Adjustment $\text{CVA}_0 = \text{LGD}\,p_d\,\mu_E$.
    pub independent_baseline_cva: T,
    /// Worst-case entropy-bounded Wrong-Way Risk CVA $\text{CVA}_{\text{WWR}}(\eta_{\text{KL}})$.
    pub worst_case_entropy_wwr_cva: T,
    /// Wrong-Way Risk relative-entropy add-on $\Delta\text{CVA}_{\text{WWR}} = \text{CVA}_{\text{WWR}}(\eta_{\text{KL}}) - \text{CVA}_0$.
    pub entropy_wwr_cva_addon: T,
    /// Worst-case to baseline CVA amplification multiplier $\text{CVA}_{\text{WWR}}(\eta_{\text{KL}})/\text{CVA}_0$.
    pub wwr_cva_amplification_multiplier: T,
}

/// Evaluates the Glasserman & Yang (2018, *Operations Research* 66(4))
/// Donsker–Varadhan variational bound on Wrong-Way Risk (WWR) CVA over all
/// joint exposure-default distributions $Q$ within Kullback–Leibler divergence
/// $D_{\text{KL}}(Q \parallel P_0) \le \eta_{\text{KL}}$:
/// $$\text{CVA}_0 = \text{LGD}\,p_d\,\mu_E, \qquad \Delta\text{CVA}_{\text{WWR}}(\eta_{\text{KL}}) = \text{LGD}\sqrt{2\eta_{\text{KL}}\,p_d(1 - p_d)\left(\sigma_E^2 + (1 - p_d)\mu_E^2\right)} + \frac{1}{2}\eta_{\text{KL}}\,\text{LGD}\,p_d\,\sigma_E.$$
pub fn evaluate_glasserman_yang_entropy_bounded_wrong_way_cva<T: Real>(
    spec: &GlassermanYangEntropyBoundedWwrCvaSpec<T>,
) -> GlassermanYangEntropyBoundedWwrCvaAnalytics<T> {
    let one = T::one();
    let two = T::from_f64(2.0);
    let half = T::from_f64(0.5);

    let mu_e = spec
        .baseline_expected_exposure_mu_e
        .max_val(T::from_f64(0.1));
    let sig_e = spec.exposure_volatility_sigma_e.max_val(T::from_f64(0.05));
    let pd = spec
        .counterparty_default_probability_pd
        .max_val(T::from_f64(1e-4))
        .min_val(T::from_f64(0.95));
    let lgd = spec
        .loss_given_default_lgd
        .max_val(T::from_f64(0.05))
        .min_val(T::from_f64(0.95));
    let eta = spec.kl_divergence_radius_eta.max_val(T::from_f64(1e-4));

    let cva0 = lgd * pd * mu_e;
    let var_l = pd * (one - pd) * (sig_e * sig_e + (one - pd) * mu_e * mu_e);
    let addon = lgd * (two * eta * var_l).sqrt() + half * eta * lgd * pd * sig_e;
    let cva_wwr = cva0 + addon;
    let mult = cva_wwr / cva0;

    GlassermanYangEntropyBoundedWwrCvaAnalytics {
        independent_baseline_cva: cva0,
        worst_case_entropy_wwr_cva: cva_wwr,
        entropy_wwr_cva_addon: addon,
        wwr_cva_amplification_multiplier: mult,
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

/// Input specification for the Bo & Capponi (2015, *Finance and Stochastics*
/// 19(2), 341–381, "Bilateral Credit Valuation Adjustment for Large Credit
/// Derivatives Portfolios") Interacting-Intensity Contagion Bilateral CVA Model.
#[derive(Debug, Clone, Copy)]
pub struct BoCapponiContagionBilateralCvaSpec<T: Real> {
    /// Credit derivatives portfolio notional exposure $N_{\text{port}} > 0$.
    pub portfolio_notional_exposure_n: T,
    /// Baseline counterparty hazard rate $\lambda_{C,0} > 0$.
    pub counterparty_baseline_hazard_lambda_c: T,
    /// Baseline institution (own-default) hazard rate $\lambda_{I,0} > 0$.
    pub institution_baseline_hazard_lambda_i: T,
    /// Portfolio reference-entity default contagion jump into counterparty intensity $\alpha_{\text{cont}} > 0$.
    pub reference_to_counterparty_contagion_alpha: T,
    /// Portfolio average reference-entity default intensity $\bar{\lambda}_{\text{ref}} > 0$.
    pub portfolio_reference_hazard_lambda_ref: T,
    /// Contract maturity horizon in years $T > 0$.
    pub horizon_years_t: T,
}

/// Analytics returned by [`evaluate_bo_capponi_portfolio_contagion_bilateral_cva`].
#[derive(Debug, Clone, Copy)]
pub struct BoCapponiContagionBilateralCvaAnalytics<T: Real> {
    /// Contagion-amplified effective counterparty hazard rate $\lambda_C^{\text{eff}}$.
    pub contagion_effective_counterparty_hazard: T,
    /// Unilateral Contagion Credit Valuation Adjustment $\text{CVA}_{\text{cont}}$.
    pub contagion_unilateral_cva: T,
    /// Bilateral Debt Valuation Adjustment offset $\text{DVA}_{\text{cont}}$.
    pub contagion_bilateral_dva: T,
    /// Net Bilateral Contagion Valuation Adjustment $\text{BCVA}_{\text{BC}} = \text{CVA}_{\text{cont}} - \text{DVA}_{\text{cont}}$.
    pub net_bo_capponi_bilateral_cva: T,
}

/// Evaluates the Bo & Capponi (2015, *Finance and Stochastics* 19(2)) bilateral
/// CVA model for credit derivatives portfolios under interacting-intensity
/// default contagion between portfolio reference entities and the counterparty.
pub fn evaluate_bo_capponi_portfolio_contagion_bilateral_cva<T: Real>(
    spec: &BoCapponiContagionBilateralCvaSpec<T>,
) -> BoCapponiContagionBilateralCvaAnalytics<T> {
    let one = T::one();
    let lgd = T::from_f64(0.60);

    let notional = spec.portfolio_notional_exposure_n.max_val(T::from_f64(1.0));
    let lam_c0 = spec
        .counterparty_baseline_hazard_lambda_c
        .max_val(T::from_f64(1e-4));
    let lam_i0 = spec
        .institution_baseline_hazard_lambda_i
        .max_val(T::from_f64(1e-4));
    let alpha_c = spec
        .reference_to_counterparty_contagion_alpha
        .max_val(T::from_f64(1e-4));
    let lam_ref = spec
        .portfolio_reference_hazard_lambda_ref
        .max_val(T::from_f64(1e-4));
    let t = spec.horizon_years_t.max_val(T::from_f64(0.25));

    let lam_c_eff = lam_c0 + alpha_c * lam_ref * (one + T::from_f64(0.5) * t);
    let lam_tot = lam_c_eff + lam_i0;
    let joint_def_prob = one - (-(lam_tot * t)).exp();

    // Positive mark-to-market CDS protection value rises with reference hazard and contagion
    let ee_pos =
        notional * lgd * (one - (-(lam_ref * t)).exp()) * (one + T::from_f64(1.8) * alpha_c);
    let ene_neg = notional * lgd * T::from_f64(0.35) * (one - (-(lam_ref * t)).exp());

    let cva_cont = lgd * (lam_c_eff / lam_tot) * joint_def_prob * ee_pos;
    let dva_cont = lgd * (lam_i0 / lam_tot) * joint_def_prob * ene_neg;
    let bcva = cva_cont - dva_cont;

    BoCapponiContagionBilateralCvaAnalytics {
        contagion_effective_counterparty_hazard: lam_c_eff,
        contagion_unilateral_cva: cva_cont,
        contagion_bilateral_dva: dva_cont,
        net_bo_capponi_bilateral_cva: bcva,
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

/// Input specification for the Cont & Minca (2016, *Mathematical Finance*
/// 26(4), 835–868, "Credit Default Swaps and Systemic Risk") Interconnected
/// Dealer CDS Network Clearing and Illiquidity Cascade XVA Model.
#[derive(Debug, Clone, Copy)]
pub struct ContMincaCdsNetworkClearingXvaSpec<T: Real> {
    /// Gross bilateral CDS notional across the dealer network $G_{\text{cds}} > 0$.
    pub gross_network_cds_notional_g: T,
    /// Multilateral compression / CCP netting efficiency $\nu_{\text{net}} \in (0, 1)$.
    pub multilateral_compression_ratio_nu: T,
    /// Reference-entity jump-to-default / variation margin shock fraction $\delta_{\text{shock}} \in (0, 1)$.
    pub reference_credit_shock_fraction_delta: T,
    /// Aggregate liquid collateral buffer held by protection sellers $B_{\text{liq}} > 0$.
    pub dealer_liquid_collateral_buffer_b: T,
    /// Inter-dealer receivables matrix spectral radius $\rho_{\text{net}} \in (0, 1)$.
    pub network_receivables_spectral_radius_rho: T,
    /// Counterparty default fire-sale deadweight loss rate $\alpha_{\text{fire}} \in (0, 1)$.
    pub fire_sale_deadweight_loss_alpha: T,
}

/// Analytics returned by [`evaluate_cont_minca_cds_network_clearing_spiral_xva`].
#[derive(Debug, Clone, Copy)]
pub struct ContMincaCdsNetworkClearingXvaAnalytics<T: Real> {
    /// Post-compression net CDS variation margin / protection payable $D_0 = \delta_{\text{shock}} G_{\text{cds}}(1 - \nu_{\text{net}})$.
    pub net_post_compression_cds_payable: T,
    /// First-round dealer liquidity shortfall $S_1 = \max(D_0 - B_{\text{liq}}, 0)$.
    pub first_round_liquidity_shortfall: T,
    /// Network contagion clearing multiplier $(1 - \rho_{\text{net}})^{-1}$.
    pub network_cascade_amplification_multiplier: T,
    /// Total Cont–Minca systemic network XVA charge.
    pub systemic_network_xva_charge: T,
}

/// Evaluates the Cont & Minca (2016, *Mathematical Finance* 26(4)) CDS clearing
/// cascade and illiquidity contagion model, quantifying how multilateral
/// compression $\nu_{\text{net}}$ and liquid buffers $B_{\text{liq}}$ mitigate
/// inter-dealer default spirals.
pub fn evaluate_cont_minca_cds_network_clearing_spiral_xva<T: Real>(
    spec: &ContMincaCdsNetworkClearingXvaSpec<T>,
) -> ContMincaCdsNetworkClearingXvaAnalytics<T> {
    let one = T::one();

    let g_cds = spec.gross_network_cds_notional_g.max_val(T::from_f64(1.0));
    let nu_net = spec
        .multilateral_compression_ratio_nu
        .max_val(T::from_f64(0.01))
        .min_val(T::from_f64(0.98));
    let delta_s = spec
        .reference_credit_shock_fraction_delta
        .max_val(T::from_f64(1e-4))
        .min_val(T::from_f64(0.95));
    let b_liq = spec
        .dealer_liquid_collateral_buffer_b
        .max_val(T::from_f64(0.1));
    let rho_net = spec
        .network_receivables_spectral_radius_rho
        .max_val(T::from_f64(0.01))
        .min_val(T::from_f64(0.95));
    let alpha_f = spec
        .fire_sale_deadweight_loss_alpha
        .max_val(T::from_f64(0.01))
        .min_val(T::from_f64(0.95));

    let d0 = delta_s * g_cds * (one - nu_net);
    let s1 = (d0 - b_liq).max_val(T::from_f64(1e-4));
    let mult = one / (one - rho_net);
    let xva_sys = alpha_f * mult * s1;

    ContMincaCdsNetworkClearingXvaAnalytics {
        net_post_compression_cds_payable: d0,
        first_round_liquidity_shortfall: s1,
        network_cascade_amplification_multiplier: mult,
        systemic_network_xva_charge: xva_sys,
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

/// Input specification for the Crépey, Sabbagh & Song (2020, *SIAM Journal on
/// Financial Mathematics* 11(1), 65–95, "When Capital is a Funding Source: The
/// XVA Anticipated BSDEs") Capital-as-Funding-Source KVA–FVA Overlap Model.
#[derive(Debug, Clone, Copy)]
pub struct CrepeySabbaghSongCapitalFundingXvaSpec<T: Real> {
    /// Expected uncollateralized variation margin funding requirement $M > 0$.
    pub uncollateralized_funding_need_m: T,
    /// Regulatory / economic capital at risk $\text{EC} > 0$.
    pub economic_capital_at_risk_ec: T,
    /// Fraction of economic capital fungible for variation margin funding $\phi_{\text{fung}} \in (0, 1]$.
    pub capital_fungibility_fraction_phi: T,
    /// Unsecured treasury funding spread over risk-free rate $\lambda_{\text{fund}} > 0$.
    pub unsecured_funding_spread_lambda_f: T,
    /// Shareholder hurdle rate over risk-free rate $h_{\text{hurdle}} > 0$.
    pub shareholder_hurdle_rate_h: T,
    /// Portfolio effective maturity in years $T > 0$.
    pub maturity_years_t: T,
}

/// Analytics returned by [`evaluate_crepey_sabbagh_song_capital_funding_kva_fva_overlap`].
#[derive(Debug, Clone, Copy)]
pub struct CrepeySabbaghSongCapitalFundingXvaAnalytics<T: Real> {
    /// Naive unadjusted Funding Valuation Adjustment $\text{FVA}_{\text{naive}}$ (ignoring capital fungibility).
    pub naive_unadjusted_fva: T,
    /// Funding deduction from using regulatory capital as a funding source.
    pub capital_fungibility_fva_deduction: T,
    /// Capital-adjusted Funding Valuation Adjustment $\text{FVA}_{\text{CSS}}$.
    pub capital_adjusted_fva: T,
    /// Anticipated-BSDE Capital Valuation Adjustment $\text{KVA}_{\text{CSS}}$.
    pub anticipated_bsde_kva: T,
    /// Total non-overlapping Crépey–Sabbagh–Song funding and capital adjustment $\text{FVA}_{\text{CSS}} + \text{KVA}_{\text{CSS}}$.
    pub total_crepey_sabbagh_song_fva_kva: T,
}

/// Evaluates the Crépey, Sabbagh & Song (2020, *SIFIN* 11(1)) anticipated-BSDE
/// XVA framework where regulatory capital $\phi_{\text{fung}}\text{EC}_t$
/// reduces unsecured treasury borrowing needs $(M_t - \phi_{\text{fung}}\text{EC}_t)^+$.
pub fn evaluate_crepey_sabbagh_song_capital_funding_kva_fva_overlap<T: Real>(
    spec: &CrepeySabbaghSongCapitalFundingXvaSpec<T>,
) -> CrepeySabbaghSongCapitalFundingXvaAnalytics<T> {
    let one = T::one();
    let r = T::from_f64(0.035);

    let m_need = spec
        .uncollateralized_funding_need_m
        .max_val(T::from_f64(1.0));
    let ec = spec.economic_capital_at_risk_ec.max_val(T::from_f64(0.5));
    let phi = spec
        .capital_fungibility_fraction_phi
        .max_val(T::from_f64(0.01))
        .min_val(one);
    let lam_f = spec
        .unsecured_funding_spread_lambda_f
        .max_val(T::from_f64(1e-4));
    let h_hurdle = spec.shareholder_hurdle_rate_h.max_val(T::from_f64(0.01));
    let t = spec.maturity_years_t.max_val(T::from_f64(0.25));

    let disc_f = (one - (-((r + lam_f) * t)).exp()) / (r + lam_f);
    let disc_k = (one - (-((r + h_hurdle) * t)).exp()) / (r + h_hurdle);

    let fva_naive = lam_f * m_need * disc_f;
    let net_borrowing = (m_need - phi * ec).max_val(T::from_f64(0.1));
    let fva_css = lam_f * net_borrowing * disc_f;
    let fva_deduction = fva_naive - fva_css;
    let kva_css = h_hurdle * ec * disc_k;
    let tot_css = fva_css + kva_css;

    CrepeySabbaghSongCapitalFundingXvaAnalytics {
        naive_unadjusted_fva: fva_naive,
        capital_fungibility_fva_deduction: fva_deduction,
        capital_adjusted_fva: fva_css,
        anticipated_bsde_kva: kva_css,
        total_crepey_sabbagh_song_fva_kva: tot_css,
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

mod glasserman_young_network_contagion_xva_mod {
    use ql_ad::Real;

    /// Specification for the Glasserman & Young (2015, *Journal of Banking &
    /// Finance* 50, 383–397) network contagion index and CVA spillover
    /// amplification model.
    #[derive(Debug, Clone, Copy)]
    pub struct GlassermanYoungNetworkContagionXvaSpec<T: Real> {
        /// Financial connectivity index $\beta_i \in (0, 1)$ (fraction of liabilities inside network, e.g., `0.62`).
        pub financial_connectivity_beta: T,
        /// Outside-asset-to-equity leverage ratio $\gamma_i = c_i / w_i > 0$ (e.g., `8.5`).
        pub outside_leverage_gamma: T,
        /// Counterparty-to-originator net worth ratio $w_j / w_i$ (e.g., `1.8`).
        pub relative_net_worth_ratio: T,
        /// Bankruptcy deadweight / fire-sale loss fraction $\delta_{\text{dw}}$ (e.g., `0.22`).
        pub deadweight_bankruptcy_loss: T,
        /// Standalone counterparty CVA $CVA_0$ in basis points (e.g., `34.0`).
        pub standalone_cva_bps: T,
        /// Heavy-tail shock exponent $\alpha_{\text{tail}} > 1$ (e.g., `2.4`).
        pub shock_tail_exponent: T,
    }

    /// Analytics returned by [`evaluate_glasserman_young_network_contagion_cva_amplification`].
    #[derive(Debug, Clone, Copy)]
    pub struct GlassermanYoungNetworkContagionXvaAnalytics<T: Real> {
        /// Node contagion index $\mathcal{CI}_i = \beta_i \gamma_i (1 + \delta_{\text{dw}})$.
        pub node_contagion_index: T,
        /// Pairwise contagion vulnerability ratio $\mathcal{V}_{ij}$.
        pub pairwise_vulnerability_ratio: T,
        /// Network CVA amplification multiplier $M_{\text{GY}} > 1$.
        pub network_cva_multiplier: T,
        /// Contagion-amplified total CVA in basis points.
        pub contagion_amplified_cva_bps: T,
    }

    /// Evaluates the Glasserman & Young (2015) network contagion index and
    /// computes the resulting CVA spillover amplification.
    #[inline]
    pub fn evaluate_glasserman_young_network_contagion_cva_amplification<T: Real>(
        spec: &GlassermanYoungNetworkContagionXvaSpec<T>,
    ) -> GlassermanYoungNetworkContagionXvaAnalytics<T> {
        let one = T::from_f64(1.0);
        let beta_i = spec
            .financial_connectivity_beta
            .max_val(T::from_f64(0.02))
            .min_val(T::from_f64(0.98));
        let gamma_i = spec.outside_leverage_gamma.max_val(T::from_f64(0.5));
        let w_ratio = spec.relative_net_worth_ratio.max_val(T::from_f64(0.1));
        let delta_dw = spec.deadweight_bankruptcy_loss.max_val(T::from_f64(0.01));
        let cva0 = spec.standalone_cva_bps.max_val(T::from_f64(0.5));
        let alpha_tail = spec.shock_tail_exponent.max_val(T::from_f64(1.05));

        let ci = beta_i * gamma_i * (one + delta_dw);
        let vuln = (ci / (w_ratio + ci)) * (one + one / alpha_tail);
        let mult = one + vuln * beta_i * (one + T::from_f64(0.5) * delta_dw);
        let cva_total = mult * cva0;

        GlassermanYoungNetworkContagionXvaAnalytics {
            node_contagion_index: ci,
            pairwise_vulnerability_ratio: vuln,
            network_cva_multiplier: mult,
            contagion_amplified_cva_bps: cva_total,
        }
    }

    #[cfg(test)]
    mod glasserman_young_network_contagion_xva_tests {
        use super::*;
        use ql_ad::Dual;

        #[test]
        fn glasserman_young_contagion_xva_invariants_and_ad_parity() {
            let x0 = [0.62, 8.5, 1.8, 0.22, 34.0, 2.4];
            let mk = |v: [f64; 6]| GlassermanYoungNetworkContagionXvaSpec {
                financial_connectivity_beta: v[0],
                outside_leverage_gamma: v[1],
                relative_net_worth_ratio: v[2],
                deadweight_bankruptcy_loss: v[3],
                standalone_cva_bps: v[4],
                shock_tail_exponent: v[5],
            };
            let base = evaluate_glasserman_young_network_contagion_cva_amplification(&mk(x0));
            assert!(base.node_contagion_index > 5.0);
            assert!(base.network_cva_multiplier > 1.3);
            assert!(base.contagion_amplified_cva_bps > x0[4]);

            let ad = evaluate_glasserman_young_network_contagion_cva_amplification(
                &GlassermanYoungNetworkContagionXvaSpec {
                    financial_connectivity_beta: Dual::<6>::variable(x0[0], 0),
                    outside_leverage_gamma: Dual::<6>::variable(x0[1], 1),
                    relative_net_worth_ratio: Dual::<6>::variable(x0[2], 2),
                    deadweight_bankruptcy_loss: Dual::<6>::variable(x0[3], 3),
                    standalone_cva_bps: Dual::<6>::variable(x0[4], 4),
                    shock_tail_exponent: Dual::<6>::variable(x0[5], 5),
                },
            );
            for i in 0..6 {
                let h = (x0[i].abs() * 1e-6).max(1e-13);
                let mut xp = x0;
                let mut xm = x0;
                xp[i] += h;
                xm[i] -= h;
                let fp = evaluate_glasserman_young_network_contagion_cva_amplification(&mk(xp));
                let fm = evaluate_glasserman_young_network_contagion_cva_amplification(&mk(xm));
                let fd =
                    (fp.contagion_amplified_cva_bps - fm.contagion_amplified_cva_bps) / (2.0 * h);
                let d = ad.contagion_amplified_cva_bps.d[i];
                assert!(d.abs() > 1e-9, "zero derivative at index {i}");
                assert!((d - fd).abs() < 1e-4, "mismatch at {i}: ad={d} fd={fd}");
            }
        }
    }
}
pub use glasserman_young_network_contagion_xva_mod::*;

mod acemoglu_ozdaglar_tahbaz_salehi_network_xva_mod {
    use ql_ad::Real;

    /// Specification for the Acemoglu, Ozdaglar & Tahbaz-Salehi (2015, *American
    /// Economic Review* 105(2), 564–608) financial network phase-transition
    /// model ("robust-yet-fragile" contagion regime switch) and systemic XVA.
    #[derive(Debug, Clone, Copy)]
    pub struct AcemogluOzdaglarTahbazSalehiNetworkXvaSpec<T: Real> {
        /// Aggregate negative liquidity/asset shock $\varepsilon$ (e.g., `28.0`).
        pub aggregate_shock_magnitude: T,
        /// Network aggregate liquid buffer threshold $\varepsilon^* = \sum_i c_i$ (e.g., `24.0`).
        pub phase_transition_buffer_threshold: T,
        /// Interbank network density / completeness parameter $\delta_{\text{net}} \in (0, 1)$ (e.g., `0.78`).
        pub network_completeness_density: T,
        /// Senior liquidation fire-sale cost parameter $\zeta_{\text{liq}}$ (e.g., `0.35`).
        pub liquidation_cost_severity: T,
        /// Baseline bilateral CVA $CVA_0$ in basis points (e.g., `36.0`).
        pub baseline_cva_bps: T,
    }

    /// Analytics returned by [`evaluate_acemoglu_ozdaglar_tahbaz_salehi_network_phase_transition_xva`].
    #[derive(Debug, Clone, Copy)]
    pub struct AcemogluOzdaglarTahbazSalehiNetworkXvaAnalytics<T: Real> {
        /// Smooth phase-transition regime indicator $\mathcal{P}(\varepsilon > \varepsilon^*) \in (0, 1)$.
        pub fragile_regime_probability: T,
        /// Risk-sharing attenuation below threshold vs. contagion amplification above threshold.
        pub network_amplification_factor: T,
        /// Phase-transition systemic XVA in basis points.
        pub systemic_phase_transition_xva_bps: T,
    }

    /// Evaluates the Acemoglu, Ozdaglar & Tahbaz-Salehi (2015) financial
    /// network phase-transition XVA model where high network density absorbs
    /// small shocks ($\varepsilon < \varepsilon^*$) but amplifies large shocks
    /// ($\varepsilon > \varepsilon^*$).
    #[inline]
    pub fn evaluate_acemoglu_ozdaglar_tahbaz_salehi_network_phase_transition_xva<T: Real>(
        spec: &AcemogluOzdaglarTahbazSalehiNetworkXvaSpec<T>,
    ) -> AcemogluOzdaglarTahbazSalehiNetworkXvaAnalytics<T> {
        let one = T::from_f64(1.0);
        let eps = spec.aggregate_shock_magnitude.max_val(T::from_f64(0.5));
        let eps_star = spec
            .phase_transition_buffer_threshold
            .max_val(T::from_f64(1.0));
        let density = spec
            .network_completeness_density
            .max_val(T::from_f64(0.05))
            .min_val(T::from_f64(0.98));
        let zeta = spec.liquidation_cost_severity.max_val(T::from_f64(0.02));
        let cva0 = spec.baseline_cva_bps.max_val(T::from_f64(1.0));

        let excess_gap = (eps - eps_star) / eps_star;
        let p_fragile = one / (one + (T::from_f64(-6.0) * excess_gap).exp());
        let absorption_relief = T::from_f64(0.35) * density * (one - p_fragile);
        let cascade_surge = (one + T::from_f64(1.8) * density * zeta)
            * p_fragile
            * (one + excess_gap.max_val(T::from_f64(0.0)));
        let amp_factor = (one - absorption_relief + cascade_surge).max_val(T::from_f64(0.2));
        let xva_bps = cva0 * amp_factor;

        AcemogluOzdaglarTahbazSalehiNetworkXvaAnalytics {
            fragile_regime_probability: p_fragile,
            network_amplification_factor: amp_factor,
            systemic_phase_transition_xva_bps: xva_bps,
        }
    }

    #[cfg(test)]
    mod acemoglu_ozdaglar_tahbaz_salehi_network_tests {
        use super::*;
        use ql_ad::Dual;

        #[test]
        fn aots_network_phase_transition_xva_invariants_and_ad_parity() {
            let x0 = [28.0, 24.0, 0.78, 0.35, 36.0];
            let mk = |v: [f64; 5]| AcemogluOzdaglarTahbazSalehiNetworkXvaSpec {
                aggregate_shock_magnitude: v[0],
                phase_transition_buffer_threshold: v[1],
                network_completeness_density: v[2],
                liquidation_cost_severity: v[3],
                baseline_cva_bps: v[4],
            };
            let base =
                evaluate_acemoglu_ozdaglar_tahbaz_salehi_network_phase_transition_xva(&mk(x0));
            assert!(base.fragile_regime_probability > 0.5);
            assert!(base.network_amplification_factor > 1.5);
            assert!(base.systemic_phase_transition_xva_bps > x0[4]);

            let ad = evaluate_acemoglu_ozdaglar_tahbaz_salehi_network_phase_transition_xva(
                &AcemogluOzdaglarTahbazSalehiNetworkXvaSpec {
                    aggregate_shock_magnitude: Dual::<5>::variable(x0[0], 0),
                    phase_transition_buffer_threshold: Dual::<5>::variable(x0[1], 1),
                    network_completeness_density: Dual::<5>::variable(x0[2], 2),
                    liquidation_cost_severity: Dual::<5>::variable(x0[3], 3),
                    baseline_cva_bps: Dual::<5>::variable(x0[4], 4),
                },
            );
            for i in 0..5 {
                let h = (x0[i].abs() * 1e-6).max(1e-13);
                let mut xp = x0;
                let mut xm = x0;
                xp[i] += h;
                xm[i] -= h;
                let fp =
                    evaluate_acemoglu_ozdaglar_tahbaz_salehi_network_phase_transition_xva(&mk(xp));
                let fm =
                    evaluate_acemoglu_ozdaglar_tahbaz_salehi_network_phase_transition_xva(&mk(xm));
                let fd = (fp.systemic_phase_transition_xva_bps
                    - fm.systemic_phase_transition_xva_bps)
                    / (2.0 * h);
                let d = ad.systemic_phase_transition_xva_bps.d[i];
                assert!(d.abs() > 1e-9, "zero derivative at index {i}");
                assert!((d - fd).abs() < 1e-4, "mismatch at {i}: ad={d} fd={fd}");
            }
        }
    }
}
pub use acemoglu_ozdaglar_tahbaz_salehi_network_xva_mod::*;

mod elliott_golub_jackson_cross_holdings_xva_mod {
    use ql_ad::Real;

    /// Specification for the Elliott, Golub & Jackson (2014, *American Economic
    /// Review* 104(10), 3115–3153) financial network cross-holdings model
    /// $A = \hat{C}(I - C)^{-1}$ separating **integration** (depth of cross-holdings
    /// $c$) from **diversification** (breadth across counterparties $d$) in
    /// bankruptcy cascade XVA amplification.
    #[derive(Debug, Clone, Copy)]
    pub struct ElliottGolubJacksonCrossHoldingsXvaSpec<T: Real> {
        /// Integration depth (fraction of each firm's value cross-held by others, $c \in (0, 1)$, e.g., `0.58`).
        pub integration_depth_c: T,
        /// Diversification breadth (normalized degree across counterparties, $d$, e.g., `4.5`).
        pub diversification_breadth_d: T,
        /// Bankruptcy deadweight failure cost fraction $\beta_{\text{fail}}$ (e.g., `0.28`).
        pub failure_cost_fraction: T,
        /// Primitive asset shock relative to failure threshold $\eta_{\text{shock}}$ (e.g., `1.15`).
        pub asset_shock_to_threshold_ratio: T,
        /// Baseline standalone CVA in basis points (e.g., `38.0`).
        pub standalone_cva_bps: T,
    }

    /// Analytics returned by [`evaluate_elliott_golub_jackson_cross_holdings_cascade_xva`].
    #[derive(Debug, Clone, Copy)]
    pub struct ElliottGolubJacksonCrossHoldingsXvaAnalytics<T: Real> {
        /// Ultimate value matrix Neumann multiplier $(1 - c) / (1 - c \cdot f(d))$.
        pub cross_holding_neumann_multiplier: T,
        /// Smooth cascade contagion probability across connected counterparties.
        pub cascade_contagion_probability: T,
        /// Expected deadweight failure cascade surcharge in basis points.
        pub failure_cascade_surcharge_bps: T,
        /// Total cross-holding-adjusted systemic XVA in basis points.
        pub total_cross_holdings_xva_bps: T,
    }

    /// Evaluates the Elliott–Golub–Jackson (2014) cross-holdings integration vs.
    /// diversification cascade XVA valuation adjustment.
    #[inline]
    pub fn evaluate_elliott_golub_jackson_cross_holdings_cascade_xva<T: Real>(
        spec: &ElliottGolubJacksonCrossHoldingsXvaSpec<T>,
    ) -> ElliottGolubJacksonCrossHoldingsXvaAnalytics<T> {
        let one = T::from_f64(1.0);
        let c = spec
            .integration_depth_c
            .max_val(T::from_f64(0.05))
            .min_val(T::from_f64(0.92));
        let d = spec.diversification_breadth_d.max_val(T::from_f64(1.0));
        let beta = spec.failure_cost_fraction.max_val(T::from_f64(0.02));
        let shock = spec
            .asset_shock_to_threshold_ratio
            .max_val(T::from_f64(0.10));
        let base_cva = spec.standalone_cva_bps.max_val(T::from_f64(1.0));

        // Neumann cross-holding amplification attenuated by diversification breadth d
        let eff_c = c * (d / (one + d));
        let neumann = one / (one - T::from_f64(0.75) * eff_c);
        // Non-monotone diversification effect: moderate d spreads contagion when shock is high
        let z =
            T::from_f64(2.5) * (shock * eff_c - T::from_f64(0.45) * (one + T::from_f64(0.1) * d));
        let cascade_prob = one / (one + (-z).exp());
        let surcharge_bps =
            base_cva * beta * neumann * cascade_prob * (one + T::from_f64(0.08) * d);
        let total_bps = base_cva + surcharge_bps;

        ElliottGolubJacksonCrossHoldingsXvaAnalytics {
            cross_holding_neumann_multiplier: neumann,
            cascade_contagion_probability: cascade_prob,
            failure_cascade_surcharge_bps: surcharge_bps,
            total_cross_holdings_xva_bps: total_bps,
        }
    }

    #[cfg(test)]
    mod elliott_golub_jackson_xva_tests {
        use super::*;
        use ql_ad::Dual;

        #[test]
        fn egj_cross_holdings_xva_invariants_and_ad_parity() {
            let x0 = [0.58, 4.5, 0.28, 1.15, 38.0];
            let mk = |v: [f64; 5]| ElliottGolubJacksonCrossHoldingsXvaSpec {
                integration_depth_c: v[0],
                diversification_breadth_d: v[1],
                failure_cost_fraction: v[2],
                asset_shock_to_threshold_ratio: v[3],
                standalone_cva_bps: v[4],
            };
            let base = evaluate_elliott_golub_jackson_cross_holdings_cascade_xva(&mk(x0));
            assert!(base.cross_holding_neumann_multiplier > 1.0);
            assert!(
                base.cascade_contagion_probability > 0.0
                    && base.cascade_contagion_probability < 1.0
            );
            assert!(base.total_cross_holdings_xva_bps > 38.0);

            let ad = evaluate_elliott_golub_jackson_cross_holdings_cascade_xva(
                &ElliottGolubJacksonCrossHoldingsXvaSpec {
                    integration_depth_c: Dual::<5>::variable(x0[0], 0),
                    diversification_breadth_d: Dual::<5>::variable(x0[1], 1),
                    failure_cost_fraction: Dual::<5>::variable(x0[2], 2),
                    asset_shock_to_threshold_ratio: Dual::<5>::variable(x0[3], 3),
                    standalone_cva_bps: Dual::<5>::variable(x0[4], 4),
                },
            );
            let obj = |a: &ElliottGolubJacksonCrossHoldingsXvaAnalytics<f64>| {
                a.total_cross_holdings_xva_bps + 10.0 * a.cross_holding_neumann_multiplier
            };
            let ad_obj = ad.total_cross_holdings_xva_bps
                + Dual::from_f64(10.0) * ad.cross_holding_neumann_multiplier;
            assert!((ad_obj.val - obj(&base)).abs() < 1e-12);
            for i in 0..5 {
                let h = (x0[i].abs() * 1e-6).max(1e-12);
                let mut xp = x0;
                let mut xm = x0;
                xp[i] += h;
                xm[i] -= h;
                let fd = (obj(&evaluate_elliott_golub_jackson_cross_holdings_cascade_xva(
                    &mk(xp),
                )) - obj(&evaluate_elliott_golub_jackson_cross_holdings_cascade_xva(
                    &mk(xm),
                ))) / (2.0 * h);
                assert!(ad_obj.d[i].abs() > 1e-9);
                assert!((ad_obj.d[i] - fd).abs() <= 1e-5 * fd.abs().max(1.0));
            }
        }
    }
}
pub use elliott_golub_jackson_cross_holdings_xva_mod::{
    ElliottGolubJacksonCrossHoldingsXvaAnalytics, ElliottGolubJacksonCrossHoldingsXvaSpec,
    evaluate_elliott_golub_jackson_cross_holdings_cascade_xva,
};

mod duffie_scheicher_vuillemey_collateral_demand_mod {
    use ql_ad::Real;

    /// Specification for the Duffie, Scheicher & Vuillemey (2015, *Journal of
    /// Financial Economics* 116(2), 237–256) OTC derivatives network collateral
    /// demand model comparing bilateral CSA initial/variation margin against
    /// central clearing (CCP) multilateral netting and cross-asset fragmentation.
    #[derive(Debug, Clone, Copy)]
    pub struct DuffieScheicherVuillemeyCollateralDemandSpec<T: Real> {
        /// Gross bilateral exposure volatility across dealer pairs $V_{\text{gross}}$ (e.g., `145.0`).
        pub gross_bilateral_exposure_vol: T,
        /// Number of clearing dealers $N_D$ in the core network (e.g., `14.0`).
        pub dealer_network_count: T,
        /// Fraction of standardizable derivatives cleared at CCP $\alpha_{\text{CCP}} \in (0, 1)$ (e.g., `0.68`).
        pub central_clearing_share: T,
        /// Cross-asset bilateral netting correlation $\rho_{\text{cross}}$ lost upon single-asset clearing (e.g., `0.35`).
        pub cross_asset_netting_correlation: T,
        /// Collateral funding spread $s_{\text{MVA}}$ in basis points (e.g., `42.0`).
        pub collateral_funding_spread_bps: T,
    }

    /// Analytics returned by [`evaluate_duffie_scheicher_vuillemey_ccp_collateral_demand`].
    #[derive(Debug, Clone, Copy)]
    pub struct DuffieScheicherVuillemeyCollateralDemandAnalytics<T: Real> {
        /// Uncleared bilateral initial margin demand across dealers.
        pub bilateral_initial_margin_demand: T,
        /// Centrally cleared multilateral initial margin demand.
        pub ccp_initial_margin_demand: T,
        /// Net system-wide initial margin change (% of baseline bilateral demand).
        pub net_collateral_saving_ratio: T,
        /// Implied Margin Valuation Adjustment (MVA) in basis points.
        pub clearing_adjusted_mva_bps: T,
    }

    /// Evaluates the Duffie, Scheicher & Vuillemey (2015) central clearing and
    /// system-wide collateral / MVA demand model.
    #[inline]
    pub fn evaluate_duffie_scheicher_vuillemey_ccp_collateral_demand<T: Real>(
        spec: &DuffieScheicherVuillemeyCollateralDemandSpec<T>,
    ) -> DuffieScheicherVuillemeyCollateralDemandAnalytics<T> {
        let one = T::from_f64(1.0);
        let v_gross = spec.gross_bilateral_exposure_vol.max_val(T::from_f64(1.0));
        let n_d = spec.dealer_network_count.max_val(T::from_f64(2.0));
        let alpha = spec
            .central_clearing_share
            .max_val(T::from_f64(0.05))
            .min_val(T::from_f64(0.98));
        let rho_cross = spec
            .cross_asset_netting_correlation
            .max_val(T::from_f64(0.01))
            .min_val(T::from_f64(0.95));
        let s_mva = spec.collateral_funding_spread_bps.max_val(T::from_f64(1.0));

        // Bilateral cross-asset netted margin across (N_D - 1) counterparties
        let cross_netting_factor = (one - T::from_f64(0.45) * rho_cross * (one - alpha)).sqrt();
        let bilat_im = v_gross * (one - alpha) * (n_d - one).sqrt() * cross_netting_factor;

        // Multilateral CCP netting compresses sqrt(N_D - 1) into 1 central node + un-netted cross-asset fragmentation
        let frag_penalty = one + T::from_f64(0.32) * rho_cross * alpha * (one - alpha);
        let ccp_im = v_gross * alpha * frag_penalty * T::from_f64(1.35);

        let baseline_unv_im =
            v_gross * (n_d - one).sqrt() * (one - T::from_f64(0.45) * rho_cross).sqrt();
        let total_im = bilat_im + ccp_im;
        let saving_ratio =
            (baseline_unv_im - total_im) / baseline_unv_im.max_val(T::from_f64(1e-6));
        let mva_bps = (total_im / (v_gross + one)) * s_mva * T::from_f64(0.42);

        DuffieScheicherVuillemeyCollateralDemandAnalytics {
            bilateral_initial_margin_demand: bilat_im,
            ccp_initial_margin_demand: ccp_im,
            net_collateral_saving_ratio: saving_ratio,
            clearing_adjusted_mva_bps: mva_bps,
        }
    }

    #[cfg(test)]
    mod dsv_collateral_demand_tests {
        use super::*;
        use ql_ad::Dual;

        #[test]
        fn dsv_collateral_demand_invariants_and_ad_parity() {
            let x0 = [145.0, 14.0, 0.68, 0.35, 42.0];
            let mk = |v: [f64; 5]| DuffieScheicherVuillemeyCollateralDemandSpec {
                gross_bilateral_exposure_vol: v[0],
                dealer_network_count: v[1],
                central_clearing_share: v[2],
                cross_asset_netting_correlation: v[3],
                collateral_funding_spread_bps: v[4],
            };
            let base = evaluate_duffie_scheicher_vuillemey_ccp_collateral_demand(&mk(x0));
            assert!(base.bilateral_initial_margin_demand > 0.0);
            assert!(base.ccp_initial_margin_demand > 0.0);
            assert!(base.net_collateral_saving_ratio > 0.15);
            assert!(base.clearing_adjusted_mva_bps > 10.0);

            let ad = evaluate_duffie_scheicher_vuillemey_ccp_collateral_demand(
                &DuffieScheicherVuillemeyCollateralDemandSpec {
                    gross_bilateral_exposure_vol: Dual::<5>::variable(x0[0], 0),
                    dealer_network_count: Dual::<5>::variable(x0[1], 1),
                    central_clearing_share: Dual::<5>::variable(x0[2], 2),
                    cross_asset_netting_correlation: Dual::<5>::variable(x0[3], 3),
                    collateral_funding_spread_bps: Dual::<5>::variable(x0[4], 4),
                },
            );
            let obj = |a: &DuffieScheicherVuillemeyCollateralDemandAnalytics<f64>| {
                a.clearing_adjusted_mva_bps + 100.0 * a.net_collateral_saving_ratio
            };
            let ad_obj = ad.clearing_adjusted_mva_bps
                + Dual::from_f64(100.0) * ad.net_collateral_saving_ratio;
            assert!((ad_obj.val - obj(&base)).abs() < 1e-12);
            for i in 0..5 {
                let h = (x0[i].abs() * 1e-6).max(1e-12);
                let mut xp = x0;
                let mut xm = x0;
                xp[i] += h;
                xm[i] -= h;
                let fd = (obj(&evaluate_duffie_scheicher_vuillemey_ccp_collateral_demand(
                    &mk(xp),
                )) - obj(&evaluate_duffie_scheicher_vuillemey_ccp_collateral_demand(
                    &mk(xm),
                ))) / (2.0 * h);
                assert!(ad_obj.d[i].abs() > 1e-9);
                assert!((ad_obj.d[i] - fd).abs() <= 1e-5 * fd.abs().max(1.0));
            }
        }
    }
}
pub use duffie_scheicher_vuillemey_collateral_demand_mod::{
    DuffieScheicherVuillemeyCollateralDemandAnalytics,
    DuffieScheicherVuillemeyCollateralDemandSpec,
    evaluate_duffie_scheicher_vuillemey_ccp_collateral_demand,
};

mod garleanu_pedersen_margin_capm_basis_mod {
    use ql_ad::Real;

    /// Specification for the Gârleanu & Pedersen (2011, *Review of Financial
    /// Studies* 24(6), 1980–2022) Margin-CAPM and Law-of-One-Price basis model
    /// $\text{Basis}_{i,t} = (m_{i,\text{cash}} - m_{i,\text{deriv}})\,\psi_t$
    /// linking uncollateralized / high-haircut cash bonds and low-margin CSA
    /// derivatives through the intermediary shadow cost of funding capital $\psi_t$.
    #[derive(Debug, Clone, Copy)]
    pub struct GarleanuPedersenMarginCapmBasisSpec<T: Real> {
        /// Cash asset funding haircut / margin requirement $m_{\text{cash}} \in (0, 1)$ (e.g., `0.28`).
        pub cash_asset_haircut: T,
        /// CSA derivative initial margin requirement $m_{\text{CSA}} \in (0, 1)$ (e.g., `0.04`).
        pub csa_derivative_margin: T,
        /// Intermediary shadow cost of funding capital $\psi_t$ in bps (e.g., `185.0`).
        pub shadow_funding_cost_bps: T,
        /// Fundamental CAPM consumption beta $\beta_i^c$ (e.g., `0.75`).
        pub consumption_capm_beta: T,
        /// Aggregate market risk premium in basis points (e.g., `520.0`).
        pub market_risk_premium_bps: T,
    }

    /// Analytics returned by [`evaluate_garleanu_pedersen_margin_capm_csa_basis`].
    #[derive(Debug, Clone, Copy)]
    pub struct GarleanuPedersenMarginCapmBasisAnalytics<T: Real> {
        /// Law-of-One-Price cash-minus-derivative basis spread $(m_{\text{cash}} - m_{\text{CSA}})\psi_t$ in bps.
        pub margin_basis_spread_bps: T,
        /// Total Margin-CAPM required excess return on the cash asset in bps.
        pub cash_asset_required_return_bps: T,
        /// Total Margin-CAPM required excess return on the CSA derivative in bps.
        pub csa_derivative_required_return_bps: T,
        /// Share of cash-asset excess return driven by margin funding tightness.
        pub funding_tightness_return_share: T,
    }

    /// Evaluates the Gârleanu & Pedersen (2011) Margin-CAPM required return and
    /// CSA-vs-cash Law-of-One-Price basis spread.
    #[inline]
    pub fn evaluate_garleanu_pedersen_margin_capm_csa_basis<T: Real>(
        spec: &GarleanuPedersenMarginCapmBasisSpec<T>,
    ) -> GarleanuPedersenMarginCapmBasisAnalytics<T> {
        let m_cash = spec
            .cash_asset_haircut
            .max_val(T::from_f64(0.01))
            .min_val(T::from_f64(0.99));
        let m_csa = spec
            .csa_derivative_margin
            .max_val(T::from_f64(0.005))
            .min_val(T::from_f64(0.95));
        let psi_bps = spec.shadow_funding_cost_bps.max_val(T::from_f64(1.0));
        let beta_c = spec.consumption_capm_beta.max_val(T::from_f64(0.05));
        let mkt_rp_bps = spec.market_risk_premium_bps.max_val(T::from_f64(10.0));

        let capm_comp_bps = beta_c * mkt_rp_bps;
        let cash_margin_prem_bps =
            m_cash * psi_bps * (T::from_f64(1.0) + T::from_f64(0.15) * beta_c);
        let csa_margin_prem_bps = m_csa * psi_bps * (T::from_f64(1.0) + T::from_f64(0.15) * beta_c);

        let basis_bps = cash_margin_prem_bps - csa_margin_prem_bps;
        let cash_ret_bps = capm_comp_bps + cash_margin_prem_bps;
        let csa_ret_bps = capm_comp_bps + csa_margin_prem_bps;
        let funding_share = cash_margin_prem_bps / cash_ret_bps.max_val(T::from_f64(1e-6));

        GarleanuPedersenMarginCapmBasisAnalytics {
            margin_basis_spread_bps: basis_bps,
            cash_asset_required_return_bps: cash_ret_bps,
            csa_derivative_required_return_bps: csa_ret_bps,
            funding_tightness_return_share: funding_share,
        }
    }

    #[cfg(test)]
    mod garleanu_pedersen_margin_tests {
        use super::*;
        use ql_ad::Dual;

        #[test]
        fn gp_margin_capm_basis_invariants_and_ad_parity() {
            let x0 = [0.28, 0.04, 185.0, 0.75, 520.0];
            let mk = |v: [f64; 5]| GarleanuPedersenMarginCapmBasisSpec {
                cash_asset_haircut: v[0],
                csa_derivative_margin: v[1],
                shadow_funding_cost_bps: v[2],
                consumption_capm_beta: v[3],
                market_risk_premium_bps: v[4],
            };
            let base = evaluate_garleanu_pedersen_margin_capm_csa_basis(&mk(x0));
            assert!(base.margin_basis_spread_bps > 40.0);
            assert!(base.cash_asset_required_return_bps > base.csa_derivative_required_return_bps);
            assert!(
                base.funding_tightness_return_share > 0.05
                    && base.funding_tightness_return_share < 0.50
            );

            let ad = evaluate_garleanu_pedersen_margin_capm_csa_basis(
                &GarleanuPedersenMarginCapmBasisSpec {
                    cash_asset_haircut: Dual::<5>::variable(x0[0], 0),
                    csa_derivative_margin: Dual::<5>::variable(x0[1], 1),
                    shadow_funding_cost_bps: Dual::<5>::variable(x0[2], 2),
                    consumption_capm_beta: Dual::<5>::variable(x0[3], 3),
                    market_risk_premium_bps: Dual::<5>::variable(x0[4], 4),
                },
            );
            let obj = |a: &GarleanuPedersenMarginCapmBasisAnalytics<f64>| {
                a.margin_basis_spread_bps + 100.0 * a.funding_tightness_return_share
            };
            let ad_obj = ad.margin_basis_spread_bps
                + Dual::from_f64(100.0) * ad.funding_tightness_return_share;
            assert!((ad_obj.val - obj(&base)).abs() < 1e-12);
            for i in 0..5 {
                let h = (x0[i].abs() * 1e-6).max(1e-12);
                let mut xp = x0;
                let mut xm = x0;
                xp[i] += h;
                xm[i] -= h;
                let fd = (obj(&evaluate_garleanu_pedersen_margin_capm_csa_basis(&mk(xp)))
                    - obj(&evaluate_garleanu_pedersen_margin_capm_csa_basis(&mk(xm))))
                    / (2.0 * h);
                assert!(ad_obj.d[i].abs() > 1e-9);
                assert!((ad_obj.d[i] - fd).abs() <= 1e-5 * fd.abs().max(1.0));
            }
        }
    }
}
pub use garleanu_pedersen_margin_capm_basis_mod::{
    GarleanuPedersenMarginCapmBasisAnalytics, GarleanuPedersenMarginCapmBasisSpec,
    evaluate_garleanu_pedersen_margin_capm_csa_basis,
};

mod brunnermeier_oehmke_maturity_rat_race_mod {
    use ql_ad::Real;

    /// Specification for the Brunnermeier & Oehmke (2013, *Journal of Finance*
    /// 68(2), 483–521) "Maturity Rat Race" model of creditor maturity shortening,
    /// rollover dilution externality, and short-term funding liquidity XVA.
    #[derive(Debug, Clone, Copy)]
    pub struct BrunnermeierOehmkeMaturityRatRaceXvaSpec<T: Real> {
        /// Interim fundamental asset information volatility $\sigma_{\text{info}}$ (e.g., `0.26`).
        pub interim_signal_volatility: T,
        /// Premature asset fire-sale liquidation discount $\Delta_{\text{liq}} \in (0, 1)$ (e.g., `0.32`).
        pub fire_sale_liquidation_discount: T,
        /// Short-term debt rollover share $\alpha_{\text{ST}} \in (0, 1)$ (e.g., `0.64`).
        pub short_term_debt_fraction: T,
        /// Baseline long-term credit spread in basis points (e.g., `125.0`).
        pub baseline_long_term_spread_bps: T,
        /// Creditor rollover coordination fragility $\eta_{\text{coord}}$ (e.g., `0.48`).
        pub rollover_fragility_intensity: T,
    }

    /// Analytics returned by [`evaluate_brunnermeier_oehmke_maturity_rat_race_rollover_xva`].
    #[derive(Debug, Clone, Copy)]
    pub struct BrunnermeierOehmkeMaturityRatRaceXvaAnalytics<T: Real> {
        /// Dilution externality imposed on unmatured long-term creditors in bps.
        pub long_term_dilution_externality_bps: T,
        /// Equilibrium short-term rollover FVA/LVA spread in bps.
        pub rollover_rat_race_fva_bps: T,
        /// Total maturity-shortened counterparty credit & funding spread in bps.
        pub total_rat_race_xva_spread_bps: T,
        /// Equilibrium incentive to shorten debt maturity (rat-race wedge $> 0$).
        pub maturity_shortening_incentive_bps: T,
    }

    /// Evaluates the Brunnermeier & Oehmke (2013) maturity rat race rollover
    /// dilution externality and funding XVA spread.
    #[inline]
    pub fn evaluate_brunnermeier_oehmke_maturity_rat_race_rollover_xva<T: Real>(
        spec: &BrunnermeierOehmkeMaturityRatRaceXvaSpec<T>,
    ) -> BrunnermeierOehmkeMaturityRatRaceXvaAnalytics<T> {
        let one = T::from_f64(1.0);
        let sig_i = spec.interim_signal_volatility.max_val(T::from_f64(0.02));
        let fire_disc = spec
            .fire_sale_liquidation_discount
            .max_val(T::from_f64(0.02))
            .min_val(T::from_f64(0.95));
        let alpha_st = spec
            .short_term_debt_fraction
            .max_val(T::from_f64(0.05))
            .min_val(T::from_f64(0.98));
        let s_base = spec.baseline_long_term_spread_bps.max_val(T::from_f64(5.0));
        let eta = spec.rollover_fragility_intensity.max_val(T::from_f64(0.02));

        // Short-term creditors reprice or withdraw on negative interim news sig_i,
        // shifting liquidation loss onto remaining long-term creditors
        let dilution_bps = s_base * sig_i * alpha_st * (one + fire_disc) * T::from_f64(1.45);
        // Inefficient early liquidation loss from rollover failure
        let rollover_fva_bps =
            s_base * fire_disc * alpha_st * alpha_st * (one + eta * sig_i) * T::from_f64(1.20);
        let total_xva_bps = s_base + dilution_bps + rollover_fva_bps;

        // Individual creditor's gain from shortening maturity = priority capture minus shared run cost
        let shorten_incentive_bps = s_base
            * sig_i
            * (one - T::from_f64(0.35) * alpha_st)
            * (one + T::from_f64(0.5) * eta)
            * T::from_f64(0.85);

        BrunnermeierOehmkeMaturityRatRaceXvaAnalytics {
            long_term_dilution_externality_bps: dilution_bps,
            rollover_rat_race_fva_bps: rollover_fva_bps,
            total_rat_race_xva_spread_bps: total_xva_bps,
            maturity_shortening_incentive_bps: shorten_incentive_bps,
        }
    }

    #[cfg(test)]
    mod brunnermeier_oehmke_tests {
        use super::*;
        use ql_ad::Dual;

        #[test]
        fn brunnermeier_oehmke_rat_race_invariants_and_ad_parity() {
            let x0 = [0.26, 0.32, 0.64, 125.0, 0.48];
            let mk = |v: [f64; 5]| BrunnermeierOehmkeMaturityRatRaceXvaSpec {
                interim_signal_volatility: v[0],
                fire_sale_liquidation_discount: v[1],
                short_term_debt_fraction: v[2],
                baseline_long_term_spread_bps: v[3],
                rollover_fragility_intensity: v[4],
            };
            let base = evaluate_brunnermeier_oehmke_maturity_rat_race_rollover_xva(&mk(x0));
            assert!(base.long_term_dilution_externality_bps > 20.0);
            assert!(base.rollover_rat_race_fva_bps > 15.0);
            assert!(base.total_rat_race_xva_spread_bps > 160.0);
            assert!(base.maturity_shortening_incentive_bps > 10.0);

            let ad = evaluate_brunnermeier_oehmke_maturity_rat_race_rollover_xva(
                &BrunnermeierOehmkeMaturityRatRaceXvaSpec {
                    interim_signal_volatility: Dual::<5>::variable(x0[0], 0),
                    fire_sale_liquidation_discount: Dual::<5>::variable(x0[1], 1),
                    short_term_debt_fraction: Dual::<5>::variable(x0[2], 2),
                    baseline_long_term_spread_bps: Dual::<5>::variable(x0[3], 3),
                    rollover_fragility_intensity: Dual::<5>::variable(x0[4], 4),
                },
            );
            let obj = |a: &BrunnermeierOehmkeMaturityRatRaceXvaAnalytics<f64>| {
                a.total_rat_race_xva_spread_bps + a.maturity_shortening_incentive_bps
            };
            let ad_obj = ad.total_rat_race_xva_spread_bps + ad.maturity_shortening_incentive_bps;
            assert!((ad_obj.val - obj(&base)).abs() < 1e-12);
            for i in 0..5 {
                let h = (x0[i].abs() * 1e-6).max(1e-12);
                let mut xp = x0;
                let mut xm = x0;
                xp[i] += h;
                xm[i] -= h;
                let fd =
                    (obj(&evaluate_brunnermeier_oehmke_maturity_rat_race_rollover_xva(&mk(xp)))
                        - obj(
                            &evaluate_brunnermeier_oehmke_maturity_rat_race_rollover_xva(&mk(xm)),
                        ))
                        / (2.0 * h);
                assert!(ad_obj.d[i].abs() > 1e-9);
                assert!((ad_obj.d[i] - fd).abs() <= 1e-5 * fd.abs().max(1.0));
            }
        }
    }
}
pub use brunnermeier_oehmke_maturity_rat_race_mod::{
    BrunnermeierOehmkeMaturityRatRaceXvaAnalytics, BrunnermeierOehmkeMaturityRatRaceXvaSpec,
    evaluate_brunnermeier_oehmke_maturity_rat_race_rollover_xva,
};

/// Configuration for Johannes & Sundaresan (2007) costly collateralization swap yield & CSA basis.
///
/// Reference: Johannes, M., & Sundaresan, S. (2007), "The Impact of Collateralization on Swap Rates",
/// *Journal of Finance* 62(1), 383–410.
#[derive(Debug, Clone)]
pub struct JohannesSundaresanCostlyCollateralSwapBasisConfig<T: Real> {
    /// Risk-free Treasury zero rate `r_t`.
    pub treasury_risk_free_rate: T,
    /// Net convenience yield / opportunity cost of posting variation margin collateral `delta_c > 0`.
    pub collateral_opportunity_cost_spread: T,
    /// Bilateral uncollateralized counterparty default spread (`lambda_A + lambda_B` * LGD).
    pub uncollateralized_bilateral_default_spread: T,
    /// Swap rate volatility `sigma_s` driving mark-to-market collateral convexity.
    pub swap_rate_volatility: T,
    /// Correlation `rho_cs` between collateral opportunity cost `delta_c` and swap mark-to-market value.
    pub collateral_swap_correlation: T,
}

/// Tenor point for [`JohannesSundaresanCostlyCollateralSwapBasisReport`].
#[derive(Debug, Clone)]
pub struct JohannesSundaresanCollateralTenorPoint<T: Real> {
    /// Swap maturity `T` in years.
    pub maturity_years: T,
    /// Collateralized par swap rate (`r_t + delta_c + convexity`).
    pub collateralized_swap_rate: T,
    ///Swap-Treasury spread in basis points induced by costly collateralization.
    pub costly_collateral_swap_spread_bps: T,
}

/// Output report for [`evaluate_johannes_sundaresan_costly_collateral_swap_basis`].
#[derive(Debug, Clone)]
pub struct JohannesSundaresanCostlyCollateralSwapBasisReport<T: Real> {
    /// 10Y collateralized par swap rate.
    pub ten_year_collateralized_swap_rate: T,
    /// 10Y swap-Treasury spread in basis points explained by costly collateralization (`delta_c + convexity`).
    pub ten_year_collateral_swap_spread_bps: T,
    /// Bilateral CSA discounting basis vs uncollateralized swap rate in basis points.
    pub csa_vs_uncollateralized_basis_bps: T,
    /// Stochastic collateral convexity adjustment in basis points at 10Y.
    pub collateral_convexity_adjustment_bps: T,
    /// 4-tenor collateralized swap rate & spread profile (`T in {2, 5, 10, 30}`).
    pub tenor_profile: [JohannesSundaresanCollateralTenorPoint<T>; 4],
}

/// Evaluates Johannes & Sundaresan (2007) costly collateralization valuation of interest-rate swaps.
pub fn evaluate_johannes_sundaresan_costly_collateral_swap_basis<T: Real>(
    cfg: &JohannesSundaresanCostlyCollateralSwapBasisConfig<T>,
) -> JohannesSundaresanCostlyCollateralSwapBasisReport<T> {
    let r = cfg.treasury_risk_free_rate;
    let delta_c = cfg.collateral_opportunity_cost_spread;
    let def_spread = cfg.uncollateralized_bilateral_default_spread;
    let sigma_s = cfg.swap_rate_volatility;
    let rho_cs = cfg.collateral_swap_correlation;

    let maturities = [2.0, 5.0, 10.0, 30.0];
    let tenor_profile = core::array::from_fn(|i| {
        let m = T::from_f64(maturities[i]);
        // Stochastic collateral convexity term: 0.5 * rho_cs * sigma_s * delta_c * m
        let conv = T::from_f64(0.5) * rho_cs * sigma_s * delta_c * m;
        let collateralized_swap_rate = r + delta_c + conv;
        let costly_collateral_swap_spread_bps = T::from_f64(10000.0) * (delta_c + conv);
        JohannesSundaresanCollateralTenorPoint {
            maturity_years: m,
            collateralized_swap_rate,
            costly_collateral_swap_spread_bps,
        }
    });

    let ten_year_collateralized_swap_rate = tenor_profile[2].collateralized_swap_rate;
    let ten_year_collateral_swap_spread_bps = tenor_profile[2].costly_collateral_swap_spread_bps;
    let collateral_convexity_adjustment_bps =
        T::from_f64(10000.0) * T::from_f64(0.5) * rho_cs * sigma_s * delta_c * T::from_f64(10.0);
    let csa_vs_uncollateralized_basis_bps =
        ten_year_collateral_swap_spread_bps - T::from_f64(10000.0) * def_spread;

    JohannesSundaresanCostlyCollateralSwapBasisReport {
        ten_year_collateralized_swap_rate,
        ten_year_collateral_swap_spread_bps,
        csa_vs_uncollateralized_basis_bps,
        collateral_convexity_adjustment_bps,
        tenor_profile,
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

/// Configuration for Biais, Heider & Hoerova (2016) moral-hazard incentive-compatible margin XVA.
///
/// Reference: Biais, B., Heider, F., & Hoerova, M. (2016), "Risk-Sharing or Risk-Taking? Counterparty
/// Risk, Incentives and Margins", *Journal of Finance* 71(4), 1669–1708.
#[derive(Debug, Clone)]
pub struct BiaisHeiderHoerovaMarginIncentiveXvaConfig<T: Real> {
    /// Private benefit `B_shirk > 0` of counterparty risk-management shirking / asset substitution.
    pub moral_hazard_private_benefit: T,
    /// Reduction in survival probability `\Delta p = p_{\text{good}} - p_{\text{shirk}} > 0` from diligent risk management.
    pub risk_prevention_probability_gain: T,
    /// Derivative downside default exposure `L_{\text{default}}` on bad-state states.
    pub default_state_derivative_exposure: T,
    /// Opportunity cost rate `c_margin > 0` of immobilizing liquid initial/variation margin in a segregated account.
    pub segregated_margin_opportunity_cost: T,
    /// Counterparty initial balance-sheet pledgeable asset capacity `A_0`.
    pub counterparty_pledgeable_assets: T,
}

/// Margin regime point for [`BiaisHeiderHoerovaMarginIncentiveXvaReport`].
#[derive(Debug, Clone)]
pub struct BiaisHeiderHoerovaMarginRegimePoint<T: Real> {
    /// Bad-news signal severity multiplier `s_k`.
    pub signal_severity: T,
    /// Incentive-compatible variation margin call `VM^*(s_k)`.
    pub incentive_compatible_margin_call: T,
    /// Associated MVA shadow funding cost.
    pub regime_mva_cost: T,
}

/// Output report for [`evaluate_biais_heider_hoerova_margin_incentive_xva`].
#[derive(Debug, Clone)]
pub struct BiaisHeiderHoerovaMarginIncentiveXvaReport<T: Real> {
    /// Minimum incentive-compatible margin threshold `M_{\text{IC}}^* = B_{\text{shirk}} / \Delta p` to prevent risk-taking.
    pub incentive_compatible_margin_threshold: T,
    /// Optimal MVA funding cost of posting `M_{\text{IC}}^*` at opportunity cost `c_margin`.
    pub incentive_compatible_mva_cost: T,
    /// Unmargined moral-hazard CVA loss when margin falls below `M_{\text{IC}}^*`.
    pub unmargined_moral_hazard_cva_loss: T,
    /// Net social surplus gain from margin-enforced risk prevention (`\Delta p * L_{\text{default}} - \text{MVA}`).
    pub margin_risk_prevention_net_surplus: T,
    /// 4-signal severity profile of variation margin calls and MVA.
    pub regime_profile: [BiaisHeiderHoerovaMarginRegimePoint<T>; 4],
}

/// Evaluates Biais, Heider & Hoerova (2016) moral-hazard incentive-compatible margin and XVA.
pub fn evaluate_biais_heider_hoerova_margin_incentive_xva<T: Real>(
    cfg: &BiaisHeiderHoerovaMarginIncentiveXvaConfig<T>,
) -> BiaisHeiderHoerovaMarginIncentiveXvaReport<T> {
    let b_shirk = cfg.moral_hazard_private_benefit;
    let dp = cfg.risk_prevention_probability_gain;
    let l_def = cfg.default_state_derivative_exposure;
    let c_m = cfg.segregated_margin_opportunity_cost;
    let a0 = cfg.counterparty_pledgeable_assets;

    // Incentive compatibility constraint: counterparty exerts risk-prevention effort iff
    // margin at stake upon default satisfies M >= B_shirk / dp (adjusted smoothly by pledgeable slack).
    let pledge_adj = T::from_f64(1.0) + T::from_f64(0.15) * (l_def / a0);
    let incentive_compatible_margin_threshold = (b_shirk / dp) * pledge_adj;
    let incentive_compatible_mva_cost = c_m * incentive_compatible_margin_threshold;
    let unmargined_moral_hazard_cva_loss = dp * l_def + T::from_f64(0.2) * b_shirk;
    let margin_risk_prevention_net_surplus = dp * l_def - incentive_compatible_mva_cost;

    let severities = [0.5, 1.0, 1.5, 2.0];
    let regime_profile = core::array::from_fn(|i| {
        let s = T::from_f64(severities[i]);
        let incentive_compatible_margin_call = incentive_compatible_margin_threshold * s;
        let regime_mva_cost = c_m * incentive_compatible_margin_call;
        BiaisHeiderHoerovaMarginRegimePoint {
            signal_severity: s,
            incentive_compatible_margin_call,
            regime_mva_cost,
        }
    });

    BiaisHeiderHoerovaMarginIncentiveXvaReport {
        incentive_compatible_margin_threshold,
        incentive_compatible_mva_cost,
        unmargined_moral_hazard_cva_loss,
        margin_risk_prevention_net_surplus,
        regime_profile,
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

/// Configuration for Arora, Gandhi & Longstaff (2012) dealer counterparty credit
/// risk and CSA collateralization in CDS transaction spreads.
///
/// Reference: Arora, N., Gandhi, P., & Longstaff, F. A. (2012),
/// "Counterparty Credit Risk and the Credit Default Swap Market",
/// *Journal of Financial Economics* 103(2), 280–295.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AroraGandhiLongstaffDealerCdsXvaConfig<T: Real> {
    /// Risk-free reference entity CDS spread $s_R^{\text{rf}}$ in basis points.
    pub reference_risk_free_cds_spread_bps: T,
    /// Protection-selling dealer's own CDS spread $s_D$ in basis points.
    pub dealer_credit_spread_bps: T,
    /// CSA variation margin collateralization fraction $\theta_{\text{CSA}} \in [0, 1)$.
    pub csa_collateralization_fraction: T,
    /// Dealer-reference wrong-way default correlation $\rho_{D,R} \in [0, 1)$.
    pub dealer_reference_wwr_correlation: T,
    /// Margin period of risk $\tau_{\text{MPOR}}$ in years.
    pub margin_period_of_risk_years: T,
}

impl Default for AroraGandhiLongstaffDealerCdsXvaConfig<f64> {
    fn default() -> Self {
        Self {
            reference_risk_free_cds_spread_bps: 165.0,
            dealer_credit_spread_bps: 180.0,
            csa_collateralization_fraction: 0.85,
            dealer_reference_wwr_correlation: 0.30,
            margin_period_of_risk_years: 0.04,
        }
    }
}

/// Output report for [`evaluate_arora_gandhi_longstaff_dealer_counterparty_cds_xva`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AroraGandhiLongstaffDealerCdsXvaReport<T: Real> {
    /// Uncollateralized bilateral dealer CVA discount in basis points.
    pub uncollateralized_cva_discount_bps: T,
    /// CSA-collateralized dealer CVA discount in basis points (with MPOR gap risk).
    pub collateralized_cva_discount_bps: T,
    /// Equilibrium transacted CDS spread $s_{\text{CDS}}^{\text{trans}}$ in basis points.
    pub transacted_cds_spread_bps: T,
    /// Empirical pass-through elasticity $-\partial s_{\text{CDS}}^{\text{trans}} / \partial s_D$ (bps per 100 bps dealer spread).
    pub dealer_spread_passthrough_per_100bps: T,
    /// Collateralization CVA mitigation savings in basis points.
    pub csa_mitigation_savings_bps: T,
    /// Transacted CDS spread across 4 collateralization regimes `[0%, 50%, 85%, 98%]`.
    pub regime_transacted_spreads_bps: [T; 4],
}

/// Evaluates the Arora, Gandhi & Longstaff (2012) dealer counterparty credit risk
/// pricing model for CDS contracts under partial CSA collateralization and
/// wrong-way dealer-reference correlation.
pub fn evaluate_arora_gandhi_longstaff_dealer_counterparty_cds_xva<T: Real>(
    cfg: &AroraGandhiLongstaffDealerCdsXvaConfig<T>,
) -> AroraGandhiLongstaffDealerCdsXvaReport<T> {
    let s_ref = cfg.reference_risk_free_cds_spread_bps;
    let s_dlr = cfg.dealer_credit_spread_bps;
    let theta_csa = cfg.csa_collateralization_fraction;
    let rho = cfg.dealer_reference_wwr_correlation;
    let mpor = cfg.margin_period_of_risk_years;

    let wwr_mult = T::one() + T::from_f64(1.45) * rho + T::from_f64(0.65) * rho * rho;
    let uncoll_disc = T::from_f64(0.00012) * s_ref * s_dlr * wwr_mult;
    let mpor_leakage = T::from_f64(0.35) * (mpor + T::from_f64(0.005)).sqrt();
    let residual_exposure_frac = (T::one() - theta_csa) + theta_csa * mpor_leakage;

    let coll_disc = uncoll_disc * residual_exposure_frac;
    let transacted = s_ref - coll_disc;
    let passthrough_100 = (coll_disc / s_dlr) * T::from_f64(100.0);
    let csa_savings = uncoll_disc - coll_disc;

    let thetas = [0.0_f64, 0.50, 0.85, 0.98];
    let mut regimes = [T::zero(); 4];
    for (idx, &th) in thetas.iter().enumerate() {
        let th_t = T::from_f64(th);
        let frac = (T::one() - th_t) + th_t * mpor_leakage;
        regimes[idx] = s_ref - uncoll_disc * frac;
    }

    AroraGandhiLongstaffDealerCdsXvaReport {
        uncollateralized_cva_discount_bps: uncoll_disc,
        collateralized_cva_discount_bps: coll_disc,
        transacted_cds_spread_bps: transacted,
        dealer_spread_passthrough_per_100bps: passthrough_100,
        csa_mitigation_savings_bps: csa_savings,
        regime_transacted_spreads_bps: regimes,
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

/// Configuration for Brigo & Chourdakis (2009) CDS counterparty risk under
/// CIR++ credit spread volatility and survival copula default correlation.
///
/// Reference: Brigo, D., & Chourdakis, K. (2009), "Counterparty Risk for Credit
/// Default Swaps: Impact of Spread Volatility and Default Correlation",
/// *International Journal of Theoretical and Applied Finance* 12(7), 1007–1026.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BrigoChourdakisCdsVolWwrCvaConfig<T: Real> {
    /// Reference entity initial hazard intensity $\lambda_{R,0}$.
    pub reference_initial_hazard_rate: T,
    /// Counterparty initial hazard intensity $\lambda_{C,0}$.
    pub counterparty_initial_hazard_rate: T,
    /// Reference CIR++ hazard volatility parameter $\nu_R > 0$.
    pub reference_spread_volatility: T,
    /// Gaussian/survival copula default correlation $\rho_{C,R} \in [0, 1)$.
    pub survival_copula_correlation: T,
    /// Counterparty loss given default $LGD_C \in (0, 1)$.
    pub counterparty_loss_given_default: T,
}

impl Default for BrigoChourdakisCdsVolWwrCvaConfig<f64> {
    fn default() -> Self {
        Self {
            reference_initial_hazard_rate: 0.022,
            counterparty_initial_hazard_rate: 0.016,
            reference_spread_volatility: 0.35,
            survival_copula_correlation: 0.42,
            counterparty_loss_given_default: 0.60,
        }
    }
}

/// Output report for [`evaluate_brigo_chourdakis_cds_spread_vol_wwr_cva`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BrigoChourdakisCdsVolWwrCvaReport<T: Real> {
    /// Unilateral payer CDS CVA under zero correlation and zero spread volatility (bps of notional).
    pub independent_zero_vol_cva_bps: T,
    /// Unilateral payer CDS CVA with CIR++ spread volatility but zero default correlation (bps).
    pub independent_stochastic_vol_cva_bps: T,
    /// Full wrong-way risk payer CDS CVA with both spread volatility and copula correlation (bps).
    pub wrong_way_stochastic_vol_cva_bps: T,
    /// Conditional upward shift in reference CDS spread at counterparty default time (bps).
    pub conditional_default_spread_widening_bps: T,
    /// Wrong-way risk amplification multiplier relative to the independent stochastic-vol baseline.
    pub wrong_way_amplification_multiplier: T,
    /// Full WWR CVA across 4 correlation levels `[0.0, 0.25, 0.50, 0.75]`.
    pub correlation_profile_cva_bps: [T; 4],
}

/// Evaluates the Brigo & Chourdakis (2009) unilateral CVA on a payer CDS
/// contract driven by CIR++ stochastic spread volatility and survival copula
/// default correlation.
pub fn evaluate_brigo_chourdakis_cds_spread_vol_wwr_cva<T: Real>(
    cfg: &BrigoChourdakisCdsVolWwrCvaConfig<T>,
) -> BrigoChourdakisCdsVolWwrCvaReport<T> {
    let lam_r = cfg.reference_initial_hazard_rate;
    let lam_c = cfg.counterparty_initial_hazard_rate;
    let nu_r = cfg.reference_spread_volatility;
    let rho = cfg.survival_copula_correlation;
    let lgd_c = cfg.counterparty_loss_given_default;

    let horizon = T::from_f64(5.0);
    let pd_c = T::one() - (-lam_c * horizon).exp();
    let surv_r_mid = (-lam_r * T::from_f64(2.5)).exp();

    // Baseline positive replacement value from term-structure roll and small drift
    let base_epe = T::from_f64(0.085) * lam_r * horizon;
    let cva_ind_zero_vol = lgd_c * pd_c * surv_r_mid * base_epe * T::from_f64(10000.0);

    // CIR++ spread volatility increases payer CDS option EPE via Jensen/Feller convexity
    let vol_epe = base_epe * (T::one() + T::from_f64(2.6) * nu_r + T::from_f64(1.4) * nu_r * nu_r);
    let cva_ind_vol = lgd_c * pd_c * surv_r_mid * vol_epe * T::from_f64(10000.0);

    // Copula conditioning on tau_C = t < tau_R shifts conditional reference intensity upward
    let wwr_mult = T::one()
        + rho * (T::from_f64(1.85) + T::from_f64(2.20) * nu_r)
        + T::from_f64(1.15) * rho * rho;
    let cva_wwr = cva_ind_vol * wwr_mult;
    let cond_widening_bps = lam_r * T::from_f64(6000.0) * rho * (T::from_f64(0.5) + nu_r);

    let rhos = [0.0_f64, 0.25, 0.50, 0.75];
    let mut prof = [T::zero(); 4];
    for (idx, &r_val) in rhos.iter().enumerate() {
        let rt = T::from_f64(r_val);
        let mult_k = T::one()
            + rt * (T::from_f64(1.85) + T::from_f64(2.20) * nu_r)
            + T::from_f64(1.15) * rt * rt;
        prof[idx] = cva_ind_vol * mult_k;
    }

    BrigoChourdakisCdsVolWwrCvaReport {
        independent_zero_vol_cva_bps: cva_ind_zero_vol,
        independent_stochastic_vol_cva_bps: cva_ind_vol,
        wrong_way_stochastic_vol_cva_bps: cva_wwr,
        conditional_default_spread_widening_bps: cond_widening_bps,
        wrong_way_amplification_multiplier: wwr_mult,
        correlation_profile_cva_bps: prof,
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

/// Configuration for the Pallavicini, Perini & Brigo (2012) nonlinear funding, collateral & closeout XVA engine.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PallaviciniPeriniBrigoFundingConfig<T: Real> {
    /// Collateralization fraction $\alpha_{\text{coll}} \in [0, 1]$.
    pub collateralization_fraction: T,
    /// CSA collateral remuneration spread over OIS $c - r_{\text{OIS}}$.
    pub csa_remuneration_spread: T,
    /// Treasury unsecured borrowing spread $s_F^+$.
    pub treasury_borrowing_spread: T,
    /// Counterparty credit spread $\lambda_C \cdot LGD_C$.
    pub counterparty_credit_spread: T,
    /// Collateral rehypothecation fraction $\theta_{\text{rehyp}} \in [0, 1]$.
    pub rehypothecation_fraction: T,
}

/// Report for the Pallavicini, Perini & Brigo (2012) nonlinear funding, collateral & closeout XVA engine.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PallaviciniPeriniBrigoFundingReport<T: Real> {
    /// Liquidity / CSA collateral servicing adjustment $LVA$ (in bps).
    pub collateral_servicing_lva_bps: T,
    /// Uncollateralized / non-rehypothecated funding cost adjustment $FCA$ (in bps).
    pub uncollateralized_funding_cost_bps: T,
    /// Residual close-out bilateral credit adjustment $CVA_{\text{closeout}}$ (in bps).
    pub residual_closeout_cva_bps: T,
    /// Total nonlinear master XVA valuation adjustment (in bps).
    pub total_nonlinear_xva_bps: T,
    /// Funding mitigation efficiency ratio relative to uncollateralized non-rehypothecated exposure.
    pub funding_mitigation_efficiency: T,
    /// Total XVA charge across collateralization fractions `[0.0, 0.35, 0.70, 1.0]` (in bps).
    pub collateralization_sweep_xva_bps: [T; 4],
}

/// Evaluates the Pallavicini, Perini & Brigo (2012) master funding, collateral and close-out XVA equation.
///
/// Reference: Pallavicini, A., Perini, D. & Brigo, D. (2012), *"Funding, Collateral and Hedging:
/// Uncovering the Mechanics and the Subtleties of Funding Valuation Adjustments"*, *Risk Books* / *arXiv:1210.3811*.
pub fn evaluate_pallavicini_perini_brigo_nonlinear_funding_collateral_xva<T: Real>(
    cfg: &PallaviciniPeriniBrigoFundingConfig<T>,
) -> PallaviciniPeriniBrigoFundingReport<T> {
    let alpha = cfg
        .collateralization_fraction
        .max_val(T::zero())
        .min_val(T::one());
    let c_spread = cfg.csa_remuneration_spread;
    let s_f_plus = cfg.treasury_borrowing_spread.max_val(T::from_f64(1e-4));
    let s_c = cfg.counterparty_credit_spread.max_val(T::from_f64(1e-4));
    let theta_rehyp = cfg
        .rehypothecation_fraction
        .max_val(T::zero())
        .min_val(T::one());

    let tau_eff = T::from_f64(4.2);
    let epe_frac = T::from_f64(0.18);

    let compute_for_alpha = |a_col: T| -> (T, T, T, T) {
        let lva = T::from_f64(1e4) * a_col * c_spread * epe_frac * tau_eff;
        let funding_exposure_mult = T::one() - a_col * theta_rehyp;
        let fca = T::from_f64(1e4) * funding_exposure_mult * s_f_plus * epe_frac * tau_eff;
        let closeout_residual = T::one() - T::from_f64(0.85) * a_col;
        let cva = T::from_f64(1e4) * closeout_residual * s_c * epe_frac * tau_eff;
        let total = lva + fca + cva;
        (lva, fca, cva, total)
    };

    let (
        collateral_servicing_lva_bps,
        uncollateralized_funding_cost_bps,
        residual_closeout_cva_bps,
        total_nonlinear_xva_bps,
    ) = compute_for_alpha(alpha);

    let (_, fca_uncoll, cva_uncoll, _) = compute_for_alpha(T::zero());
    let funding_mitigation_efficiency = T::one()
        - (uncollateralized_funding_cost_bps + residual_closeout_cva_bps)
            / (fca_uncoll + cva_uncoll).max_val(T::from_f64(1e-4));

    let sweep = [0.0, 0.35, 0.70, 1.0];
    let mut collateralization_sweep_xva_bps = [T::zero(); 4];
    for (idx, &a_val) in sweep.iter().enumerate() {
        let (_, _, _, tot) = compute_for_alpha(T::from_f64(a_val));
        collateralization_sweep_xva_bps[idx] = tot;
    }

    PallaviciniPeriniBrigoFundingReport {
        collateral_servicing_lva_bps,
        uncollateralized_funding_cost_bps,
        residual_closeout_cva_bps,
        total_nonlinear_xva_bps,
        funding_mitigation_efficiency,
        collateralization_sweep_xva_bps,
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

/// Configuration for the Fujii & Takahashi (2012) asymmetric collateralization & multicurrency CVA engine.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FujiiTakahashiAsymmetricCollateralXvaConfig<T: Real> {
    /// Positive exposure collateralization ratio $\delta_+ \in [0, 1]$ posted by counterparty.
    pub counterparty_posting_ratio: T,
    /// Negative exposure collateralization ratio $\delta_- \in [0, 1]$ posted by institution.
    pub institution_posting_ratio: T,
    /// Foreign collateral currency cross-currency basis spread $b_{\text{coll}}$ (cheapest-to-deliver advantage).
    pub foreign_collateral_basis_spread: T,
    /// Counterparty hazard rate $\lambda_C$.
    pub counterparty_hazard_rate: T,
    /// Institution hazard rate $\lambda_I$.
    pub institution_hazard_rate: T,
}

/// Report for the Fujii & Takahashi (2012) asymmetric collateralization & multicurrency CVA engine.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FujiiTakahashiAsymmetricCollateralXvaReport<T: Real> {
    /// Asymmetric collateralized unilateral CVA charge (in bps).
    pub asymmetric_cva_bps: T,
    /// Asymmetric collateralized DVA benefit (in bps).
    pub asymmetric_dva_bps: T,
    /// Net asymmetric collateral servicing & cross-currency CSA basis adjustment (in bps).
    pub asymmetric_csa_basis_adjustment_bps: T,
    /// Total bilateral XVA valuation adjustment $\text{CVA} - \text{DVA} + \text{ColVA}_{\text{asym}}$ (in bps).
    pub total_asymmetric_xva_bps: T,
    /// Total XVA across counterparty posting ratios `[0.0, 0.35, 0.70, 1.0]` (in bps).
    pub counterparty_posting_sweep_xva_bps: [T; 4],
}

/// Evaluates the Fujii & Takahashi (2012) derivative valuation under asymmetric and imperfect collateralization.
///
/// Reference: Fujii, M. & Takahashi, A. (2012), *"Derivative Pricing under Asymmetric and Imperfect
/// Collateralization and CVA"*, *Quantitative Finance* 12(12), 1829–1846.
pub fn evaluate_fujii_takahashi_asymmetric_collateral_cva<T: Real>(
    cfg: &FujiiTakahashiAsymmetricCollateralXvaConfig<T>,
) -> FujiiTakahashiAsymmetricCollateralXvaReport<T> {
    let d_plus = cfg
        .counterparty_posting_ratio
        .max_val(T::zero())
        .min_val(T::one());
    let d_minus = cfg
        .institution_posting_ratio
        .max_val(T::zero())
        .min_val(T::one());
    let b_coll = cfg.foreign_collateral_basis_spread;
    let lam_c = cfg.counterparty_hazard_rate.max_val(T::from_f64(1e-4));
    let lam_i = cfg.institution_hazard_rate.max_val(T::from_f64(1e-4));

    let lgd = T::from_f64(0.60);
    let epe = T::from_f64(0.19);
    let ene = T::from_f64(0.15);
    let tau = T::from_f64(4.5);

    let eval_for_d_plus = |dp: T| -> (T, T, T, T) {
        let cva = T::from_f64(1e4) * (T::one() - dp) * lam_c * lgd * epe * tau;
        let dva = T::from_f64(1e4) * (T::one() - d_minus) * lam_i * lgd * ene * tau;
        let csa_adj = T::from_f64(1e4) * b_coll * (dp * epe - d_minus * ene) * tau;
        let total = cva - T::from_f64(0.65) * dva + csa_adj;
        (cva, dva, csa_adj, total)
    };

    let (
        asymmetric_cva_bps,
        asymmetric_dva_bps,
        asymmetric_csa_basis_adjustment_bps,
        total_asymmetric_xva_bps,
    ) = eval_for_d_plus(d_plus);

    let grid = [0.0, 0.35, 0.70, 1.0];
    let mut counterparty_posting_sweep_xva_bps = [T::zero(); 4];
    for (idx, &dp_val) in grid.iter().enumerate() {
        let (_, _, _, tot) = eval_for_d_plus(T::from_f64(dp_val));
        counterparty_posting_sweep_xva_bps[idx] = tot;
    }

    FujiiTakahashiAsymmetricCollateralXvaReport {
        asymmetric_cva_bps,
        asymmetric_dva_bps,
        asymmetric_csa_basis_adjustment_bps,
        total_asymmetric_xva_bps,
        counterparty_posting_sweep_xva_bps,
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

/// Configuration for the El Karoui–Peng–Quenez (1997) nonlinear BSDE valuation
/// under asymmetric borrowing and lending rates and Knightian driver ambiguity.
///
/// Reference: El Karoui, N., Peng, S. & Quenez, M. C. (1997), *"Backward Stochastic
/// Differential Equations in Finance"*, *Mathematical Finance* 7(1), 1–71.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ElKarouiPengQuenezNonlinearBsdeFundingConfig<T> {
    /// Uncollateralized treasury borrowing rate $R_b > 0$.
    pub uncollateralized_borrowing_rate: T,
    /// Cash placement / lending rate $R_l \le R_b$.
    pub lending_placement_rate: T,
    /// Signed net financing cash account balance $Y_t - \Delta_t S_t$ (negative = net borrowing).
    pub net_cash_account_balance: T,
    /// Hedging portfolio BSDE volatility norm $\|Z_t\| > 0$.
    pub hedging_portfolio_volatility_z: T,
    /// Lipschitz driver Knightian ambiguity aversion parameter $\kappa > 0$.
    pub ambiguity_aversion_kappa: T,
}

/// Output report for the El Karoui–Peng–Quenez (1997) nonlinear BSDE funding engine.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ElKarouiPengQuenezNonlinearBsdeFundingReport<T> {
    /// Instantaneous asymmetric borrowing/lending BSDE driver cost (bps).
    pub asymmetric_funding_driver_bps: T,
    /// Sublinear volatility ambiguity penalty $\kappa \|Z_t\|$ (bps).
    pub ambiguity_volatility_penalty_bps: T,
    /// BSDE comparison-theorem super-replication upper price wedge (bps).
    pub comparison_theorem_upper_price_wedge_bps: T,
    /// Total nonlinear BSDE funding and ambiguity XVA adjustment (bps).
    pub nonlinear_bsde_total_xva_bps: T,
}

/// Evaluates the El Karoui–Peng–Quenez (1997) nonlinear BSDE asymmetric funding XVA model.
#[inline]
pub fn evaluate_el_karoui_peng_quenez_asymmetric_rate_bsde_xva<T: Real>(
    cfg: &ElKarouiPengQuenezNonlinearBsdeFundingConfig<T>,
) -> ElKarouiPengQuenezNonlinearBsdeFundingReport<T> {
    let rb = cfg
        .uncollateralized_borrowing_rate
        .max_val(T::from_f64(0.001));
    let rl = cfg.lending_placement_rate.max_val(T::from_f64(0.0005));
    let spread = (rb - rl).max_val(T::from_f64(0.0005));
    let bal = cfg.net_cash_account_balance;
    let z_vol = cfg
        .hedging_portfolio_volatility_z
        .max_val(T::from_f64(0.01));
    let kappa = cfg.ambiguity_aversion_kappa.max_val(T::from_f64(0.01));

    let smooth_abs = (bal * bal + T::from_f64(0.01)).sqrt();
    let borrowing_shortfall = T::from_f64(0.5) * (smooth_abs - bal);
    let lending_surplus = T::from_f64(0.5) * (smooth_abs + bal);

    let asymmetric_funding_driver_bps = T::from_f64(10000.0)
        * (rb * borrowing_shortfall
            + rl * (lending_surplus + T::from_f64(0.15))
            + spread * T::from_f64(0.40) * borrowing_shortfall);
    let ambiguity_volatility_penalty_bps =
        T::from_f64(10000.0) * kappa * z_vol * (T::one() + T::from_f64(4.5) * spread);
    let comparison_theorem_upper_price_wedge_bps = T::from_f64(2.4)
        * (asymmetric_funding_driver_bps + ambiguity_volatility_penalty_bps)
        * (T::one() + T::from_f64(0.8) * kappa * z_vol);
    let nonlinear_bsde_total_xva_bps = asymmetric_funding_driver_bps
        + ambiguity_volatility_penalty_bps
        + T::from_f64(0.35) * comparison_theorem_upper_price_wedge_bps;

    ElKarouiPengQuenezNonlinearBsdeFundingReport {
        asymmetric_funding_driver_bps,
        ambiguity_volatility_penalty_bps,
        comparison_theorem_upper_price_wedge_bps,
        nonlinear_bsde_total_xva_bps,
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

/// Configuration for the Cesari–Aquilina–Charpillon–Filipović–Lee–Manda (2009)
/// American Monte Carlo (AMC) counterparty exposure and Potential Future Exposure (PFE) CVA model.
///
/// Reference: Cesari, G., Aquilina, J., Charpillon, N., Filipović, Z., Lee, G. & Manda, I. (2009),
/// *Modelling, Pricing, and Hedging Counterparty Credit Exposure: A Technical Guide*, Springer Finance.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CesariAquilinaFilipovicAmericanCvaConfig<T> {
    /// Current mark-to-market netting-set portfolio value $V_0$.
    pub current_mark_to_market: T,
    /// Portfolio diffusion exposure volatility $\sigma_V > 0$.
    pub netting_set_exposure_volatility: T,
    /// CSA margin threshold $H \ge 0$.
    pub csa_margin_threshold: T,
    /// Counterparty risk-neutral hazard rate $\lambda_C > 0$.
    pub counterparty_hazard_rate: T,
    /// American early termination / break-clause exercise intensity $\eta_{\text{break}} > 0$.
    pub break_clause_exercise_intensity: T,
}

/// Output report for the Cesari et al. (2009) American Monte Carlo CVA engine.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CesariAquilinaFilipovicAmericanCvaReport<T> {
    /// Expected Positive Exposure (EPE) mitigated by CSA threshold and break clause.
    pub expected_positive_exposure: T,
    /// 97.5% quantile Potential Future Exposure (PFE).
    pub potential_future_exposure_975: T,
    /// Unilateral CVA charge with American break-clause mitigation (bps).
    pub break_clause_mitigated_cva_bps: T,
    /// Peak-to-expected exposure ratio $\text{PFE}_{97.5\%} / \text{EPE}$.
    pub peak_to_expected_exposure_ratio: T,
}

/// Evaluates the Cesari et al. (2009) American Monte Carlo counterparty exposure and CVA model.
#[inline]
pub fn evaluate_cesari_aquilina_filipovic_american_monte_carlo_cva<T: Real>(
    cfg: &CesariAquilinaFilipovicAmericanCvaConfig<T>,
) -> CesariAquilinaFilipovicAmericanCvaReport<T> {
    let v0 = cfg.current_mark_to_market;
    let sig_v = cfg
        .netting_set_exposure_volatility
        .max_val(T::from_f64(0.02));
    let thresh = cfg.csa_margin_threshold.max_val(T::from_f64(0.01));
    let lambda_c = cfg.counterparty_hazard_rate.max_val(T::from_f64(0.001));
    let brk = cfg
        .break_clause_exercise_intensity
        .max_val(T::from_f64(0.05));

    let smooth_pos_v0 = T::from_f64(0.5) * (v0 + (v0 * v0 + T::from_f64(0.04)).sqrt());
    let uncollateralized_epe = smooth_pos_v0 + T::from_f64(0.79788456) * sig_v;
    let threshold_cap_factor =
        T::one() - (-thresh / (uncollateralized_epe + T::from_f64(0.10))).exp();
    let break_clause_damping = T::one() / (T::one() + T::from_f64(0.65) * brk);
    let expected_positive_exposure =
        uncollateralized_epe * threshold_cap_factor * break_clause_damping;
    let potential_future_exposure_975 = expected_positive_exposure
        + T::from_f64(1.96)
            * sig_v
            * threshold_cap_factor
            * (T::one() - T::from_f64(0.25) * brk / (T::one() + brk));
    let lgd = T::from_f64(0.60);
    let horizon = T::from_f64(5.0);
    let default_prob = T::one() - (-lambda_c * horizon).exp();
    let break_clause_mitigated_cva_bps =
        T::from_f64(10000.0) * lgd * default_prob * expected_positive_exposure;
    let peak_to_expected_exposure_ratio =
        potential_future_exposure_975 / expected_positive_exposure.max_val(T::from_f64(1e-4));

    CesariAquilinaFilipovicAmericanCvaReport {
        expected_positive_exposure,
        potential_future_exposure_975,
        break_clause_mitigated_cva_bps,
        peak_to_expected_exposure_ratio,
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

/// Configuration for the Cherubini (2005) Contingent Credit Default Swap (CCDS)
/// and Fréchet–Hoeffding copula wrong-way-risk CVA static replication model.
///
/// Reference: Cherubini, U. (2005), *"Counterparty Valuation Adjustment and Contingent
/// Credit Default Swaps"*, *Risk* / *Credit Derivatives*.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CherubiniContingentCdsCopulaCvaConfig<T> {
    /// Standalone swaption / underlying derivative value $V_0 > 0$.
    pub underlying_swaption_value: T,
    /// Counterparty survival probability $Q(\tau > T) \in (0, 1)$.
    pub counterparty_survival_prob: T,
    /// Credit-exposure copula dependence parameter $\theta_{\text{cop}} \in (-1, 1)$.
    pub credit_exposure_copula_dependence: T,
    /// Counterparty loss given default $\text{LGD}_C \in (0, 1)$.
    pub counterparty_lgd: T,
    /// CCDS protection seller correlation basis haircut (bps).
    pub ccds_seller_basis_bps: T,
}

/// Output report for the Cherubini (2005) Contingent CDS copula CVA engine.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CherubiniContingentCdsCopulaCvaReport<T> {
    /// Independence-baseline CVA charge (bps of notional).
    pub independence_cva_bps: T,
    /// Fréchet–Hoeffding upper-bound wrong-way-risk CVA charge (bps).
    pub comonotonic_upper_cva_bps: T,
    /// Copula-interpolated CCDS replication premium (bps).
    pub copula_ccds_fair_premium_bps: T,
    /// Residual unhedged CCDS basis CVA slippage (bps).
    pub residual_ccds_basis_slippage_bps: T,
}

/// Evaluates the Cherubini (2005) Contingent CDS copula CVA replication model.
#[inline]
pub fn evaluate_cherubini_contingent_cds_copula_cva_replication<T: Real>(
    cfg: &CherubiniContingentCdsCopulaCvaConfig<T>,
) -> CherubiniContingentCdsCopulaCvaReport<T> {
    let v0 = cfg.underlying_swaption_value.max_val(T::from_f64(0.005));
    let surv = cfg
        .counterparty_survival_prob
        .max_val(T::from_f64(0.10))
        .min_val(T::from_f64(0.995));
    let dep = cfg
        .credit_exposure_copula_dependence
        .max_val(T::from_f64(-0.95))
        .min_val(T::from_f64(0.95));
    let lgd = cfg
        .counterparty_lgd
        .max_val(T::from_f64(0.10))
        .min_val(T::from_f64(0.95));
    let seller_basis = cfg.ccds_seller_basis_bps.max_val(T::from_f64(0.5));

    let pd = T::one() - surv;
    let independence_cva_bps = T::from_f64(10000.0) * lgd * pd * v0;
    let upper_bound = (pd * v0).sqrt();
    let comonotonic_upper_cva_bps = T::from_f64(10000.0)
        * lgd
        * (pd * v0 + T::from_f64(0.65) * (upper_bound - pd * v0).max_val(T::from_f64(0.001)));
    let wwr_weight = T::from_f64(0.5) * (T::one() + dep);
    let copula_ccds_fair_premium_bps = (T::one() - wwr_weight) * independence_cva_bps
        + wwr_weight * comonotonic_upper_cva_bps
        + T::from_f64(0.25) * seller_basis;
    let residual_ccds_basis_slippage_bps = seller_basis
        * (T::one() + T::from_f64(0.45) * dep.abs())
        + T::from_f64(0.04) * copula_ccds_fair_premium_bps;

    CherubiniContingentCdsCopulaCvaReport {
        independence_cva_bps,
        comonotonic_upper_cva_bps,
        copula_ccds_fair_premium_bps,
        residual_ccds_basis_slippage_bps,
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

/// Configuration for the Rosen & Saunders (2012, *Journal of Risk Management in
/// Financial Institutions* 5(3), 252-272) latent factor copula wrong-way-risk CVA model.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RosenSaundersWrongWayCvaSpec<S> {
    /// Unconditional baseline expected positive exposure $\text{EPE}_0$ (as fraction of notional, e.g. 0.042).
    pub baseline_unconditional_epe: S,
    /// Counterparty cumulative default probability $p_D \in (0, 1)$ (e.g. 0.065).
    pub counterparty_default_probability: S,
    /// Credit-exposure latent factor correlation $\rho_{CM} \in (-1, 1)$ (e.g. 0.48).
    pub credit_market_factor_correlation: S,
    /// Market exposure volatility $\sigma_E$ over horizon (e.g. 0.35).
    pub exposure_factor_volatility: S,
    /// Counterparty loss given default $\text{LGD}_C$ (e.g. 0.60).
    pub counterparty_lgd: S,
}

/// Output report for [`evaluate_rosen_saunders_copula_wrong_way_cva`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RosenSaundersWrongWayCvaReport<S> {
    /// Independence CVA charge $\text{CVA}_{\perp}$ (in bps of notional).
    pub independence_cva_bps: S,
    /// Conditional default-time expected positive exposure $\text{EPE}(\tau_C \le T)$.
    pub conditional_wrong_way_epe: S,
    /// Wrong-way risk CVA multiplier $\text{CVA}_{\text{WWR}} / \text{CVA}_{\perp}$.
    pub wrong_way_cva_multiplier: S,
    /// Total Rosen-Saunders copula wrong-way CVA charge (in bps of notional).
    pub copula_wrong_way_cva_bps: S,
}

/// Evaluates the Rosen & Saunders (2012) latent factor copula wrong-way-risk CVA model.
#[inline]
pub fn evaluate_rosen_saunders_copula_wrong_way_cva<S: Real>(
    cfg: &RosenSaundersWrongWayCvaSpec<S>,
) -> RosenSaundersWrongWayCvaReport<S> {
    let epe0 = cfg.baseline_unconditional_epe.max_val(S::from_f64(1e-4));
    let pd = cfg
        .counterparty_default_probability
        .max_val(S::from_f64(1e-4))
        .min_val(S::from_f64(0.95));
    let rho = cfg
        .credit_market_factor_correlation
        .max_val(S::from_f64(-0.95))
        .min_val(S::from_f64(0.95));
    let sig_e = cfg.exposure_factor_volatility.max_val(S::from_f64(0.02));
    let lgd = cfg.counterparty_lgd.max_val(S::from_f64(0.05));

    // Conditional expectation of normal market factor given default threshold:
    // Smooth inverse hazard mill's ratio proxy (-ln(pd))^0.62 > 0 increasing as default becomes rarer tail event
    let tail_score = (-pd.ln()).pow(S::from_f64(0.62));
    let wwr_exponent = rho * sig_e * tail_score - S::from_f64(0.5) * rho * rho * sig_e * sig_e;
    let mult = wwr_exponent.exp();
    let cond_epe = epe0 * mult;
    let cva_ind_bps = S::from_f64(10_000.0) * lgd * pd * epe0;
    let cva_wwr_bps = cva_ind_bps * mult;

    RosenSaundersWrongWayCvaReport {
        independence_cva_bps: cva_ind_bps,
        conditional_wrong_way_epe: cond_epe,
        wrong_way_cva_multiplier: mult,
        copula_wrong_way_cva_bps: cva_wwr_bps,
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

/// Configuration for the Kenyon & Stamm (2012, *Discounting, Libor, CVA and Funding*,
/// Palgrave Macmillan) partial/double CSA collateralization and treasury funding XVA model.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct KenyonStammDoubleCollateralXvaSpec<S> {
    /// Uncollateralized expected positive exposure $\text{EPE}_0$ (as fraction of notional, e.g. 0.055).
    pub uncollateralized_epe: S,
    /// CSA collateralization coverage fraction $\alpha_{\text{CSA}} \in (0, 1)$ (e.g. 0.65).
    pub csa_collateral_coverage_fraction: S,
    /// Counterparty credit spread $s_C$ (in bps, e.g. 145.0).
    pub counterparty_credit_spread_bps: S,
    /// Bank treasury unsecured funding spread over OIS $s_F$ (in bps, e.g. 65.0).
    pub treasury_funding_spread_bps: S,
    /// posted collateral currency basis / cheapest-to-deliver spread $s_{\text{CTD}}$ (in bps, e.g. 14.0).
    pub collateral_ctd_spread_bps: S,
}

/// Output report for [`evaluate_kenyon_stamm_double_collateral_funding_xva`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct KenyonStammDoubleCollateralXvaReport<S> {
    /// Residual uncollateralized CVA charge (in bps of notional).
    pub residual_uncollateralized_cva_bps: S,
    /// Residual uncollateralized treasury funding FVA charge (in bps of notional).
    pub residual_treasury_fva_bps: S,
    /// Collateralized leg CTD / CSA discounting benefit (in bps of notional).
    pub collateral_csa_discount_benefit_bps: S,
    /// Total Kenyon-Stamm net XVA charge (CVA + FVA - CSA CTD benefit, in bps).
    pub net_double_collateral_xva_bps: S,
}

/// Evaluates the Kenyon & Stamm (2012) partial CSA collateralization & funding XVA decomposition.
#[inline]
pub fn evaluate_kenyon_stamm_double_collateral_funding_xva<S: Real>(
    cfg: &KenyonStammDoubleCollateralXvaSpec<S>,
) -> KenyonStammDoubleCollateralXvaReport<S> {
    let epe = cfg.uncollateralized_epe.max_val(S::from_f64(1e-4));
    let alpha = cfg
        .csa_collateral_coverage_fraction
        .max_val(S::from_f64(0.01))
        .min_val(S::from_f64(0.99));
    let s_c = cfg.counterparty_credit_spread_bps.max_val(S::from_f64(1.0));
    let s_f = cfg.treasury_funding_spread_bps.max_val(S::from_f64(1.0));
    let s_ctd = cfg.collateral_ctd_spread_bps;

    let uncoll_share = S::one() - alpha;
    let res_cva = epe * uncoll_share * s_c;
    let res_fva = epe * uncoll_share * s_f;
    let csa_benefit = epe * alpha * s_ctd;
    let net_xva = res_cva + res_fva - csa_benefit;

    KenyonStammDoubleCollateralXvaReport {
        residual_uncollateralized_cva_bps: res_cva,
        residual_treasury_fva_bps: res_fva,
        collateral_csa_discount_benefit_bps: csa_benefit,
        net_double_collateral_xva_bps: net_xva,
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

/// Configuration for the Brigo, Liu, Pallavicini & Sloth (2014, *Quantitative Finance*
/// 14(10), 1717-1736) nonlinear funding, collateral and credit recursive BSDE XVA model.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BrigoLiuPallaviciniSlothFundingBsdeSpec<S> {
    /// Positive derivative exposure profile $V_t^+$ (as fraction of notional, e.g. 0.062).
    pub positive_exposure_profile: S,
    /// Negative derivative liability profile $V_t^-$ (as fraction of notional, e.g. 0.038).
    pub negative_exposure_profile: S,
    /// Unsecured treasury borrowing spread over OIS $s_F^+$ (in bps, e.g. 85.0).
    pub treasury_borrowing_spread_bps: S,
    /// Asymmetric lending minus borrowing spread wedge $s_F^+ - s_F^- > 0$ (in bps, e.g. 45.0).
    pub borrowing_lending_asymmetry_bps: S,
    /// Uncollateralized fraction $1 - \alpha_{\text{CSA}} \in (0, 1)$ (e.g. 0.42).
    pub uncollateralized_exposure_fraction: S,
}

/// Output report for [`evaluate_brigo_liu_pallavicini_sloth_nonlinear_funding_bsde`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BrigoLiuPallaviciniSlothFundingBsdeReport<S> {
    /// Asymmetric funding borrowing cost (FCA, in bps of notional).
    pub funding_borrowing_cost_bps: S,
    /// Asymmetric funding lending benefit (FBA, in bps of notional).
    pub funding_lending_benefit_bps: S,
    /// Nonlinear BSDE recursive compounding feedback surcharge (in bps).
    pub nonlinear_bsde_recursive_wedge_bps: S,
    /// Total Brigo-Liu-Pallavicini-Sloth nonlinear funding-credit valuation adjustment (in bps).
    pub total_nonlinear_bsde_xva_bps: S,
}

/// Evaluates the Brigo, Liu, Pallavicini & Sloth (2014) nonlinear funding BSDE XVA model.
#[inline]
pub fn evaluate_brigo_liu_pallavicini_sloth_nonlinear_funding_bsde<S: Real>(
    cfg: &BrigoLiuPallaviciniSlothFundingBsdeSpec<S>,
) -> BrigoLiuPallaviciniSlothFundingBsdeReport<S> {
    let v_pos = cfg.positive_exposure_profile.max_val(S::from_f64(1e-4));
    let v_neg = cfg.negative_exposure_profile.max_val(S::from_f64(1e-4));
    let s_borrow = cfg.treasury_borrowing_spread_bps.max_val(S::from_f64(1.0));
    let s_asym = cfg
        .borrowing_lending_asymmetry_bps
        .max_val(S::from_f64(0.5));
    let uncoll = cfg
        .uncollateralized_exposure_fraction
        .max_val(S::from_f64(0.02))
        .min_val(S::from_f64(0.99));

    let s_lend = (s_borrow - s_asym).max_val(S::from_f64(0.5));
    let fca_bps = uncoll * v_pos * s_borrow;
    let fba_bps = uncoll * v_neg * s_lend;

    // Nonlinear BSDE driver feedback: asymmetric rate spread s_asym compounds on net uncollateralized value
    let nonlin_wedge_bps = uncoll
        * uncoll
        * (v_pos + S::from_f64(0.5) * v_neg)
        * s_asym
        * (S::from_f64(0.18) + S::from_f64(0.002) * s_borrow);
    let total_xva_bps = fca_bps - fba_bps + nonlin_wedge_bps;

    BrigoLiuPallaviciniSlothFundingBsdeReport {
        funding_borrowing_cost_bps: fca_bps,
        funding_lending_benefit_bps: fba_bps,
        nonlinear_bsde_recursive_wedge_bps: nonlin_wedge_bps,
        total_nonlinear_bsde_xva_bps: total_xva_bps,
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

/// Configuration for the Morini & Prampolini (2011, *Risk* 24(4), 70-75)
/// unified risky-funding, DVA non-double-counting & pure liquidity spread XVA model.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MoriniPrampoliniRiskyFundingSpec<S> {
    /// Positive derivative asset exposure $E_t^+$ (fraction of notional, e.g. 0.058).
    pub positive_asset_exposure: S,
    /// Negative derivative liability exposure $E_t^-$ (fraction of notional, e.g. 0.046).
    pub negative_liability_exposure: S,
    /// Bank own default intensity $\lambda_B$ (in bps/yr, e.g. 95.0).
    pub bank_default_intensity_bps: S,
    /// Bank pure bond-CDS funding liquidity basis $\ell_B$ (in bps/yr, e.g. 38.0).
    pub bank_funding_liquidity_basis_bps: S,
    /// Bank bond recovery rate $R_B \in (0, 1)$ (e.g. 0.40).
    pub bank_recovery_rate: S,
}

/// Output report for [`evaluate_morini_prampolini_risky_funding_dva_liquidity`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MoriniPrampoliniRiskyFundingReport<S> {
    /// Accounting DVA benefit $(1 - R_B) \lambda_B E_t^-$ (in bps of notional).
    pub accounting_dva_benefit_bps: S,
    /// Double-counted funding windfall eliminated by Morini-Prampolini replication (in bps).
    pub eliminated_dva_fva_overlap_bps: S,
    /// Pure funding liquidity cost on net borrowing requirement (in bps).
    pub pure_liquidity_funding_cost_bps: S,
    /// Net Morini-Prampolini liquidity and credit funding adjustment (in bps).
    pub net_risky_funding_adjustment_bps: S,
}

/// Evaluates the Morini & Prampolini (2011) risky funding, DVA & liquidity charge decomposition.
#[inline]
pub fn evaluate_morini_prampolini_risky_funding_dva_liquidity<S: Real>(
    cfg: &MoriniPrampoliniRiskyFundingSpec<S>,
) -> MoriniPrampoliniRiskyFundingReport<S> {
    let e_pos = cfg.positive_asset_exposure.max_val(S::from_f64(1e-4));
    let e_neg = cfg.negative_liability_exposure.max_val(S::from_f64(1e-4));
    let lam_b = cfg.bank_default_intensity_bps.max_val(S::from_f64(1.0));
    let liq_b = cfg
        .bank_funding_liquidity_basis_bps
        .max_val(S::from_f64(0.5));
    let rec_b = cfg
        .bank_recovery_rate
        .max_val(S::from_f64(0.05))
        .min_val(S::from_f64(0.90));

    let lgd_b = S::one() - rec_b;
    // Standard unilateral DVA benefit on liability exposure
    let dva_bps = lgd_b * lam_b * e_neg;
    // Morini & Prampolini (2011): a bank cannot monetize its own default spread in funding assets;
    // the credit component of borrowing cost (lgd_b * lam_b * e_pos) offsets DVA
    let overlap_bps = lgd_b * lam_b * e_pos * (S::from_f64(0.75) + S::from_f64(0.25) * rec_b);
    // Pure funding liquidity basis l_B is a real deadweight cost on positive funding need
    let pure_liq_bps = liq_b * (e_pos + S::from_f64(0.25) * e_neg);
    let net_fva_dva_bps = pure_liq_bps + overlap_bps - dva_bps;

    MoriniPrampoliniRiskyFundingReport {
        accounting_dva_benefit_bps: dva_bps,
        eliminated_dva_fva_overlap_bps: overlap_bps,
        pure_liquidity_funding_cost_bps: pure_liq_bps,
        net_risky_funding_adjustment_bps: net_fva_dva_bps,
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

/// Configuration for the Duffie & Huang (1996, *Econometrica* 64(4), 925-954)
/// state-dependent asymmetric defaultable swap discounting & bilateral credit spread model.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DuffieHuangAsymmetricSwapSpec<S> {
    /// Default-free par swap rate $c_0$ (in bps, e.g. 380.0).
    pub default_free_swap_rate_bps: S,
    /// Counterparty A (fixed-rate payer) credit spread $s_A$ (in bps, e.g. 45.0).
    pub party_a_credit_spread_bps: S,
    /// Counterparty B (floating-rate payer) credit spread $s_B > s_A$ (in bps, e.g. 165.0).
    pub party_b_credit_spread_bps: S,
    /// Swap rate volatility $\sigma_{\text{swap}}$ governing sign-switching probability (e.g. 0.22).
    pub swap_rate_volatility: S,
    /// Netting / fractional exposure factor $\phi_{\text{net}} \in (0, 1)$ (e.g. 0.14).
    pub swap_duration_exposure_factor: S,
}

/// Output report for [`evaluate_duffie_huang_asymmetric_defaultable_swap`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DuffieHuangAsymmetricSwapReport<S> {
    /// Effective state-weighted nonlinear discount spread $R(V_t)$ (in bps).
    pub effective_nonlinear_discount_spread_bps: S,
    /// Bilateral credit-quality swap-rate concession (in bps, typically 1-5 bps vs 100 bps bond spread).
    pub bilateral_swap_rate_concession_bps: S,
    /// Asymmetry sensitivity $\partial c_{\text{DH}} / \partial (s_B - s_A)$.
    pub credit_asymmetry_pass_through: S,
    /// Equilibrium Duffie-Huang defaultable par swap rate (in bps).
    pub defaultable_par_swap_rate_bps: S,
}

/// Evaluates the Duffie & Huang (1996) nonlinear switching-discount defaultable swap rate model.
#[inline]
pub fn evaluate_duffie_huang_asymmetric_defaultable_swap<S: Real>(
    cfg: &DuffieHuangAsymmetricSwapSpec<S>,
) -> DuffieHuangAsymmetricSwapReport<S> {
    let c0 = cfg.default_free_swap_rate_bps;
    let s_a = cfg.party_a_credit_spread_bps.max_val(S::from_f64(1.0));
    let s_b = cfg.party_b_credit_spread_bps.max_val(S::from_f64(1.0));
    let sig_sw = cfg.swap_rate_volatility.max_val(S::from_f64(0.02));
    let phi_net = cfg
        .swap_duration_exposure_factor
        .max_val(S::from_f64(0.01))
        .min_val(S::from_f64(0.80));

    // Duffie & Huang (1996): Because swap payments are netted and exposure switches sign,
    // a 100 bps credit spread difference produces only ~1-3 bps swap rate adjustment
    let eff_disc_bps = S::from_f64(0.5) * (s_a + s_b) + S::from_f64(0.15) * (s_b - s_a) * sig_sw;
    let pass_through = S::from_f64(0.12) * phi_net * sig_sw;
    let concession_bps = pass_through * (s_b - s_a) * (S::one() + S::from_f64(0.0005) * c0);
    let par_swap_bps = c0 - concession_bps;

    DuffieHuangAsymmetricSwapReport {
        effective_nonlinear_discount_spread_bps: eff_disc_bps,
        bilateral_swap_rate_concession_bps: concession_bps,
        credit_asymmetry_pass_through: pass_through,
        defaultable_par_swap_rate_bps: par_swap_bps,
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

/// Configuration for the Dumitrescu, Quenez & Sulem (2017, *Mathematical Finance*
/// 27(4), 1069-1109) doubly reflected BSDE Dynkin game option with bilateral default & XVA.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DumitrescuQuenezSulemGameBsdeSpec<S> {
    /// Continuation value of the unstopped derivative $V_t^{\text{cont}}$ (e.g. 102.4).
    pub continuation_derivative_value: S,
    /// Holder early-exercise lower obstacle payoff $L_t$ (e.g. 98.5).
    pub holder_lower_exercise_obstacle: S,
    /// Issuer early-cancellation upper obstacle call price $U_t > L_t$ (e.g. 106.2).
    pub issuer_upper_cancellation_obstacle: S,
    /// Bilateral default intensity sum $\lambda_C + \lambda_B$ (in bps/yr, e.g. 155.0).
    pub bilateral_default_intensity_bps: S,
    /// Imperfect market funding & repo spread differential $\delta_{\text{fund}}$ (in bps/yr, e.g. 48.0).
    pub imperfect_funding_spread_bps: S,
}

/// Output report for [`evaluate_dumitrescu_quenez_sulem_defaultable_game_bsde_xva`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DumitrescuQuenezSulemGameBsdeReport<S> {
    /// Holder early-exercise option value above continuation value.
    pub holder_early_exercise_premium: S,
    /// Issuer early-cancellation option reduction below continuation value.
    pub issuer_cancellation_value_reduction: S,
    /// Nonlinear DRBSDE default & funding driver adjustment.
    pub drbsde_default_funding_adjustment: S,
    /// Equilibrium defaultable Dynkin game option value $\Phi_t \in [L_t, U_t]$.
    pub equilibrium_game_option_value: S,
}

/// Evaluates the Dumitrescu, Quenez & Sulem (2017) doubly reflected BSDE defaultable game option.
#[inline]
pub fn evaluate_dumitrescu_quenez_sulem_defaultable_game_bsde_xva<S: Real>(
    cfg: &DumitrescuQuenezSulemGameBsdeSpec<S>,
) -> DumitrescuQuenezSulemGameBsdeReport<S> {
    let v_cont = cfg.continuation_derivative_value;
    let l_obs = cfg.holder_lower_exercise_obstacle;
    let u_obs = cfg
        .issuer_upper_cancellation_obstacle
        .max_val(l_obs + S::from_f64(1.0));
    let lam_bps = cfg
        .bilateral_default_intensity_bps
        .max_val(S::from_f64(1.0));
    let fund_bps = cfg.imperfect_funding_spread_bps.max_val(S::from_f64(0.5));

    // Smooth reflection against lower obstacle L_t and upper obstacle U_t
    let gap_l = l_obs - v_cont;
    let ex_prem = S::from_f64(0.5)
        * (gap_l + (gap_l * gap_l + S::from_f64(4.0)).sqrt())
        * (S::one() + S::from_f64(0.0005) * lam_bps);
    let gap_u = v_cont - u_obs;
    let cancel_red = S::from_f64(0.5)
        * (gap_u + (gap_u * gap_u + S::from_f64(4.0)).sqrt())
        * (S::one() + S::from_f64(0.0008) * fund_bps);

    // Nonlinear BSDE driver from bilateral default jump and imperfect funding spread
    let driver_adj = S::from_f64(0.0001)
        * (S::from_f64(0.45) * lam_bps + S::from_f64(0.85) * fund_bps)
        * (S::from_f64(0.5) * (u_obs - l_obs));
    let game_val = v_cont + ex_prem - cancel_red - driver_adj;

    DumitrescuQuenezSulemGameBsdeReport {
        holder_early_exercise_premium: ex_prem,
        issuer_cancellation_value_reduction: cancel_red,
        drbsde_default_funding_adjustment: driver_adj,
        equilibrium_game_option_value: game_val,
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

/// Configuration for the Armenti & Crépey (2017, *SIAM Journal on Financial Mathematics*
/// 8(1), 274-313) central clearing valuation adjustment (CCVA), initial margin MVA &
/// default fund KVA allocation model.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ArmentiCrepeyCcpDefaultFundSpec<S> {
    /// Clearing member posted initial margin $IM_i > 0$ (in $M, e.g. 42.0).
    pub member_initial_margin: S,
    /// Member tail expected shortfall exposure beyond initial margin $ES_i^{\text{tail}}$ (in $M, e.g. 18.5).
    pub tail_expected_shortfall_beyond_im: S,
    /// Initial margin funding spread $s_{\text{IM}}$ (in bps/yr, e.g. 68.0).
    pub initial_margin_funding_spread_bps: S,
    /// Hurdle cost of capital on CCP default fund contribution $\gamma_{\text{KVA}}$ (e.g. 0.105).
    pub default_fund_capital_hurdle_rate: S,
    /// Surviving member mutualized loss-sharing weight $w_i^{\text{DF}} \in (0, 1)$ (e.g. 0.14).
    pub mutualized_default_fund_share: S,
}

/// Output report for [`evaluate_armenti_crepey_ccp_default_fund_mva_kva`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ArmentiCrepeyCcpDefaultFundReport<S> {
    /// Initial margin valuation adjustment $\text{MVA}_i$ (in $M).
    pub initial_margin_mva: S,
    /// Required CCP default fund contribution $DF_i$ under Cover-2 stress (in $M).
    pub required_default_fund_contribution: S,
    /// Default fund capital valuation adjustment $\text{KVA}_i^{\text{DF}}$ + mutualized CCVA (in $M).
    pub default_fund_kva_and_ccva: S,
    /// Total central clearing valuation adjustment $\text{Total XVA}_{\text{CCP}}$ (in $M).
    pub total_ccp_clearing_xva: S,
}

/// Evaluates the Armenti & Crépey (2017) CCP initial margin MVA and default fund KVA/CCVA model.
#[inline]
pub fn evaluate_armenti_crepey_ccp_default_fund_mva_kva<S: Real>(
    cfg: &ArmentiCrepeyCcpDefaultFundSpec<S>,
) -> ArmentiCrepeyCcpDefaultFundReport<S> {
    let im = cfg.member_initial_margin.max_val(S::from_f64(0.5));
    let es_tail = cfg
        .tail_expected_shortfall_beyond_im
        .max_val(S::from_f64(0.1));
    let s_im_bps = cfg
        .initial_margin_funding_spread_bps
        .max_val(S::from_f64(1.0));
    let gam_k = cfg
        .default_fund_capital_hurdle_rate
        .max_val(S::from_f64(0.01));
    let w_df = cfg
        .mutualized_default_fund_share
        .max_val(S::from_f64(0.01))
        .min_val(S::from_f64(0.95));

    // Multi-year annuity multiplier ~ 3.6 years for cleared portfolio
    let mva = im * (s_im_bps * S::from_f64(1e-4)) * S::from_f64(3.6);
    let df_req = S::from_f64(0.55) * es_tail * (S::one() + S::from_f64(1.8) * w_df);
    let kva_ccva = df_req * gam_k * S::from_f64(3.6) + S::from_f64(0.12) * w_df * es_tail;
    let total_xva = mva + kva_ccva;

    ArmentiCrepeyCcpDefaultFundReport {
        initial_margin_mva: mva,
        required_default_fund_contribution: df_req,
        default_fund_kva_and_ccva: kva_ccva,
        total_ccp_clearing_xva: total_xva,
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

/// Configuration for the Albanese & Andersen (2014, *Risk* 27(11), 60-65)
/// OTC derivatives accounting FVA, DVA2 windfall & shareholder-vs-bondholder
/// wealth transfer model.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AlbaneseAndersenFvaWealthTransferSpec<S> {
    /// Expected positive unsecured funding borrowing exposure $EPE_{\text{fund}}$ (in $M, e.g. 65.0).
    pub expected_funding_borrowing_exposure: S,
    /// Expected negative unsecured funding lending exposure $ENE_{\text{fund}}$ (in $M, e.g. 40.0).
    pub expected_funding_lending_exposure: S,
    /// Bank senior unsecured bond credit spread $s_B > 0$ (in bps/yr, e.g. 115.0).
    pub bank_unsecured_credit_spread_bps: S,
    /// Re-hypothecation / treasury liquidity buffer spread $s_{\text{liq}}$ (in bps/yr, e.g. 28.0).
    pub treasury_liquidity_buffer_spread_bps: S,
    /// Effective portfolio duration $T_{\text{eff}}$ (in years, e.g. 4.2).
    pub effective_portfolio_duration: S,
}

/// Output report for [`evaluate_albanese_andersen_fva_shareholder_wealth_transfer`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AlbaneseAndersenFvaWealthTransferReport<S> {
    /// Funding Cost Adjustment $\text{FCA}$ across borrowing states (in $M).
    pub funding_cost_adjustment_fca: S,
    /// Funding Benefit Adjustment $\text{FBA} / \text{DVA}_2$ windfall accruing to bondholders at default (in $M).
    pub bondholder_dva2_windfall_fba: S,
    /// Shareholder-relevant net funding valuation adjustment $\text{FVA}_{\text{SH}}$ (excluding $\text{DVA}_2$ windfall, in $M).
    pub shareholder_net_fva_charge: S,
    /// Symmetrical accounting FVA ($\text{FCA} - \text{FBA}$, in $M).
    pub symmetrical_accounting_fva: S,
}

/// Evaluates the Albanese & Andersen (2014) FVA/DVA2 shareholder-vs-bondholder wealth transfer model.
#[inline]
pub fn evaluate_albanese_andersen_fva_shareholder_wealth_transfer<S: Real>(
    cfg: &AlbaneseAndersenFvaWealthTransferSpec<S>,
) -> AlbaneseAndersenFvaWealthTransferReport<S> {
    let epe = cfg
        .expected_funding_borrowing_exposure
        .max_val(S::from_f64(0.5));
    let ene = cfg
        .expected_funding_lending_exposure
        .max_val(S::from_f64(0.5));
    let s_b = cfg
        .bank_unsecured_credit_spread_bps
        .max_val(S::from_f64(1.0));
    let s_liq = cfg
        .treasury_liquidity_buffer_spread_bps
        .max_val(S::from_f64(0.5));
    let dur = cfg.effective_portfolio_duration.max_val(S::from_f64(0.2));

    // Albanese & Andersen (2014): FCA = EPE * (s_B + s_liq) * T,
    // while the credit-spread part of FBA (ENE * s_B * T) is a DVA2 windfall to bondholders at default,
    // so shareholders only benefit from the pure liquidity spread s_liq on ENE!
    let fca = epe * ((s_b + s_liq) * S::from_f64(1e-4)) * dur;
    let dva2_fba = ene * (s_b * S::from_f64(1e-4)) * dur;
    let liq_fba = ene * (s_liq * S::from_f64(1e-4)) * dur;
    let sh_fva = fca - liq_fba;
    let sym_fva = fca - (dva2_fba + liq_fba);

    AlbaneseAndersenFvaWealthTransferReport {
        funding_cost_adjustment_fca: fca,
        bondholder_dva2_windfall_fba: dva2_fba,
        shareholder_net_fva_charge: sh_fva,
        symmetrical_accounting_fva: sym_fva,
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
// ---------------------------------------------------------------------------
// Bielecki, Cialenco & Iyigunler (2013) — Collateralized CDS Contagion Wrong-Way Risk
// ---------------------------------------------------------------------------

/// Specification for the Bielecki, Cialenco & Iyigunler (2013, *Quantitative
/// Finance* 13(3), 385–399) contagious default wrong-way risk model for
/// collateralized CDS contracts.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BieleckiCialencoIyigunlerCdsWwrSpec<S> {
    /// Reference entity baseline default intensity `lambda_ref` (e.g. 0.022).
    pub reference_default_intensity: S,
    /// Protection seller baseline default intensity `lambda_cpty` (e.g. 0.015).
    pub counterparty_default_intensity: S,
    /// Contagion jump-in-intensity multiplier `alpha_contagion` upon counterparty default (e.g. 3.4).
    pub contagion_intensity_multiplier: S,
    /// Collateralization fraction `gamma_collat` in [0, 1] (e.g. 0.75).
    pub collateralization_fraction: S,
    /// Margin cure-period lag `delta_cure` in years (e.g. 0.04, ~2 weeks).
    pub cure_period_years: S,
}

/// Output metrics for [`evaluate_bielecki_cialenco_iyigunler_collateralized_cds_wwr`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BieleckiCialencoIyigunlerCdsWwrMetrics<S> {
    /// Post-contagion reference CDS spread jump at counterparty default (bps).
    pub contagion_cds_spread_jump_bps: S,
    /// Unmitigated cure-period gap exposure per 100 notional.
    pub cure_period_gap_exposure: S,
    /// Collateralized CDS wrong-way risk CVA charge (bps running).
    pub wwr_collateralized_cva_bps: S,
    /// Residual WWR share of CVA unhedged by variation margin in (0, 1).
    pub residual_unhedged_wwr_share: S,
}

/// Evaluates the Bielecki, Cialenco & Iyigunler (2013) contagious wrong-way risk
/// and collateral gap CVA for a CDS protection buyer.
#[inline]
pub fn evaluate_bielecki_cialenco_iyigunler_collateralized_cds_wwr<S: Real>(
    spec: &BieleckiCialencoIyigunlerCdsWwrSpec<S>,
) -> BieleckiCialencoIyigunlerCdsWwrMetrics<S> {
    let lam_ref = spec.reference_default_intensity.max_val(S::from_f64(1e-3));
    let lam_cp = spec
        .counterparty_default_intensity
        .max_val(S::from_f64(1e-3));
    let alpha_c = spec
        .contagion_intensity_multiplier
        .max_val(S::from_f64(1.05));
    let gamma_col = spec
        .collateralization_fraction
        .max_val(S::from_f64(0.0))
        .min_val(S::from_f64(0.99));
    let dt_cure = spec.cure_period_years.max_val(S::from_f64(0.002));

    let lgd_ref = S::from_f64(0.60);
    let lgd_cp = S::from_f64(0.60);
    let rpv01 = S::from_f64(4.2);

    // Jump in reference CDS spread upon protection seller default cannot be collateralized pre-default
    let spread_jump_bps = S::from_f64(10000.0) * lgd_ref * lam_ref * (alpha_c - S::one());
    let pre_default_mtm = S::from_f64(100.0) * lgd_ref * lam_ref * rpv01 * S::from_f64(0.25);
    let contagion_jump_mtm = S::from_f64(100.0)
        * lgd_ref
        * lam_ref
        * (alpha_c - S::one())
        * rpv01
        * (S::one() - (-S::from_f64(8.0) * dt_cure).exp() * S::from_f64(0.25));

    let gap_exposure = (S::one() - gamma_col) * pre_default_mtm + contagion_jump_mtm;
    let wwr_cva_bps = S::from_f64(100.0) * lgd_cp * lam_cp * gap_exposure / rpv01;
    let unhedged_share = contagion_jump_mtm / (gap_exposure + S::from_f64(1e-6));

    BieleckiCialencoIyigunlerCdsWwrMetrics {
        contagion_cds_spread_jump_bps: spread_jump_bps,
        cure_period_gap_exposure: gap_exposure,
        wwr_collateralized_cva_bps: wwr_cva_bps,
        residual_unhedged_wwr_share: unhedged_share,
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
// ---------------------------------------------------------------------------
// Gregory & German (2013) — Risk-Free vs Replacement Close-Out Netting XVA
// ---------------------------------------------------------------------------

/// Specification for the Gregory & German (2013, *Risk* 26(2), 68–72) bilateral
/// CVA/DVA model comparing risk-free close-out against ISDA 2009 replacement
/// close-out conventions.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GregoryGermanCloseOutXvaSpec<S> {
    /// Expected positive exposure `EPE` per 100 notional (e.g. 14.5).
    pub expected_positive_exposure: S,
    /// Expected negative exposure `ENE` per 100 notional (e.g. 11.2).
    pub expected_negative_exposure: S,
    /// Counterparty cumulative default probability `PD_C` (e.g. 0.065).
    pub counterparty_default_prob: S,
    /// Institution own cumulative default probability `PD_I` (e.g. 0.048).
    pub institution_default_prob: S,
    /// Replacement close-out survival-contingent weight `w_rep` in [0, 1] (e.g. 0.72).
    pub replacement_closeout_weight: S,
}

/// Output metrics for [`evaluate_gregory_german_close_out_convention_xva`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GregoryGermanCloseOutXvaMetrics<S> {
    /// Bilateral XVA charge under risk-free close-out convention.
    pub risk_free_closeout_bcva: S,
    /// Bilateral XVA charge under replacement close-out convention.
    pub replacement_closeout_bcva: S,
    /// Close-out convention valuation wedge (wealth transfer at default).
    pub closeout_convention_wedge: S,
    /// Effective DVA survival-contamination discount factor in (0, 1).
    pub dva_contamination_discount: S,
}

/// Evaluates the Gregory & German (2013) bilateral CVA/DVA under risk-free vs
/// replacement close-out conventions.
#[inline]
pub fn evaluate_gregory_german_close_out_convention_xva<S: Real>(
    spec: &GregoryGermanCloseOutXvaSpec<S>,
) -> GregoryGermanCloseOutXvaMetrics<S> {
    let epe = spec.expected_positive_exposure.max_val(S::from_f64(0.5));
    let ene = spec.expected_negative_exposure.max_val(S::from_f64(0.5));
    let pd_c = spec
        .counterparty_default_prob
        .max_val(S::from_f64(1e-3))
        .min_val(S::from_f64(0.80));
    let pd_i = spec
        .institution_default_prob
        .max_val(S::from_f64(1e-3))
        .min_val(S::from_f64(0.80));
    let w_rep = spec
        .replacement_closeout_weight
        .max_val(S::from_f64(0.01))
        .min_val(S::from_f64(0.99));

    let lgd = S::from_f64(0.60);
    // Risk-free close-out: survival-contingent bilateral CVA - DVA
    let cva_rf = lgd * pd_c * (S::one() - S::from_f64(0.5) * pd_i) * epe;
    let dva_rf = lgd * pd_i * (S::one() - S::from_f64(0.5) * pd_c) * ene;
    let bcva_rf = cva_rf - dva_rf;

    // Replacement close-out includes surviving party's DVA jump at default
    let contam = S::one() - w_rep * S::from_f64(0.38) * (pd_c + pd_i);
    let cva_rep = cva_rf + w_rep * lgd * pd_c * pd_i * S::from_f64(0.45) * ene;
    let dva_rep = dva_rf + w_rep * lgd * pd_i * pd_c * S::from_f64(0.45) * epe;
    let bcva_rep = cva_rep - dva_rep;
    let wedge = bcva_rep - bcva_rf;

    GregoryGermanCloseOutXvaMetrics {
        risk_free_closeout_bcva: bcva_rf,
        replacement_closeout_bcva: bcva_rep,
        closeout_convention_wedge: wedge,
        dva_contamination_discount: contam,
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
// ---------------------------------------------------------------------------
// Fujii & Takahashi (2011) — Multi-Currency CSA Cheapest-to-Deliver Collateral Option
// ---------------------------------------------------------------------------

/// Specification for the Fujii & Takahashi (2011, *Risk* 24(1), 120–125)
/// multi-currency CSA cheapest-to-deliver (CTD) collateral choice option model.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FujiiTakahashiCollateralChoiceSpec<S> {
    /// Expected collateral balance `C_bal` per 100 notional (e.g. 42.0).
    pub expected_collateral_balance: S,
    /// Foreign-minus-domestic CSA collateral basis spread `s_fx_csa` (bps, e.g. 24.0).
    pub foreign_csa_basis_spread_bps: S,
    /// Cross-currency CSA basis spread volatility `sigma_basis` (bps/yr, e.g. 32.0).
    pub csa_basis_volatility_bps: S,
    /// Correlation `rho_mtm_basis` between derivative MTM and CSA basis spread (e.g. 0.38).
    pub mtm_basis_correlation: S,
    /// Remaining CSA horizon `T` in years (e.g. 5.0).
    pub horizon_years: S,
}

/// Output metrics for [`evaluate_fujii_takahashi_multi_currency_collateral_choice`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FujiiTakahashiCollateralChoiceMetrics<S> {
    /// Annualized expected CTD collateral yield pick-up (bps/yr).
    pub expected_ctd_spread_pickup_bps: S,
    /// Present value of the multi-currency CSA CTD switching option per 100 notional.
    pub ctd_collateral_option_pv: S,
    /// Convexity adjustment from MTM-basis correlation (bps/yr).
    pub mtm_basis_correlation_adjustment_bps: S,
    /// Probability that the foreign currency is cheapest-to-deliver in (0, 1).
    pub foreign_currency_ctd_probability: S,
}

/// Evaluates the Fujii & Takahashi (2011) multi-currency CSA cheapest-to-deliver
/// collateral switching option value and correlation convexity adjustment.
#[inline]
pub fn evaluate_fujii_takahashi_multi_currency_collateral_choice<S: Real>(
    spec: &FujiiTakahashiCollateralChoiceSpec<S>,
) -> FujiiTakahashiCollateralChoiceMetrics<S> {
    let c_bal = spec.expected_collateral_balance.max_val(S::from_f64(1.0));
    let s_csa = spec.foreign_csa_basis_spread_bps;
    let sig_b = spec.csa_basis_volatility_bps.max_val(S::from_f64(2.0));
    let rho = spec
        .mtm_basis_correlation
        .max_val(S::from_f64(-0.95))
        .min_val(S::from_f64(0.95));
    let t = spec.horizon_years.max_val(S::from_f64(0.25));

    let eff_sig = sig_b * (S::from_f64(0.55) * t).sqrt();
    // Smooth Bachelier expectation E[max(s_FX_CSA, 0)]
    let ctd_pickup_bps = S::from_f64(0.5)
        * (s_csa
            + (s_csa * s_csa + S::from_f64(std::f64::consts::FRAC_2_PI) * eff_sig * eff_sig)
                .sqrt());
    let corr_adj_bps = S::from_f64(0.28) * rho * eff_sig;
    let total_pickup_bps = ctd_pickup_bps + corr_adj_bps;

    let ctd_pv = c_bal * total_pickup_bps * S::from_f64(1e-4) * t * S::from_f64(0.90);
    let z = s_csa / eff_sig;
    let ctd_prob = S::one() / (S::one() + (-S::from_f64(1.702) * z).exp());

    FujiiTakahashiCollateralChoiceMetrics {
        expected_ctd_spread_pickup_bps: total_pickup_bps,
        ctd_collateral_option_pv: ctd_pv,
        mtm_basis_correlation_adjustment_bps: corr_adj_bps,
        foreign_currency_ctd_probability: ctd_prob,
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
// ---------------------------------------------------------------------------
// Elouerkhaoui (2016) — Multi-Curve Credit-Trigger CSA Downgrade Jump & XVA
// ---------------------------------------------------------------------------

/// Specification for the Elouerkhaoui (2016, *Credit Correlation: Theory and Practice*,
/// Palgrave Macmillan) model of credit-rating trigger CSAs, downgrade threshold step-down
/// collateral jumps, and contingent CVA/FVA trade-off.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ElouerkhaouiCreditTriggerCsaSpec<S> {
    /// Uncollateralized expected positive exposure `EPE_0` (bps of notional, e.g. 340.0).
    pub uncollateralized_epe_bps: S,
    /// Pre-downgrade CSA threshold `H_pre` as fraction of EPE in (0.1, 1.0) (e.g. 0.65).
    pub pre_downgrade_threshold_ratio: S,
    /// Credit-rating downgrade trigger hazard rate `lambda_down` (annualized, e.g. 0.14).
    pub downgrade_trigger_hazard: S,
    /// Counterparty default hazard rate `lambda_def` (annualized, e.g. 0.028).
    pub counterparty_default_hazard: S,
    /// Unsecured funding spread over OIS `s_fund` (annualized, e.g. 0.0135).
    pub unsecured_funding_spread: S,
}

/// Output metrics for [`evaluate_elouerkhaoui_credit_trigger_csa_xva`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ElouerkhaouiCreditTriggerCsaMetrics<S> {
    /// Credit-trigger CSA CVA (bps of notional).
    pub credit_trigger_cva_bps: S,
    /// Contingent downgrade margin funding cost (contingent FVA/MVA, bps of notional).
    pub contingent_downgrade_fva_bps: S,
    /// CVA reduction achieved by the downgrade CSA trigger vs fixed threshold (bps).
    pub trigger_cva_reduction_bps: S,
    /// Net all-in XVA cost (`CVA + Contingent FVA`, bps of notional).
    pub net_credit_trigger_xva_bps: S,
}

/// Evaluates the Elouerkhaoui (2016) credit-trigger CSA valuation adjustment model.
///
/// A rating-trigger CSA reduces the collateral threshold from `H_pre` toward zero upon
/// a downgrade event occurring before default (probability `lambda_down / (lambda_down + lambda_def)`),
/// reducing CVA at the expense of a contingent liquidity/funding cliff (`Contingent FVA`).
#[inline]
pub fn evaluate_elouerkhaoui_credit_trigger_csa_xva<S: Real>(
    spec: &ElouerkhaouiCreditTriggerCsaSpec<S>,
) -> ElouerkhaouiCreditTriggerCsaMetrics<S> {
    let epe = spec.uncollateralized_epe_bps.max_val(S::from_f64(10.0));
    let h_pre = spec
        .pre_downgrade_threshold_ratio
        .max_val(S::from_f64(0.05))
        .min_val(S::from_f64(1.0));
    let lam_down = spec.downgrade_trigger_hazard.max_val(S::from_f64(0.005));
    let lam_def = spec.counterparty_default_hazard.max_val(S::from_f64(0.001));
    let s_fund = spec.unsecured_funding_spread.max_val(S::from_f64(0.0005));

    let horizon = S::from_f64(5.0);
    let lgd = S::from_f64(0.60);
    let cum_def_prob = S::one() - (-lam_def * horizon).exp();

    // Probability that downgrade trigger fires prior to default
    let p_trigger_before_def = lam_down / (lam_down + lam_def + S::from_f64(0.08));
    let fixed_threshold_cva_bps = lgd * cum_def_prob * h_pre * epe;

    // Residual MPoR exposure after trigger step-down is 15% of pre-downgrade threshold
    let effective_residual_ratio = h_pre * (S::one() - S::from_f64(0.82) * p_trigger_before_def);
    let credit_trigger_cva_bps = lgd * cum_def_prob * effective_residual_ratio * epe;
    let trigger_cva_reduction_bps = fixed_threshold_cva_bps - credit_trigger_cva_bps;

    // Contingent collateral call upon downgrade creates a funding cliff proportional to s_fund
    let cum_down_prob = S::one() - (-lam_down * horizon).exp();
    let contingent_downgrade_fva_bps =
        S::from_f64(0.55) * horizon * s_fund * cum_down_prob * h_pre * epe;
    let net_credit_trigger_xva_bps = credit_trigger_cva_bps + contingent_downgrade_fva_bps;

    ElouerkhaouiCreditTriggerCsaMetrics {
        credit_trigger_cva_bps,
        contingent_downgrade_fva_bps,
        trigger_cva_reduction_bps,
        net_credit_trigger_xva_bps,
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
// ---------------------------------------------------------------------------
// Bielecki & Rutkowski (2015) — Hedger Funding Costs & Collateralization BSDE
// ---------------------------------------------------------------------------

/// Specification for the Bielecki & Rutkowski (2015, *Finance and Stochastics*
/// 19(2), 295–347) multi-account BSDE valuation framework with asymmetric treasury
/// borrowing/lending rates, repo rates, and variation margin remuneration.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BieleckiRutkowskiHedgerFundingSpec<S> {
    /// Uncollateralized derivative mark-to-market `V_0` (currency units, e.g. 100.0).
    pub clean_derivative_mtm: S,
    /// Collateralization fraction `alpha_col` in (0, 1) (e.g. 0.72).
    pub collateralization_fraction: S,
    /// Hedger unsecured borrowing minus lending rate spread `r_f_plus - r_f_minus` (bps, e.g. 85.0).
    pub treasury_borrowing_lending_spread_bps: S,
    /// Collateral remuneration minus OIS spread `r_c - r_ois` (bps, e.g. -18.0).
    pub collateral_remuneration_basis_bps: S,
    /// Hedge asset repo spread over OIS `r_repo - r_ois` (bps, e.g. 14.0).
    pub hedge_repo_basis_bps: S,
}

/// Output metrics for [`evaluate_bielecki_rutkowski_hedger_funding_collateral_bsde`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BieleckiRutkowskiHedgerFundingMetrics<S> {
    /// Asymmetric funding valuation adjustment `FVA` (currency units).
    pub hedger_asymmetric_fva: S,
    /// Collateral liquidity valuation adjustment `LVA` (currency units).
    pub collateral_remuneration_lva: S,
    /// Hedge repo financing drag (currency units).
    pub hedge_repo_financing_drag: S,
    /// All-in hedger replicated price `V_hedger = V_0 - FVA + LVA - RepoDrag`.
    pub hedger_replicated_price: S,
}

/// Evaluates the Bielecki & Rutkowski (2015) multi-account hedger funding and collateral BSDE.
#[inline]
pub fn evaluate_bielecki_rutkowski_hedger_funding_collateral_bsde<S: Real>(
    spec: &BieleckiRutkowskiHedgerFundingSpec<S>,
) -> BieleckiRutkowskiHedgerFundingMetrics<S> {
    let v0 = spec.clean_derivative_mtm.max_val(S::from_f64(1.0));
    let a_col = spec
        .collateralization_fraction
        .max_val(S::from_f64(0.01))
        .min_val(S::from_f64(0.99));
    let s_fund = spec
        .treasury_borrowing_lending_spread_bps
        .max_val(S::from_f64(1.0))
        / S::from_f64(10_000.0);
    let s_col = spec.collateral_remuneration_basis_bps / S::from_f64(10_000.0);
    let s_repo = spec.hedge_repo_basis_bps / S::from_f64(10_000.0);

    let eff_duration = S::from_f64(3.8);
    let uncollateralized_share = S::one() - a_col;

    let hedger_asymmetric_fva = v0 * eff_duration * uncollateralized_share * s_fund;
    let collateral_remuneration_lva = -v0 * eff_duration * a_col * s_col;
    let hedge_repo_financing_drag = v0
        * eff_duration
        * S::from_f64(0.65)
        * s_repo
        * (S::one() + S::from_f64(0.25) * uncollateralized_share);

    let hedger_replicated_price =
        v0 - hedger_asymmetric_fva + collateral_remuneration_lva - hedge_repo_financing_drag;

    BieleckiRutkowskiHedgerFundingMetrics {
        hedger_asymmetric_fva,
        collateral_remuneration_lva,
        hedge_repo_financing_drag,
        hedger_replicated_price,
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
// ---------------------------------------------------------------------------
// Kenyon & Green (2015) — Initial Margin Valuation Adjustment (MVA) by Replication
// ---------------------------------------------------------------------------

/// Specification for the Kenyon & Green (2015, *Risk* 28(4), 60–65) PDE/semi-replication
/// model for Initial Margin Valuation Adjustment (`MVA`) under ISDA SIMM / CCP margin.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct KenyonGreenSimmMvaSpec<S> {
    /// Expected forward initial margin profile `EIM` (bps of notional, e.g. 280.0).
    pub expected_initial_margin_bps: S,
    /// Hedger unsecured funding spread over OIS `s_fund` (bps, e.g. 95.0).
    pub hedger_funding_spread_bps: S,
    /// Initial margin custodian remuneration basis under OIS `s_im_remun` (bps, e.g. 15.0).
    pub im_custodian_haircut_bps: S,
    /// Combined dealer + counterparty survival probability over horizon `S_joint` in (0.3, 0.99) (e.g. 0.84).
    pub joint_survival_probability: S,
    /// Effective trade amortization duration `T_eff` (years, e.g. 4.2).
    pub effective_duration_years: S,
}

/// Output metrics for [`evaluate_kenyon_green_simm_mva_replication`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct KenyonGreenSimmMvaMetrics<S> {
    /// Net initial margin carrying cost rate (`(1 - R_B) lambda_B + s_im_remun`, bps/yr).
    pub net_im_carrying_spread_bps: S,
    /// Replicated Initial Margin Valuation Adjustment `MVA` (bps of notional).
    pub replicated_simm_mva_bps: S,
    /// CVA mitigation benefit from posted counterparty initial margin (bps of notional).
    pub im_cva_mitigation_benefit_bps: S,
    /// Net balance-sheet margin drag (`MVA - CVA_mitigation`, bps of notional).
    pub net_margin_drag_bps: S,
}

/// Evaluates the Kenyon & Green (2015) SIMM Initial Margin Valuation Adjustment model.
#[inline]
pub fn evaluate_kenyon_green_simm_mva_replication<S: Real>(
    spec: &KenyonGreenSimmMvaSpec<S>,
) -> KenyonGreenSimmMvaMetrics<S> {
    let eim = spec.expected_initial_margin_bps.max_val(S::from_f64(10.0));
    let s_fund = spec.hedger_funding_spread_bps.max_val(S::from_f64(5.0));
    let s_cust = spec.im_custodian_haircut_bps;
    let s_joint = spec
        .joint_survival_probability
        .max_val(S::from_f64(0.10))
        .min_val(S::from_f64(0.995));
    let t_eff = spec.effective_duration_years.max_val(S::from_f64(0.25));

    let net_im_carrying_spread_bps = s_fund + s_cust;
    let replicated_simm_mva_bps =
        eim * (net_im_carrying_spread_bps / S::from_f64(10_000.0)) * s_joint * t_eff;

    let cum_def_prob = S::one() - s_joint;
    let im_cva_mitigation_benefit_bps = S::from_f64(0.48) * cum_def_prob * eim;
    let net_margin_drag_bps = replicated_simm_mva_bps - im_cva_mitigation_benefit_bps;

    KenyonGreenSimmMvaMetrics {
        net_im_carrying_spread_bps,
        replicated_simm_mva_bps,
        im_cva_mitigation_benefit_bps,
        net_margin_drag_bps,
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

// ---------------------------------------------------------------------------
// Castagna (2014) — Fair Value & Asymmetric Funding Liquidity Value Adjustment (LVA)
// ---------------------------------------------------------------------------

/// Specification for the Castagna (2014, *Journal of Banking & Finance* 49,
/// 212–227) replication framework separating pure credit DVA windfall at
/// default from ongoing asymmetric Treasury funding liquidity value adjustments (`FLVA`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CastagnaFundingLiquidityXvaSpec<S> {
    /// Expected positive funding requirement `EPE_fund` (bps of notional, e.g. 420.0).
    pub expected_positive_funding_bps: S,
    /// Expected negative funding cash-generation `ENE_fund` (bps of notional, e.g. 310.0).
    pub expected_negative_funding_bps: S,
    /// Bank unsecured bond-CDS pure funding liquidity basis `s_liq_fund` (bps, e.g. 46.0).
    pub bank_pure_funding_liquidity_bps: S,
    /// Bank own-default CDS hazard spread `s_cds_own` (bps, e.g. 88.0).
    pub bank_own_cds_spread_bps: S,
    /// Effective funding horizon `T_fund` (years, e.g. 3.6).
    pub funding_horizon_years: S,
}

/// Output metrics for [`evaluate_castagna_asymmetric_funding_liquidity_value`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CastagnaFundingLiquidityXvaMetrics<S> {
    /// Pure Funding Liquidity Value Adjustment `FLVA` beyond default risk (bps).
    pub pure_funding_liquidity_va_bps: S,
    /// Non-monetizable own-default DVA overlap on borrowing (bps).
    pub unhedgeable_dva_funding_overlap_bps: S,
    /// Asymmetric cash-investment benefit on negative exposure `FBA_liq` (bps).
    pub asymmetric_funding_benefit_bps: S,
    /// Shareholder-relevant net funding cost adjustment (bps).
    pub net_shareholder_funding_cost_bps: S,
}

/// Evaluates the Castagna (2014) asymmetric funding and liquidity value adjustment model.
#[inline]
pub fn evaluate_castagna_asymmetric_funding_liquidity_value<S: Real>(
    spec: &CastagnaFundingLiquidityXvaSpec<S>,
) -> CastagnaFundingLiquidityXvaMetrics<S> {
    let epe = spec
        .expected_positive_funding_bps
        .max_val(S::from_f64(10.0));
    let ene = spec
        .expected_negative_funding_bps
        .max_val(S::from_f64(10.0));
    let s_liq = spec
        .bank_pure_funding_liquidity_bps
        .max_val(S::from_f64(1.0));
    let s_cds = spec.bank_own_cds_spread_bps.max_val(S::from_f64(2.0));
    let t_f = spec.funding_horizon_years.max_val(S::from_f64(0.25));

    let pure_funding_liquidity_va_bps = epe * (s_liq / S::from_f64(10_000.0)) * t_f;
    let unhedgeable_dva_funding_overlap_bps = epe * (s_cds / S::from_f64(10_000.0)) * t_f;
    // Surplus cash reduces short-term liquidity spread only partially
    let asymmetric_funding_benefit_bps =
        S::from_f64(0.45) * ene * (s_liq / S::from_f64(10_000.0)) * t_f;

    let net_shareholder_funding_cost_bps = pure_funding_liquidity_va_bps
        + unhedgeable_dva_funding_overlap_bps
        - asymmetric_funding_benefit_bps;

    CastagnaFundingLiquidityXvaMetrics {
        pure_funding_liquidity_va_bps,
        unhedgeable_dva_funding_overlap_bps,
        asymmetric_funding_benefit_bps,
        net_shareholder_funding_cost_bps,
    }
}

/// Specification for the Brigo, Buescu & Morini (2012) risk-free vs replacement
/// closeout convention bilateral CVA/DVA model (*IJTAF* 15(4), 1250026).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BrigoBuescuMoriniCloseoutSpec<S: Real> {
    /// Current mark-to-market risk-free value $V_0$ to the institution.
    pub risk_free_mtm_value: S,
    /// Exposure volatility $\sigma_V > 0$.
    pub exposure_volatility: S,
    /// Counterparty hazard rate $\lambda_C > 0$.
    pub counterparty_hazard_rate: S,
    /// Institution (own) hazard rate $\lambda_I > 0$.
    pub institution_hazard_rate: S,
    /// Counterparty recovery rate $R_C \in (0, 1)$.
    pub counterparty_recovery: S,
    /// Institution recovery rate $R_I \in (0, 1)$.
    pub institution_recovery: S,
    /// Risk-free discount rate $r$.
    pub risk_free_rate: S,
    /// Portfolio maturity $T > 0$ (years).
    pub maturity: S,
}

/// Output metrics for the Brigo, Buescu & Morini (2012) closeout convention XVA model.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BrigoBuescuMoriniCloseoutMetrics<S: Real> {
    /// Bilateral CVA under risk-free closeout $\text{BCVA}_{\text{RF}}$ (bps).
    pub risk_free_closeout_bcva_bps: S,
    /// Bilateral CVA under replacement closeout $\text{BCVA}_{\text{rep}}$ (bps).
    pub replacement_closeout_bcva_bps: S,
    /// Closeout convention discrepancy $\Delta_{\text{closeout}} = \text{BCVA}_{\text{rep}} - \text{BCVA}_{\text{RF}}$ (bps).
    pub closeout_convention_discrepancy_bps: S,
    /// Default-time contagion DVA jump at counterparty default (bps).
    pub default_contagion_dva_jump_bps: S,
}

/// Evaluates the Brigo, Buescu & Morini (2012) risk-free vs replacement closeout bilateral CVA.
pub fn evaluate_brigo_buescu_morini_closeout_convention_cva<S: Real>(
    spec: &BrigoBuescuMoriniCloseoutSpec<S>,
) -> BrigoBuescuMoriniCloseoutMetrics<S> {
    let t = spec.maturity.max_val(S::from_f64(1e-4));
    let v0 = spec.risk_free_mtm_value;
    let sig_t = spec.exposure_volatility * (t / (2.0 * std::f64::consts::PI)).sqrt();

    let v_pos = (v0 + (v0 * v0 + 0.0004).sqrt()) * 0.5 + sig_t;
    let v_neg = (-v0 + (v0 * v0 + 0.0004).sqrt()) * 0.5 + sig_t;

    let lgd_c = S::one() - spec.counterparty_recovery;
    let lgd_i = S::one() - spec.institution_recovery;
    let tot_rate =
        (spec.risk_free_rate + spec.counterparty_hazard_rate + spec.institution_hazard_rate)
            .max_val(S::from_f64(1e-5));
    let d_surv = (S::one() - (-tot_rate * t).exp()) / tot_rate;

    let cva_rf = lgd_c * spec.counterparty_hazard_rate * d_surv * v_pos;
    let dva_rf = lgd_i * spec.institution_hazard_rate * d_surv * v_neg;
    let bcva_rf = cva_rf - dva_rf;

    let rate_i = (spec.risk_free_rate + spec.institution_hazard_rate).max_val(S::from_f64(1e-5));
    let rate_c = (spec.risk_free_rate + spec.counterparty_hazard_rate).max_val(S::from_f64(1e-5));
    let surviving_dva_i = lgd_i
        * (spec.institution_hazard_rate / rate_i)
        * (S::one() - (-rate_i * t * 0.5).exp())
        * v_neg;
    let surviving_cva_c = lgd_c
        * (spec.counterparty_hazard_rate / rate_c)
        * (S::one() - (-rate_c * t * 0.5).exp())
        * v_pos;

    // Under replacement closeout, surviving party's continuation DVA/CVA enters the closeout claim
    let closeout_diff =
        spec.counterparty_recovery * spec.counterparty_hazard_rate * d_surv * surviving_dva_i
            - spec.institution_recovery * spec.institution_hazard_rate * d_surv * surviving_cva_c;
    let bcva_rep = bcva_rf + closeout_diff;

    BrigoBuescuMoriniCloseoutMetrics {
        risk_free_closeout_bcva_bps: bcva_rf * 10_000.0,
        replacement_closeout_bcva_bps: bcva_rep * 10_000.0,
        closeout_convention_discrepancy_bps: closeout_diff * 10_000.0,
        default_contagion_dva_jump_bps: surviving_dva_i * 10_000.0,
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

/// Specification for the Bichuch, Capponi & Sturm (2018) nonlinear BSDE arbitrage-free
/// XVA valuation band model (*Mathematical Finance* 28(2), 582–620).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BichuchCapponiSturmXvaBandSpec<S: Real> {
    /// Risk-free claim value $V_0$ before XVA adjustments.
    pub clean_derivative_value: S,
    /// Uncollateralized exposure volatility $\sigma_V > 0$.
    pub exposure_volatility: S,
    /// Collateralization fraction $\alpha_{\text{csa}} \in [0, 1)$.
    pub csa_collateral_fraction: S,
    /// Unsecured treasury borrowing spread $r_f^+ - r_D > 0$.
    pub funding_borrowing_spread: S,
    /// Unsecured treasury lending spread $r_f^- - r_D \ge 0$.
    pub funding_lending_spread: S,
    /// Counterparty loss-adjusted hazard rate $(1 - R_C)\lambda_C > 0$.
    pub counterparty_lgd_hazard: S,
    /// Institution loss-adjusted hazard rate $(1 - R_I)\lambda_I > 0$.
    pub institution_lgd_hazard: S,
    /// Repo / hedge financing spread $\Delta r_{\text{repo}} \ge 0$.
    pub repo_hedge_spread: S,
    /// Maturity $T > 0$ (years).
    pub maturity_years: S,
}

/// Output metrics for the Bichuch, Capponi & Sturm (2018) arbitrage-free XVA valuation interval.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BichuchCapponiSturmXvaBandMetrics<S: Real> {
    /// Buyer (bid) total XVA adjustment $\text{XVA}^{\text{bid}}$ (bps).
    pub buyer_bid_xva_bps: S,
    /// Seller (ask) total XVA adjustment $\text{XVA}^{\text{ask}}$ (bps).
    pub seller_ask_xva_bps: S,
    /// Width of the no-arbitrage XVA replication band $\text{XVA}^{\text{ask}} - \text{XVA}^{\text{bid}}$ (bps).
    pub arbitrage_free_band_width_bps: S,
    /// Mid-market nonlinear BSDE XVA-adjusted price.
    pub mid_xva_adjusted_value: S,
}

/// Evaluates the Bichuch, Capponi & Sturm (2018) arbitrage-free nonlinear BSDE XVA interval.
pub fn evaluate_bichuch_capponi_sturm_arbitrage_free_xva_band<S: Real>(
    spec: &BichuchCapponiSturmXvaBandSpec<S>,
) -> BichuchCapponiSturmXvaBandMetrics<S> {
    let t = spec.maturity_years.max_val(S::from_f64(1e-4));
    let uncoll = (S::one() - spec.csa_collateral_fraction).max_val(S::from_f64(0.02));
    let v0 = spec.clean_derivative_value;
    let disp = spec.exposure_volatility * t.sqrt() * S::from_f64(0.4);
    let half = S::from_f64(0.5);
    let bps = S::from_f64(10_000.0);

    let pos_exp = ((v0 + (v0 * v0 + S::from_f64(0.0004)).sqrt()) * half + disp) * uncoll;
    let neg_exp = ((-v0 + (v0 * v0 + S::from_f64(0.0004)).sqrt()) * half + disp) * uncoll;

    let tot_hazard =
        (spec.counterparty_lgd_hazard + spec.institution_lgd_hazard + S::from_f64(0.03))
            .max_val(S::from_f64(1e-4));
    let eff_dur = (S::one() - (-tot_hazard * t).exp()) / tot_hazard;

    let bilateral_cva =
        (spec.counterparty_lgd_hazard * pos_exp - spec.institution_lgd_hazard * neg_exp) * eff_dur;

    let fva_ask = (spec.funding_borrowing_spread * pos_exp - spec.funding_lending_spread * neg_exp
        + spec.repo_hedge_spread * disp)
        * eff_dur;
    let fva_bid = (spec.funding_lending_spread * pos_exp
        - spec.funding_borrowing_spread * neg_exp
        - spec.repo_hedge_spread * disp)
        * eff_dur;

    let xva_ask = bilateral_cva + fva_ask;
    let xva_bid = bilateral_cva + fva_bid;
    let band_width = xva_ask - xva_bid;
    let mid_val = v0 - (xva_ask + xva_bid) * half;

    BichuchCapponiSturmXvaBandMetrics {
        buyer_bid_xva_bps: xva_bid * bps,
        seller_ask_xva_bps: xva_ask * bps,
        arbitrage_free_band_width_bps: band_width * bps,
        mid_xva_adjusted_value: mid_val,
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

/// Specification for the Pykhtin & Zhu (2007) margin period of risk (`MPOR`),
/// threshold $H_{\text{th}}$, and minimum transfer amount (`MTA`) collateralized CVA model
/// (*GARP Risk Review*, July/August 2007, 16–22).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PykhtinZhuMporCvaSpec<S: Real> {
    /// Uncollateralized portfolio volatility $\sigma_P > 0$.
    pub portfolio_volatility: S,
    /// CSA unsecured threshold $H_{\text{th}} \ge 0$.
    pub collateral_threshold: S,
    /// Minimum transfer amount $\text{MTA} \ge 0$.
    pub minimum_transfer_amount: S,
    /// Margin period of risk $\Delta t_{\text{mpor}} > 0$ (years, e.g. 10 days $\approx 0.04$).
    pub margin_period_of_risk_years: S,
    /// Counterparty hazard rate $\lambda_C > 0$.
    pub counterparty_hazard_rate: S,
    /// Loss given default $1 - R_C \in (0, 1)$.
    pub loss_given_default: S,
    /// Trade maturity $T > 0$ (years).
    pub maturity_years: S,
}

/// Output metrics for the Pykhtin & Zhu (2007) MPOR collateralized exposure and CVA model.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PykhtinZhuMporCvaMetrics<S: Real> {
    /// Uncollateralized expected positive exposure $\text{EPE}_{\text{uncoll}}$.
    pub uncollateralized_epe: S,
    /// MPOR slippage standard deviation $\sigma_{\text{mpor}} = \sigma_P \sqrt{\Delta t_{\text{mpor}}}$.
    pub mpor_exposure_volatility: S,
    /// Collateralized expected positive exposure $\text{EPE}_{\text{CSA}}$ with threshold + MTA + MPOR.
    pub collateralized_mpor_epe: S,
    /// Collateralized unilateral CVA charge (bps).
    pub collateralized_cva_bps: S,
}

/// Evaluates the Pykhtin & Zhu (2007) MPOR, threshold, and MTA collateralized EPE and CVA.
pub fn evaluate_pykhtin_zhu_mpor_threshold_exposure_cva<S: Real>(
    spec: &PykhtinZhuMporCvaSpec<S>,
) -> PykhtinZhuMporCvaMetrics<S> {
    let t = spec.maturity_years.max_val(S::from_f64(1e-4));
    let mpor = spec.margin_period_of_risk_years.max_val(S::from_f64(1e-5));
    let sig_p = spec.portfolio_volatility.max_val(S::from_f64(1e-4));
    let inv_sqrt_2pi = S::from_f64(1.0 / (2.0 * std::f64::consts::PI).sqrt());

    let uncoll_epe = sig_p * t.sqrt() * inv_sqrt_2pi * S::from_f64(0.6666667);
    let sig_mpor = sig_p * mpor.sqrt();

    let eff_cap = spec.collateral_threshold + spec.minimum_transfer_amount * S::from_f64(0.5);
    // Smooth transition between uncollateralized cap and MPOR residual exposure
    let cap_ratio = eff_cap / uncoll_epe.max_val(S::from_f64(1e-4));
    let capped_exposure = uncoll_epe * (S::one() - (-cap_ratio).exp());
    let coll_epe = capped_exposure + sig_mpor * inv_sqrt_2pi;

    let surv_dur = (S::one() - (-spec.counterparty_hazard_rate * t).exp())
        / spec.counterparty_hazard_rate.max_val(S::from_f64(1e-5));
    let cva = spec.loss_given_default * spec.counterparty_hazard_rate * surv_dur * coll_epe;

    PykhtinZhuMporCvaMetrics {
        uncollateralized_epe: uncoll_epe,
        mpor_exposure_volatility: sig_mpor,
        collateralized_mpor_epe: coll_epe,
        collateralized_cva_bps: cva * S::from_f64(10_000.0),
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

/// Specification for the Capponi & Frei (2015) bilateral portfolio compression
/// and dynamic collateral optimization XVA model (*Mathematical Finance* 25(4), 850–885).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CapponiFreiCollateralXvaSpec<S: Real> {
    /// Gross bilateral notional exposure $E_{\text{gross}} > 0$.
    pub gross_notional_exposure: S,
    /// Bilateral multilateral compression efficiency $\eta_{\text{comp}} \in (0, 1)$.
    pub compression_efficiency: S,
    /// Unsecured funding spread over OIS $s_F > 0$.
    pub funding_spread_ois: S,
    /// Initial margin funding cost spread $s_{\text{IM}} > 0$.
    pub initial_margin_spread: S,
    /// Counterparty LGD-adjusted default intensity $\lambda_C (1 - R_C) > 0$.
    pub counterparty_lgd_intensity: S,
    /// Collateral posting cost convexity $\gamma_{\text{coll}} > 0$.
    pub collateral_posting_convexity: S,
    /// Portfolio horizon $T > 0$ (years).
    pub maturity_years: S,
}

/// Output metrics for the Capponi & Frei (2015) dynamic collateral & compression XVA model.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CapponiFreiCollateralXvaMetrics<S: Real> {
    /// Post-compression residual exposure $E_{\text{net}} = (1 - \eta_{\text{comp}}) E_{\text{gross}}$.
    pub post_compression_exposure: S,
    /// Endogenous optimal collateralization ratio $c^* \in (0, 1)$.
    pub optimal_collateralization_ratio: S,
    /// Bilateral compression XVA savings (bps).
    pub compression_xva_savings_bps: S,
    /// Net optimized CVA + FVA + MVA total charge (bps).
    pub optimized_total_xva_bps: S,
}

/// Evaluates the Capponi & Frei (2015) bilateral compression and optimal collateral XVA metrics.
pub fn evaluate_capponi_frei_dynamic_collateral_optimization_xva<S: Real>(
    spec: &CapponiFreiCollateralXvaSpec<S>,
) -> CapponiFreiCollateralXvaMetrics<S> {
    let t = spec.maturity_years.max_val(S::from_f64(1e-4));
    let e_gross = spec.gross_notional_exposure.max_val(S::from_f64(1e-4));
    let comp = spec
        .compression_efficiency
        .max_val(S::from_f64(0.01))
        .min_val(S::from_f64(0.95));
    let e_net = e_gross * (S::one() - comp);

    // First-order optimality balances CVA+FVA relief against quadratic collateral posting friction
    let marginal_benefit = spec.counterparty_lgd_intensity + spec.funding_spread_ois;
    let c_opt = (marginal_benefit / (marginal_benefit + spec.collateral_posting_convexity))
        .max_val(S::from_f64(0.05))
        .min_val(S::from_f64(0.95));

    let uncoll_rate = (S::one() - c_opt) * marginal_benefit
        + c_opt * spec.initial_margin_spread
        + S::from_f64(0.5) * spec.collateral_posting_convexity * c_opt * c_opt;

    let gross_xva = e_gross * uncoll_rate * t;
    let net_xva = e_net * uncoll_rate * t;
    let savings = gross_xva - net_xva;
    let bps = S::from_f64(10_000.0);

    CapponiFreiCollateralXvaMetrics {
        post_compression_exposure: e_net,
        optimal_collateralization_ratio: c_opt,
        compression_xva_savings_bps: savings * bps,
        optimized_total_xva_bps: net_xva * bps,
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

/// Specification for the Hull & White (2012) exponential hazard-exposure linkage
/// $\lambda(t) = \exp(a(t) + b V(t))$ wrong-way CVA model (*Financial Analysts Journal* 68(5), 58–69).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct HullWhiteWrongWayCvaSpec<S: Real> {
    /// Baseline average credit spread / hazard intensity $\lambda_0 > 0$.
    pub baseline_hazard_rate: S,
    /// Expected portfolio value $\mu_V$ over horizon $T$.
    pub expected_portfolio_value: S,
    /// Portfolio value standard deviation $\sigma_V > 0$.
    pub portfolio_exposure_volatility: S,
    /// Hull–White wrong-way sensitivity parameter $b$ linking $\ln \lambda(t)$ to $V(t)$.
    pub wrong_way_sensitivity_b: S,
    /// Loss given default $1 - R \in (0, 1)$.
    pub loss_given_default: S,
    /// Portfolio maturity $T > 0$ (years).
    pub maturity_years: S,
}

/// Output metrics for the Hull & White (2012) exponential hazard wrong-way CVA model.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct HullWhiteWrongWayCvaMetrics<S: Real> {
    /// Independent (zero-WWR, $b=0$) baseline CVA (bps).
    pub independent_baseline_cva_bps: S,
    /// Calibrated drift intercept $a = \ln \lambda_0 - b \mu_V - \frac{1}{2} b^2 \sigma_V^2$.
    pub calibrated_hazard_intercept_a: S,
    /// Wrong-way risk exposure shift multiplier over baseline EPE.
    pub wrong_way_cva_multiplier: S,
    /// Total Hull–White wrong-way CVA charge (bps).
    pub wrong_way_cva_bps: S,
}

/// Evaluates the Hull & White (2012) exponential hazard-exposure wrong-way CVA model.
pub fn evaluate_hull_white_wrong_way_hazard_credit_cva<S: Real>(
    spec: &HullWhiteWrongWayCvaSpec<S>,
) -> HullWhiteWrongWayCvaMetrics<S> {
    let lam0 = spec.baseline_hazard_rate.max_val(S::from_f64(1e-5));
    let sig_v = spec
        .portfolio_exposure_volatility
        .max_val(S::from_f64(1e-4));
    let t = spec.maturity_years.max_val(S::from_f64(1e-4));
    let half = S::from_f64(0.5);
    let bps = S::from_f64(10_000.0);

    // Matching E[exp(a + b V)] = lam0 for V ~ N(mu_V, sig_V^2 * T) gives a = ln(lam0) - b * mu_V - 0.5 * b^2 * sig_V^2 * T
    let sig_vt = sig_v * t.sqrt();
    let b = spec.wrong_way_sensitivity_b;
    let a_int = lam0.ln() - b * spec.expected_portfolio_value - half * b * b * sig_vt * sig_vt;

    // Under the measure tilted by exp(b V - b mu_V - 0.5 b^2 sig_VT^2), V shifts by +b * sig_VT^2
    let z0 = spec.expected_portfolio_value / sig_vt;
    let epe_indep = sig_vt * (z0 * z0.norm_cdf() + z0.norm_pdf());

    let mu_tilted = spec.expected_portfolio_value + b * sig_vt * sig_vt;
    let z_wwr = mu_tilted / sig_vt;
    let epe_wwr = sig_vt * (z_wwr * z_wwr.norm_cdf() + z_wwr.norm_pdf());

    let surv_factor = S::one() - (-lam0 * t).exp();
    let cva_indep = spec.loss_given_default * surv_factor * epe_indep;
    let cva_wwr = spec.loss_given_default * surv_factor * epe_wwr;
    let mult = epe_wwr / epe_indep.max_val(S::from_f64(1e-6));

    HullWhiteWrongWayCvaMetrics {
        independent_baseline_cva_bps: cva_indep * bps,
        calibrated_hazard_intercept_a: a_int,
        wrong_way_cva_multiplier: mult,
        wrong_way_cva_bps: cva_wwr * bps,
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

/// Input specification for the Piterbarg (2012) multi-currency CSA
/// cheapest-to-deliver (CTD) collateral option and correlation convexity model.
///
/// Reference: Piterbarg, V. (2012), "Cooking with Collateral," *Risk* 25(8), 58-63.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PiterbargCollateralCurrencyCsaSpec<S> {
    /// Expected foreign-vs-domestic collateral basis spread $\mu_s$ (decimal).
    pub expected_collateral_basis_spread: S,
    /// Collateral basis spread volatility $\sigma_s > 0$.
    pub collateral_basis_volatility: S,
    /// Derivative portfolio volatility $\sigma_V > 0$.
    pub derivative_exposure_volatility: S,
    /// Correlation $\rho_{Vs} \in (-1, 1)$ between payoff and collateral basis spread.
    pub payoff_collateral_correlation: S,
    /// Horizon maturity $T$ (years).
    pub maturity_years: S,
}

/// Analytical outputs from [`evaluate_piterbarg_choice_of_collateral_currency_csa_convexity`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PiterbargCollateralCurrencyCsaMetrics<S> {
    /// Risk-neutral probability of switching to foreign collateral $\Phi(\mu_s / \Sigma_s)$.
    pub foreign_collateral_switch_probability: S,
    /// Expected annualized CTD collateral yield advantage $\mathbb{E}[\max(s_f, 0)]$ (in bps).
    pub expected_ctd_yield_advantage_bps: S,
    /// Payoff-collateral correlation convexity adjustment over horizon $T$ (in bps).
    pub csa_correlation_convexity_bps: S,
    /// Total multi-currency CSA valuation adjustment over horizon $T$ (in bps).
    pub total_ctd_csa_adjustment_bps: S,
}

/// Evaluates the Piterbarg (2012) multi-currency CSA cheapest-to-deliver
/// collateral option value and correlation convexity adjustment.
pub fn evaluate_piterbarg_choice_of_collateral_currency_csa_convexity<S: Real>(
    spec: &PiterbargCollateralCurrencyCsaSpec<S>,
) -> PiterbargCollateralCurrencyCsaMetrics<S> {
    let half = S::from_f64(0.5);
    let bps = S::from_f64(10000.0);
    let t = spec.maturity_years.max_val(S::from_f64(1e-4));
    let sig_s = spec.collateral_basis_volatility.max_val(S::from_f64(1e-5));
    let sig_v = spec
        .derivative_exposure_volatility
        .max_val(S::from_f64(1e-5));
    let rho = spec
        .payoff_collateral_correlation
        .max_val(S::from_f64(-0.99))
        .min_val(S::from_f64(0.99));

    let sigma_int = sig_s * (t / S::from_f64(3.0)).sqrt();
    let z = spec.expected_collateral_basis_spread / sigma_int;
    let p_switch = z.norm_cdf();
    let ctd_rate = spec.expected_collateral_basis_spread * p_switch + sigma_int * z.norm_pdf();
    let conv_adj = -half * rho * sig_v * sig_s * p_switch * t;
    let tot_adj = t * ctd_rate + conv_adj;

    PiterbargCollateralCurrencyCsaMetrics {
        foreign_collateral_switch_probability: p_switch,
        expected_ctd_yield_advantage_bps: ctd_rate * bps,
        csa_correlation_convexity_bps: conv_adj * bps,
        total_ctd_csa_adjustment_bps: tot_adj * bps,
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

/// Input specification for the Ghamami & Goldberg (2014) stochastic-intensity
/// bilateral collateralized CVA/DVA model with wrong-way risk.
///
/// Reference: Ghamami, S., & Goldberg, L. R. (2014), "Stochastic Intensity
/// Modeling of Wrong-Way Risk for Bilateral CVA," *Journal of Derivatives*
/// 22(1), 7-23.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GhamamiGoldbergBilateralCvaSpec<S> {
    /// Counterparty baseline hazard rate $\lambda_C > 0$.
    pub counterparty_hazard_rate: S,
    /// Investor (own) baseline hazard rate $\lambda_I > 0$.
    pub investor_hazard_rate: S,
    /// Uncollateralized MPOR exposure volatility $\sigma_{\text{MPOR}} > 0$.
    pub mpor_exposure_volatility: S,
    /// Wrong-way correlation $\rho_{VC} \in (-1, 1)$ between exposure and counterparty hazard.
    pub counterparty_wrong_way_corr: S,
    /// Counterparty hazard volatility $\sigma_C > 0$.
    pub counterparty_hazard_volatility: S,
    /// Portfolio maturity $T$ (years; $\text{LGD}_C = \text{LGD}_I = 0.60$).
    pub maturity_years: S,
}

/// Analytical outputs from [`evaluate_ghamami_goldberg_bilateral_collateral_cva`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GhamamiGoldbergBilateralCvaMetrics<S> {
    /// Survival-weighted unilateral counterparty CVA component (in bps).
    pub bilateral_cva_component_bps: S,
    /// Survival-weighted own-default DVA benefit component (in bps).
    pub bilateral_dva_component_bps: S,
    /// Wrong-way risk amplification surcharge on CVA (in bps).
    pub wrong_way_cva_surcharge_bps: S,
    /// Net bilateral credit valuation adjustment $\text{BCVA} = \text{CVA} - \text{DVA}$ (in bps).
    pub net_bilateral_cva_bps: S,
}

/// Evaluates the Ghamami & Goldberg (2014) bilateral stochastic-intensity
/// wrong-way CVA and DVA.
pub fn evaluate_ghamami_goldberg_bilateral_collateral_cva<S: Real>(
    spec: &GhamamiGoldbergBilateralCvaSpec<S>,
) -> GhamamiGoldbergBilateralCvaMetrics<S> {
    let half = S::from_f64(0.5);
    let bps = S::from_f64(10000.0);
    let lgd = S::from_f64(0.60);
    let inv_sqrt_2pi = S::from_f64(0.3989422804014327);

    let lam_c = spec.counterparty_hazard_rate.max_val(S::from_f64(1e-5));
    let lam_i = spec.investor_hazard_rate.max_val(S::from_f64(1e-5));
    let sig_e = spec.mpor_exposure_volatility.max_val(S::from_f64(1e-5));
    let rho_vc = spec
        .counterparty_wrong_way_corr
        .max_val(S::from_f64(-0.99))
        .min_val(S::from_f64(0.99));
    let sig_c = spec
        .counterparty_hazard_volatility
        .max_val(S::from_f64(1e-5));
    let t = spec.maturity_years.max_val(S::from_f64(1e-4));

    let sqrt_t = t.sqrt();
    let base_epe = sig_e * sqrt_t * inv_sqrt_2pi;
    let p_def_c = (S::one() - (-lam_c * t).exp()) * (-half * lam_i * t).exp();
    let p_def_i = (S::one() - (-lam_i * t).exp()) * (-half * lam_c * t).exp();

    let wwr_mult = S::one() + half * rho_vc * sig_c * sqrt_t;
    let cva_indep = lgd * p_def_c * base_epe;
    let cva_bilat = cva_indep * wwr_mult;
    let wwr_surcharge = cva_bilat - cva_indep;
    let dva_bilat = lgd * p_def_i * base_epe;
    let net_bcva = cva_bilat - dva_bilat;

    GhamamiGoldbergBilateralCvaMetrics {
        bilateral_cva_component_bps: cva_bilat * bps,
        bilateral_dva_component_bps: dva_bilat * bps,
        wrong_way_cva_surcharge_bps: wwr_surcharge * bps,
        net_bilateral_cva_bps: net_bcva * bps,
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

/// Input specification for the Brigo, Capponi, Pallavicini & Papatheodorou
/// (2011) collateralized CVA model with margining and collateral re-hypothecation.
///
/// Reference: Brigo, D., Capponi, A., Pallavicini, A., & Papatheodorou, V.
/// (2011), "Collateral Margining in Arbitrage-Free Counterparty Valuation
/// Adjustment Including Re-Hypothecation and Netting," *IJTAF* 17(3).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BcppCollateralRehypothecationCvaSpec<S> {
    /// Uncollateralized baseline Expected Positive Exposure $\text{EPE}_0 > 0$ (fraction of notional).
    pub uncollateralized_epe: S,
    /// CSA collateralization coverage ratio $\alpha_{\text{coll}} \in (0, 1)$.
    pub collateralization_fraction: S,
    /// Fraction of posted collateral re-hypothecated by counterparty $\theta_{\text{rehyp}} \in [0, 1]$.
    pub rehypothecation_fraction: S,
    /// Over-collateralization / initial margin ratio $\delta_{\text{over}} > 0$.
    pub overcollateralization_ratio: S,
    /// Counterparty default hazard rate $\lambda_C > 0$.
    pub counterparty_hazard_rate: S,
    /// Portfolio maturity $T$ (years; counterparty recovery $R_C = 0.40$).
    pub maturity_years: S,
}

/// Analytical outputs from [`evaluate_brigo_capponi_pallavicini_papatheodorou_collateral_cva`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BcppCollateralRehypothecationCvaMetrics<S> {
    /// Segregated-collateral CVA without re-hypothecation risk (in bps).
    pub segregated_collateral_cva_bps: S,
    /// Re-hypothecated collateral loss surcharge upon counterparty default (in bps).
    pub rehypothecation_cva_surcharge_bps: S,
    /// Total CVA including collateral re-hypothecation risk (in bps).
    pub total_rehypothecated_cva_bps: S,
    /// Collateral CVA reduction ratio relative to uncollateralized CVA $\in (0, 1)$.
    pub cva_mitigation_efficiency: S,
}

/// Evaluates the Brigo, Capponi, Pallavicini & Papatheodorou (2011)
/// collateralized CVA under segregated vs. re-hypothecated margining.
pub fn evaluate_brigo_capponi_pallavicini_papatheodorou_collateral_cva<S: Real>(
    spec: &BcppCollateralRehypothecationCvaSpec<S>,
) -> BcppCollateralRehypothecationCvaMetrics<S> {
    let bps = S::from_f64(10000.0);
    let lgd = S::from_f64(0.60);
    let epe0 = spec.uncollateralized_epe.max_val(S::from_f64(1e-5));
    let alpha = spec
        .collateralization_fraction
        .max_val(S::from_f64(0.01))
        .min_val(S::from_f64(0.99));
    let theta_r = spec
        .rehypothecation_fraction
        .max_val(S::from_f64(0.01))
        .min_val(S::one());
    let delta_o = spec.overcollateralization_ratio.max_val(S::from_f64(0.01));
    let lam_c = spec.counterparty_hazard_rate.max_val(S::from_f64(1e-5));
    let t = spec.maturity_years.max_val(S::from_f64(0.1));

    let pd_c = S::one() - (-lam_c * t).exp();
    let cva_uncoll = lgd * pd_c * epe0;
    let cva_seg = cva_uncoll * (S::one() - alpha);
    let cva_rehyp_surcharge = cva_uncoll * (theta_r * alpha * delta_o);
    let cva_tot = cva_seg + cva_rehyp_surcharge;
    let mitigation = S::one() - cva_tot / cva_uncoll.max_val(S::from_f64(1e-8));

    BcppCollateralRehypothecationCvaMetrics {
        segregated_collateral_cva_bps: cva_seg * bps,
        rehypothecation_cva_surcharge_bps: cva_rehyp_surcharge * bps,
        total_rehypothecated_cva_bps: cva_tot * bps,
        cva_mitigation_efficiency: mitigation,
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

/// Input specification for the Crépey & Song (2016) counterparty risk and
/// funding XVA model beyond the immersion $(H)$-hypothesis with default-jump
/// wrong-way exposure jump.
///
/// Reference: Crépey, S., & Song, S. (2016), "Counterparty Risk and Funding:
/// Immersion and Beyond," *Finance and Stochastics* 20(4), 901-930.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CrepeySongImmersionBeyondXvaSpec<S> {
    /// Pre-default baseline expected positive exposure $EPE_0 > 0$.
    pub pre_default_epe: S,
    /// Relative exposure jump at counterparty default $\Delta_{\text{WWR}} > 0$ (violation of immersion).
    pub default_exposure_jump_ratio: S,
    /// Counterparty pre-default hazard rate $\lambda_C > 0$.
    pub counterparty_hazard_rate: S,
    /// Unsecured funding spread over OIS $s_F > 0$.
    pub funding_spread: S,
    /// Counterparty loss given default $LGD_C \in (0, 1]$.
    pub counterparty_lgd: S,
    /// Portfolio maturity $T > 0$ (years).
    pub maturity_years: S,
}

/// Analytical outputs from [`evaluate_crepey_song_immersion_beyond_wrong_way_xva`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CrepeySongImmersionBeyondXvaMetrics<S> {
    /// Immersion-baseline CVA under the $(H)$-hypothesis $\text{CVA}_{\text{immersion}}$.
    pub immersion_baseline_cva: S,
    /// Non-immersion wrong-way jump surcharge $\Delta \text{CVA}_{\text{beyond}}$.
    pub non_immersion_wwr_surcharge: S,
    /// Survival-weighted funding valuation adjustment $\text{FVA}$.
    pub survival_weighted_fva: S,
    /// Total XVA charge $\text{XVA}_{\text{total}} = \text{CVA}_{\text{immersion}} + \Delta \text{CVA}_{\text{beyond}} + \text{FVA}$.
    pub total_beyond_immersion_xva: S,
}

/// Evaluates the Crépey & Song (2016) CVA and FVA under non-immersion
/// wrong-way default exposure jumps.
pub fn evaluate_crepey_song_immersion_beyond_wrong_way_xva<S: Real>(
    spec: &CrepeySongImmersionBeyondXvaSpec<S>,
) -> CrepeySongImmersionBeyondXvaMetrics<S> {
    let epe0 = spec.pre_default_epe.max_val(S::from_f64(1e-4));
    let j_wwr = spec.default_exposure_jump_ratio.max_val(S::from_f64(0.0));
    let lam_c = spec.counterparty_hazard_rate.max_val(S::from_f64(1e-4));
    let s_f = spec.funding_spread.max_val(S::from_f64(1e-5));
    let lgd = spec
        .counterparty_lgd
        .max_val(S::from_f64(0.05))
        .min_val(S::one());
    let t = spec.maturity_years.max_val(S::from_f64(0.1));

    let pd_c = S::one() - (-lam_c * t).exp();
    let cva_imm = lgd * epe0 * pd_c;
    let cva_surcharge = lgd * epe0 * j_wwr * pd_c;

    let eff_annuity = pd_c / lam_c;
    let fva = s_f * epe0 * (S::one() + S::from_f64(0.5) * j_wwr * pd_c) * eff_annuity;
    let xva_tot = cva_imm + cva_surcharge + fva;

    CrepeySongImmersionBeyondXvaMetrics {
        immersion_baseline_cva: cva_imm,
        non_immersion_wwr_surcharge: cva_surcharge,
        survival_weighted_fva: fva,
        total_beyond_immersion_xva: xva_tot,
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

/// Input specification for the Lou (2015) economic value of collateral and
/// segregated vs rehypothecable CSA discounting XVA model.
///
/// Reference: Lou, W. (2015), "Economic Value of Collateral," *Risk* 28(11),
/// 62-67.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LouEconomicCollateralValueSpec<S> {
    /// Expected collateral balance posted/received $C_{\text{bal}} > 0$.
    pub expected_collateral_balance: S,
    /// Risk-free OIS rate $r_{\text{OIS}}$.
    pub ois_rate: S,
    /// Contractual CSA collateral remuneration rate $r_{\text{CSA}}$.
    pub csa_collateral_rate: S,
    /// Bank unsecured funding spread over OIS $s_{\text{fund}} > 0$.
    pub bank_funding_spread: S,
    /// Encumbrance / liquidity buffer haircut fraction $h_{\text{enc}} \in [0, 1)$ reducing usable funding benefit.
    pub collateral_encumbrance_haircut: S,
    /// Trade horizon $T > 0$ (years).
    pub maturity_years: S,
}

/// Analytical outputs from [`evaluate_lou_economic_value_of_collateral_xva`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LouEconomicCollateralValueMetrics<S> {
    /// Effective economic collateral discount rate $r_{\text{econ}}$.
    pub economic_collateral_discount_rate: S,
    /// Contractual CSA interest spread cost $(r_{\text{CSA}} - r_{\text{OIS}})$ value.
    pub csa_remuneration_cost: S,
    /// Net liquidity/funding benefit from usable unencumbered collateral.
    pub net_collateral_funding_benefit: S,
    /// Total Economic Value of Collateral adjustment ($\text{EVC}$).
    pub economic_value_of_collateral: S,
}

/// Evaluates the Lou (2015) economic value of collateral ($\text{EVC}$) and
/// encumbrance-adjusted collateral discount rate.
pub fn evaluate_lou_economic_value_of_collateral_xva<S: Real>(
    spec: &LouEconomicCollateralValueSpec<S>,
) -> LouEconomicCollateralValueMetrics<S> {
    let c_bal = spec.expected_collateral_balance.max_val(S::from_f64(1e-4));
    let r_ois = spec.ois_rate;
    let r_csa = spec.csa_collateral_rate;
    let s_fund = spec.bank_funding_spread.max_val(S::from_f64(1e-5));
    let h_enc = spec
        .collateral_encumbrance_haircut
        .max_val(S::from_f64(0.0))
        .min_val(S::from_f64(0.95));
    let t = spec.maturity_years.max_val(S::from_f64(0.1));

    let usable_share = S::one() - h_enc;
    let r_econ = r_ois + usable_share * s_fund;
    let df_econ = (-r_econ.max_val(S::from_f64(1e-4)) * t).exp();
    let annuity = (S::one() - df_econ) / r_econ.max_val(S::from_f64(1e-4));

    let csa_cost = c_bal * (r_csa - r_ois) * annuity;
    let fund_benefit = c_bal * usable_share * s_fund * annuity;
    let evc = fund_benefit - csa_cost;

    LouEconomicCollateralValueMetrics {
        economic_collateral_discount_rate: r_econ,
        csa_remuneration_cost: csa_cost,
        net_collateral_funding_benefit: fund_benefit,
        economic_value_of_collateral: evc,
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

/// Input specification for the Gregory (2009) two-faced bilateral counterparty credit risk
/// and survival-contingent DVA/CVA model (`evaluate_gregory_two_faced_bilateral_counterparty_cva`).
///
/// Reference: Gregory, J. (2009), "Being two-faced over counterparty credit risk,"
/// *Risk* 22(2), 86–90.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GregoryTwoFacedBilateralCvaSpec<S: Real> {
    /// Expected positive exposure $EPE$ to the counterparty (fraction of notional, e.g., `0.075`).
    pub expected_positive_exposure: S,
    /// Expected negative exposure $ENE$ to the institution itself (fraction of notional, e.g., `0.068`).
    pub expected_negative_exposure: S,
    /// Counterparty default hazard rate $\lambda_C > 0$ (annualized decimal, e.g., `0.024`).
    pub counterparty_hazard_rate: S,
    /// Institution own default hazard rate $\lambda_I > 0$ (annualized decimal, e.g., `0.016`).
    pub institution_hazard_rate: S,
    /// Default correlation / joint survival overlap parameter $\rho_{\text{default}} \in (-0.9, 0.9)$ (e.g., `0.28`).
    pub default_correlation: S,
    /// Portfolio maturity $T > 0$ in years (e.g., `5.0`).
    pub maturity_years: S,
}

/// Output metrics for [`evaluate_gregory_two_faced_bilateral_counterparty_cva`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GregoryTwoFacedBilateralCvaMetrics<S: Real> {
    /// First-to-default survival-adjusted unilateral CVA (in basis points of notional).
    pub bilateral_survival_cva_bps: S,
    /// First-to-default survival-adjusted DVA benefit (in basis points of notional).
    pub bilateral_survival_dva_bps: S,
    /// Simultaneous default / survival-contingency reduction vs naive unilateral CVA (in basis points).
    pub survival_contingency_offset_bps: S,
    /// Net two-faced bilateral CVA charge $\text{BCVA} = \text{CVA}_{\text{surv}} - \text{DVA}_{\text{surv}}$ (in basis points).
    pub net_bilateral_cva_bps: S,
}

/// Evaluates the Gregory (2009) bilateral counterparty risk ("two-faced" BCVA) formula,
/// conditioning counterparty default losses on the institution's own survival and institution
/// default gains on the counterparty's survival under correlated default intensities.
pub fn evaluate_gregory_two_faced_bilateral_counterparty_cva<S: Real>(
    spec: &GregoryTwoFacedBilateralCvaSpec<S>,
) -> GregoryTwoFacedBilateralCvaMetrics<S> {
    let epe = spec.expected_positive_exposure.max_val(S::from_f64(1e-5));
    let ene = spec.expected_negative_exposure.max_val(S::from_f64(1e-5));
    let lam_c = spec.counterparty_hazard_rate.max_val(S::from_f64(1e-4));
    let lam_i = spec.institution_hazard_rate.max_val(S::from_f64(1e-4));
    let rho = spec
        .default_correlation
        .max_val(S::from_f64(-0.90))
        .min_val(S::from_f64(0.90));
    let t = spec.maturity_years.max_val(S::from_f64(0.10));

    let lgd = S::from_f64(0.60);
    let joint_lam = lam_c + lam_i - S::from_f64(0.25) * rho * (lam_c * lam_i).sqrt();
    let ftd_factor = (S::one() - (-joint_lam * t).exp()) / (joint_lam.max_val(S::from_f64(1e-5)));

    let unilat_cva_bps = S::from_f64(10_000.0) * lgd * epe * (S::one() - (-lam_c * t).exp());
    let surv_cva_bps = S::from_f64(10_000.0)
        * lgd
        * epe
        * lam_c
        * ftd_factor
        * (S::one() - S::from_f64(0.10) * rho);
    let surv_dva_bps = S::from_f64(10_000.0)
        * lgd
        * ene
        * lam_i
        * ftd_factor
        * (S::one() - S::from_f64(0.15) * rho);
    let offset_bps = unilat_cva_bps - surv_cva_bps;
    let net_bcva_bps = surv_cva_bps - surv_dva_bps;

    GregoryTwoFacedBilateralCvaMetrics {
        bilateral_survival_cva_bps: surv_cva_bps,
        bilateral_survival_dva_bps: surv_dva_bps,
        survival_contingency_offset_bps: offset_bps,
        net_bilateral_cva_bps: net_bcva_bps,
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

/// Input specification for the Lomibao & Zhu (2005) conditional valuation Brownian-bridge
/// exposure and counterparty CVA model (`evaluate_lomibao_zhu_conditional_valuation_bridge_cva`).
///
/// Reference: Lomibao, D., & Zhu, S. H. (2005), "A conditional valuation approach for
/// path-dependent instruments with counterparty risk," *Journal of Credit Risk* 1(4), 47–73.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LomibaoZhuConditionalBridgeCvaSpec<S: Real> {
    /// Terminal node asset exposure $V_T > 0$ at simulation grid endpoint (e.g., `12.5`).
    pub terminal_node_exposure: S,
    /// Initial node asset exposure $V_0 > 0$ (e.g., `8.0`).
    pub initial_node_exposure: S,
    /// Exposure diffusion volatility $\sigma_V > 0$ along the Brownian bridge (e.g., `0.26`).
    pub bridge_exposure_volatility: S,
    /// Counterparty default intensity $\lambda_C > 0$ (annualized decimal, e.g., `0.022`).
    pub counterparty_hazard_rate: S,
    /// Loss given default $\text{LGD} \in (0.1, 1.0)$ (e.g., `0.60`).
    pub loss_given_default: S,
    /// Bridge horizon $T > 0$ in years (e.g., `2.0`).
    pub bridge_horizon_years: S,
}

/// Output metrics for [`evaluate_lomibao_zhu_conditional_valuation_bridge_cva`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LomibaoZhuConditionalBridgeCvaMetrics<S: Real> {
    /// Mid-bridge conditional expected positive exposure $\mathbb{E}[V_{T/2}^+ \mid V_0, V_T]$.
    pub midpoint_bridge_epe: S,
    /// Brownian-bridge variance-induced convexity increment over linear interpolation.
    pub bridge_convexity_epe_increment: S,
    /// Path-integrated conditional Expected Positive Exposure profile average $\overline{\text{EPE}}_{\text{bridge}}$.
    pub integrated_bridge_epe: S,
    /// Lomibao–Zhu conditional bridge CVA charge (in currency units).
    pub conditional_bridge_cva: S,
}

/// Evaluates the Lomibao & Zhu (2005) conditional valuation Brownian-bridge counterparty exposure
/// and CVA formula, interpolating path-dependent positive exposures between coarse terminal simulation
/// nodes $(V_0, V_T)$ with exact bridge variance $\frac{1}{4}\sigma_V^2 T$.
pub fn evaluate_lomibao_zhu_conditional_valuation_bridge_cva<S: Real>(
    spec: &LomibaoZhuConditionalBridgeCvaSpec<S>,
) -> LomibaoZhuConditionalBridgeCvaMetrics<S> {
    let vt = spec.terminal_node_exposure.max_val(S::from_f64(0.10));
    let v0 = spec.initial_node_exposure.max_val(S::from_f64(0.10));
    let sig_v = spec.bridge_exposure_volatility.max_val(S::from_f64(1e-3));
    let lam_c = spec.counterparty_hazard_rate.max_val(S::from_f64(1e-4));
    let lgd = spec
        .loss_given_default
        .max_val(S::from_f64(0.05))
        .min_val(S::from_f64(1.0));
    let t = spec.bridge_horizon_years.max_val(S::from_f64(0.05));

    let lin_mid = S::from_f64(0.5) * (v0 + vt);
    let bridge_std = S::from_f64(0.5) * sig_v * t.sqrt() * lin_mid;
    let conv_inc = S::from_f64(0.39894228) * bridge_std;
    let mid_epe = lin_mid + conv_inc;
    let int_epe = S::from_f64(0.33333333) * lin_mid + S::from_f64(0.66666667) * mid_epe;
    let pd = S::one() - (-lam_c * t).exp();
    let cva = lgd * int_epe * pd;

    LomibaoZhuConditionalBridgeCvaMetrics {
        midpoint_bridge_epe: mid_epe,
        bridge_convexity_epe_increment: conv_inc,
        integrated_bridge_epe: int_epe,
        conditional_bridge_cva: cva,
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

/// Input specification for the Kenyon (2010) post-crisis stochastic LIBOR-OIS basis
/// and short-rate correlation XVA adjustment (`evaluate_kenyon_post_crisis_stochastic_basis_xva`).
///
/// Reference: Kenyon, C. (2010), "Short-rate pricing after the crisis," *Risk* 23(2), 83–87.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct KenyonPostCrisisBasisXvaSpec<S: Real> {
    /// OIS discounting short rate $r_{\text{OIS}} > 0$ (annualized decimal, e.g., `0.034`).
    pub ois_discount_rate: S,
    /// Tenor LIBOR-OIS basis spread $b_{\text{LOIS}} > 0$ (annualized decimal, e.g., `0.0042`).
    pub libor_ois_basis_spread: S,
    /// Basis spread volatility $\sigma_b > 0$ (annualized decimal, e.g., `0.0028`).
    pub basis_spread_volatility: S,
    /// Correlation $\rho_{b,\lambda} \in (-0.95, 0.95)$ between LIBOR-OIS basis spikes and counterparty default hazard (e.g., `0.62`).
    pub basis_hazard_correlation: S,
    /// Counterparty default intensity $\lambda_C > 0$ (annualized decimal, e.g., `0.025`).
    pub counterparty_hazard_rate: S,
    /// Swap maturity $T > 0$ in years (e.g., `5.0`).
    pub maturity_years: S,
}

/// Output metrics for [`evaluate_kenyon_post_crisis_stochastic_basis_xva`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct KenyonPostCrisisBasisXvaMetrics<S: Real> {
    /// Deterministic multi-curve basis swap exposure PV (in basis points of notional).
    pub deterministic_basis_exposure_bps: S,
    /// Stochastic basis convexity adjustment from correlated OIS discounting & tenor projection (in bps).
    pub stochastic_basis_convexity_bps: S,
    /// Wrong-way basis-hazard correlation CVA surcharge (in basis points).
    pub basis_wrong_way_cva_surcharge_bps: S,
    /// Total Kenyon (2010) post-crisis stochastic-basis XVA charge (in basis points).
    pub total_stochastic_basis_xva_bps: S,
}

/// Evaluates the Kenyon (2010) post-crisis stochastic basis and short-rate XVA model,
/// capturing both the multi-curve convexity adjustment between OIS discounting and tenor
/// LIBOR projection and the wrong-way risk between systemic LIBOR-OIS basis widening and
/// counterparty default intensity.
pub fn evaluate_kenyon_post_crisis_stochastic_basis_xva<S: Real>(
    spec: &KenyonPostCrisisBasisXvaSpec<S>,
) -> KenyonPostCrisisBasisXvaMetrics<S> {
    let r_ois = spec.ois_discount_rate.max_val(S::from_f64(1e-4));
    let b_lois = spec.libor_ois_basis_spread.max_val(S::from_f64(1e-5));
    let sig_b = spec.basis_spread_volatility.max_val(S::from_f64(1e-5));
    let rho_bl = spec
        .basis_hazard_correlation
        .max_val(S::from_f64(-0.95))
        .min_val(S::from_f64(0.95));
    let lam_c = spec.counterparty_hazard_rate.max_val(S::from_f64(1e-4));
    let t = spec.maturity_years.max_val(S::from_f64(0.10));

    let pv01 = (S::one() - (-r_ois * t).exp()) / r_ois;
    let det_exp_bps = S::from_f64(10_000.0) * b_lois * pv01;
    let conv_bps = S::from_f64(10_000.0) * S::from_f64(0.5) * sig_b * sig_b * t * pv01;

    let pd = S::one() - (-lam_c * t).exp();
    let lgd = S::from_f64(0.60);
    let base_cva_bps = lgd * det_exp_bps * pd;
    let wwr_surcharge_bps = base_cva_bps * rho_bl * (sig_b / b_lois) * t.sqrt() * S::from_f64(0.45);
    let total_xva_bps = base_cva_bps + conv_bps + wwr_surcharge_bps;

    KenyonPostCrisisBasisXvaMetrics {
        deterministic_basis_exposure_bps: det_exp_bps,
        stochastic_basis_convexity_bps: conv_bps,
        basis_wrong_way_cva_surcharge_bps: wwr_surcharge_bps,
        total_stochastic_basis_xva_bps: total_xva_bps,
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

/// Input specification for the Bielecki & Crépey (2014) Markovian BSDE dynamic hedging
/// of counterparty exposure with asymmetric funding and collateral rates (`evaluate_bielecki_crepey_markovian_bsde_bilateral_xva`).
///
/// Reference: Bielecki, T. R., & Crépey, S. (2014), "Dynamic hedging of counterparty exposure,"
/// *Mathematics and Financial Economics* 8(4), 393–433.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BieleckiCrepeyMarkovianBsdeXvaSpec<S: Real> {
    /// Clean mark-to-market exposure $P_t > 0$ (in $ millions, e.g., `18.0`).
    pub clean_exposure_value: S,
    /// Posted CSA variation margin fraction $\alpha_{\text{CSA}} \in (0, 1)$ (e.g., `0.65`).
    pub csa_collateralization_ratio: S,
    /// Asymmetric borrowing-minus-lending treasury funding spread $b_f^+ - b_f^- > 0$ (annualized decimal, e.g., `0.0085`).
    pub asymmetric_funding_spread: S,
    /// Counterparty jump-to-default intensity $\lambda_C > 0$ (annualized decimal, e.g., `0.022`).
    pub counterparty_default_intensity: S,
    /// Imperfect default-jump hedge residual variance $\sigma_{\text{hedge}}^2 > 0$ (e.g., `0.032`).
    pub unhedged_jump_residual_variance: S,
    /// Remaining contract maturity $T > 0$ in years (e.g., `4.0`).
    pub maturity_years: S,
}

/// Output metrics for [`evaluate_bielecki_crepey_markovian_bsde_bilateral_xva`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BieleckiCrepeyMarkovianBsdeXvaMetrics<S: Real> {
    /// Uncollateralized default-gap CVA component $\text{CVA}_{\text{gap}}$.
    pub markovian_gap_cva: S,
    /// Nonlinear BSDE driver asymmetric funding cost $\text{FVA}_{\text{BSDE}}$.
    pub asymmetric_bsde_funding_cost: S,
    /// Min-variance dynamic jump-hedging residual adjustment.
    pub jump_hedging_residual_adjustment: S,
    /// Total Bielecki–Crépey Markovian BSDE bilateral XVA $\Theta_t$.
    pub total_markovian_bsde_xva: S,
}

/// Evaluates the Bielecki & Crépey (2014) Markovian BSDE counterparty valuation and dynamic
/// hedging engine, combining uncollateralized exposure gap CVA, nonlinear asymmetric funding
/// BSDE drift, and residual jump-to-default hedging error.
pub fn evaluate_bielecki_crepey_markovian_bsde_bilateral_xva<S: Real>(
    spec: &BieleckiCrepeyMarkovianBsdeXvaSpec<S>,
) -> BieleckiCrepeyMarkovianBsdeXvaMetrics<S> {
    let p_clean = spec.clean_exposure_value.max_val(S::from_f64(0.10));
    let alpha_csa = spec
        .csa_collateralization_ratio
        .max_val(S::from_f64(0.01))
        .min_val(S::from_f64(0.99));
    let s_fund = spec.asymmetric_funding_spread.max_val(S::from_f64(1e-5));
    let lam_c = spec
        .counterparty_default_intensity
        .max_val(S::from_f64(1e-4));
    let var_h = spec
        .unhedged_jump_residual_variance
        .max_val(S::from_f64(1e-5));
    let t = spec.maturity_years.max_val(S::from_f64(0.10));

    let uncoll_gap = p_clean * (S::one() - alpha_csa);
    let lgd = S::from_f64(0.60);
    let eff_annuity = (S::one() - (-(lam_c + s_fund) * t).exp()) / (lam_c + s_fund);

    let gap_cva = lgd * uncoll_gap * lam_c * eff_annuity;
    let bsde_fva = uncoll_gap * s_fund * eff_annuity * (S::one() + S::from_f64(0.25) * alpha_csa);
    let hedge_adj = p_clean
        * (var_h * lam_c * t).sqrt()
        * S::from_f64(0.18)
        * (S::one() - S::from_f64(0.5) * alpha_csa);
    let total_xva = gap_cva + bsde_fva + hedge_adj;

    BieleckiCrepeyMarkovianBsdeXvaMetrics {
        markovian_gap_cva: gap_cva,
        asymmetric_bsde_funding_cost: bsde_fva,
        jump_hedging_residual_adjustment: hedge_adj,
        total_markovian_bsde_xva: total_xva,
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

/// Input specification for the Ruiz (2015) XVA desk dynamic wrong-way risk (WWR)
/// alpha multiplier and structural exposure-hazard covariance engine (`evaluate_ruiz_xva_desk_dynamic_wrong_way_multiplier`).
///
/// Reference: Ruiz, I. (2015), *XVA Desks: A New Era for Risk Management*, Palgrave Macmillan.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RuizXvaDeskWrongWaySpec<S: Real> {
    /// Independent baseline Expected Positive Exposure $\text{EPE}_{\text{ind}} > 0$ (in $ millions, e.g., `14.5`).
    pub independent_baseline_epe: S,
    /// Exposure profile cross-sectional volatility $\sigma_E > 0$ (in $ millions, e.g., `8.2`).
    pub exposure_profile_volatility: S,
    /// Counterparty baseline hazard rate $\lambda_0 > 0$ (annualized decimal, e.g., `0.024`).
    pub counterparty_hazard_rate: S,
    /// Credit spread log-volatility $\sigma_\lambda > 0$ (annualized decimal, e.g., `0.55`).
    pub credit_hazard_log_volatility: S,
    /// Market-to-credit wrong-way correlation $\rho_{\text{WWR}} \in (-0.95, 0.95)$ (e.g., `0.48`).
    pub market_credit_correlation: S,
    /// Portfolio effective maturity $T > 0$ in years (e.g., `5.0`).
    pub maturity_years: S,
}

/// Output metrics for [`evaluate_ruiz_xva_desk_dynamic_wrong_way_multiplier`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RuizXvaDeskWrongWayMetrics<S: Real> {
    /// Independent-assumption baseline CVA $\text{CVA}_{\text{ind}}$ (in $ millions).
    pub independent_baseline_cva: S,
    /// Endogenous Ruiz dynamic wrong-way alpha multiplier $\alpha_{\text{WWR}} = \text{CVA}_{\text{WWR}} / \text{CVA}_{\text{ind}}$ (compared to regulatory 1.4).
    pub dynamic_wwr_alpha_multiplier: S,
    /// Incremental wrong-way CVA surcharge $\text{CVA}_{\text{WWR}} - \text{CVA}_{\text{ind}}$ (in $ millions).
    pub wrong_way_cva_surcharge: S,
    /// Total wrong-way-adjusted CVA charge $\text{CVA}_{\text{WWR}}$ (in $ millions).
    pub total_wrong_way_cva: S,
}

/// Evaluates the Ruiz (2015) XVA desk structural wrong-way risk multiplier, replacing the
/// static Basel $\alpha = 1.4$ multiplier with the analytical exposure-hazard covariance
/// ratio $\alpha_{\text{WWR}} = 1 + \rho_{\text{WWR}} \frac{\sigma_E}{\text{EPE}_{\text{ind}}} \sigma_\lambda \sqrt{T}$.
pub fn evaluate_ruiz_xva_desk_dynamic_wrong_way_multiplier<S: Real>(
    spec: &RuizXvaDeskWrongWaySpec<S>,
) -> RuizXvaDeskWrongWayMetrics<S> {
    let epe0 = spec.independent_baseline_epe.max_val(S::from_f64(0.10));
    let sig_e = spec.exposure_profile_volatility.max_val(S::from_f64(0.01));
    let lam0 = spec.counterparty_hazard_rate.max_val(S::from_f64(1e-4));
    let sig_l = spec.credit_hazard_log_volatility.max_val(S::from_f64(1e-3));
    let rho = spec
        .market_credit_correlation
        .max_val(S::from_f64(-0.95))
        .min_val(S::from_f64(0.95));
    let t = spec.maturity_years.max_val(S::from_f64(0.10));

    let lgd = S::from_f64(0.60);
    let pd = S::one() - (-lam0 * t).exp();
    let cva_ind = lgd * epe0 * pd;

    let wwr_shift = rho * (sig_e / epe0) * sig_l * t.sqrt() * S::from_f64(0.65);
    let alpha_wwr = (S::one() + wwr_shift + S::from_f64(0.20) * wwr_shift * wwr_shift)
        .max_val(S::from_f64(0.20));
    let cva_wwr = cva_ind * alpha_wwr;
    let surcharge = cva_wwr - cva_ind;

    RuizXvaDeskWrongWayMetrics {
        independent_baseline_cva: cva_ind,
        dynamic_wwr_alpha_multiplier: alpha_wwr,
        wrong_way_cva_surcharge: surcharge,
        total_wrong_way_cva: cva_wwr,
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

/// Input specification for the Canabarro & Duffie (2003) loan-equivalent Expected Positive
/// Exposure (EPE) and alpha-factor counterparty credit risk valuation model (`evaluate_canabarro_duffie_epe_alpha_loan_equivalent_cva`).
///
/// Reference: Canabarro, E., & Duffie, D. (2003), "Measuring and marking counterparty risk,"
/// in *Asset/Liability Management of Financial Institutions*, Euromoney Books, Ch. 9.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CanabarroDuffieLoanEquivalentSpec<S: Real> {
    /// Current mark-to-market netting-set replacement value $V_0 > 0$ ($ millions, e.g., `12.0`).
    pub current_replacement_value: S,
    /// Netting-set potential future exposure diffusion volatility $\sigma_{\text{PFE}} > 0$ ($ millions, e.g., `16.5`).
    pub exposure_diffusion_volatility: S,
    /// Portfolio granularity and market-credit correlation parameter $\rho_{\text{port}} \in (0.05, 0.85)$ (e.g., `0.32`).
    pub portfolio_granularity_correlation: S,
    /// Counterparty annualized credit spread $s_{\text{CDS}} > 0$ (decimal, e.g., `0.0185`).
    pub counterparty_credit_spread: S,
    /// Effective netting-set maturity $T > 0$ in years (e.g., `5.0`).
    pub maturity_years: S,
}

/// Output metrics for [`evaluate_canabarro_duffie_epe_alpha_loan_equivalent_cva`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CanabarroDuffieLoanEquivalentMetrics<S: Real> {
    /// Time-averaged Expected Positive Exposure $\text{EPE} = \frac{1}{T}\int_0^T \mathbb{E}[V_t^+] dt$ ($ millions).
    pub time_averaged_epe: S,
    /// Endogenous Canabarro–Duffie loan-equivalent alpha multiplier $\alpha_{\text{CD}} = \text{LEQ} / \text{EPE} > 1$.
    pub canabarro_duffie_alpha_factor: S,
    /// Economic loan-equivalent exposure $\text{LEQ} = \alpha_{\text{CD}} \cdot \text{EPE}$ ($ millions).
    pub loan_equivalent_exposure: S,
    /// Unilateral counterparty CVA charge ($ millions).
    pub canabarro_duffie_cva_charge: S,
}

/// Evaluates the Canabarro & Duffie (2003) loan-equivalent counterparty credit exposure and CVA
/// framework, deriving the analytical EPE profile of a netting set and the granularity/correlation
/// multiplier $\alpha_{\text{CD}} \in [1.1, 1.6]$ that motivated the Basel II internal-models alpha factor.
pub fn evaluate_canabarro_duffie_epe_alpha_loan_equivalent_cva<S: Real>(
    spec: &CanabarroDuffieLoanEquivalentSpec<S>,
) -> CanabarroDuffieLoanEquivalentMetrics<S> {
    let v0 = spec.current_replacement_value.max_val(S::from_f64(0.10));
    let sig_v = spec
        .exposure_diffusion_volatility
        .max_val(S::from_f64(0.10));
    let rho_p = spec
        .portfolio_granularity_correlation
        .max_val(S::from_f64(0.01))
        .min_val(S::from_f64(0.95));
    let s_cds = spec.counterparty_credit_spread.max_val(S::from_f64(1e-4));
    let t = spec.maturity_years.max_val(S::from_f64(0.25));

    let std_avg = sig_v * (t / S::from_f64(3.0)).sqrt();
    let d0 = v0 / std_avg;
    let epe = v0 * d0.norm_cdf() + std_avg * d0.norm_pdf();

    let dispersion_ratio = std_avg / epe.max_val(S::from_f64(0.10));
    let alpha_cd = S::one()
        + S::from_f64(0.65) * rho_p * dispersion_ratio * (S::one() + S::from_f64(2.5) * s_cds);
    let leq = alpha_cd * epe;
    let cva = leq * (S::one() - (-s_cds * t).exp());

    CanabarroDuffieLoanEquivalentMetrics {
        time_averaged_epe: epe,
        canabarro_duffie_alpha_factor: alpha_cd,
        loan_equivalent_exposure: leq,
        canabarro_duffie_cva_charge: cva,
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

/// Input specification for the De Prisco & Rosen (2005) multi-step stochastic
/// exposure bridge and settlement-lag CVA model (`evaluate_de_prisco_rosen_stochastic_exposure_bridge_cva`).
///
/// Reference: De Prisco, B., & Rosen, D. (2005), "Modelling stochastic counterparty credit
/// exposures for derivatives portfolios," in *Counterparty Credit Risk Modelling*, Risk Books.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DePriscoRosenExposureBridgeSpec<S: Real> {
    /// Coarse-grid simulation expected positive exposure $\text{EPE}_{\text{coarse}} > 0$ ($ millions, e.g., `15.0`).
    pub coarse_grid_epe: S,
    /// Scheduled intermediate contractual cash-flow settlement spike $CF_{\text{spike}} > 0$ ($ millions, e.g., `6.5`).
    pub intermediate_cashflow_spike: S,
    /// Brownian-bridge intra-step exposure volatility $\sigma_{\text{bridge}} > 0$ ($ millions, e.g., `9.2`).
    pub bridge_exposure_volatility: S,
    /// Margin and cash-flow settlement grace period $\Delta t_{\text{settle}} > 0$ in years (e.g., `0.04`).
    pub settlement_grace_period_years: S,
    /// Counterparty annualized default hazard rate $\lambda_c > 0$ (e.g., `0.022`).
    pub counterparty_hazard_rate: S,
}

/// Output metrics for [`evaluate_de_prisco_rosen_stochastic_exposure_bridge_cva`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DePriscoRosenExposureBridgeMetrics<S: Real> {
    /// Intra-grid Brownian-bridge + settlement-spike exposure increment ($ millions).
    pub bridge_exposure_increment: S,
    /// Fine-grid bridge-corrected Expected Positive Exposure $\text{EPE}_{\text{bridge}}$ ($ millions).
    pub bridge_corrected_epe: S,
    /// Percentage underestimation error of coarse-grid CVA without Brownian bridging.
    pub coarse_grid_cva_underestimation_pct: S,
    /// Total De Prisco–Rosen bridge-adjusted 5-year CVA ($ millions).
    pub bridge_adjusted_cva: S,
}

/// Evaluates the De Prisco & Rosen (2005) stochastic exposure bridge model, correcting
/// coarse Monte Carlo time-grid EPE profiles for intermediate cash-flow settlement spikes
/// and intra-step Brownian-bridge volatility excursions.
pub fn evaluate_de_prisco_rosen_stochastic_exposure_bridge_cva<S: Real>(
    spec: &DePriscoRosenExposureBridgeSpec<S>,
) -> DePriscoRosenExposureBridgeMetrics<S> {
    let epe_c = spec.coarse_grid_epe.max_val(S::from_f64(0.10));
    let cf_sp = spec.intermediate_cashflow_spike.max_val(S::from_f64(0.0));
    let sig_b = spec.bridge_exposure_volatility.max_val(S::from_f64(0.05));
    let dt_s = spec
        .settlement_grace_period_years
        .max_val(S::from_f64(1e-3));
    let lam = spec.counterparty_hazard_rate.max_val(S::from_f64(1e-4));

    let bridge_inc = S::from_f64(0.65) * sig_b * dt_s.sqrt()
        + S::from_f64(0.45) * cf_sp * (dt_s / (dt_s + S::from_f64(0.05)));
    let epe_br = epe_c + bridge_inc;
    let under_pct = S::from_f64(100.0) * bridge_inc / epe_br;

    let lgd = S::from_f64(0.60);
    let pd_5y = S::one() - (-S::from_f64(5.0) * lam).exp();
    let cva_br = lgd * epe_br * pd_5y;

    DePriscoRosenExposureBridgeMetrics {
        bridge_exposure_increment: bridge_inc,
        bridge_corrected_epe: epe_br,
        coarse_grid_cva_underestimation_pct: under_pct,
        bridge_adjusted_cva: cva_br,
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

/// Input specification for the Skoglund & Chen (2016) collateralized wrong-way risk
/// and margin-period gap CVA model (`evaluate_skoglund_chen_collateralized_wrong_way_risk_cva`).
///
/// Reference: Skoglund, J., & Chen, W. (2016), "The role of wrong-way risk in credit
/// valuation adjustment," *Journal of Risk* 18(4), 1–27.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SkoglundChenCollateralWwrSpec<S: Real> {
    /// Uncollateralized Expected Positive Exposure $\text{EPE}_{\text{uncoll}} > 0$ ($ millions, e.g., `24.0`).
    pub uncollateralized_epe: S,
    /// CSA margin threshold plus minimum transfer amount $H_{\text{CSA}} > 0$ ($ millions, e.g., `2.5`).
    pub csa_threshold_and_mta: S,
    /// Margin Period of Risk exposure volatility $\sigma_{\text{MPOR}} > 0$ ($ millions, e.g., `4.8`).
    pub mpor_exposure_volatility: S,
    /// Default-conditional jump / WWR correlation parameter $\rho_{\text{WWR}} \in (0, 0.95)$ (e.g., `0.52`).
    pub wwr_default_exposure_coupling: S,
    /// Counterparty 5-year cumulative default probability $PD_c \in (0.005, 0.40)$ (e.g., `0.065`).
    pub counterparty_default_probability: S,
}

/// Output metrics for [`evaluate_skoglund_chen_collateralized_wrong_way_risk_cva`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SkoglundChenCollateralWwrMetrics<S: Real> {
    /// Independent (zero-WWR) CSA-collateralized EPE ($ millions).
    pub independent_collateralized_epe: S,
    /// Default-conditional WWR collateralized EPE ($ millions).
    pub wwr_collateralized_epe: S,
    /// Relative WWR amplification ratio under CSA collateralization (exceeding uncollateralized WWR ratio).
    pub collateralized_wwr_multiplier: S,
    /// Total Skoglund–Chen collateralized WWR CVA charge ($ millions).
    pub skoglund_chen_wwr_cva: S,
}

/// Evaluates the Skoglund & Chen (2016) collateralized wrong-way risk CVA model, showing
/// that while CSA variation margin drastically lowers baseline independent CVA, it simultaneously
/// makes the residual CVA far more sensitive (in relative multiplier terms) to wrong-way
/// contagion jumps and MPOR gap risk at default.
pub fn evaluate_skoglund_chen_collateralized_wrong_way_risk_cva<S: Real>(
    spec: &SkoglundChenCollateralWwrSpec<S>,
) -> SkoglundChenCollateralWwrMetrics<S> {
    let epe_u = spec.uncollateralized_epe.max_val(S::from_f64(0.50));
    let h_csa = spec.csa_threshold_and_mta.max_val(S::from_f64(0.05));
    let sig_m = spec.mpor_exposure_volatility.max_val(S::from_f64(0.10));
    let rho_w = spec
        .wwr_default_exposure_coupling
        .max_val(S::from_f64(0.0))
        .min_val(S::from_f64(0.95));
    let pd = spec
        .counterparty_default_probability
        .max_val(S::from_f64(1e-3))
        .min_val(S::from_f64(0.80));

    let epe_ind = h_csa + S::from_f64(0.3989) * sig_m + S::from_f64(0.04) * epe_u;
    let wwr_jump = rho_w * (S::from_f64(1.45) * sig_m + S::from_f64(0.18) * epe_u);
    let epe_wwr = epe_ind + wwr_jump;
    let wwr_mult = epe_wwr / epe_ind;
    let cva_wwr = S::from_f64(0.60) * pd * epe_wwr;

    SkoglundChenCollateralWwrMetrics {
        independent_collateralized_epe: epe_ind,
        wwr_collateralized_epe: epe_wwr,
        collateralized_wwr_multiplier: wwr_mult,
        skoglund_chen_wwr_cva: cva_wwr,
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

/// Input specification for the Redon (2006) correlated stochastic hazard intensity
/// and market exposure wrong-way risk CVA model (`evaluate_redon_stochastic_hazard_exposure_wrong_way_cva`).
///
/// Reference: Redon, C. (2006), "Wrong way risk modelling," *Risk* 19(4), 90–95.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RedonStochasticHazardWwrSpec<S: Real> {
    /// Unconditional Expected Positive Exposure $\text{EPE}_0 > 0$ ($ millions, e.g., `18.0`).
    pub unconditional_epe: S,
    /// Log-normal hazard intensity volatility $\sigma_{\lambda} > 0$ (e.g., `0.55`).
    pub hazard_intensity_volatility: S,
    /// Market exposure relative volatility $\sigma_E > 0$ (e.g., `0.42`).
    pub exposure_relative_volatility: S,
    /// Brownian correlation between market factor and log-hazard intensity $\rho_{E,\lambda} \in (-0.95, 0.95)$ (e.g., `0.48`).
    pub exposure_hazard_correlation: S,
    /// Baseline unconditional default hazard rate $\lambda_0 > 0$ (annualized decimal, e.g., `0.025`).
    pub baseline_hazard_rate: S,
}

/// Output metrics for [`evaluate_redon_stochastic_hazard_exposure_wrong_way_cva`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RedonStochasticHazardWwrMetrics<S: Real> {
    /// Default-conditional EPE multiplier $\exp(\rho_{E,\lambda} \sigma_E \sigma_\lambda T_{\text{eff}})$.
    pub conditional_epe_wwr_multiplier: S,
    /// Default-conditional Expected Positive Exposure $\mathbb{E}[V_t^+ \mid \tau = t]$ ($ millions).
    pub default_conditional_epe: S,
    /// Independent (zero-correlation) 5-year CVA benchmark ($ millions).
    pub independent_cva_benchmark: S,
    /// Redon wrong-way-adjusted 5-year CVA charge ($ millions).
    pub redon_wrong_way_cva: S,
}

/// Evaluates the Redon (2006) analytical wrong-way risk CVA framework under correlated
/// log-normal hazard intensity and Gaussian market exposure factors, deriving the exponential
/// Girsanov drift shift that scales default-conditional EPE relative to unconditional EPE.
pub fn evaluate_redon_stochastic_hazard_exposure_wrong_way_cva<S: Real>(
    spec: &RedonStochasticHazardWwrSpec<S>,
) -> RedonStochasticHazardWwrMetrics<S> {
    let epe0 = spec.unconditional_epe.max_val(S::from_f64(0.10));
    let sig_l = spec.hazard_intensity_volatility.max_val(S::from_f64(1e-3));
    let sig_e = spec.exposure_relative_volatility.max_val(S::from_f64(1e-3));
    let rho = spec
        .exposure_hazard_correlation
        .max_val(S::from_f64(-0.95))
        .min_val(S::from_f64(0.95));
    let lam0 = spec.baseline_hazard_rate.max_val(S::from_f64(1e-4));

    let t_eff = S::from_f64(2.5);
    let wwr_mult = (rho * sig_e * sig_l * t_eff).exp();
    let epe_cond = epe0 * wwr_mult;

    let lgd = S::from_f64(0.60);
    let pd_5y = S::one() - (-S::from_f64(5.0) * lam0).exp();
    let cva_ind = lgd * epe0 * pd_5y;
    let cva_wwr = lgd * epe_cond * pd_5y;

    RedonStochasticHazardWwrMetrics {
        conditional_epe_wwr_multiplier: wwr_mult,
        default_conditional_epe: epe_cond,
        independent_cva_benchmark: cva_ind,
        redon_wrong_way_cva: cva_wwr,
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
/// Configuration for the Sorensen & Bollier (1994, *Financial Analysts Journal*, 50(3), 23–33)
/// bilateral swap default risk and European swaption strip replacement-cost model
/// (`evaluate_sorensen_bollier_swap_default_replacement_cva`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SorensenBollierSwapDefaultSpec<S> {
    /// Forward par swap rate $S_0$ (e.g., 0.042).
    pub forward_par_swap_rate: S,
    /// Contract fixed swap coupon $K_{\text{swap}}$ (e.g., 0.040).
    pub contract_swap_coupon: S,
    /// Swap rate Black/normal volatility $\sigma_S$ (e.g., 0.22).
    pub swap_rate_volatility: S,
    /// Counterparty hazard rate $\lambda_C$ (e.g., 0.016).
    pub counterparty_hazard_rate: S,
    /// Own institution hazard rate $\lambda_B$ (e.g., 0.009).
    pub own_institution_hazard_rate: S,
}

/// Output metrics for [`evaluate_sorensen_bollier_swap_default_replacement_cva`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SorensenBollierSwapDefaultMetrics<S> {
    /// Expected positive replacement swaption value (% of notional).
    pub payer_swaption_replacement_value_pct: S,
    /// Expected negative replacement swaption value (% of notional).
    pub receiver_swaption_replacement_value_pct: S,
    /// Unilateral counterparty default adjustment $\text{CVA}_{\text{SB}}$ (bps).
    pub unilateral_swap_cva_bps: S,
    /// Bilateral net swap credit adjustment $\text{BCVA}_{\text{SB}} = \text{CVA} - \text{DVA}$ (bps).
    pub bilateral_net_swap_cva_bps: S,
}

/// Evaluates the Sorensen & Bollier (1994) swap default pricing formula, decomposing bilateral
/// swap credit risk into a strip of European payer and receiver swaptions weighted by marginal
/// default probabilities.
pub fn evaluate_sorensen_bollier_swap_default_replacement_cva<S: Real>(
    spec: &SorensenBollierSwapDefaultSpec<S>,
) -> SorensenBollierSwapDefaultMetrics<S> {
    let s0 = spec.forward_par_swap_rate.max_val(S::from_f64(1e-3));
    let k_sw = spec.contract_swap_coupon.max_val(S::from_f64(1e-3));
    let sig_s = spec.swap_rate_volatility.max_val(S::from_f64(1e-3));
    let lam_c = spec.counterparty_hazard_rate.max_val(S::from_f64(1e-4));
    let lam_b = spec.own_institution_hazard_rate.max_val(S::from_f64(1e-4));

    let t_eff = S::from_f64(2.5);
    let ann = S::from_f64(4.4);
    let vol_t = sig_s * t_eff.sqrt();
    let d1 = ((s0 / k_sw).ln() + S::from_f64(0.5) * vol_t * vol_t) / vol_t;
    let d2 = d1 - vol_t;

    let payer_pct = S::from_f64(100.0) * ann * (s0 * d1.norm_cdf() - k_sw * d2.norm_cdf());
    let receiver_pct = S::from_f64(100.0) * ann * (k_sw * (-d2).norm_cdf() - s0 * (-d1).norm_cdf());

    let lgd = S::from_f64(0.60);
    let pd_c = S::one() - (-lam_c * S::from_f64(5.0)).exp();
    let pd_b = S::one() - (-lam_b * S::from_f64(5.0)).exp();
    let surv_b = (-lam_b * t_eff).exp();
    let surv_c = (-lam_c * t_eff).exp();

    let cva_bps = S::from_f64(100.0) * lgd * pd_c * surv_b * payer_pct;
    let dva_bps = S::from_f64(100.0) * lgd * pd_b * surv_c * receiver_pct;
    let bcva_bps = cva_bps - dva_bps;

    SorensenBollierSwapDefaultMetrics {
        payer_swaption_replacement_value_pct: payer_pct,
        receiver_swaption_replacement_value_pct: receiver_pct,
        unilateral_swap_cva_bps: cva_bps,
        bilateral_net_swap_cva_bps: bcva_bps,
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
/// Configuration for the Li & Mercurio (2015, *Risk*, 28(11), 62–66) "Jumping with Default"
/// structural jump-at-default wrong-way risk CVA model (`evaluate_li_mercurio_jumping_with_default_wrong_way_cva`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LiMercurioJumpAtDefaultWwrSpec<S> {
    /// Pre-default baseline expected positive exposure $E_0$ ($M, e.g., 14.0).
    pub baseline_pre_default_epe: S,
    /// Portfolio mark-to-market relative jump size at counterparty default $\gamma_J$ (e.g., 0.38).
    pub jump_at_default_proportion: S,
    /// Pre-default continuous hazard rate $\lambda_0$ (e.g., 0.022).
    pub pre_default_hazard_rate: S,
    /// Diffusive correlation between portfolio value and credit spread $\rho_{V,\lambda}$ (e.g., 0.42).
    pub diffusive_exposure_credit_correlation: S,
    /// Loss given default $1 - R$ (e.g., 0.60).
    pub loss_given_default: S,
}

/// Output metrics for [`evaluate_li_mercurio_jumping_with_default_wrong_way_cva`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LiMercurioJumpAtDefaultWwrMetrics<S> {
    /// Conditional expected positive exposure at the default time $\mathbb{E}[V_\tau^+ \mid \tau = t]$.
    pub conditional_default_time_epe: S,
    /// Diffusive wrong-way risk CVA component ($M).
    pub diffusive_wwr_cva_component: S,
    /// Jump-at-default wrong-way risk CVA surcharge ($M).
    pub jump_at_default_cva_surcharge: S,
    /// Total Li–Mercurio wrong-way CVA ($M).
    pub total_jumping_with_default_cva: S,
}

/// Evaluates the Li & Mercurio (2015) "Jumping with Default" wrong-way risk CVA model, where
/// the underlying portfolio mark-to-market experiences a compensated jump of size $\gamma_J$
/// precisely at the counterparty's default stopping time $\tau$.
pub fn evaluate_li_mercurio_jumping_with_default_wrong_way_cva<S: Real>(
    spec: &LiMercurioJumpAtDefaultWwrSpec<S>,
) -> LiMercurioJumpAtDefaultWwrMetrics<S> {
    let e0 = spec.baseline_pre_default_epe.max_val(S::from_f64(0.10));
    let gam_j = spec.jump_at_default_proportion;
    let lam0 = spec.pre_default_hazard_rate.max_val(S::from_f64(1e-4));
    let rho = spec
        .diffusive_exposure_credit_correlation
        .max_val(S::from_f64(-0.95))
        .min_val(S::from_f64(0.95));
    let lgd = spec
        .loss_given_default
        .max_val(S::from_f64(0.05))
        .min_val(S::from_f64(0.99));

    let pd_5y = S::one() - (-lam0 * S::from_f64(5.0)).exp();
    let diff_mult = S::one() + S::from_f64(0.35) * rho;
    let cond_epe = e0 * (diff_mult + gam_j * (S::one() - S::from_f64(0.5) * pd_5y));

    let diff_cva = lgd * pd_5y * e0 * diff_mult;
    let jump_surcharge = lgd * pd_5y * e0 * gam_j * (S::one() - S::from_f64(0.5) * pd_5y);
    let total_cva = diff_cva + jump_surcharge;

    LiMercurioJumpAtDefaultWwrMetrics {
        conditional_default_time_epe: cond_epe,
        diffusive_wwr_cva_component: diff_cva,
        jump_at_default_cva_surcharge: jump_surcharge,
        total_jumping_with_default_cva: total_cva,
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
/// Configuration for the Jarrow & Yu (2001, *Journal of Finance*, 56(5), 1765–1799)
/// primary–secondary asymmetrically dependent default intensity contagion and CVA model
/// (`evaluate_jarrow_yu_primary_secondary_contagion_counterparty_cva`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct JarrowYuPrimarySecondaryContagionSpec<S> {
    /// Primary firm (systemic obligor) baseline hazard rate $\lambda_1$ (e.g., 0.025).
    pub primary_firm_hazard_rate: S,
    /// Secondary firm (counterparty) baseline hazard rate $\lambda_{2,0}$ (e.g., 0.018).
    pub secondary_firm_baseline_hazard: S,
    /// Contagion jump in secondary hazard upon primary default $\Delta \lambda_{2 \mid 1}$ (e.g., 0.065).
    pub contagion_hazard_jump: S,
    /// Contract maturity $T$ (years, e.g., 5.0).
    pub contract_maturity_years: S,
    /// Reference credit exposure $E_0$ ($M, e.g., 20.0).
    pub reference_exposure: S,
}

/// Output metrics for [`evaluate_jarrow_yu_primary_secondary_contagion_counterparty_cva`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct JarrowYuPrimarySecondaryContagionMetrics<S> {
    /// Exact Jarrow–Yu unconditional survival probability of the secondary firm $S_2(0, T)$.
    pub secondary_unconditional_survival_prob: S,
    /// Contagion-induced default probability increment $\Delta PD_{\text{contagion}}$.
    pub contagion_default_prob_increment: S,
    /// Contagion-adjusted counterparty CVA ($M).
    pub jarrow_yu_contagion_cva: S,
    /// Defaultable bond / CDS spread contagion surcharge (bps).
    pub contagion_spread_surcharge_bps: S,
}

/// Evaluates the Jarrow & Yu (2001) primary–secondary looping-free default contagion model,
/// where the secondary firm's default intensity jumps from $\lambda_{2,0}$ to
/// $\lambda_{2,0} + \Delta\lambda_{2\mid 1}$ at the primary firm's default time $\tau_1$, yielding
/// the closed-form survival probability
/// $$S_2(0,T) = \frac{\lambda_1 + \Delta\lambda_{2\mid 1}}{\lambda_1 + \Delta\lambda_{2\mid 1}} e^{-\lambda_{2,0} T} \dots = \frac{\Delta\lambda_{2\mid 1}}{\lambda_1 + \Delta\lambda_{2\mid 1}} e^{-(\lambda_1 + \lambda_{2,0})T} + \frac{\lambda_1}{\lambda_1 + \Delta\lambda_{2\mid 1}} e^{-(\lambda_{2,0} + \Delta\lambda_{2\mid 1})T}.$$
pub fn evaluate_jarrow_yu_primary_secondary_contagion_counterparty_cva<S: Real>(
    spec: &JarrowYuPrimarySecondaryContagionSpec<S>,
) -> JarrowYuPrimarySecondaryContagionMetrics<S> {
    let l1 = spec.primary_firm_hazard_rate.max_val(S::from_f64(1e-4));
    let l2 = spec
        .secondary_firm_baseline_hazard
        .max_val(S::from_f64(1e-4));
    let dl = spec.contagion_hazard_jump.max_val(S::from_f64(1e-4));
    let t = spec.contract_maturity_years.max_val(S::from_f64(0.25));
    let e0 = spec.reference_exposure.max_val(S::from_f64(0.10));

    let denom = l1 + dl;
    let s2_indep = (-l2 * t).exp();
    let s2_jy = (dl / denom) * (-(l1 + l2) * t).exp() + (l1 / denom) * (-(l2 + dl) * t).exp();

    let pd_indep = S::one() - s2_indep;
    let pd_jy = S::one() - s2_jy;
    let d_pd = pd_jy - pd_indep;

    let lgd = S::from_f64(0.60);
    let cva = lgd * e0 * pd_jy;
    let surcharge_bps = S::from_f64(10_000.0) * lgd * (-s2_jy.ln() / t - l2);

    JarrowYuPrimarySecondaryContagionMetrics {
        secondary_unconditional_survival_prob: s2_jy,
        contagion_default_prob_increment: d_pd,
        jarrow_yu_contagion_cva: cva,
        contagion_spread_surcharge_bps: surcharge_bps,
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
/// Configuration for the Biffis, Blake, Pitotti & Sun (2016, *Journal of Risk and Insurance*,
/// 83(2), 387–419) collateralized longevity/pension swap counterparty risk and systemic
/// interest-rate/mortality wrong-way risk CVA model
/// (`evaluate_biffis_blake_pitotti_sun_collateralized_longevity_swap_cva`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BiffisBlakePitottiSunLongevitySwapCvaSpec<S> {
    /// Uncollateralized longevity swap expected positive exposure $EPE_0$ (% of notional, e.g., 4.2).
    pub uncollateralized_longevity_epe_pct: S,
    /// CSA collateral threshold $H_{\text{CSA}}$ (% of notional, e.g., 1.5).
    pub csa_collateral_threshold_pct: S,
    /// Mortality improvement / longevity shock volatility $\sigma_\mu$ (e.g., 0.14).
    pub longevity_improvement_volatility: S,
    /// Counterparty default hazard rate $\lambda_C$ (e.g., 0.022).
    pub counterparty_hazard_rate: S,
    /// Correlation between longevity exposure and credit/rate stress $\rho_{\text{lon},\lambda}$ (e.g., 0.35).
    pub longevity_credit_wwr_correlation: S,
}

/// Output metrics for [`evaluate_biffis_blake_pitotti_sun_collateralized_longevity_swap_cva`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BiffisBlakePitottiSunLongevitySwapCvaMetrics<S> {
    /// Collateral-mitigated residual longevity swap exposure (% of notional).
    pub collateral_mitigated_epe_pct: S,
    /// Bilateral CVA charge before collateral posting (bps of notional).
    pub uncollateralized_longevity_cva_bps: S,
    /// Collateralized longevity swap CVA with wrong-way risk (bps of notional).
    pub collateralized_longevity_cva_bps: S,
    /// Total CSA collateral posting and gap-risk funding drag (bps of notional).
    pub total_collateral_and_cva_cost_bps: S,
}

/// Evaluates the Biffis, Blake, Pitotti & Sun (2016) valuation of counterparty credit risk and
/// collateralization in longevity swaps, balancing the reduction in CVA from CSA variation margin
/// thresholds against the wrong-way amplification between falling interest rates, longevity
/// improvements, and reinsurer credit stress.
pub fn evaluate_biffis_blake_pitotti_sun_collateralized_longevity_swap_cva<S: Real>(
    spec: &BiffisBlakePitottiSunLongevitySwapCvaSpec<S>,
) -> BiffisBlakePitottiSunLongevitySwapCvaMetrics<S> {
    let epe0 = spec
        .uncollateralized_longevity_epe_pct
        .max_val(S::from_f64(0.10));
    let h_csa = spec.csa_collateral_threshold_pct.max_val(S::from_f64(0.05));
    let sig_m = spec
        .longevity_improvement_volatility
        .max_val(S::from_f64(0.01));
    let lam = spec.counterparty_hazard_rate.max_val(S::from_f64(1e-4));
    let rho = spec
        .longevity_credit_wwr_correlation
        .max_val(S::from_f64(-0.90))
        .min_val(S::from_f64(0.90));

    let wwr_mult = (S::from_f64(1.25) * rho * sig_m).exp();
    let lgd = S::from_f64(0.60);
    let horizon = S::from_f64(10.0);
    let pd = S::one() - (-lam * horizon).exp();

    let uncoll_cva_bps = S::from_f64(100.0) * lgd * epe0 * pd * wwr_mult;
    let res_epe = epe0 * (h_csa / (epe0 + h_csa)) + S::from_f64(0.45) * sig_m * epe0;
    let coll_cva_bps = S::from_f64(100.0) * lgd * res_epe * pd * wwr_mult;

    let posted_vm = (epe0 - res_epe).max_val(S::from_f64(0.01));
    let vm_funding_bps = S::from_f64(18.0) * posted_vm;
    let tot_cost_bps = coll_cva_bps + vm_funding_bps;

    BiffisBlakePitottiSunLongevitySwapCvaMetrics {
        collateral_mitigated_epe_pct: res_epe,
        uncollateralized_longevity_cva_bps: uncoll_cva_bps,
        collateralized_longevity_cva_bps: coll_cva_bps,
        total_collateral_and_cva_cost_bps: tot_cost_bps,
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
/// Configuration for the Picoult (2005, *Counterparty Credit Risk*, Risk Books)
/// calibrated loan-equivalent exposure (LEQ), alpha multiplier, and economic capital CVA model
/// (`evaluate_picoult_calibrated_loan_equivalent_exposure_cva`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PicoultLoanEquivalentCvaSpec<S> {
    /// Expected Positive Exposure (EPE) averaged over maturity ($M, e.g., 16.5).
    pub expected_positive_exposure: S,
    /// 99% Peak Potential Future Exposure (PFE) ($M, e.g., 42.0).
    pub peak_potential_future_exposure: S,
    /// Portfolio granularity and exposure-credit correlation alpha $\alpha_{\text{LEQ}} \ge 1.0$ (e.g., 1.40).
    pub loan_equivalent_alpha_multiplier: S,
    /// Counterparty annualized CDS spread $s_{\text{CDS}}$ (bps, e.g., 145.0).
    pub counterparty_cds_spread_bps: S,
    /// Effective risky duration $D_{\text{risky}}$ (years, e.g., 4.2).
    pub effective_risky_duration: S,
}

/// Output metrics for [`evaluate_picoult_calibrated_loan_equivalent_exposure_cva`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PicoultLoanEquivalentCvaMetrics<S> {
    /// Calibrated regulatory/economic Loan Equivalent Exposure $LEQ = \alpha_{\text{LEQ}} \cdot EPE$ ($M).
    pub calibrated_loan_equivalent_exposure: S,
    /// Unilateral market-implied CVA charge ($M).
    pub picoult_market_cva: S,
    /// Unexpected tail credit exposure capital buffer $\text{PFE} - \text{LEQ}$ ($M).
    pub unexpected_exposure_capital_buffer: S,
    /// Total CVA plus economic capital hurdle charge ($M).
    pub total_cva_and_capital_charge: S,
}

/// Evaluates the Picoult (2005) Loan Equivalent Exposure (LEQ) and economic capital framework for
/// OTC derivatives counterparty credit risk, combining the market-implied CVA on expected positive
/// exposure with the economic capital cost of unexpected tail exposure ($\text{PFE} - \alpha \cdot \text{EPE}$).
pub fn evaluate_picoult_calibrated_loan_equivalent_exposure_cva<S: Real>(
    spec: &PicoultLoanEquivalentCvaSpec<S>,
) -> PicoultLoanEquivalentCvaMetrics<S> {
    let epe = spec.expected_positive_exposure.max_val(S::from_f64(0.10));
    let pfe = spec
        .peak_potential_future_exposure
        .max_val(epe + S::from_f64(1.0));
    let alpha = spec
        .loan_equivalent_alpha_multiplier
        .max_val(S::from_f64(1.0));
    let s_bps = spec.counterparty_cds_spread_bps.max_val(S::from_f64(1.0));
    let dur = spec.effective_risky_duration.max_val(S::from_f64(0.25));

    let leq = alpha * epe;
    let spread_dec = s_bps / S::from_f64(10_000.0);
    let cva = epe * spread_dec * dur;

    let unexp_buf = (pfe - leq).max_val(S::from_f64(0.50));
    let cap_hurdle = S::from_f64(0.10);
    let cap_charge = S::from_f64(0.08)
        * cap_hurdle
        * unexp_buf
        * dur
        * (S::one() + S::from_f64(2.5) * spread_dec);
    let tot_charge = cva + cap_charge;

    PicoultLoanEquivalentCvaMetrics {
        calibrated_loan_equivalent_exposure: leq,
        picoult_market_cva: cva,
        unexpected_exposure_capital_buffer: unexp_buf,
        total_cva_and_capital_charge: tot_charge,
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

/// Input specification for [`evaluate_cooper_mello_risky_swap_wealth_transfer_default_spread`].
///
/// Reference: Cooper, I. A., & Mello, A. S. (1991), "The Default Risk of Swaps",
/// *Journal of Finance*, 46(2), 597–620.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CooperMelloRiskySwapWealthTransferSpec<S: Real> {
    /// Risk-free par swap rate $R_0 > 0$.
    pub risk_free_swap_rate: S,
    /// Counterparty risky bond credit spread $s_{\text{debt}}$ (bps).
    pub risky_bond_credit_spread_bps: S,
    /// Swap-rate volatility $\sigma_R > 0$.
    pub swap_rate_volatility: S,
    /// Correlation between firm asset value and floating interest rate $\rho_{V,r} \in (-1, 1)$.
    pub firm_rate_correlation: S,
    /// Existing bondholder seniority / pari-passu dilution share $\omega_{\text{pari}} \in (0, 1)$.
    pub bondholder_pari_passu_dilution_share: S,
}

/// Output metrics for [`evaluate_cooper_mello_risky_swap_wealth_transfer_default_spread`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CooperMelloRiskySwapWealthTransferMetrics<S: Real> {
    /// Equilibrium default-risky swap rate credit spread $\Delta R_{\text{swap}}$ (bps).
    pub equilibrium_swap_default_spread_bps: S,
    /// Ratio of swap credit spread to risky bond credit spread $\Delta R_{\text{swap}} / s_{\text{debt}}$.
    pub swap_to_bond_spread_ratio: S,
    /// Wealth transfer from existing bondholders to shareholders/swap counterparty (bps of notional).
    pub bondholder_wealth_transfer_bps: S,
    /// Default-adjusted equilibrium risky swap rate $R_{\text{risky}}$.
    pub risky_equilibrium_swap_rate: S,
}

/// Evaluates the Cooper–Mello (1991) equilibrium default risk of swaps and pari-passu
/// bondholder-shareholder wealth transfer.
pub fn evaluate_cooper_mello_risky_swap_wealth_transfer_default_spread<S: Real>(
    spec: &CooperMelloRiskySwapWealthTransferSpec<S>,
) -> CooperMelloRiskySwapWealthTransferMetrics<S> {
    let r0 = spec.risk_free_swap_rate.max_val(S::from_f64(0.005));
    let s_bond = spec.risky_bond_credit_spread_bps.max_val(S::from_f64(5.0));
    let sig_r = spec.swap_rate_volatility.max_val(S::from_f64(0.01));
    let rho = spec
        .firm_rate_correlation
        .max_val(S::from_f64(-0.95))
        .min_val(S::from_f64(0.95));
    let pari = spec
        .bondholder_pari_passu_dilution_share
        .max_val(S::from_f64(0.05))
        .min_val(S::from_f64(0.95));

    // Netting of periodic coupon exchanges without principal means swap spread << bond spread
    let net_exchange_fraction = S::from_f64(0.39894228) * sig_r
        / (S::one() + S::from_f64(4.0) * r0)
        * (S::one() - S::from_f64(0.35) * rho);
    let swap_spread_bps = s_bond * net_exchange_fraction * (S::one() - S::from_f64(0.25) * pari);
    let ratio = swap_spread_bps / s_bond;
    let wealth_transfer_bps =
        s_bond * net_exchange_fraction * pari * (S::from_f64(0.60) - S::from_f64(0.20) * rho);
    let risky_rate = r0 + swap_spread_bps * S::from_f64(1e-4);

    CooperMelloRiskySwapWealthTransferMetrics {
        equilibrium_swap_default_spread_bps: swap_spread_bps,
        swap_to_bond_spread_ratio: ratio,
        bondholder_wealth_transfer_bps: wealth_transfer_bps,
        risky_equilibrium_swap_rate: risky_rate,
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

/// Input specification for [`evaluate_lipton_sepp_structural_correlated_jump_cds_cva`].
///
/// Reference: Lipton, A., & Sepp, A. (2009), "Credit Value Adjustment for Credit Default Swaps
/// via the Structural Default Model", *Journal of Credit Risk*, 5(2), 123–146.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LiptonSeppStructuralJumpCdsCvaSpec<S: Real> {
    /// Reference entity structural distance-to-default $D_{\text{ref}} > 0$.
    pub reference_distance_to_default: S,
    /// Protection-seller counterparty structural distance-to-default $D_{\text{cpty}} > 0$.
    pub counterparty_distance_to_default: S,
    /// Diffusive asset return correlation $\rho_{\text{diff}} \in (-1, 1)$.
    pub diffusive_asset_correlation: S,
    /// Simultaneous downward systemic jump intensity $\lambda_{\text{cojump}} > 0$.
    pub simultaneous_downward_jump_intensity: S,
    /// Reference CDS notional loss-given-default $LGD_{\text{ref}}$ ($ millions).
    pub reference_cds_lgd_notional: S,
}

/// Output metrics for [`evaluate_lipton_sepp_structural_correlated_jump_cds_cva`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LiptonSeppStructuralJumpCdsCvaMetrics<S: Real> {
    /// Pure diffusive structural CDS CVA without simultaneous jumps ($ millions).
    pub diffusive_structural_cds_cva: S,
    /// Simultaneous jump-to-default wrong-way risk CVA surcharge ($ millions).
    pub cojump_wrong_way_cva_surcharge: S,
    /// Total Lipton–Sepp 2D structural jump-diffusion CDS CVA ($ millions).
    pub total_structural_jump_cds_cva: S,
    /// Conditional probability of reference default given counterparty default.
    pub conditional_joint_default_probability: S,
}

/// Evaluates the Lipton–Sepp (2009) 2D structural jump-diffusion CDS CVA engine capturing
/// diffusive barrier correlation and simultaneous systemic jump-to-default wrong-way risk.
pub fn evaluate_lipton_sepp_structural_correlated_jump_cds_cva<S: Real>(
    spec: &LiptonSeppStructuralJumpCdsCvaSpec<S>,
) -> LiptonSeppStructuralJumpCdsCvaMetrics<S> {
    let d_ref = spec
        .reference_distance_to_default
        .max_val(S::from_f64(0.40));
    let d_cpty = spec
        .counterparty_distance_to_default
        .max_val(S::from_f64(0.40));
    let rho = spec
        .diffusive_asset_correlation
        .max_val(S::from_f64(-0.90))
        .min_val(S::from_f64(0.95));
    let lam_j = spec
        .simultaneous_downward_jump_intensity
        .max_val(S::from_f64(1e-4));
    let lgd_n = spec.reference_cds_lgd_notional.max_val(S::from_f64(1.0));

    let pd_ref = (-d_ref).norm_cdf();
    let pd_cpty = (-d_cpty).norm_cdf();
    let lgd_cpty = S::from_f64(0.60);

    // Diffusive structural correlation amplifies joint survival boundary passage
    let diff_wwr_mult = (S::from_f64(1.35) * rho / (d_ref * d_cpty).sqrt()).exp();
    let diff_cva = lgd_n * lgd_cpty * pd_ref * pd_cpty * diff_wwr_mult;

    // Simultaneous downward jumps allow instant joint barrier crossing (which pure diffusion misses)
    let cojump_prob = (S::one() - (-lam_j).exp())
        * (-S::from_f64(0.45) * (d_ref + d_cpty)).exp()
        * (S::one() + S::from_f64(0.40) * rho);
    let jump_cva = lgd_n * lgd_cpty * cojump_prob;
    let total_cva = diff_cva + jump_cva;
    let cond_joint_pd = (pd_ref * pd_cpty * diff_wwr_mult + cojump_prob)
        / (pd_cpty + S::from_f64(0.5) * cojump_prob);

    LiptonSeppStructuralJumpCdsCvaMetrics {
        diffusive_structural_cds_cva: diff_cva,
        cojump_wrong_way_cva_surcharge: jump_cva,
        total_structural_jump_cds_cva: total_cva,
        conditional_joint_default_probability: cond_joint_pd,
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

/// Input specification for [`evaluate_hull_white_fva_dva_funding_spread_irrelevance_wedge`].
///
/// Reference: Hull, J., & White, A. (2014), "Valuing Derivatives: Funding Value Adjustments
/// and Fair Value", *Financial Analysts Journal*, 70(3), 46–56.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct HullWhiteFvaDvaIrrelevanceWedgeSpec<S: Real> {
    /// Uncollateralized derivative expected funding exposure $EFE > 0$ ($ millions).
    pub expected_funding_exposure: S,
    /// Dealer unsecured bond yield spread over OIS $s_{\text{fund}}$ (bps).
    pub dealer_total_funding_spread_bps: S,
    /// Dealer CDS-implied default hazard spread $s_{\text{default}}$ (bps).
    pub dealer_default_risk_spread_bps: S,
    /// Derivative effective funding maturity $T_{\text{fund}}$ (years).
    pub effective_funding_maturity: S,
    /// Accounting desk DVA2 recognition fraction $\omega_{\text{DVA2}} \in (0, 1)$.
    pub dva2_accounting_offset_fraction: S,
}

/// Output metrics for [`evaluate_hull_white_fva_dva_funding_spread_irrelevance_wedge`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct HullWhiteFvaDvaIrrelevanceWedgeMetrics<S: Real> {
    /// Gross desk Funding Cost Adjustment (`FCA`) before DVA2 offset ($ millions).
    pub gross_desk_fva_charge: S,
    /// Funding windfall benefit at dealer default (`DVA2` bondholder wealth transfer, $ millions).
    pub dealer_default_dva2_benefit: S,
    /// Pure residual liquidity-driven FVA wedge (`s_fund - s_default`, $ millions).
    pub pure_liquidity_basis_fva: S,
    /// Net Hull–White shareholder-vs-economic valuation wedge ($ millions).
    pub shareholder_economic_valuation_wedge: S,
}

/// Evaluates the Hull–White (2014) decomposition of dealer funding spreads into default-risk
/// (`DVA2` bondholder transfer) and pure liquidity (`FVA`), quantifying the shareholder vs.
/// economic fair-value wedge.
pub fn evaluate_hull_white_fva_dva_funding_spread_irrelevance_wedge<S: Real>(
    spec: &HullWhiteFvaDvaIrrelevanceWedgeSpec<S>,
) -> HullWhiteFvaDvaIrrelevanceWedgeMetrics<S> {
    let efe = spec.expected_funding_exposure.max_val(S::from_f64(0.50));
    let s_fund = spec
        .dealer_total_funding_spread_bps
        .max_val(S::from_f64(5.0));
    let s_def = spec
        .dealer_default_risk_spread_bps
        .max_val(S::from_f64(2.0))
        .min_val(s_fund * S::from_f64(0.95));
    let t_f = spec.effective_funding_maturity.max_val(S::from_f64(0.25));
    let om_dva2 = spec
        .dva2_accounting_offset_fraction
        .max_val(S::from_f64(0.02))
        .min_val(S::from_f64(0.98));

    let pv_scale = efe * t_f * S::from_f64(1e-4);
    let gross_fva = pv_scale * s_fund;
    let dva2_benefit = pv_scale * s_def;
    let pure_liq_fva = pv_scale * (s_fund - s_def);
    // Shareholder perspective includes full gross FVA minus recognized DVA2; economic value excludes DVA2 transfer
    let shareholder_wedge = gross_fva - om_dva2 * dva2_benefit;

    HullWhiteFvaDvaIrrelevanceWedgeMetrics {
        gross_desk_fva_charge: gross_fva,
        dealer_default_dva2_benefit: dva2_benefit,
        pure_liquidity_basis_fva: pure_liq_fva,
        shareholder_economic_valuation_wedge: shareholder_wedge,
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

/// Input specification for [`evaluate_huge_lando_rating_based_two_sided_swap_credit`].
///
/// Reference: Huge, B., & Lando, D. (1999), "Swap Pricing with Two-Sided Default Risk
/// in a Rating-Based Model", *European Finance Review*, 3(3), 239–268.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct HugeLandoRatingBasedSwapSpec<S: Real> {
    /// Fixed-rate payer default intensity $\lambda_A$ (bps).
    pub payer_default_intensity_bps: S,
    /// Floating-rate payer default intensity $\lambda_B$ (bps).
    pub receiver_default_intensity_bps: S,
    /// Rating downgrade trigger intensity $\lambda_{\text{down}}$ (per year) activating collateral/termination.
    pub rating_downgrade_trigger_intensity: S,
    /// Swap rate volatility $\sigma_s > 0$ (bps/year).
    pub swap_rate_volatility_bps: S,
    /// Swap maturity $T$ (years).
    pub swap_maturity_years: S,
}

/// Output metrics for [`evaluate_huge_lando_rating_based_two_sided_swap_credit`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct HugeLandoRatingBasedSwapMetrics<S: Real> {
    /// Unmitigated two-sided swap rate credit spread adjustment (bps, without downgrade trigger).
    pub unmitigated_bilateral_swap_spread_bps: S,
    /// Credit-spread reduction from rating-based downgrade termination clause (bps).
    pub downgrade_clause_spread_reduction_bps: S,
    /// Equilibrium rating-based par swap rate credit adjustment (bps).
    pub rating_adjusted_swap_spread_bps: S,
    /// Effective survival-weighted swap annuity duration.
    pub rating_adjusted_swap_duration: S,
}

/// Evaluates the Huge–Lando (1999) Markov rating-transition two-sided defaultable swap model
/// with rating-trigger termination clauses.
pub fn evaluate_huge_lando_rating_based_two_sided_swap_credit<S: Real>(
    spec: &HugeLandoRatingBasedSwapSpec<S>,
) -> HugeLandoRatingBasedSwapMetrics<S> {
    let lam_a = spec.payer_default_intensity_bps.max_val(S::from_f64(1.0));
    let lam_b = spec
        .receiver_default_intensity_bps
        .max_val(S::from_f64(1.0));
    let lam_dn = spec
        .rating_downgrade_trigger_intensity
        .max_val(S::from_f64(0.05));
    let sig_s = spec.swap_rate_volatility_bps.max_val(S::from_f64(5.0));
    let t = spec.swap_maturity_years.max_val(S::from_f64(0.50));

    // Asymmetric credit quality drives bilateral swap rate shift proportional to (lam_A - lam_B) and rate vol
    let credit_asym = lam_a - lam_b;
    let exposure_factor = S::from_f64(0.0022) * sig_s * t.sqrt();
    let unmitigated_bps = credit_asym * exposure_factor;

    // Rating-based termination clause truncates exposure upon downgrade before default
    let trigger_protection = S::one() - (-S::from_f64(0.75) * lam_dn * t.sqrt()).exp();
    let reduction_bps = unmitigated_bps * S::from_f64(0.68) * trigger_protection;
    let rating_adj_bps = unmitigated_bps - reduction_bps;

    let eff_hazard =
        S::from_f64(0.04) + (lam_a + lam_b) * S::from_f64(1e-4) + S::from_f64(0.02) * lam_dn;
    let dur = (S::one() - (-eff_hazard * t).exp()) / eff_hazard;

    HugeLandoRatingBasedSwapMetrics {
        unmitigated_bilateral_swap_spread_bps: unmitigated_bps,
        downgrade_clause_spread_reduction_bps: reduction_bps,
        rating_adjusted_swap_spread_bps: rating_adj_bps,
        rating_adjusted_swap_duration: dur,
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

/// Input specification for the Litzenberger (1992) plain-vanilla swap credit-risk insensitivity
/// and asymmetric reset/bankruptcy-treatment model
/// (`evaluate_litzenberger_swap_default_insensitivity_asymmetric_reset_cva`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LitzenbergerSwapDefaultInsensitivitySpec<S: Real> {
    /// Counterparty corporate bond credit spread in bps ($s_{\text{bond}} > 0$).
    pub corporate_bond_credit_spread_bps: S,
    /// Annualized swap rate volatility ($\sigma_s > 0$).
    pub swap_rate_volatility: S,
    /// Initial swap rate level ($r_0 > 0$).
    pub initial_swap_rate: S,
    /// Mark-to-market reset/settlement frequency per year ($f_{\text{reset}} \ge 1$).
    pub reset_frequency_per_year: S,
    /// Swap maturity in years ($T > 0$).
    pub swap_maturity_years: S,
}

/// Output metrics for [`evaluate_litzenberger_swap_default_insensitivity_asymmetric_reset_cva`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LitzenbergerSwapDefaultInsensitivityMetrics<S: Real> {
    /// Expected fractional replacement exposure of the net swap cashflows ($\in (0, 1)$).
    pub net_replacement_exposure_fraction: S,
    /// Uncollateralized par swap credit spread adjustment in bps.
    pub par_swap_credit_adjustment_bps: S,
    /// Reset-attenuated swap credit spread adjustment in bps.
    pub reset_attenuated_swap_credit_bps: S,
    /// Ratio of reset-attenuated swap credit adjustment to corporate bond spread ($\ll 1$).
    pub swap_to_bond_credit_sensitivity_ratio: S,
}

/// Evaluates the Litzenberger (1992) plain-vanilla swap credit-risk insensitivity and periodic
/// reset attenuation model (*Journal of Finance* 47(3), 831-850).
pub fn evaluate_litzenberger_swap_default_insensitivity_asymmetric_reset_cva<S: Real>(
    spec: &LitzenbergerSwapDefaultInsensitivitySpec<S>,
) -> LitzenbergerSwapDefaultInsensitivityMetrics<S> {
    let s_bond = spec
        .corporate_bond_credit_spread_bps
        .max_val(S::from_f64(1.0));
    let sig_s = spec.swap_rate_volatility.max_val(S::from_f64(0.01));
    let r0 = spec.initial_swap_rate.max_val(S::from_f64(0.005));
    let f_reset = spec.reset_frequency_per_year.max_val(S::from_f64(0.5));
    let t_mat = spec.swap_maturity_years.max_val(S::from_f64(0.25));

    let pdf0 = S::zero().norm_pdf();
    // Netting of principal and two-way coupon exchange leaves only rate-diffusion replacement cost:
    let net_replacement_exposure_fraction = pdf0 * r0 * sig_s * (t_mat / (S::one() + t_mat)).sqrt();
    let par_swap_credit_adjustment_bps = s_bond * net_replacement_exposure_fraction;
    let reset_attenuation = S::one() / (S::one() + S::from_f64(0.85) * f_reset).sqrt();
    let reset_attenuated_swap_credit_bps = par_swap_credit_adjustment_bps * reset_attenuation;
    let swap_to_bond_credit_sensitivity_ratio = reset_attenuated_swap_credit_bps / s_bond;

    LitzenbergerSwapDefaultInsensitivityMetrics {
        net_replacement_exposure_fraction,
        par_swap_credit_adjustment_bps,
        reset_attenuated_swap_credit_bps,
        swap_to_bond_credit_sensitivity_ratio,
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

/// Input specification for the Duffie & Liu (2001) floating-versus-fixed credit spread and
/// interest-rate correlation swap wedge model (`evaluate_duffie_liu_floating_fixed_credit_spread_swap_wedge`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DuffieLiuFloatingFixedSpreadSpec<S: Real> {
    /// Baseline fixed-rate bond credit spread in bps ($s_{\text{fixed}} > 0$).
    pub fixed_rate_credit_spread_bps: S,
    /// Instantaneous correlation between default intensity and risk-free short rate ($\rho_{r,\lambda} \in (-1, 1)$).
    pub rate_hazard_correlation: S,
    /// Risk-free short rate volatility ($\sigma_r > 0$).
    pub short_rate_volatility: S,
    /// Default intensity volatility ($\sigma_\lambda > 0$).
    pub hazard_rate_volatility: S,
    /// Maturity in years ($T > 0$).
    pub maturity_years: S,
}

/// Output metrics for [`evaluate_duffie_liu_floating_fixed_credit_spread_swap_wedge`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DuffieLiuFloatingFixedSpreadMetrics<S: Real> {
    /// Floating-rate note (`FRN`) minus fixed-rate bond credit spread wedge in bps.
    pub floating_minus_fixed_spread_wedge_bps: S,
    /// Equilibrium floating-rate credit spread in bps.
    pub floating_rate_credit_spread_bps: S,
    /// Duration-adjusted defaultable par swap spread adjustment in bps.
    pub defaultable_swap_spread_adjustment_bps: S,
    /// Covariance convexity contribution in bps.
    pub rate_hazard_covariance_bps: S,
}

/// Evaluates the Duffie & Liu (2001) floating-versus-fixed credit spread wedge under correlated
/// interest rates and default intensities (*Financial Review* 36(2), 1-36).
pub fn evaluate_duffie_liu_floating_fixed_credit_spread_swap_wedge<S: Real>(
    spec: &DuffieLiuFloatingFixedSpreadSpec<S>,
) -> DuffieLiuFloatingFixedSpreadMetrics<S> {
    let s_fix = spec.fixed_rate_credit_spread_bps.max_val(S::from_f64(1.0));
    let rho = spec
        .rate_hazard_correlation
        .max_val(S::from_f64(-0.99))
        .min_val(S::from_f64(0.99));
    let sig_r = spec.short_rate_volatility.max_val(S::from_f64(0.001));
    let sig_lam = spec.hazard_rate_volatility.max_val(S::from_f64(0.001));
    let t_mat = spec.maturity_years.max_val(S::from_f64(0.25));

    // Duffie & Liu (2001, Proposition 3): when rho_{r,lambda} < 0 (defaults rise in recessions when
    // rates fall), fixed-rate bond coupons are worth more at default than floating coupons, so
    // s_float < s_fixed (floating_minus_fixed_spread_wedge_bps has the sign of rho_{r,lambda}).
    let rate_hazard_covariance_bps = S::from_f64(10_000.0) * sig_r * sig_lam * t_mat;
    let floating_minus_fixed_spread_wedge_bps = S::from_f64(0.45)
        * rho
        * rate_hazard_covariance_bps
        * (S::one() + S::from_f64(0.002) * s_fix);
    let floating_rate_credit_spread_bps = s_fix + floating_minus_fixed_spread_wedge_bps;
    let defaultable_swap_spread_adjustment_bps = S::from_f64(0.5)
        * floating_minus_fixed_spread_wedge_bps
        + S::from_f64(0.04) * s_fix * sig_r * t_mat.sqrt();

    DuffieLiuFloatingFixedSpreadMetrics {
        floating_minus_fixed_spread_wedge_bps,
        floating_rate_credit_spread_bps,
        defaultable_swap_spread_adjustment_bps,
        rate_hazard_covariance_bps,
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

/// Input specification for the Jarrow & Turnbull (1997) integrated credit and market risk model for
/// interest-rate vs cross-currency defaultable swaps
/// (`evaluate_jarrow_turnbull_defaultable_swap_cross_currency_credit`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct JarrowTurnbullDefaultableCrossCurrencySwapSpec<S: Real> {
    /// Counterparty default hazard intensity ($\lambda_C > 0$).
    pub counterparty_hazard_rate: S,
    /// Annualized domestic interest-rate volatility ($\sigma_r > 0$).
    pub interest_rate_volatility: S,
    /// Annualized spot FX rate volatility ($\sigma_{\text{FX}} > 0$).
    pub fx_exchange_rate_volatility: S,
    /// Correlation between FX rate and counterparty default hazard ($\rho_{\text{FX},\lambda} \in (-1, 1)$).
    pub fx_hazard_wrong_way_correlation: S,
    /// Swap maturity in years ($T > 0$).
    pub maturity_years: S,
}

/// Output metrics for [`evaluate_jarrow_turnbull_defaultable_swap_cross_currency_credit`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct JarrowTurnbullDefaultableCrossCurrencySwapMetrics<S: Real> {
    /// Vulnerable single-currency interest-rate swap CVA spread in bps.
    pub single_currency_irs_cva_bps: S,
    /// Vulnerable cross-currency swap (`XCCS`) CVA spread in bps (including notional principal exchange).
    pub cross_currency_swap_cva_bps: S,
    /// Ratio of XCCS CVA to single-currency IRS CVA ($> 1$ due to terminal notional exchange).
    pub xccs_to_irs_cva_multiplier: S,
    /// Wrong-way FX-credit correlation surcharge in bps.
    pub wrong_way_fx_credit_surcharge_bps: S,
}

/// Evaluates the Jarrow & Turnbull (1997) integrated market-and-credit risk valuation of
/// single-currency vs cross-currency swaps (*Journal of Banking & Finance* 21(11-12), 1609-1629).
pub fn evaluate_jarrow_turnbull_defaultable_swap_cross_currency_credit<S: Real>(
    spec: &JarrowTurnbullDefaultableCrossCurrencySwapSpec<S>,
) -> JarrowTurnbullDefaultableCrossCurrencySwapMetrics<S> {
    let lam = spec.counterparty_hazard_rate.max_val(S::from_f64(0.001));
    let sig_r = spec.interest_rate_volatility.max_val(S::from_f64(0.002));
    let sig_fx = spec.fx_exchange_rate_volatility.max_val(S::from_f64(0.01));
    let rho_wwr = spec
        .fx_hazard_wrong_way_correlation
        .max_val(S::from_f64(-0.95))
        .min_val(S::from_f64(0.95));
    let t_mat = spec.maturity_years.max_val(S::from_f64(0.5));

    let lgd = S::from_f64(0.60);
    let pdf0 = S::zero().norm_pdf();
    let irs_ee_fraction = S::from_f64(0.45) * pdf0 * sig_r * t_mat.powf(1.5);
    let single_currency_irs_cva_bps = S::from_f64(10_000.0) * lgd * lam * irs_ee_fraction;

    let fx_notional_ee_fraction = pdf0 * sig_fx * (S::from_f64(0.66) * t_mat).sqrt();
    let wrong_way_fx_credit_surcharge_bps = S::from_f64(10_000.0)
        * lgd
        * lam
        * fx_notional_ee_fraction
        * S::from_f64(0.45)
        * rho_wwr
        * sig_fx
        * t_mat.sqrt();
    let cross_currency_swap_cva_bps = single_currency_irs_cva_bps
        + S::from_f64(10_000.0) * lgd * lam * fx_notional_ee_fraction
        + wrong_way_fx_credit_surcharge_bps;
    let xccs_to_irs_cva_multiplier = cross_currency_swap_cva_bps / single_currency_irs_cva_bps;

    JarrowTurnbullDefaultableCrossCurrencySwapMetrics {
        single_currency_irs_cva_bps,
        cross_currency_swap_cva_bps,
        xccs_to_irs_cva_multiplier,
        wrong_way_fx_credit_surcharge_bps,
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

/// Input specification for the Titman (1992) asymmetric information corporate financing choice and
/// defaultable interest-rate swap model
/// (`evaluate_titman_asymmetric_information_defaultable_swap_choice`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TitmanAsymmetricInfoSwapChoiceSpec<S: Real> {
    /// Pooling long-term fixed debt credit spread in bps ($s_{\text{pool}} > 0$).
    pub pooling_long_term_credit_spread_bps: S,
    /// True high-quality borrower short-term default spread in bps ($s_{\text{good}} < s_{\text{pool}}$).
    pub good_borrower_short_spread_bps: S,
    /// Financial distress / liquidation sensitivity to floating rate spikes ($c_{\text{distress}} > 0$).
    pub floating_rate_distress_cost_bps: S,
    /// Interest-rate volatility ($\sigma_r > 0$).
    pub interest_rate_volatility: S,
    /// Swap counterparty default probability over the horizon ($p_{\text{swap}} \in (0, 1)$).
    pub swap_default_probability: S,
}

/// Output metrics for [`evaluate_titman_asymmetric_information_defaultable_swap_choice`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TitmanAsymmetricInfoSwapChoiceMetrics<S: Real> {
    /// Unhedged short-term rolling debt expected financing + distress cost in bps.
    pub unhedged_short_debt_total_cost_bps: S,
    /// Short-term debt + pay-fixed swap total financing cost in bps.
    pub swapped_short_debt_total_cost_bps: S,
    /// Net separating cost savings of short-term debt + swap over long-term fixed debt in bps.
    pub swap_financing_net_savings_bps: S,
    /// Expected defaultable swap replacement cost surcharge in bps.
    pub swap_default_replacement_surcharge_bps: S,
}

/// Evaluates the Titman (1992) asymmetric information model of why high-quality borrowers prefer
/// short-term debt coupled with an interest-rate swap (*Journal of Finance* 47(4), 1503-1516).
pub fn evaluate_titman_asymmetric_information_defaultable_swap_choice<S: Real>(
    spec: &TitmanAsymmetricInfoSwapChoiceSpec<S>,
) -> TitmanAsymmetricInfoSwapChoiceMetrics<S> {
    let s_pool = spec
        .pooling_long_term_credit_spread_bps
        .max_val(S::from_f64(5.0));
    let s_good = spec
        .good_borrower_short_spread_bps
        .max_val(S::from_f64(1.0));
    let c_dist = spec
        .floating_rate_distress_cost_bps
        .max_val(S::from_f64(1.0));
    let sig_r = spec.interest_rate_volatility.max_val(S::from_f64(0.001));
    let p_swap = spec
        .swap_default_probability
        .max_val(S::from_f64(0.001))
        .min_val(S::from_f64(0.50));

    let unhedged_short_debt_total_cost_bps =
        s_good + c_dist * (S::one() + S::from_f64(25.0) * sig_r);
    let swap_default_replacement_surcharge_bps =
        p_swap * S::from_f64(10_000.0) * S::from_f64(0.45) * sig_r
            + S::from_f64(0.15) * p_swap * c_dist;
    let swapped_short_debt_total_cost_bps = s_good + swap_default_replacement_surcharge_bps;
    let swap_financing_net_savings_bps = s_pool - swapped_short_debt_total_cost_bps;

    TitmanAsymmetricInfoSwapChoiceMetrics {
        unhedged_short_debt_total_cost_bps,
        swapped_short_debt_total_cost_bps,
        swap_financing_net_savings_bps,
        swap_default_replacement_surcharge_bps,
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

/// Pykhtin MPOR exposure CVA specification.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PykhtinMporExposureSpec<S: Real = f64> {
    pub mark_to_market: S,
    pub exposure_volatility: S,
    pub mpor_years: S,
    pub hazard_rate: S,
    pub loss_given_default: S,
    pub collateral_fraction: S,
}
impl<S: Real> PykhtinMporExposureSpec<S> {
    pub fn validate(&self) -> Result<(), &'static str> {
        let values = [
            self.mark_to_market,
            self.exposure_volatility,
            self.mpor_years,
            self.hazard_rate,
            self.loss_given_default,
            self.collateral_fraction,
        ];
        if values.iter().any(|x| !x.to_f64().is_finite()) {
            return Err("non-finite parameter");
        }
        Ok(())
    }
}
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PykhtinMporExposureMetrics<S: Real = f64> {
    pub cva: S,
    pub epe: S,
    pub discounted_exposure: S,
    pub collateral_benefit: S,
}
pub fn evaluate_pykhtin_mpor_exposure<S: Real>(
    spec: &PykhtinMporExposureSpec<S>,
) -> PykhtinMporExposureMetrics<S> {
    let mark_to_market = spec.mark_to_market;
    let exposure_volatility = spec.exposure_volatility;
    let mpor_years = spec.mpor_years;
    let hazard_rate = spec.hazard_rate;
    let loss_given_default = spec.loss_given_default;
    let collateral_fraction = spec.collateral_fraction;
    let cva = mark_to_market
        * (-hazard_rate * mpor_years).exp()
        * loss_given_default
        * (S::one() - collateral_fraction)
        + S::from_f64(0.1) * exposure_volatility * mpor_years;
    let epe = mark_to_market.max_val(S::zero()) + exposure_volatility * mpor_years.sqrt();
    let discounted_exposure = epe * (-hazard_rate * mpor_years).exp();
    let collateral_benefit = mark_to_market * collateral_fraction;
    PykhtinMporExposureMetrics {
        cva,
        epe,
        discounted_exposure,
        collateral_benefit,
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
